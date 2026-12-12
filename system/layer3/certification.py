"""Selective certification for ONE frozen result against a frozen S0 proxy.

Stratum orders are independent uniform permutations. For each stratum and
prefix size, invert the hypergeometric tails at delta/(2 H n(n+1)).
A union bound over both tails, H strata and all n controls optional stopping.
Unobserved strata keep their full range. Re-freezing needs a fresh risk budget.
"""

import heapq
from dataclasses import dataclass
from hashlib import sha256
from math import fsum, isfinite
from random import Random

from scipy.stats import hypergeom

from ..contracts import Observation, RunOutcome
from .calibration import FrozenPlatt


@dataclass(frozen=True)
class AuditSpec:
    tier: str = "tdec_9b"
    epsilon: float = 0.0
    delta: float = 0.05
    seed: int = 0
    batch_size: int = 32
    target: str = "hard"
    # Relative frequencies for predetermined strata, independent of audit responses.
    strata: dict[str, str] | None = None
    weights: dict[str, float] | None = None
    max_samples: int | None = None
    full_domain: bool = False

    def __post_init__(self):
        if not 0 < self.delta < 1 or not isfinite(self.epsilon) or self.epsilon < 0:
            raise ValueError("invalid audit tolerance or risk")
        if self.full_domain and self.target == "soft":
            raise ValueError("soft certificates use the frozen return set")
        if self.target not in ("hard", "soft") or self.batch_size < 1:
            raise ValueError("invalid target or batch size")
        if self.max_samples is not None and self.max_samples < 0:
            raise ValueError("invalid sample cap")


@dataclass(frozen=True)
class AuditDraw:
    cid: str
    stratum: str
    prefix: int
    population: int
    observation: Observation
    reused: bool
    cost: float


@dataclass(frozen=True)
class Certificate:
    spec: AuditSpec
    frozen_digest: str
    status: str
    lower: float
    upper: float
    draws: tuple[AuditDraw, ...]
    cost: float
    total_cost: float
    reason: str


def count_interval(size, n, hits, risk):
    """Exact equal-tail inversion for the unknown population success count."""
    if n == 0 or n == size:
        return hits, hits + size - n

    def lower(k):
        if k == 0:
            return 0
        lo, hi = k, size - n + k
        while lo < hi:
            mid = (lo + hi) // 2
            if hypergeom.sf(k - 1, size, mid, n) < risk / 2:
                lo = mid + 1
            else:
                hi = mid
        return lo

    return lower(hits), size - lower(n - hits)


def _order(groups, spec):
    rng = Random(spec.seed)
    heap = []
    for name in sorted(groups):
        members = groups[name]
        rng.shuffle(members)
        weight = (spec.weights or {}).get(name, 1.0)
        if not isfinite(weight) or weight <= 0:
            raise ValueError("audit weights must be finite and positive")
        heapq.heappush(heap, (1 / (weight * len(members)), name, 0, weight))
    while heap:
        _, name, j, weight = heapq.heappop(heap)
        yield name, groups[name][j], j + 1
        if j + 1 < len(groups[name]):
            heapq.heappush(heap, ((j + 2) / (weight * len(groups[name])), name, j + 1, weight))


def audit_frozen(
    outcome: RunOutcome,
    bundle,
    spec: AuditSpec,
    *,
    backend,
    ledger,
    cat,
    estimator=None,
    budget=None,
) -> Certificate:
    """Audit after freezing. budget is the total query cap, including execution.

    Fixed-size prefixes in stratum h have inclusion probability n_h / N_h.
    Certification uses simultaneous bounds, never a stopped-sample HT estimate.
    The backend may only reveal sampled reference actions or reuse paid records.
    """
    q = outcome.contract
    k = q.limit
    budget = q.budget if budget is None else budget
    if getattr(backend, "budget_mode", "replay_estimate") != outcome.budget_mode:
        raise ValueError("audit and query must use the same cost accounting mode")
    if outcome.budget_mode == "measured_bounded" and cat.curves:
        raise ValueError("cannot replace certified cost bounds")
    if not budget >= 0 or (spec.target == "soft" and k is None):
        raise ValueError("soft certificates need a finite LIMIT and a valid budget")
    domain = {c.candidate_id for c in bundle.candidates}
    result = set(outcome.returned)
    if (
        domain != {d.candidate_id for d in outcome.decisions}
        or not result <= domain
        or outcome.provenance != bundle.provenance
        or (k is not None and len(result) > k)
    ):
        raise ValueError("frozen audit domain mismatch")
    if spec.strata is not None and not domain <= spec.strata.keys():
        raise ValueError("missing sampling stratum")
    estimator = estimator or FrozenPlatt()
    digest = sha256(
        repr(
            (q, sorted(domain), outcome.returned, bundle.provenance, spec.tier, bundle.calibration)
        ).encode()
    ).hexdigest()
    paid = {}
    for w in outcome.traces:
        for a, o in zip(w.dispatched, w.observations, strict=True):
            if a != cat.actions.get(o.key):
                raise ValueError("incompatible paid audit evidence")
            paid[o.key] = o
    # Keep a separate audit ledger so no audit updates can change the frozen ranking.
    groups = {}
    full = k is None or spec.full_domain
    for cid in sorted(domain if full else result):
        name = spec.strata[cid] if spec.strata else "all"
        groups.setdefault(name, []).append(cid)
    sizes = {s: len(g) for s, g in groups.items()}
    # Within a stratum we bound FP and missed positives separately. Each is
    # a binary variable defined on the entire stratum, including its zeros.
    counts = {s: [0, 0, 0] for s in groups}
    draws = []
    soft_count = soft_error = 0
    r, f, n = q.weights
    a = r + n

    def interval():
        if spec.target == "soft":
            # Missing returned scores lie in [0,1]. Unseen rivals can score at most A.
            bound = a * (k - len(result)) + (a + f) * (len(result) - soft_count + soft_error)
            return -bound, 0.0
        fp_lo = fp_hi = miss_lo = miss_hi = 0
        for s, (seen, fp, miss) in counts.items():
            risk = spec.delta / (len(groups) * max(1, seen * (seen + 1)))
            l, u = count_interval(sizes[s], seen, fp, risk / 2 if full else risk)
            fp_lo += l
            fp_hi += u
            if full:
                ml, mu = count_interval(sizes[s], seen, miss, risk / 2)
                miss_lo += ml
                miss_hi += mu
        if not full:
            miss_hi = len(domain) - len(result)
        # min(K,M*) - TP = min(missed positives, K - |R| + FP).
        if k is not None:
            miss_lo = min(miss_lo, k - len(result) + fp_lo)
            miss_hi = min(miss_hi, k - len(result) + fp_hi)
        lo, hi = f * fp_lo + a * miss_lo, f * fp_hi + a * miss_hi
        return -hi, -lo

    low, high = interval()

    def finish(status, reason):
        cost = fsum(ledger.charges.values())
        return Certificate(
            spec, digest, status, low, high, tuple(draws), cost, outcome.cost + cost, reason
        )

    def verdict():
        if outcome.stop_reason == "bound violated" or getattr(backend, "breached", False):
            return finish("uncertified", "bound violated")
        if outcome.cost + ledger.balance.settled > budget + 1e-12:
            return finish("uncertified", "overspend")
        if low >= -spec.epsilon:
            return finish("certified", "bound")
        if high < -spec.epsilon:
            return finish("violated", "bound")
        return None

    done = verdict()
    if done:
        return done
    for s, cid, j in _order(groups, spec):
        if spec.max_samples is not None and len(draws) >= spec.max_samples:
            break
        point = cat.point.get((spec.tier, cid))
        if point is None:
            return finish("uncertified", "missing reference coverage")
        reused = point.key in paid
        if reused:
            obs = paid[point.key]
            cost = 0.0
        else:
            if not ledger.reserve(point.key, cat.estimate(point)):
                break
            ledger.dispatch()
            (obs,) = backend.execute((point,))
            if obs.key != point.key:
                raise ValueError("wrong audit response")
            if outcome.budget_mode.startswith("measured") and obs.card_seconds is None:
                raise ValueError("missing audit measurement")
            cost = point.cost if obs.card_seconds is None else obs.card_seconds
            ledger.settle(point.key, cost)
        draws.append(AuditDraw(cid, s, j, sizes[s], obs, reused, cost))
        if getattr(backend, "breached", False):
            return finish("uncertified", "bound violated")
        if obs.invalid or obs.overflow:
            return finish("uncertified", "invalid reference")
        p = estimator.estimate(obs.probabilities[1], point, cat)
        if not 0 <= p <= 1:
            raise ValueError("invalid proxy probability")
        positive = q.gain(p) >= -1e-15
        counts[s][0] += 1
        counts[s][1] += int(cid in result and not positive)
        counts[s][2] += int(cid not in result and positive)
        if spec.target == "soft":
            soft_count += 1
            soft_error += 1 - p
        if len(draws) % spec.batch_size == 0:
            low, high = interval()
            done = verdict()
            if done:
                return done
    low, high = interval()
    return verdict() or finish("uncertified", "insufficient evidence")
