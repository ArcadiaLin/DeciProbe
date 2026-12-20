"""Optional post-freeze selective certification (§5.3), charged to B_audit only.

Given a frozen return set R with finite K, tolerance ε and risk δ, sample the returned items
whose reference label is still unknown uniformly without replacement (seeded), query the fixed
reference protocol, and bound the false-positive count by inverting the hypergeometric tail at
checkpoint risks δ_j = 6 δ / (π² j²) (Σ_j δ_j <= δ). Certify iff
    A (K - |R|) + (A + F) U_n^FP <= ε .
Already paid reference judgments are exact. The certificate never changes the frozen output.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from math import inf, pi

from ..layer3.certification import count_interval
from .layer2 import Request


@dataclass(frozen=True)
class CertSpec:
    epsilon: float
    delta: float = 0.05
    seed: int = 0
    batch: int = 16
    max_checkpoints: int = 1000

    def __post_init__(self):
        if not (0 < self.delta < 1) or self.epsilon < 0:
            raise ValueError("invalid certificate tolerance/risk")


@dataclass
class Certificate:
    status: str  # certified | uncertified | not_applicable
    bound: float
    fp_upper: float
    known_fp: int
    sampled: int
    population: int
    cost: float
    reason: str
    draws: list = field(default_factory=list)


def regret_bound(A: float, F: float, K: float, n_returned: int, fp_upper: float) -> float:
    """A (K - |R|) + (A + F) U^FP (upper bound on the reference regret)."""
    return A * (K - n_returned) + (A + F) * fp_upper


def certify(engine, result, spec: CertSpec) -> Certificate:
    c = engine.contract
    K = c.K
    A, F = c.A, c.F
    R = list(result.returned)
    if K == inf:
        return Certificate("not_applicable", inf, inf, 0, 0, len(R), 0.0, "exhaustive queries need full-domain coverage")
    ref = c.reference
    known_fp = 0
    unknown = []
    for cid in R:
        it = engine.store.items[cid]
        if ref.tier in it.ev:
            known_fp += 1 - ref.decide(it.ev[ref.tier][0])
        elif ref.tier in it.failed:
            # Previously attempted reference readout was invalid: count conservatively as FP without re-dispatching.
            known_fp += 1
        else:
            unknown.append(cid)
    floor = regret_bound(A, F, K, len(R), known_fp)
    if floor > spec.epsilon:
        return Certificate("uncertified", floor, known_fp, known_fp, 0, len(unknown), 0.0, "A(K-|R|) already exceeds epsilon")
    rng = random.Random(spec.seed)
    order = sorted(unknown)
    rng.shuffle(order)
    hits = n = 0
    cost = 0.0
    draws = []
    j = 0
    pop = len(order)
    ub = pop  # worst case before sampling
    while True:
        if pop == 0:
            ub = 0
        bound = regret_bound(A, F, K, len(R), known_fp + ub)
        if bound <= spec.epsilon:
            return Certificate("certified", bound, known_fp + ub, known_fp, n, pop, cost, "bound<=epsilon", draws)
        if n >= pop or j >= spec.max_checkpoints:
            return Certificate("uncertified", bound, known_fp + ub, known_fp, n, pop, cost, "population exhausted", draws)
        batch = order[n : n + spec.batch]
        reqs = []
        for cid in batch:
            a = engine.point.get((ref.tier, cid))
            if a is None or not engine.costs.dispatchable(a) or a.key in engine.dispatched or a.key in engine.ledger.entries:
                return Certificate("uncertified", bound, known_fp + ub, known_fp, n, pop, cost, "reference action unavailable", draws)
            reqs.append(Request(a, "audit", "audit", engine.costs.call(a, len(batch))))
        if not all(engine.ledger.can_reserve("audit", r.predicted) for r in reqs) or sum(r.predicted for r in reqs) > engine.ledger.available("audit") + 1e-12:
            return Certificate("uncertified", bound, known_fp + ub, known_fp, n, pop, cost, "audit budget exhausted", draws)
        for r in reqs:
            engine.ledger.reserve(r.action.key, "audit", r.predicted, purpose="audit")
        engine.ledger.launch([r.action.key for r in reqs])
        for res in engine.executor.execute(reqs):
            engine.ledger.settle(res.request.action.key, res.charge)
            cost += res.charge
            y = None if res.q is None else ref.decide(res.q)
            draws.append({"cid": res.request.action.members[0], "y": y, "charge": res.charge})
            # invalid audit readouts are counted as false positives (conservative)
            hits += 1 if y in (None, 0) else 0
            n += 1
        j += 1
        risk = 6 * spec.delta / (pi * pi * j * j)
        _, hi = count_interval(pop, n, hits, 2 * risk)
        ub = hi
