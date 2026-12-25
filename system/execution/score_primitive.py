"""S4 entity materialization with explicit composite evidence and capped S0 repair."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from heapq import nlargest, nsmallest
from itertools import accumulate
from math import fsum, inf, isclose, isfinite, nextafter
from numbers import Real
from typing import Literal

import numpy as np

from system.contract.compiler import Problem, UnsupportedContract
from system.dm.gates import readout
from system.dm.records import ActionSpec, Observation
from system.physical.batching import ordered_batches
from system.physical.tuning import LocalAccounts, exact, nonnegative
from system.physical.waves import Prices
from system.statistics.calibration import ReferenceProtocol, logit, platt

DECLARED_SEMANTICS = ("entity_keys", "ordinal_scale", "comparison")


@dataclass(frozen=True)
class ScoreClause:
    """Bind the same scale on both sides and explicitly opt into composed evidence."""

    predicate: str
    protocol: str
    entity_keys: tuple[str, str]
    ordinal_scale: tuple[str, ...]
    comparison: Literal["gt", "same", "opposite"]
    polarity: tuple[int, ...] = ()
    accept_composed: bool = False

    def __post_init__(self):
        levels = self.ordinal_scale
        if (
            not all(isinstance(x, tuple) for x in (self.entity_keys, levels, self.polarity))
            or not all(
                isinstance(s, str) and s
                for s in (self.predicate, self.protocol, *self.entity_keys, *levels)
            )
            or len(self.entity_keys) != 2
            or len(levels) < 2
            or len(set(levels)) != len(levels)
            or self.comparison not in ("gt", "same", "opposite")
            or type(self.accept_composed) is not bool
        ):
            raise ValueError("incomplete S4 semantics")
        _relation(len(levels), self.comparison, self.polarity)


def _relation(n, comparison, polarity):
    if comparison == "gt":
        if polarity:
            raise ValueError("ordered comparison uses the scale itself")
    elif comparison in ("same", "opposite"):
        if polarity:
            if (
                len(polarity) != n
                or not {-1, 1} <= set(polarity) <= {-1, 0, 1}
                or any(type(x) is not int for x in polarity)
            ):
                raise ValueError("declare both poles and optional unresolved levels")
        elif comparison == "opposite" and n != 2:
            raise ValueError("opposition on a nonbinary scale needs an explicit polarity")
    else:
        raise ValueError("unknown comparison")


def _distribution(dist, n):
    if (
        not isinstance(dist, (tuple, list, np.ndarray))
        or (isinstance(dist, np.ndarray) and dist.ndim != 1)
        or len(dist) != n
        or not all(isinstance(x, Real) and not isinstance(x, bool) and 0 <= x <= 1 for x in dist)
        or not isclose(fsum(dist), 1, abs_tol=1e-8)
    ):
        raise ValueError("invalid level distribution")
    return tuple(x / fsum(dist) for x in dist)


def pair_score(dist_a, dist_b, comparison="gt", *, polarity=()) -> float:
    """Product feature, not a certificate of conditional independence."""
    n = len(dist_a)
    if n < 2:
        raise ValueError("need at least two levels")
    _relation(n, comparison, polarity)
    a, b = _distribution(dist_a, n), _distribution(dist_b, n)
    if comparison == "gt":
        value = fsum(x * fsum(b[:j]) for j, x in enumerate(a))
    elif not polarity:
        same = fsum(x * y for x, y in zip(a, b, strict=True))
        value = same if comparison == "same" else 1 - same
    else:
        sign = 1 if comparison == "same" else -1
        value = fsum(
            x * y
            for i, x in enumerate(a)
            for j, y in enumerate(b)
            if polarity[i] * polarity[j] == sign
        )
    return min(1.0, max(0.0, value))


def _feature(clause, a, b):
    return pair_score(a, b, clause.comparison, polarity=clause.polarity)


@dataclass(frozen=True)
class CalibrationPair:
    candidate: str
    left: tuple[float, ...]
    right: tuple[float, ...]
    direct: float
    reference: float


@dataclass(frozen=True)
class ScoreMap:
    clause: ScoreClause
    tier: str
    reference: ReferenceProtocol
    provenance: str
    count: int
    pair_ab: tuple[float, float]
    direct_ab: tuple[float, float]
    disagreement: float

    def __post_init__(self):
        if (
            not self.tier
            or not self.provenance
            or type(self.count) is not int
            or self.count <= 0
            or not 0 <= self.disagreement <= 1
            or any(
                not isinstance(x, tuple) or len(x) != 2 or not all(map(isfinite, x))
                for x in (self.pair_ab, self.direct_ab)
            )
        ):
            raise ValueError("invalid S4 calibration")

    def direct(self, q):
        return (
            self.reference.decide(q)
            if self.tier == self.reference.tier
            else platt(q, *self.direct_ab)
        )

    def recover(self, a, b):
        x = platt(_feature(self.clause, a, b), *self.pair_ab)
        return x if self.tier == self.reference.tier else self.direct(x)


def fit_score_map(
    clause: ScoreClause,
    tier: str,
    reference: ReferenceProtocol,
    rows: Iterable[CalibrationPair],
    *,
    split: str,
    provenance: str,
    fit_logistic: Callable,
) -> ScoreMap:
    """Fit to same-tier direct scores, then to the reference event on authorized pairs."""
    if split != "cal":
        raise PermissionError("fit only on authorized calibration pairs")
    rows = list(rows)
    if not rows or len({r.candidate for r in rows}) != len(rows):
        raise ValueError("missing or duplicate calibration pairs")
    raw, direct, truth = [], [], []
    for r in rows:
        if (
            not r.candidate
            or len(r.left) != len(clause.ordinal_scale)
            or not 0 <= r.direct <= 1
            or not 0 <= r.reference <= 1
            or (tier == reference.tier and r.direct != r.reference)
        ):
            raise ValueError("invalid or unmatched calibration pair")
        raw.append(_feature(clause, r.left, r.right))
        direct.append(r.direct)
        truth.append(reference.decide(r.reference))
    if len(set(truth)) < 2 or len(set(raw)) < 2 or len(set(direct)) < 2:
        raise ValueError("insufficient calibration support")

    def fit(x, y):
        return tuple(map(float, fit_logistic(np.array(list(map(logit, x))), np.array(y))))

    pair_ab = fit(raw, truth if tier == reference.tier else direct)
    direct_ab = (1.0, 0.0) if tier == reference.tier else fit(direct, truth)
    disagreements = sum(
        reference.decide(platt(x, *pair_ab)) != reference.decide(y)
        for x, y in zip(raw, direct, strict=True)
    )
    return ScoreMap(
        clause,
        tier,
        reference,
        provenance,
        len(rows),
        pair_ab,
        direct_ab,
        disagreements / len(rows),
    )


@dataclass(frozen=True)
class Pair:
    left: str
    right: str
    direct: ActionSpec


@dataclass(frozen=True)
class ScoreTerms:
    margin: float
    uncertainty: float
    maximum_disagreement: float
    width: int = 32

    def __post_init__(self):
        if (
            not all(0 <= x <= 1 for x in (self.margin, self.uncertainty, self.maximum_disagreement))
            or type(self.width) is not int
            or not 1 <= self.width <= 64
        ):
            raise ValueError("invalid S4 thresholds or width")


@dataclass(frozen=True)
class Hold:
    entity: Fraction
    residual: Fraction

    @property
    def total(self):
        return self.entity + self.residual


def chunks(queue, width):
    return [tuple(queue[i : i + width]) for i in range(0, len(queue), width)]


def wave_bill(batch, prices):
    return sum((exact(prices(a, len(batch))) for a in batch), Fraction())


def residual_hold(direct, limit, prices, width):
    """Bound every subset by a feasible full-width packing and at most one tail."""
    if (
        type(limit) is not int
        or not 0 <= limit <= len(direct)
        or type(width) is not int
        or not 1 <= width <= 64
    ):
        raise ValueError("invalid residual limit or width")
    if not limit:
        return Fraction()
    # Tighten the tail by bounding its *premium*, not charging for it twice.
    rows = [prices.integer_row(a, 1 << 96, width) for a in direct]
    main = sum(nlargest(limit, (r[-1] for r in rows)))
    premium = max(
        (
            sum(nlargest(t, (max(0, r[t - 1] - r[-1]) for r in rows)))
            for t in range(1, min(limit + 1, width))
        ),
        default=0,
    )
    return Fraction(main + premium, 1 << 96)


@dataclass(frozen=True)
class RepairCurve:
    """Bounds at each exact repair count, before adding the entity charge.

    Every queue costs at least best_lower and has a packing no dearer
    than upper. The first k request keys in expensive_first witness a
    cost of at least worst_lower[k] under *every* legal packing.
    """

    upper: tuple[Fraction, ...]
    best_lower: tuple[Fraction, ...]
    worst_lower: tuple[Fraction, ...]
    expensive_first: tuple[str, ...]

    def hold(self, limit):
        if type(limit) is not int or not 0 <= limit < len(self.upper):
            raise ValueError("invalid repair count")
        return max(self.upper[: limit + 1])

    def compare(self, entity, baseline):
        """Report strict saving against a fixed direct bill, including ties as failures."""
        room = nonnegative(baseline) - nonnegative(entity)
        n = len(self.upper)
        unsafe = next((k for k, v in enumerate(self.upper) if v >= room), n)
        witness = next((k for k, v in enumerate(self.worst_lower) if v >= room), None)
        # Nonmonotone tariffs can make a longer queue cheaper. Require a whole suffix.
        last_possible = max((k for k, v in enumerate(self.best_lower) if v < room), default=-1)
        return {
            "guaranteed_through": None if unsafe == 0 else unsafe - 1,
            "counterexample_count": witness,
            "no_saving_from": last_possible + 1 if last_possible + 1 < n else None,
        }


def repair_curve(direct, prices) -> RepairCurve:
    """Preflight at all counts under the same 1..64 waves as ordered_batches."""
    direct = tuple(direct)
    n = len(direct)
    if (
        len({a.key for a in direct}) != n
        or len({a.tier for a in direct}) > 1
        or any(a.kind != "S0" or not a.key for a in direct)
    ):
        raise ValueError("require distinct single-tier direct repairs")
    scale = 1 << 96
    rows = [prices.integer_row(a, scale, 64) for a in direct]
    floors = [min(r) for r in rows]
    keys = tuple(direct[i].key for i in sorted(range(n), key=lambda i: -floors[i]))
    top = list(accumulate(sorted((r[-1] for r in rows), reverse=True), initial=0))
    premium = [0]
    minimum = [0]
    for w in range(1, min(64, n) + 1):
        premium.append(sum(nlargest(w, (max(0, r[w - 1] - r[-1]) for r in rows))))
        minimum.append(sum(nsmallest(w, (r[w - 1] - x for r, x in zip(rows, floors, strict=True)))))
    # Relax the disjointness of the cheapest premiums across successive waves.
    extra = [0]
    for k in range(1, n + 1):
        extra.append(min(extra[k - w] + minimum[w] for w in range(1, min(64, k) + 1)))

    def lower(reverse):
        costs = accumulate(sorted(floors, reverse=reverse), initial=0)
        return tuple(Fraction(x + extra[k], scale) for k, x in enumerate(costs))

    return RepairCurve(
        tuple(Fraction(x + premium[k % 64], scale) for k, x in enumerate(top)),
        lower(False),
        lower(True),
        keys,
    )


def _request(action, kind, tier):
    if (
        not action.key
        or not action.fingerprint
        or action.bucket
        or action.group_key
        or action.k
        or (kind == "S4" and action.members != ())
        or (kind == "S0" and action.entity_key)
        or action.kind != kind
        or action.tier != tier
        or not 0 < action.tokens < 32768
    ):
        raise ValueError("wrong, missing or out-of-context request")


class ScoreSession:
    """One query and scoring scope. All calls are replay-priced at actual width.

    Each extension covers fresh pairs. Existing entity observations and failures
    are reused across extensions. No inference on a pair mutates a level vector.
    """

    def __init__(
        self,
        problem: Problem,
        clause: ScoreClause,
        calibration: ScoreMap,
        terms: ScoreTerms,
        prices: Prices,
        read: Callable[[tuple[ActionSpec, ...]], tuple[Observation, ...]],
    ):
        if (
            problem.query.op != "join"
            or not clause.accept_composed
            or problem.contract.evidence != "any_direct"
            or not problem.may_close
            or problem.contract.risk != "expected"
            or problem.query.has_floor
            or problem.minimize
        ):
            raise UnsupportedContract("S4 requires an explicit composed-evidence Join extension")
        if calibration.clause != clause or calibration.reference != problem.query.reference:
            raise ValueError("stale score or reference scope")
        self.problem, self.clause, self.calibration = problem, clause, calibration
        self.terms, self.prices, self.read = terms, prices, read
        self.book = LocalAccounts(problem.query.budgets)
        self.entities = {}
        self.calls = {}
        self.evidence = {}
        self.unresolved = {}
        self.completed = set()
        self._keys = set()
        self._fingerprints = set()
        self.waves = []
        self.closed = False

    @property
    def enabled(self):
        return self.calibration.disagreement <= self.terms.maximum_disagreement

    def _plan(self, pairs, scores, limit):
        if self.closed or not pairs:
            raise ValueError("closed session or empty block")
        tier = self.calibration.tier
        if self.problem.full and limit != len(pairs):
            raise UnsupportedContract("logical coverage must allow all-ambiguous recovery")
        need = set()
        names = set()
        for c, pair in pairs.items():
            a = pair.direct
            _request(a, "S0", tier)
            if (
                not c
                or c in self.completed
                or a.members != (c,)
                or not pair.left
                or not pair.right
                or pair.left == pair.right
            ):
                raise ValueError("invalid or repeated pair")
            need.update((pair.left, pair.right))
        new = []
        if self.enabled:
            for e in sorted(need):
                a = scores.get(e)
                if a is not None:
                    _request(a, "S4", tier)
                    if a.entity_key != e:
                        raise ValueError("wrong entity")
                    if e in self.calls and self.calls[e].fingerprint != a.fingerprint:
                        raise ValueError("changed entity request")
                    if e not in self.calls:
                        new.append(a)
        direct = [p.direct for p in pairs.values()]
        for a in new + direct:
            if a.key in names or a.key in self._keys or a.fingerprint in self._fingerprints:
                raise ValueError("aliased physical request")
            names.add(a.key)
        if len({a.fingerprint for a in new + direct}) != len(names):
            raise ValueError("duplicate physical fingerprint")
        batches = chunks(new, self.terms.width)
        entity = sum((wave_bill(b, self.prices) for b in batches), Fraction())
        residual = residual_hold(direct, limit, self.prices, self.terms.width)
        # Keep the inexpensive quote when it fits. Before rejecting, try the
        # exact-count envelope over all widths supported by the repair DP.
        if limit and entity <= self.book.available("exec") < entity + residual:
            residual = min(residual, repair_curve(direct, self.prices).hold(limit))
        return batches, Hold(entity, residual)

    def quote(self, pairs: Mapping[str, Pair], scores: Mapping[str, ActionSpec], limit: int):
        return self._plan(pairs, scores, limit)[1]

    def _wave(self, batch):
        fee = wave_bill(batch, self.prices)
        self.waves.append((tuple(a.key for a in batch), fee))
        self._keys.update(a.key for a in batch)
        self._fingerprints.update(a.fingerprint for a in batch)
        obs = tuple(self.read(batch))
        if len(batch) != len(obs) or any(
            a.key != o.key or o.card_seconds is not None for a, o in zip(batch, obs, strict=True)
        ):
            raise ValueError("inconsistent paid replay batch")
        return zip(batch, obs, strict=True)

    def _recover(self, pair):
        x, y = self.entities.get(pair.left), self.entities.get(pair.right)
        if not self.enabled:
            return "misaligned", None
        if x is None or y is None:
            return "missing", None
        clause = self.clause
        if clause.polarity:
            known = [i for i, v in enumerate(clause.polarity) if v]
            ambiguity = 1 - fsum(x[i] for i in known) * fsum(y[i] for i in known)
        elif clause.comparison == "gt":
            ambiguity = pair_score(x, y, "same")
        else:
            ambiguity = 1 - max(x) * max(y)
        p = self.calibration.recover(x, y)
        if (
            ambiguity > self.terms.uncertainty
            or abs(p - self.problem.threshold) <= self.terms.margin
        ):
            return "ambiguous", None
        return "composed", p

    def extend(
        self, pairs: Mapping[str, Pair], scores: Mapping[str, ActionSpec], limit: int
    ) -> Hold:
        batches, hold = self._plan(pairs, scores, limit)
        start = len(self.waves)
        key = f"score-block/{len(self.completed)}"
        self.book.reserve(key, "exec", hold.total)
        try:
            for batch in batches:
                for a, o in self._wave(batch):
                    self.calls[a.entity_key] = a
                    dist = None
                    if not (o.invalid or o.overflow or o.error):
                        try:
                            dist = _distribution(o.probabilities, len(self.clause.ordinal_scale))
                        except ValueError:
                            pass
                    self.entities[a.entity_key] = dist
            queue = []
            for c, pair in pairs.items():
                reason, p = self._recover(pair)
                if p is None:
                    self.unresolved[c] = reason
                    queue.append(pair.direct)
                else:
                    self.evidence[c] = (reason, p)
            queue = queue[:limit]
            # The packing in the proof is feasible. Check the exact chosen bill
            # against that bound before dispatch, even at a rounding boundary.
            plan = ordered_batches(queue, self.prices, nextafter(float(hold.residual), inf))
            cuts = []
            pos = 0
            for width in plan.widths:
                cuts.append(tuple(queue[pos : pos + width]))
                pos += width
            if pos != len(queue) or sum(wave_bill(b, self.prices) for b in cuts) > hold.residual:
                raise RuntimeError("uncovered verification queue")
            for batch in cuts:
                for a, o in self._wave(batch):
                    c = a.members[0]
                    obs = readout(a, o)
                    if obs is None:
                        self.unresolved[c] = "failed_s0"
                    else:
                        self.unresolved.pop(c)
                        self.evidence[c] = ("direct", self.calibration.direct(obs[1]))
            self.completed.update(pairs)
        except Exception:
            self.closed = True
            raise
        finally:
            self.book.settle(key, sum((fee for _, fee in self.waves[start:]), Fraction()))
        return hold

    def freeze(self, domain):
        if self.closed or self.book.holds or self.book.overrun:
            raise RuntimeError("failed or already frozen session")
        domain = set(domain)
        if not self.completed <= domain:
            raise ValueError("results outside candidate domain")
        self.closed = True
        ranked = sorted(
            (-self.problem.gain(p), c)
            for c, (_, p) in self.evidence.items()
            if self.problem.gain(p) >= 0
        )
        return {
            "returned": tuple(c for _, c in ranked[: self.problem.cardinality.k]),
            "complete": not self.problem.full or domain == self.evidence.keys(),
            "unresolved": dict(self.unresolved),
            "unprocessed": sorted(domain - self.completed),
            "gpu_s": self.book.settled["exec"],
        }
