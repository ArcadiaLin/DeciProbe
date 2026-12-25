"""T115. Calibration facts about fixed reference gates, never a table of this query's labels."""

from dataclasses import dataclass
from fractions import Fraction as F

from physical import Gate, Missing, count, exact, ordered

from .stats import Source


@dataclass(frozen=True)
class Histogram:
    key: str
    gate: Gate
    members: tuple[int, ...]  # original positions, in prompt order
    closed: int
    full: int  # includes charged gate failures
    witnesses: tuple[int, ...]  # S2 single-confirmation counts by prompt position
    missed: int  # sum of min(K, reference positives) - min(K, confirmed hits)
    cost_drift: F  # upper increase of the normalized fallback mean
    loss_drift: F  # upper increase of the normalized missed count

    def __post_init__(self):
        if type(self.key) is not str or not self.key.strip() or type(self.gate) is not Gate:
            raise ValueError("pair each histogram with a registered key and exact gate")
        for name in ("members", "witnesses"):
            object.__setattr__(self, name, tuple(count(x) for x in ordered(getattr(self, name))))
        if len(set(self.members)) != len(self.members) or len(self.members) < 2:
            raise ValueError("unique ordered group positions required")
        for value in (self.closed, self.full, self.missed):
            count(value)
        for shift in (self.cost_drift, self.loss_drift):
            if not 0 <= exact(shift) <= 1:
                raise ValueError("normalized transfer allowance must lie in [0,1]")

    @property
    def size(self):
        return self.closed + self.full + sum(self.witnesses)


@dataclass(frozen=True)
class Calibration:
    """External evidence for a preregistered family of T113 statistics.

    fixed=True covers the sampling plan and each projection of the observations,
    including K, tariff, fallback batching and the ordered confirmation charges.
    Source.basis supplies the sampling and transfer justification. A matching
    version and a histogram cannot establish how those choices were made.
    """

    source: Source
    version: str  # physical profile version
    protocol: str
    ref: int
    threshold: F
    tie_positive: bool
    k: int | None
    fixed: bool
    delta: F  # family-wise error probability
    bits: int
    histograms: tuple[Histogram, ...]

    def __post_init__(self):
        hist = ordered(self.histograms)
        if not hist or any(type(h) is not Histogram for h in hist):
            raise ValueError("supply a nonempty set of histograms or omit calibration")
        if len({(h.key, h.gate) for h in hist}) != len(hist):
            raise ValueError("one histogram per declared gate")
        object.__setattr__(self, "histograms", hist)
        if type(self.source) is not Source or not all(
            type(k) is str and k.strip() for k in (self.version, self.protocol)
        ):
            raise ValueError("scope and protocol required")
        count(self.ref)
        if self.k is not None:
            count(self.k)
        if (
            not 0 <= exact(self.threshold) <= 1
            or type(self.tie_positive) is not bool
            or type(self.fixed) is not bool
            or not 0 < exact(self.delta) < 1
            or not count(self.bits)
        ):
            raise ValueError("explicit protocol, family risk and dyadic precision required")

    @property
    def alpha(self):
        # Freeze multiplicity even for disabled, overpriced or unselected mechanisms.
        return F(self.delta) / (2 * len(self.histograms))

    def bind(self, board, frame):
        c = board.contract
        if self.fixed is not True or self.source.kind != "envelope":
            raise Missing(
                "B2 preregister sampling, K, gates, fallback batching and tariffs "
                "and supply a transfer guarantee"
            )
        if (
            self.source.scope != c.domain.identity
            or self.version != board.version
            or self.protocol != c.protocol
            or self.ref != c.ref
            or self.threshold != c.threshold
            or self.tie_positive != c.tie_positive
            or self.k != c.query.k
        ):
            raise Missing("B2 calibration scope, version, clipping or reference protocol mismatch")
        for h in self.histograms:
            request = frame.spec.get(h.key)
            if (
                request is None
                or not request.grouped
                or request.tier != self.ref
                or request.ids != h.members
                or h.gate not in request.gates
                or len(h.witnesses) != (len(request.ids) if request.kind == "S2" else 0)
            ):
                raise Missing("B2 calibration requires the same available ordered gate")
            if h.closed and (
                request.kind == "S1" and h.gate.cut == 0 or request.kind == "S2" and h.gate.cut == 1
            ):
                raise ValueError("gate cannot close under these thresholds")
            n = len(h.members)
            # Reference scores are in [0,1]. At two boundary conventions every
            # label is forced, including the one confirmed by an S2 witness.
            k = min(c.k, n)
            singles = sum(h.witnesses)
            minimum = 0
            maximum = k * h.closed + min(k, n - 1) * singles
            if c.threshold == 0 and c.tie_positive:
                minimum = maximum = k * h.closed + (k - min(k, 1)) * singles
            elif c.threshold == 1 and not c.tie_positive:
                maximum = 0
            if not minimum <= h.missed <= maximum:
                raise ValueError("clipped misses incompatible with reference confirmations")
        return {(h.key, h.gate): h for h in self.histograms}


@dataclass(frozen=True)
class Bound:
    size: int
    mean_fallback: F | None
    mean_missed: F | None
    fallback: F
    missed: F


def bound(data, h, full, single, k):
    """Reprice at the preregistered target tariff before bounding the mean."""
    from .sample_bounds import upper

    limit = max(full, *single) if single else full
    if h is None or not h.size:
        return Bound(0, None, None, F(limit), F(k))
    n = h.size
    fallback = h.full * full + sum(a * b for a, b in zip(h.witnesses, single, strict=True))

    def estimate(total, scale, drift):
        if not scale:
            return F()
        u = upper(n, F(total, scale), data.alpha, data.bits)
        return scale * min(F(1), u + drift)

    return Bound(
        n,
        F(fallback, n),
        F(h.missed, n),
        estimate(fallback, limit, h.cost_drift),
        estimate(h.missed, k, h.loss_drift),
    )


def summarize(board, key, gate, pairs, *, cost_drift, loss_drift):
    """Offline only. A pair contains an authorized gate read and all same-tier raw
    reference scores, in prompt order. Callers own protocol alignment and sampling.
    A gate failure is (), a missing pair must never be treated as a zero or dropped.
    """
    from .running import _observation

    f = board.frame()
    c = f.contract
    r = f.spec[key]
    if not r.grouped or gate not in r.gates or r.tier != c.ref:
        raise ValueError("use the frozen reference gate")
    positions = {v: i for i, v in enumerate(r.ids)}
    closed = full = missed = 0
    witnesses = [0] * len(r.ids) if r.kind == "S2" else []
    for raw, scores in pairs:
        if not _observation(r, raw, key in f.good, board.choice_error):
            raise ValueError("invalid calibration response")
        truth = {}
        for i, value in zip(r.ids, ordered(scores), strict=True):
            if not 0 <= exact(value) <= 1:
                raise ValueError("each calibrated group needs a complete paired reference")
            truth[i] = int(c.mapped(c.ref, i, value))
        owed = gate.expand(r.kind, r.ids, raw)
        if not owed:
            closed += 1
        elif owed == r.ids:
            full += 1
        else:
            witnesses[positions[owed[0]]] += 1
        missed += min(c.k, sum(truth.values())) - min(c.k, sum(truth[i] for i in owed))
    return Histogram(
        key, gate, r.ids, closed, full, tuple(witnesses), missed, cost_drift, loss_drift
    )
