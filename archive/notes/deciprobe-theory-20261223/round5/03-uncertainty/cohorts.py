"""T118. Reuse class-level calibration across target groups, quotas and stable tariffs."""

from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache

from physical import Gate, Missing, Request, count, exact, ordered

from .gate_data import Bound
from .sample_bounds import upper
from .stats import Source


@dataclass(frozen=True)
class Cell:
    # Branch is "closed", "full" (includes failures) or a zero-based witness position.
    branch: str | int
    positives: int
    confirmed: int
    frequency: int

    def __post_init__(self):
        if type(self.branch) is str:
            if self.branch not in ("closed", "full"):
                raise ValueError("use closed, full or a witness position")
        else:
            count(self.branch)
        if count(self.confirmed) > count(self.positives) or not count(self.frequency):
            raise ValueError("inconsistent paired group counts")


@dataclass(frozen=True)
class Transfer:
    key: str
    members: tuple[int, ...]
    tv: F

    def __post_init__(self):
        members = tuple(map(count, ordered(self.members)))
        if type(self.key) is not str or not self.key.strip() or not 0 <= exact(self.tv) <= 1:
            raise ValueError("supply target key and a uniform total variation allowance")
        if len(set(members)) != len(members) or len(members) < 2:
            raise ValueError("ordered physical target members required")
        object.__setattr__(self, "members", members)


@dataclass(frozen=True)
class Cohort:
    name: str
    kind: str
    gate: Gate
    cells: tuple[Cell, ...]
    targets: tuple[Transfer, ...]
    basis: str  # warrant for transport over every eligible target, conditional on public inputs

    def __post_init__(self):
        if (
            self.kind not in ("S1", "S2")
            or type(self.gate) is not Gate
            or not all(type(s) is str and s.strip() for s in (self.name, self.basis))
        ):
            raise ValueError("name the cohort and justify its target assignments")
        cs, ts = ordered(self.cells), ordered(self.targets)
        if (
            not ts
            or any(type(t) is not Transfer for t in ts)
            or any(type(x) is not Cell for x in cs)
        ):
            raise ValueError("supply cohort cells and at least one target")
        object.__setattr__(self, "cells", cs)
        object.__setattr__(self, "targets", ts)
        n = self.width
        if any(len(t.members) != n for t in ts):
            raise ValueError("a cohort must preserve group arity")
        seen = set()
        for x in cs:
            j, t, h = x.branch, x.positives, x.confirmed
            if (j, t, h) in seen or t > n:
                raise ValueError("duplicate cell or too many positives")
            seen.add((j, t, h))
            if j == "closed":
                if h or self.gate.cut == (0 if self.kind == "S1" else 1):
                    raise ValueError("impossible closed-group observation")
            elif j == "full":
                if h != t:
                    raise ValueError("full verification must preserve all reference hits")
            elif self.kind != "S2" or j >= n or h > 1 or t - h >= n:
                raise ValueError("impossible witness event")

    @property
    def width(self):
        return len(self.targets[0].members)

    @property
    def categories(self):
        return 1 if self.kind == "S1" else 1 + self.width

    @property
    def tests(self):
        return (1 << self.categories) - 1 + self.width


def concave_upper(n, k, alpha, bits):
    """Concavity-preserving dyadic upper bound, within 2^-bits of the KL root."""
    if count(k) > count(n) or not count(bits):
        raise ValueError("require integer successes and precision")
    t = bits + (n * n // 4).bit_length()
    return min(F(1), upper(n, k, alpha, t) + F(k * (n - k), 1 << t))


def layer_bound(fees, counts, limit):
    """Compute support over simultaneous subset caps by descending price."""
    if len(fees) != len(counts):
        raise ValueError("one charge per response category")
    rates = sorted(zip(fees, counts, strict=True), reverse=True)
    accumulated = 0
    value = F()
    for i, (price, n) in enumerate(rates):
        accumulated += count(n)
        next_price = rates[i + 1][0] if i + 1 < len(rates) else 0
        if count(price) > next_price:
            value += (price - next_price) * limit(accumulated)
    return value


@dataclass(frozen=True)
class Transferred(Bound):
    cohort: str
    tv: F


@dataclass(frozen=True)
class _Projection:
    name: str
    tv: F
    size: int
    counts: tuple
    k: int
    missed: int
    cap: object

    def bound(self, full, single, k):
        if self.k != k:
            raise ValueError("quota changed after binding")
        fees = (full, *single)
        expense = sum(n * v for n, v in zip(self.counts, fees, strict=True))
        n = self.size

        def limit(total):
            return min(F(1), self.cap(n, total, True) + self.tv)

        loss = k * min(F(1), self.cap(n, F(self.missed, k), False) + self.tv) if k else F()
        return Transferred(
            n,
            F(expense, n) if n else None,
            F(self.missed, n) if n else None,
            layer_bound(fees, self.counts, limit),
            loss,
            self.name,
            self.tv,
        )


@dataclass(frozen=True)
class Pooled:
    source: Source
    version: str
    protocol: str
    ref: int
    threshold: F
    tie_positive: bool
    fixed: bool
    delta: F
    bits: int
    cohorts: tuple[Cohort, ...]

    def __post_init__(self):
        cs = ordered(self.cohorts)
        if not cs or any(type(s) is not Cohort for s in cs) or len({s.name for s in cs}) != len(cs):
            raise ValueError("provide a frozen, distinctly named cohort family")
        object.__setattr__(self, "cohorts", cs)
        if type(self.source) is not Source or not all(
            type(s) is str and s.strip() for s in (self.version, self.protocol)
        ):
            raise ValueError("name the source, profile and frozen protocol")
        count(self.ref)
        if (
            not 0 <= exact(self.threshold) <= 1
            or type(self.tie_positive) is not bool
            or type(self.fixed) is not bool
            or not 0 < exact(self.delta) < 1
            or not count(self.bits)
        ):
            raise ValueError(
                "explicit clipping protocol, risk, precision and registration required"
            )

    @property
    def alpha(self):
        return F(self.delta) / sum(c.tests for c in self.cohorts)

    def bind(self, board, frame):
        c = board.contract
        if not self.fixed or self.source.kind != "envelope":
            raise Missing("B2 preregister cohort laws, thresholds, sampling and transfer envelopes")
        if (
            self.source.scope,
            self.version,
            self.protocol,
            self.ref,
            self.threshold,
            self.tie_positive,
        ) != (c.domain.identity, board.version, c.protocol, c.ref, c.threshold, c.tie_positive):
            raise Missing("B2 different cohort protocol, scope or device")
        result = {}
        alpha = self.alpha

        @cache
        def cap(n, total, categorical):
            f = concave_upper if categorical else upper
            return f(n, total, alpha, self.bits)

        for cohort in self.cohorts:
            forced = (
                cohort.width
                if c.threshold == 0 and c.tie_positive
                else 0
                if c.threshold == 1 and not c.tie_positive
                else None
            )
            if forced is not None and any(row.positives != forced for row in cohort.cells):
                raise ValueError("reference endpoint contradicts the cohort")
            k = min(c.k, cohort.width)
            counts = [0] * cohort.categories
            size = missed = 0
            for x in cohort.cells:
                if x.branch != "closed":
                    counts[0 if x.branch == "full" else 1 + x.branch] += x.frequency
                missed += x.frequency * (min(k, x.positives) - min(k, x.confirmed))
                size += x.frequency
            for t in cohort.targets:
                key = t.key, cohort.gate
                if key in result:
                    raise ValueError("at most one transfer law per target gate")
                r = frame.spec.get(t.key)
                if (
                    r is None
                    or r.kind != cohort.kind
                    or r.tier != c.ref
                    or r.ids != t.members
                    or cohort.gate not in r.gates
                ):
                    raise Missing("B2 target must preserve gate, reference and ordered members")
                result[key] = _Projection(cohort.name, t.tv, size, tuple(counts), k, missed, cap)
        return result


def summarize(kind, width, gate, pairs, *, threshold, tie_positive, choice_error=0):
    """Offline paired calibration only. Pairs use the frozen prompt order.

    Return counts with no identity or score. A charged gate failure is (), distinct
    from an absent observation. Every gate needs its complete calibration reference.
    """
    from .running import _observation

    if (
        kind not in ("S1", "S2")
        or count(width) < 2
        or type(gate) is not Gate
        or not 0 <= exact(threshold) <= 1
        or type(tie_positive) is not bool
        or not 0 <= exact(choice_error) < 1
    ):
        raise ValueError("supply the exact group and reference protocol")
    r = Request("offline", kind, tuple(range(width)), gates=(gate,))
    hist = Counter()
    for raw, scores in pairs:
        scores = tuple(map(exact, ordered(scores)))
        if (
            not _observation(r, raw, False, choice_error)
            or len(scores) != width
            or any(not 0 <= x <= 1 for x in scores)
        ):
            raise ValueError("complete reference scores and a valid gate event required")
        bits = tuple(x > threshold or (x == threshold and tie_positive) for x in scores)
        owed = gate.expand(kind, r.ids, raw)
        branch = "closed" if not owed else "full" if owed == r.ids else owed[0]
        hist[branch, sum(bits), sum(bits[j] for j in owed)] += 1
    return tuple(Cell(*key, hist[key]) for key in sorted(hist, key=lambda k: (str(k[0]), *k[1:])))
