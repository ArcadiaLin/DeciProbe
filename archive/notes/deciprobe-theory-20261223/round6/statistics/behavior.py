"""Per-candidate, valid-S0 conditional estimates and exact local price boundaries.

The scorer takes a frozen calibration catalog. It never sees an execution backend.
The same posterior used by the controller must be supplied for a re-check.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise, product
from math import inf, isfinite, nextafter
from numbers import Real

from system.v2.catalog import Catalog
from system.v2.contract import ReferenceProtocol
from system.v2.utility import g, logit, platt, sigmoid

Theta = tuple[float, float] | None
Samples = tuple[tuple[float, ...], tuple[float, ...]]  # indexed by Y
Interval = tuple[Fraction, Fraction | None]


class MissingEvidence(ValueError):
    """An unsupported route must not be priced as a perfect or independent model."""


@dataclass(frozen=True, slots=True)
class Gain:
    """Signed changes for one candidate, with the opportunity cost already deducted."""

    gain: float
    delta_tp: float
    delta_fp: float
    delta_slots: float
    accept_y1: float
    accept_y0: float
    was_in: bool
    threshold: float
    source: str
    n1: int
    n0: int
    accept_mass: float
    admit_p: float
    bayes_binary_gain: float
    unique_admitted_rank: float | None = None


def _number(x: Real, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x):
        raise ValueError(f"invalid {name}")
    return float(x)


def _prob(x: Real, name: str) -> float:
    p = _number(x, name)
    if not 0 <= p <= 1:
        raise ValueError(f"invalid {name}")
    return p


def _weights(A, F, mu):
    A, F, mu = _number(A, "A"), _number(F, "F"), _number(mu, "mu")
    if A <= 0 or F < 0 or not 0 <= mu <= A or not isfinite(A + F):
        raise ValueError("require finite A + F, A > 0, F >= 0, 0 <= mu <= A")
    return A, F, mu


def _offset(theta: Theta, reference: bool) -> Theta:
    if theta is None:
        return None
    da, db = theta
    da, db = _number(da, "MAP slope"), _number(db, "MAP intercept")
    if da <= -1:
        raise ValueError("MAP must preserve score order")
    if reference:
        if da != 0 or db != 0:
            raise ValueError("reference decisions cannot be recalibrated")
        return None
    return da, db


def _map(p0: float, theta: Theta) -> float:
    if theta is None:
        return p0
    da, db = theta
    return sigmoid((1.0 + da) * logit(p0) + db)


def _samples(row) -> Samples:
    def scores(y):
        return tuple(sorted(_prob(v, "calibrated score") for v in row.get(y, ())))

    return scores(0), scores(1)


@dataclass(frozen=True, slots=True)
class _Paired:
    edges: tuple[float, ...]
    bins: tuple[Samples, ...]
    pooled: Samples


class Behavior:
    """Freeze the S0 projection of a V2 Catalog. Zero-mass classes need no evidence."""

    def __init__(self, catalog: Catalog, *, min_n: int = 1, allow_pool: bool = False):
        if type(min_n) is not int or min_n < 1 or type(allow_pool) is not bool:
            raise ValueError("min_n must be a positive integer and allow_pool boolean")
        catalog.validate_sources()
        if catalog.notes.get("split", "cal") != "cal":
            raise ValueError("estimates require a cal catalog")
        if set(catalog.reference) != {"tier", "threshold", "protocol", "tie_rule"}:
            raise ValueError("incomplete or unexpected reference protocol")
        self.reference = ref = ReferenceProtocol(**catalog.reference)
        _prob(ref.threshold, "reference threshold")
        if not ref.protocol or ref.tie_rule not in {"ge", "gt"}:
            raise ValueError("invalid reference protocol")
        if ref.tier not in catalog.tiers or len(set(catalog.tiers)) != len(catalog.tiers):
            raise ValueError("invalid tier order")
        self.tiers = tuple(sorted(catalog.tiers, key=lambda t: t == ref.tier))
        self.version = catalog.version
        self.min_n = min_n
        self.allow_pool = allow_pool
        self._platt = {
            t: (_number(a, "Platt slope"), _number(b, "Platt intercept"))
            for t, (a, b) in catalog.platt.items()
        }
        self._signal = {t: _samples(row) for t, row in catalog.signal.items() if t != ref.tier}
        self._pairs: dict[tuple[str, str], _Paired] = {}
        for key, table in catalog.transitions.items():
            edges = tuple(_number(x, "transition edge") for x in table.edges)
            if (
                len(edges) < 2
                or len(edges) != len(table.hi) + 1
                or edges[0] > 0
                or edges[-1] < 1
                or any(x >= y for x, y in pairwise(edges))
            ):
                raise ValueError(f"invalid transition bins for {key}")
            self._pairs[key] = _Paired(
                edges, tuple(_samples(row) for row in table.hi), _samples(table.pooled)
            )

    def posterior(self, tier: str, raw: float, *, theta: Theta = None) -> float:
        """Probability after an already paid, valid direct response (as in EvidenceStore)."""
        if tier not in self.tiers:
            raise MissingEvidence(f"unregistered tier: {tier}")
        raw = _prob(raw, "paid S0 response")
        ref = tier == self.reference.tier
        theta = _offset(theta, ref)
        if ref:
            return float(self.reference.decide(raw))
        if tier not in self._platt:
            raise MissingEvidence(f"missing Platt mapping for {tier}")
        return _map(platt(raw, *self._platt[tier]), theta)

    def scan(
        self,
        tier: str,
        pi: float,
        A: float,
        F: float,
        mu: float = 0.0,
        *,
        theta: Theta = None,
        win_ties: bool = True,
    ) -> Gain:
        """An unseen item is initially ineligible. pi is its current reference prior."""
        return self._gain(tier, _prob(pi, "pi"), *_weights(A, F, mu), theta, False, win_ties, None)

    def upgrade(
        self,
        lo: str,
        hi: str,
        frozen: float,
        posterior: float,
        A: float,
        F: float,
        mu: float = 0.0,
        *,
        theta: Theta = None,
        eligible: bool = True,
        was_in: bool | None = None,
        win_ties: bool = True,
    ) -> Gain:
        """Condition on the frozen low score, then mix by the current paid posterior."""
        if lo not in self.tiers or hi not in self.tiers:
            raise MissingEvidence(f"unregistered transition: {lo}->{hi}")
        if self.tiers.index(lo) >= self.tiers.index(hi):
            raise ValueError("an upgrade requires increasing evidence priority")
        p, p0 = _prob(posterior, "posterior"), _prob(frozen, "frozen score")
        A, F, mu = _weights(A, F, mu)
        if type(eligible) is not bool or (was_in is not None and type(was_in) is not bool):
            raise ValueError("invalid eligibility or membership")
        if was_in is None:
            was_in = eligible and (g(p, A, F) >= mu if win_ties else g(p, A, F) > mu)
        if was_in and not eligible:
            raise ValueError("ineligible member cannot be returned")
        return self._gain(hi, p, A, F, mu, theta, was_in, win_ties, (lo, p0))

    def _gain(self, tier, p, A, F, mu, theta, was_in, win_ties, low):
        if tier not in self.tiers:
            raise MissingEvidence(f"unregistered tier: {tier}")
        if type(win_ties) is not bool:
            raise ValueError("win_ties must be boolean")
        ref = tier == self.reference.tier
        theta = _offset(theta, ref)
        if ref:
            source = "reference"
            n0 = n1 = 0
            h, f = float(win_ties or A > mu), float(win_ties and -F == mu)
            extrema = ([A] if h and p else []) + ([-F] if f and p < 1 else [])
        else:
            if tier not in self._platt:
                raise MissingEvidence(f"missing Platt mapping for {tier}")
            if low is None:
                if tier not in self._signal:
                    raise MissingEvidence(f"missing S0 signal for {tier}")
                source, rows, pool = "signal", self._signal[tier], None
            else:
                lo, frozen = low
                if (lo, tier) not in self._pairs:
                    raise MissingEvidence(f"no paired evidence for {lo}->{tier}")
                table = self._pairs[lo, tier]
                j = min(len(table.bins) - 1, bisect_right(table.edges, frozen) - 1)
                source, rows, pool = f"pair:{j}", table.bins[j], table.pooled

            def value(score):
                return g(_map(score, theta), A, F)

            # Compare the actual binary64 margin, including MAP clipping and ties.
            search = bisect_left if win_ties else bisect_right
            rates = []
            extrema = []
            for y, weight in ((0, 1.0 - p), (1, p)):
                xs = rows[y]
                if weight > 0 and len(xs) < self.min_n:
                    if self.allow_pool and pool is not None and len(pool[y]) >= self.min_n:
                        source += f"+pool_y{y}"
                        xs = pool[y]
                    else:
                        raise MissingEvidence(
                            f"{tier} {source} y={y}: {len(xs)} values, need {self.min_n}"
                        )
                n = len(xs)
                first = search(xs, mu, key=value)
                rates.append(((n - first) / n if n else 0.0, n))
                if weight > 0 and first < n:
                    extrema.extend((value(xs[first]), value(xs[-1])))
            (f, n0), (h, n1) = rates

        tp, fp = p * h, (1 - p) * f
        mass = tp + fp
        dtp, dfp = p * (h - was_in), (1 - p) * (f - was_in)
        gain = (A - mu) * dtp - (F + mu) * dfp
        positive = (A - mu) * tp - (F + mu) * fp
        negative = (A - mu) * p * (1 - h) - (F + mu) * (1 - p) * (1 - f)
        bayes = max(0.0, positive) + max(0.0, negative) - was_in * (g(p, A, F) - mu)
        return Gain(
            gain,
            dtp,
            dfp,
            dtp + dfp,
            h,
            f,
            was_in,
            (F + mu) / (A + F),
            source,
            n1,
            n0,
            mass,
            tp / mass if mass else 0.0,
            bayes,
            extrema[0] if extrema and min(extrema) == max(extrema) else None,
        )


def _rational(x: Real) -> Fraction:
    if isinstance(x, bool) or not isinstance(x, Real):
        raise TypeError("invalid plan coefficient")
    try:
        # Preserve binary64 inputs exactly and avoid fixed-width NumPy arithmetic.
        num, den = (
            x.as_integer_ratio() if hasattr(x, "as_integer_ratio") else (x.numerator, x.denominator)
        )
        return Fraction(int(num), int(den))
    except (AttributeError, OverflowError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("expected a finite plan coefficient") from exc


def price_intervals(plans: Mapping[str, tuple[Real, Real]]) -> dict[str, Interval]:
    """Closed argmax intervals of G - lambda*C for lambda >= 0, retaining every tie.

    Identical points share their interval, and a point on a straight hull segment
    can win at a singleton. Missing keys never win. None is the infinite upper end.
    Include a (0, 0) line explicitly if stopping is legal.
    """
    best: dict[Fraction, tuple[Fraction, list[str]]] = {}
    for name, (gain, cost) in plans.items():
        x, y = _rational(cost), _rational(gain)
        if x < 0:
            raise ValueError("plan costs cannot be negative")
        if x not in best or y > best[x][0]:
            best[x] = y, [name]
        elif y == best[x][0]:
            best[x][1].append(name)

    def slope(x1, x2):
        return (best[x2][0] - best[x1][0]) / (x2 - x1)

    hull = []
    for x in sorted(best):
        while len(hull) >= 2 and slope(hull[-2], hull[-1]) < slope(hull[-1], x):
            hull.pop()
        hull.append(x)
    intervals = {}
    zero = Fraction(0)
    for i, x in enumerate(hull):
        lower = max(zero, slope(x, hull[i + 1])) if i + 1 < len(hull) else zero
        upper = slope(hull[i - 1], x) if i else None
        if upper is None or lower <= upper:
            for name in best[x][1]:
                intervals[name] = lower, upper
    return intervals


@dataclass(frozen=True, slots=True)
class RateBand:
    """An externally justified rectangular bound. Missing classes default to [0, 1]."""

    cost: Real
    accept_y1: tuple[Real, Real] = (0, 1)
    accept_y0: tuple[Real, Real] = (0, 1)
    was_in: bool = False


@dataclass(frozen=True, slots=True)
class Stability:
    """Null denotes an empty set. Endpoints are inclusive, including singleton ties."""

    always: Interval | None
    possible: Interval | None


def compressed_rate(
    scores: Iterable[Real],
    capacity: int,
    A: Real,
    F: Real,
    mu: Real = 0,
    *,
    score_error: Real,
    theta: Theta = None,
    win_ties: bool = True,
) -> tuple[Fraction, Fraction]:
    """Bound the uncompressed *cal* acceptance rate for one non-reference class.

    Requires V2 midpoint quantiles with rank error <= 1/2 position, and a declared
    absolute score error. This is purely a representation bound, not a confidence
    interval for transfer to a new population. Empty rows are entirely unknown.
    """
    if type(capacity) is not int or capacity <= 0 or type(win_ties) is not bool:
        raise ValueError("invalid compression capacity or tie handling")
    A, F, mu = _weights(A, F, mu)
    theta = _offset(theta, False)
    radius = _prob(score_error, "score error")
    if radius:
        radius = nextafter(radius, inf)

    def accepted(value):
        v = g(_map(value, theta), A, F)
        return v >= mu if win_ties else v > mu

    hit = miss = count = 0
    for x in scores:
        x = _prob(x, "stored cal score")
        lo = max(0.0, nextafter(x - radius, -inf)) if radius else x
        hi = min(1.0, nextafter(x + radius, inf)) if radius else x
        hit += accepted(lo)
        miss += not accepted(hi)
        count += 1
    if not count:
        return Fraction(0), Fraction(1)
    if count > capacity:
        raise ValueError("more stored scores than the declared compression capacity")

    def lower(k):
        if count < capacity:
            return Fraction(k, count)
        q = Fraction(2 * k - 1, 2 * count)
        return max(Fraction(0), q * (1 - Fraction(1, count)) - Fraction(1, 2 * count))

    return lower(hit), 1 - lower(miss)


def _band(xs: tuple[Real, Real]) -> tuple[Fraction, Fraction]:
    lo, hi = map(_rational, xs)
    if not 0 <= lo <= hi <= 1:
        raise ValueError("invalid probability band")
    return lo, hi


def _project(inequalities, p0, p1, *, universal):
    """Project a*p+b >= d*lambda for common p in [p0,p1]."""
    zero = Fraction(0)
    lower, upper = [(zero, p0)], [(zero, p1)]  # affine bounds on p
    lo, hi = zero, None

    def cut(b, d):
        nonlocal lo, hi
        if d > 0:
            hi = b / d if hi is None else min(hi, b / d)
        elif d < 0:
            lo = max(lo, b / d)
        elif b < 0:
            return False
        return hi is None or lo <= hi

    for a, b, d in inequalities:
        if universal or a == 0:
            if not cut(b + min(a * p0, a * p1), d):
                return None
        elif a > 0:
            lower.append((d / a, -b / a))
        else:
            upper.append((d / a, -b / a))
    for (m, t), (n, s) in product(lower, upper):
        if not cut(s - t, m - n):
            return None
    return lo, hi


def stable_prices(
    plans: Mapping[str, RateBand],
    prevalence: tuple[Real, Real],
    A: Real,
    F: Real,
    mu: Real = 0,
) -> dict[str, Stability]:
    """Prices winning for all or some laws in a shared-prevalence model.

    The same p must work against all competitors. Conditional rates may vary
    independently inside each band. If this is only an outer set, "always"
    remains sufficient and an empty "possible" remains an exclusion.
    """
    p0, p1 = _band(prevalence)
    A, F, mu = map(_rational, (A, F, mu))
    if A <= 0 or F < 0 or not 0 <= mu <= A:
        raise ValueError("require A > 0, F >= 0, 0 <= mu <= A")
    lines = {}
    for name, band in plans.items():
        c = _rational(band.cost)
        if c < 0 or type(band.was_in) is not bool:
            raise ValueError("invalid cost or initial membership")
        h0, h1 = _band(band.accept_y1)
        f0, f1 = _band(band.accept_y0)
        # Each coordinate is the value at p=0 and p=1, respectively.
        b = band.was_in
        weak = (-(F + mu) * (f1 - b), (A - mu) * (h0 - b))
        strong = (-(F + mu) * (f0 - b), (A - mu) * (h1 - b))
        lines[name] = (weak, strong, c)

    def constraints(name, universal):
        g0, g1 = lines[name][0 if universal else 1]
        for other, line in lines.items():
            if other != name:
                v0, v1 = line[1 if universal else 0]
                yield (g1 - g0) - (v1 - v0), g0 - v0, lines[name][2] - line[2]

    return {
        name: Stability(
            _project(constraints(name, True), p0, p1, universal=True),
            _project(constraints(name, False), p0, p1, universal=False),
        )
        for name in lines
    }
