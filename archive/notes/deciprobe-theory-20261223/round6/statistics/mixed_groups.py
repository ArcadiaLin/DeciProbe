"""T129. Exact finite-population bounds from length-mixed reference gate summaries.

One input is a V2 StructureStats for the reference tier, with classes {0, 1, >=2}.
Only integer marginals and the encoded branch counts are used. No score reads, LP
solver, distributional assumptions, or independence of group members are needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from itertools import pairwise
from math import fsum, inf, lcm, nextafter
from numbers import Integral
from typing import NamedTuple

from .behavior import MissingEvidence, _rational


@dataclass(frozen=True, slots=True)
class MixedBounds:
    """Outward-rounded endpoints for the planner, with exact endpoints for verification."""

    value: tuple[float, float]
    cost: tuple[float, float]
    min_groups: int
    max_groups: int
    exact_value: tuple[Fraction, Fraction]
    exact_cost: tuple[Fraction, Fraction]
    net: tuple[float, float] | None = None
    exact_net: tuple[Fraction, Fraction] | None = None


class _Row(NamedTuple):
    closed: int
    one: int
    full: int
    short_members: int  # pooled close and one branches
    full_members: int
    missed: int
    hits: int


def _count(x):
    if not isinstance(x, Integral) or isinstance(x, bool) or x < 0:
        raise MissingEvidence("gate margins must be nonnegative integer counts")
    return int(x)


def decode_counts(stats):
    """Invert V2 smoothing. Also allow exact conditional frequencies in synthetic inputs."""
    k = _count(stats.k)
    n = tuple(map(_count, stats.n_groups))
    total = sum(n)
    if stats.kind not in ("S1", "S2") or k < 2 or len(n) != 3 or not total:
        raise MissingEvidence("unsupported or empty gate summary")
    if _count(stats.source_groups) not in (0, total):
        raise MissingEvidence("inconsistent group count")
    keys = stats.branches
    probs = []
    margins = []
    for c in range(3):
        members = [_count(stats.n_members.get((c, y), 0)) for y in (0, 1)]
        skipped = [_count(stats.n_skip.get((c, y), 0)) for y in (0, 1)]
        if any(members[y] < skipped[y] for y in (0, 1)):
            raise MissingEvidence("inconsistent skip totals")
        if not 2 * n[c] <= sum(members) <= k * n[c]:
            raise MissingEvidence("inconsistent group lengths")
        if not c * n[c] <= members[1] <= (c * n[c] if c < 2 else sum(members)):
            raise MissingEvidence("inconsistent reference class")
        margins.append((sum(members), sum(skipped), skipped[1], members[1] - skipped[1]))
        row = stats.branch.get(c, {})
        if (n[c] and not row) or set(row) - set(keys):
            raise MissingEvidence("invalid branch labels")
        q = tuple(float(row.get(key, 0.0)) for key in keys)
        if any(not 0.0 <= p <= 1.0 for p in q):
            raise MissingEvidence("invalid branch probability")
        probs.append(q)
    if (total + 4) * 2.0**-48 >= 0.5:
        raise MissingEvidence("branch encoding precision insufficient to identify integer counts")

    versions = []
    for s in (2, 0):
        counts = [[] for _ in range(3)]
        for col in zip(*probs, strict=True):
            mix = fsum((m + s) * p for m, p in zip(n, col, strict=True))
            prior = (mix + 1) / (total + len(keys) + 3 * s)
            nr = [round((m + s) * p - s * prior) for m, p in zip(n, col, strict=True)]
            # The V2 writer uses this order of operations. Require a binary64 round trip.
            pseudo = s * (sum(nr) + 1) / (total + len(keys))
            if any(
                x < 0 or (m + s and (x + pseudo) / (m + s) != p)
                for m, p, x in zip(n, col, nr, strict=True)
            ):
                break
            for row, x in zip(counts, nr, strict=True):
                row.append(x)
        else:
            if not all(sum(row) == m for row, m in zip(counts, n, strict=True)):
                continue
            decoded = []
            for row, (size, skip, lost, hits) in zip(counts, margins, strict=True):
                a = row[1] if stats.kind == "S2" else 0
                decoded.append(_Row(row[0], a, row[-1], skip + a, size - skip - a, lost, hits))
            versions.append(("v2" if s else "counts", tuple(decoded)))
    if not versions:
        raise MissingEvidence("unidentified gate branch counts")
    return k, tuple(versions)


def _longest(n, total, k, length):
    """Maximum number of lengths >=3 in n residual groups, or -1 if impossible."""
    excess = total - 2 * n
    width, hole = k - 2, length - 2
    if not 0 <= excess <= width * n:
        return -1
    if hole == 0:
        return n if n <= excess else -1
    # v residual groups strictly above the excluded length, all others below.
    lo = max(0, -((n * (hole - 1) - excess) // (width - hole + 1)))
    hi = min(n, excess // (hole + 1)) if hole < width else 0
    if lo > hi:
        return -1
    if hole == 1:
        return hi
    return min(n, excess - lo * hole)


def _lengths(n, total, k, length):
    """Yield feasible target counts and the residual capacity for false witnesses."""
    gap, excess = k * n - total, total - 2 * n
    if gap < 0 or excess < 0:
        return
    lo = max(0, n - gap if length == k else 0, n - excess if length == 2 else 0)
    hi = min(
        n, gap // (k - length) if length < k else n, excess // (length - 2) if length > 2 else n
    )
    for t in range(lo, hi + 1):
        capacity = _longest(n - t, total - length * t, k, length)
        if capacity >= 0:
            yield t, capacity


def _correct(c, row, k):
    """Possible numbers of correct single confirmations in a count class."""
    z, a, b, u, w, lost, hits = row
    if not (2 * (z + a) <= u <= k * (z + a) and 2 * b <= w <= k * b):
        return ()
    if c == 0:
        return (0,)
    if c == 1:
        return (hits - b,) if 0 <= hits - b <= a else ()
    lo = max(0, 2 * (z + a) - lost, hits - w, a if k == 2 else 0)
    hi = min(a, hits - 2 * b)
    return range(lo, hi + 1)


# Partial choices encode t and the attainable intervals of the three counts
# (closed, true witness, false witness). Full choices encode t and aggregate hits.
def _pieces(c, row, k, length):
    z, a, b, u, w, _, hits = row
    partial = tuple(_lengths(z + a, u, k, length))
    expanded = tuple(_lengths(b, w, k, length))
    for x in _correct(c, row, k):
        bad = a - x
        simple = []
        for t, capacity in partial:
            # A false one-branch witness in a multi-positive group needs length >=3.
            least = max(0, bad - capacity) if c == 2 else 0
            most = 0 if c == 2 and length == 2 else bad
            if least > min(most, t) or t > z + x + most:
                continue
            simple.append(
                (
                    t,
                    (max(0, t - x - most), min(z, t - least)),
                    (max(0, t - z - most), min(x, t - least)),
                    (max(least, t - z - x), min(t, most)),
                )
            )
        full = []
        for t, _ in expanded:
            if c < 2:
                lo = hi = t * c
            else:
                lo = max(2 * t, hits - x - (w - t * length))
                hi = min(t * length, hits - x - 2 * (b - t))
            if lo <= hi:
                full.append((t, lo, hi))
        if simple and full:
            yield (tuple(simple), tuple(full))


@lru_cache(maxsize=48)
def _support(k, length, rows):
    # Only class 2 couples the partial and full components via x.
    fixed = []
    for c in (0, 1):
        pair = next(_pieces(c, rows[c], k, length), None)
        if not pair:
            return None
        fixed.extend(pair)
    linked = tuple(_pieces(2, rows[2], k, length))
    if not linked:
        return None
    minimum = sum(a[0][0] for a in fixed) + min(a[0][0] + b[0][0] for a, b in linked)
    maximum = sum(a[-1][0] for a in fixed) + max(a[-1][0] + b[-1][0] for a, b in linked)
    return tuple(fixed), linked, minimum, maximum


@lru_cache(maxsize=48)
def _hull(pay):
    # Upper hull of (extra positive count, group value). A supporting line
    # through adjacent vertices majorizes every point, including other segments.
    vertices = []
    for j, value in enumerate(pay):
        while len(vertices) >= 2:
            a, b = vertices[-2:]
            if (pay[b] - pay[a]) * (j - b) > (value - pay[b]) * (b - a):
                break
            vertices.pop()
        vertices.append(j)
    return tuple(pairwise(vertices))


@lru_cache(maxsize=24)
def _residues(pay):
    """Exact short max-plus convolutions, independent of the number of groups."""
    d = len(pay) - 1
    rows = [(0,)]
    for n in range(1, 4 * d + 2):
        before = rows[-1]
        rows.append(
            tuple(
                max(pay[i] + before[q - i] for i in range(max(0, q - (n - 1) * d), min(d, q) + 1))
                for q in range(n * d + 1)
            )
        )
    return rows


def _full_peak(pay, n, left, right):
    """Maximize sum(pay[h_i-2]) for n full expansions with left <= sum(h_i) <= right."""
    if not n:
        return 0
    low, high = left - 2 * n, right - 2 * n
    d = len(pay) - 1
    preferred = n * pay.index(max(pay))
    if low <= preferred <= high:
        return n * max(pay)
    if preferred < low:
        high = min(high, low + d - 1)
    else:
        low = max(low, high - d + 1)

    best = None
    for q in range(low, high + 1):
        i, j = next((i, j) for i, j in _hull(pay) if q <= n * j)
        a = (n * j - q) // (j - i)
        b = (q - n * i) // (j - i)
        if a + b == n:
            result = a * pay[i] + b * pay[j]
        else:
            # An optimal multiset differs from the two supporting vertices on
            # at most 2*d positions after canceling common vertices (T129.3).
            a, b = max(0, a - 2 * d), max(0, b - 2 * d)
            result = a * pay[i] + b * pay[j] + _residues(pay)[n - a - b][q - a * i - b * j]
        best = result if best is None else max(best, result)
    return best


def _options(piece, scores, branch, full_class=None):
    """Best signed numerator for each attainable denominator in this component."""
    if full_class is not None and (full_class < 2 or not any(scores)):
        unit = scores[full_class] + branch[2]
        # The full class-0/1 payoff and every full cost are linear in the count.
        return tuple((unit * t, t) for t in (piece[0][0], piece[-1][0]))
    if full_class == 2:
        return tuple((_full_peak(scores[2:], t, lo, hi) + t * branch[2], t) for t, lo, hi in piece)
    # Bounded three-way split. Fill the most valuable category first and the
    # least valuable last. Both marginal extrema are simultaneously attainable.
    unit = scores[0] + branch[0], scores[1] + branch[1], scores[0] + branch[1]
    i, j, h = sorted(range(3), key=unit.__getitem__)
    a, b, c = unit[i], unit[j], unit[h]
    return tuple(
        (row[0] * b + (a - b) * row[i + 1][0] + (c - b) * row[h + 1][1], row[0]) for row in piece
    )


def _ratio(fixed, linked, scores, branch):
    # Optimize the global ratio. Common costs and payoffs are scaled to integers.
    free = tuple(
        _options(piece, scores, branch, full_class=i // 2 if i % 2 else None)
        for i, piece in enumerate(fixed)
    )
    coupled = tuple(
        (
            _options(a, scores, branch),
            _options(b, scores, branch, full_class=2),
        )
        for a, b in linked
    )

    def pick(points, numerator, denominator):
        return max((v * denominator - n * numerator, n, v) for v, n in points)

    num, den = 0, 1
    while True:
        v0 = n0 = 0
        for choices in free:
            _, n, v = pick(choices, num, den)
            n0, v0 = n0 + n, v0 + v
        best = None
        for a, b in coupled:
            sa, na, va = pick(a, num, den)
            sb, nb, vb = pick(b, num, den)
            score = (sa + sb, na + nb, va + vb)
            best = score if best is None else max(best, score)
        _, n, v = best
        v, n = v + v0, n + n0
        if v * den == n * num:
            return Fraction(v, n)
        num, den = v, n


@lru_cache(maxsize=256)
def _bounds(k, length, rows, scores, branch):
    fixed, linked, _, _ = _support(k, length, rows)
    upper = _ratio(fixed, linked, scores, branch)
    lower = -_ratio(fixed, linked, tuple(-x for x in scores), tuple(-x for x in branch))
    return lower, upper


def _scale(xs):
    vals = tuple(map(_rational, xs))
    unit = lcm(*(v.denominator for v in vals))
    return tuple(v.numerator * (unit // v.denominator) for v in vals), unit


def _outward(interval):
    lo, hi = interval
    a, b = float(lo), float(hi)
    if a > lo:
        a = nextafter(a, -inf)
    if b < hi:
        b = nextafter(b, inf)
    return a, b


def mixed_bounds(
    stats, length, values, branch_costs, *, reference="tdec_9b", price=None
) -> MixedBounds:
    """Conditional bounds among groups of one actual length in a mixed catalog.

    The caller fixes a single reference protocol. All members are fresh; direct
    confirmations are valid. Fees for close, one, full omit the initial gate.
    Optional price computes joint value - price * fee on the same integer world.
    A zero minimum group count is a lack of evidence, never an estimated zero.
    """
    if stats is None or not reference or stats.tier != reference:
        raise MissingEvidence("need the reference-tier gate summary")
    k, alternatives = decode_counts(stats)
    if type(length) is not int or not 2 <= length <= k:
        raise MissingEvidence("unsupported target length")
    pay, p_unit = _scale(values)
    fees, c_unit = _scale(branch_costs)
    if len(pay) != length + 1 or len(fees) != 3 or min(fees) < 0:
        raise ValueError("need one value per hit count and three nonnegative fallback prices")
    scenarios = []
    for _, rows in alternatives:
        support = _support(k, length, rows)
        if support is None:
            continue
        _, _, minimum, maximum = support
        if minimum == 0:
            raise MissingEvidence(f"no guaranteed groups of length {length}")
        scenarios.append((minimum, maximum, rows))
    if not scenarios:
        raise MissingEvidence("incompatible mixed-length gate margins")

    def interval(scores, bonus, unit):
        pairs = [_bounds(k, length, rows, scores, bonus) for _, _, rows in scenarios]
        return min(p[0] for p in pairs) / unit, max(p[1] for p in pairs) / unit

    low = min(a for a, _, _ in scenarios)
    high = max(b for _, b, _ in scenarios)
    v = interval(pay, (0, 0, 0), p_unit)
    c = interval((0,) * len(pay), fees, c_unit)
    net = None
    if price is not None:
        price = _rational(price)
        if price < 0:
            raise ValueError("need nonnegative opportunity price")
        unit = lcm(p_unit, c_unit * price.denominator)
        gain = tuple(v * (unit // p_unit) for v in pay)
        bonus = tuple(-c * price.numerator * (unit // (c_unit * price.denominator)) for c in fees)
        net = interval(gain, bonus, unit)
    return MixedBounds(
        _outward(v), _outward(c), low, high, v, c, _outward(net) if net else None, net
    )
