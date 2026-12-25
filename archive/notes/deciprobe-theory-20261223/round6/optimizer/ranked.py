"""T134. Exact finite-rank S0 valuation and quota-safe intervals under a work cap.

Ranks come from the frozen (optionally MAP-shifted) score. A new item's payoff
comes from its reference bit, even if its score is systematically misleading.
The product assumption is conditional on the current paid history.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction as Q
from heapq import heappop, heappush
from itertools import accumulate
from math import gcd, inf, isfinite, lcm, nextafter, prod

from system.v2.utility import g

from ..statistics.behavior import (
    Behavior,
    Gain,
    MissingEvidence,
    _map,
    _offset,
    _prob,
    _rational,
    _weights,
)
from .quota import Boundary


@dataclass(frozen=True, slots=True)
class Item:
    """Incoming eligible S0. The shared Boundary already masks ineligible incumbents."""

    cid: str
    p: float  # current reference probability, conditional on paid history
    low: str | None = None
    frozen: float | None = None  # paired bin index uses the existing low's frozen score
    estimate: Gain | None = None  # optional cross-check against the caller's Behavior quote


@dataclass(frozen=True, slots=True)
class Incumbents:
    """Optional beliefs distinct from the index used for ranking.

    Supply the previously returned IDs, plus reference probabilities for all
    unaffected candidates in Boundary.fixed. Touched beliefs come from Item.p.
    """

    returned: frozenset[str]
    posterior: Mapping[str, float]


def _outward(q, lower):
    try:
        value = float(q)
    except OverflowError as e:
        raise MissingEvidence("ranked value outside float range") from e
    if lower and value > q:
        value = nextafter(value, -inf)
    if not lower and value < q:
        value = nextafter(value, inf)
    if not isfinite(value):
        raise MissingEvidence("ranked value outside float range")
    return value


@dataclass(frozen=True, slots=True)
class Ranked:
    exact_lower: Q
    exact_upper: Q
    method: str
    work: int  # charged polynomial coefficient updates (both sweeps if needed)
    max_work: int | None
    events: int
    raw_events: int

    @property
    def lower(self):
        return _outward(self.exact_lower, True)

    @property
    def upper(self):
        return _outward(self.exact_upper, False)

    @property
    def exact(self):
        return self.exact_lower == self.exact_upper

    def report(self):
        return {
            "law": "independent_conditional_valid_s0",
            "method": self.method,
            "exact": self.exact,
            "lower": self.lower,
            "upper": self.upper,
            "work": self.work,
            "max_work": self.max_work,
            "events": self.events,
            "raw_events": self.raw_events,
        }


@dataclass(frozen=True, slots=True)
class _Block:
    """One contiguous slice from one conditional row. No copy of the scores."""

    cid: str
    payoff: Q
    mass_per_score: Q
    scores: tuple
    start: int
    end: int
    lo: float
    hi: float

    @property
    def mass(self):
        return self.mass_per_score * (self.end - self.start)


def _classes(model, tier, item, A, F, mu, tie, theta):
    """Use Behavior's validation and branch choice, including class-specific pooling."""
    if item.low is None:
        if item.frozen is not None:
            raise ValueError("unexpected old score on a scan")
        est = model.scan(tier, item.p, A, F, mu, theta=theta, win_ties=tie)
    else:
        est = model.upgrade(
            item.low, tier, item.frozen, item.p, A, F, mu, theta=theta, win_ties=tie
        )

    if item.estimate is not None:
        # Prior membership can change delta_tp / delta_fp but not this distribution.
        fields = (
            "source",
            "threshold",
            "n0",
            "n1",
            "accept_y0",
            "accept_y1",
            "accept_mass",
            "admit_p",
        )
        if any(getattr(item.estimate, name) != getattr(est, name) for name in fields):
            raise ValueError("inconsistent admission quote")

    if tier == model.reference.tier:
        rows, pool = ((0.0,), (1.0,)), None
    elif item.low is None:
        rows, pool = model._signal[tier], None
    else:
        table = model._pairs[item.low, tier]
        j = min(len(table.bins) - 1, bisect_right(table.edges, float(item.frozen)) - 1)
        rows, pool = table.bins[j], table.pooled

    # Represent the probabilities by exact rational numbers. In particular 1-p
    # is the complement of the input p, without a second binary64 rounding.
    p = Q(float(item.p))
    for y, weight in enumerate((1 - p, p)):
        if not weight:
            continue
        xs = rows[y]
        if tier != model.reference.tier:
            if len(xs) < model.min_n and model.allow_pool and pool is not None:
                xs = pool[y]
            if len(xs) != (est.n1 if y else est.n0) or len(xs) < model.min_n:
                raise MissingEvidence("inconsistent conditional sample support")
        yield y, weight, xs, est.accept_y1 if y else est.accept_y0


def _baseline(boundary, items, incumbents, a, f):
    if incumbents is None:
        return Q(boundary.old), tuple(Q(h.payoff) for h in boundary.fixed)

    def value(p):
        p = Q(_prob(p, "incumbent posterior"))
        return a * p - f * (1 - p)

    local = {i.cid: value(i.p) for i in items}
    for h in boundary.fixed:
        if h.cid not in incumbents.posterior:
            raise MissingEvidence("missing belief for retained incumbent")
        local[h.cid] = value(incumbents.posterior[h.cid])
    old = sum((v for cid, v in local.items() if cid in incumbents.returned), Q())
    return old, tuple(local[h.cid] for h in boundary.fixed)


def _initial(model, boundary, tier, items, A, F, theta, rank, fixed):
    for h, payoff in zip(boundary.fixed, fixed, strict=True):
        if h.probability != 1 or not 0 <= h.rank <= A or not -F <= payoff <= A:
            raise ValueError("expected fixed incumbent gains")
        yield _Block(h.cid, payoff, Q(1), (), 0, 1, h.rank, h.rank)
    for item in items:
        mu, tie = boundary.threshold(item.cid)
        search = bisect_left if tie else bisect_right
        for y, weight, xs, rate in _classes(model, tier, item, A, F, mu, tie, theta):
            start = search(xs, mu, key=rank)
            n = len(xs)
            if (n - start) / n != rate:
                raise MissingEvidence("score mapping disagrees with Behavior")
            if start < n:
                yield _Block(
                    item.cid,
                    Q(A if y else -F),
                    weight / n,
                    xs,
                    start,
                    n,
                    rank(xs[start]),
                    rank(xs[-1]),
                )


def _events(blocks, raw, limit, rank):
    """Pre-scale each stream once. Store two ranks, one ID and two integers per event."""
    denominators = {}
    unit = 1
    for b in blocks:
        denominators[b.cid] = lcm(denominators.get(b.cid, 1), b.mass_per_score.denominator)
        unit = lcm(unit, b.payoff.denominator)
    rates = []
    for b in blocks:
        mass = b.mass_per_score
        step = mass.numerator * (denominators[b.cid] // mass.denominator)
        value = b.payoff.numerator * (unit // b.payoff.denominator)
        rates.append((step, value, float(mass)))

    events, pending = [], []

    def emit(j, size, lo, hi):
        step, value, _ = rates[j]
        events.append((lo, hi, blocks[j].cid, size * step, value))

    def add(j, left, right, lo, hi):
        b = blocks[j]
        if lo == hi:
            emit(j, right - left, lo, hi)
        else:
            # Floating mass is only a refinement priority. All event masses are exact.
            _, value, weight = rates[j]
            heappush(pending, (-weight * (right - left), b.cid, value, left, right, j, lo, hi))

    for j, b in enumerate(blocks):
        if limit < raw or b.lo == b.hi:
            add(j, b.start, b.end, b.lo, b.hi)
            continue
        # A full sweep never builds the subdivision heap. Coalesce repeated ranks.
        start, level = b.start, b.lo
        for i in range(start + 1, b.end):
            here = rank(b.scores[i])
            if here != level:
                emit(j, i - start, level, level)
                start, level = i, here
        emit(j, b.end - start, level, level)

    # The nested bisection order is independent of the work limit.
    while pending and len(pending) + len(events) < limit:
        _, _, _, start, end, j, lo, hi = heappop(pending)
        xs = blocks[j].scores
        mid = (start + end) // 2
        add(j, start, mid, lo, rank(xs[mid - 1]))
        add(j, mid, end, rank(xs[mid]), hi)
    for _, _, _, start, end, j, lo, hi in pending:
        emit(j, end - start, lo, hi)
    # A repeated or blocked score can have a much smaller denominator than
    # one stored observation. Reduce once per candidate before multiplying.
    divisors = denominators.copy()
    for _, _, cid, increment, _ in events:
        if divisors[cid] > 1:
            divisors[cid] = gcd(divisors[cid], increment)
    if any(g > 1 for g in divisors.values()):
        for cid, d in divisors.items():
            denominators[cid] //= d
        for j, (lo, hi, cid, increment, v) in enumerate(events):
            events[j] = lo, hi, cid, increment // divisors[cid], v
    return events, denominators, unit, bool(pending)


def _sweep(events, denominators, unit, k, upper):
    """Remove one candidate factor by *exact integer* division before each update."""
    total = prod(denominators.values())
    future = total
    coef = [1] + [0] * (k - 1)
    seen = dict.fromkeys(denominators, 0)

    def key(event):
        lo, hi, cid, _, value = event
        return -(hi if upper == (value > 0) else lo), cid

    result = started = certain = 0
    for _, _, cid, increment, value in sorted(events, key=key):
        if certain >= k:
            break
        previous = seen[cid]
        left = denominators[cid] - previous
        assert 0 < increment <= left
        won = 0
        if not previous:
            # Delay multiplication by the common denominator of an unseen item.
            # There is no factor to remove on the item's first visit.
            future //= left
            started += 1
            for j in range(min(k - 1, started), certain - 1, -1):
                won += coef[j]
                coef[j] = (left - increment) * coef[j] + (increment * coef[j - 1] if j else 0)
        else:
            # coef[j] = left * excluded[j] + previous * excluded[j-1].
            # An item occupies at most one slot across all of its possible scores.
            last = 0
            for j in range(certain, min(k, started + 1)):
                excluded = (coef[j] - previous * last) // left
                coef[j] += increment * (last - excluded)
                won += excluded
                last = excluded
        seen[cid] += increment
        certain += int(increment == left)
        result += won * increment * value * future
    return Q(result, unit * total)


def ranked_delta(
    model: Behavior,
    boundary: Boundary,
    tier: str,
    items,
    A,
    F,
    *,
    theta=None,
    max_work: int | None = 100_000,
    incumbents: Incumbents | None = None,
) -> Ranked:
    """Value a wave of eligible, successful S0s on a shared T125 Boundary.

    Build the boundary with exactly these touched IDs and the pre-wave masked
    index. Use lower for a conservative bid within this model. The cap applies
    to the optional rank DP, not the mandatory O(items * log(samples)) lookups.
    """
    if max_work is not None and (type(max_work) is not int or max_work < 0):
        raise ValueError("max_work must be a nonnegative integer or None")
    items = tuple(items)
    ids = [i.cid for i in items] + [h.cid for h in boundary.fixed]
    if any(type(i) is not str or not i for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("one independent distribution per candidate ID")
    A, F, _ = _weights(A, F, 0)
    theta = _offset(theta, tier == model.reference.tier)
    if tier == model.reference.tier:
        theta = None
    if not boundary.k:
        return Ranked(Q(0), Q(0), "no_slots", 0, max_work, 0, 0)

    def rank(score):
        return g(_map(score, theta), A, F)

    a, f = Q(A), Q(F)
    old, fixed = _baseline(boundary, items, incumbents, a, f)
    blocks = list(_initial(model, boundary, tier, items, A, F, theta, rank, fixed))
    raw = sum(b.end - b.start for b in blocks)
    moved = blocks[len(fixed) :]
    active = len({b.cid for b in moved})
    k = int(min(boundary.k, active + len(fixed)))
    positive = sum((b.mass for b in moved if b.payoff > 0), Q())
    negative = sum((b.mass for b in moved if b.payoff <= 0), Q())
    current = sum(fixed, Q())
    uncut = current + a * positive - f * negative
    excess = active + len(fixed) - k
    if excess == 0 or active <= 1:
        # With one challenger, every surviving event displaces the last fixed row.
        loss = fixed[-1] * (positive + negative) if excess else Q()
        v = uncut - loss - old
        return Ranked(v, v, "no_competition", 0, max_work, len(blocks), raw)

    if max_work is None or k * raw <= max_work:
        limit = raw
    else:
        limit = max_work // (2 * k)
    if limit < len(blocks) and not (
        k * len(blocks) <= max_work and all(b.lo == b.hi for b in blocks)
    ):
        # At most excess realized outcomes are dropped. The first k-active
        # incumbents stay, even if every challenger survives and outranks them.
        prefixes = tuple(accumulate(fixed, initial=Q()))[max(0, k - active) :]
        lo = max(-k * f, min(prefixes) - f * min(k, negative), uncut - a * excess)
        hi = min(k * a, max(prefixes) + a * positive, uncut + f * excess)
        return Ranked(lo - old, hi - old, "count_bounds", 0, max_work, len(blocks), raw)

    events, denominators, unit, uncertain = _events(blocks, raw, limit, rank)
    lo = _sweep(events, denominators, unit, k, False)
    hi = _sweep(events, denominators, unit, k, True) if uncertain else lo
    work = k * len(events) * (2 if uncertain else 1)
    assert lo <= hi and (max_work is None or work <= max_work)
    method = "rank_sweep" if not uncertain else "rank_bounds"
    return Ranked(lo - old, hi - old, method, work, max_work, len(events), raw)


def compressed_cdf(scores, capacity, *, score_error):
    """Offline uniform tail error under the same midpoint premise as compressed_rate.

    Requires sorted stored scores. Does not address transfer to another population.
    """
    if type(capacity) is not int or capacity < 1:
        raise ValueError("positive integer capacity required")
    radius = _rational(score_error)
    if not 0 <= radius <= 1:
        raise ValueError("invalid score error")
    xs = tuple(map(_rational, scores))
    n = len(xs)
    if not n:
        return Q(1)
    if n > capacity or not 0 <= xs[0] <= xs[-1] <= 1:
        raise ValueError("invalid compressed scores")
    first = most = 0
    for i, x in enumerate(xs):
        if i and x < xs[i - 1]:
            raise ValueError("require sorted compressed scores")
        if radius:
            while x - xs[first] > 2 * radius:
                first += 1
            most = max(most, i - first + 1)
    return min(Q(1), Q(most + (2 if n == capacity else 0), n))


def cdf_radius(items, A, F, errors):
    """Uniform absolute value error for unchanged priors and independent score laws.

    errors[cid] = (epsilon_y0, epsilon_y1) must hold at all thresholds, both ties.
    """
    a, f, _ = _weights(A, F, 0)
    items = tuple(items)
    if len({it.cid for it in items}) != len(items):
        raise ValueError("duplicate error row")
    total = Q()
    for it in items:
        if it.cid not in errors:
            raise MissingEvidence("missing conditional CDF errors")
        e0, e1 = map(_rational, errors[it.cid])
        if not (0 <= e0 <= 1 and 0 <= e1 <= 1):
            raise ValueError("invalid conditional CDF error")
        p = Q(_prob(it.p, "reference probability"))
        total += (1 - p) * e0 + p * e1
    return (Q(a) + Q(f)) * total
