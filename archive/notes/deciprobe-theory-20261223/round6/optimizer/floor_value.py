"""T140. Value a successful, homogeneous S0 wave followed immediately by freeze.

The budget, opportunity price and decision to stop are external to this kernel.
No future call, recalibration, uncovered obligation or failed response is priced.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import accumulate, islice
from math import factorial, prod

from system.v2.utility import g

from ..contracts.quality import Counts, bounds, meets
from ..statistics.behavior import MissingEvidence, _map, _prob
from .quota import Boundary, Hit
from .ranked import Item, _Block, _events, _initial, _outward, _sweep, ranked_delta


@dataclass(frozen=True, slots=True)
class FloorValue:
    exact_lower: Q
    exact_upper: Q
    method: str
    work: int
    max_work: int | None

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
            "scope": "freeze_after_wave",
            "method": self.method,
            "exact": self.exact,
            "lower": self.lower,
            "upper": self.upper,
            "work": self.work,
            "max_work": self.max_work,
        }


def _first(lo, hi, predicate):
    """First True on (lo, hi] with known False / True endpoints."""
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if predicate(mid):
            hi = mid
        else:
            lo = mid
    return hi


class _Floor:
    def __init__(self, q, n, positives, unknown):
        self.q, self.n, self.p, self.u = q, n, positives, unknown
        self.tp = int(min(positives, q.K))
        self.slots = int(min(n, q.K)) - self.tp

    def allowed(self, j):
        c = Counts(self.n, self.tp + j, self.tp, 0, self.p - self.tp, self.n - self.u - self.p)
        return meets(self.q, bounds(self.q, c))

    def length(self, m):
        # Conditional on allowed(0), a failed endpoint means that the whole
        # suffix through m failed after the first gap. A later recovery is possible.
        m = min(m, self.slots)
        if not m or self.q.F == 0 or self.allowed(m):
            return m
        return _first(0, m, lambda j: not self.allowed(j)) - 1

    def caps(self, kept, b):
        """Return (short quota, long quota, new admissions needed for the long quota)."""
        top = min(self.slots, kept + b)
        high = self.length(top)
        if high < top or self.q.F == 0:
            return high, high, None
        # The minimum occurs at the knee or at a feasible-count endpoint.
        knee = min(top, max(kept, self.u - self.slots))
        low = self.length(knee)
        if low == knee:
            return high, high, None
        return low, high, _first(knee, top, self.allowed) - kept


def barred_unknowns(q, n, positives, unknown):
    """T142. No nonempty prefix of unknowns can meet the hard quality floor.

    The lower bound as a function of the prefix length is convex. Its maximum
    over positive lengths is attained at one of the two endpoints.
    """
    if not q.has_floor:
        return False
    state = _Floor(q, n, positives, unknown)
    top = min(state.slots, unknown)
    return state.allowed(0) and (top == 0 or (not state.allowed(1) and not state.allowed(top)))


class _Window(Boundary):
    """T125 after removing known positives and all touched items. Price old separately."""

    def __init__(self, kept, cap, b):
        self.start = min(len(kept), max(0, cap - b))
        self.k = min(b, cap - self.start)
        self.fixed = tuple(Hit(i, 1.0, -v, -v) for v, i in kept[self.start : cap])
        self.cut = kept[cap - 1] if cap and len(kept) >= cap else None
        self.old = 0.0


def _support(probs):
    certain = sum(p == 1 for p in probs.values())
    random = {i: p for i, p in probs.items() if 0 < p < 1}
    return certain, random


def _count_range(values, random, budget, method):
    """Average a payoff interval per possible count. Avoid a quadratic DP if capped."""
    n = len(random)
    if n == 0:
        return FloorValue(*values[0], method, 0, budget)
    if n == 1:
        p = next(iter(random.values()))
        lo, hi = ((1 - p) * u + p * v for u, v in zip(*values, strict=True))
        return FloorValue(lo, hi, method, 0, budget)
    work = n * (n + 3) // 2
    if budget is not None and work > budget:
        lo = min(x for x, _ in values)
        hi = max(x for _, x in values)
        return FloorValue(lo, hi, method + "_support", 0, budget)
    counts = [1]
    for p in random.values():
        a, d = p.numerator, p.denominator
        counts.append(0)
        for j in range(len(counts) - 1, -1, -1):
            counts[j] = (d - a) * counts[j] + (a * counts[j - 1] if j else 0)
    lo = hi = Q()
    for w, (l, h) in zip(counts, values, strict=True):
        lo += w * l
        hi += w * h
    den = sum(counts)
    return FloorValue(lo / den, hi / den, method, work, budget)


def _reference(state, items, prefix, old, budget):
    certain, random = _support({i.cid: Q(_prob(i.p, "current prior")) for i in items})
    rows = []
    for c in range(certain, certain + len(random) + 1):
        after = _Floor(state.q, state.n, state.p + c, state.u - len(items))
        # Revealing reference bits never makes the known-positive-only set worse.
        length = after.length(len(prefix) - 1)
        value = (after.tp - state.tp) * Q(state.q.A) + prefix[length] - old
        rows.append((value, value))
    return _count_range(rows, random, budget, "reference_count")


def _tail_weights(n, threshold):
    """Sum coefficients of degrees >= threshold via evaluation at 1, ..., n+1."""
    poly = [1]
    for x in range(1, n + 2):
        poly.append(0)
        for i in range(len(poly) - 1, -1, -1):
            poly[i] = (poly[i - 1] if i else 0) - x * poly[i]
    for x in range(1, n + 2):
        row = [1]
        for j in range(n, 0, -1):
            row.append(poly[j] + x * row[-1])
        den = factorial(x - 1) * factorial(n + 1 - x) * (-1) ** (n + 1 - x)
        yield x, Q(sum(row[: n + 1 - threshold]), den)


def _project(window, prefix, blocks, rank, random, weights):
    """One fixed quota. Evaluate the same payoff polynomial at every interpolation node."""
    base = prefix[window.start]
    if not window.k:
        return sum((w * base for _, w in weights), Q())
    fixed = tuple(_Block(h.cid, Q(h.payoff), Q(1), (), 0, 1, h.rank, h.rank) for h in window.fixed)
    all_rows = fixed + blocks
    raw = sum(b.end - b.start for b in all_rows)
    events, den, unit, uncertain = _events(all_rows, raw, raw, rank)
    assert not uncertain
    steps = {i: den[i] * p for i, p in random.items()}
    assert all(s.denominator == 1 for s in steps.values())
    value = Q()
    for x, weight in weights:
        if not weight:
            continue
        scaled = den.copy()
        for i, step in steps.items():
            scaled[i] += step.numerator * (x - 1)
        stream = [
            (lo, hi, i, increment * x if i in random else increment, v)
            for lo, hi, i, increment, v in events
        ]
        value += weight * (base + _sweep(stream, scaled, unit, window.k, False))
    return value


def _low(model, tier, theta, state, items, kept, prefix, old, budget):
    q, b = state.q, len(items)
    low, high, threshold = state.caps(len(kept), b)

    def linear(cap):
        window = _Window(kept, cap, b)
        v = ranked_delta(model, window, tier, items, q.A, q.F, theta=theta, max_work=budget)
        base = prefix[window.start] - old
        return FloorValue(
            base + v.exact_lower, base + v.exact_upper, "quota_" + v.method, v.work, budget
        )

    if threshold is None:
        return linear(low)

    # A candidate can help pass the quality threshold even when its score
    # cannot itself displace an incumbent under the short quota. Keep all g >= 0.
    def rank(score):
        return g(_map(score, theta), q.A, q.F)

    blocks = tuple(_initial(model, _Window((), b, b), tier, items, q.A, q.F, theta, rank, ()))
    probs = defaultdict(Q)
    for block in blocks:
        probs[block.cid] += block.mass
    certain, random = _support(probs)
    d = len(random)
    if threshold <= certain:
        return linear(high)
    if threshold > certain + d:
        return linear(low)

    left, right = (_Window(kept, k, b) for k in (low, high))
    event_cap = sum(1 if block.lo == block.hi else block.end - block.start for block in blocks)
    work = (d + 1) * sum(w.k * (len(w.fixed) + event_cap) for w in (left, right))
    work += 3 * (d + 1) ** 2  # polynomial coefficients and changes of measure
    if budget is not None and work > budget:
        # Condition only on the number of nonnegative challengers. At most j of
        # them enter, each displacing a fixed value between zero and A.
        bounds_by_count = []
        for s in range(certain, certain + d + 1):
            j = min(len(kept) + s, high if s >= threshold else low)
            new = min(j, s)
            base = prefix[j - new] - old
            bounds_by_count.append((base - new * Q(q.F), base + new * Q(q.A)))
        return _count_range(bounds_by_count, random, budget, "gap_count_bounds")

    long_weights, short_weights = [], []
    for x, weight in _tail_weights(d, threshold - certain):
        norm = prod(1 + p * (x - 1) for p in random.values())
        long_weights.append((x, norm * weight))
        short_weights.append((x, norm * (int(x == 1) - weight)))
    result = _project(left, prefix, blocks, rank, random, short_weights)
    result += _project(right, prefix, blocks, rank, random, long_weights)
    return FloorValue(result - old, result - old, "gap_interpolation", work, budget)


def floor_delta(planner, actions, bucket):
    """Conditional change versus freezing now. Raise MissingEvidence outside the model.

    No mutation or access to unpurchased responses. The caller decides when the
    one-wave comparison is physically terminal and subtracts any explicit price.
    """
    q, cfg, e, board = planner.q, planner.cfg, planner.e, planner.b
    rule, n, budget = board.job.contract, len(board.ids), cfg.rank_work
    if not q.has_floor or len(e.covered) < rule.need(n) or planner.backup.jobs:
        raise MissingEvidence("need a floor with no outstanding completion")
    actions = tuple(actions)
    if not actions or any(
        a.kind != "S0" or a.tier != actions[0].tier or len(a.members) != 1 for a in actions
    ):
        raise MissingEvidence("need a nonempty homogeneous S0 wave")
    tier = actions[0].tier
    ids = {a.members[0] for a in actions}
    if len(ids) != len(actions) or not ids.isdisjoint(e.known):
        raise MissingEvidence("need distinct candidates without a reference decision")
    if any(board.point.get((tier, a.members[0])) != a for a in actions):
        raise MissingEvidence("request outside the public menu")
    ref = tier == board.ref
    state = _Floor(q, n, sum(e.known.values()), n - len(e.known))
    if not state.allowed(0):
        raise MissingEvidence("known positives alone must already satisfy the floor")
    prior = e.pi(bucket)
    items = []
    for a in actions:
        i = a.members[0]
        it = e.store.items[i]
        if (
            it.bucket != bucket
            or it.status == "closed"
            or (it.best is not None and e.store.rank[it.best] >= e.store.rank[tier])
        ):
            raise MissingEvidence("need an in-bucket fresh judgment or upgrade")
        if (
            ref
            and cfg.local_map
            and rule.eligibility != "reference"
            and any(
                t in board.cat.map_prior
                and not e.store.support.get((bucket, t), set()).issubset(ids)
                and (
                    len(e.pairs.get((bucket, t), ())) + len(actions) >= cfg.reuse_min_pairs
                    or any(anchor for _, _, anchor in e.pairs.get((bucket, t), {}).values())
                )
                for t in it.ev
            )
        ):
            raise MissingEvidence("possible MAP refit after reference confirmation")
        items.append(Item(i, prior if it.best is None else it.p, it.best, it.p0))

    if state.slots == 0 or (not ref and rule.eligibility == "reference"):
        return FloorValue(Q(), Q(), "no_admission", 0, budget)

    # Known positives have priority at freeze, including saturated score ties.
    # For F=0, old known negatives can block zero-ranked, informative challengers.
    # During a reference wave every remaining zero-ranked incumbent pays zero.
    rows = (
        (v, i)
        for v, i in e.store.index._pos
        if i not in e.known or (not ref and q.F == 0 and e.known[i] == 0)
    )
    old_rows = tuple(islice(rows, state.slots + len(items)))
    old_count = state.length(len(old_rows))
    old = sum((Q(-v) for v, _ in old_rows[:old_count]), Q())
    kept = tuple(row for row in old_rows if row[1] not in ids)
    prefix = tuple(accumulate((Q(-v) for v, _ in kept), initial=Q()))
    if ref:
        return _reference(state, items, prefix, old, budget)
    return _low(board.model, tier, e.theta(bucket, tier), state, items, kept, prefix, old, budget)
