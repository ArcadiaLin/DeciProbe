"""T108. Isolated four-member group, conservative tests from public billing aggregates."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations
from math import ceil, floor


def _int(x, lo=0):
    if type(x) is not int or x < lo:
        raise ValueError("expected integer above lower bound")
    return x


def _rat(x):
    if type(x) not in (int, F) or x < 0:
        raise ValueError("expected nonnegative exact number")
    return F(x)


@dataclass(frozen=True, order=True)
class Plan:
    cost: int
    batches: tuple[int, ...]  # bit masks, retaining source order inside each wave


def direct(prices, required, *, pad=False):
    """Optimal disjoint physical partition, optionally rechecking extra closed members."""
    if type(prices) is not tuple or not prices or any(type(r) is not tuple for r in prices):
        raise ValueError("expected tuple of per-member rows")
    n, w = len(prices), len(prices[0])
    if not w or any(len(r) != w for r in prices):
        raise ValueError("inconsistent widths")
    if _int(required) >= 1 << n or type(pad) is not bool:
        raise ValueError("invalid required mask or padding mode")
    for row in prices:
        for price in row:
            _int(price, 1)
    fees = {}
    best = {0: Plan(0, ())}
    for mask in range(1, 1 << n):
        if not pad and mask & ~required:
            continue
        width = mask.bit_count()
        if width <= w:
            fees[mask] = sum(row[width - 1] for i, row in enumerate(prices) if mask >> i & 1)
        first = mask & -mask
        sub = mask
        while sub:
            if sub & first and sub in fees:
                tail = best[mask ^ sub]
                now = Plan(fees[sub] + tail.cost, (sub,) + tail.batches)
                if mask not in best or now < best[mask]:
                    best[mask] = now
            sub = (sub - 1) & mask
    return min(p for m, p in best.items() if m & required == required)


@dataclass(frozen=True)
class Quote:
    direct: int
    split_lower: int
    singles: int
    s1: int
    s2: int

    def __post_init__(self):
        for v in (self.direct, self.split_lower, self.singles, self.s1, self.s2):
            _int(v, 1)
        if max(self.direct, self.split_lower, 4) > self.singles or self.direct < 4:
            raise ValueError("inconsistent aggregate direct fees")


# portable.md, "实际接入记录". These are per-request ceil'd simulated card-ns.
STATIC = Quote(651261657, 651261657, 651261657, 170941721, 182008977)
WAVE = Quote(662072137, 669674825, 680831065, 177764117, 188055146)


def singleton(q, *, curve_error=None, short_fee=None):
    """Outer bounds on x, the equal singleton price of positions 1-3. Last = S-3x."""
    if type(q) is not Quote:
        raise ValueError("requires a four-member quote")
    s, g = q.singles, q.s1
    lo, hi = 1, (s - 1) // 3
    if curve_error is not None:
        width = 1 + 2 * _rat(curve_error)
        rmin = F(4 * (2211 + 2215), 106 * (2211 + 2317))
        rmax = F(4, 106)
        lo = max(lo, ceil(min((s - r * g - width) / (4 - r) for r in (rmin, rmax))))
        hi = min(hi, floor(max((s - r * g + width) / (4 - r) for r in (rmin, rmax))))
    if short_fee is not None:
        x = _int(short_fee, 1)
        lo, hi = max(lo, x), min(hi, x)
    if lo > hi:
        raise ValueError("singleton price assumptions contradict the total")
    return lo, hi


def padding_excluded(q, **kw):
    """Sufficient condition for no cheaper optional check of a witness."""
    lo, hi = singleton(q, **kw)
    return (
        max(hi, q.singles - 3 * lo) <= q.direct
        and min(lo, q.singles - 3 * hi) >= q.singles - q.split_lower
    )


@dataclass(frozen=True)
class Cell:
    event: str  # closed, all, or w1..w4
    low: F
    high: F
    positives: int | None = None  # total reference-positive count in this prior stratum
    hits: int | None = None  # reference positives among checked members


@dataclass(frozen=True)
class Test:
    status: str
    reserve: tuple[int, int]
    cost: tuple[F, F]
    loss: tuple[F, F]
    optimistic: F | None  # min cost subject to reserve and mean loss, relaxed singleton set


def _range(cell, checked, k, gain):
    if cell.positives is None:
        if cell.hits is not None:
            raise ValueError("hits require a total")
        return F(0), gain * min(k, 4 - checked)
    t = _int(cell.positives)
    left, right = max(0, t - 4 + checked), min(t, checked)
    if left > right:
        raise ValueError("inconsistent positive count")
    if cell.hits is not None:
        left = right = _int(cell.hits, left)
        if right > min(t, checked):
            raise ValueError("inconsistent checked positives")
    return gain * (min(k, t) - min(k, right)), gain * (min(k, t) - min(k, left))


def _extreme(box, c, high=False):
    remaining = 1 - sum(a for a, _ in box)
    value = sum(a * v for (a, _), v in zip(box, c, strict=True))
    for i in sorted(range(len(c)), key=c.__getitem__, reverse=high):
        extra = min(remaining, box[i][1] - box[i][0])
        value += extra * c[i]
        remaining -= extra
        if not remaining:
            break
    return value


def _constrained(box, c, losses, eps):
    if _extreme(box, losses) > eps:
        return None
    slopes = {F(0)}
    for i, j in combinations(range(len(c)), 2):
        if losses[i] != losses[j]:
            slope = F(c[j] - c[i]) / (losses[i] - losses[j])
            if slope > 0:
                slopes.add(slope)
    return max(
        _extreme(box, [v + a * (d - eps) for v, d in zip(c, losses, strict=True)]) for a in slopes
    )


def assess(
    q,
    kind,
    cells,
    *,
    budget,
    k,
    tolerance,
    s0_guaranteed,
    gain=1,
    coverage="logical",
    curve_error=None,
    short_fee=None,
):
    """Compare one fixed root gate to all-direct. Full expansion is always hard-supported."""
    if type(q) is not Quote or kind not in ("S1", "S2") or type(s0_guaranteed) is not bool:
        raise ValueError("invalid quote, gate, or guarantee")
    if coverage not in ("logical", "direct", "reference"):
        raise ValueError("need full coverage")
    budget, k = _int(budget), _int(k)
    eps, gain = _rat(tolerance), _rat(gain)
    if not gain:
        raise ValueError("positive hit advantage required")
    names = {"closed": 0, "all": 4}
    if kind == "S2":
        names.update({f"w{i}": 1 for i in range(1, 5)})
    if type(cells) is not tuple or any(
        type(c) is not Cell or type(c.event) is not str for c in cells
    ):
        raise ValueError("require tuple of cells")
    if set(names) != {c.event for c in cells}:
        raise ValueError("include every gate outcome, including zero probability cells")
    box = [(_rat(c.low), _rat(c.high)) for c in cells]
    if (
        any(a > b or b > 1 for a, b in box)
        or sum(a for a, _ in box) > 1
        or sum(b for _, b in box) < 1
    ):
        raise ValueError("empty or invalid mass box")
    if coverage != "logical":
        names = dict.fromkeys(names, 4)
    intervals = [_range(c, names[c.event], k, gain) for c in cells]
    losses, upper = zip(*intervals, strict=True)
    loss = _extreme(box, losses), _extreme(box, upper, True)
    d, s, g = q.direct, q.singles, q.s1 if kind == "S1" else q.s2
    x0, x1 = singleton(q, curve_error=curve_error, short_fee=short_fee)
    single = kind == "S2" and coverage == "logical"

    def fees(x):
        branch = {0: 0, 4: d, 1: x}
        return [
            g + (s - 3 * x if single and c.event == "w4" else branch[names[c.event]]) for c in cells
        ]

    def reserve(x):
        return g + max(d, x, s - 3 * x) if single else g + d

    checks = {x0, x1, min(x1, max(x0, s // 4)), min(x1, max(x0, (s + 3) // 4))}
    hard = min(map(reserve, checks)), max(map(reserve, checks))
    cost = (
        min(_extreme(box, fees(x)) for x in (x0, x1)),
        max(_extreme(box, fees(x), True) for x in (x0, x1)),
    )
    if single:
        x0, x1 = max(x0, ceil(F(s + g - budget, 3))), min(x1, budget - g)
    opt = None
    if x0 <= x1 and g + d <= budget and loss[0] <= eps:
        opt = min(_constrained(box, fees(x), losses, eps) for x in (x0, x1))
    if not s0_guaranteed:
        status = "NEED_SUPPORT"
    elif budget < d:
        status = "NO_BUDGET"
    elif opt is None or opt >= d:
        status = "DIRECT"
    elif hard[1] <= budget and loss[1] <= eps and cost[1] < d:
        status = "GROUP"
    else:
        status = "NEED_INFO"
    return Test(status, hard, cost, loss, opt)
