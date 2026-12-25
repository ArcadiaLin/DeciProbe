"""T168–169. Independent reference confirmations with hard resource caps."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
from math import comb, prod
from types import MappingProxyType

from round7.prices.packing import Point, quote


def vector(cost):
    values = tuple(cost)
    if not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError("expected nonempty integer resource vector")
    return values


def probability(p):
    if type(p) not in (Q, int) or not 0 <= p <= 1:
        raise ValueError("use exact rational probabilities")
    return Q(p)


@dataclass(frozen=True)
class Item:
    price: tuple[int, ...]
    low: Q
    high: Q | None = None

    def __post_init__(self):
        object.__setattr__(self, "price", vector(self.price))
        object.__setattr__(self, "low", probability(self.low))
        object.__setattr__(self, "high", self.low if self.high is None else probability(self.high))
        if self.low > self.high or not any(self.price):
            raise ValueError("invalid interval or free item")


def prepare(items, budget, k):
    rows, cap = tuple(items), vector(budget)
    if any(type(row) is not Item or len(row.price) != len(cap) for row in rows):
        raise ValueError("unmatched item dimensions")
    if type(k) is not int or k < 0:
        raise ValueError("negative quota")
    return rows, cap, min(k, len(rows))


def fits(cost, cap):
    return all(c <= b for c, b in zip(cost, cap, strict=True))


def capacity(rows, cap):
    # Independent contact upper bound per resource.
    bound = len(rows)
    for j, b in enumerate(cap):
        left = b
        for m, c in enumerate(sorted(r.price[j] for r in rows)):
            if left < c:
                bound = min(m, bound)
                break
            left -= c
    return bound


def gamma(n, k):
    if type(n) is not int or n < 0 or type(k) is not int or k < 0:
        raise ValueError("invalid contact or quota cap")
    if not k or n <= k:
        return Q(1)
    p = Q(k, n)
    return 1 - comb(n, k) * p**k * (1 - p) ** (n - k + 1)


def truncated(probabilities, k):
    probs = tuple(map(probability, probabilities))
    if type(k) is not int or k < 0:
        raise ValueError("invalid quota")
    if k >= len(probs):
        return sum(probs, Q(0))
    # t[j] = probability of at least j successes.
    t = [Q(1)] + [Q(0)] * k
    for p in probs:
        for j in range(k, 0, -1):
            t[j] += p * (t[j - 1] - t[j])
    return sum(t[1:], Q(0))


def prefix_bound(items, budget, k, prices):
    """Any finite family of nonnegative prices. Imposes the zero-price constraint too."""
    rows, cap, k = prepare(items, budget, k)
    rows = tuple(r for r in rows if fits(r.price, cap))
    n = capacity(rows, cap)

    def dot(a, b):
        return sum((x * y for x, y in zip(a, b, strict=True)), Q(0))

    prefix = [Q(j) for j in range(n + 1)]
    for price in prices:
        price = tuple(price)
        if len(price) != len(cap) or any(type(x) not in (int, Q) or x < 0 for x in price):
            raise ValueError("invalid nonnegative resource prices")
        total = dot(price, cap)
        gains = sorted((max(Q(0), r.high - dot(price, r.price)) for r in rows), reverse=True)
        for i, v in enumerate(gains[:n], 1):
            total += v
            prefix[i] = min(prefix[i], total)
    # Exact maxima at zero price, which also handle empty input and enforce R(0)=0.
    total = Q(0)
    for i, x in enumerate(sorted((r.high for r in rows), reverse=True)[:n], 1):
        total += x
        prefix[i] = min(prefix[i], total)
    slopes = tuple(prefix[i + 1] - prefix[i] for i in range(n))
    assert all(0 <= x <= 1 for x in slopes) and list(slopes) == sorted(slopes, reverse=True)
    return slopes, truncated(slopes, k)


@dataclass(frozen=True)
class ListBound:
    path: tuple[int, ...]
    cost: int
    value: Q
    upper: Q
    factor: Q
    contacts: int
    transitions: int


def _first_hit(rows, budget, s):
    """Bin the success probability, never the fee or failure log."""
    pmax = max(r.low for r in rows)
    if not pmax:
        return (), Q(0), 0
    step = pmax / s
    states = {0: (0, Q(0), None)}
    effort = 0
    for i, r in enumerate(rows):
        nxt = states.copy()
        for c, w, node in states.values():
            effort += 1
            fee = c + r.price[0]
            if fee > budget:
                continue
            v = w + (1 - w) * r.low
            key = v // step
            if key not in nxt or (fee, -v) < (nxt[key][0], -nxt[key][1]):
                nxt[key] = fee, v, (i, node)
        states = nxt
    _, value, node = states[max(states)]
    path = []
    while node is not None:
        i, node = node
        path.append(i)
    return tuple(reversed(path)), min(Q(1), value + len(rows) * step), effort


def shortlist(items, budget, k, *, levels):
    """One resource. Factor vs the lower-endpoint optimum, upper throughout."""
    rows, cap, k = prepare(items, budget, k)
    if type(levels) is not int or levels < 1 or len(cap) != 1:
        raise ValueError("need one cap and a positive discretization")
    ids = tuple(i for i, r in enumerate(rows) if fits(r.price, cap))
    case = tuple(rows[i] for i in ids)
    n = capacity(case, cap)
    if not k or not n:
        return ListBound((), 0, Q(0), Q(0), Q(1), n, 0)
    m = len(case)
    zero = Point(0, 0)

    def menu(which):
        return tuple((zero, Point(r.price[0], getattr(r, which))) for r in case)

    low = quote(menu("low"), cap[0], levels=levels)
    high = low if all(r.low == r.high for r in case) else quote(menu("high"), cap[0])
    path = tuple(i for i, x in enumerate(low.witness.actions) if x)
    value = truncated([case[i].low for i in path], k)
    _, upper = prefix_bound(case, cap, k, [(high.price,)])
    upper = min(upper, high.upper)
    if high.scale_upper is not None:
        upper = min(upper, high.scale_upper)
    factor = gamma(n, k) * max(Q(1, 2), 1 - Q(m, levels))
    work = low.work
    if k == 1:
        alt, first, more = _first_hit(case, cap[0], levels)
        work += more
        if high is low:
            upper = min(upper, first)
        factor = max(factor, 1 - Q(m, levels))
        v = truncated([case[i].low for i in alt], 1)
        if v > value:
            path, value = alt, v
    assert value <= upper
    return ListBound(
        tuple(ids[i] for i in path),
        sum(case[i].price[0] for i in path),
        value,
        upper,
        factor,
        n,
        work,
    )


@dataclass(frozen=True)
class Table:
    cap: tuple[int, ...]
    k: int
    rows: tuple[Item, ...]
    groups: tuple[tuple[int, ...], ...]
    action: Mapping
    lower: Q
    upper: Q
    cell_cap: int

    def run(self, buy):
        paid = []
        hits = []
        used = [0] * len(self.groups)
        balance = self.cap
        while len(hits) < self.k:
            key = tuple(used), self.k - len(hits)
            if key not in self.action:
                break
            j = self.action[key]
            i = self.groups[j][used[j]]
            fee = self.rows[i].price
            if not fits(fee, balance):
                raise ValueError("unaffordable recorded action")
            balance = tuple(a - b for a, b in zip(balance, fee, strict=True))
            used[j] += 1
            paid.append(i)
            y = buy(i)
            if type(y) is not int or y not in (0, 1):
                return "UNSUPPORTED", tuple(paid), tuple(hits), balance
            if y:
                hits.append(i)
        return "DONE", tuple(paid), tuple(hits), balance


def compile_table(items, budget, k, *, cells):
    rows, cap, k = prepare(items, budget, k)
    if type(cells) is not int or cells < 1:
        raise ValueError("supply a positive state allowance")
    live = [i for i, row in enumerate(rows) if k and fits(row.price, cap)]
    smallest = tuple(min((rows[i].price[j] for i in live), default=0) for j in range(len(cap)))
    grouped = {}
    for i in live:
        r = rows[i]
        # Only the componentwise cheapest tier permits nonuniform probabilities.
        grouped.setdefault(None if r.price == smallest else r, []).append(i)
    ids = tuple(tuple(sorted(g, key=lambda i: -rows[i].low)) for g in grouped.values())
    prices = tuple(rows[g[0]].price for g in ids)
    highs = tuple(tuple(sorted((rows[i].high for i in g), reverse=True)) for g in ids)
    limits = tuple(
        min(len(g), *(b // c for b, c in zip(cap, fee, strict=True) if c))
        for g, fee in zip(ids, prices, strict=True)
    )
    k = min(k, sum(limits))
    bound = (k + 1) * prod(x + 1 for x in limits)
    if bound > cells:
        raise OverflowError("contact-count table exceeds planning allowance")
    val = {}
    action = {}
    # A larger count in any coordinate gives a lexicographically earlier row.
    for count in product(*(range(x, -1, -1) for x in limits)):
        balance = tuple(
            b - sum(t * r[j] for t, r in zip(count, prices, strict=True)) for j, b in enumerate(cap)
        )
        if min(balance) < 0:
            continue
        val[count, 0] = (Q(0), Q(0))
        for d in range(1, k + 1):
            best = [Q(0), Q(0)]
            for i, fee in enumerate(prices):
                if count[i] >= limits[i] or not fits(fee, balance):
                    continue
                post = (*count[:i], count[i] + 1, *count[i + 1 :])
                for side, p in enumerate((rows[ids[i][count[i]]].low, highs[i][count[i]])):
                    gain = (1 - p) * val[post, d][side] + p * (1 + val[post, d - 1][side])
                    if gain > best[side]:
                        best[side] = gain
                        if side == 0:
                            action[count, d] = i
            val[count, d] = tuple(best)
    lo, hi = val[(0,) * len(ids), k]
    return Table(cap, k, rows, ids, MappingProxyType(action), lo, hi, bound)


def after(items, budget, k, receipts, *, cells):
    """Rebuild BOTH sorted endpoint queues from the actual paid identities.

    In the independent box model no evidence transfers to an unvisited item.
    The first output maps each local suffix key to its original identifier.
    """
    rows, cap, d = prepare(items, budget, k)
    used = set()
    for i, y in receipts:
        if (
            type(i) is not int
            or not 0 <= i < len(rows)
            or i in used
            or type(y) is not int
            or y not in (0, 1)
            or not fits(rows[i].price, cap)
            or not d
        ):
            raise ValueError("unsupported history")
        if (y == 1 and rows[i].high == 0) or (y == 0 and rows[i].low == 1):
            raise ValueError("outside every conditional model")
        used.add(i)
        d -= y
        cap = tuple(a - b for a, b in zip(cap, rows[i].price, strict=True))
    keys = tuple(i for i in range(len(rows)) if i not in used)
    return keys, compile_table((rows[i] for i in keys), cap, d, cells=cells)
