"""T99.2. Zero reference regret for every admissible law, at minimum worst cost.

Without assumptions connecting unverified items and observations, the all-negative
history forces a full reference scan even with LIMIT 1. Specialization to
unchanging per-item prices by batch width and no disjoint padding requests.
"""

from dataclasses import dataclass
from itertools import combinations

from physical import Bill, Missing, Wave, count, ordered

from .contract import Denied
from .guards import Board
from .plans import Program
from .running import Send, Stop


@dataclass(frozen=True)
class Tariff:
    """Exact costs by position and direct batch width 1..W.

    uniform=True warrants stationarity, any order/subset at those prices,
    no extra requests or discounts unlocked by receipts. It does not assert
    that reads always succeed. That separate guarantee belongs to Board.good.
    """

    prices: tuple[tuple[int, ...], ...]
    uniform: bool = False

    def __post_init__(self):
        xs = tuple(ordered(row) for row in ordered(self.prices))
        if not xs or not xs[0] or any(len(row) != len(xs[0]) for row in xs):
            raise ValueError("one price per width for every item")
        if any(not count(x) for row in xs for x in row):
            raise ValueError("positive integer fees required")
        object.__setattr__(self, "prices", xs)


@dataclass(frozen=True)
class Packing:
    lower: int
    upper: int
    alternative: int | None  # lower bound with the full single wave forbidden
    fixed: int
    schedule: tuple[tuple[int, ...], ...]
    checks: int


def pack(tariff, *, checks=0):
    """Admissible price relaxation plus two constructive assignments and optional exact search."""
    if type(tariff) is not Tariff or tariff.uniform is not True:
        raise Missing("B2 need stable additive prices for every materialized width")
    if checks is not None:
        count(checks)
    p = tariff.prices
    n, w = len(p), len(p[0])
    if w > n:
        raise ValueError("only materializable widths are permitted")
    ids = range(n)
    base = tuple(map(min, p))
    gap = [0] + [sum(sorted(p[i][k - 1] - base[i] for i in ids)[:k]) for k in range(1, w + 1)]
    dp = [(0, 0)]
    for j in range(1, n + 1):
        dp.append(min((dp[j - k][0] + gap[k], k) for k in range(1, min(w, j) + 1)))
    lower = sum(base) + dp[n][0]
    alternative = (
        sum(base) + min(dp[n - k][0] + gap[k] for k in range(1, min(w, n - 1) + 1))
        if n > 1
        else None
    )

    def cost(batch):
        return sum(p[i][len(batch) - 1] for i in batch)

    def expense(route):
        return sum(cost(batch) for batch in route)

    # Best full widths with one smaller tail, with its cheapest item assignment.
    def fixed(k):
        tail = n % k
        if not tail:
            return tuple(tuple(ids[i : i + k]) for i in range(0, n, k))
        order = sorted(ids, key=lambda i: (p[i][tail - 1] - p[i][k - 1], i))
        return tuple(tuple(order[i : i + k]) for i in range(tail, n, k)) + (tuple(order[:tail]),)

    best = min((fixed(k) for k in range(1, w + 1)), key=expense)
    fixed_price = upper = expense(best)
    j, sizes = n, {}
    while j:
        k = dp[j][1]
        sizes[k] = sizes.get(k, 0) + 1
        j -= k
    remaining, assign = set(ids), []
    for k in sorted(sizes, key=lambda t: (-gap[t], t)):
        count_k = k * sizes[k]
        items = sorted(remaining, key=lambda i: (p[i][k - 1] - base[i], i))[:count_k]
        remaining.difference_update(items)
        assign.extend(tuple(items[i : i + k]) for i in range(0, count_k, k))
    if expense(assign) < upper:
        best, upper = tuple(assign), expense(assign)
    if lower == upper or checks == 0:
        return Packing(lower, upper, alternative, fixed_price, best, 0)

    def options(items):
        # Every unordered partition has exactly one block containing its smallest member.
        for k in range(min(len(items), w), 0, -1):
            for rest in combinations(items[1:], k - 1):
                yield (items[0],) + rest

    # Explicit stack. Unfinished searches keep the original relaxation and incumbent.
    root = tuple(ids)
    stack = [(root, 0, (), options(root))]
    work = 0
    while stack and lower < upper and (checks is None or work < checks):
        items, spent, route, batches = stack[-1]
        block = next(batches, None)
        if block is None:
            stack.pop()
            continue
        work += 1
        used = set(block)
        left = tuple(i for i in items if i not in used)
        bill = spent + cost(block)
        if bill + sum(base[i] for i in left) + dp[len(left)][0] >= upper:
            continue
        if not left:
            best, upper = route + (block,), bill
        else:
            stack.append((left, bill, route + (block,), options(left)))
    return Packing(upper if not stack else lower, upper, alternative, fixed_price, best, work)


@dataclass(frozen=True)
class Answer:
    status: str
    capacity: int
    cost: Packing
    plan: Program | None
    must_start_full: bool | None


def _fees(board, frame, batch):
    values = board.price(frame.state, batch)
    if values is None:
        raise Missing("B2 missing direct or group tariff")
    values = ordered(values)
    if len(values) != len(batch) or any(v is None for v in values):
        raise Missing("B2 incomplete direct or group tariff")
    return values


def prices(board: Board, *, certified=False):
    """Read public prices only, using the caller's width-only stationarity guarantee."""
    if certified is not True or board.hard is not True:
        raise Missing("B2 exact stable width tariffs must be certified by the adapter")
    f = board.frame()
    n = f.contract.n
    keys = tuple(f.singles.get((f.contract.ref, i)) for i in range(n))
    if not n or not set(keys) <= f.spec.keys():
        raise Missing("B2 incomplete reference domain")
    table = [[] for i in range(n)]
    for w in range(1, min(n, f.width) + 1):
        for i in range(0, n, w):
            batch = tuple(f.spec[keys[(i + k) % n]] for k in range(w))
            if not board.shape(batch):
                raise Missing("B2 unsupported direct shape")
            values = _fees(board, f, batch)
            for r, price in zip(batch, values, strict=True):
                if not count(price):
                    raise Missing("B2 width tariffs require strictly positive prices")
                row = table[r.ids[0]]
                if len(row) == w - 1:
                    row.append(price)
                elif row[-1] != price:
                    raise Missing("B2 prices depend on other batch properties")
    return Tariff(tuple(table), True)


def universal(board: Board, tariff: Tariff, *, checks=0):
    """Minimize worst-case spend subject to matching the capped reference on every law.

    The class permits every binary reference assignment with the same ancillary
    observations. A group, if present, intersects all reference items.
    """
    if not board.closed_menu:
        raise Missing("B2 new requests can lower the price of a later direct wave")
    if tariff != prices(board, certified=tariff.uniform):
        raise Missing("B2 price schedule does not match this execution profile")
    packing = pack(tariff, checks=checks)
    f = board.frame()
    c = f.contract
    q = c.query
    p = tariff.prices
    if (
        not c.k
        or board.hard is not True
        or board.probes
        or not 0 < c.threshold < 1
        or q.min_tier > c.ref
        or q.min_score > c.threshold
        or q.budget.minimize != ("exec",)
        or (len(p), len(p[0])) != (c.n, min(c.n, f.width))
    ):
        raise Missing("require positive K, reference eligibility, fixed direct waves and exec cost")
    ids = tuple(range(c.n))
    keys = tuple(f.singles.get((c.ref, i)) for i in ids)
    if not set(keys) <= f.good.intersection(f.ready):
        raise Missing("B2 each reference direct call needs an availability and success guarantee")
    extra = []
    for r in f.spec.values():
        if r.kind == "S0":
            if r.tier != c.ref or r.account != "exec" or r.needs or r.exclude or r.when:
                raise Missing("reference direct requests must stay freely available")
        elif r.grouped and set(r.ids) == set(ids):
            (fee,) = _fees(board, f, (r,))
            extra.append(count(fee))
        else:
            raise Missing("a disjoint auxiliary call may change the width and price")
    b = q.budget
    cap = min(cap - b.charge(Bill(audit=b.hold), axes) for axes, cap in b.rows() if "exec" in axes)
    if packing.lower > cap:
        return Answer("PROMISE_CONFLICT", cap, packing, None, None)
    if packing.upper > cap:
        return Answer("UNRESOLVED", cap, packing, None, None)
    schedule = tuple(Wave(tuple(keys[i] for i in block)) for block in packing.schedule)
    for w in schedule:
        quote = board.quote(f, w)
        if quote != Bill(exec=sum(p[f.spec[k].ids[0]][len(w.keys) - 1] for k in w.keys)):
            raise Missing("B2 inconsistent width tariff")

    def step(frame):
        history = tuple(w for w, z in frame.state.history)
        pos = len(history)
        if frame.contract != c or history != schedule[:pos]:
            raise Denied("FOREIGN_PREFIX")
        if len(frame.valid) != sum(len(w.keys) for w in history):
            raise Denied("UNRESOLVED_REFERENCE")
        returned = tuple(i for i in ids if frame.top.get(i) == (c.ref, 1))
        if frame.can_stop and (len(returned) >= c.k or pos == len(schedule)):
            return Stop(returned[: c.k], "CAP_REACHED" if len(returned) >= c.k else "EXHAUSTED")
        if pos == len(schedule):
            raise Denied("UNRESOLVED_REFERENCE")
        return Send(schedule[pos], "REFERENCE_GUARANTEE", schedule[pos + 1 :], at_quote=True)

    forced = (packing.alternative is None or packing.alternative > cap) and (
        not extra or min(extra) + packing.lower > cap
    )
    return Answer(
        "OPTIMAL" if packing.lower == packing.upper else "FEASIBLE",
        cap,
        packing,
        Program("universal_reference", step),
        True if forced else None,
    )
