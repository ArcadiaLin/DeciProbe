"""T111. Price classes, deterministic packing and the feedback game without a prior.

Every valid binary layout is possible. Failures are charged like successes and
can be treated as misses. A private permutation is part of the strategy, never
a distributional assumption on the population. See count-game.md for scope.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import comb, prod
from types import MappingProxyType
from typing import NamedTuple

from physical import Missing, count
from robust import _master

from . import coverage_game as windows
from .reference import Tariff
from .wide_quota import _screen


class State(NamedTuple):
    seen: tuple
    hits: tuple
    cash: int


class Order(NamedTuple):
    batch: tuple  # number of items per class
    cost: int
    reserve: int


@dataclass(frozen=True)
class Route:
    fixed: tuple | None  # (batch, fee) for each wave if a fixed window
    table: object  # State -> Order for a contingent program
    fee: int


@dataclass(frozen=True)
class Decision:
    lower: F
    upper: F
    parts: tuple
    groups: tuple
    mode: str
    grid: int = 0
    states: int = 0
    edges: int = 0
    layouts: int = 0
    calls: int = 0
    dual: tuple = ()  # sparse certificate on hit counts, not input beliefs
    randomize: bool = False

    @property
    def status(self):
        return "OPTIMAL" if self.lower == self.upper else "FEASIBLE"

    @property
    def fee(self):
        return max(w.fee for _, w in self.parts)


def _check(tariff, cash, k, randomize, feedback):
    if type(tariff) is not Tariff or not tariff.uniform:
        raise Missing("T111 needs stationary all-subset positive tariffs")
    if type(randomize) is not bool or type(feedback) is not bool:
        raise ValueError("declare both strategy permissions")
    count(cash)
    if k is not None:
        count(k)
    if len(tariff.prices[0]) > len(tariff.prices):
        raise ValueError("impossible width")


def cover(tariff, cash, k, *, randomize):
    """An affordable fallback even when no single width works for all m-subsets."""
    _check(tariff, cash, k, randomize, False)
    p = tariff.prices
    through = windows._witnesses(tariff, cash)
    n = len(through)
    h = n if k is None else min(n, k)
    if h == 0:
        return Decision(F(), F(), ((F(1), windows.Window(())),), (), "covered")
    base = {i: min(p[i]) for i in through}
    order = sorted(through, key=base.get)
    routes = windows._initial(tariff, through, order, cash)
    # Include the cheapest maximal prefix for each width. These may overlap.
    widest = max(routes, key=lambda w: len(w.ids))
    for j in range(min(n, len(p[0]))):
        w = j + 1
        ids = sorted(order, key=lambda i, j=j: p[i][j])
        batches = []
        held = 0
        for z in range(0, n - w + 1, w):
            batch = tuple(ids[z : z + w])
            fee = sum(p[i][j] for i in batch)
            if held + fee > cash:
                break
            held += fee
            batches.append(windows.Batch(batch, fee))
        if len(batches) * w > len(widest.ids):
            widest = windows.Window(tuple(batches))

    def capacity(items):
        paid = total = 0
        for i in items:
            paid += base[i]
            if paid > cash:
                break
            total += 1
        return min(h, total)

    found = widest.ids
    hi = F(capacity(i for i in order if i not in found))
    parts = ((F(1), widest),)
    lo = 1 - windows._suffix_bound(base, order, cash)[0]
    if randomize:
        pool = tuple((F(1, len(routes)), w) for w in routes)
        bound = capacity(order) * (1 - windows._minimum(through, pool))
        if bound < hi:
            hi, parts = bound, pool
    else:
        lo = F(int(lo > 0))
    return Decision(lo, hi, parts, (), "sparse-cover", randomize=randomize)


class _Limit(Exception):
    pass


class _Work:
    def __init__(self, states, offers, profiles):
        self.states, self.offers, self.profiles = states, offers, profiles
        self.nodes = self.edges = 0

    def add(self, n=1):
        self.nodes += n
        if self.states is not None and self.nodes > self.states:
            raise _Limit

    def edge(self):
        self.edges += 1
        if self.offers is not None and self.edges > self.offers:
            raise _Limit

    def entries(self, n):
        if self.profiles is not None and n > self.profiles:
            raise _Limit


def _vectors(bounds):
    return product(*(range(a + 1) for a in bounds))


def _plus(u, v):
    return tuple(x + y for x, y in zip(u, v, strict=True))


def _minus(u, v):
    return tuple(x - y for x, y in zip(u, v, strict=True))


def _complement(a, j, delta):
    return a[:j] + (a[j] + delta,) + a[j + 1 :]


class _Table:
    """All feasible class counts and informed values, with no integer budget array."""

    def __init__(self, tariff, cash, k, work):
        p = tariff.prices
        reachable, _ = _screen(p, cash)
        rows = {}
        for i in reachable:
            rows.setdefault(p[i], []).append(i)
        self._fill(tuple(rows.items()), len(rows), cash, k, work)

    def _fill(self, columns, reference, cash, k, work):
        # T123 appends count axes for single-use keys that cannot earn hits.
        self.reference = reference
        rows = tuple(r for r, _ in columns)
        self.groups = tuple(tuple(g) for _, g in columns)
        self.sizes = n = tuple(map(len, self.groups))
        self.cash = cash
        candidates = sum(n[:reference])
        self.limit = min(candidates, k) if k is not None else candidates
        self.work = work
        size = 1
        for a in n:
            size *= a + 1
            if work.states is not None and size > work.states:
                raise _Limit
        work.add(size)
        self.grid_size = size
        grid = tuple(sorted(_vectors(n), key=sum))
        self.grid = (
            grid if reference == len(n) else tuple(x for x in grid if not any(x[reference:]))
        )
        self.zero = zero = grid[0]
        self.waves = []
        for y in grid[1:]:
            width = sum(y)
            if width > len(rows[0]):
                break
            if not any(y[:reference]):
                continue
            if any(a and r[width - 1] is None for a, r in zip(y, rows, strict=True)):
                continue
            fee = sum(a * r[width - 1] for a, r in zip(y, rows, strict=True) if a)
            if fee <= cash:
                self.waves.append((y, fee))
        reach = {zero: 0}
        self.parent = {}
        for x in grid:
            if x not in reach:
                continue
            for y, fee in self.waves:
                work.edge()
                charge = reach[x] + fee
                if charge > cash:
                    continue
                z = _plus(x, y)
                if any(a > b for a, b in zip(z, n, strict=True)):
                    continue
                if charge < reach.get(z, cash + 1):
                    reach[z] = charge
                    self.parent[z] = (x, y, fee)
        self.reach = reach

        # Moving down costs one only on a reference axis. The target is
        # invariant under all changes of the auxiliary coordinates.
        best = {x: sum(x[:reference]) if x in reach else 0 for x in grid}
        for x in grid:
            for j, a in enumerate(x):
                if a:
                    v = _complement(x, j, -1)
                    best[x] = max(best[x], best[v])
        for x in reversed(grid):
            for j, a in enumerate(x):
                if a:
                    v = _complement(x, j, -1)
                    best[v] = max(best[v], best[x] - int(j < reference))
        self.target = best = {x: min(self.limit, value) for x, value in best.items()}
        self.pure = min(reach, key=lambda x: (best[_minus(n, x)], -sum(x[:reference]), reach[x]))

    def schedule(self, x):
        total = self.reach[x]
        batches = []
        while x != self.zero:
            x, y, cost = self.parent[x]
            batches.append((y, cost))
        return Route(tuple(reversed(batches)), None, total)


def _weight(n, t, x, h):
    """Probability of one specified ordered bit string within every class."""
    v = F(1)
    for a, b, c, d in zip(n, t, x, h, strict=True):
        if not d <= b <= a - c + d:
            return F()
        v *= F(comb(a - c, b - d), comb(a, b))
    return v


def _tails(batch):
    for z in _vectors(batch):
        yield z, prod(comb(a, b) for a, b in zip(batch, z, strict=True))


def _terminal(s, k):
    return min(sum(s.hits), k)


class _Control:
    """Acyclic graph of count states. Edges aggregate ordered within-wave bit strings."""

    def __init__(self, table):
        self.root = State(table.zero, table.zero, table.cash)
        self.t = table
        meter = table.work
        meter.add()
        graph = {self.root: []}
        queue = [self.root]
        for s in queue:
            if _terminal(s, table.limit) >= table.limit:
                continue
            for y, price in table.waves:
                if price > s.cash:
                    continue
                updated = _plus(s.seen, y)
                if any(a > b for a, b in zip(updated, table.sizes, strict=True)):
                    continue
                branches = []
                outcomes = y[: table.reference] + table.zero[table.reference :]
                for z, ways in _tails(outcomes):
                    meter.edge()
                    child = State(updated, _plus(s.hits, z), s.cash - price)
                    if child not in graph:
                        meter.add()
                        graph[child] = []
                        queue.append(child)
                    branches.append((child, ways))
                graph[s].append((y, price, tuple(branches)))
        self.order = sorted(graph, key=lambda s: sum(s.seen))
        self.graph = graph

    def response(self, dual):
        t = self.t
        values = {}
        hold = {}
        choices = {}
        for s in reversed(self.order):
            arms = self.graph[s]
            if not arms:
                v = _terminal(s, t.limit)
                values[s] = (
                    v * sum(p * _weight(t.sizes, r, s.seen, s.hits) for p, r in dual) if v else 0
                )
                hold[s] = 0
                continue

            def rank(arm):
                _, fee, branches = arm
                value = sum(ways * values[child] for child, ways in branches)
                reserve = fee + max(hold[child] for child, _ in branches)
                return value, -reserve

            best = max(arms, key=rank)
            choices[s] = best
            val, negative = rank(best)
            values[s], hold[s] = val, -negative
        # Occupancies are counts of ordered bit strings for this program.
        visits = {self.root: 1}
        policy = {}
        terminal = {}
        for s in self.order:
            if s not in visits:
                continue
            if s not in choices:
                terminal[s.seen, s.hits] = terminal.get((s.seen, s.hits), 0) + visits[
                    s
                ] * _terminal(s, t.limit)
                continue
            batch, cost, branches = choices[s]
            policy[s] = Order(batch, cost, hold[s])
            for child, multiplicity in branches:
                visits[child] = visits.get(child, 0) + multiplicity * visits[s]
        return Route(None, MappingProxyType(policy), hold[self.root]), values[self.root], terminal


def _payoff(table, totals, layout):
    return sum((v * _weight(table.sizes, layout, x, h) for (x, h), v in totals.items() if v), F())


def _fixed_loss(table, x, layout):
    """Here each adversarial layout is itself a feasible target set, so no truncation."""
    return sum((F(t * (n - b), n) for n, b, t in zip(table.sizes, x, layout, strict=True)), F())


def _fixed_gain(table, x, layout):
    """Expected capped hits of a uniform window, in a possibly larger layout."""
    k = table.limit
    dist = {0: F(1)}
    for n, t, b in zip(table.sizes, layout, x, strict=True):
        lower = max(0, b + t - n)
        upper = min(b, t)
        updated = {}
        for h in range(lower, upper + 1):
            p = F(comb(t, h) * comb(n - t, b - h), comb(n, b))
            for prev, mass in dist.items():
                index = min(k, prev + h)
                updated[index] = updated.get(index, 0) + p * mass
        dist = updated
    return sum((i * p for i, p in dist.items()), F())


def _matrix(rules, layouts, limit):
    """Transpose the game so exact simplex has one row per purchased program."""
    cols = {tuple(loss[i] for loss in rules): t for i, t in enumerate(layouts)}
    _, dual, prob = _master((F(limit),) * len(rules), cols)
    parts = tuple((p, r) for p, r in zip(prob, rules.values(), strict=True) if p)
    upper = max(sum(p * v for p, v in zip(prob, col, strict=True)) for col in cols)
    return parts, dual, upper


def _search(t, randomize, feedback, calls):
    work = t.work
    grid = t.grid_size

    def record(lo, hi, parts, mode, layouts=(), steps=0, dual=()):
        return Decision(
            F(lo),
            F(hi),
            parts,
            t.groups,
            mode,
            grid,
            work.nodes,
            work.edges,
            len(layouts),
            steps,
            dual,
            randomize,
        )

    x = t.pure
    route = t.schedule(x)
    first = ((F(1), route),)
    pure = t.target[_minus(t.sizes, x)]
    if not randomize or not pure:
        yield record(pure, pure, first, "price-packing")
        return
    # The deterministic route and every class permutation have the same regret bound.
    yield record(0, pure, first, "price-packing")
    if calls == 0:
        return

    if feedback:
        layouts = tuple(r for r in t.grid if t.target[r])
    else:
        layouts = tuple(r for r in t.grid if t.target[r] and sum(r) == t.target[r])

    def score(x):
        if feedback:
            return tuple(t.target[r] - _fixed_gain(t, x, r) for r in layouts)
        return tuple(_fixed_loss(t, x, r) for r in layouts)

    mode = "count-feedback" if feedback else "count-static"
    work.entries(len(layouts))
    losses = score(x)
    assert 0 <= min(losses) <= max(losses) <= pure
    rules = {losses: route}
    control = None
    steps = 0
    lower = F()
    witness = ()

    while True:
        work.entries(len(layouts) * len(rules))
        parts, dual, upper = _matrix(rules, layouts, t.limit)
        if lower > upper:
            raise ArithmeticError("inconsistent direct game bounds")
        yield record(lower, upper, parts, mode, layouts, steps, witness)
        if upper == lower or steps == calls:
            return
        if feedback:
            if control is None:
                control = _Control(t)
            candidate, gain, leaves = control.response(dual)
            payoff = sum(p * t.target[r] for p, r in dual) - gain
            losses = tuple(t.target[r] - _payoff(t, leaves, r) for r in layouts)
            assert min(losses) >= 0
        else:

            def cost(a, dual=dual):
                return sum(p * _fixed_loss(t, a, r) for p, r in dual)

            window = min(t.reach, key=lambda a: (cost(a), t.reach[a]))
            payoff = cost(window)
            losses = score(window)
            candidate = t.schedule(window)
        steps += 1
        indexed = dict(zip(layouts, losses, strict=True))
        if payoff != sum(p * indexed[r] for p, r in dual) or payoff > upper:
            raise ArithmeticError("inconsistent count response")
        if payoff > lower:
            lower, witness = payoff, dual
        if lower == upper:
            yield record(lower, upper, parts, mode, layouts, steps, witness)
            return
        if losses in rules:
            raise ArithmeticError("a strict response cannot duplicate a known program")
        yield record(lower, upper, parts, mode, layouts, steps, witness)
        rules[losses] = candidate


def refine(
    tariff, cash, k, *, randomize, feedback, states=None, offers=None, profiles=None, calls=None
):
    """Yield verified incumbents. Exhausting a resource before the first yield is allowed."""
    _check(tariff, cash, k, randomize, feedback)
    for v in (states, offers, profiles, calls):
        if v is not None:
            count(v)
    if states == 0:
        return
    try:
        table = _Table(tariff, cash, k, _Work(states, offers, profiles))
        yield from _search(table, randomize, feedback, calls)
    except _Limit:
        return


def solve(tariff, cash, k, *, randomize, feedback=True):
    """Unbounded small-domain reference. Use refine with explicit limits at scale."""
    result = None
    for result in refine(tariff, cash, k, randomize=randomize, feedback=feedback):
        pass
    if result is None or result.lower != result.upper:
        raise ArithmeticError("no count equilibrium")
    return result
