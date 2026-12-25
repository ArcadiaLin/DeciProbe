"""T77. Deterministic Pareto continuation DP for the finite physical language."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import chain, product

from physical import dot, exact
from search import Point, Policy, evaluate, terminal


@dataclass
class PureStats:
    states: int = 0
    generated: int = 0  # labels entering a compression
    peak: int = 0  # largest retained frontier in a DP cell
    root: int = 0  # compressed root before reinserting baselines
    guarantee: tuple = ()  # optional separate analytic bound
    error: tuple = ()  # max root envelope excess per raw score
    classes: int = 0  # max number of useful distinct gain vectors at any stop


@dataclass(frozen=True)
class PureChoice:
    status: str
    point: Point | None
    fixed: tuple
    lower: F | None
    upper: F | None
    stats: PureStats

    @property
    def gap(self):
        return None if self.lower is None or self.upper is None else self.upper - self.lower


@dataclass(frozen=True)
class _Label:
    v: tuple  # scores of an actual pure plan or partial plan
    u: tuple  # componentwise upper bounds, not necessarily jointly attainable
    plan: object


def _plus(a, b):
    return tuple(map(sum, zip(a, b, strict=True)))


def _merge(winner, other):
    return _Label(winner.v, tuple(map(max, winner.u, other.u)), winner.plan)


def _insert(grouped, labels, widths, stats):
    """Group actual scores by cells, merging the upper envelopes."""
    for x in labels:
        stats.generated += 1
        key = tuple(v // w if w else v for v, w in zip(x.v[1:], widths[1:], strict=True))
        prev = grouped.get(key)
        if prev is None:
            grouped[key] = x
        elif x.v > prev.v:
            grouped[key] = _merge(x, prev)
        else:
            grouped[key] = _merge(prev, x)


def _front(grouped, widths, stats):
    """Remove dominated representatives while retaining all upper bounds."""
    kept = []
    for x in sorted(grouped.values(), key=lambda x: x.v, reverse=True):
        # Earlier labels have at least as much in the first coordinate. In
        # two dimensions, the last retained one has the largest second score.
        start = len(kept) - 1 if len(widths) == 2 and kept else 0
        for j in range(start, len(kept)):
            if all(a >= b for a, b in zip(kept[j].v, x.v, strict=True)):
                kept[j] = _merge(kept[j], x)
                break
        else:
            kept.append(x)
    stats.peak = max(stats.peak, len(kept))
    return kept


def _leaves(p, s, prices, trim, stats):
    """Bounded multiplicities of identical gain vectors. Counts share one K."""
    empty = terminal(p, s, ())
    initial = tuple(r.score(empty) for r in prices)
    kinds = {}
    if p.k:
        for i in sorted(p.evidence(s.log)[1]):
            du = [F(0)] * p.h
            for j in s.possible:
                w = p.worlds[j]
                delta = p.q.tp + p.q.fn if w.truth[i] else -p.q.fp
                for h, mass in enumerate(w.mass):
                    du[h] += mass * delta
            gain = tuple(dot(r.gain, du) for r in prices)
            if max(gain) > 0:
                kinds.setdefault(gain, []).append(i)
    stats.classes = max(stats.classes, len(kinds))
    by_count = [[_Label(initial, initial, ())]]
    for g, members in kinds.items():
        bins = [[] for _ in range(min(p.k + 1, len(by_count) + len(members)))]
        for n in range(min(p.k, len(members)) + 1):
            add = tuple(v * n for v in g)
            take = tuple(members[:n])
            for k, front in enumerate(by_count):
                if n + k > p.k:
                    break
                bins[n + k].extend(
                    _Label(_plus(x.v, add), _plus(x.u, add), x.plan + take) for x in front
                )
        by_count = [trim(group) for group in bins]
    for x in chain.from_iterable(by_count):
        yield _Label(x.v, x.u, Policy(tuple(sorted(x.plan)), {}))


def _wave(wave, cells, fronts, trim):
    """Fold one paid feedback branch at a time, never truncate a hard branch."""
    parts = [_Label(x.v, x.u, (x.plan,)) for x in fronts[0]]
    for f in fronts[1:]:
        parts = trim(
            _Label(_plus(x.v, y.v), _plus(x.u, y.u), x.plan + (y.plan,))
            for x, y in product(parts, f)
        )
    for x in parts:
        yield _Label(x.v, x.u, Policy(wave, dict(zip(cells, x.plan, strict=True))))


def _choose(p, pool, rows, m, groups, stats, *, assess=None):
    """Filter promises and each proven priority separately on actual and outer sets."""
    potential = [x.u for x in pool if all(x.u[j] >= rows[j].target for j in range(m))]
    feasible = [x for x in pool if all(x.v[j] >= rows[j].target for j in range(m))]
    fixed = ()
    if not potential:
        status = "PROMISE_CONFLICT" if pool else "HARD_INFEASIBLE"
        return PureChoice(status, None, fixed, None, None, stats)

    def score(v, group):
        return min(v[j] - rows[j].target for j in group)

    def key(x):
        return tuple(score(x.v, g) for g in groups)

    if not feasible:
        hi = max(score(u, groups[0]) for u in potential)
        return PureChoice("UNRESOLVED", None, fixed, None, hi, stats)
    best = max(feasible, key=key)
    point = evaluate(p, best.plan) if assess is None else assess(best.plan)
    assert best.v == tuple(r.price.score(point) for r in rows)
    for g in groups:
        lo = score(best.v, g)
        hi = max(score(u, g) for u in potential)
        assert lo <= hi
        if lo != hi:
            return PureChoice("FEASIBLE", point, fixed, lo, hi, stats)
        fixed += (lo,)
        potential = [u for u in potential if score(u, g) >= lo]
    return PureChoice("OPTIMAL", point, fixed, None, None, stats)


def pure(p, levels, *, promises=(), step=0, baselines=()):
    """Maximize levels of minimum Row residuals under simultaneous promises.

    Rows follow decide.Row's check(h), price and target protocol. A scalar step
    broadcasts except on the first row. A tuple gives nonnegative widths for
    promises then levels in order, with width zero required on the first row.
    """
    prices, rows, groups, widths, m = _parameters(p, levels, promises, step)
    labels, stats = _labels(p, prices, widths, baselines)
    return _choose(p, labels, rows, m, groups, stats)


def _parameters(p, levels, promises, step):
    levels = tuple(tuple(r.check(p.h) for r in group) for group in levels)
    if not levels or any(not group for group in levels):
        raise ValueError("at least one nonempty level required")
    promises = tuple(r.check(p.h) for r in promises)
    rows = (*promises, *chain.from_iterable(levels))
    prices = tuple(r.price for r in rows)
    groups, pos = [], len(promises)
    for group in levels:
        groups.append(range(pos, pos + len(group)))
        pos += len(group)
    if type(step) is tuple:
        widths = tuple(map(exact, step))
        if len(widths) != pos or widths[0] or min(widths) < 0:
            raise ValueError("one nonnegative width per row; first must be zero")
    else:
        width = exact(step)
        if width < 0:
            raise ValueError("negative width")
        widths = (F(0),) + (width,) * (pos - 1)
    return prices, rows, groups, widths, len(promises)


def frontier(p, rows):
    """Exact nondominated policies for the given complete list of linear coordinates."""
    prices = tuple(r.check(p.h).price for r in rows)
    if not prices:
        raise ValueError("at least one coordinate")
    labels, _ = _labels(p, prices, (F(0),) * len(prices), ())
    return tuple(evaluate(p, x.plan) for x in labels)


def _labels(p, prices, widths, baselines):
    pos = len(widths)
    stats = PureStats()

    def trim(stream):
        grouped = {}
        _insert(grouped, stream, widths, stats)
        return _front(grouped, widths, stats)

    table = {}

    def visit(s):
        """Yield a missing strict descendant, resume after it enters the table."""
        stats.states += 1
        grouped = {}
        if p.stop(s):
            _insert(grouped, _leaves(p, s, prices, trim, stats), widths, stats)
        for a in p.waves(s):
            cells = p.children(s, a)
            if not cells:
                continue
            fronts = []
            for t in cells.values():
                if t not in table:
                    yield t
                if not table[t]:
                    break
                fronts.append(table[t])
            else:
                _insert(grouped, _wave(a, cells, fronts, trim), widths, stats)
        table[s] = _front(grouped, widths, stats)

    seeds = []
    for b in baselines:
        point = evaluate(p, b)
        v = tuple(price.score(point) for price in prices)
        seeds.append(_Label(v, v, point.policy))
    stack = [visit(p.start)]
    while stack:
        child = next(stack[-1], None)
        if child is None:
            stack.pop()
        else:
            stack.append(visit(child))
    root = table[p.start]
    table.clear()
    stats.root = len(root)
    if seeds and not root:
        raise AssertionError("legal baseline missing from physical language")
    stats.error = tuple(max((x.u[j] - x.v[j] for x in root), default=0) for j in range(pos))
    assert all(
        0 <= e <= len(p.worlds) * (len(p.spec) + p.n + 2) * w
        for e, w in zip(stats.error, widths, strict=True)
    )
    return root + seeds, stats


def _cross_check():
    from collections import Counter

    from decide import Row, each, expected, saving
    from enumerate_exact import all_points
    from search import Price
    from search_check import tiny

    def verify(p, pts, levels, must, width):
        def key(x):
            return tuple(min(r.value(x) for r in g) for g in levels)

        best = max((key(x) for x in pts if all(r.value(x) >= 0 for r in must)), default=None)
        out = pure(p, levels, promises=must, step=width)
        if not pts:
            assert out.status == "HARD_INFEASIBLE"
        elif best is None:
            assert out.status in (
                ("PROMISE_CONFLICT", "UNRESOLVED") if width else ("PROMISE_CONFLICT",)
            )
        else:
            assert out.fixed == best[: len(out.fixed)]
            if out.status == "OPTIMAL":
                assert out.fixed == best
            else:
                assert width and out.status in ("FEASIBLE", "UNRESOLVED")
                opt = best[len(out.fixed)]
                assert out.upper >= opt and (out.lower is None or out.lower <= opt)
        if out.point:
            x = evaluate(p, out.point.policy)
            assert any((x.value, x.cost, x.covered) == (y.value, y.cost, y.covered) for y in pts)
            assert all(r.value(x) >= 0 for r in must)
            actual = key(x)
            assert actual[: len(out.fixed)] == out.fixed
            if out.lower is not None:
                assert actual[len(out.fixed)] == out.lower
        else:
            assert out.status not in ("FEASIBLE", "OPTIMAL")
        return out.status

    counts = [Counter(), Counter()]
    for i in range(144):
        p = tiny(i)
        pts = all_points(p)
        cost = saving(p, (F(1, 3), F(2, 3)))
        cover = Row(Price((0, 0), (), (1, 1)))
        target = expected(p, (F(1, 2), F(1, 2)), epsilon=F(i % 5, 3))
        for levels, must in (
            ((each(p), (cost,)), ()),
            (((cost,), (cover,)), (target,)),
            (((cover,), (cost,)), each(p, (F(1, 3), F(-1, 4)))),
        ):
            for j, width in enumerate((0, F(3, 2))):
                counts[j][verify(p, pts, levels, must, width)] += 1
    for label, count in zip(("exact", "grid"), counts):
        print(label, dict(sorted(count.items())))


def _unsupported():
    from decide import each, saving
    from enumerate_exact import all_points
    from physical import Bill, Budget, Device, Query, Request, Space, World

    actions = [Request(k, "S0", (i,)) for i, k in enumerate("abc")]
    worlds = [
        World(
            (F(2 - j, 3) * i, F(2 - j, 3) * (1 - i)),
            (i, 1 - i, j),
            {k: (1,) for k in "abc"},
        )
        for i, j in product((0, 1), repeat=2)
    ]
    p = Space(
        Query(Budget(Bill(exec=1)), k=1, fp=0, fn=0), Device(1, complete=True), actions, worlds
    )
    opts = (each(p),)
    x = pure(p, opts)
    y = pure(p, opts, step=2)
    assert x.fixed == (F(1, 3),) and x.stats.root == 3
    assert (y.lower, y.upper) == (0, 1)
    assert {z.value for z in all_points(p)} == {(0, 0), (1, 0), (0, 1), (F(1, 3),) * 2}
    print("unsupported", x.fixed[0], "root", x.stats.root, "coarse", y.lower, y.upper)

    must = each(p, (F(1, 3),) * 2)
    cost = ((saving(p, (1, 0)),),)
    a = pure(p, cost, promises=must, step=2)
    b = pure(p, cost, promises=must, step=2, baselines=(x.point.policy,))
    c = pure(p, cost, promises=must, step=(0, 0, 2))
    assert a.status == "UNRESOLVED"
    assert b.fixed == c.fixed == (-1,)
    assert c.stats.error[:2] == (0, 0)
    print("boundary", a.status, "with baseline", b.status, "protected rows", c.status)


def _vanishing():
    from decide import Row, each
    from physical import Bill, Budget, Device, Query, Request, Space, World

    eta = F(1, 2**40)
    actions = [Request(k, "S0", (i,)) for i, k in enumerate("abc")]
    patterns = (
        ((1, 0, 0), (1, 1, 0)),
        ((0, eta, 0), (0, 1, 1)),
        ((0, 1 - eta, 0), (0, 0, 0)),
        ((0, 0, F(1, 2)), (1, 1, 1)),
        ((0, 0, F(1, 2)), (1, 0, 1)),
    )
    worlds = [World(m, y, {k: (1,) for k in "abc"}) for m, y in patterns]
    p = Space(
        Query(Budget(Bill(exec=1)), k=1, fp=0, fn=0), Device(1, complete=True), actions, worlds
    )
    x, y, z = each(p)
    cost = (Row(z.price, F(1, 2)),)
    step = (0, 2 * eta, 0)
    for levels, must, fixed in (
        (((x,),), cost + (Row(y.price, eta),), ()),
        (((y,), (x,)), cost, (eta,)),
    ):
        a = pure(p, levels, promises=must)
        b = pure(p, levels, promises=must, step=step)
        assert a.fixed == fixed + (1,) and b.fixed == fixed and (b.lower, b.upper) == (0, 1)
        assert b.stats.error == (0, eta, 0)
    print("arbitrarily small error", eta, "promise and priority gaps", b.gap)


def _large_stop(n):
    from math import comb

    from decide import each
    from physical import Bill, Budget, Count, Device, Query, Request, Space, World

    k = 24
    q = Query(Budget(Bill(exec=n)), k, (Count("direct", n),), tp=3)
    items = [Request(str(i), "S0", (i,), needs=(str(i - 1),) if i else ()) for i in range(n)]
    worlds = [
        World((j, 1 - j), tuple(int(i % 2 == j) for i in range(n)), {r.key: (1,) for r in items})
        for j in (0, 1)
    ]
    p = Space(q, Device(1, complete=True), items, worlds)
    count = sum(comb(n, i) for i in range(k + 1))
    for width in (0, 13):
        out = pure(p, (each(p),), step=width)
        s = out.stats
        assert s.states == n + 1 and s.classes == 2
        if not width:
            assert out.fixed == (12,)
        else:
            assert out.lower <= 12 <= out.upper and out.gap <= max(s.error)
        bounds = out.fixed or (out.lower, out.upper)
        print(
            "answers",
            count,
            "step",
            width,
            "generated",
            s.generated,
            "peak",
            s.peak,
            "bounds",
            *(str(b) for b in bounds),
        )


if __name__ == "__main__":
    _cross_check()
    _unsupported()
    _vanishing()
    _large_stop(100)
    _large_stop(220)
