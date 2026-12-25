"""T82. Certified regret against a comparator whose feasibility depends on the law."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations

from decide import Lottery, Row, _sum, decide
from physical import Bill, Budget, Count, Device, Query, Request, Space, World, count
from search import Price


class Conflict(Exception):
    """No feasible plan under the comparison's declared support or quality requirements."""


@dataclass(frozen=True)
class Checkpoint:
    lower: F
    upper: F
    plan: Lottery
    vertices: int
    cells: int
    solves: int
    worst_cell: tuple


def _distance2(u, v):
    return sum((x - y) ** 2 for x, y in zip(u, v, strict=True))


def _halve(cell):
    a, b = max(
        combinations(range(len(cell)), 2), key=lambda ab: _distance2(cell[ab[0]], cell[ab[1]])
    )
    mid = tuple((x + y) / 2 for x, y in zip(cell[a], cell[b], strict=True))
    return (cell[:a] + (mid,) + cell[a + 1 :], cell[:b] + (mid,) + cell[b + 1 :])


def _span(p, r):
    # Bounds for a row on every strategy vector.
    a = r.price
    u, c, l = sum(a.gain), sum(a.spend), sum(a.coverage)
    cost = p.q.budget.cost(p.q.budget.caps)
    lo = -p.k * (p.q.fp + p.q.fn) * u - c * cost - r.target
    hi = p.k * p.q.tp * u + l * p.n - r.target
    for j in range(p.h):
        choices = (0, a.uses[j], a.uses[p.h + j])
        lo += min(choices)
        hi += max(choices)
    return lo, hi


def _magnitude(p, rows):
    ranges = tuple(_span(p, r) for r in rows)
    return max(z for l, z in ranges) - min(l for l, z in ranges)


def _radius(cell, v):
    return max(sum(abs(x - y) for x, y in zip(v, u, strict=True)) for u in cell) / 2


def _solve(p, levels, promises, randomize):
    result = decide(p, levels, promises=promises, randomize=randomize)
    if not result.plan:
        raise Conflict(result.status)
    if result.status != "OPTIMAL":
        raise ArithmeticError("need certified exact subproblems")
    return result


def mesh(p, objectives, promises, *, randomize, splits=0):
    """Yield guarantees for the best common robust plan after each local bisection.

    objectives lists one Row per generating law. Each element of promises is
    another such list. Affine interpolation mixes the whole trajectory law once.
    """
    count(splits)
    if type(randomize) is not bool:
        raise TypeError("explicit randomization permission required")
    f = tuple(r.check(p.h) for r in objectives)
    g = tuple(tuple(r.check(p.h) for r in group) for group in promises)
    n = len(f)
    if not n or any(len(row) != n for row in g):
        raise ValueError("every metric needs one row per generating law")
    constraints = tuple(r for row in g for r in row)
    span = tuple(_magnitude(p, row) for row in g)
    width = _magnitude(p, f)
    cells = [tuple(tuple(F(i == j) for j in range(n)) for i in range(n))]
    memo = {}
    calls = 0

    def best(v, radius):
        nonlocal calls
        obj = _sum(v, f)
        req = tuple(_sum(v, row) for row in g)
        relaxed = tuple(Row(r.price, r.target - s * radius) for r, s in zip(req, span, strict=True))
        key = (obj, relaxed)
        if key not in memo:
            memo[key] = _solve(p, ((obj,),), relaxed, randomize).fixed[0]
            calls += 1
        return memo[key]

    def response(targets):
        nonlocal calls
        rows = []
        for v, t in targets.items():
            obj = _sum(v, f)
            rows.append(Row(obj.price, obj.target + t))
        result = _solve(p, (tuple(rows),), constraints, randomize)
        calls += 1
        return -result.fixed[0], result.plan

    upper = None
    for _ in range(splits + 1):
        vertices = dict.fromkeys(v for cell in cells for v in cell)
        samples = {v: best(v, 0) for v in vertices}
        targets = dict(samples)
        for cell in cells:
            for v in cell:
                targets[v] = max(targets[v], best(v, _radius(cell, v)))
        lower, lower_strategy = response(samples)
        candidate, strategy = response(targets)
        if upper is None or candidate < upper:
            upper, incumbent = candidate, strategy

        def potential(cell, strategy=lower_strategy, samples=samples):
            differences = {v: strategy.value(_sum(v, f)) for v in cell}
            relaxed = max(best(v, _radius(cell, v)) - differences[v] for v in cell)
            if len(g) != 1:
                return relaxed
            # One affine promise. The opponent is feasible at SOME vertex.
            # Minimize after the two vertex maxima, never inside the max.
            attained = max(samples[v] - differences[v] + 2 * width * _radius(cell, v) for v in cell)
            return min(relaxed, attained)

        bounds = [potential(cell) for cell in cells]
        index = max(range(len(cells)), key=bounds.__getitem__)
        if bounds[index] < upper:
            upper, incumbent = bounds[index], lower_strategy
        if len(g) == 1:
            diameter = max(_radius(cells[index], v) for v in cells[index])
            assert upper - lower <= 2 * width * diameter
        assert F(0) <= lower <= upper
        yield Checkpoint(lower, upper, incumbent, len(vertices), len(cells), calls, cells[index])
        if lower == upper or len(cells[index]) < 2:
            break
        cells.extend(_halve(cells.pop(index)))


def pure_cuts(p, objectives, promises):
    """Exact regret for pure candidate and pure comparator, including isolated laws."""
    import sys
    from pathlib import Path

    from physical import dot
    from pure import frontier

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round3"))
    try:
        from moments import vertices
    finally:
        sys.path.pop(0)

    f = tuple(r.check(p.h) for r in objectives)
    g = tuple(tuple(r.check(p.h) for r in group) for group in promises)
    n = len(f)
    if not n or any(len(row) != n for row in g):
        raise ValueError("one row per law")
    base = f + tuple(r for group in g for r in group)
    columns = frontier(p, base)
    if not columns:
        raise Conflict("HARD_INFEASIBLE")
    feasible = []
    targets = {}
    for x in columns:
        gains = tuple(r.value(x) for r in f)
        applicable = [tuple(r.value(x) for r in group) for group in g]
        if all(min(v) >= 0 for v in applicable):
            feasible.append((gains, x))
        if any(max(v) < 0 for v in applicable):
            continue
        try:
            region = vertices(n, [(v, 0, max(v)) for v in applicable])
        except ValueError as e:
            if str(e) != "inconsistent summaries":
                raise
            continue
        for w in region:
            z = dot(w, gains)
            targets[w] = max(targets.get(w, z), z)
    if not feasible:
        raise Conflict("PROMISE_CONFLICT")

    def regret(pair):
        return max(z - dot(w, pair[0]) for w, z in targets.items())

    best = min(feasible, key=regret)
    return regret(best), best[1], tuple(sorted(targets))


def paired():
    actions = [Request("a", "S0", (0,)), Request("b", "S0", (1,))]
    worlds = []
    for a in (0, 1):
        for b in (0, 1):
            m = (F(1, 2), 0) if not b else (0, F(1, 2))
            worlds.append(World(m, (a, b), {"a": (a,), "b": (b,)}))

    def price(batch, reads, mode):
        return Bill(exec=2 if batch[0].key == "a" else 1 + reads[0][0])

    q = Query(Budget(Bill(exec=2)), 1, (Count("direct", 1),), min_score=1, fn=0, monitor=("b",))
    return Space(q, Device(0, price=price, complete=True), actions, worlds)


def _test():
    from decide import each

    p = paired()
    savings = tuple(Row(Price((0, 0), x)) for x in ((1, 0), (0, 1)))
    for randomize in (False, True):
        req = (each(p, (F(1, 2),) * 2),)
        results = list(mesh(p, savings, req, randomize=randomize, splits=10))
        assert results[0].lower == 0 and results[1].lower == F(1, 2)
        for c in results:
            assert c.lower <= F(1, 2) <= c.upper
            assert c.plan.value(savings[0]) == c.plan.value(savings[1]) == -2
        assert results[-1].upper < 1
        print(
            "lottery",
            randomize,
            "vertices only",
            results[0].lower,
            "vs true 1/2",
            "after",
            len(results) - 1,
            "splits",
            results[-1].lower,
            results[-1].upper,
        )
    # With a slack policy and legal lotteries, a quantitative repair bound applies.
    req = (each(p, (F(1, 4),) * 2),)
    results = list(mesh(p, savings, req, randomize=True, splits=8))
    for c in results:
        assert c.lower <= F(3, 8) <= c.upper
    print("margin 1/4", results[-1].lower, results[-1].upper)

    # A singular point invisible to all dyadic grids, using two opposite promises.
    def rates(sign):
        return tuple(Row(Price((0, 0), uses=(sign * v, 0, 0, 0))) for v in (-1, 2))

    # A first-wave choice is common to both models.
    req = (rates(1), rates(-1))
    last = list(mesh(p, savings, req, randomize=True, splits=8))[-1]
    assert last.lower == 0 and last.upper >= F(2, 3)
    print("isolated 1/3", last.lower, last.upper, "vs true 2/3")
    exact, _, knots = pure_cuts(p, savings, req)
    assert exact == F(2, 3) and (F(2, 3), F(1, 3)) in knots
    assert pure_cuts(p, savings, (each(p, (F(1, 2),) * 2),))[0] == F(1, 2)
    print("pure feasible regions, isolated point recovered", exact)
    # Without comparator-side floors vertex analysis is exact.
    free = list(mesh(p, savings, (), randomize=True, splits=1))
    assert len(free) == 1 and free[0].lower == free[0].upper == 0
    print("fixed action set", free[0].lower, free[0].upper)


def _cross():
    from decide import each
    from interior import Quad, instance

    savings = tuple(Row(Price((0, 0), x)) for x in ((1, 0), (0, 1)))
    p = instance(3)
    value = Quad(F(11, 2), -2, 7)
    seq = list(mesh(p, savings, (each(p),), randomize=True, splits=10))
    lo, hi = value.bounds()
    assert all(c.lower <= lo <= hi <= c.upper for c in seq)
    print("irrational minimax", seq[-1].lower, seq[-1].upper)
    # A lower-optimal strategy exposes cells that an upper-optimal strategy might ignore.
    costs = ((0, 4), (3, 2), (5, 0))

    def price(batch, raw, mode):
        return Bill(exec=costs[batch[0].ids[0]][int(mode)])

    actions = [
        Request(str(i), "S0", (i,), exclude=tuple(str(j) for j in range(3) if i != j))
        for i in range(3)
    ]
    worlds = [
        World((1 - j, j), (1, 1, 0), {"0": (1,), "1": (1,), "2": (0,)}, str(j)) for j in range(2)
    ]
    p = Space(
        Query(Budget(Bill(exec=5)), 1, (Count("direct", 1),), min_score=1, fn=0, fp=0),
        Device(0, price=price, complete=True),
        actions,
        worlds,
    )
    req = (each(p, (F(1, 2),) * 2),)
    pure = pure_cuts(p, savings, req)[0]
    seq = list(mesh(p, savings, req, randomize=False, splits=8))
    assert seq[-1].lower == seq[-1].upper == pure == 2
    print("refine using lower optimizer", len(seq) - 1, "splits", pure)


if __name__ == "__main__":
    _test()
    _cross()
