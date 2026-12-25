"""Check T165 by Cartesian products and T166 by exact wave policies and price vertices."""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
from random import Random

from round7.prices.packing import NoCompletion, Point, exact, quote
from round7.prices.packing import evaluate as route_value
from round7.prices.potential import Edge, Local, evaluate, optimize


def brute(rows, cap):
    out = {}
    for path in product(*(range(len(r)) for r in rows)):
        spent = sum(r[j].cost for r, j in zip(rows, path, strict=True))
        gain = sum(r[j].gain for r, j in zip(rows, path, strict=True))
        if spent <= cap:
            out[path] = gain
    return out


def packing():
    rng = Random(7165)
    cases = miss = skips = 0
    for _ in range(500):
        rows = [
            tuple(
                Point(rng.randrange(11), Q(rng.randrange(-10, 20), 3))
                for i in range(rng.randrange(1, 6))
            )
            for _ in range(rng.randrange(1, 6))
        ]
        cap = rng.randrange(3, 30)
        feasible = brute(rows, cap)
        if not feasible:
            skips += 1
            for solver in (exact, quote):
                try:
                    solver(rows, cap)
                except NoCompletion:
                    continue
                raise AssertionError("missed hard infeasibility")
            continue
        cases += 1
        opt = max(feasible.values())
        assert exact(rows, cap).value == opt
        fast = quote(rows, cap)
        actual = fast.witness
        assert feasible[actual.actions] == actual.value <= opt <= fast.upper
        # All breakpoints of the complete dual on individually eligible options.
        cuts = {Q(0)}
        for row, ids in zip(rows, fast.eligible, strict=True):
            for i, j in combinations(ids, 2):
                if row[i].cost != row[j].cost:
                    x = Q(row[i].gain - row[j].gain, row[i].cost - row[j].cost)
                    if x > 0:
                        cuts.add(x)
        lp = min(
            x * cap
            + sum(
                max(r[i].gain - x * r[i].cost for i in ids)
                for r, ids in zip(rows, fast.eligible, strict=True)
            )
            for x in cuts
        )
        assert lp == fast.upper
        assert all(
            all(i in ids for i, ids in zip(path, fast.survivors, strict=True))
            for path, v in feasible.items()
            if v == opt
        )
        for steps in (1, 7, 17):
            res = quote(rows, cap, levels=steps)
            value = feasible[res.witness.actions]
            assert actual.value <= value <= opt and (
                res.scale_upper is None or opt <= res.scale_upper
            )
            assert (opt - value) * steps <= len(rows) * (opt - res.anchor.value)
        miss += actual.value < opt
    row = (Point(0, 0), Point(2, Q(19, 10)), Point(3, 3))
    assert exact([row, row], 4).value == Q(19, 5)
    assert quote([row, row], 4).upper == 4
    assert quote([row, row], 4, levels=20).witness.value == Q(19, 5)
    for n in (10, 1000):
        z = Point(0, 0)
        rows = [(z, Point(n + 1, n + 2)), (z, Point(n, n)), (z, Point(n, n))]
        assert quote(rows, 2 * n).witness.value == n + 2 and exact(rows, 2 * n).value == 2 * n
    print("integer routing", cases, "infeasible", skips, "rounding strictly loose", miss)


def direct(p, c):
    return (Local(), Local((1,)), Local((), (Edge((c,), ((p, 1), (1 - p, 0))),)))


def price_vertices(probs, costs, cap, k):
    # max(0,p-p*mu-c*lambda) changes slope on c*lambda+p*mu=p.
    lines = [(1, 0, 0), (0, 1, 0), *((c, p, p) for c, p in zip(costs, probs, strict=True))]
    best = None
    for (a, b, x), (c, d, y) in combinations(lines, 2):
        det = a * d - b * c
        if det == 0:
            continue
        l, m = Q(x * d - y * b, det), Q(a * y - c * x, det)
        if l >= 0 and m >= 0:
            v = (
                l * cap
                + m * k
                + sum(max(0, p - p * m - price * l) for p, price in zip(probs, costs, strict=True))
            )
            best = v if best is None else min(best, v)
    return best


def decision_problem(probs, costs, cap, k):
    n = len(probs)
    blocks = tuple(direct(p, c) for p, c in zip(probs, costs, strict=True))
    report = optimize(blocks, (cap, k), max_calls=100)
    assert report.closed and report.upper == price_vertices(probs, costs, cap, k)
    grid = (*report.trace, (Q(0), Q(1)))
    steps = 0

    @lru_cache(None)
    def solve(todo, pos, b):
        nonlocal steps
        local = tuple(blocks[j] for j in todo) + ((Local((1,) * pos),),)
        w = min(evaluate(local, (b, k), prices)[0] for prices in grid)
        value = min(k, pos)
        assert w >= value
        for r in range(1, len(todo) + 1):
            for subset in combinations(todo, r):
                # Every singleton has an extra charge. Larger waves share a discount.
                charge = sum(costs[j] for j in subset) + (r == 1)
                if b < charge:
                    continue
                children = tuple(j for j in todo if j not in subset)
                ev = post = Q(0)
                for bits in product((0, 1), repeat=r):
                    mass = Q(1)
                    for j, bit in zip(subset, bits, strict=True):
                        mass *= probs[j] if bit else 1 - probs[j]
                    after, child = solve(children, pos + sum(bits), b - charge)
                    ev += mass * after
                    post += mass * child
                assert ev <= post <= w
                steps += 1
                value = max(value, ev)
        return value, w

    got, _ = solve(tuple(range(n)), 0, cap)
    assert got <= report.upper
    return steps, len(report.trace)


def check_potential():
    rng = Random(7166)
    steps = calls = 0
    for _ in range(65):
        n = rng.randrange(1, 6)
        probs = tuple(Q(rng.randrange(5), 4) for _ in range(n))
        costs = tuple(rng.randrange(1, 4) for _ in range(n))
        cap, k = rng.randrange(0, 10), rng.randrange(0, n + 1)
        x, y = decision_problem(probs, costs, cap, k)
        steps += x
        calls += y
    # Shared quota and adaptive retightening at the new paid state.
    block = direct(Q(1, 2), 1)
    root = optimize((block, block), (2, 1), max_calls=10)
    positive = optimize((block, (Local((1,)),)), (1, 1), max_calls=10)
    negative = optimize((block,), (1, 1), max_calls=10)
    assert root.upper == positive.upper == 1 and negative.upper == Q(1, 2)
    assert (positive.upper + negative.upper) / 2 == Q(3, 4) < root.upper
    # A local low tier has an eligible posterior, with a possible paid reference upgrade.
    coin = ((Q(1, 2), 2), (Q(1, 2), 3))
    rich = (
        Local(),
        Local((1,)),
        Local((Q(1, 2),), (Edge((2, 1), ((Q(3, 4), 1), (Q(1, 4), 0))),)),
        Local((-Q(1, 2),), (Edge((2, 1), ((Q(1, 4), 1), (Q(3, 4), 0))),)),
        Local((), (Edge((1, 0), coin), Edge((2, 1), ((Q(1, 2), 1), (Q(1, 2), 0))))),
    )
    for a, b, m in product([Q(i, 8) for i in range(5)], repeat=3):
        high = max(0, 1 - m)
        after = [
            max(0, q - m, p * high - 2 * a - b)
            for q, p in ((Q(1, 2), Q(3, 4)), (-Q(1, 2), Q(1, 4)))
        ]
        want = max(0, Q(1, 2) * high - 2 * a - b, sum(after) / 2 - a)
        x, demand = evaluate([rich], (0, 0, 0), (a, b, m))
        assert demand.net((a, b, m)) == x == want
    initial = optimize([rich] * 3, (4, 1, 2), max_calls=1)
    final = optimize([rich] * 3, (4, 1, 2), max_calls=32)
    assert final.closed and 0 <= initial.relaxation_floor <= final.upper <= initial.upper
    print(
        "price potentials 65 cases",
        steps,
        "feasible waves",
        calls,
        "pricing calls, joint relaxation",
        final.upper,
        "retightened",
        Q(3, 4),
    )


def regressions():
    # A reused one-shot input must never silently become a cheaper empty menu.
    for solver in (quote, exact):
        try:
            solver(iter([iter([Point(2, 1)])]), 1)
        except NoCompletion:
            pass
        else:
            raise AssertionError("mandatory wave disappeared")
    one = (Point(2, 1),)
    assert route_value(iter([iter(one)]), iter([0])) == exact([one], 2)
    a = Local(iter([1, Q(1, 2)]))
    r = optimize(iter([iter([a])]), iter([1]), max_calls=10)
    assert r.closed and r.upper == 1
    branch = Edge(iter([1]), iter([iter([Q(1), 0])]))
    extra = Local((), iter([branch]))
    r = optimize(iter([iter([a, extra])]), (1, 1), max_calls=20)
    assert r.closed and r.upper == 1

    # A conditional mean comparison at one slot price cannot be reused at another.
    def mixed(w):
        return (Local((1,)), Local((Q(1, 2),) * 2), Local((), (Edge((), ((w, 0), (1 - w, 1))),)))

    approximate, actual = (mixed(p) for p in (Q(1, 4), Q(3, 4)))
    assert all(evaluate([g], (1,), (0,))[0] == 1 for g in (approximate, actual))
    assert [evaluate([g], (1,), (Q(1, 2),))[0] for g in (approximate, actual)] == [Q(5, 8), Q(7, 8)]
    # A wave selects a possible positive after seeing the bits. Charging only
    # that block and applying its marginal prior underestimates the true value.
    selected = sum(max(a, b) for a, b in product(range(2), repeat=2))
    assert (
        Q(selected, 4)
        == Q(3, 4)
        > evaluate([direct(Q(1, 2), 1)] * 2, (1, 1), (Q(1, 2), 0))[0]
        == Q(1, 2)
    )
    print("one-shot inputs, repricing and wave selection counterexamples verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    packing()
    check_potential()
    regressions()
