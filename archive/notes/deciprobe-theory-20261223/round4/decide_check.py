"""Independent tiny LP vertices vs T74 column and penalty generation."""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations

from decide import Row, decide, each, expected, saving
from enumerate_exact import all_points
from physical import Bill, Budget, Device, Query, Request, Space, World, dot
from physical_check import requires
from search import Price, evaluate
from search_check import tiny


def equations(system):
    n = len(system)
    arr = [list(map(F, row)) for row in system]
    for col in range(n):
        pivot = next((i for i in range(col, n) if arr[i][col]), None)
        if pivot is None:
            return None
        arr[pivot], arr[col] = arr[col], arr[pivot]
        arr[col] = [x / arr[col][col] for x in arr[col]]
        for i in range(n):
            if i != col and arr[i][col]:
                arr[i] = [a - b * arr[i][col] for a, b in zip(arr[i], arr[col], strict=True)]
    return tuple(r[-1] for r in arr)


def vertex(points, promises, objectives):
    # Variables are positive support probabilities, plus the stage guarantee z.
    # Examine every choice of active inequalities, including simultaneous ties.
    rows = tuple(tuple(r.value(x) for x in points) for r in promises + objectives)
    best = None
    for size in range(1, min(len(rows), len(points)) + 1):
        for ids in combinations(range(len(points)), size):
            mat = [
                tuple(r[i] for i in ids) + (int(j >= len(promises)) * (-1),)
                for j, r in enumerate(rows)
            ]
            for chosen in combinations(mat, size):
                system = [(1,) * size + (0, 1)] + [r + (0,) for r in chosen]
                sol = equations(system)
                if (
                    sol is not None
                    and min(sol[:-1]) > 0
                    and all(dot(r, sol) >= 0 for r in mat)
                    and (best is None or best < sol[-1])
                ):
                    best = sol[-1]
    return best


def verify_decision(p, points, levels, must, randomize):
    out = decide(p, levels, promises=must, randomize=randomize)
    value = ()
    if randomize:
        checks = must
        for group in levels:
            z = vertex(points, checks, group)
            if z is None:
                break
            value += (z,)
            checks += tuple(Row(r.price, r.target + z) for r in group)
    else:
        feasible = [x for x in points if all(r.value(x) >= 0 for r in must)]
        if feasible:
            value = max(tuple(min(r.value(x) for r in group) for group in levels) for x in feasible)
    if not points:
        assert out.status == "HARD_INFEASIBLE"
    elif not value:
        assert out.status == "PROMISE_CONFLICT", out
    else:
        assert out.status == "OPTIMAL" and out.fixed == value, (out, value)
        assert all(out.plan.value(r) >= 0 for r in must)
        assert tuple(out.plan.score(group) for group in levels) == value
        assert randomize or len(out.plan.parts) == 1
        for _, x in out.plan.parts:
            y = evaluate(p, x.policy)
            assert (x.value, x.cost, x.covered) == (y.value, y.cost, y.covered)
    for cap in (0, 1, 3):
        limited = decide(
            p,
            levels,
            promises=must,
            randomize=randomize,
            calls=cap,
            expansions=2 * cap,
            baselines=(points[0].policy,) if points else (),
        )
        assert limited.calls <= cap and limited.expansions <= 2 * cap
        assert limited.fixed == value[: len(limited.fixed)]
        if limited.plan:
            assert limited.status in ("FEASIBLE", "OPTIMAL") and value
            assert all(limited.plan.value(r) >= 0 for r in must)
            assert all(
                limited.plan.score(group) == v
                for group, v in zip(levels, limited.fixed, strict=False)
            )
            assert randomize or len(limited.plan.parts) == 1
        if limited.status == "OPTIMAL":
            assert limited.fixed == value
        elif value:
            assert limited.status in ("UNRESOLVED", "FEASIBLE")
            z = value[len(limited.fixed)]
            assert limited.lower is None or limited.lower <= z
            assert limited.upper is None or limited.upper >= z
    return out.status


def sweep():
    hist = Counter()
    for idx in range(144):
        p = tiny(idx)
        pts = all_points(p)
        if len(pts) > 8 or not pts and idx % 13:
            continue
        prior = (F(1, 3), F(2, 3))
        cost = saving(p, prior)
        welfare = expected(p, prior)
        cover = Row(Price((0, 0), (), prior))
        threshold = expected(p, prior, epsilon=F(idx % 5, 3))
        tests = (
            ((each(p), (cost,)), ()),
            (((cost,),), (threshold,)),
            (((cover,), (welfare,)), (Row(cost.price, -(idx % 4)),)),
            ((each(p, (F(1, 3), F(-1, 2))),), (Row(welfare.price, F(idx % 3 - 2, 2)),)),
        )
        for levels, must in tests:
            for randomize in (True, False):
                hist[verify_decision(p, pts, levels, must, randomize)] += 1
    print(
        "finite vertices and pure policies",
        dict(sorted(hist.items())),
        "interrupted",
        3 * sum(hist.values()),
    )


def switching():
    # Promise just above a cheap point. The algorithm cannot guess a universal penalty.
    tiny_gain = F(1, 128)
    p = Space(
        Query(Budget(Bill(exec=1)), tp=tiny_gain, fn=0, min_score=1),
        Device(0, complete=True),
        [Request("a", "S0", (0,))],
        [World((1,), (1,), {"a": (1,)})],
    )
    cost = saving(p, (1,))
    target = expected(p, (1,), floor=tiny_gain / 2)
    a = decide(p, ((cost,),), promises=(target,), randomize=True)
    b = decide(p, ((cost,),), promises=(target,), randomize=False)
    assert a.fixed == (F(-1, 2),) and b.fixed == (-1,)
    assert a.plan.value(target) == 0 and a.plan.value(cost) == F(-1, 2)
    assert a.penalty_rounds <= 3
    assert {a.plan.draw(lambda n, j=j: j).move for j in range(2)} == {
        (),
        b.plan.parts[0][1].policy.move,
    }
    requires(TypeError, lambda: Price((1,), False))
    requires(TypeError, lambda: decide(p, ((cost,),), randomize=None))
    print(
        "quality gain",
        tiny_gain,
        "mixed cost",
        -a.fixed[0],
        "pure cost",
        -b.fixed[0],
        "rounds",
        a.penalty_rounds,
    )


if __name__ == "__main__":
    sweep()
    switching()
