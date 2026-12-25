"""Independent T87-T88 multi-objective tests by complete labeled expansion.

Pure optima are computed directly over all_points. For randomized optima the
master is the same T74 solver, but its scalar oracle is the labeled T73 search.
Every returned column is replayed on every hard world including zero-mass paths.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import product

from decide import Row, each, expected, saving
from enumerate_exact import all_points
from mosaic import Mosaic
from mosaic_check import Trial, _local, _receipt, _vector, flatten, price, shape, trials
from physical import Bill, Budget, Count, Feedback, Query, Request
from runtime import Intent
from search import Price

PRIOR = (F(1, 3), F(2, 3))


def _tasks(m, randomize):
    eff = saving(m, PRIOR)
    yield Intent((each(m), (eff,)), (), randomize)
    act = Row(Price((0, 0), uses=(0, 0, 1, -1)))
    threshold = expected(m, PRIOR, epsilon=F(1, 2))
    yield Intent(((act,), (eff,)), (threshold,), randomize)


def _exact_pure(rows, floor):
    """Evaluate the two explicit objectives without any frontier or bound."""
    best = [None, None]
    for x in rows:
        gain = x.value[0] + 2 * x.value[1]
        eff = -(F(x.cost[0]) + 2 * x.cost[1]) / 3
        score = min(x.value), eff
        if best[0] is None or best[0] < score:
            best[0] = score
        if gain >= 3 * floor:
            score = x.uses[2] - x.uses[3], eff
            if best[1] is None or best[1] < score:
                best[1] = score
    missing = "PROMISE_CONFLICT" if rows else "HARD_INFEASIBLE"
    return tuple(("OPTIMAL", v) if v is not None else (missing, ()) for v in best)


def _bound(status, fixed, lower, upper, truth):
    feasible, optimal = truth
    if status in ("HARD_INFEASIBLE", "PROMISE_CONFLICT"):
        assert status == feasible
    assert fixed == optimal[: len(fixed)]
    if status == "OPTIMAL":
        assert truth == (status, fixed)
    elif feasible == "OPTIMAL":
        assert status in ("FEASIBLE", "UNRESOLVED")
        target = optimal[len(fixed)]
        assert lower is None or lower <= target
        assert upper is None or upper >= target


def _performance(intent, result, value):
    """Promises apply to the entire lottery, never to its selected columns separately."""
    assert all(value(r) >= 0 for r in intent.promises)
    scores = tuple(min(value(r) for r in g) for g in intent.levels)
    assert scores[: len(result.fixed)] == result.fixed
    if result.lower is not None:
        assert scores[len(result.fixed)] == result.lower


def _column(point, flat, members, vectors):
    assert _vector(point) == _vector(point.policy)
    assert _vector(point) in vectors
    return _receipt(point.policy, flat, members)


def _choice(intent, result, truth, flat, members, vectors):
    _bound(result.status, result.fixed, result.lower, result.upper, truth)
    if result.plan is None:
        assert result.status not in ("FEASIBLE", "OPTIMAL")
        return 0
    assert truth[0] == "OPTIMAL" and result.status in ("FEASIBLE", "OPTIMAL")
    parts = result.plan.parts
    assert len(parts) == 1 or intent.randomize
    assert all(w >= 0 for w, _ in parts) and sum(w for w, _ in parts) == 1
    _performance(intent, result, result.plan.value)
    return sum(_column(x, flat, members, vectors) for _, x in parts)


def _grid(intent, result, truth, flat, members, vectors, widths):
    _bound(result.status, result.fixed, result.lower, result.upper, truth)
    # Independent labeled-world error bound, even if the anonymous table is very small.
    scale = len(flat.worlds) * (len(flat.spec) + flat.n + 2)
    depth = min(len(flat.spec), sum(flat.q.budget.caps[:3]))
    terminal = min(flat.n, flat.device.width * depth)
    balanced = 1 + terminal + depth * (1 + (len(flat.worlds) - 1).bit_length())
    assert all(
        0 <= error <= bound <= min(scale, balanced) * step
        for error, bound, step in zip(
            result.stats.error, result.stats.guarantee, widths, strict=True
        )
    )
    if not any(widths):
        assert (result.status, result.fixed) == truth
    if result.point is None:
        assert result.status not in ("FEASIBLE", "OPTIMAL")
        return 0
    assert result.status in ("FEASIBLE", "OPTIMAL")
    _performance(intent, result, lambda r: r.value(result.point))
    return _column(result.point, flat, members, vectors)


def check_suite():
    mixed, pure, grid, caps = (Counter() for _ in range(4))
    exact_worlds = grid_worlds = partial_worlds = 0
    distinct = cases = 0
    for case in trials():
        m = Mosaic(
            case.q,
            case.blocks,
            width=case.width,
            shape=shape,
            price=price,
            complete=True,
        )
        flat, members = flatten(case)
        assert flat.reference_utility() == m.reference_utility()
        rows = all_points(flat)
        vectors = {_vector(p) for p in rows}
        floor = expected(flat, PRIOR, epsilon=F(1, 2)).target
        labeled = _exact_pure(rows, floor)
        cases += 1

        for allow in (True, False):
            for i, intent in enumerate(_tasks(m, allow)):
                if allow:
                    other = intent.plan(flat)
                    truth = (other.status, other.fixed)
                    distinct += truth != labeled[i]
                else:
                    truth = labeled[i]
                result = m.optimize(intent)
                assert (result.status, result.fixed) == truth, (case.name, i, allow, truth)
                (mixed if allow else pure)[result.status] += 1
                exact_worlds += _choice(intent, result, truth, flat, members, vectors)

                seeds = tuple(x.policy for _, x in result.plan.parts) if result.plan else ()
                for calls in (0, 2):
                    limited = m.optimize(intent, calls=calls, expansions=2 * calls, baselines=seeds)
                    assert limited.calls <= calls and limited.expansions <= 2 * calls
                    partial_worlds += _choice(intent, limited, truth, flat, members, vectors)
                    caps[limited.status] += 1
                if allow:
                    continue
                for step, baselines in ((F(3, 2), ()), ((0, 0, F(1, 4)), seeds)):
                    widths = step if type(step) is tuple else (0, step, step)
                    coarse = m.pure(intent, step=step, baselines=baselines)
                    grid_worlds += _grid(intent, coarse, truth, flat, members, vectors, widths)
                    if baselines:
                        assert coarse.point is not None
                    grid[coarse.status] += 1
    print("queries", cases, "different pure vs lottery outcomes", distinct)
    for name, stats in (("lottery", mixed), ("pure", pure), ("grid", grid), ("caps", caps)):
        print(name, sum(stats.values()), dict(sorted(stats.items())))
    print("replayed worlds exact/grid/caps", exact_worlds, grid_worlds, partial_worlds)


def check_twins():
    """Two distinct histories lead to one inventory. A pure policy needs both branches."""
    local = _local(
        [Request("lo", "S0", (0,))],
        [
            ((p * y, p * (1 - y)), (y,), {"lo": (F(bit, 2),)})
            for y, bit in product((0, 1), repeat=2)
            for p in (F(1 + (bit == 0), 3),)
        ],
    )
    q = Query(Budget(Bill(exec=1)), 1, (Count("direct", 2),), fn=0)
    case = Trial("twins", q, ((2, local),), 2)
    flat, members = flatten(case)
    rows = all_points(flat)
    vectors = {_vector(p) for p in rows}
    m = Mosaic(q, case.blocks, width=2, shape=shape, price=price, complete=True)
    target = F(2, 9)
    values = (target, -target)
    assert any(x.value == values for x in rows)
    # The unordered outcomes 00, 01 or 10, 11 have masses 4/9, 4/9, 1/9.
    assert all(4 * a + 4 * b + c != 2 for a, b, c in product((0, 1), repeat=3))
    intent = Intent(((saving(m, PRIOR),),), each(m, values), False)
    truth = ("OPTIMAL", (F(-1),))
    pure = m.pure(intent)
    _grid(intent, pure, truth, flat, members, vectors, (0, 0, 0))
    assert pure.point.value == values
    plan = pure.point.policy

    def play(a, b):
        def observe(orders):
            assert len(orders) == 2
            return Feedback(((F(a, 2),), (F(b, 2),)), Bill(exec=1))

        return bool(plan.execute(observe).returned)

    assert play(0, 1) != play(1, 0)
    assert not play(0, 0) and not play(1, 1)
    print("ordered outcomes required", values[0], values[1])
    rough = m.pure(intent, step=2)
    assert rough.status == "UNRESOLVED" and rough.point is None
    restored = m.pure(intent, step=2, baselines=(plan,))
    assert restored.status == "OPTIMAL"
    for result in (rough, restored):
        _grid(intent, result, truth, flat, members, vectors, (0, 2, 2))
    print("twins grid", rough.status, "with seed", restored.status)


if __name__ == "__main__":
    check_suite()
    check_twins()
