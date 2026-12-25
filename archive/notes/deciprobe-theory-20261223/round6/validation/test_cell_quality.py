"""T138. Independent enumeration of every continuation on the paid signal partition."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random

import pytest

from round6.adapters.synthetic import TIERS, Endpoint
from round6.contracts.query import Controls
from round6.examples import switch_case
from round6.optimizer.cell_quality import solve
from round6.optimizer.portfolio import compare, dispatch
from round6.optimizer.robust import Outcome, select
from round6.runtime.check import check

PILOTS = {
    name: Controls(probe=3, probe_tier=TIERS[0], route_tiers=(tier,))
    for name, tier in zip(("A", "B", "C"), TIERS[:3], strict=True)
}


def test_regret_requires_representatives_of_the_envelope():
    # A and C fail only in the third world. The first two are indistinguishable.
    table = {"A": (10, 1, 0), "B": (4, 7, 1), "C": (6, 4, 0)}
    book = {
        name: tuple(Outcome(u, u - ref, 1) for u, ref in zip(row, (10, 7, 1), strict=True))
        for name, row in table.items()
    }
    args = {"mode": "regret", "utility_floor": 1}
    fixed = select(book, **args)
    assert fixed.name == "B" and fixed.value == 0
    signals = dict.fromkeys(PILOTS, ((0,), (0,), (1,)))
    extra, info = solve(fixed, PILOTS, signals)
    assert info["cells"] == (((0,), "C"), ((1,), "B"))
    assert info["feasible_rules"] == 3 and info["optimal_rules"] == 1
    # Dropping the repaired A/B rule loses the attainable 10 in world zero.
    incomplete = select(book | {"conditional": extra["conditional"][1]}, **args)
    assert incomplete.world_best == (6, 7, 1)
    assert (incomplete.name, incomplete.value) == ("B", 2)
    full = select(book | {k: v for k, (_, v) in extra.items()}, **args)
    assert full.world_best == (10, 7, 1)
    assert (full.name, full.value) == ("conditional", 4)
    assert {tuple(x.utility for x in rows) for _, rows in extra.values()} == {(6, 4, 1), (10, 1, 1)}


def _case(case, mode):
    rng = Random(138000 + case)
    shape, index = divmod(case, 5)
    n = index + 1
    signal_pool = list(product((0, 1), repeat=3))
    rng.shuffle(signal_pool)
    cells = n if shape in (0, 2) else 1 if shape == 3 else rng.randint(1, n)
    signal = tuple(signal_pool[i % cells] for i in range(n))
    refs = [rng.randint(3, 6) for _ in signal]
    floor, epsilon = (None, F(3, 2)) if case % 2 else (F(1, 2), None)

    def entry(label, i):
        # Every route has the same reference comparator within a world.
        target = floor if floor is not None else refs[i] - epsilon
        gap = F(rng.randint(-4, 2), 2)
        valid = True
        if label == "fixed" or shape == 0:
            gap = abs(gap) / 2
        elif shape == 1:
            valid = False
        elif shape in (2, 3):
            gap = 1 if label == "ABC"[i % 3] else -1
        elif shape == 4:
            gap = -1
        elif shape == 5 and label == "C":
            valid = i != n - 1
            gap = 1
        elif shape >= 6 and rng.randrange(10) == 0:
            valid = False
        u = target + gap
        return Outcome(u, u - refs[i], F(rng.randint(0, 17), 3), valid)

    labels = list(PILOTS)
    if mode == "protect" or shape == 4 or (shape >= 6 and case % 3 == 0):
        labels.append("fixed")
    book = {name: tuple(entry(name, i) for i in range(n)) for name in labels}
    return book, signal, floor, epsilon


def _enumerate(book, signal, floor, epsilon):
    """Keep label assignments distinct even if their resulting vectors coincide."""

    def passes(rows):
        return all(
            r.valid and (r.utility >= floor if floor is not None else r.paired >= -epsilon)
            for r in rows
        )

    fixed = {a: row for a, row in book.items() if passes(row)}
    # Physical validity of a constituent is global. Only the quality gate is local.
    available = [a for a in PILOTS if all(r.valid for r in book[a])]
    cells = sorted(set(signal))
    rules = {}
    for labels in product(available, repeat=len(cells)):
        policy = dict(zip(cells, labels, strict=True))
        rows = tuple(book[policy[s]][i] for i, s in enumerate(signal))
        if passes(rows):
            rules[labels] = rows
    return fixed, rules


@pytest.mark.parametrize("goal", ["utility", "cost"])
@pytest.mark.parametrize("mode", ["common", "worst", "regret", "protect"])
@pytest.mark.parametrize("case", range(60))
def test_full_policy_oracle(goal, mode, case):
    book, signal, floor, eps = _case(case, mode)
    baseline = "fixed" if mode == "protect" else None
    fixed, rules = _enumerate(book, signal, floor, eps)
    args = {
        "goal": goal,
        "mode": mode,
        "baseline": baseline,
        "utility_floor": floor,
        "epsilon_ref": eps,
    }
    extra, info = solve(select(book, **args), PILOTS, dict.fromkeys(PILOTS, signal))
    reduced = book | {name: rows for name, (_, rows) in extra.items()}
    result = select(reduced, **args)
    assert info["fixed_qualified"] == tuple(sorted(fixed))
    assert info["feasible_rules"] == len(rules)
    if not rules:
        assert info["status"] == "EMPTY_CELL" and not extra
    else:
        assert info["status"] == "OPTIMAL_CONDITIONAL"
        assert 1 <= len(extra) <= 1 + len(PILOTS.keys() - fixed.keys())
        decode = {cfg.route_tiers: a for a, cfg in PILOTS.items()}
        for cfg, rows in extra.values():
            menu = dict(cfg.reactions)
            assert set(menu) == set(signal)
            labels = tuple(decode[menu[s]] for s in sorted(menu))
            assert rules[labels] == rows

    # Work in native utility or positive expenditure units. This oracle
    # never invokes the sign conventions or local scores of the optimizer.
    all_rows = [*fixed.values(), *rules.values()]
    if not all_rows:
        assert result.status == (
            "NO_PHYSICAL_PLAN_IN_MENU"
            if all(any(not x.valid for x in row) for row in book.values())
            else "NO_QUALIFIED_PLAN_IN_MENU"
        )
        assert not result.world_best and result.name is result.value is None
        return

    def objective(row):
        return tuple(x.utility if goal == "utility" else x.cost for x in row)

    best_in_world = max if goal == "utility" else min
    best = tuple(best_in_world(col) for col in zip(*map(objective, all_rows), strict=True))
    assert result.world_best == best

    def metric(row):
        values = objective(row)
        if mode == "worst":
            return min(values) if goal == "utility" else max(values)
        if mode == "protect":
            incumbent = objective(fixed[baseline])
            return min(
                v - b if goal == "utility" else b - v
                for v, b in zip(values, incumbent, strict=True)
            )
        return max(b - v if goal == "utility" else v - b for b, v in zip(best, values, strict=True))

    minimize = mode in ("regret", "common") or (mode == "worst" and goal == "cost")
    optimum = min if minimize else max
    best_metric = optimum(map(metric, all_rows))
    if rules:
        sign = -1 if minimize else 1
        scores = [metric(v) for v in rules.values()]
        assert tuple(map(F, info["signed_world_best"])) == tuple(
            b if goal == "utility" else -b for b in best
        )
        assert F(info["signed_adaptive"]) == sign * optimum(scores)
        assert F(info["signed_overall"]) == sign * best_metric
        assert info["optimal_rules"] == scores.count(best_metric)
        assert metric(extra["conditional"][1]) == optimum(scores)

    if mode == "common" and best_metric:
        assert result.status == "NEED_PREFERENCE_OR_SIGNAL"
        assert result.name is result.value is None
        assert min(p.metric for p in result.plans if p.qualified) == best_metric
    else:
        assert result.status == ("COMMON_OPTIMUM" if mode == "common" else "OPTIMAL")
        assert result.value == metric(reduced[result.name]) == best_metric
        if mode == "protect" and best_metric == 0:
            assert result.name == baseline


def _switch():
    job, b, c, f, plans, worlds = switch_case()
    job = replace(job, contract=replace(job.contract, query=replace(job.q, utility_floor=1)))
    return job, b, c, f, plans, worlds


@pytest.mark.parametrize("mode", ["common", "regret", "worst"])
def test_switch_dispatch_needs_both_post_pilot_rules(mode):
    args = _switch()
    job, b, c, f, plans, worlds = args
    opts = {"mode": mode, "quality_scope": "model"}
    fixed = compare(*args, **opts)
    assert fixed.status == "NO_QUALIFIED_PLAN_IN_MENU"
    assert len(plans) == 4 and all(not p.qualified for p in fixed.result.plans)
    choice = compare(*args, adapt=("p1t1", "p1t2"), **opts)
    assert choice.status == ("COMMON_OPTIMUM" if mode == "common" else "OPTIMAL")
    assert choice.result.name == "conditional"
    assert choice.information["feasible_rules"] == 1
    assert choice.information["cells"] == (((0,), "p1t1"), ((1,), "p1t2"))
    assert choice.result.world_best == (1, 2)
    assert choice.result.value == (1 if mode == "worst" else 0)
    assert job.q.utility_floor == 1 and choice.execution_job.q.utility_floor is None
    selected = next(p for p in choice.result.plans if p.name == choice.result.name)
    for index, w in enumerate(worlds):
        backend = Endpoint(f, lambda a, table=dict(w.answers): table[a.key])
        actual = dispatch(choice, b, c, f, backend)
        assert actual.valid and check(choice.execution_job, b, c, f, actual) is None
        assert actual.stats["pilot_signal"] == (index,)
        assert [wave["phase"] for wave in actual.waves] == ["explore", "scan"]
        assert [keys[0].split("/")[-1] for keys in backend.log] == [TIERS[0], TIERS[1 + index]]
        assert set(actual.returned) == {i for i, y in w.reference if y}
        assert len(actual.returned) == selected.rows[index].utility >= job.q.utility_floor
        assert F(sum(actual.spent_ns.values()), 10**9) == selected.rows[index].cost


def test_same_signal_cannot_separate_opposite_quality_requirements():
    job, b, c, f, plans, (w0, w1) = _switch()
    # Make the pilot positive in both worlds, keeping the second candidate's
    # opposite tier requirements. Each alternative still passes in one world.
    first = w0.reference[0][0]
    w0 = replace(
        w0,
        reference=tuple((i, 1) for i, _ in w0.reference),
        answers=tuple((k, 1 if k.startswith(first + "/") else q) for k, q in w0.answers),
    )
    choice = compare(
        job, b, c, f, plans, (w0, w1), mode="regret", adapt=("p1t1", "p1t2"), quality_scope="model"
    )
    rows = {p.name: tuple(x.utility for x in p.rows) for p in choice.result.plans}
    assert rows["p1t1"] == (2, 0) and rows["p1t2"] == (0, 2)
    assert choice.status == "NO_QUALIFIED_PLAN_IN_MENU" and choice.selected is None
    assert choice.information["status"] == "EMPTY_CELL"
    assert choice.information["empty_signals"] == ((1,),)
    assert choice.information["feasible_rules"] == 0
