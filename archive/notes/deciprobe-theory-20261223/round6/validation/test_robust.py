"""Direct finite-menu enumeration for T127. No backend or calibration data."""

import json
from fractions import Fraction as F
from itertools import combinations, product

import pytest

from round6.optimizer.robust import Outcome, advice, envelope, select


def row(u, c=1, valid=True):
    return Outcome(u, u - 12, c, valid)


def menu(**values):
    return {n: tuple(row(v) for v in seq) for n, seq in values.items()}


def test_common_cannot_assume_pairwise_witness_or_default_prior():
    plans = menu(a=(9, 9, 0, 9), b=(9, 0, 9, 9), c=(0, 9, 9, 0))
    reply = select(plans)
    assert reply.status == "NEED_PREFERENCE_OR_SIGNAL" and reply.name is None
    assert reply.conflict_rows == (0, 1, 2)
    assert all(set(x) & set(y) for x, y in combinations(reply.winners, 2))
    assert advice(reply, expansions=1)["lower"] == 2
    assert select(plans, mode="expected").status == "NEED_PROBABILITIES"
    assert select(plans, mode="protect").status == "NEED_BASELINE"
    assert select(plans, mode="protect", baseline="absent").name is None
    assert json.loads(json.dumps(reply.to_dict(), allow_nan=False))["minimum_maximum_regret"] == "9"
    plans["z"] = plans["A"] = (row(9),) * 4
    outcome = select(plans)
    assert outcome.ties == ("A", "z") and outcome.name == "A" and outcome.gap == 0
    assert outcome.status == "COMMON_OPTIMUM" and outcome.value == 0
    assert outcome == select(dict(reversed(plans.items())))


def test_pure_regret_may_need_a_plan_which_never_wins_in_expectation():
    plans = menu(A=(1, 0), B=(0, 1), C=(F(2, 5), F(2, 5)))
    result = select(plans, mode="regret")
    assert result.name == "C" and result.value == F(3, 5)
    assert result.to_dict()["bounds"] == ["3/5", "3/5"]
    for d, winner in ((-1, "B"), (0, "A"), (1, "A")):
        p = F(1, 2) + d * F(1, 10**30)
        a = select(plans, mode="expected", probabilities=(p, 1 - p))
        assert a.name == winner
        assert a.gap == abs(2 * p - 1)
        assert a.to_dict()["strict"] == bool(d)
    assert select(plans).name is None


def test_physical_support_is_common_and_independent_of_probability():
    plans = {
        "invalid": (row(12), row(12, valid=False)),
        "unstable": (row(11), row(1)),
        "safe": (row(8), row(8)),
    }
    q = select(plans, mode="expected", probabilities=(1, 0), utility_floor=11)
    assert q.name == "unstable" and q.value == 11
    assert q.to_dict()["plans"]["invalid"]["invalid"] == [1]
    assert select(plans, mode="regret", utility_floor=8).world_best == (8, 8)
    assert select(plans, epsilon_ref=4).name == "safe"
    assert (
        select(plans, mode="expected", probabilities=(F(3, 4), F(1, 4)), epsilon_ref=F(7, 2)).name
        == "unstable"
    )
    assert select(plans, mode="protect", baseline="invalid").status == "BASELINE_NOT_FEASIBLE"
    assert select(plans, utility_floor=10).status == "NO_QUALIFIED_PLAN_IN_MENU"
    assert select({"a": plans["invalid"]}).status == "NO_PHYSICAL_PLAN_IN_MENU"


def test_protected_improvement_and_savings():
    plans = {
        "z": (row(10, 4), row(0, 5)),
        "A": (row(12, 1), row(-1, 7)),
        "B": (row(11, 3), row(2, 3)),
        "C": (row(9, 2), row(9, 6)),
    }
    assert select(plans, mode="worst").name == "C"
    assert select(plans, mode="regret").name == "C"
    for goal in ("utility", "cost"):
        r = select(plans, mode="protect", baseline="z", goal=goal)
        assert (r.name, r.value) == ("B", 1)
        assert r.to_dict()["plans"]["A"]["worse_than_baseline"] == [1]
    tied = select(menu(z=(1, 0), A=(2, 0)), mode="protect", baseline="z")
    assert tied.name == "z" and tied.ties == ("A", "z")
    assert tied.gap == 0 and tied.value == 0


def test_strict_inputs_and_order():
    a = row(1)
    inputs = [
        {},
        {"no_rows": ()},
        {"m": (a,), "n": (a, a)},
        {"m": {a}},
        {"m": [1]},
        {True: (a,)},
        {" ": (a,)},
        {" x": (a,)},
    ]
    for p in inputs:
        with pytest.raises((TypeError, ValueError)):
            select(p)
    for x in (True, "3", 0.5, float("nan"), float("inf"), None):
        with pytest.raises(TypeError):
            row(x)
    with pytest.raises(ValueError):
        row(1, -1)
    with pytest.raises(ValueError):
        row(1, 1, 1)
    plans = menu(a=(1, 2))
    for prob in [(1,), (0, 0), (2, -1), (), (F(3, 10), F(6, 10)), (0.5, 0.5), (True, False)]:
        with pytest.raises((TypeError, ValueError)):
            select(plans, mode="expected", probabilities=prob)
    for config in (
        {"baseline": "a"},
        {"probabilities": (0, 1)},
        {"mode": "fallback"},
        {"goal": "cheap"},
        {"utility_floor": 0, "epsilon_ref": 0},
        {"epsilon_ref": -1},
        {"utility_floor": False},
    ):
        with pytest.raises((TypeError, ValueError)):
            select(plans, **config)


def test_all_small_score_tables_against_direct_inequalities():
    # 3^6 complete two-world tables, two optimization directions, six risk profiles.
    names = ("x", "y", "z")
    for numbers in product(range(3), repeat=6):
        plans = {
            n: tuple(row(v, v) for v in numbers[i : i + 2])
            for n, i in zip(names, (0, 2, 4), strict=True)
        }
        for goal, sgn in (("utility", 1), ("cost", -1)):
            v = {n: tuple(sgn * x.utility for x in seq) for n, seq in plans.items()}
            worst = {n: min(x) for n, x in v.items()}
            regret = {n: max(y[i] - x[i] for y in v.values() for i in (0, 1)) for n, x in v.items()}
            rel = {n: min(x[i] - v["z"][i] for i in (0, 1)) for n, x in v.items()}
            r = select(plans, goal=goal)
            both = tuple(n for n in names if regret[n] == 0)
            assert r.ties == both and r.name == (both[0] if both else None)
            for mode, metric, kwargs in (
                ("worst", worst, {}),
                ("regret", {n: -v for n, v in regret.items()}, {}),
                ("protect", rel, {"baseline": "z"}),
                ("expected", {n: x[0] for n, x in v.items()}, {"probabilities": (1, 0)}),
                (
                    "expected",
                    {n: sum(x) / 2 for n, x in v.items()},
                    {"probabilities": (F(1, 2),) * 2},
                ),
            ):
                obs = select(plans, mode=mode, goal=goal, **kwargs)
                opt = max(metric.values())
                tied = tuple(n for n in names if metric[n] == opt)
                assert obs.ties == tied
                assert obs.name == ("z" if mode == "protect" and "z" in tied else tied[0])
                expected = -opt if mode == "regret" else opt if mode == "protect" else sgn * opt
                assert obs.value == expected


def test_exact_and_budgeted_advice_against_subset_search():
    names = ("A", "B", "C")
    for masks in product(range(1, 8), repeat=3):
        p = {n: tuple(row((mask >> i) & 1) for mask in masks) for i, n in enumerate(names)}
        choice = select(p)
        winners = tuple(set(r) for r in choice.winners)
        required = min(
            k
            for k in range(1, 4)
            if any(all(set(x) & w for w in winners) for x in combinations(names, k))
        )
        core = choice.conflict_rows
        if not choice.name:
            for j in core:
                assert set.intersection(*(winners[i] for i in core if i != j))
            assert not set.intersection(*(winners[i] for i in core))
        for limit in (0, 1, 8):
            result = advice(choice, expansions=limit)
            assert result["lower"] <= required <= result["upper"]
            assert result["expanded"] <= limit
            assert all(x in w for x, w in zip(result["world_labels"], winners, strict=True))
            if limit == 8:
                assert result["exact"]
    tricky = select(menu(A=(1, 1, 0, 0), B=(1, 0, 1, 0), C=(0, 1, 0, 1)))
    assert not advice(tricky, expansions=0)["exact"]
    assert advice(tricky, expansions=8)["labels"] == ("B", "C")


def test_quality_uncertainty_changes_the_comparator():
    estimates = {"A": (row(6, 10),), "B": (row(4, 1),)}
    a = select(estimates, goal="cost", utility_floor=5, mode="regret")
    assert a.value == 0
    cert = envelope(a, 0, quality_error=1)
    assert cert["inner"] == ("A",) and cert["outer"] == ("A", "B")
    assert cert["intervals"]["A"] == (0, 9)
    assert cert["excess"] == 9
    with pytest.raises(ValueError):
        envelope(a, 0)
    r = select(estimates, utility_floor=7)
    assert envelope(r, 0, quality_error=1)["status"] == "QUALITY_UNCERTAIN"
    assert envelope(r, 0, quality_error=0)["status"] == "NO_POSSIBLE_PLAN_IN_MENU"
    common = select(menu(A=(5, 5), B=(3, 2)))
    assert envelope(common, 1)["safe"]
    assert not envelope(common, 2)["safe"]
    conflict = select(menu(A=(5, 0), B=(0, 5)))
    assert envelope(conflict, 1)["conflict_certified"]


def test_uniform_error_bounds_under_independent_cell_perturbations():
    estimates = {"A": (row(6, 4), row(5, 5)), "B": (row(7, 3), row(4, 3))}
    for mode in ("common", "worst", "expected", "protect", "regret"):
        kw = {"utility_floor": 4, "mode": mode}
        if mode == "expected":
            kw["probabilities"] = (F(2, 5), F(3, 5))
        if mode == "protect":
            kw["baseline"] = "A"
        for goal in ("cost", "utility"):
            nominal = select(estimates, goal=goal, **kw)
            cert = envelope(nominal, 1, quality_error=1)
            low, high = cert["bounds"]
            for delta in product((-1, 1), repeat=8):
                data = {
                    n: tuple(
                        row(z.utility + delta[4 * i + j], z.cost + delta[4 * i + j + 2])
                        for j, z in enumerate(seq)
                    )
                    for i, (n, seq) in enumerate(estimates.items())
                }
                truth = select(data, goal=goal, **kw)
                actual = {p.name: p.metric for p in truth.plans if p.qualified}
                assert set(cert["inner"]) <= actual.keys() <= set(cert["outer"])
                optimum = (min if truth.minimize else max)(actual.values())
                assert low <= optimum <= high
                for name, value in actual.items():
                    lo, hi = cert["intervals"][name]
                    assert lo <= value <= hi
                if cert["safe"]:
                    val = actual[nominal.name]
                    assert abs(val - optimum) <= cert["excess"]
                    if mode == "common":
                        assert val == 0
                    if mode == "protect":
                        assert val >= 0
