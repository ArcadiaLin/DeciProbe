from dataclasses import replace
from fractions import Fraction

import pytest

from round6.adapters import baselines
from round6.adapters.synthetic import TIERS, Endpoint, make_domain, response
from round6.contracts.query import Controls, Job, Requirements
from round6.optimizer.library import library
from round6.optimizer.portfolio import Strategy, ViewOffer, World, compare, dispatch
from system.v2.contract import Budgets, QueryContract


def support(b, seed):
    assert dict(b.provenance)["split"] == "synthetic"
    f = response(seed)
    y = tuple(
        (a.members[0], int(f(a))) for a in b.actions if a.kind == "S0" and a.tier == TIERS[-1]
    )
    return World(str(seed), y, tuple((a.key, f(a)) for a in b.actions), "synthetic")


def test_strong_policies_survive():
    b, cat, costs = make_domain()
    job = Job(Requirements(QueryContract(budgets=Budgets(exec=30))))
    plans = library(job, b, cat, costs)
    assert {p.name for p in plans}.issuperset(baselines.names())
    panel = tuple(support(b, j) for j in (2, 8, 13))
    real = Endpoint(costs, response(7))
    choice = compare(job, b, cat, costs, plans, panel, mode="protect", baseline="adaptive_fixed_2b")
    assert not real.used and not choice.skipped and len(choice.rows) == len(plans) * 3
    assert choice.selected is not None and choice.result.value >= 0
    result = dispatch(choice, b, cat, costs, real)
    assert real.used and (
        result.valid if choice.selected.controls else result.stats["round6_audit"]["ok"]
    )
    with pytest.raises(PermissionError):
        dispatch(choice, b, cat, costs, real)
    with pytest.raises(ValueError, match="changed"):
        dispatch(choice, replace(b, actions=b.actions[:-1]), cat, costs, real)


def test_unidentified_and_explicit_preference():
    b, cat, costs = make_domain(1, groups=False)
    job = Job(Requirements(QueryContract(budgets=Budgets(exec=5))))
    plans = (Strategy("fixed_0p8b"), Strategy("fixed_2b"))

    def row(y):
        return World(
            str(y),
            ((b.candidates[0].candidate_id, y),),
            tuple(
                (a.key, y if a.tier == TIERS[-1] else float(a.tier == TIERS[0])) for a in b.actions
            ),
            "constant-score",
        )

    panel = (row(1), row(0))
    lack = compare(job, b, cat, costs, plans, panel)
    assert lack.result.status == "NEED_PREFERENCE_OR_SIGNAL"
    assert lack.result.conflict_rows == (0, 1)
    with pytest.raises(ValueError):
        dispatch(lack, b, cat, costs, Endpoint(costs, response(123)))
    for p, expect in ((Fraction(1, 4), 1), (Fraction(1, 2), 0)):
        choice = compare(
            job, b, cat, costs, plans, panel, mode="expected", probabilities=(p, 1 - p)
        )
        assert choice.selected == plans[expect]
    with pytest.raises(ValueError):
        compare(job, b, cat, costs, plans, (replace(row(1), answers=row(1).answers[:-1]),))
    with pytest.raises(ValueError):
        compare(job, b, cat, costs, plans, (replace(row(1), reference=row(0).reference),))
    with pytest.raises(ValueError):
        compare(job, b, cat, costs, plans, panel, max_paths=1)
    restricted = compare(job, b, cat, costs, plans, panel, max_paths=2)
    assert restricted.skipped == ("fixed_2b",)


def test_sample_information_changes_the_choice():
    # Two candidates. One pilot can decide whether the next purchase should
    # correct the first item or scan the second. Compare full trajectories.
    b, cat, costs = make_domain(2, groups=False)
    job = Job(Requirements(QueryContract(budgets=Budgets(exec=7))), Controls(probe=1))
    menu = library(job, b, cat, costs, include_frozen=False)
    assert any(p.controls.probe for p in menu)
    choice = compare(job, b, cat, costs, menu, (support(b, 5), support(b, 8)), mode="worst")
    assert choice.selected
    assert any(row["calls"] for row in choice.rows if row["plan"] == "probe")


def test_missing_view_not_free():
    b, cat, costs = make_domain(4, groups=False)
    job = Job(Requirements(QueryContract(budgets=Budgets(exec=20, part=1))))
    plans = (Strategy("view", Controls(access="paid")),)
    panel = (support(b, 4),)
    with pytest.raises(ValueError):
        compare(job, b, cat, costs, plans, panel)
    ext = replace(panel[0], view=tuple((x.candidate_id, 0.5) for x in b.candidates))
    choice = compare(job, b, cat, costs, plans, (ext,), view_offer=ViewOffer("example", 0.5))
    assert choice.selected
    with pytest.raises(ValueError):
        dispatch(choice, b, cat, costs, Endpoint(costs, response(1)))


def test_conditioning_requires_a_paid_observable_split():
    from round6.examples import switch_case

    job, b, cat, c, plans, panel = switch_case()
    plain = compare(job, b, cat, c, plans, panel)
    assert plain.result.status == "NEED_PREFERENCE_OR_SIGNAL"
    conditional = compare(job, b, cat, c, plans, panel, adapt=("p1t1", "p1t2"))
    assert conditional.result.name == "conditional"
    assert conditional.information["information"] == "2"
    for j, w in enumerate(panel):
        keys = dict(w.answers)
        end = Endpoint(c, lambda a, s=keys: s[a.key])
        d = dispatch(conditional, b, cat, c, end)
        assert d.valid and d.stats["calls"] == 2
        assert len(d.returned) == j + 1
        assert d.stats["access"]["tiers"] == (TIERS[1 + j],)
    # Make the *observed* cheap scores equal while keeping different labels.
    # A policy cannot select the continuation using the inaccessible labels.
    first = b.candidates[0].candidate_id
    key = next(a.key for a in b.actions if a.members == (first,) and a.tier == TIERS[0])
    hidden = tuple(
        replace(w, answers=tuple((k, v if k != key else 0.1) for k, v in w.answers)) for w in panel
    )
    q = compare(job, b, cat, c, plans, hidden, mode="regret", adapt=("p1t1", "p1t2"))
    assert q.information["information"] == "0"
    assert len(q.information["cells"]) == 1


def test_pilot_can_lose():
    from round6.examples import costly_case

    c = compare(*costly_case(), mode="worst")
    assert c.result.name == "0bm25"
    assert {a.name: a.metric for a in c.result.plans} == {
        "0bm25": 4,
        "0single": -4,
        "4auto": 2,
        "4bm25": 2,
    }


def test_explicit_root_floor_is_distinct_from_a_supported_path_certificate():
    b, cat, costs = make_domain(1, groups=False)
    fee = Budgets(exec=10)
    q = QueryContract(utility_floor=0.5, budgets=fee)
    cfg = Controls(tiers=(TIERS[-1],), groups=())
    job = Job(Requirements(q, goal="cost"), cfg)
    plans = (Strategy("direct", cfg),)
    panel = tuple(
        World(
            str(y),
            ((b.candidates[0].candidate_id, y),),
            tuple((a.key, y) for a in b.actions),
            "two specified worlds",
        )
        for y in (0, 1)
    )
    weights = (Fraction(1, 2), Fraction(1, 2))
    hard = compare(job, b, cat, costs, plans, panel, mode="expected", probabilities=weights)
    assert not hard.selected
    model = compare(
        job,
        b,
        cat,
        costs,
        plans,
        panel,
        mode="expected",
        probabilities=weights,
        quality_scope="model",
    )
    assert (
        model.selected == plans[0]
        and model.result.value == 8
        and model.result.plans[0].quality_margin == 0
    )
    actual = dispatch(model, b, cat, costs, Endpoint(costs, lambda a: 0))
    # All-negative truth: no pathwise claim of positive utility!
    assert actual.valid and actual.frozen.quality["utility"] == (0, 0)
    assert model.to_dict()["quality_scope"] == "model" and not model.execution_job.q.has_floor
    assert model.job.q.utility_floor == 0.5
    robust = compare(job, b, cat, costs, plans, panel, mode="worst", quality_scope="model")
    assert not robust.selected and robust.result.status == "NO_QUALIFIED_PLAN_IN_MENU"
    with pytest.raises(ValueError, match="quality"):
        compare(job, b, cat, costs, plans, panel, quality_scope="ambiguous")


def test_fixed_price_world_cannot_silently_use_cheaper_calls():
    b, cat, c = make_domain(1, groups=False)
    j = Job(Requirements(QueryContract()))
    with pytest.raises(ValueError, match="price"):
        compare(j, b, cat, c, (Strategy("f", j.controls),), (replace(support(b, 0), ratio=0.8),))


def test_unresolved_direct_failure_has_same_cost_and_admissibility():
    b, cat, c = make_domain(1, groups=False)
    q = QueryContract(budgets=Budgets(exec=9))
    j = Job(Requirements(q))
    plans = (Strategy("fixed_0p8b"), Strategy("native", Controls(tiers=TIERS[:1], groups=())))
    w = World(
        "paid failures",
        ((b.candidates[0].candidate_id, 0),),
        tuple((a.key, None) for a in b.actions),
        "empty calls",
    )
    sel = compare(j, b, cat, c, plans, (w,)).result
    assert len(sel.ties) == 2 and sel.plans[0].rows == sel.plans[1].rows
    assert sel.plans[0].rows[0].cost == Fraction(8, 5)


def test_coupled_floor_can_restore_feasibility_and_abort_safely():
    from round6.examples import switch_case

    j, b, cat, costs, plans, worlds = switch_case()
    j = replace(j, contract=replace(j.contract, query=replace(j.q, utility_floor=1), goal="cost"))

    def select(max_states):
        return compare(
            j,
            b,
            cat,
            costs,
            plans,
            worlds,
            mode="expected",
            probabilities=(Fraction(1, 2),) * 2,
            quality_scope="model",
            adapt=("p1t1", "p1t2"),
            max_states=max_states,
        )

    interrupted = select(0)
    assert not interrupted.selected
    assert interrupted.information["status"] == "STATE_LIMIT"
    answer = select(100)
    assert answer.result.name == "conditional" and answer.information["restored_feasibility"]
    assert answer.result.value == Fraction(10240000001, 2000000000)
    assert sum(x.qualified for x in answer.result.plans) == 1
    for w in worlds:
        result = dispatch(
            answer, b, cat, costs, Endpoint(costs, lambda a, r=dict(w.answers): r[a.key])
        )
        assert result.valid and result.returned and result.stats["calls"] == 2


def test_interrupted_pilot_search_preserves_completed_policies():
    from round6.examples import switch_case

    inputs = switch_case()
    adapt = ("p1t1", "p1t2")
    limited = compare(*inputs, adapt=adapt, max_paths=2, mode="regret")
    assert limited.selected.name == "p1t1"
    assert limited.interrupted and limited.information == {
        "status": "PANEL_LIMIT",
        "unpriced": ("p1t2",),
    }
    uncertain = compare(*inputs, adapt=adapt, mode="expected")
    assert uncertain.selected is None and uncertain.status == "NEED_PROBABILITIES"
    with pytest.raises(ValueError):
        compare(*inputs, adapt=("missing",), max_paths=2)


def test_width_subset_constrains_frozen_plans():
    b, cat, costs = make_domain()
    job = Job(Requirements(QueryContract()), Controls(widths=(1, 64)))
    plans = library(job, b, cat, costs)
    assert plans and all(p.controls for p in plans)
    job = replace(job, controls=Controls(widths=(1, 32)))
    plans = library(job, b, cat, costs)
    frozen = [p.name for p in plans if not p.controls]
    assert "fixed_2b" in frozen and "adaptive_fixed_2b" not in frozen


@pytest.mark.parametrize("mode", ["common", "expected", "worst", "regret", "protect"])
def test_a_failed_confirmation_excludes_only_the_affected_pilot(mode):
    from round6.runtime.check import check
    from system.v2.layer1 import seeded_permutation

    b, cat, costs = make_domain(8)
    cfg = Controls(
        widths=(1,), groups=("S2",), probe=1, probe_tier=TIERS[0], upgrades=False, price=0
    )
    first = seeded_permutation([c.candidate_id for c in b.candidates], cfg.seed)[0]
    j = Job(Requirements(QueryContract(budgets=Budgets(exec=100))), cfg)
    low = Strategy("low", replace(cfg, route_tiers=(TIERS[0],)))
    high = Strategy("high", replace(cfg, route_tiers=(TIERS[-1],)))

    def answer(a):
        if a.kind == "S2":
            return (0, 1, 0, 0, 0, 0)
        if a.kind == "S0" and a.tier == TIERS[0] and a.members[0] != first:
            return None
        return 1

    w = World(
        "failure",
        tuple((c.candidate_id, 1) for c in b.candidates),
        tuple((a.key, answer(a)) for a in b.actions),
        "noise",
    )
    ok = replace(w, name="valid", answers=tuple((a, 1 if y is None else y) for a, y in w.answers))
    kwargs = {"mode": mode}
    if mode == "expected":
        kwargs["probabilities"] = (0, 1)
    if mode == "protect":
        kwargs["baseline"] = "high"
    for adapt in (("low", "high"), ("low",)):
        decision = compare(j, b, cat, costs, (low, high), (w, ok), adapt=adapt, **kwargs)
        assert decision.information["excluded_physical"] == ("low",)
        if len(adapt) == 1:
            assert decision.information["status"] == "NO_PHYSICAL_CONTINUATION"
            assert decision.selected == high
        else:
            assert all(choice == "high" for _, choice in decision.information["cells"])
        bad = next(
            row for row in decision.rows if row["world"] == "failure" and row["plan"] == "low"
        )
        assert not bad["valid"] and bad["status"] == "UNFULFILLED_VERIFICATION"
        result = dispatch(decision, b, cat, costs, Endpoint(costs, answer))
        assert result.valid
        check(decision.execution_job, b, cat, costs, result)
