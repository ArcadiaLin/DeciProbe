"""Strict reference plans must survive model comparison and real program binding."""

from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction as F

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.examples import switch_case, synthetic_world
from round6.host import query, verify_document
from round6.optimizer.library import library
from round6.optimizer.portfolio import Strategy, World, compare, dispatch
from round6.optimizer.universal import REFERENCE_PROGRAMS, certify, reference_program
from round6.runtime.check import check
from round6.runtime.ledger import NS
from system.v2.catalog import Catalog
from system.v2.contract import Budgets, Pool, QueryContract


def _references(job, src):
    plans = library(job, *src, include_frozen=False)
    return tuple(p for p in plans if p.compilation is not None)


def _build(n, *, budget, limit=None, floor=None, required=True, goal="utility"):
    src = make_domain(n, groups=False)
    q = QueryContract(budgets=budget, limit=limit, utility_floor=floor)
    rule = Requirements(
        q, goal=goal, audit_n=1, audit_delta=0.05, audit_seed=8, require_audit=required
    )
    cfg = Controls(widths=(1,), tiers=TIERS[-1:], groups=(), upgrades=False)
    return Job(rule, cfg, Guarantees(TIERS[-1:])), src


def _world(b, truth):
    bits = tuple((x.candidate_id, truth) for x in b.candidates)
    return World(str(truth), bits, tuple((a.key, truth) for a in b.actions), "constant")


def _execute(choice, src, world):
    answers = dict(world.answers)
    endpoint = Endpoint(src[-1], lambda a: answers[a.key])
    actual = dispatch(choice, *src, endpoint)
    check(choice.execution_job, *src, actual)
    assert actual.valid and actual.stats["query"] == choice.to_dict()["selected_program"]
    assert not actual.stats["quotes"] and not actual.routes
    return actual


def test_default_portfolio_recovers_the_complete_reference_certificate():
    doc = {
        "source": {"kind": "synthetic", "n": 2, "groups": False, "seed": 14},
        "query": {
            "budgets": {
                "exec": 16,
                "audit": 8,
                "pools": [{"name": "both", "accounts": ["exec", "audit"], "cap": 16}],
            }
        },
        "contract": {"require_audit": True, "audit_n": 1, "audit_delta": 0.05, "audit_seed": 8},
        "controls": {"tiers": TIERS[-1:], "widths": (1,), "groups": (), "upgrades": False},
        "guarantees": {"success": TIERS[-1:]},
    }
    certified = query(doc | {"strategy": "auto"}, execute=True)
    request = doc | {"risk": {"mode": "worst", "scenarios": [{"seed": 14}]}}
    planned = query(request)
    assert planned["selected"] == "reference_full" and planned["target_reads"] == 0
    report = query(request, execute=True, trace=True)
    assert report["selected"] == "reference_full"
    assert report["result"]["result_count"] == certified["result"]["result_count"] == 2
    assert report["result"]["spent_ns"] == certified["result"]["spent_ns"]
    assert report["result"]["audit"]["status"] == "EXACT"
    portfolio = report["portfolio"]
    assert portfolio["selection"]["value"] == "2"
    assert portfolio["selected_compilation"] == "reference_full"
    assert portfolio["selected_program"] == certified["proof"]["compiled"]
    assert portfolio["request"]["contract"]["coverage"] == "best"
    assert portfolio["selected_program"]["contract"]["coverage"] == "reference"
    rows = {row["plan"]: row for row in portfolio["rows"]}
    assert rows["reference_full"]["audit"]["expected_ns"] == "0"
    assert rows["reference_early"]["status"] == "NO_FUNDED_WITNESS"
    assert rows["ordered_bm25"]["returned"] == 1
    assert verify_document(report)["selection_verified"]
    changed = deepcopy(report)
    changed["portfolio"]["selected_program"]["contract"]["coverage"] = "best"
    with pytest.raises(ValueError, match="model selection"):
        verify_document(changed)


@pytest.mark.parametrize("required", (True, False))
def test_same_controls_different_obligations_and_early_stop_price(required):
    budget = Budgets(exec=24, audit=8, pools=(Pool("both", ("exec", "audit"), 32),))
    j, src = _build(3, budget=budget, limit=1, required=required, goal="cost", floor=0)
    plans = _references(j, src)
    assert {p.name for p in plans} == set(REFERENCE_PROGRAMS)
    assert plans[0].controls == plans[1].controls
    world = _world(src[0], 1)
    decision = compare(j, *src, plans, (world,), mode="expected", probabilities=(1,))
    assert decision.result.name == "reference_early" and decision.result.value == 16
    assert {p.name: p.metric for p in decision.result.plans} == {
        "reference_early": 16,
        "reference_full": 24,
    }
    assert decision.execution_job.contract.coverage == "best"
    assert decision.execution_job.contract.eligibility == "reference"
    assert decision.execution_job.q.epsilon_ref == 0 and decision.execution_job.q.budgets == budget
    actual = _execute(decision, src, world)
    assert actual.stats["frozen_after_wave"] == 1
    assert actual.spent_ns["audit"] == actual.spent_ns["exec"] == 8 * NS
    assert actual.audit["status"] == "BOUND"
    full = next(p for p in plans if p.name == "reference_full")
    fixed = compare(j, *src, (full,), (world,), mode="worst")
    complete = _execute(fixed, src, world)
    assert len(complete.returned) == 1 and len(complete.frozen.known) == 3
    assert complete.spent_ns["audit"] == 0 and complete.audit["status"] == "EXACT"


def test_no_audit_cap_or_no_execution_funding_are_different_obstructions():
    for funds in (16, 15):
        job, src = _build(2, budget=Budgets(exec=funds), limit=1)
        world = _world(src[0], 1)
        out = compare(job, *src, _references(job, src), (world,))
        rows = {r["plan"]: r for r in out.rows}
        assert rows["reference_early"]["status"] == "NO_FUNDED_AUDIT_WITNESS"
        if funds == 16:
            assert out.result.name == "reference_full"
            assert out.execution_job == certify(job, *src).compiled
            actual = _execute(out, src, world)
            assert actual.spent_ns["exec"] == 16 * NS
            assert actual.audit["status"] == "EXACT"
        else:
            assert out.result.status == "NO_PHYSICAL_PLAN_IN_MENU" and out.selected is None
            assert rows["reference_full"]["status"] == "INFEASIBLE_COVERAGE_IN_MENU"
            assert not rows["reference_full"]["calls"]


def test_positive_floor_cannot_be_silently_downgraded_to_zero_paired_loss():
    job, src = _build(1, budget=Budgets(exec=8, audit=8), floor=0.5, goal="cost")
    worlds = tuple(_world(src[0], bit) for bit in (0, 1))
    plans = _references(job, src)
    params = {"mode": "expected", "probabilities": (F(1, 2),) * 2}
    hard = compare(job, *src, plans, worlds, **params)
    assert hard.selected is None
    assert {row["status"] for row in hard.rows} == {"POSITIVE_FLOOR_NEEDS_LAW"}
    allowed = compare(job, *src, plans, worlds, quality_scope="model", **params)
    assert allowed.result.value == 8 and allowed.result.utility_floor == F(1, 2)
    assert allowed.result.goal == "cost" and allowed.execution_job.q.epsilon_ref == 0
    assert allowed.job == job and allowed.execution_job.contract.goal == "utility"
    assert not _execute(allowed, src, worlds[0]).returned
    strict = replace(job, contract=replace(job.contract, query=replace(job.q, utility_floor=0.51)))
    denied = compare(strict, *src, plans, worlds, quality_scope="model", **params)
    assert denied.result.status == "NO_QUALIFIED_PLAN_IN_MENU"


def test_no_calibrated_prior_needed_for_either_completion():
    j, (b, _, c) = _build(3, budget=Budgets(exec=24, audit=8), limit=1)
    cat = Catalog.cold_start(TIERS, asdict(j.q.reference), task="synthetic")
    cat.selectivity_prior = None
    cat.version = cat.digest()
    src = (b, cat, c)
    menu = library(j, *src)
    assert {p.name for p in menu} == set(REFERENCE_PROGRAMS)
    worlds = tuple(_world(b, bit) for bit in (0, 1))
    decision = compare(j, *src, menu, worlds)
    assert decision.result.status == "COMMON_OPTIMUM"
    assert decision.execution_job == certify(j, *src).compiled
    for world in worlds:
        _execute(decision, src, world)


def test_generated_only_with_full_authorized_domain_and_strict_template():
    job, src = _build(2, budget=Budgets(exec=16, audit=8))
    b, cat, c = src
    world = synthetic_world(b, 14)
    full = next(p for p in _references(job, src) if p.name == "reference_full")
    assert not _references(replace(job, guarantees=Guarantees()), src)
    barred = replace(job, controls=replace(job.controls, tiers=TIERS[:1]))
    assert not _references(barred, src)
    with pytest.raises(ValueError, match="authorized"):
        reference_program(barred, "reference_full")
    bad_key = next(a for a in b.actions if a.tier == TIERS[-1])
    for bad in (
        replace(b, actions=tuple(a for a in b.actions if a != bad_key)),
        replace(
            b, actions=tuple(replace(a, tokens=99999) if a == bad_key else a for a in b.actions)
        ),
    ):
        assert not _references(job, (bad, cat, c))
        with pytest.raises(ValueError, match="eligible S0"):
            compare(job, bad, cat, c, (full,), (_world(bad, 1),))
    impossible = replace(job, contract=replace(job.contract, coverage="logical", minimum=3))
    assert not _references(impossible, src)
    with pytest.raises(ValueError, match="eligible S0"):
        compare(impossible, *src, (full,), (world,))
    for mode in ("free", "reference_early", None):
        with pytest.raises(ValueError, match="reserved reference"):
            Strategy("reference_full", full.controls, compilation=mode)
    with pytest.raises(ValueError, match="reserved reference"):
        Strategy("custom", full.controls, compilation="reference_full")
    tampered = replace(full, controls=replace(full.controls, completion_only=False))
    with pytest.raises(ValueError, match="compiled request"):
        compare(job, *src, (tampered,), (world,))
    decision = compare(job, *src, (full,), (world,))
    endpoint = Endpoint(c, lambda _: 1)
    with pytest.raises(ValueError, match="changed"):
        dispatch(replace(decision, selected=tampered), *src, endpoint)
    assert not endpoint.used


def test_reference_plans_compete_with_adaptive_routes_and_charge_panel_budget():
    j, b, cat, c, plans, worlds = switch_case()
    job = replace(j, guarantees=Guarantees(TIERS[-1:]))
    src = (b, cat, c)
    refs = _references(job, src)
    menu = (*plans[:2], *refs)
    adapt = ("p1t1", "p1t2")
    choice = compare(job, *src, menu, worlds, adapt=adapt)
    assert choice.result.name == "conditional" and not choice.interrupted
    assert choice.to_dict()["selected_compilation"] is None
    assert len(choice.rows) == len(worlds) * len(menu)
    assert all(not row["valid"] for row in choice.rows if row["plan"] in REFERENCE_PROGRAMS)
    partial = compare(job, *src, menu, worlds, adapt=adapt, max_paths=4)
    assert partial.skipped == tuple(r.name for r in refs)
    assert partial.result.name == "conditional" and partial.interrupted
    assert partial.execution_job == choice.execution_job
    first = compare(job, *src, (*refs, *plans[:2]), worlds, adapt=adapt, max_paths=2)
    assert first.status == "PLANNING_INCOMPLETE" and first.selected is None
    assert first.information["status"] == "PANEL_LIMIT"
    with pytest.raises(ValueError, match="pilot continuation"):
        compare(job, *src, menu, worlds, adapt=(refs[0].name,))


def test_protection_prices_the_reference_first_and_a_breach_stays_visible():
    j, src = _build(2, budget=Budgets(exec=16, audit=0))
    menu = library(j, *src, include_frozen=False)
    world = _world(src[0], 0)
    choice = compare(
        j, *src, menu, (world,), mode="protect", baseline="reference_full", max_paths=1
    )
    assert choice.result.name == "reference_full" and choice.result.value == 0
    assert choice.interrupted and len(choice.rows) == 1
    fail = dispatch(choice, *src, Endpoint(src[-1], lambda _: None))
    check(choice.execution_job, *src, fail)
    assert fail.status == "SUCCESS_BREACH" and not fail.valid
    assert fail.spent_ns["exec"] == 8 * NS and fail.audit["status"] == "NOT_RUN"
