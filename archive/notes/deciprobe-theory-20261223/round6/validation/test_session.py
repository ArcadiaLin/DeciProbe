"""Closed-loop checks. All answers are generated, no Main4 results are replayed."""

from dataclasses import replace
from itertools import product

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain, response
from round6.contracts.query import Controls, Guarantees, Job, Requirements
from round6.runtime.session import Session, run
from system.v2.contract import Budgets, Pool, QueryContract


def exercise(job, n=16, *, seed=3, answer=None, ratio=1.0, view=None):
    bundle, cat, costs = make_domain(n)
    endpoint = Endpoint(costs, answer or response(seed), ratio=ratio)
    result = run(job, bundle, cat, costs, endpoint, view=view)
    calls = [k for keys in endpoint.log for k in keys]
    assert len(calls) == len(set(calls)) == result.stats["calls"]
    if result.stats["unsettled"]:
        assert result.cost is None and not result.valid
    else:
        assert (result.cost - result.spent_ns["part"] / 1e9) == pytest.approx(
            endpoint.spent, abs=1.01e-9 * len(calls)
        )
    if result.valid:
        assert len(result.returned) <= job.q.K
        assert result.stats["pending"] == {}
        assert result.stats["held_ns"] == 0
        assert not result.stats["unsettled"]
        assert sum(result.stats["purpose_ns"].values()) == sum(result.spent_ns.values())
        for k, v in result.spent_ns.items():
            assert v <= getattr(job.q.budgets, k) * 1e9
        for p in job.q.budgets.pools:
            assert sum(result.spent_ns[a] for a in p.accounts) <= p.cap * 1e9
    return result


def test_combined():
    for k, level, goal in product(
        (0, 1, 5, None), ("best", "logical", "direct", "reference"), ("utility", "cost")
    ):
        q = QueryContract(limit=k, budgets=Budgets(exec=100))
        r = Requirements(q, level, goal=goal)
        result = exercise(Job(r, guarantees=Guarantees(TIERS)))
        assert result.valid
        assert result.frozen.covered >= r.need(16)
        if level in ("direct", "reference"):
            assert "group" not in result.stats["purpose_ns"]
        if level == "reference":
            assert len(result.frozen.known) == 16


def test_the_same_inputs_change_route_on_k_and_price():
    q = QueryContract(budgets=Budgets(exec=10))

    def first(k):
        d = exercise(Job(Requirements(replace(q, limit=k))))
        return (d.waves[0]["phase"], len(d.waves[0]["keys"]))

    assert first(None)[0] == "group"
    assert first(1) == ("scan", 1)
    assert first(3) == ("scan", 4)
    assert exercise(Job(Requirements(q), Controls(price=1000))).cost == 0


def test_logical_coverage_failure_and_contingency():
    q = QueryContract(budgets=Budgets(exec=12))
    r = Requirements(q, "logical", goal="cost")
    cfg = Controls(tiers=(TIERS[0],), groups=("S2",))
    j = Job(r, cfg, Guarantees(TIERS))

    def answer(a):
        return (0.01, 0.0, 0.97, 0.0, 0.0, 0.02) if a.kind == "S2" else 0.99

    result = exercise(j, 4, answer=answer)
    assert [w["phase"] for w in result.waves] == ["group", "verify"]
    assert result.waves[0]["branch"] == "one"
    assert result.returned == ("i000001",)
    assert result.frozen.covered == 4
    failed = exercise(j, 4, answer=lambda a: None if a.kind == "S2" else 0.1)
    assert failed.valid and len(failed.waves[1]["keys"]) == 4
    assert failed.waves[0]["branch"] == "expand"
    assert exercise(j, 4, answer=lambda a: None).status == "SUCCESS_BREACH"
    # Enough to pay one four-item direct scan but not to insure a gate.
    tight = replace(j, contract=replace(r, query=replace(q, budgets=Budgets(exec=4.6))))
    assert exercise(tight, 4, answer=answer).waves[0]["phase"] == "cover"
    assert exercise(replace(j, guarantees=Guarantees()), 4).status == "NEED_DIRECT_GUARANTEE"


def test_cost_accounting_and_unavailable_guarantees():
    q = QueryContract(limit=1, budgets=Budgets(exec=10))
    j = Job(Requirements(q), Controls(groups=()))
    result = exercise(j, ratio=1.15)
    assert result.status == "PRICE_BREACH" and result.cost > 0
    r = exercise(replace(j, guarantees=Guarantees((), 1.25, "bounded simulation")), ratio=1.15)
    assert r.valid
    r = exercise(j, answer=lambda a: None)
    assert not r.returned and r.stats["failures"] and r.cost

    def lost(_):
        raise RuntimeError("unsettled")

    r = exercise(j, answer=lost)
    assert r.status == "SETTLEMENT_UNKNOWN" and r.stats["unsettled"]
    for budget in (0, 1):
        q = QueryContract(budgets=Budgets(exec=budget))
        assert exercise(Job(Requirements(q, "direct"))).status == "INFEASIBLE_COVERAGE_IN_MENU"
    assert exercise(Job(Requirements(q, "logical", minimum=17))).status == "INFEASIBLE_COUNT"


def test_certificate_and_budgeted_fallback():
    q = QueryContract(budgets=Budgets(exec=30, audit=50))
    r = Requirements(q, "direct")
    j = Job(r, Controls(max_quotes=0), Guarantees(TIERS))
    frozen = exercise(j)
    assert frozen.status == "PLANNING_QUOTES" and frozen.valid
    j = replace(j, contract=replace(r, audit_n=4, audit_delta=0.05, audit_seed=456))
    audited = exercise(j)
    assert frozen.frozen == audited.frozen
    assert audited.audit["n"] == 4
    assert audited.waves[-1]["phase"] == "audit"
    assert audited.stats["frozen_after_wave"] == len(frozen.waves)
    budgets = replace(q.budgets, pools=(Pool("shared", ("exec", "audit"), 17.0),))
    denied = exercise(replace(j, contract=replace(j.contract, query=replace(q, budgets=budgets))))
    assert denied.audit["status"] == "UNFUNDED"
    assert denied.frozen == frozen.frozen
    assert not denied.spent_ns["audit"]


def test_anchors_and_access():
    q = QueryContract(budgets=Budgets(exec=100, tune=30))
    cfg = Controls(probe=4, access="auto", probe_tier=TIERS[0], anchors=4, local_map=True)
    j = Job(Requirements(q, "direct"), cfg, Guarantees(TIERS))
    result = exercise(j)
    assert result.valid and result.stats["map"]
    assert result.spent_ns["tune"] == result.stats["purpose_ns"]["anchor"]
    assert result.stats["anchors"] == 4
    assert "single" in result.stats["access"]["loo_sse"]
    assert result.waves[0]["phase"] == "explore"


def test_floor_and_evidence_priority():
    q = QueryContract(limit=1, epsilon_ref=0.0, budgets=Budgets(exec=110))
    r = Requirements(q, goal="cost", eligibility="reference")
    j = Job(r, guarantees=Guarantees(TIERS))
    result = exercise(j)
    assert result.valid and result.frozen.quality["paired"] == (0.0, 0.0)
    assert all(dict(result.frozen.known)[cid] for cid in result.returned)
    positive = replace(q, epsilon_ref=None, utility_floor=1.0)
    result = exercise(replace(j, contract=replace(r, query=positive)))
    assert result.status == "POSITIVE_FLOOR_NEEDS_LAW" and not result.valid


def test_noninterference_and_reuse():
    b, c, t = make_domain(12)
    q = QueryContract(budgets=Budgets(exec=15))
    j = Job(Requirements(q))
    with pytest.raises(PermissionError):
        Session(j, replace(b, observations=(object(),)), c, t, None)
    sessions = [Session(j, b, c, t, Endpoint(t, response(i))) for i in (1, 2)]
    assert sessions[0].planner.propose() == sessions[1].planner.propose()
    assert all(not s.backend.log for s in sessions)
    a = Session(j, b, c, t, Endpoint(t, response(4)))
    a.run()
    with pytest.raises(PermissionError):
        a.run()


def test_released_witness_and_tune_anchors():
    q = QueryContract(budgets=Budgets.from_total(5, tune_share=0.2))
    j = Job(Requirements(q, "direct"), Controls(max_quotes=0), Guarantees(TIERS))
    b, c, t = make_domain(4)
    d = run(j, b, c, t, Endpoint(t, response(3)))
    assert d.valid and d.spent_ns["exec"] == 4600000000
    assert d.events[0] == ("release_tune", 10**9)
    assert d.stats["backup"]["final_ns"] == 0
    assert d.waves[0]["remaining_witness_ns"] == 0
    assert d.to_dict(detail=True)["frozen"]["met"]
    q = QueryContract(budgets=Budgets(exec=4.6, tune=25))
    cfg = Controls(probe=4, probe_tier=TIERS[0], anchors=4, local_map=True)
    d = exercise(Job(Requirements(q), cfg), 4)
    assert d.valid and d.stats["anchors"] == 4
    assert [w["phase"] for w in d.waves] == ["explore", "anchor"]
    # Directly purchased anchors could fill reference coverage.
    # The preflight witness is conservative and cannot prove infeasibility.
    d = exercise(Job(Requirements(q, "reference"), cfg, Guarantees(TIERS)), 4)
    assert d.status == "NO_FUNDED_WITNESS"


def test_verification_cannot_reuse_an_outstanding_reference_key():
    q = QueryContract(epsilon_ref=0, budgets=Budgets(exec=300))
    cfg = Controls(widths=(1, 4, 8), tiers=TIERS[-1:], groups=("S2",))
    for coverage in ("best", "logical"):
        d = exercise(Job(Requirements(q, coverage), cfg, Guarantees(TIERS)), 8, seed=6)
        assert d.valid and d.frozen.quality["paired"] == (0, 0)
        assert d.stats["excluded"]["conflict_with_completion"] > 0
        assert not any(w["phase"] == "group" for w in d.waves)
    assert (
        exercise(Job(Requirements(replace(q, epsilon_ref=None, utility_floor=20))), 8).status
        == "INFEASIBLE_UTILITY_CEILING"
    )


def test_deny_unpriced_keys_versions_and_reuse():
    b, cat, costs = make_domain(4)
    j = Job(Requirements(QueryContract(budgets=Budgets(exec=10))))
    endpoint = Endpoint(costs, response(42))
    endpoint.claim = lambda: False
    with pytest.raises(PermissionError):
        run(j, b, cat, costs, endpoint)
    assert not endpoint.log
    with pytest.raises(ValueError, match="batch key"):
        Session(j, b, cat, replace(costs, batch_key=lambda a: a.kind), endpoint)
    with pytest.raises(ValueError, match="duplicate metadata"):
        Session(j, replace(b, provenance=b.provenance + b.provenance), cat, costs, endpoint)
    cat.selectivity_n += 1
    with pytest.raises(ValueError, match="catalog changed"):
        Session(j, b, cat, costs, endpoint)
    assert exercise(j, ratio=0.9).status == "TARIFF_MISMATCH"


@pytest.mark.parametrize("gate", [1.0, None])
def test_paid_gate_history_changes_next_tier_menu(gate):
    q = QueryContract(budgets=Budgets(exec=100))
    cfg = Controls(
        widths=(1,), tiers=TIERS[-1:], groups=("S1",), upgrades=False, price=0.06, detail=True
    )

    def answer(a):
        return gate if a.kind == "S1" else 0.0

    fixed = exercise(Job(Requirements(q), cfg), 8, answer=answer)
    learned = exercise(Job(Requirements(q), replace(cfg, gate_weight=1)), 8, answer=answer)
    assert fixed.waves[0] == learned.waves[0]
    assert sum(w["phase"] == "group" for w in fixed.waves) == 2
    assert sum(w["phase"] == "group" for w in learned.waves) == 1
    assert learned.routes[1]["winner"]["name"].startswith("scan:all/S0")
    gate_offer = next(o for o in learned.routes[1]["menu"] if "/S1/" in o["name"])
    assert gate_offer["facts"]["history"]["sample_weight"] == 0.5
    assert gate_offer["net"] == pytest.approx(-1.18025)
    assert learned.stats["history"]["n"] == 1
    assert learned.stats["history"]["strata"][0]["events"][0]["invalid_gate"] == (gate is None)


def test_hard_contract_cannot_open_a_permanently_unverifiable_debt():
    # Keep the funded low-tier completion even if an optional ref gate
    # looks attractive but reference confirmations have no success promise.
    q = QueryContract(budgets=Budgets(exec=100))
    cfg = Controls(tiers=(TIERS[0], TIERS[-1]), groups=("S2",), price=0.05)
    j = Job(Requirements(q, "logical"), cfg, Guarantees(TIERS[:1]))
    d = exercise(j, 8, answer=lambda a: 0.1 if a.tier == TIERS[0] and a.kind == "S0" else None)
    assert d.stats["excluded"]["uninsured_verification"] > 0
    assert d.valid and d.frozen.covered == 8 and not d.stats["pending"]
