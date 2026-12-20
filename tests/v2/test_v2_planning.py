"""Cross-wave dispatch, joint valuation and discrete execution regressions."""

from dataclasses import replace
from itertools import product
from math import prod

import numpy as np
import pytest

from system.v2.audit import audit_result
from system.v2.batching import BatchParams
from system.v2.config import Mechanisms, Params, params_from
from system.v2.frontier import PlanPoint, allocate, upper_hull
from system.v2.optimizer import OptimizerPolicy
from system.v2.quota import MassIndex, independent_topk, quota_method
from system.v2.utility import g
from system.v2.valuation import cascade_bins, cascade_points, upgrade_unit_points

from .test_v2_engine import Scripted, run, s0
from .v2_synth import LO, MID, REF, contract, make_bundle, make_catalog, struct_stats


def test_overlapping_groups_do_not_double_commit_or_double_bill():
    groups = [("S1", LO, tuple(f"c{i:03d}" for i in range(j, j+4)), (0.1, 0.9)) for j in range(0, 200, 4)]
    groups.insert(1, ("S1", LO, ("c004", "c005", "c006", "c040"), (0.1, 0.9)))
    b, _ = make_bundle(200, seed=17, pos_rate=0.1, groups=groups)
    b = replace(b, actions=tuple(replace(a, cost=0.15) if a.kind == "S1" else a for a in b.actions))
    st = struct_stats("S1", LO, 4, open_by_class=(0.02, 0.2, 0.4), skip=0.01)
    m = Mechanisms(exploration=False, partition=False, direction=False, upgrades=False,
                   probe_alpha=0, groups=(("S1", 4),), tiers=(LO,))
    par = Params(max_waves=2, batch=BatchParams(adaptive=False, fixed=64), tail_guard=False)
    _, r = run(b, make_catalog(structures={("S1", LO, 4): st}, pi=0.1), contract(exec=90), mech=m, params=par)
    members = [rq["members"][i] for rq in r.waves[0]["requests"] for i in rq["fresh"]]
    assert len(members) == len(set(members)) == 64
    assert r.by_purpose["verify"] == 64
    assert audit_result(r.to_json(), b).ok


@pytest.mark.parametrize("other", ["group", "direct"])
@pytest.mark.parametrize("reverse", [True, False])
def test_reservation_conflicts_also_checked_by_independent_audit(other, reverse):
    groups = [("S1", LO, tuple(f"c{i:03d}" for i in range(j, j+4)), (0.1, 0.9)) for j in (0, 2)]
    b, _ = make_bundle(6, groups=groups)
    primary = (b.actions[-2].key, "group", False, None)
    secondary = (b.actions[-1].key, "group", False, None) if other == "group" else (s0(LO, "c002"), "scan", False, ())
    actions = [secondary, primary] if reverse else [primary, secondary]
    _, r = run(b, make_catalog(), contract(exec=100), policy=Scripted([actions, []]))
    assert r.waves[0]["rejected"] == [(actions[1][0], "member_conflict")]
    assert audit_result(r.to_json(), b).ok
    doc = r.to_json()
    _, extra = run(b, make_catalog(), contract(exec=100), policy=Scripted([[actions[1]], []]))
    for key in ("requests", "results"):
        doc["waves"][0][key].extend(extra.waves[0][key])
    assert any("member conflict" in msg for msg in audit_result(doc, b).failures)


def test_reference_saturation_and_next_upgrade():
    hs = {}
    for i in range(5):
        p = upgrade_unit_points(str(i), LO, 0.3, 0.3, 0, {REF: 1}, make_catalog(), 2, 1)[0]
        hs[p.unit] = upper_hull([p], p.unit)
    assert allocate(hs, 4, K=1).value == pytest.approx(2)
    exact = allocate(hs, 4, K=1, independent=True)
    assert exact.value == pytest.approx(1.5198)
    assert exact.lam == pytest.approx(0.14406)
    assert allocate(hs, 5, K=1, independent=True).value == pytest.approx(2 * (1 - 0.7**5))


@pytest.mark.parametrize("k", [1, 2, 3, 6])
def test_joint_cascade_with_substitutes_matches_enumeration(k):
    cat = make_catalog()
    cat.signal[LO] = {1: np.array([0.34]), 0: np.array([0.31])}
    cat.signal[MID] = {1: np.array([0.61, 0.61, 0.97, 0.97]), 0: np.array([0.1, 0.1, 0.1, 0.61])}
    bins = cascade_bins(cat, LO, [MID], 0.4, 0, 2, 1, {MID: 3}, multi_branch=True)
    existing = [g(0.6, 2, 1)] * 2 + [0.5]
    cp = cascade_points("b", LO, 2, 2, 0.4, 0, cat, 2, 1, k, np.array(existing), {MID: 3}, bins=bins)[0]
    upgrade = upgrade_unit_points("x", LO, 0.6, 0.32, 0, {MID: 3}, cat, 2, 1, multi_branch=True)[0]
    other = upgrade_unit_points("y", LO, 0.6, 0.32, 0, {REF: 8}, cat, 2, 1)[0]

    def outcomes(p):
        middle = p / 2 + (1 - p) / 4
        return [(0, (1 - p) * 0.75), (g(p / 2 / middle, 2, 1), middle), (2, p / 2)]

    expected = 0
    for scenario in product(outcomes(0.4), outcomes(0.4), outcomes(0.6), [(2, 0.6), (0, 0.4)]):
        gains = [0.5] + [v for v, _ in scenario]
        expected += prod(q for _, q in scenario) * sum(sorted(gains, reverse=True)[:k])
    assert independent_topk(existing, [cp, upgrade, other], k) == pytest.approx(expected)
    assert cp.C + upgrade.C + other.C == pytest.approx(19)
    assert cp.detail["upgrade_cost"] == pytest.approx(6)


def test_conditional_cascade_only_pays_for_selected_bin():
    cat = make_catalog()
    cat.signal[LO] = {1: np.array([0.32, 0.99]), 0: np.array([0.1, 0.31])}
    cp = cascade_points("b", LO, 2, 2, 0.3, 0, cat, 2, 1, 1, None, {REF: 8})[-1]
    assert cp.C == pytest.approx(2 + 2 * 0.5 * 8)
    assert independent_topk([], [cp], 1) == pytest.approx(2 * (1 - 0.7**2))


def test_dp_trigger_and_shared_evidence_fallback():
    p = PlanPoint("b", "direct", 2, 1, admits=((2, 1.2),), detail={"n": 4})
    assert quota_method({"b": [p]}, [], 4, "auto", 4) == "mass:slack"
    assert quota_method({"b": [p]}, [], 1, "auto", 4) == "independent"
    assert quota_method({"b": [p]}, [], 1, "independent", 3) == "mass:limit"
    group = replace(p, structure="S2")
    assert quota_method({"b": [p, group]}, [], 1, "independent", 4) == "mass:shared"
    with pytest.raises(ValueError):
        independent_topk([], [group], 1)
    b, _ = make_bundle(4)
    par = params_from({"valuation": {"quota_mode": "auto"}, "max_waves": 1})
    m = Mechanisms(exploration=False, partition=False, groups=(), tiers=(REF,))
    _, r = run(b, make_catalog(), contract(exec=40, limit=1), mech=m, params=par)
    assert r.waves[0]["policy"]["alloc"]["quota"] == "independent"


@pytest.mark.parametrize("k", [1, 3, 15])
def test_index_trials_restore_and_match_full_rebuild(k):
    rng = np.random.default_rng(123)
    existing = np.array([0.8, 0.8, 0.5])
    for _ in range(20):
        hulls = {}
        for i in range(10):
            u = str(i)
            old = existing[i] if i < len(existing) else None
            a = PlanPoint(u, "a", 1, 1, admits=((1.4, rng.random()),), replaces=old)
            b = replace(a, name="b", G=2, C=3, admits=((1.8, rng.random()), (0.8, 0.25)))
            hulls[u] = upper_hull([a, b], u)
        idx = MassIndex(existing, hulls, k)
        for h in hulls.values():
            idx.swap(h[0], h[1], commit=True)
            before = (idx.count.copy(), idx.weight.copy())
            trial = idx.swap(h[1], h[2])
            assert before == (idx.count, idx.weight)
            assert idx.swap(h[1], h[2], commit=True) == trial
        for d in (3.5, 16.3, 30):
            a, b = [allocate(hulls, d, K=k, existing=existing, incremental=mode) for mode in (False, True)]
            assert a == b


def test_fractional_dispatch_homogeneous_heterogeneous_and_indivisible_cuts():
    # 1. §4.4.1 example: 100 items, LO costs 1, MID costs 3, budget 120 -> theta=0.1 -> 10 MID + 90 LO.
    b100, _ = make_bundle(100, pos_rate=0.5)
    m = Mechanisms(
        exploration=False, partition=False, direction=False, groups=(),
        upgrades=False, calibration=False, tiers=(LO, MID), fractional_dispatch=True,
    )
    p = Params(
        max_waves=1, scan_lookahead=100, coverage_levels=(1.0,),
        batch=BatchParams(adaptive=False, fixed=100), tail_guard=False,
    )
    _, r_mix = run(b100, make_catalog(pi=0.5), contract(exec=120), mech=m, params=p)
    cut = r_mix.waves[0]["policy"]["cut"]
    assert cut["theta"] == pytest.approx(0.1)
    assert (cut["proposed_high"], cut["proposed_low"]) == (10, 90)
    tiers_sent = [rq["tier"] for rq in r_mix.waves[0]["requests"]]
    assert tiers_sent.count(MID) == 10 and tiers_sent.count(LO) == 90
    assert r_mix.exec_cost == pytest.approx(120)
    assert audit_result(r_mix.to_json(), b100).ok

    # 2. Heterogeneous DEFER -> MID cut where floor(theta * n1) == 0 but first item fits allowance.
    b10, _ = make_bundle(10, pos_rate=0.5)
    b10 = replace(
        b10,
        actions=tuple(
            replace(a, cost=1.0 if a.members[0] == "c000" else 5.0) if a.tier == MID else a
            for a in b10.actions
        ),
    )
    _, r_het = run(
        b10, make_catalog(pi=0.5), contract(exec=2.5),
        mech=replace(m, tiers=(MID,)), params=p,
    )
    assert [rq["members"][0] for rq in r_het.waves[0]["requests"]] == ["c000"]
    assert r_het.exec_cost == pytest.approx(1.0)
    assert audit_result(r_het.to_json(), b10).ok

    # 3. Indivisible single-candidate upgrade cut (0 < theta < 1) retreats to lower hull endpoint s0.
    b1, _ = make_bundle(1, q_override={(LO, "c000"): 0.30})
    _, r_up = run(
        b1, make_catalog(), contract(exec=5, limit=1),
        mech=Mechanisms(
            groups=(), adaptive_init_tier=False, init_tier=LO,
            calibration=False, fractional_dispatch=True,
        ),
        params=Params(tail_guard=False),
    )
    # Wave 1 explores at LO (cost 1); remaining 4 cannot pay REF (cost 8) so retreats to s0=MID (cost 3) without rejection.
    assert not r_up.waves[1]["rejected"]
    assert r_up.waves[1]["policy"]["cut"]["retreated"].endswith(MID)
    assert r_up.by_purpose == {"explore": 1.0, "upgrade": 3.0}
    assert audit_result(r_up.to_json(), b1).ok


def test_incremental_quota_full_trajectory_equivalence():
    b, _ = make_bundle(80, seed=29, pos_rate=0.25)
    cat = make_catalog(pi=0.25)
    q = contract(exec=75, limit=10)
    runs = []
    for inc in (False, True):
        par = params_from({"valuation": {"incremental_quota": inc}, "batch": {"adaptive": True, "fixed": 16}})
        _, res = run(b, cat, q, mech=Mechanisms(groups=(), calibration=False), params=par)
        assert audit_result(res.to_json(), b).ok
        runs.append(res)
    r0, r1 = runs
    assert r0.returned == r1.returned
    assert r0.ledger == r1.ledger
    assert [(w.get("stop"), [rq["key"] for rq in w.get("requests", [])]) for w in r0.waves] == [
        (w.get("stop"), [rq["key"] for rq in w.get("requests", [])]) for w in r1.waves
    ]


def test_auto_dp_two_stage_screening_unsaturates_large_pool():
    # 55 judged items (> dp_max_items=32): 5 strong upgrade candidates (p=0.30) and 50 weak ones (p=0.02).
    # At K=1 and upgrade budget for 5 REF calls (5 * 8 = 40), mass saturates after 4 calls (spent=32, lam=0),
    # independent hits mass:limit (55 > 32), while auto screens active competitors (<=32) and funds all 5!
    q_ov = {(LO, f"c{i:03d}"): (0.30 if i < 5 else 0.02) for i in range(55)}
    b, _ = make_bundle(55, q_override=q_ov)
    cat = make_catalog(pi=0.1)
    # Wave 1 scans all 55 at LO (cost 55), leaving 40 for wave 2 REF upgrades (cost 8 each -> 5 upgrades).
    base_m = Mechanisms(
        exploration=False, partition=False, direction=False, groups=(),
        tiers=(LO, REF), calibration=False,
    )
    results = {}
    for mode in ("mass", "independent", "auto"):
        par = params_from({
            "valuation": {"quota_mode": mode, "dp_max_items": 32},
            "batch": {"adaptive": False, "fixed": 64},
            "tail_guard": False,
            "max_waves": 2,
        })
        _, res = run(b, cat, contract(exec=95, limit=1), mech=base_m, params=par)
        assert audit_result(res.to_json(), b).ok
        results[mode] = res
    assert results["mass"].waves[1]["policy"]["alloc"]["quota"] == "mass"
    assert len(results["mass"].waves[1]["requests"]) == 4
    assert results["independent"].waves[1]["policy"]["alloc"]["quota"] == "mass:limit"
    assert results["auto"].waves[1]["policy"]["alloc"]["quota"] == "independent"
    assert len(results["auto"].waves[1]["requests"]) == 5


def test_refill_rolls_back_expensive_item_and_packs_cheaper_actions_preserving_obligations():
    # Under TailGuard prior (mean=1.4, sd=0.0 -> gamma ~1.2 after wave 1), wave 2 has D_plan=9.0 after locking 2 LO verify obligations.
    # Noisy LO makes LO scan density (~0.05) lower than REF(c003) upgrade density (~0.08, cost=8.0), so frontier at D_plan=9.0
    # funds REF(c003) + LO scans and places REF(c003) at index 0 of prop.requests.
    # Because gamma * 8.0 = 9.6 > 9.0, tail trimming pops all normal requests in r_off (leaving only 2 verify obligations).
    # Refill preserves the 2 verify obligations, tries and rolls back REF(c003), and packs 6 LO scans (6 * 1.2 = 7.2 <= 9.0)!
    groups = [("S1", LO, ("c000", "c001"), (0.1, 0.9))]
    b, _ = make_bundle(10, pos_rate=0.2, groups=groups, q_override={(LO, "c003"): 0.33})
    cat = replace(make_catalog(pi=0.085), cost_ratio_prior=(1.4, 0.0))

    class SetupThenOpt:
        name = "optimizer"
        frozen = None

        def __init__(self):
            self.opt = OptimizerPolicy()
            self.opt.phase = "execute"

        def propose(self, E, rec):
            if E.wave == 1:
                rec["phase"] = "setup"
                from system.v2.controller import Proposal
                from system.v2.layer2 import Request

                return Proposal([
                    Request(b.actions[-1], "group", fresh=(0, 1), predicted=b.actions[-1].cost),
                    Request(E.point[LO, "c003"], "scan", predicted=1.0),
                ], 4)
            return self.opt.propose(E, rec)

    total_exec = b.actions[-1].cost + 1.0 + 2.0 + 9.0
    par = Params(max_waves=2, kappa=40.0, reservation="cover_all", batch=BatchParams(adaptive=False, fixed=6), tail_guard=True)
    base_m = Mechanisms(
        exploration=False, partition=False, direction=True, groups=(),
        tiers=(LO, REF), cascade_plans=False, calibration=False,
    )
    _, r_off = run(b, cat, contract(exec=total_exec), policy=SetupThenOpt(), mech=replace(base_m, refill=False), params=par)
    _, r_on = run(b, cat, contract(exec=total_exec), policy=SetupThenOpt(), mech=replace(base_m, refill=True), params=par)
    assert [rq["purpose"] for rq in r_off.waves[1]["requests"]] == ["verify"] * 2
    purposes_on = [rq["purpose"] for rq in r_on.waves[1]["requests"]]
    assert purposes_on[:2] == ["verify"] * 2
    assert purposes_on[2:] == ["scan"] * 6
    assert r_on.waves[1]["policy"]["refill"]["tried"] >= 7  # tried REF(c003) first (rolled back) + 6 LO scans
    assert len(r_on.waves[1]["policy"]["refill"]["added"]) == 6
    assert not r_on.overruns
    assert audit_result(r_off.to_json(), b).ok and audit_result(r_on.to_json(), b).ok


def test_cross_plan_retry_cobatches_lower_tiers_and_respects_finite_k_saturation():
    # Setup wave 1: open MID group locking c000..c001 at MID (cost 3 each = 6) and judge c002 at LO.
    # Make LO noisy enough that unconstrained hull picks MID, leaving 2.0 unspent after 1 MID scan in r_off.
    groups = [("S1", MID, ("c000", "c001"), (0.1, 0.9))]
    cat = make_catalog(pi=0.45)
    cat.signal[LO] = {1: np.array([0.2, 0.6]), 0: np.array([0.2, 0.45])}

    def make_case(q_c002: float, limit_k: int):
        b, _ = make_bundle(6, pos_rate=0.5, groups=groups, q_override={(LO, "c002"): q_c002})

        class SetupThenOpt:
            name = "optimizer"
            frozen = None

            def __init__(self):
                self.opt = OptimizerPolicy()
                self.opt.phase = "execute"

            def propose(self, E, rec):
                if E.wave == 1:
                    rec["phase"] = "setup"
                    from system.v2.controller import Proposal
                    from system.v2.layer2 import Request

                    return Proposal([
                        Request(b.actions[-1], "group", fresh=(0, 1), predicted=b.actions[-1].cost),
                        Request(E.point[LO, "c002"], "scan", predicted=1.0),
                    ], 4)
                return self.opt.propose(E, rec)

        total_exec = b.actions[-1].cost + 1.0 + 6.0 + 5.0
        par = Params(max_waves=2, batch=BatchParams(adaptive=False, fixed=6), tail_guard=False)
        m_base = Mechanisms(exploration=False, partition=False, direction=False, groups=(), cascade_plans=False, calibration=False)
        _, roff = run(b, cat, contract(exec=total_exec, limit=limit_k), policy=SetupThenOpt(), mech=m_base, params=par)
        _, ron = run(
            b, cat, contract(exec=total_exec, limit=limit_k), policy=SetupThenOpt(),
            mech=replace(m_base, cross_plan_retry=True), params=par,
        )
        return b, total_exec, roff, ron

    # Case 1 (limit=4, c002 below tau=1/3): cross_plan_retry packs 2 LO scans into the 2.0 headroom without downgrading MID obligations.
    b1, tot1, r_off, r_on = make_case(0.30, 4)
    w2_on = r_on.waves[1]["requests"]
    verifies = [rq for rq in w2_on if rq["purpose"] == "verify"]
    assert [(rq["tier"], rq["members"][0]) for rq in verifies] == [(MID, "c000"), (MID, "c001")]
    assert len(r_off.waves[1]["requests"]) == 3
    assert len(w2_on) == 5
    assert len(r_on.waves[1]["policy"]["cross_plan_retry"]["added"]) == 2
    assert r_on.exec_cost == pytest.approx(tot1)
    assert audit_result(r_off.to_json(), b1).ok and audit_result(r_on.to_json(), b1).ok

    # Case 2 (limit=2, c002 at 0.35 > tau=1/3 already holds 1 slot): joint marginal Delta V_K stops after 1 LO scan once K=2 saturates.
    b2, tot2, _, r_sat = make_case(0.35, 2)
    assert len(r_sat.waves[1]["policy"]["cross_plan_retry"]["added"]) == 1
    assert r_sat.exec_cost == pytest.approx(tot2 - 1.0)
    assert audit_result(r_sat.to_json(), b2).ok


def test_local_replan_exposes_dominated_intermediate_tier_and_respects_frozen_isolation():
    # Candidate c000 judged at LO (0.30): REF upgrade (cost 8, gain ~0.6 -> slope 0.075) dominates
    # MID upgrade (cost 3, gain ~0.2 -> slope 0.067) on unconstrained hull [DEFER, REF].
    # Remaining budget 4.0 cannot afford REF=8 at w=1: local_replan prunes REF, rebuilds c000 hull -> [DEFER, MID],
    # updates lambda once, and dispatches MID cleanly without fallback rejection!
    b, _ = make_bundle(1, q_override={(LO, "c000"): 0.30})
    cat = make_catalog()
    m_replan = Mechanisms(
        groups=(), adaptive_init_tier=False, init_tier=LO,
        calibration=False, local_replan=True,
    )
    _, r = run(b, cat, contract(exec=5, limit=1), mech=m_replan, params=Params(tail_guard=False))
    lr = r.waves[1]["policy"]["local_replan"]
    assert "wave_empty" in lr["reasons"] or "unit_no_feasible_step" in lr["reasons"]
    assert r.waves[1]["requests"][0]["tier"] == MID
    assert "fallback" not in r.waves[1]["policy"]
    assert audit_result(r.to_json(), b).ok

    # Effective-budget-shrink (>=20%) under TailGuard gamma=1.4 triggers one-shot local_replan at D_eff.
    b_sh, _ = make_bundle(12, seed=7, pos_rate=0.25)
    cat_sh = replace(make_catalog(pi=0.25), cost_ratio_prior=(1.4, 8.0))
    m_sh = Mechanisms(exploration=False, partition=False, groups=(), calibration=False, local_replan=True)
    _, r_sh = run(b_sh, cat_sh, contract(exec=10.0), mech=m_sh, params=Params(max_waves=1, batch=BatchParams(adaptive=False, fixed=12), tail_guard=True))
    assert "effective_budget_shrink" in r_sh.waves[0]["policy"]["local_replan"]["reasons"]
    assert audit_result(r_sh.to_json(), b_sh).ok

    # Non-trimmed units deferred beyond batch size w (overflow_normal) must NOT falsely trigger local_replan.
    b_ov, _ = make_bundle(12, seed=9, pos_rate=0.25, q_override={(LO, "c000"): 0.33, (LO, "c001"): 0.32})
    m_ov = Mechanisms(exploration=False, partition=False, groups=(), calibration=False, local_replan=True)
    _, r_ov = run(b_ov, make_catalog(pi=0.25), contract(exec=40.0), mech=m_ov, params=Params(max_waves=1, batch=BatchParams(adaptive=False, fixed=1), tail_guard=False))
    assert "local_replan" not in r_ov.waves[0]["policy"]
    assert audit_result(r_ov.to_json(), b_ov).ok

    # Indivisible bucket S1 fractional cut packs whole k=4 groups within allowance without splitting members.
    groups_k4 = [("S1", LO, tuple(f"c{i:03d}" for i in range(j, j + 4)), (0.9, 0.1)) for j in range(0, 16, 4)]
    b_g, _ = make_bundle(16, pos_rate=0.15, groups=groups_k4)
    cat_g = make_catalog(pi=0.15, structures={("S1", LO, 4): struct_stats("S1", LO, 4)})
    m_g = Mechanisms(exploration=False, partition=False, direction=False, groups=(("S1", 4),), tiers=(LO,), upgrades=False, calibration=False, fractional_dispatch=True)
    _, r_g = run(b_g, cat_g, contract(exec=5.0), mech=m_g, params=Params(max_waves=1, batch=BatchParams(adaptive=False, fixed=4), tail_guard=False))
    cut_g = r_g.waves[0]["policy"]["cut"]
    assert cut_g["indivisible"] is True and cut_g["proposed"] == 1
    assert all(rq["kind"] == "S1" and len(rq["fresh"]) == 4 for rq in r_g.waves[0]["requests"])
    assert audit_result(r_g.to_json(), b_g).ok

    # All 4 discrete switches enabled together compose cleanly and pass audit; frozen policy never triggers them.
    b20, _ = make_bundle(20, seed=11, pos_rate=0.3)
    m_all = Mechanisms(
        groups=(), calibration=False,
        fractional_dispatch=True, local_replan=True, refill=True, cross_plan_retry=True,
    )
    _, r_all = run(b20, make_catalog(pi=0.3), contract(exec=23.5, limit=4), mech=m_all)
    assert audit_result(r_all.to_json(), b20).ok

    m_frozen = replace(m_all, rewave=False)
    pol_frozen = OptimizerPolicy(freeze_after_waves=1)
    _, r_fr = run(b20, make_catalog(pi=0.3), contract(exec=23.5, limit=4), policy=pol_frozen, mech=m_frozen)
    for w in r_fr.waves:
        pol_d = w.get("policy", {})
        if pol_d.get("phase") == "execute_frozen":
            assert not any(k in pol_d for k in ("local_replan", "refill", "cross_plan_retry"))
    assert audit_result(r_fr.to_json(), b20).ok


@pytest.mark.parametrize("local,retry", list(product([False, True], repeat=2)))
def test_indivisible_floor_cut_is_a_gain_target(local, retry):
    b, _ = make_bundle(1, q_override={(LO, "c000"): 0.30})
    m = Mechanisms(groups=(), tiers=(LO, REF), adaptive_init_tier=False, init_tier=LO,
                   calibration=False, fractional_dispatch=True, local_replan=local,
                   cross_plan_retry=retry, refill=True)
    _, r = run(b, make_catalog(), contract(limit=1, utility_floor=0), mech=m, params=Params(tail_guard=False))
    assert r.stop_reason == "floor_reached" and r.predicted["floor_met"]
    assert r.by_purpose == {"explore": 1, "upgrade": 8}
    assert audit_result(r.to_json(), b).ok


def test_marginal_physical_cost_reprices_verification_and_counted_anchors(monkeypatch):
    from system.v2.layer2 import Request

    b, _ = make_bundle(4)
    eng, _ = run(b, make_catalog(), contract(exec=100), policy=Scripted([]))

    def prices(_, actions):
        return {a.key: (5 if sum(aa.tier == a.tier for aa in actions) == 1 else 3)
                if a.tier == LO else 2 for a in actions}

    monkeypatch.setattr(type(eng.costs), "wave", prices)
    locked = Request(eng.point[LO, "c000"], "verify")
    anchor = Request(eng.point[LO, "c001"], "anchor")

    def physical(obl, anchors, tier=None):
        new = [] if tier is None else [Request(eng.point[tier, "c002"], "scan")]
        return eng._check_wave_budget(obl, new, anchors, 1, 10, True)[2]

    for obl, anchors in (([locked], []), ([], [anchor])):
        base = physical(obl, anchors)
        assert physical(obl, anchors, LO) - base == 1
        assert physical(obl, anchors, MID) - base == 2


def test_tiny_cost_ties_have_exactly_equal_mass_trajectories():
    values = [0.80, 0.77, 0.84, 0.83]
    b, _ = make_bundle(4, q_override={(LO, f"c{i:03d}"): p for i, p in enumerate(values)})
    b = replace(b, actions=tuple(
        replace(a, cost=(1 - values[int(a.members[0][1:])]) / 200 if a.tier == REF else 0.0001)
        for a in b.actions
    ))
    m = Mechanisms(groups=(), tiers=(LO, REF), adaptive_init_tier=False, init_tier=LO, calibration=False)
    traces = []
    for enabled in (False, True):
        params = params_from({"valuation": {"incremental_quota": enabled},
                              "batch": {"adaptive": False, "fixed": 4}, "tail_guard": False})
        _, r = run(b, make_catalog(), contract(exec=0.0023, limit=4), mech=m, params=params)
        assert audit_result(r.to_json(), b).ok
        traces.append(([w.get("requests", []) for w in r.waves], r.returned, r.ledger))
    assert traces[0] == traces[1]
