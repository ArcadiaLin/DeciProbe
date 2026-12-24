"""Regression tests for the 12 post-implementation audit fixes of System V2."""

from __future__ import annotations

from dataclasses import replace
from math import inf

import numpy as np
import pytest

from eval.v2_eval import evaluate_result, score
from system.contracts import ActionSpec, Candidate, Observation, ReplayBundle
from system.layer2.backends.measured import EncodedRequest
from system.layer2.backends.replay import ReplayBackend
from system.v2 import api
from system.v2.audit import audit_result
from system.v2.batching import BatchParams, TailGuard
from system.v2.calibration import map_fit
from system.v2.catalog_build import _strata
from system.v2.certify import CertSpec, certify
from system.v2.config import Mechanisms, Params
from system.v2.contract import Budgets, QueryContract, ReferenceProtocol
from system.v2.controller import Engine
from system.v2.costs import CostModel
from system.v2.data import FeatureVault, TaskData
from system.v2.maintenance import maintain
from system.v2.optimizer import OptimizerPolicy
from system.v2.policies import FixedTierPolicy
from system.v2.valuation import ValuationParams, reduced_point, scan_point, structure_estimate

from .test_v2_engine import Scripted, run, s0
from .v2_synth import LO, MID, REF, akey, contract, make_bundle, make_catalog, struct_stats


# ---------------------------------------------------------------- 1. Bucket selectivity accounting
def test_verify_and_probe_pair_excluded_from_recent_and_closed_in_remainder_pi():
    members1 = ("c000", "c001", "c002", "c003")
    members2 = ("c004", "c005", "c006", "c007")
    qo = {(LO, "c001"): 0.95, (LO, "c008"): 0.10, (REF, "c001"): 0.95}
    b, _ = make_bundle(
        16,
        seed=1,
        groups=[
            ("S2", LO, members1, (0.02, 0.01, 0.95, 0.01, 0.005, 0.005)),  # witness = c001
            ("S1", LO, members2, (0.90, 0.10)),  # probe group
        ],
        q_override=qo,
    )
    gk1 = akey(LO, "S2", 4, "g" + "-".join(members1) + "S2")
    gk2 = akey(LO, "S1", 4, "g" + "-".join(members2) + "S1")
    cat = make_catalog(structures={("S2", LO, 4): struct_stats("S2", LO, 4), ("S1", LO, 4): struct_stats("S1", LO, 4)})
    script = [
        # Wave 1: 1 directed scan (c008), 1 S2 group (closes 3, verifies witness c001 next wave), 1 probe group + pairs
        [(s0(LO, "c008"), "scan", False, ()), (gk1, "group", False, None), (gk2, "probe_group", True, (0, 1, 2, 3))]
        + [(s0(LO, c), "probe_pair", True, ()) for c in members2],
        # Wave 2: witness c001 verified automatically via obligation; also upgrade c001 and reopen closed c000
        [(s0(LO, "c000"), "scan", False, ())],
        [(s0(REF, "c001"), "upgrade", False, ())],
    ]
    eng, r = run(b, cat, contract(exec=200.0), policy=Scripted(script), mech=Mechanisms(direction=True, probe_alpha=0.5))
    B = eng.buckets["all"]
    # Only the unscreened directed scan c008 enters B.recent (not verify c001, not probe_pair members2, not reopened c000).
    assert list(B.recent) == ["c008"]
    # c000 was closed in wave 1 and reopened in wave 2 -> moved from closed_p to scanned_p.
    assert set(B.closed_p) == {"c002", "c003"}
    assert B.closed_sum == pytest.approx(sum(B.closed_p.values()))
    assert {"c008", "c001", "c000", *members2} <= set(B.scanned_p)
    assert B.scanned_p["c001"] == pytest.approx(1.0)
    assert B.scanned_sum == pytest.approx(sum(B.scanned_p.values()))
    assert B.n_rem == 16 - len(B.scanned_p) - len(B.closed_p)
    pi_rem = B.remainder_pi()
    assert 0.0 < pi_rem < 1.0
    assert audit_result(r.to_json(), b).ok


# ---------------------------------------------------------------- 2. Higher-tier & failed S0 in F_G
def test_higher_tier_and_failed_items_excluded_from_low_tier_group_and_obligations():
    members = ("c000", "c001", "c002", "c003")
    b, _ = make_bundle(8, seed=2, groups=[("S1", LO, members, (0.20, 0.80))])  # opens (q=0.80 >= 0.5)
    gk = akey(LO, "S1", 4, "g" + "-".join(members) + "S1")
    fail_key = s0(LO, "c001")
    obs = tuple(
        Observation(o.key, (), invalid=True, error="bad_readout") if o.key == fail_key else o
        for o in b.observations
    )
    b = replace(b, observations=obs)
    script = [
        # Wave 1: judge c000 at MID (higher than LO) and attempt c001 at LO (fails readout)
        [(s0(MID, "c000"), "scan", False, ()), (fail_key, "scan", False, ())],
        # Wave 2: dispatch LO group over (c000, c001, c002, c003) -> only (c002, c003) may be in F_G
        [(gk, "group", False, None)],
        # Wave 3: obligations execute; c000 must keep MID and c001 must NOT be re-dispatched
        [],
    ]
    eng, r = run(b, make_catalog(), contract(exec=100.0), policy=Scripted(script))
    grp_req = next(rq for w in r.waves for rq in w.get("requests", []) if rq["key"] == gk)
    assert grp_req["fresh"] == [2, 3]
    verifies = [rq["members"][0] for w in r.waves for rq in w.get("requests", []) if rq["purpose"] == "verify"]
    assert verifies == ["c002", "c003"]
    assert r.decisions["c000"]["best"] == MID
    assert LO not in eng.store.items["c000"].ev
    assert r.decisions["c001"]["status"] == "unjudged"
    assert B_rem_consistent(eng)
    assert audit_result(r.to_json(), b).ok


def test_anchor_superseding_pending_obligation_releases_commitment():
    members = ("c000", "c001", "c002", "c003")
    b, _ = make_bundle(8, seed=6, groups=[("S2", LO, members, (0.02, 0.94, 0.01, 0.01, 0.01, 0.01))])  # witness c000
    gk = akey(LO, "S2", 4, "g" + "-".join(members) + "S2")
    # Dispatch S2 group and REF judgment on c000 in the same wave; next wave obligation is already superseded by REF.
    script = [[(gk, "group", False, (0, 1, 2, 3)), (s0(REF, "c000"), "upgrade", False, ())], []]
    eng, r = run(b, make_catalog(), contract(exec=100.0), policy=Scripted(script))
    verifies = [rq for w in r.waves for rq in w.get("requests", []) if rq["purpose"] == "verify"]
    assert not verifies
    assert not eng.obligations
    assert r.ledger["exec"]["committed"] == 0.0
    assert audit_result(r.to_json(), b).ok


def B_rem_consistent(eng: Engine) -> bool:
    for B in eng.buckets.values():
        un = sum(1 for c in B.members if eng.store.items[c].status == "unjudged")
        if B.n_rem != un or int(B.avail.sum()) != un:
            return False
    return True


# ---------------------------------------------------------------- 3. Utility & dual modes
def test_utility_mode_picks_cheaper_partition_and_dual_mode_maximizes_utility():
    # High-bm25 bucket has 100% positives; low-bm25 buckets have 0% positives.
    n = 120
    cands, acts, obs = [], [], []
    for i in range(n):
        cid = f"c{i:03d}"
        hi = i < 30
        bm = 10.0 + i * 0.01 if hi else 0.1 + i * 0.001
        cands.append(Candidate(cid, None, (("bm25", bm),), "", ()))
        for t, cost in ((LO, 1.0), (MID, 3.0), (REF, 8.0)):
            k = s0(t, cid)
            q = 0.95 if hi else 0.02
            acts.append(ActionSpec(k, "S0", t, (cid,), 1000, cost, fingerprint=k))
            obs.append(Observation(k, (1 - q, q)))
    b = ReplayBundle(tuple(cands), tuple(acts), tuple(obs))
    specs = {"bm25_split": {"feature": "bm25", "zero": False, "edges": [5.0]}}
    cat = make_catalog(pi=0.25)
    # 1) Pure utility-floor mode: bm25_split reaches floor at much lower expected cost than single.
    q_util = QueryContract(
        limit=20,
        utility_floor=5.0,
        budgets=Budgets(exec=inf),
        reference=ReferenceProtocol(tier=REF, threshold=0.5, protocol="synth"),
    )
    mech = Mechanisms(schemes=("single", "bm25_split"), groups=(), direction=False, calibration=False)
    _eng_u, r_u = run(b, cat, q_util, mech=mech, specs=specs, params=Params(m0_floor=20, m0_cap=20))
    sel_wave = next(w for w in r_u.waves if "scheme_selection" in w)
    assert sel_wave["scheme_selection"]["chosen"] == "bm25_split"
    assert r_u.stop_reason == "floor_reached"
    assert audit_result(r_u.to_json(), b).ok

    # 2) Exploration early stop when floor is already met during explore waves.
    q_easy = replace(q_util, utility_floor=-15.0)
    _, r_easy = run(b, cat, q_easy, mech=mech, specs=specs, params=Params(m0_floor=32, m0_cap=32, batch=BatchParams(adaptive=False, fixed=8)))
    assert r_easy.stop_reason == "floor_reached"
    assert sum(len(w.get("requests", [])) for w in r_easy.waves) <= 8

    # 3) Dual mode: does NOT stop early at floor when budget remains, and reports feasibility accurately.
    q_dual_ok = QueryContract(
        limit=20,
        utility_floor=0.0,
        budgets=Budgets(exec=45.0),
        reference=ReferenceProtocol(tier=REF, threshold=0.5, protocol="synth"),
    )
    _, r_dok = run(b, cat, q_dual_ok, mech=mech, specs=specs, params=Params(m0_floor=16, m0_cap=16, tail_guard=False))
    assert r_dok.stop_reason != "floor_reached"
    assert r_dok.ledger["exec"]["settled"] > 30.0
    assert r_dok.predicted["floor_met"] is True

    q_dual_bad = QueryContract(
        limit=20,
        utility_floor=19.5,
        budgets=Budgets(exec=5.0),
        reference=ReferenceProtocol(tier=REF, threshold=0.5, protocol="synth"),
    )
    _, r_dbad = run(b, cat, q_dual_bad, mech=mech, specs=specs, params=Params(m0_floor=16, m0_cap=16, tail_guard=False))
    exec_allocs = [w["policy"]["alloc"]["feasible"] for w in r_dbad.waves if "alloc" in w.get("policy", {})]
    assert exec_allocs and all(f is False for f in exec_allocs)
    assert r_dbad.predicted["floor_met"] is False


# ---------------------------------------------------------------- 4. predicted_utility bounds
def test_predicted_utility_never_claims_positive_gain_over_reference():
    b, _ = make_bundle(200, seed=10, pos_rate=0.25)
    cat = make_catalog(pi=0.25)
    # Force 10 confirmed REF positives into a LIMIT 10 query while 190 items remain unjudged with large variance.
    pos_ids = [f"c{i:03d}" for i in range(10)]
    qo = {(REF, c): 0.99 for c in pos_ids}
    b, _ = make_bundle(200, seed=10, pos_rate=0.25, q_override=qo)
    eng = Engine(
        contract(limit=10, exec=500.0),
        cat,
        b,
        ReplayBackend(b),
        policy=FixedTierPolicy(REF, w=10),
        cost_model=CostModel(mode="static"),
    )
    for w_i, c in enumerate(pos_ids, 1):
        eng.remove_from_pool(c)
        eng.store.record_s0(c, REF, 0.99, s0(REF, c), w_i)
    pred = eng.predicted_utility({"all": 0.25})
    assert pred["M_det"] == 10
    assert pred["E_minKM"] == pytest.approx(10.0)
    assert pred["paired_vs_reference"] == pytest.approx(0.0)

    # Low-tier positives (p < 1) must have strictly negative paired_vs_reference when L_FP > 0.
    eng2 = Engine(
        contract(limit=10, exec=500.0),
        cat,
        b,
        ReplayBackend(b),
        policy=FixedTierPolicy(LO, w=10),
        cost_model=CostModel(mode="static"),
    )
    for w_i, c in enumerate(pos_ids, 1):
        eng2.remove_from_pool(c)
        eng2.store.record_s0(c, LO, 0.85, s0(LO, c), w_i)
    pred2 = eng2.predicted_utility({"all": 0.01})
    sum_p = sum(eng2.store.items[c].p for c in eng2.store.returned())
    assert pred2["E_minKM"] >= sum_p - 1e-12
    assert pred2["paired_vs_reference"] <= 0.0


# ---------------------------------------------------------------- 5. Frozen execution (S1/S2 & exit)
def test_execute_frozen_dispatches_frozen_groups_and_respects_struct_exit():
    groups = [("S1", LO, tuple(f"c{i:03d}" for i in range(j, j + 4)), (0.10, 0.90)) for j in range(0, 80, 4)]
    b, _ = make_bundle(80, seed=17, pos_rate=0.25, groups=groups)
    # Cheap group calls with optimistic catalog open-rate freeze reduced:S1:tdec_0p8b:k4, while actual groups all open -> exits!
    acts = tuple(replace(a, cost=0.15) if a.kind == "S1" else a for a in b.actions)
    b = replace(b, actions=acts)
    st = struct_stats("S1", LO, 4, open_by_class=(0.02, 0.20, 0.40), skip=0.01)
    cat = make_catalog(structures={("S1", LO, 4): st}, pi=0.25)
    mech = Mechanisms(
        exploration=False,
        partition=False,
        upgrades=False,
        rewave=False,
        probe_alpha=0.0,
        groups=(("S1", 4),),
        struct_exit=True,
        tiers=(LO,),
    )
    par = Params(
        exit_min_groups=2,
        exit_ratio=1.0,
        batch=BatchParams(adaptive=False, fixed=2),
        tail_guard=False,
        valuation=ValuationParams(conservative_z=0.0),
    )
    _, r = run(b, cat, contract(exec=35.0), policy=OptimizerPolicy(freeze_after_waves=1), mech=mech, params=par)
    frozen_waves = [w for w in r.waves if w.get("policy", {}).get("phase") == "execute_frozen"]
    assert frozen_waves, "expected execute_frozen waves"
    # Before exit, execute_frozen actually dispatches S1 group requests; after high-open exit it falls back to S0 scans.
    frozen_kinds = [rq["kind"] for w in frozen_waves for rq in w.get("requests", []) if rq["purpose"] in ("group", "scan")]
    assert "S1" in frozen_kinds and "S0" in frozen_kinds
    assert any(s["exited"] for s in r.stats["structs"].values())
    assert audit_result(r.to_json(), b).ok


# ---------------------------------------------------------------- 6. Shared commitment shortfall & probe trimming
def test_shared_commitment_shortfall_not_double_credited_and_probes_trimmed_first():
    members = ("c000", "c001", "c002", "c003")
    pmembers = ("c004", "c005", "c006", "c007")
    b, _ = make_bundle(
        12,
        seed=19,
        groups=[
            ("S1", LO, members, (0.10, 0.90)),  # opens all 4 members
            ("S1", LO, pmembers, (0.90, 0.10)),  # candidate probe
        ],
    )
    gk_open = akey(LO, "S1", 4, "g" + "-".join(members) + "S1")
    gk_probe = akey(LO, "S1", 4, "g" + "-".join(pmembers) + "S1")
    # S1 group costs 0.5, each LO S0 costs 1.0; lock_min reserves 0.5 + 1.0 = 1.5 in wave 1.
    # With B_exec = 3.6: after wave 1 settles S1 at 0.5 and adjusts commitment to affordable subset (3 members = 3.0),
    # free balance is 0.1 -> wave 2 cannot also fit extra probes or unaffordable scans, and probes trim before normal!
    acts = tuple(replace(a, cost=0.5) if a.kind == "S1" else a for a in b.actions)
    b = replace(b, actions=acts)
    script = [
        [(gk_open, "group", False, None)],
        [(gk_probe, "probe_group", True, (0, 1, 2, 3)), (s0(LO, "c008"), "scan", False, ())],
    ]
    _, r = run(b, make_catalog(), contract(exec=5.6), policy=Scripted(script), mech=Mechanisms(probe_alpha=0.5), params=Params(tail_guard=False))
    # Budget 5.6: wave 1 spends 0.5 on gk_open and commits 4.0 for all 4 verifications -> free balance is 1.1.
    # In wave 2: probe (0.5) + normal scan c008 (1.0) = 1.5 > 1.1 -> probe MUST be trimmed so normal scan c008 runs!
    w2_keys = [rq["key"] for rq in r.waves[1].get("requests", [])]
    assert s0(LO, "c008") in w2_keys
    assert gk_probe not in w2_keys
    assert r.ledger["exec"]["settled"] <= 5.6 + 1e-9
    assert audit_result(r.to_json(), b).ok

    # Also test commitment shortfall when co-batching / cost drift makes obligations cost more than c.amount:
    eng = Engine(
        contract(exec=3.5),
        make_catalog(),
        b,
        ReplayBackend(b),
        policy=Scripted([[]]),
        cost_model=CostModel(mode="static"),
        params=Params(tail_guard=False),
    )
    # Manually lock only 1.5 under one shared commit_key for 4 obligations of cost 1.0 each (total 4.0, true shortfall 2.5 > free 2.0).
    assert eng.ledger.commit("commit:g", "exec", 1.5)
    eng.obligations["commit:g"] = {"group": gk_open, "struct": ("S1", LO, 4), "bucket": "all", "members": list(members), "tier": LO, "branch": "open"}
    ob_reqs = eng._obligation_requests()
    from system.v2.controller import Proposal

    disp = eng._reserve(ob_reqs, Proposal([], 8), [], {})
    # Total budget is 3.5, so at most 3 obligations of cost 1.0 can be reserved without draw_commitment failure!
    assert len(disp) == 3


# ---------------------------------------------------------------- 7. Leave-task-out strata isolation
def test_strata_uses_source_bucket_specs_with_task_prefixed_features():
    Y = {f"tA::c{i:03d}": int(i % 2) for i in range(60)} | {f"tB::c{i:03d}": int((i + 1) % 2) for i in range(60)}
    # Same bare cids c000..c059 across tA and tB, keyed by task::cid with distinct scales.
    feats = {f"tA::c{i:03d}": {"bm25": float(i)} for i in range(60)} | {f"tB::c{i:03d}": {"keyword_overlap": float(i) / 60.0} for i in range(60)}
    src_specs = {
        "tA": {"bm25_k2": {"feature": "bm25", "edges": [30.0]}},
        "tB": {"kw_k2": {"feature": "keyword_overlap", "edges": [0.5]}},
    }
    strata = _strata(Y, feats, bucket_specs=None, source_bucket_specs=src_specs)
    assert set(strata) == {"tA::bm25::0", "tA::bm25::1", "tB::keyword_overlap::0", "tB::keyword_overlap::1"}
    assert sum(len(v) for v in strata.values()) == 120


# ---------------------------------------------------------------- 8. §5.1 probe admission rules
def test_probe_shares_pair_cost_bounds_n_rem_and_deducts_current_plan_surplus():
    groups = []
    for j in range(0, 40, 4):
        mem = tuple(f"c{i:03d}" for i in range(j, j + 4))
        groups.append(("S1", LO, mem, (0.9, 0.1)))
        groups.append(("S2", LO, mem, (0.9, 0.03, 0.03, 0.02, 0.01, 0.01)))
    b, _ = make_bundle(40, seed=23, pos_rate=0.1, groups=groups)
    acts = tuple(replace(a, cost=0.2) if a.kind in ("S1", "S2") else a for a in b.actions)
    b = replace(b, actions=acts)
    cat = make_catalog(
        structures={
            ("S1", LO, 4): struct_stats("S1", LO, 4, open_by_class=(0.05, 0.8, 0.95), skip=0.01),
            ("S2", LO, 4): struct_stats("S2", LO, 4, skip=0.01),
        },
        pi=0.1,
    )
    mech = Mechanisms(exploration=False, partition=False, upgrades=False, groups=(("S1", 4), ("S2", 4)), probe_alpha=0.5)
    # Tight budget so λ > 0 and probes_per_wave=2 considers both S1 and S2 on the same wave.
    par = Params(probes_per_wave=2, probe_min_pairs=3, valuation=ValuationParams(rho_max=0.05))
    # With rho_max=0.05, production _eval_reduced rejects groups, wait: _probes also uses vp.rho_max!
    # Instead use high conservative_z so production Δ <= 0 while optimistic (-z) Δ^opt > 0!
    par = Params(probes_per_wave=2, probe_min_pairs=3, valuation=ValuationParams(conservative_z=3.0, rho_max=0.9))
    _, r = run(b, cat, contract(exec=20.0), mech=mech, params=par)
    w1_probes = r.waves[0]["policy"]["probes"]["considered"]
    admitted = [row for row in w1_probes if row["admitted"]]
    if len(admitted) == 2:
        # Second admitted probe on the same members only pays its own group call cost (0.2), not 4 extra S0s again!
        assert admitted[1]["c_extra"] == pytest.approx(0.2)
    assert all(row["n_rem"] <= 40 / 4 - 1 + 1e-9 for row in w1_probes)
    assert audit_result(r.to_json(), b).ok


# ---------------------------------------------------------------- 9. §5.4 multi-bucket maintenance
def test_maintenance_multibucket_map_prior_precision_not_multiplied():
    from .test_v2_extensions import _Run

    cat = make_catalog()
    m0, cov0 = cat.map_prior[LO]
    P0 = np.linalg.inv(cov0)
    H_lik1 = np.array([[10.0, 1.0], [1.0, 8.0]])
    H_lik2 = np.array([[20.0, -2.0], [-2.0, 12.0]])
    J1, J2 = (H_lik1 + P0).tolist(), (H_lik2 + P0).tolist()
    th1, th2 = np.array([0.2, -0.1]), np.array([-0.1, 0.3])
    r = _Run(
        cat.version,
        {},
        {
            f"b0|{LO}": {"theta": th1.tolist(), "hessian": J1, "interior": True},
            f"b1|{LO}": {"theta": th2.tolist(), "hessian": J2, "interior": True},
        },
        [],
    )
    new = maintain(cat, [r], source_ids=["multi_b"])
    m_new, cov_new = new.map_prior[LO]
    P_expect = P0 + H_lik1 + H_lik2
    m_expect = np.linalg.solve(P_expect, P0 @ m0 + np.array(J1) @ th1 - P0 @ m0 + np.array(J2) @ th2 - P0 @ m0)
    assert cov_new == pytest.approx(np.linalg.inv(P_expect))
    assert m_new == pytest.approx(m_expect)

    # Zero-likelihood-increment sanity check across 3 buckets: posterior equals prior!
    r_zero = _Run(
        cat.version,
        {},
        {f"b{i}|{LO}": {"theta": m0.tolist(), "hessian": P0.tolist(), "interior": True} for i in range(3)},
        [],
    )
    same = maintain(cat, [r_zero], source_ids=["zero_info"])
    assert same.map_prior[LO][1] == pytest.approx(cov0)


# ---------------------------------------------------------------- 10. Anchor-count B_tune
def test_anchor_count_tuning_budget_and_tail_guard_unit_isolation():
    b, _ = make_bundle(50, seed=29)
    cat = make_catalog()
    units = (("part", "gpu_s"), ("exec", "gpu_s"), ("tune", "anchors"), ("audit", "gpu_s"))
    q = contract(budgets=Budgets(exec=30.0, tune=3.0, units=units))
    eng, r = run(b, cat, q, policy=FixedTierPolicy(LO, w=10))
    assert r.ledger["tune"]["settled"] == pytest.approx(3.0)
    assert r.by_purpose["anchor"] == pytest.approx(3.0)
    assert r.cost_by_unit == pytest.approx({"gpu_s": r.ledger["exec"]["settled"], "anchors": 3.0})
    assert r.total_cost is None
    # Static replay has actual == predicted (ratio 1.0) on exec; anchor charge 1.0 vs raw 8.0 must not skew TailGuard.
    assert all(x == pytest.approx(1.0) for x in eng.tail.history)
    assert audit_result(r.to_json(), b).ok


# ---------------------------------------------------------------- 11. Exploration overflow / failed items
def test_exploration_skips_overflow_and_failed_items_and_records_coverage():
    b, _ = make_bundle(40, seed=31, pos_rate=0.8)
    cat = make_catalog(pi=0.1)
    # Find the first two items in seeded permutation (seed=20261211) and make one overflow all tiers, one fail readout.
    from system.v2.layer1 import seeded_permutation

    perm = seeded_permutation([c.candidate_id for c in b.candidates], 20261211)
    c_over, c_fail = perm[0], perm[1]
    acts = tuple(replace(a, tokens=40000) if a.members[0] == c_over else a for a in b.actions)
    obs = tuple(Observation(o.key, (), invalid=True, error="bad") if o.key == s0(LO, c_fail) else o for o in b.observations)
    b = replace(b, actions=acts, observations=obs)
    mech = Mechanisms(groups=(), adaptive_init_tier=False, init_tier=LO, tiers=(LO,))
    eng, r = run(b, cat, contract(exec=100.0), mech=mech)
    cov = r.stats["sample_coverage"]
    assert cov["target_m0"] == 16
    assert cov["valid_judged"] == 14
    assert cov["skipped"][c_over] == "context_overflow"
    assert cov["complete"] is False
    # Conservative shrinkage on missing sample slot prevents extrapolating pure 14-item sample without prior weight.
    s_obs = sum(B.sample_sum for B in eng.buckets.values())
    assert eng.pi_bar() == pytest.approx((len(eng.sample_skipped) * cat.selectivity_prior + s_obs) / (14 + len(eng.sample_skipped)))
    assert audit_result(r.to_json(), b).ok


# ---------------------------------------------------------------- 12. Certify, backends, valuation z=0, audit, eval
def test_certify_handles_previously_failed_reference_and_overflow_cleanly():
    b, _ = make_bundle(20, seed=37, pos_rate=0.8)
    # Candidate c000 has high LO score (returned) but invalid REF readout during execution.
    fail_ref = s0(REF, "c000")
    qo = {(LO, "c000"): 0.99}
    b, _ = make_bundle(20, seed=37, pos_rate=0.8, q_override=qo)
    obs = tuple(Observation(o.key, (), invalid=True, error="bad") if o.key == fail_ref else o for o in b.observations)
    b = replace(b, observations=obs)
    script = [[(s0(LO, f"c{i:03d}"), "scan", False, ()) for i in range(10)] + [(fail_ref, "upgrade", False, ())]]
    q = contract(limit=5, budgets=Budgets(exec=50.0, audit=100.0))
    eng, r = run(b, make_catalog(), q, policy=Scripted(script))
    assert "c000" in r.returned and REF in eng.store.items["c000"].failed
    # Certify must not re-dispatch fail_ref and must count it conservatively in known_fp.
    cert = certify(eng, r, CertSpec(epsilon=2.0, delta=0.05, seed=1))
    assert cert.known_fp >= 1
    assert cert.status in ("certified", "uncertified")


def test_make_backend_supports_local_dm_and_bounded_dm_on_cpu():
    b, _ = make_bundle(12, seed=41)
    cat = make_catalog()
    data = TaskData("synth", "test", "filter", b, FeatureVault({}, {}), {}, {"protocol": "synth"}, ())
    q = QueryContract(budgets=Budgets(exec=20.0), reference=ReferenceProtocol(tier=REF, threshold=0.5, protocol="synth"))
    # 1) BoundedDM via api.run_query
    obs_map = {o.key: o for o in b.observations}

    def exec_bounded(actions, cap):
        return [replace(obs_map[a.key], card_seconds=a.cost * 0.9) for a in actions]

    r_bnd = api.run_query(
        q,
        cat,
        data,
        strategy="fixed_tier",
        strategy_args={"tier": LO, "w": 4},
        backend={"kind": "bounded_dm", "execute_bounded": exec_bounded, "bound_source": "test_cap"},
    )
    assert len(r_bnd.decisions) == 12
    assert r_bnd.provenance["backend_provenance"]["bound_source"] == "test_cap"
    assert audit_result(r_bnd.to_json(), b).ok

    # 2) LocalDM with deterministic mock HTTP post & clock via api.make_backend (instance mode with static CostModel)
    acts_d2 = tuple(replace(a, tokens=16, fingerprint=f"fp_{a.key}") for a in b.actions if a.tier == LO)
    b_d2 = replace(b, actions=acts_d2, observations=tuple(o for o in b.observations if o.key in {a.key for a in acts_d2}))
    reqs_enc = {a.key: EncodedRequest(tuple(range(16)), (10, 11), a.fingerprint, "D2_famB_g5") for a in acts_d2}
    t_now = [0.0]

    def fake_clock():
        t_now[0] += 0.25
        return t_now[0]

    def fake_post(port, body):
        return {"meta_info": {"prompt_tokens": len(body["input_ids"][0]), "cached_tokens": 0, "output_token_ids_logprobs": [[[-0.2, 10], [-1.7, 11]]]}}

    from system.layer2.backends.measured import LocalDM

    dm = LocalDM(reqs_enc, {LO: 30000}, concurrency=2, clock=fake_clock, post=fake_post)
    data_d2 = TaskData("synth", "test", "filter", b_d2, FeatureVault({}, {}), {}, {"protocol": "D2_famB_g5"}, ())
    q_d2 = QueryContract(budgets=Budgets(exec=20.0), reference=ReferenceProtocol(tier=REF, threshold=0.5, protocol="D2_famB_g5"))
    cat_d2 = replace(cat, reference={"tier": REF, "threshold": 0.5, "protocol": "D2_famB_g5", "tie_rule": "ge"}, tiers=(LO, REF))
    r_loc = api.run_query(
        q_d2,
        cat_d2,
        data_d2,
        strategy="fixed_tier",
        strategy_args={"tier": LO, "w": 4},
        backend={"kind": "instance", "instance": dm, "cost_mode": "static"},
    )
    assert r_loc.ledger["exec"]["settled"] > 0
    assert "dm_ports" in r_loc.provenance["backend_provenance"]


def test_reduced_point_includes_z0_branch_under_quota_when_positive():
    cat = make_catalog()
    # High selectivity pi=0.85, high quota substitute mu=1.2 (so tau = (1+1.2)/3 = 0.733, while g>=0 is p>=1/3: Z=0 branch still has g>0!)
    A, F, pi, mu, K = 2.0, 1.0, 0.85, 1.2, 10.0
    st = struct_stats("S1", LO, 4, skip=0.0)
    est = structure_estimate(st, None, pi, (F + mu) / (A + F), 4, ValuationParams(conservative_z=0.0))
    est_zero = replace(est, r1=0.0, r0=0.0, skip=0.0, skip1=0.0, skip0=0.0)
    red = reduced_point("b", est_zero, 20, 20.0, 0, 0.0, pi, mu, cat, A, F, K, None, 0.0)
    direct = scan_point("b", LO, 20, 20.0, pi, mu, cat, A, F, K, None)
    assert len(direct.admits) == 2
    assert red.G == pytest.approx(direct.G)


def test_audit_catches_part_tampering_unpaid_group_and_gate_tampering():
    members = ("c000", "c001", "c002", "c003")
    b, _ = make_bundle(16, seed=43, groups=[("S1", LO, members, (0.2, 0.8))])
    gk = akey(LO, "S1", 4, "g" + "-".join(members) + "S1")
    # Tag the group as requiring paid feature bge_m3_cos
    acts = tuple(replace(a, bucket="synth::bge_m3_cos__quantile__k4::b0") if a.key == gk else a for a in b.actions)
    b = replace(b, actions=acts, feature_costs=(("bge_m3_cos", 2.0),))
    vault = FeatureVault({"bge_m3_cos": 2.0}, {"bge_m3_cos": {c.candidate_id: 0.5 for c in b.candidates}})
    _eng, r = run(b, make_catalog(), contract(budgets=Budgets(exec=50.0, part=5.0)), policy=Scripted([]), vault=vault)
    assert gk not in _eng.actions
    assert not r.by_purpose and audit_result(r.to_json(), b).ok

    # Normal run with paid view properly materialized passes audit, and tampering part ledger or S1 gate fails audit.
    b_free, _ = make_bundle(16, seed=43, groups=[("S1", LO, members, (0.2, 0.8))])
    _, r_ok = run(b_free, make_catalog(), contract(exec=50.0), policy=Scripted([[(gk, "group", False, None)], []]))
    doc = r_ok.to_json()
    assert audit_result(doc, b_free).ok
    rep_unpaid = audit_result(doc, b)
    assert not rep_unpaid.ok and any("paid-view group" in f for f in rep_unpaid.failures)
    forged = r_ok.to_json()
    forged["stats"]["materializations"] = [
        {"feature": "bge_m3_cos", "scope": "full", "charge": 0, "purpose": "materialize_full", "n_cids": 16, "wave": 1}
    ]
    assert any("payment" in f for f in audit_result(forged, b).failures)
    bad_part = dict(doc, ledger={k: dict(v) for k, v in doc["ledger"].items()})
    bad_part["ledger"]["part"]["settled"] = 1.0
    assert not audit_result(bad_part, b_free).ok
    bad_gate = r_ok.to_json()
    bad_gate["waves"][0]["results"][0]["gate"]["branch"] = "closed"
    assert not audit_result(bad_gate, b_free).ok


def test_eval_fields_tail_guard_window_and_map_fit_extreme_logits():
    s = score(["c0", "c1"], {"c0": 1, "c1": 0, "c2": 1, "c3": 1}, K=2, r_tp=1.0, l_fp=1.0, l_fn=1.0)
    assert s["M"] == 3 and s["satisfiable_quota"] == 2 and s["shortfall"] == 1 and s["n_returned"] == 2

    b, _ = make_bundle(6, seed=47)
    _, r = run(b, make_catalog(), contract(limit=3, exec=20.0), policy=FixedTierPolicy(LO, w=6))
    ev = evaluate_result(
        r,
        "synth",
        ref_labels={f"c{i:03d}": int(i < 4) for i in range(6)},
        gold={f"c{i:03d}": int(i in (0, 1, 4)) for i in range(6)},
    )
    assert ev["reference_vs_gold"] is not None
    assert ev["reference_vs_gold"]["satisfiable_quota"] == 3
    assert ev["reference_exhaustive_vs_gold"]["M"] == 3

    tg = TailGuard(window=3)
    for r_val in (1.0, 1.1, 1.2, 2.0, 2.0):
        tg.observe(1.0, r_val)
    assert len(tg.history) == 3 and list(tg.history) == [1.2, 2.0, 2.0]

    fit = map_fit(np.array([-1e4, 1e4]), np.array([0.0, 1.0]), np.zeros(2), np.eye(2))
    assert np.all(np.isfinite(fit.theta))


def test_frozen_execution_skips_defer_only_upgrade(monkeypatch):
    from system.v2.frontier import DEFER, PlanPoint, upper_hull

    bundle, _ = make_bundle(12, seed=17)
    policy = OptimizerPolicy(freeze_after_waves=3)
    eng = Engine(
        contract(exec=15.0), make_catalog(), bundle, ReplayBackend(bundle), policy=policy,
        mechanisms=Mechanisms(upgrades=True, rewave=False), cost_model=CostModel(mode="static"),
    )
    policy.frozen = {"choices": {}, "lam": 0.0}
    up = "up:c000"
    tiny = upper_hull([PlanPoint(up, "tiny", G=1e-16, C=1.0, tier=REF)], up)
    assert len(tiny) == 1 and tiny[0].name == DEFER
    units = {up: tiny}
    monkeypatch.setattr(policy, "_upgrade_units", lambda *_: units)
    assert policy._execute_frozen(eng, {}).stop == "no_positive_gain"
    up2 = "up:c001"
    units[up2] = upper_hull([PlanPoint(up2, "useful", G=0.2, C=1.0, tier=REF)], up2)
    proposal = policy._execute_frozen(eng, {})
    assert proposal.stop is None
    assert [r.action.members for r in proposal.requests] == [("c001",)]
