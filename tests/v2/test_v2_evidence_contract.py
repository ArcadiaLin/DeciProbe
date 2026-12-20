"""Evidence, incremental probe costs and realized utility under the V2 contract."""

from dataclasses import replace

import numpy as np
import pytest

from eval.v2_eval import evaluate_result
from system.contracts import Observation
from system.layer2.backends.measured import EncodedRequest
from system.layer2.backends.replay import ReplayBackend
from system.v2 import api
from system.v2.audit import audit_result
from system.v2.batching import BatchParams
from system.v2.catalog_build import build_catalog
from system.v2.config import Mechanisms, Params
from system.v2.contract import Budgets, Pool
from system.v2.data import FeatureVault, TaskData
from system.v2.frontier import allocate, upper_hull
from system.v2.maintenance import maintain
from system.v2.optimizer import OptimizerPolicy
from system.v2.policies import FixedTierPolicy
from system.v2.trace import load
from system.v2.utility import g
from system.v2.valuation import cascade_points, upgrade_unit_points

from .test_v2_engine import Scripted, run, s0
from .v2_synth import LO, MID, REF, contract, make_bundle, make_catalog, struct_stats

MEMBERS = tuple(f"c{i:03d}" for i in range(4))


def invalid(bundle, key):
    return replace(
        bundle,
        observations=tuple(
            Observation(key, (), invalid=True, error="bad_readout") if o.key == key else o
            for o in bundle.observations
        ),
    )


def test_catalog_and_execution_agree_on_reference_group_ties(monkeypatch):
    class Snapshot:
        version = "synth"

        def rows(self, task, tiers):
            for cid in MEMBERS:
                for score in (None, 0.5, 0.9):
                    yield {
                        "split": "cal",
                        "structure": "S0",
                        "tier": MID,
                        "candidate_id": cid,
                        "prob_true": score,
                    }
            yield {
                "split": "cal",
                "structure": "S1",
                "tier": MID,
                "member_item_ids": MEMBERS,
                "p_group_positive": 0.1,
            }

    monkeypatch.setattr("system.v2.catalog_build.Snapshot", lambda _: Snapshot())
    ref = replace(contract().reference, tier=MID, tie_rule="gt")
    cat = build_catalog("unused", ["synth"], reference=ref, tiers=(MID,))
    st = cat.structure("S1", MID, 4)
    assert cat.selectivity_prior == 0
    assert (st.risk_alpha, st.risk_beta) == (1, 2)
    b, _ = make_bundle(
        4, groups=[("S1", MID, MEMBERS, (0.9, 0.1))], q_override={(MID, c): 0.5 for c in MEMBERS}
    )
    eng, _ = run(b, cat, replace(contract(), reference=ref), policy=FixedTierPolicy(MID))
    assert not eng.group_known_positive(b.actions[-1], MID)


@pytest.mark.parametrize("reference_first", [True, False])
def test_smaller_reference_is_final_in_both_observation_orders(reference_first):
    cid = MEMBERS[0]
    b, _ = make_bundle(1, q_override={(REF, cid): 0.999, (MID, cid): 0.5})
    cat = make_catalog()
    cat = replace(cat, reference=dict(cat.reference, tier=MID, tie_rule="gt"))
    q = contract(tune=3)
    q = replace(q, reference=replace(q.reference, tier=MID, tie_rule="gt"))
    if reference_first:
        policy = Scripted(
            [
                [(s0(MID, cid), "scan", False, ())],
                [(s0(REF, cid), "upgrade", False, ())],
            ]
        )
    else:
        policy = FixedTierPolicy(REF)
    eng, result = run(b, cat, q, policy=policy)
    if not reference_first:
        assert result.by_purpose["anchor"] == 3
        assert result.stats["map_fits"]
    assert result.decisions[cid]["best"] == MID
    assert result.decisions[cid]["p"] == 0
    assert not result.returned
    assert not OptimizerPolicy()._upgrade_units(eng, 0)
    assert audit_result(result.to_json(), b).ok
    doc = result.to_json()
    doc["decisions"][cid].update(best=REF, q=0.999, calib=[REF, 1, 0, 0, 0, 0], p=0.999)
    assert any("highest-priority" in f for f in audit_result(doc, b).failures)


@pytest.mark.parametrize("budget", [20, 50])
def test_probe_admission_and_tail_trimming_preserve_production_groups(budget):
    n = 200
    groups = [
        ("S1", LO, tuple(f"c{i:03d}" for i in range(j, j + 4)), (0.1, 0.9)) for j in range(0, n, 4)
    ]
    b, _ = make_bundle(n, seed=17, pos_rate=0.1, groups=groups)
    b = replace(b, actions=tuple(replace(a, cost=0.15) if a.kind == "S1" else a for a in b.actions))
    st = struct_stats("S1", LO, 4, open_by_class=(0.02, 0.2, 0.4), skip=0.01)
    cat = make_catalog(structures={("S1", LO, 4): st}, pi=0.1)
    mech = Mechanisms(
        exploration=False,
        partition=False,
        upgrades=False,
        probe_alpha=0.5,
        groups=(("S1", 4),),
        tiers=(LO,),
    )
    par = Params(max_waves=1, batch=BatchParams(adaptive=False, fixed=64), tail_guard=False)
    q = contract(exec=budget)
    _, base = run(b, cat, q, mech=replace(mech, probe_alpha=0), params=par)
    _, trial = run(b, cat, q, mech=mech, params=par)
    wave = trial.waves[0]
    normal = [r for r in wave["requests"] if not r["extra"]]
    assert len(normal) == 16
    assert normal == base.waves[0]["requests"]
    # lock_min guarantees one reservation per group. A retained probe can
    # reduce the free balance for additional members after the gate opens.
    assert [o["commit"] for o in wave["obligations_new"]] == [
        o["commit"] for o in base.waves[0]["obligations_new"]
    ]
    if budget == 20:
        assert wave["obligations_new"] == base.waves[0]["obligations_new"]
        assert wave["rejected"] and trial.extra_used == 0
    else:
        assert trial.extra_used == pytest.approx(4.15)
    assert audit_result(trial.to_json(), b).ok


def test_normal_request_owns_shared_key_and_duplicate_probe_loses_orphan_pairs():
    b, _ = make_bundle(4, groups=[("S1", LO, MEMBERS, (0.9, 0.1))])
    key = b.actions[-1].key
    script = [
        [
            (key, "probe_group", True, (0, 1, 2, 3)),
            (s0(LO, MEMBERS[0]), "probe_pair", True, ()),
            (key, "group", False, None),
        ]
    ]
    _, r = run(b, make_catalog(), contract(exec=100), policy=Scripted(script))
    assert r.extra_used == 0
    assert r.by_purpose == {"group": 0.7}
    assert audit_result(r.to_json(), b).ok


@pytest.mark.parametrize("failed_group", [True, False])
def test_invalid_probe_is_charged_but_never_updates_closed_risk(failed_group):
    b, _ = make_bundle(4, pos_rate=0, groups=[("S1", LO, MEMBERS, (0.9, 0.1))])
    group = b.actions[-1].key
    b = invalid(b, group if failed_group else s0(LO, MEMBERS[0]))
    st = struct_stats("S1", LO, 4)
    cat = make_catalog(structures={("S1", LO, 4): st})
    script = [
        [(group, "probe_group", True, (0, 1, 2, 3))]
        + [(s0(LO, c), "probe_pair", True, ()) for c in MEMBERS]
    ]
    _, r = run(b, cat, contract(exec=100), policy=Scripted(script))
    assert r.extra_used == pytest.approx(4.7)
    assert r.waves[0]["probe_unresolved"][0]["group"] == group
    assert not r.waves[0].get("probe_results")
    assert not any(s["paired_n"] for s in r.stats["structs"].values())
    new = maintain(cat, [r]).structures["S1", LO, 4]
    assert (new.risk_alpha, new.risk_beta) == (st.risk_alpha, st.risk_beta)
    assert audit_result(r.to_json(), b).ok


@pytest.mark.parametrize("kind", ["S1", "S2"])
def test_audit_derives_fresh_positions_and_obligations_from_gate(kind):
    probs = (0.2, 0.8) if kind == "S1" else (0.02, 0.94, 0.01, 0.01, 0.01, 0.01)
    b, _ = make_bundle(4, groups=[(kind, MID, MEMBERS, probs)])
    script = [[(b.actions[-1].key, "group", False, None)]]
    _, r = run(
        b, make_catalog(), contract(exec=100), policy=Scripted(script), params=Params(max_waves=1)
    )
    doc = r.to_json()
    assert doc["unfulfilled"] and audit_result(doc, b).ok
    doc["unfulfilled"] = []
    doc["unverified"] = {}
    doc["waves"][0]["obligations_new"] = []
    assert any("neither verified" in f for f in audit_result(doc, b).failures)
    doc["waves"][0]["requests"][0]["fresh"] = []
    doc["waves"][0]["results"][0]["gate"]["verify"] = []
    assert any("fresh member mismatch" in f for f in audit_result(doc, b).failures)


def test_invalid_verification_is_unfulfilled_even_with_earlier_low_tier_evidence():
    probs = (0.02, 0.94, 0.01, 0.01, 0.01, 0.01)
    b, _ = make_bundle(4, groups=[("S2", MID, MEMBERS, probs)])
    cid = MEMBERS[0]
    b = invalid(b, s0(MID, cid))
    script = [[(s0(LO, cid), "scan", False, ())], [(b.actions[-1].key, "group", False, None)]]
    _, r = run(b, make_catalog(), contract(exec=100), policy=Scripted(script))
    assert r.decisions[cid]["best"] == LO
    assert r.unfulfilled[0]["reason"] == "invalid_readout"
    assert audit_result(r.to_json(), b).ok
    doc = r.to_json()
    doc["unfulfilled"] = []
    assert not audit_result(doc, b).ok


def test_audit_checks_verification_tier_and_wave():
    b, _ = make_bundle(4, groups=[("S1", MID, MEMBERS, (0.2, 0.8))])
    group = b.actions[-1].key
    script = [[(s0(LO, MEMBERS[0]), "scan", False, ())], [(group, "group", False, None)]]
    _, r = run(b, make_catalog(), contract(exec=100), policy=Scripted(script))
    assert audit_result(r.to_json(), b).ok
    doc = r.to_json()
    doc["waves"][2]["wave"] = doc["waves"][1]["wave"]
    assert any("prior matching" in f for f in audit_result(doc, b).failures)
    doc = r.to_json()
    low = doc["waves"][0]["requests"][0]
    low.update(purpose="verify", reason=f"obligation:{group}")
    doc["waves"][2]["requests"].append(low)
    doc["waves"][2]["results"].extend(doc["waves"][0]["results"])
    doc["waves"][0]["requests"] = []
    doc["waves"][0]["results"] = []
    assert any("prior matching" in f for f in audit_result(doc, b).failures)


@pytest.mark.parametrize("constraint", [{"utility_floor": 0}, {"epsilon_ref": 1}])
def test_realized_floor_uses_frozen_domain_and_requires_complete_reference(constraint):
    b, _ = make_bundle(2, q_override={(LO, "c000"): 0.99, (LO, "c001"): 0.01})
    _, r = run(b, make_catalog(), contract(limit=1, **constraint), policy=FixedTierPolicy(LO))
    labels = {"c000": 0, "c001": 1, "outside": 1}
    ev = evaluate_result(r, "synth", ref_labels=labels, gold={})
    assert ev["predicted_floor_met"] is True and ev["realized_floor_met"] is False
    assert ev["reference_coverage"] == 1 and ev["reference"]["M"] == 1
    assert ev["realized_utility"] == -2
    assert ev["realized_paired_vs_reference"] == -3
    assert ev["realized_floor_gap"] == 2
    del labels["c001"]
    partial = evaluate_result(r, "synth", ref_labels=labels, gold={})
    assert partial["reference_coverage"] == 0.5 and partial["reference_missing"] == 1
    assert partial["predicted_floor_met"] is True
    for key in ("utility", "paired_vs_reference", "floor_gap", "floor_met"):
        assert partial[f"realized_{key}"] is None


@pytest.mark.parametrize("n", [4, 24])
def test_paid_view_ignores_empty_cost_samples(n):
    b, _ = make_bundle(n)
    b = replace(b, actions=tuple(replace(a, tokens=40000) if a.tier == MID else a for a in b.actions))
    feature = "bge_m3_cos"
    vault = FeatureVault({feature: 2.0}, {feature: {c.candidate_id: 0.5 for c in b.candidates}})
    _, result = run(
        b, make_catalog(), contract(exec=100, part=2), mech=Mechanisms(paid_view="paid"),
        vault=vault, specs={"paid": {"feature": feature, "zero": False, "edges": [0.5]}},
    )
    selection = next(w["scheme_selection"] for w in result.waves if "scheme_selection" in w)
    paid = next(e for e in selection["evaluations"] if e["scheme"] == "paid")
    if n == 4:
        assert paid["skipped"] == "no_remaining"
        assert result.ledger["part"]["settled"] == 0
    else:
        assert paid["value"] > 0
        assert result.ledger["part"]["settled"] == pytest.approx(2 * 16 / n)
    assert audit_result(result.to_json(), b).ok


@pytest.mark.parametrize("kind", ["instance", "bounded_dm"])
def test_runtime_config_is_stable_and_exportable(tmp_path, kind):
    b, _ = make_bundle(1)
    data = TaskData("synth", "test", "filter", b, FeatureVault({}, {}), {}, {}, ())
    obs = {o.key: o for o in b.observations}

    def bounded(actions, cap):
        return [replace(obs[a.key], card_seconds=a.cost) for a in actions]

    digests = []
    for i in range(2):
        backend = {"kind": kind, "cost_mode": "static"}
        if kind == "instance":
            backend["instance"] = ReplayBackend(b)
        else:
            backend.update(execute_bounded=bounded, bound_source="test_cap")
        cfg = {
            "task": "synth",
            "query": {"reference": {"protocol": "synth"}, "budgets": {"exec": 10}},
            "backend": backend,
        }
        path = tmp_path / str(i)
        result = api.run_config(cfg, data=data, catalog=make_catalog(), out_dir=path)
        doc = load(path / "result.json.gz")
        assert doc == result.to_json()
        assert audit_result(doc, b).ok
        key = "instance" if kind == "instance" else "execute_bounded"
        assert "runtime" in doc["config"]["source_config"]["backend"][key]
        assert not isinstance(backend[key], dict)
        digests.append(result.digest())
    assert digests[0] == digests[1]


@pytest.mark.parametrize("budget", range(9))
def test_fractional_plan_never_blocks_affordable_lower_tier(budget):
    b, _ = make_bundle(1)
    _, r = run(
        b, make_catalog(), contract(exec=budget),
        mech=Mechanisms(exploration=False, groups=(), upgrades=False, calibration=False),
        params=Params(tail_guard=False),
    )
    assert r.exec_cost == max(c for c in [0, 1, 3, 8] if c <= budget)
    if budget in (1, 3, 8):
        assert not r.waves[0]["rejected"]
    elif budget:
        assert r.waves[0]["rejected"]
        assert r.waves[0]["policy"]["fallback"] == r.waves[0]["requests"][0]["key"]
    assert audit_result(r.to_json(), b).ok


def test_local_backend_snapshot_preserves_request_identity_without_tokens():
    def callback():
        pass

    req = EncodedRequest((1234, 2345), (10, 11), "fp")
    backend = {"kind": "local_dm", "clock": callback, "post": callback, "requests": {"k": req}}
    snap = api._source_config({"backend": backend})["backend"]
    assert snap["post"] == snap["clock"]
    assert snap["clock"]["runtime"].endswith("callback")
    assert set(snap["requests"]) == {"count", "sha256"}
    assert snap["requests"]["count"] == 1
    backend["requests"]["k"] = replace(req, input_ids=(2345, 1234))
    changed = api._source_config({"backend": backend})["backend"]
    assert changed["requests"]["sha256"] != snap["requests"]["sha256"]


def test_unaffordable_reference_retries_lower_cost_upgrade():
    b, _ = make_bundle(1, q_override={(LO, "c000"): 0.30})
    _, r = run(
        b, make_catalog(), contract(exec=5, limit=1),
        mech=Mechanisms(groups=(), adaptive_init_tier=False, init_tier=LO, calibration=False),
        params=Params(tail_guard=False),
    )
    assert r.by_purpose == {"explore": 1, "upgrade": 3}
    assert r.waves[1]["policy"]["fallback"] == s0(MID, "c000")
    assert audit_result(r.to_json(), b).ok


def test_retry_honors_tail_guard_and_shared_pool():
    b, _ = make_bundle(1)
    for cap, expected in [(1.0, 0.0), (1.1, 1.0)]:
        budgets = Budgets(exec=10, pools=(Pool("combined", ("part", "exec"), cap),))
        _, result = run(
            b, make_catalog(), contract(budgets=budgets),
            mech=Mechanisms(exploration=False, groups=(), upgrades=False),
        )
        assert result.exec_cost == expected
        assert not result.overruns


def test_rechecks_compete_with_each_other_and_cannot_make_impossible_floor_feasible():
    b, _ = make_bundle(8, q_override={(LO, f"c{i:03d}"): 0.30 for i in range(8)})
    q = contract(exec=72, limit=1, utility_floor=1.5)
    _, r = run(
        b, make_catalog(), q,
        mech=Mechanisms(tiers=(LO, REF), groups=(), adaptive_init_tier=False, init_tier=LO, calibration=False),
        params=Params(batch=BatchParams(adaptive=False, fixed=8)),
    )
    first = r.waves[1]["policy"]
    assert first["n_upgrade_units"] == 8
    assert first["alloc"]["value"] == pytest.approx(q.A)
    assert first["alloc"]["increments"] == 4
    assert not first["alloc"]["feasible"]
    assert audit_result(r.to_json(), b).ok


def test_recheck_replaces_existing_gain_and_releases_slot_to_substitute():
    # p=.6 gives .8, and a substitute is worth .5. On a negative reference
    # the substitute fills the slot, so the new value is .6*2 + .4*.5.
    pts = upgrade_unit_points("x", LO, 0.6, 0.6, 0.5, {REF: 1}, make_catalog(), 2, 1)
    existing = np.array([g(0.6, 2, 1), 0.5])
    hull = upper_hull(pts, "up:x")
    al = allocate({"up:x": hull}, 1, K=1, existing=existing)
    assert al.value == pytest.approx(0.6)
    assert al.value == pytest.approx(pts[0].G)


def test_cascade_replaces_upgraded_bins_and_competes_with_rechecks():
    cat = make_catalog()
    # Both classes lie in the same score bin. Reference upgrades admit
    # exactly 0.3 per scan, and the pre-upgrade signal must disappear.
    cat.signal[LO] = {1: np.array([0.34]), 0: np.array([0.31])}
    cascade = cascade_points("a", LO, 2, 2, 0.3, 0, cat, 2, 1, 1, None, {REF: 8})[-1]
    assert cascade.G == pytest.approx(1.2)
    assert cascade.C == pytest.approx(18)
    assert cascade.G_other == 0
    up = upgrade_unit_points("x", LO, 0.3, 0.3, 0, {REF: 8}, cat, 2, 1)
    hulls = {"a": upper_hull([cascade], "a"), "up:x": upper_hull(up, "up:x")}
    assert allocate(hulls, 26, K=1).value == pytest.approx(1.8)
    full = cascade_points("a", LO, 8, 8, 0.3, 0, cat, 2, 1, 1, None, {REF: 8})[-1]
    assert full.G == pytest.approx(2)
    hulls["a"] = upper_hull([full], "a")
    assert allocate(hulls, 80, K=1).value == pytest.approx(2)


@pytest.mark.parametrize("via_closed", [False, True])
def test_failed_pointwise_tier_is_masked_and_switches_to_next_tier_across_waves(via_closed):
    groups = [("S1", LO, MEMBERS, (0.95, 0.05))] if via_closed else []
    b, _ = make_bundle(4, pos_rate=0.5, groups=groups)
    for c in MEMBERS:
        b = invalid(b, s0(LO, c))
    st = struct_stats("S1", LO, 4, open_by_class=(0.05, 0.2, 0.5), skip=0.4)
    cat = make_catalog(structures={("S1", LO, 4): st}, pi=0.6)
    mech = Mechanisms(
        exploration=False,
        partition=False,
        direction=False,
        upgrades=False,
        calibration=False,
        probe_alpha=0.0,
        groups=(("S1", 4),) if via_closed else (),
        tiers=(LO, MID),
    )
    _, r = run(b, cat, contract(exec=40), mech=mech, params=Params(tail_guard=False))
    assert all(r.decisions[c]["status"] == "judged" and r.decisions[c]["best"] == MID for c in MEMBERS)
    assert audit_result(r.to_json(), b).ok


@pytest.mark.parametrize("kind", ["S1", "S2"])
def test_cross_wave_locked_members_never_truncate_overlapping_groups(kind):
    probs = (0.1, 0.9) if kind == "S1" else (0.01, 0.96, 0.01, 0.01, 0.005, 0.005)
    g1_members = ("c000", "c001", "c002", "c003")
    g2_members = ("c000", "c004", "c005", "c006")
    b, _ = make_bundle(7, groups=[(kind, LO, g1_members, probs), ("S1", LO, g2_members, (0.1, 0.9))])
    g1, g2 = b.actions[-2].key, b.actions[-1].key
    # Wave 1 opens g1 and locks c000; wave 2 attempts overlapping g2 before c000 settles.
    script = [[(g1, "group", False, None)], [(g2, "group", False, None)], []]
    _, r = run(b, make_catalog(), contract(exec=100), policy=Scripted(script))
    assert r.waves[1]["rejected"] == [(g2, "member_conflict")]
    assert audit_result(r.to_json(), b).ok
    # Tamper: force a truncated or conflicting group into wave 2 and verify audit catches both.
    _, extra = run(b, make_catalog(), contract(exec=100), policy=Scripted([[(g2, "group", False, None)], []]))
    doc = r.to_json()
    doc["waves"][1]["requests"].extend(extra.waves[0]["requests"])
    doc["waves"][1]["results"].extend(extra.waves[0]["results"])
    assert any("group member conflict" in f for f in audit_result(doc, b).failures)
    doc["waves"][1]["requests"][-1]["fresh"] = [1, 2, 3]
    assert any("fresh member mismatch" in f for f in audit_result(doc, b).failures)


def test_partial_commitment_preserves_group_member_order_and_single_fallback():
    ordered_members = ("c003", "c001", "c002", "c000")
    b, _ = make_bundle(4, groups=[("S1", LO, ordered_members, (0.1, 0.9))])
    costs = {"c003": 1.0, "c001": 5.0, "c002": 1.0, "c000": 1.0}
    b = replace(
        b,
        actions=tuple(
            replace(a, cost=costs[a.members[0]]) if a.kind == "S0" and a.tier == LO else a
            for a in b.actions
        ),
    )
    gkey = b.actions[-1].key
    # Group costs 0.7; remaining exec 3.3 locks the 3 cheapest items {c000, c002, c003}
    # and must keep their original group order [c003, c002, c000].
    _, r = run(
        b, make_catalog(), contract(exec=4.0),
        policy=Scripted([[(gkey, "group", False, None)], []]),
        params=Params(tail_guard=False),
    )
    assert r.waves[0]["obligations_new"][0]["members"] == ["c003", "c002", "c000"]
    assert [rq["members"][0] for rq in r.waves[1]["requests"]] == ["c003", "c002", "c000"]
    assert audit_result(r.to_json(), b).ok

    # Custom schemes omitting 'single' still include and fall back to 'single' when full paid fee fails.
    vault = FeatureVault({"bge_m3_cos": 5.0}, {"bge_m3_cos": {c: 0.5 for c in MEMBERS}})
    _, r_fb = run(
        b, make_catalog(), contract(exec=10, part=3.0),
        mech=Mechanisms(schemes=("paid_only",), paid_view="paid_only", groups=()),
        vault=vault, specs={"paid_only": {"feature": "bge_m3_cos", "zero": False, "edges": [0.5]}},
    )
    sel = next(w["scheme_selection"] for w in r_fb.waves if "scheme_selection" in w)
    assert any(e["scheme"] == "single" for e in sel["evaluations"])
    assert sel["chosen"] == "single"
    assert audit_result(r_fb.to_json(), b).ok


def test_frontier_slope_tie_rounding_and_unconsulted_window_cache_invalidation():
    from system.v2.controller import Proposal
    from system.v2.frontier import PlanPoint
    from system.v2.layer2 import Request

    # Slopes differ only at 1e-16 noise: unit 'a' must still beat unit 'b' on 12-decimal rounding.
    ha = upper_hull([PlanPoint("a", "p", 1.0 - 1e-16, 1.0)], "a")
    hb = upper_hull([PlanPoint("b", "p", 1.0 + 1e-16, 1.0)], "b")
    al = allocate({"b": hb, "a": ha}, 1.0)
    assert al.reached["a"] == 1 and al.reached["b"] == 0

    # Window cached in wave 1, skipped in wave 2 while c000 gets judged, re-read in wave 3.
    b, _ = make_bundle(4, groups=[("S1", LO, MEMBERS, (0.1, 0.9))])
    pol = OptimizerPolicy()
    eng = api.Engine(contract(exec=20), make_catalog(), b, ReplayBackend(b), policy=pol)
    w1, _, _ = pol._group_window(eng, "all", "S1", LO, 4)
    assert w1 and w1[0][1] == (0, 1, 2, 3)
    rec1 = {"wave": 1}
    disp = eng._reserve([], Proposal([Request(eng.point[LO, "c000"], "scan", predicted=1.0)], 1), [], rec1)
    eng._execute(disp, rec1)
    # Wave 2 propose invalidates _wcache even if groups are not queried during wave 2.
    pol.phase = "execute"
    eng.m = replace(eng.m, groups=())
    pol.propose(eng, {"wave": 2})
    eng.touched_wave = set()
    w3, _, _ = pol._group_window(eng, "all", "S1", LO, 4)
    assert w3 and w3[0][1] == (1, 2, 3)


@pytest.mark.parametrize("probe", [False, True])
def test_paid_alias_blocks_even_explicit_requests(probe):
    b, _ = make_bundle(4, groups=[("S1", LO, MEMBERS, (0.9, 0.1))])
    a = replace(b.actions[-1], bucket="synth::paid_only::b0")
    feature = "bge_m3_cos"
    specs = {"paid_only": {"feature": feature, "zero": False, "edges": [0.5]}}
    b = replace(b, actions=(*b.actions[:-1], a), feature_costs=((feature, 2.0),))
    vault = FeatureVault({feature: 2.0}, {feature: dict.fromkeys(MEMBERS, 0.5)})
    script = [[(a.key, "probe_group" if probe else "group", probe, None)]]
    class Injected:
        def propose(self, E, rec):
            from system.v2.controller import Proposal
            from system.v2.layer2 import Request

            assert a.key not in E.actions and a not in E.groups_all
            return Proposal([Request(a, script[0][0][1], extra=probe, fresh=(0, 1, 2, 3))])

    unpriced = replace(b, feature_costs=())
    eng, r = run(unpriced, make_catalog(), contract(exec=100), policy=Injected(), specs=specs)
    assert not eng.group_unlocked(a) and not r.by_purpose
    eng, r = run(b, make_catalog(), contract(exec=100), policy=Injected(), vault=vault, specs=specs)
    assert not eng.group_unlocked(a) and not r.by_purpose
    assert audit_result(r.to_json(), b).ok

    class Paid(Scripted):
        def propose(self, E, rec):
            if E.wave == 1:
                assert E.pay_feature_sample(feature, MEMBERS)
                assert not E.group_unlocked(a)
                assert E.pay_feature_full(feature)
            return super().propose(E, rec)

    _, r = run(b, make_catalog(), contract(budgets=Budgets(exec=100, part=2)),
               policy=Paid(script), vault=vault, specs=specs)
    assert r.ledger["part"]["settled"] == 2 and r.exec_cost > 0
    assert audit_result(r.to_json(), b).ok
    doc = r.to_json()
    doc["stats"]["materializations"] = []
    assert any("paid-view group" in f for f in audit_result(doc, b).failures)


def test_audit_rejects_probe_group_against_cross_wave_locks():
    b, _ = make_bundle(4, groups=[("S1", LO, MEMBERS[:2], (0.1, 0.9)),
                                  ("S1", MID, MEMBERS[::2], (0.9, 0.1))])
    primary, probe = b.actions[-2:]
    script = [[(primary.key, "group", False, None), (probe.key, "probe_group", True, None)], []]
    _, r = run(b, make_catalog(), contract(exec=100), policy=Scripted(script))
    doc = r.to_json()
    assert audit_result(doc, b).ok
    first, second = doc["waves"][:2]
    for key in ("requests", "results"):
        row = next(row for row in first[key] if row["key"] == probe.key)
        first[key].remove(row)
        second[key].append(row)
    assert any("conflict in probe" in f for f in audit_result(doc, b).failures)


def test_catalog_requires_cal_for_build_cache_and_execution(tmp_path):
    ref = contract().reference
    with pytest.raises(ValueError, match="cal split"):
        api.catalog_for("synth", reference=ref, snapshot=tmp_path, split="test")
    with pytest.raises(ValueError, match="cal split"):
        build_catalog(tmp_path, ["synth"], split="test")
    b, _ = make_bundle(2)
    with pytest.raises(ValueError, match="cal sources"):
        run(b, replace(make_catalog(), sources=("version:synth:test",)), contract())


def test_catalog_cache_is_bound_to_manifest_protocol_and_verified_task(tmp_path, monkeypatch):
    import json

    from system.layer2.acquisition.common import digest, file_hash

    ref = contract().reference
    rows = tmp_path / "synth.jsonl"
    rows.write_text("".join(
        json.dumps({"tier": REF, "structure": "S0", "split": "cal", "candidate_id": c, "prob_true": i / 4}) + "\n"
        for i, c in enumerate(MEMBERS)
    ))
    meta = {"format": 1, "files": {"synth": file_hash(rows)}, "protocol": ref.protocol,
                "models": {t: t for t in (LO, MID, "tdec_4b", REF, "tdec_2b")}}
    monkeypatch.setattr(api, "load_features", lambda *_: ({}, {}))
    monkeypatch.setattr(api, "load_bucket_specs", lambda *_: {})

    def load_catalog():
        (tmp_path / "manifest.json").write_text(json.dumps(dict(meta, version=digest(meta))))
        return api.catalog_for("synth", reference=ref, snapshot=tmp_path, cache_dir=tmp_path / "cache")

    first = load_catalog()
    assert first.version == load_catalog().version
    meta["inventory"] = "new"
    second = load_catalog()
    assert second.version != first.version and second.notes["snapshot_version"] == digest(meta)
    with pytest.raises(ValueError, match="model identity"):
        second.validate_sources(models={REF: "new-model"})
    rows.write_text("")
    with pytest.raises(ValueError, match="checksum"):
        load_catalog()
    meta["protocol"] = "unrelated"
    with pytest.raises(ValueError, match="protocol"):
        load_catalog()
