"""Unit and trace-audit regression tests for Main1 & Main2 feedback into `system/`."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from eval import load_custom_bundle
from system.contracts import QueryContract
from system.layer1.partitions import (
    FrozenGroups,
    QuantilePartition,
    ResidualFrozenGroups,
    SinglePartition,
    ZeroBucketPartition,
)
from system.layer2.structures import StrictOrderConvolution, UtilityBoundaryConvolution
from system.layer3.baselines import BandCascade
from system.layer3.forecast import EmpiricalForecast
from system.layer3.online import CrossPartitionPolicy, OnlinePartitionSelector
from system.layer3.policies import (
    AdaptiveWaveJoint,
    GlobalWaveJoint,
    Option,
    StaticGroups,
    StaticScore,
)
from system.layer3.valuation import (
    EscalationBin,
    PairedEscalationVOI,
    PointwiseVOI,
    fit_paired_escalation_profile,
)
from system.layer3.voi import DensityAwareGroupCost
from system.runner import audit_trace, export_trace, run, verify_trace


def test_online_partition_selector_zero_waste_sampling_and_paid_feature_ledger(tmp_path):
    """Wave-1 S0-as-sampling selects an informative paid feature, logs auxiliary_charges, and passes verify_trace."""
    rows = []
    s0 = []
    for idx in range(80):
        cid = f"c{idx:02d}"
        is_dense = idx >= 60
        label = int(is_dense)
        rows.append(
            {
                "candidate_id": cid,
                "label": label,
                "noise": float((idx * 7) % 11),
                "bge_m3_cos": 0.85 + 0.005 * (idx - 60) if is_dense else 0.05 + 0.003 * idx,
            }
        )
        s0.append(
            {
                "candidate_id": cid,
                "tier": "tdec_0p8b",
                "prompt_tokens": 100,
                "prob_true": 0.92 if label else 0.03,
            }
        )

    bundle, _ = load_custom_bundle(
        rows,
        s0,
        rates={"tdec_0p8b": 1_000.0},  # 0.10 card-s per S0 call
        feature_columns=("noise", "bge_m3_cos"),
        feature_costs={"noise": 0.0, "bge_m3_cos": 0.15},
    )

    inner = CrossPartitionPolicy(
        tier="tdec_0p8b",
        mode="independent",
        feature="bge_m3_cos",
        stop_when_quota_met=True,
        seed=17,
    )
    policy = OnlinePartitionSelector(
        inner=inner,
        probe_tier="tdec_0p8b",
        sample_size=16,
        candidates=(
            ("single", SinglePartition(), ()),
            ("noise_q4", QuantilePartition("noise", 4), ("noise",)),
            ("bge_q4", QuantilePartition("bge_m3_cos", 4), ("bge_m3_cos",)),
        ),
        min_net_gain=0.05,
        seed=17,
    )
    contract = QueryContract(budget=6.0, limit=12, wave_size=16)
    out = run(contract, policy, bundle)
    report = audit_trace(out, bundle)

    assert out.stop_reason == "quota met"
    assert len(out.returned) == 12
    # Wave 0 is pure S0 sampling (zero feature fee); Wave 1 settles the 0.15 feature fee
    assert out.traces[0].reason == "partition probe:tdec_0p8b"
    assert out.traces[0].auxiliary_charges == ()
    assert len(out.traces[0].dispatched) == 16
    assert out.traces[1].auxiliary_charges == (("feature:bge_m3_cos", 0.15),)

    comp_map = dict(out.components)
    sel_doc = json.loads(comp_map["partition_selection"])
    assert sel_doc["chosen_name"] == "bge_q4"
    assert sel_doc["feature_fee"] == pytest.approx(0.15)
    assert sel_doc["expected_net_saving"] > 0.05

    s0_calls = sum(len(w.dispatched) for w in out.traces)
    assert out.cost == pytest.approx(0.15 + 0.10 * s0_calls)
    assert report.actual_settled_total == pytest.approx(out.cost)

    trace_path = tmp_path / "online_part_trace.json"
    export_trace(out, trace_path)
    assert verify_trace(trace_path, policy, bundle) == out


def test_online_partition_selector_skips_overpriced_feature_and_audits_tampering():
    """Overpriced feature fees are rejected in favor of zero-fee partitioning, and audit_trace catches fee tampering."""
    rows = [
        {
            "candidate_id": f"c{idx:02d}",
            "label": int(idx >= 18),
            "bge_m3_cos": 0.9 if idx >= 18 else 0.1,
        }
        for idx in range(24)
    ]
    s0 = [
        {
            "candidate_id": r["candidate_id"],
            "tier": "tdec_0p8b",
            "prompt_tokens": 100,
            "prob_true": 0.90 if r["label"] else 0.04,
        }
        for r in rows
    ]
    expensive_bundle, _ = load_custom_bundle(
        rows,
        s0,
        rates={"tdec_0p8b": 10_000.0},
        feature_columns=("bge_m3_cos",),
        feature_costs={"bge_m3_cos": 5.0},  # exceeds total table S0 cost (2.4s)
    )
    policy = OnlinePartitionSelector(
        inner=CrossPartitionPolicy(tier="tdec_0p8b", feature="bge_m3_cos"),
        probe_tier="tdec_0p8b",
        sample_size=8,
        candidates=(
            ("single", SinglePartition(), ()),
            ("bge_q4", QuantilePartition("bge_m3_cos", 4), ("bge_m3_cos",)),
        ),
    )
    out = run(QueryContract(budget=3.0, limit=3, wave_size=8), policy, expensive_bundle)
    audit_trace(out, expensive_bundle)
    assert all(w.auxiliary_charges == () for w in out.traces)
    sel_doc = json.loads(dict(out.components)["partition_selection"])
    assert sel_doc["chosen_name"] == "single"
    assert sel_doc["feature_fee"] == 0.0

    # Tamper test: inject an undeclared/mismatched auxiliary charge into the serialized trace
    tampered = json.loads(json.dumps(asdict(out)))
    tampered["traces"][0]["auxiliary_charges"] = [["feature:bge_m3_cos", 0.10]]
    with pytest.raises(ValueError, match="feature charge"):
        audit_trace(tampered, expensive_bundle)


def test_paired_escalation_voi_asymmetric_transitions_and_correlated_error_rejection():
    """PairedEscalationVOI rejects 4B->9B-style negative net utility (despite more item fixes) under U_bal,
    and flips positive under high-precision weights when FP->TN gains dominate."""
    # Calibration triples (p_low, p_high, y) in uncertainty band [0.25, 0.45]:
    # Under U_bal (tau* = 1/3):
    # - mid -> high has 3 FP->TN (+1 each = +3) and 2 TP->FN (-2 each = -4), plus 15 unchanged:
    #   corrected items (3) > introduced items (2), yet net utility = -1 / 20 = -0.05 < 0!
    mid_to_high_cal = (
        [(0.38, 0.20, 0.0)] * 3  # FP -> TN (+F)
        + [(0.38, 0.20, 1.0)] * 2  # TP -> FN (-A)
        + [(0.30, 0.28, 1.0)] * 5  # correlated FN -> FN (0)
        + [(0.26, 0.22, 0.0)] * 10  # TN -> TN (0)
    )
    # - low -> mid has 4 FN->TP (+2 each = +8) and 1 TN->FP (-1), net utility = +7 / 20 = +0.35 > 0
    low_to_mid_cal = (
        [(0.28, 0.85, 1.0)] * 4  # FN -> TP (+A)
        + [(0.28, 0.85, 0.0)] * 1  # TN -> FP (-F)
        + [(0.22, 0.15, 0.0)] * 15
    )

    profiles = {
        ("low", "mid"): fit_paired_escalation_profile(low_to_mid_cal, bins=1),
        ("mid", "high"): fit_paired_escalation_profile(mid_to_high_cal, bins=1),
    }
    assert profiles["mid", "high"][0].p_fp_to_tn == pytest.approx(3 / 20)
    assert profiles["mid", "high"][0].p_tp_to_fn == pytest.approx(2 / 20)

    rows = [{"candidate_id": "x", "prior": 0.36, "label": 1}]
    s0 = [
        {"candidate_id": "x", "tier": "low", "prompt_tokens": 1, "prob_true": 0.30},
        {"candidate_id": "x", "tier": "mid", "prompt_tokens": 2, "prob_true": 0.37},
        {"candidate_id": "x", "tier": "high", "prompt_tokens": 4, "prob_true": 0.25},
    ]
    bundle, _ = load_custom_bundle(rows, s0, rates={"low": 1e6, "mid": 1e6, "high": 1e6})

    valuer = PairedEscalationVOI(
        profiles=profiles,
        fallback_valuer=PointwiseVOI({"low": (0.85, 0.15), "mid": (0.92, 0.08), "high": (0.93, 0.07)}),
    )
    policy = GlobalWaveJoint(
        options=(Option("low"), Option("mid"), Option("high")),
        valuer=valuer,
        upgrade_order=("low", "mid", "high"),
    )

    # 1. Under U_bal = (1, 1, 1): scans at `low`, upgrades `low -> mid`, then REJECTS `mid -> high`!
    out_bal = run(QueryContract(budget=10.0, weights=(1.0, 1.0, 1.0)), policy, bundle)
    audit_trace(out_bal, bundle)
    dispatched_tiers = [w.dispatched[0].tier for w in out_bal.traces]
    assert dispatched_tiers == ["low", "mid"]
    assert out_bal.stop_reason == "no positive gain"
    assert out_bal.returned == ("x",)

    # 2. Explicit 4-way rate bin with p_fp_to_tn=0.15, p_tp_to_fn=0.10:
    #    - Under U_bal = (1, 1, 1) (A=2, F=1): E[dU] = 1*0.15 - 2*0.10 = -0.05 < 0 (rejected!)
    #    - Under precision weights (1, 4, 1) (A=2, F=4): E[dU] = 4*0.15 - 2*0.10 = +0.40 > 0 (accepted!)
    rate_policy = GlobalWaveJoint(
        options=(Option("low"), Option("mid"), Option("high")),
        valuer=PairedEscalationVOI(
            profiles={
                "low->mid": (EscalationBin(0.0, 1.0, p_fn_to_tp=0.25, p_fp_to_tn=0.10),),
                "mid->high": (EscalationBin(0.0, 1.0, p_fp_to_tn=0.15, p_tp_to_fn=0.10),),
            },
            fallback_valuer=PointwiseVOI({"low": (0.90, 0.10), "mid": (0.91, 0.09), "high": (0.92, 0.08)}),
        ),
        upgrade_order=("low", "mid", "high"),
    )
    s0_cheaper_low = [
        {"candidate_id": "x", "tier": "low", "prompt_tokens": 1, "prob_true": 0.30},
        {"candidate_id": "x", "tier": "mid", "prompt_tokens": 3, "prob_true": 0.70},
        {"candidate_id": "x", "tier": "high", "prompt_tokens": 5, "prob_true": 0.25},
    ]
    bundle2, _ = load_custom_bundle(
        [{"candidate_id": "x", "prior": 0.65, "label": 0}],
        s0_cheaper_low,
        rates={"low": 1e6, "mid": 1e6, "high": 1e6},
    )
    out_rate_bal = run(QueryContract(budget=15.0, weights=(1.0, 1.0, 1.0)), rate_policy, bundle2)
    audit_trace(out_rate_bal, bundle2)
    assert [w.dispatched[0].tier for w in out_rate_bal.traces] == ["low", "mid"]

    out_rate_prec = run(QueryContract(budget=15.0, weights=(1.0, 4.0, 1.0)), rate_policy, bundle2)
    audit_trace(out_rate_prec, bundle2)
    assert [w.dispatched[0].tier for w in out_rate_prec.traces] == ["low", "mid", "high"]


def test_heterogeneous_token_cost_weighted_break_even_guard():
    """Cost-weighted guard alpha_C < 1 - C_L / C_H admits >50% cheap items while blocking expensive overspend."""
    # 3 short items (c_L=0.5, c_H=1.0) + 2 long items (c_L=2.5, c_H=5.0)
    # C_L = 6.5, C_H = 13.0 => C_H - C_L = 6.5 (cost break-even ratio = 50%).
    rows = [{"candidate_id": f"i{k}", "prior": 0.35, "label": int(k < 3)} for k in range(5)]
    s0 = []
    for k in range(5):
        short = k < 3
        p_low = 0.34 if k < 4 else 0.99  # 3 short + 1 long item fall inside [0.20, 0.50]
        s0.append(
            {
                "candidate_id": f"i{k}",
                "tier": "low",
                "prompt_tokens": 500 if short else 2500,
                "prob_true": p_low,
            }
        )
        s0.append(
            {
                "candidate_id": f"i{k}",
                "tier": "high",
                "prompt_tokens": 1000 if short else 5000,
                "prob_true": 0.90 if k < 3 else (0.10 if k == 3 else 0.99),
            }
        )
    bundle, _ = load_custom_bundle(rows, s0, rates={"low": 1000.0, "high": 1000.0})

    guarded = BandCascade("low", 0.20, 0.50, upgrade="high", enforce_cost_break_even=True)
    out = run(QueryContract(budget=20.0, wave_size=5), guarded, bundle)
    audit_trace(out, bundle)

    high_upgraded = [
        a.members[0] for w in out.traces for a in w.dispatched if a.tier == "high"
    ]
    # All 3 short items (60% of candidate count!) upgrade for 3.0s < 6.5s, while the 5.0s long item is blocked
    assert sorted(high_upgraded) == ["i0", "i1", "i2"]
    assert out.cost == pytest.approx(6.5 + 3.0)
    assert out.cost < 13.0

    # GlobalWaveJoint with enforce_upgrade_break_even=True enforces the exact same C_H - C_L cap
    pos_bin = EscalationBin(0.0, 1.0, p_fn_to_tp=0.40, p_fp_to_tn=0.20)
    gwj = GlobalWaveJoint(
        options=(Option("low"), Option("high")),
        valuer=PairedEscalationVOI(
            {("low", "high"): (pos_bin,)},
            fallback_valuer=PointwiseVOI({"low": (0.8, 0.2), "high": (0.98, 0.02)}),
        ),
        upgrade_order=("low", "high"),
        enforce_upgrade_break_even=True,
    )
    out_gwj = run(QueryContract(budget=20.0), gwj, bundle)
    audit_trace(out_gwj, bundle)
    assert out_gwj.cost < 13.0


def test_density_aware_group_cost_and_residual_frozen_groups():
    """DensityAwareGroupCost routes sparse buckets to S1 and dense buckets to S0, while ResidualFrozenGroups
    replays frozen groups cleanly after Wave-1 S0 has already resolved one group member."""
    rows = []
    s0 = []
    groups = []
    # Bucket 0 ("zero", feat=0.0): 16 sparse items (0 positives, two k=8 groups)
    # Bucket 1 ("1", feat>0): 16 dense items (13 positives, two k=8 groups)
    for idx in range(32):
        cid = f"c{idx:02d}"
        sparse = idx < 16
        label = 0 if sparse else int(idx < 29)
        rows.append(
            {
                "candidate_id": cid,
                "label": label,
                "bm25": 0.0 if sparse else float(idx),
            }
        )
        for tier, tok in (("tdec_0p8b", 100), ("tdec_4b", 200)):
            s0.append(
                {
                    "candidate_id": cid,
                    "tier": tier,
                    "prompt_tokens": tok,
                    "prob_true": 0.92 if label else 0.02,
                }
            )
    for g_idx in range(4):
        members = [f"c{8 * g_idx + j:02d}" for j in range(8)]
        sparse = g_idx < 2
        for tier, tok in (("tdec_0p8b", 130), ("tdec_4b", 260)):
            groups.append(
                {
                    "tier": tier,
                    "structure": "S1_group_existence",
                    "group_key": f"g_s1_{g_idx}",
                    "member_item_ids": members,
                    "requested_k": 8,
                    "bucket_id": "zero" if sparse else "1",
                    "prompt_tokens": tok,
                    "p_group_positive": 0.05 if sparse else 0.95,
                }
            )
            groups.append(
                {
                    "tier": tier,
                    "structure": "S2_count_witness",
                    "group_key": f"g_s2_{g_idx}",
                    "member_item_ids": members,
                    "requested_k": 8,
                    "bucket_id": "zero" if sparse else "1",
                    "prompt_tokens": tok + 20,
                    "choice_probs": (
                        [0.96] + [0.004] * 8 + [0.008]
                        if sparse
                        else [0.02] + [0.075] * 8 + [0.38]
                    ),
                }
            )

    bundle, _ = load_custom_bundle(
        rows,
        s0,
        groups,
        rates={"tdec_0p8b": 1_000.0, "tdec_4b": 1_000.0},
        feature_columns=("bm25",),
    )

    inner = AdaptiveWaveJoint(
        options=(
            Option("tdec_0p8b", "S0"),
            Option("tdec_0p8b", "S1", 8),
            Option("tdec_0p8b", "S2", 8),
        ),
        predictor=DensityAwareGroupCost(),
    )
    selector = OnlinePartitionSelector(
        inner=inner,
        probe_tier="tdec_0p8b",
        sample_size=8,
        candidates=(
            ("single", SinglePartition(), ()),
            ("bm25_z2", ZeroBucketPartition("bm25", 2), ("bm25",)),
        ),
        seed=5,
    )

    out_res = run(
        QueryContract(budget=10.0, wave_size=8),
        selector,
        bundle,
        assembler=ResidualFrozenGroups(min_fresh=2),
    )
    audit_trace(out_res, bundle)
    assert out_res.stop_reason == "complete"
    dispatched_kinds = [a.kind for w in out_res.traces for a in w.dispatched]
    assert "S1" in dispatched_kinds
    # 0.8B S2 (73.47% empty_open_rate) is naturally outpriced without any hardcoded tier ban
    assert "S2" not in dispatched_kinds
    # Dense bucket groups g_s1_2, g_s1_3 should NOT be dispatched because dense p_hat_b routes to S0
    dispatched_gkeys = {a.group_key for w in out_res.traces for a in w.dispatched if a.kind == "S1"}
    assert dispatched_gkeys.issubset({"g_s1_0", "g_s1_1"})

    # Contrast: standard FrozenGroups skips any group touched by Wave-1 S0 sampling
    out_frozen = run(
        QueryContract(budget=10.0, wave_size=8),
        selector,
        bundle,
        assembler=FrozenGroups(),
    )
    audit_trace(out_frozen, bundle)
    assert out_res.cost < out_frozen.cost


def test_empirical_forecast_group_prevalence_reweighting_and_floor_upgrade():
    """EmpiricalForecast(reweight_groups_by_prior=True) shifts group continuation cost with observed S0 density,
    and GlobalWaveJoint under utility_floor can select cross-tier upgrades."""
    rows = [{"candidate_id": f"c{i}", "label": 0} for i in range(4)]
    s0 = [
        {"candidate_id": f"c{i}", "tier": "low", "prompt_tokens": 100, "prob_true": 0.02}
        for i in range(4)
    ] + [
        {"candidate_id": f"c{i}", "tier": "tdec_9b", "prompt_tokens": 300, "prob_true": 0.90}
        for i in range(4)
    ]
    groups = [
        {
            "tier": "low",
            "structure": "S1_group_existence",
            "group_key": "g0",
            "member_item_ids": ["c0", "c1", "c2", "c3"],
            "requested_k": 4,
            "prompt_tokens": 120,
            "p_group_positive": 0.05,
        }
    ]
    bundle, _ = load_custom_bundle(rows, s0, groups, rates={"low": 10_000.0, "tdec_9b": 10_000.0})

    records = (
        ("tdec_9b", "S0", 1, "*", (((0.05,), (0.05,)), ((0.95,), (0.95,)))),
        ("low", "S0", 1, "*", (((0.05,), (0.05,)), ((0.95,), (0.95,)))),
        (
            "low",
            "S1",
            4,
            "*",
            (
                ((0.10,), (0.02, 0.02, 0.02, 0.02)),  # empty scenario (closed)
                ((0.90,), (0.85, 0.02, 0.02, 0.02)),  # nonempty scenario (opens all 4)
            ),
        ),
    )
    f_unweighted = EmpiricalForecast(records, prior_strength=1.0, reweight_groups_by_prior=False)
    f_reweighted = EmpiricalForecast(records, prior_strength=1.0, reweight_groups_by_prior=True)

    # After 2 negative S0 observations, prior drops well below 0.5, so reweighted S1 forecast expects fewer openings
    from system.catalog import Catalog
    from system.contracts import Decision, Plan
    from system.layer3.state import ControllerState

    cat = Catalog(bundle.actions, rates=bundle.rates)
    items = {c.candidate_id: c for c in bundle.candidates}
    st_sparse = ControllerState(
        items, {"all": tuple(items)}, assembler=ResidualFrozenGroups(min_fresh=2)
    )
    st_sparse.update(Decision("c0", 0.01, "S0", (cat.point["low", "c0"].key,)))
    st_sparse.update(Decision("c1", 0.01, "S0", (cat.point["low", "c1"].key,)))
    q = QueryContract(budget=10.0)
    opt_s1 = Option("low", "S1", 4)
    p_unw_sparse = f_unweighted.estimate_global(Plan("all/0/low/S1/4", 0.0), opt_s1, st_sparse, cat, q)
    p_rew_sparse = f_reweighted.estimate_global(Plan("all/0/low/S1/4", 0.0), opt_s1, st_sparse, cat, q)

    st_dense = ControllerState(
        items, {"all": tuple(items)}, assembler=ResidualFrozenGroups(min_fresh=2)
    )
    st_dense.update(Decision("c0", 0.95, "S0", (cat.point["low", "c0"].key,)))
    st_dense.update(Decision("c1", 0.95, "S0", (cat.point["low", "c1"].key,)))
    p_unw_dense = f_unweighted.estimate_global(Plan("all/0/low/S1/4", 0.0), opt_s1, st_dense, cat, q)
    p_rew_dense = f_reweighted.estimate_global(Plan("all/0/low/S1/4", 0.0), opt_s1, st_dense, cat, q)
    assert p_rew_sparse.cost < p_unw_sparse.cost
    assert p_rew_dense.cost > p_unw_dense.cost

    # GlobalWaveJoint under utility_floor with upgrade_order enabled
    gwj_floor = GlobalWaveJoint(
        options=(Option("low"), Option("tdec_9b")),
        forecaster=f_unweighted,
        upgrade_order=("low", "tdec_9b"),
    )
    out_floor = run(QueryContract(budget=20.0, utility_floor=-2.0), gwj_floor, bundle)
    audit_trace(out_floor, bundle)
    assert out_floor.predicted_feasible is True
    assert any("upgrade" in w.reason for w in out_floor.traces)


def test_s4_utility_boundary_convolution_tracks_contract_bayes_threshold(tmp_path):
    """UtilityBoundaryConvolution centers S4 fallback on tau* = F / (A + F) and equals StrictOrderConvolution at width=0."""
    # Pair "near_third" has StrictOrderConvolution p = 0.34 (right next to tau*=1/3 under U_bal, far from 0.5 and 0.75).
    # Pair "near_three_quarters" has StrictOrderConvolution p = 0.74 (right next to tau*=0.75 under weights=(1,3,0)).
    # Let vec_r = [1, 0, 0, 0, 0] (level 0 with prob 1), vec_l = [1-p, p, 0, 0, 0] => sum_{i>0} vec_l[i]*sum(vec_r[:i]) = p!
    # Mode of vec_l is 0 when p < 0.5, which would tie vec_r's mode 0! To avoid mode tie, place vec_r at level 1
    # ([0, 1, 0, 0, 0]) and vec_l across levels 0 (mode!) and 2: vec_l = [0.66, 0.0, 0.34, 0.0, 0.0] => mode_l=0 != mode_r=1, p=0.34!
    # And for p=0.74 without mode tie: vec_r = [0, 1, 0, 0, 0] (mode=1), vec_l = [0.26, 0.0, 0.74, 0.0, 0.0] (mode=2 != 1), p=0.74!
    vec_r = [0.0, 1.0, 0.0, 0.0, 0.0]
    vec_l_34 = [0.66, 0.0, 0.34, 0.0, 0.0]
    vec_l_74 = [0.26, 0.0, 0.74, 0.0, 0.0]

    assert StrictOrderConvolution().combine(vec_l_34, vec_r) == pytest.approx((0.34, False))
    assert UtilityBoundaryConvolution(0.0).combine(vec_l_34, vec_r) == pytest.approx((0.34, False))

    rows = [
        {"candidate_id": "p34", "entity_keys": ["L34", "R"], "label": 1},
        {"candidate_id": "p74", "entity_keys": ["L74", "R"], "label": 0},
    ]
    s0 = [
        {"candidate_id": "p34", "tier": "tdec_4b", "prompt_tokens": 100, "prob_true": 0.88},
        {"candidate_id": "p74", "tier": "tdec_4b", "prompt_tokens": 100, "prob_true": 0.12},
    ]
    entities = [
        {"tier": "tdec_4b", "entity_key": "R", "prompt_tokens": 50, "probs": vec_r},
        {"tier": "tdec_4b", "entity_key": "L34", "prompt_tokens": 50, "probs": vec_l_34},
        {"tier": "tdec_4b", "entity_key": "L74", "prompt_tokens": 50, "probs": vec_l_74},
    ]
    bundle, _ = load_custom_bundle(rows, s0, entities_df=entities, rates={"tdec_4b": 10_000.0})

    # 1. Under U_bal = (1, 1, 1), tau* = 1/3: only "p34" (|0.34 - 0.3333| <= 0.08) falls back to S0!
    out_bal = run(
        QueryContract(budget=10.0, weights=(1.0, 1.0, 1.0)),
        StaticScore("tdec_4b"),
        bundle,
        combiner=UtilityBoundaryConvolution(width=0.08),
        admissions={"S4": "1d_order"},
    )
    audit_trace(out_bal, bundle)
    s0_bal = [a.members[0] for w in out_bal.traces for a in w.dispatched if a.kind == "S0"]
    assert s0_bal == ["p34"]

    # 2. Under precision-heavy weights (1, 3, 0), tau* = 3/4 = 0.75: only "p74" (|0.74 - 0.75| <= 0.08) falls back to S0!
    out_prec = run(
        QueryContract(budget=10.0, weights=(1.0, 3.0, 0.0)),
        StaticScore("tdec_4b"),
        bundle,
        combiner={"name": "UtilityBoundaryConvolution", "width": 0.08},
        admissions={"S4": "1d_order"},
    )
    audit_trace(out_prec, bundle)
    s0_prec = [a.members[0] for w in out_prec.traces for a in w.dispatched if a.kind == "S0"]
    assert s0_prec == ["p74"]

    path = tmp_path / "s4_tau.json"
    export_trace(out_prec, path)
    assert verify_trace(
        path,
        StaticScore("tdec_4b"),
        bundle,
        combiner={"name": "UtilityBoundaryConvolution", "width": 0.08},
        admissions={"S4": "1d_order"},
    ) == out_prec


def test_posterior_gain_per_cost_prioritizes_s2_single_witness_over_ambiguous_expansion():
    """Under tight budget, posterior_gain_per_cost verifies a 0.91 S2 single witness ahead of earlier 0.10 expanded members."""
    rows = [{"candidate_id": f"a{j}", "label": 0} for j in range(4)] + [
        {"candidate_id": f"b{j}", "label": int(j == 2)} for j in range(4)
    ]
    s0 = [
        {
            "candidate_id": r["candidate_id"],
            "tier": "tdec_4b",
            "prompt_tokens": 100,  # 1.0s each
            "prob_true": 0.95 if r["label"] else 0.03,
        }
        for r in rows
    ]
    groups = [
        {
            "tier": "tdec_4b",
            "structure": "S2_count_witness",
            "group_key": "g_ambig",
            "member_item_ids": ["a0", "a1", "a2", "a3"],
            "requested_k": 4,
            "prompt_tokens": 100,  # 1.0s
            "choice_probs": [0.60, 0.08, 0.08, 0.08, 0.08, 0.08],  # full expansion, low marginal ~0.10
        },
        {
            "tier": "tdec_4b",
            "structure": "S2_count_witness",
            "group_key": "g_witness",
            "member_item_ids": ["b0", "b1", "b2", "b3"],
            "requested_k": 4,
            "prompt_tokens": 100,  # 1.0s
            "choice_probs": [0.05, 0.01, 0.01, 0.91, 0.01, 0.01],  # single witness b2 (~0.9125)
        },
    ]
    bundle, _ = load_custom_bundle(rows, s0, groups, rates={"tdec_4b": 1_000.0})
    # Budget 0.30s pays for the 2 S2 calls (0.10s + 0.10s = 0.20s) + ONLY ONE S0 verification (0.10s)!
    contract = QueryContract(budget=0.30, wave_size=2)

    out_ins = run(
        contract,
        StaticGroups("tdec_4b", "S2", 4),
        bundle,
        reservation_mode="best_effort",
        verification_order="insertion",
    )
    audit_trace(out_ins, bundle)
    assert out_ins.returned == ()

    out_post = run(
        contract,
        StaticGroups("tdec_4b", "S2", 4),
        bundle,
        reservation_mode="best_effort",
        verification_order="posterior_gain_per_cost",
    )
    audit_trace(out_post, bundle)
    assert out_post.returned == ("b2",)
    assert out_post.cost == pytest.approx(0.30)


def test_density_aware_group_cost_dynamic_mid_run_switch_to_s0():
    """When an initially low-prior bucket experiences unexpected group openings, Layer 3 switches back to S0."""
    rows = [{"candidate_id": f"c{i:02d}", "prior": 0.02, "label": 1} for i in range(16)]
    s0 = [
        {"candidate_id": f"c{i:02d}", "tier": "tdec_4b", "prompt_tokens": 100, "prob_true": 0.90}
        for i in range(16)
    ]
    groups = [
        {
            "tier": "tdec_4b",
            "structure": "S1_group_existence",
            "group_key": f"g{g}",
            "member_item_ids": [f"c{4 * g + j:02d}" for j in range(4)],
            "requested_k": 4,
            "prompt_tokens": 130,
            "p_group_positive": 0.96,  # opens!
        }
        for g in range(4)
    ]
    bundle, _ = load_custom_bundle(rows, s0, groups, rates={"tdec_4b": 1_000.0})
    policy = AdaptiveWaveJoint(
        options=(Option("tdec_4b", "S0"), Option("tdec_4b", "S1", 4)),
        predictor=DensityAwareGroupCost(prior_groups=0.5),
        exit_ratio=1.0,
    )
    out = run(QueryContract(budget=10.0, wave_size=1), policy, bundle)
    audit_trace(out, bundle)
    s1_dispatched = [a.group_key for w in out.traces for a in w.dispatched if a.kind == "S1"]
    # Wave 0 tries g0 because prior=0.02 looks sparse; g0 opens (cost 0.13 + 0.40 = 0.53 > 0.40),
    # so subsequent groups g1..g3 are circuit-broken and resolved directly via S0!
    assert s1_dispatched == ["g0"]
    assert out.stop_reason == "complete"

