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
from system.layer3.online import (
    CrossPartitionPolicy,
    OnlineCalibrationPolicy,
    OnlinePartitionSelector,
)
from system.layer3.policies import (
    AdaptiveWaveJoint,
    GlobalWaveJoint,
    Option,
    StaticGroups,
    StaticScore,
)
from system.layer3.valuation import (
    EscalationBin,
    FirstTouchVOI,
    PairedEscalationVOI,
    PointwiseVOI,
    fit_paired_escalation_profile,
)
from system.layer3.voi import (
    COLD_START_GROUP_RISK_STATS,
    MAIN1_POOLED_GROUP_RISK_STATS,
    DensityAwareGroupCost,
    GroupRiskStats,
)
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
    # Wave 0 settles sample encoding (16/80 * 0.15 = 0.03s); Wave 1 settles remaining 0.12s full fee
    assert out.traces[0].reason == "partition probe:tdec_0p8b"
    assert out.traces[0].auxiliary_charges == (
        ("feature_sample:bge_m3_cos:w0", pytest.approx(0.03)),
    )
    assert len(out.traces[0].dispatched) == 16
    assert out.traces[1].auxiliary_charges == (("feature:bge_m3_cos", pytest.approx(0.12)),)

    comp_map = dict(out.components)
    sel_doc = json.loads(comp_map["partition_selection"])
    assert sel_doc["chosen_name"] == "bge_q4"
    assert sel_doc["sample_feature_fee"] == pytest.approx(0.03)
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
        fallback_valuer=PointwiseVOI(
            {"low": (0.85, 0.15), "mid": (0.92, 0.08), "high": (0.93, 0.07)}
        ),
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
            fallback_valuer=PointwiseVOI(
                {"low": (0.90, 0.10), "mid": (0.91, 0.09), "high": (0.92, 0.08)}
            ),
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

    high_upgraded = [a.members[0] for w in out.traces for a in w.dispatched if a.tier == "high"]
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
                        [0.96] + [0.004] * 8 + [0.008] if sparse else [0.02] + [0.075] * 8 + [0.38]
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
    p_unw_sparse = f_unweighted.estimate_global(
        Plan("all/0/low/S1/4", 0.0), opt_s1, st_sparse, cat, q
    )
    p_rew_sparse = f_reweighted.estimate_global(
        Plan("all/0/low/S1/4", 0.0), opt_s1, st_sparse, cat, q
    )

    st_dense = ControllerState(
        items, {"all": tuple(items)}, assembler=ResidualFrozenGroups(min_fresh=2)
    )
    st_dense.update(Decision("c0", 0.95, "S0", (cat.point["low", "c0"].key,)))
    st_dense.update(Decision("c1", 0.95, "S0", (cat.point["low", "c1"].key,)))
    p_unw_dense = f_unweighted.estimate_global(
        Plan("all/0/low/S1/4", 0.0), opt_s1, st_dense, cat, q
    )
    p_rew_dense = f_reweighted.estimate_global(
        Plan("all/0/low/S1/4", 0.0), opt_s1, st_dense, cat, q
    )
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
    assert (
        verify_trace(
            path,
            StaticScore("tdec_4b"),
            bundle,
            combiner={"name": "UtilityBoundaryConvolution", "width": 0.08},
            admissions={"S4": "1d_order"},
        )
        == out_prec
    )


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
            "choice_probs": [
                0.60,
                0.08,
                0.08,
                0.08,
                0.08,
                0.08,
            ],  # full expansion, low marginal ~0.10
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


def test_codex_p0_1_unsampled_paid_feature_mutation_invariance():
    """Mutating unpaid BGE-M3 values on unsampled candidates cannot alter online partition selection or fee decision."""
    from system.layer3.online import _rank_bytes

    all_ids = [f"c{idx:02d}" for idx in range(80)]
    sampled_16 = set(
        sorted(all_ids, key=lambda cid: _rank_bytes("part_select_probe", 17, cid))[:16]
    )

    def build_case(scramble_unsampled: bool):
        rows, s0 = [], []
        for idx in range(80):
            cid = f"c{idx:02d}"
            is_dense = idx >= 60
            label = int(is_dense)
            true_bge = 0.85 + 0.005 * (idx - 60) if is_dense else 0.05 + 0.003 * idx
            if scramble_unsampled and cid not in sampled_16:
                # Completely invert unsampled BGE scores: if selector peeked, net saving would flip negative!
                bge_val = 0.01 if is_dense else 0.99
            else:
                bge_val = true_bge
            rows.append({"candidate_id": cid, "label": label, "bge_m3_cos": bge_val})
            s0.append(
                {
                    "candidate_id": cid,
                    "tier": "tdec_0p8b",
                    "prompt_tokens": 100,
                    "prob_true": 0.92 if label else 0.03,
                }
            )
        return load_custom_bundle(
            rows,
            s0,
            rates={"tdec_0p8b": 1_000.0},
            feature_columns=("bge_m3_cos",),
            feature_costs={"bge_m3_cos": 0.15},
        )[0]

    policy = OnlinePartitionSelector(
        inner=CrossPartitionPolicy("tdec_0p8b", feature="bge_m3_cos", seed=17),
        probe_tier="tdec_0p8b",
        sample_size=16,
        candidates=(
            ("single", SinglePartition(), ()),
            ("bge_q4", QuantilePartition("bge_m3_cos", 4), ("bge_m3_cos",)),
        ),
        min_net_gain=0.05,
        seed=17,
    )
    q = QueryContract(budget=6.0, limit=12, wave_size=16)

    out_a = run(q, policy, build_case(False))
    out_b = run(q, policy, build_case(True))
    audit_trace(out_a, build_case(False))
    audit_trace(out_b, build_case(True))

    sel_a = json.loads(dict(out_a.components)["partition_selection"])
    sel_b = json.loads(dict(out_b.components)["partition_selection"])
    # Selection decision, predicted net saving, and settled feature charges are 100% identical!
    assert sel_a["chosen_name"] == sel_b["chosen_name"] == "bge_q4"
    assert sel_a["expected_net_saving"] == pytest.approx(sel_b["expected_net_saving"], abs=1e-12)
    assert sel_a["feature_fee"] == sel_b["feature_fee"] == pytest.approx(0.15)


def test_codex_p0_2_cold_start_default_and_conditional_s2_denominators():
    """DensityAwareGroupCost defaults to label-free cold-start priors and separates empty vs nonempty single-witness rates."""
    pred = DensityAwareGroupCost()
    for (kind, tier), st in COLD_START_GROUP_RISK_STATS.items():
        assert pred.risk_stats[f"{kind}:{tier}"] == st

    # Build a synthetic 4-item S2 group: verify conditional empty vs nonempty single-witness formulas
    rows = [{"candidate_id": f"x{i}", "prior": 0.0001} for i in range(4)]
    s0 = [
        {"candidate_id": f"x{i}", "tier": "t", "prompt_tokens": 100, "prob_true": 0.01}
        for i in range(4)
    ]
    groups = [
        {
            "tier": "t",
            "structure": "S2_count_witness",
            "group_key": "g0",
            "member_item_ids": ["x0", "x1", "x2", "x3"],
            "requested_k": 4,
            "prompt_tokens": 100,
            "choice_probs": [0.95, 0.01, 0.01, 0.01, 0.01, 0.01],
        }
    ]
    bundle, _ = load_custom_bundle(rows, s0, groups, rates={"t": 1_000.0})
    from system.catalog import Catalog
    from system.layer3.state import ControllerState

    cat = Catalog(bundle.actions, rates=bundle.rates)
    items = {c.candidate_id: c for c in bundle.candidates}
    st_empty = ControllerState(items, {"all": tuple(items)})
    g_act = cat.groups["t", "S2", 4][0]

    custom_pred = DensityAwareGroupCost(
        risk_stats={
            ("S2", "t"): GroupRiskStats(
                empty_open_rate=0.50,
                nonempty_close_rate=0.05,
                nonempty_single_rate=0.80,
                empty_single_rate=0.10,
            )
        }
    )
    # Near-zero prevalence => q_empty ~ 1.0 => fallback fraction ~ 0.10*(1/4) + 0.40*1.0 = 0.425
    assert custom_pred.fallback_rate_for(g_act, st_empty, cat) == pytest.approx(0.425, abs=1e-3)

    # Near-certain positive prevalence => q_nonempty ~ 1.0 => fallback fraction ~ 0.80*(1/4) + 0.20*1.0 = 0.400
    st_empty.memory["partition_posteriors"] = {"all": 0.99}
    assert custom_pred.fallback_rate_for(g_act, st_empty, cat) == pytest.approx(0.400, abs=1e-3)


def test_codex_p0_3_sub_scan_exhaustive_budgeted_utility_vs_cost_saving():
    """On S0-only exhaustive queries with sub-table budget B < C_full, budgeted_utility selects dense-concentrating
    partitions and multiplies discovered positives, whereas cost_saving sees zero full-table cost delta."""
    rows, s0 = [], []
    # 400 candidates, 10% prevalence (40 positives all concentrated in idx >= 320 where bge_m3_cos >= 0.85)
    for idx in range(400):
        cid = f"c{idx:03d}"
        in_top = idx >= 320
        label = int(in_top and (idx % 2 == 0))  # 40 positives in top 80 items (50% dense bucket!)
        rows.append(
            {
                "candidate_id": cid,
                "label": label,
                "bge_m3_cos": 0.85 + 0.001 * (idx - 320) if in_top else 0.05 + 0.001 * idx,
            }
        )
        s0.append(
            {
                "candidate_id": cid,
                "tier": "tdec_0p8b",
                "prompt_tokens": 100,  # 0.10s each => full table costs 40.0s
                "prob_true": 0.94 if label else 0.02,
            }
        )
    bundle, _ = load_custom_bundle(
        rows,
        s0,
        rates={"tdec_0p8b": 1_000.0},
        feature_columns=("bge_m3_cos",),
        feature_costs={"bge_m3_cos": 0.20},
    )
    # Sub-scan exhaustive contract: limit=None, budget=8.0s (20% of full 40.0s table, matching Codex §3.3!)
    contract = QueryContract(budget=8.0, limit=None, wave_size=20)
    cands = (
        ("single", SinglePartition(), ()),
        ("bge_q4", QuantilePartition("bge_m3_cos", 4), ("bge_m3_cos",)),
    )

    pol_cost = OnlinePartitionSelector(
        inner=CrossPartitionPolicy("tdec_0p8b", mode="global_shift", seed=9),
        probe_tier="tdec_0p8b",
        sample_size=20,
        candidates=cands,
        selection_objective="cost_saving",
        allow_group_pruning=False,
        min_net_gain=0.05,
        seed=9,
    )
    pol_util = OnlinePartitionSelector(
        inner=CrossPartitionPolicy("tdec_0p8b", mode="global_shift", seed=9),
        probe_tier="tdec_0p8b",
        sample_size=20,
        candidates=cands,
        selection_objective="budgeted_utility",
        allow_group_pruning=False,
        min_net_gain=0.05,
        seed=9,
    )

    out_cost = run(contract, pol_cost, bundle)
    out_util = run(contract, pol_util, bundle)
    audit_trace(out_cost, bundle)
    audit_trace(out_util, bundle)

    sel_cost = json.loads(dict(out_cost.components)["partition_selection"])
    sel_util = json.loads(dict(out_util.components)["partition_selection"])
    assert sel_cost["chosen_name"] == "single"
    assert sel_util["chosen_name"] == "bge_q4"
    assert len(out_util.returned) > 2 * len(out_cost.returned)


def test_first_touch_voi_batched_waves_and_probe_only_calibration():
    """FirstTouchVOI + GlobalWaveJoint(max_actions_per_wave=4) handles None candidate priors across S0/S1,
    and OnlineCalibrationPolicy(apply_calibration=False) isolates paid_probe_only from Platt update."""
    rows = [{"candidate_id": f"c{i:02d}", "label": int(i >= 6)} for i in range(8)]
    s0 = []
    for i in range(8):
        pos = i >= 6
        s0.append(
            {
                "candidate_id": f"c{i:02d}",
                "tier": "tdec_0p8b",
                "prompt_tokens": 100,
                # Deliberately miscalibrated upward (0.60 on negatives!) so Platt update changes admission
                "prob_true": 0.92 if pos else 0.60,
            }
        )
        s0.append(
            {
                "candidate_id": f"c{i:02d}",
                "tier": "tdec_9b",
                "prompt_tokens": 200,
                "prob_true": 0.96 if pos else 0.02,
            }
        )
    groups = [
        {
            "tier": "tdec_0p8b",
            "structure": "S1_group_existence",
            "group_key": "g0",
            "member_item_ids": ["c00", "c01", "c02", "c03"],
            "requested_k": 4,
            "prompt_tokens": 120,
            "p_group_positive": 0.05,
        }
    ]
    bundle, _ = load_custom_bundle(
        rows, s0, groups, rates={"tdec_0p8b": 1_000.0, "tdec_9b": 1_000.0}
    )

    # 1. Batched GlobalWaveJoint with FirstTouchVOI + PairedEscalationVOI on Candidate.prior == None
    valuer = PairedEscalationVOI(
        profiles={"tdec_0p8b->tdec_9b": (EscalationBin(0.0, 1.0, p_fp_to_tn=0.35),)},
        fallback_valuer=FirstTouchVOI({"tdec_0p8b": (0.90, 0.25), "tdec_9b": (0.98, 0.02)}),
    )
    gwj = GlobalWaveJoint(
        options=(Option("tdec_0p8b", "S0"), Option("tdec_0p8b", "S1", 4), Option("tdec_9b", "S0")),
        valuer=valuer,
        upgrade_order=("tdec_0p8b", "tdec_9b"),
        max_actions_per_wave=4,
    )
    out_gwj = run(QueryContract(budget=5.0, wave_size=4), gwj, bundle)
    audit_trace(out_gwj, bundle)
    assert out_gwj.stop_reason != "unknown utility"
    assert any(len(w.dispatched) > 1 for w in out_gwj.traces)

    # 2. paid_probe_only vs paid_ipw_platt
    from system.layer3.policies import StaticS0

    probe_only = OnlineCalibrationPolicy(
        inner=StaticS0("tdec_0p8b"),
        target_tier="tdec_0p8b",
        reference_tier="tdec_9b",
        sample_size=4,
        max_budget_fraction=0.60,
        apply_calibration=False,
        seed=3,
    )
    ipw_platt = OnlineCalibrationPolicy(
        inner=StaticS0("tdec_0p8b"),
        target_tier="tdec_0p8b",
        reference_tier="tdec_9b",
        sample_size=4,
        max_budget_fraction=0.60,
        apply_calibration=True,
        seed=3,
    )
    out_po = run(QueryContract(budget=3.0, wave_size=4), probe_only, bundle)
    out_ipw = run(QueryContract(budget=3.0, wave_size=4), ipw_platt, bundle)
    audit_trace(out_po, bundle)
    audit_trace(out_ipw, bundle)
    rec_po = json.loads(dict(out_po.components)["calibration_records"])[0]
    rec_ipw = json.loads(dict(out_ipw.components)["calibration_records"])[0]
    assert rec_po["status"] == "probe_only"
    assert rec_ipw["status"] == "fitted"
    assert rec_po["probe_cost"] == pytest.approx(rec_ipw["probe_cost"])
    # probe_only leaves unprobed 0.60 false positives admitted; ipw_platt shifts Platt downward and rejects them!
    assert len(out_ipw.returned) < len(out_po.returned)


def test_multi_wave_sample_feature_materialization_and_scope_audit():
    """sample_size=64 across two wave_size=32 waves uses unique :w0/:w1 keys and exact scope billing audit."""
    rows, s0 = [], []
    for idx in range(160):
        cid = f"c{idx:03d}"
        is_dense = idx >= 120
        label = int(is_dense)
        rows.append(
            {
                "candidate_id": cid,
                "label": label,
                "bge_m3_cos": 0.88 + 0.002 * (idx - 120) if is_dense else 0.04 + 0.002 * idx,
            }
        )
        s0.append(
            {
                "candidate_id": cid,
                "tier": "tdec_0p8b",
                "prompt_tokens": 100,  # 0.10s each => full table 16.0s
                "prob_true": 0.93 if label else 0.02,
            }
        )
    bundle, _ = load_custom_bundle(
        rows,
        s0,
        rates={"tdec_0p8b": 1_000.0},
        feature_columns=("bge_m3_cos",),
        feature_costs={"bge_m3_cos": 0.40},
    )
    policy = OnlinePartitionSelector(
        inner=CrossPartitionPolicy("tdec_0p8b", mode="global_shift", seed=21),
        probe_tier="tdec_0p8b",
        sample_size=64,
        candidates=(
            ("single", SinglePartition(), ()),
            ("bge_q4", QuantilePartition("bge_m3_cos", 4), ("bge_m3_cos",)),
        ),
        min_net_gain=0.05,
        seed=21,
    )
    out = run(QueryContract(budget=9.6, wave_size=32), policy, bundle)
    rep = audit_trace(out, bundle)
    assert out.traces[0].auxiliary_charges == (
        ("feature_sample:bge_m3_cos:w0", pytest.approx(0.08)),
    )
    assert out.traces[1].auxiliary_charges == (
        ("feature_sample:bge_m3_cos:w1", pytest.approx(0.08)),
    )
    assert out.traces[2].auxiliary_charges == (("feature:bge_m3_cos", pytest.approx(0.24)),)
    assert len(out.traces[0].feature_reveals[0][1]) == 32
    assert len(out.traces[1].feature_reveals[0][1]) == 32
    assert len(out.traces[2].feature_reveals[0][1]) == 96
    assert rep.auxiliary_charges_count == 3

    # Tampering unlocked candidate scope without adjusting sample fee must fail audit_trace
    bad_doc = json.loads(json.dumps(asdict(out)))
    bad_doc["traces"][0]["feature_reveals"][0][1] = bad_doc["traces"][0]["feature_reveals"][0][1][
        :16
    ]
    with pytest.raises(ValueError, match="feature_sample charge"):
        audit_trace(bad_doc, bundle)


def test_irrevocable_feature_unlock_and_rule_view_visibility_isolation():
    """Unlocked paid features cannot be refunded on empty post-selection proposals, upfront exact-fee runs
    settle auxiliary-only waves, and rule_view never sees unpaid features at zero budget."""
    from system.contracts import Decision, Proposal
    from system.layer3.policies import StaticS0

    rows, s0 = [], []
    for idx in range(80):
        cid = f"c{idx:02d}"
        is_dense = idx >= 60
        rows.append(
            {
                "candidate_id": cid,
                "label": int(is_dense),
                "bge_m3_cos": 0.90 if is_dense else 0.05,
            }
        )
        s0.append(
            {
                "candidate_id": cid,
                "tier": "tdec_0p8b",
                "prompt_tokens": 100,  # 0.10s each
                "prob_true": 0.95 if is_dense else 0.02,
            }
        )
    bundle, _ = load_custom_bundle(
        rows,
        s0,
        rates={"tdec_0p8b": 1_000.0},
        feature_columns=("bge_m3_cos",),
        feature_costs={"bge_m3_cos": 0.15},
    )

    # 1. Counterexample 1: inner policy observes 80 unlocked BGE items then stops with empty actions;
    #    full 0.15s (0.03s sample + 0.12s remaining) MUST be settled without refund.
    seen_counts: list[int] = []

    class InspectAndStopPolicy:
        tier = "tdec_0p8b"

        def propose_wave(self, state, catalog, contract):
            seen_counts.append(
                sum(1 for c in state.candidates.values() if "bge_m3_cos" in dict(c.features))
            )
            return Proposal((), reason="budget exhausted")

    pol_inspect = OnlinePartitionSelector(
        inner=InspectAndStopPolicy(),
        probe_tier="tdec_0p8b",
        sample_size=16,
        candidates=(
            ("single", SinglePartition(), ()),
            ("bge_q4", QuantilePartition("bge_m3_cos", 4), ("bge_m3_cos",)),
        ),
        min_net_gain=0.05,
        seed=17,
    )
    # 16 * 0.10s probe = 1.60s + 0.15s BGE = 1.75s + extra room so BGE is selected
    out_irrev = run(QueryContract(budget=4.0, limit=12, wave_size=16), pol_inspect, bundle)
    rep_irrev = audit_trace(out_irrev, bundle)
    assert seen_counts == [80]
    assert out_irrev.traces[-1].dispatched == ()
    assert out_irrev.traces[-1].auxiliary_charges == (("feature:bge_m3_cos", pytest.approx(0.12)),)
    assert out_irrev.cost == pytest.approx(1.60 + 0.03 + 0.12)
    assert rep_irrev.dispatched_calls == 16 and rep_irrev.auxiliary_charges_count == 2

    # 2. Counterexample 2: always_bge_upfront with budget == c_bge (0.15s) settles 0.15s (not 0.0s!)
    out_upfront = run(
        QueryContract(budget=0.15, wave_size=16),
        StaticS0("tdec_0p8b"),
        bundle,
        partitioner=QuantilePartition("bge_m3_cos", 4),
    )
    rep_up = audit_trace(out_upfront, bundle)
    assert out_upfront.cost == pytest.approx(0.15)
    assert len(out_upfront.traces) == 1
    assert out_upfront.traces[0].dispatched == ()
    assert out_upfront.traces[0].auxiliary_charges == (("feature:bge_m3_cos", pytest.approx(0.15)),)
    assert rep_up.dispatched_calls == 0 and rep_up.auxiliary_charges_count == 1

    # 3. Counterexample 3: rule_view cannot read unpaid bge_m3_cos at zero budget
    class BgePeekingRule:
        def provide(self, candidate, query, catalog):
            val = dict(candidate.features).get("bge_m3_cos")
            if val is not None and val > 0.5:
                return Decision(candidate.candidate_id, 1.0, "rule", ("rule:bge_peek",))
            return None

    out_rule = run(
        QueryContract(budget=0.0, wave_size=16),
        StaticS0("tdec_0p8b"),
        bundle,
        rule_view=BgePeekingRule(),
    )
    audit_trace(out_rule, bundle)
    assert out_rule.returned == ()
    assert out_rule.cost == 0.0


def test_first_touch_voi_limit_k_joint_upper_bound_and_strict_s4_step():
    """FirstTouchVOI respects exact Top-K Poisson-binomial bounds (never exceeding K*A) and strict 0-gain uncompleted S4."""
    from itertools import product

    from system.catalog import Catalog
    from system.layer3.state import ControllerState

    rows = [
        {"candidate_id": f"c{i}", "prior": 0.99, "entity_keys": [f"L{i}", "R0"]} for i in range(4)
    ]
    s0 = [
        {"candidate_id": f"c{i}", "tier": "tdec_4b", "prompt_tokens": 100, "prob_true": 0.99}
        for i in range(4)
    ]
    groups = [
        {
            "tier": "tdec_4b",
            "structure": "S1_group_existence",
            "group_key": "g4",
            "member_item_ids": ["c0", "c1", "c2", "c3"],
            "requested_k": 4,
            "prompt_tokens": 120,
            "p_group_positive": 0.99,
        }
    ]
    entities = [
        {
            "tier": "tdec_4b",
            "entity_key": "R0",
            "prompt_tokens": 50,
            "probs": [0.1, 0.0, 0.0, 0.0, 0.9],
        }
    ] + [
        {
            "tier": "tdec_4b",
            "entity_key": f"L{i}",
            "prompt_tokens": 50,
            "probs": [0.1, 0.0, 0.0, 0.0, 0.9],
        }
        for i in range(4)
    ]
    bundle, _ = load_custom_bundle(
        rows, s0, groups, entities_df=entities, rates={"tdec_4b": 1_000.0}
    )
    cat = Catalog(bundle.actions, rates=bundle.rates)
    items = {c.candidate_id: c for c in bundle.candidates}
    st = ControllerState(items, {"all": tuple(items)})
    s1_act = cat.groups["tdec_4b", "S1", 4][0]

    # 1. Codex counterexample: LIMIT 1, A = 2, 4 items at p = 0.99, Cold-start S1 (keep_pos = 0.85)
    valuer_cs = FirstTouchVOI()
    gain_cs, _ = valuer_cs.estimate_step(
        s1_act, st, cat, QueryContract(limit=1, weights=(1.0, 1.0, 1.0))
    )
    expected_exact_k1 = 2.0 * (1.0 - (0.01**4))
    assert gain_cs == pytest.approx(0.85 * expected_exact_k1, rel=1e-12)
    assert gain_cs <= 2.0

    # Perfect-opening risk stats (nonempty_close_rate = 0 => keep_pos = 1.0) hits exact 2*(1 - 0.01^4) <= 2.0
    valuer_perf = FirstTouchVOI(
        cost_predictor=DensityAwareGroupCost({("S1", "tdec_4b"): GroupRiskStats(0.0, 0.0)})
    )
    gain_perf, _ = valuer_perf.estimate_step(
        s1_act, st, cat, QueryContract(limit=1, weights=(1.0, 1.0, 1.0))
    )
    assert gain_perf == pytest.approx(expected_exact_k1, rel=1e-12)
    assert gain_perf <= 2.0

    # 2. Brute-force check over all 2^4 realizations at LIMIT 2 with an existing incumbent and noisy (tpr, fpr)
    from system.contracts import Candidate, Decision

    inc_items = dict(items)
    inc_items["inc0"] = Candidate("inc0", prior=0.8)
    ps = {"c0": 0.90, "c1": 0.70, "c2": 0.55, "c3": 0.40}
    for k_id, pv in ps.items():
        inc_items[k_id] = Candidate(k_id, prior=pv, entities=items[k_id].entities)
    st2 = ControllerState(inc_items, {"all": tuple(inc_items)})
    st2.update(Decision("inc0", 0.75, "S0", ("inc_act",)))  # gain(0.75) = 2*0.75 - 0.25 = 1.25
    q2 = QueryContract(limit=2, weights=(1.0, 1.0, 1.0))
    noisy_v = FirstTouchVOI(
        signal_rates={"tdec_4b": (0.90, 0.15)},
        cost_predictor=DensityAwareGroupCost({("S1", "tdec_4b"): GroupRiskStats(0.0, 0.0)}),
    )
    dp_gain, _ = noisy_v.estimate_step(s1_act, st2, cat, q2)

    brute = 0.0
    branches = [noisy_v._branch_gains(ps[f"c{i}"], "tdec_4b", q2) for i in range(4)]
    for bits in product((0, 1), repeat=4):
        prob = 1.0
        cand_gains = [1.25]
        for bit, (q_hi, g_hi, g_lo) in zip(bits, branches, strict=True):
            prob *= q_hi if bit else (1.0 - q_hi)
            cand_gains.append(g_hi if bit else g_lo)
        top2 = sum(sorted(cand_gains, reverse=True)[:2])
        brute += prob * (top2 - 1.25)
    assert dp_gain == pytest.approx(brute, abs=1e-12)

    # 3. Uncompleted S4 atom has strict 0.0 one-step VOI by default; once R0 is paid, L0 completes c0
    r0_act = cat.entities["tdec_4b", "R0"]
    l0_act = cat.entities["tdec_4b", "L0"]
    g_uncompleted, _ = valuer_cs.estimate_step(r0_act, st, cat, QueryContract(limit=1))
    assert g_uncompleted == 0.0
    cat.record(next(o for o in bundle.observations if o.key == r0_act.key))
    g_completed, _ = valuer_cs.estimate_step(l0_act, st, cat, QueryContract(limit=1))
    assert 0.0 < g_completed <= 2.0


def test_online_calibration_not_started_funnel_record():
    """When budget cannot afford >= 2 calibration pairs, OnlineCalibrationPolicy emits a not_started CalibrationRecord."""
    from system.layer3.policies import StaticS0

    rows = [{"candidate_id": f"c{i}", "label": i % 2} for i in range(6)]
    s0 = [
        {"candidate_id": f"c{i}", "tier": t, "prompt_tokens": 1_000, "prob_true": 0.5}
        for i in range(6)
        for t in ("tdec_0p8b", "tdec_9b")
    ]
    bundle, _ = load_custom_bundle(rows, s0, rates={"tdec_0p8b": 1_000.0, "tdec_9b": 500.0})
    # Pair cost = 1.0s + 2.0s = 3.0s; budget = 4.0s => 0.20 * 4.0 = 0.80s < 3.0s => planned_size = 0 (< 2)
    pol = OnlineCalibrationPolicy(
        inner=StaticS0("tdec_0p8b"),
        target_tier="tdec_0p8b",
        reference_tier="tdec_9b",
        sample_size=16,
        max_budget_fraction=0.20,
        seed=5,
    )
    out = run(QueryContract(budget=4.0, wave_size=4), pol, bundle)
    audit_trace(out, bundle)
    raw_recs = dict(out.components).get("calibration_records")
    assert raw_recs is not None
    (rec,) = json.loads(raw_recs)
    assert rec["status"] == "not_started"
    assert rec["requested_size"] == 16
    assert rec["planned_ids"] == []
    assert rec["paid_target_count"] == 0
    assert rec["paid_reference_count"] == 0
    assert rec["sample_ids"] == []


def test_main1_pooled_s2_conditional_rates_match_audited_160_cells():
    """Verify MAIN1_POOLED_GROUP_RISK_STATS against the 160 audited Main2 cells whenever local artifacts exist."""
    import gzip
    from pathlib import Path

    import numpy as np
    import yaml

    audited_dir = Path("runs/main2/audited")
    cfg_path = Path("experiments/main2/development.yaml")
    if not audited_dir.exists() or not cfg_path.exists():
        pytest.skip("local runs/main2/audited not present")

    from experiments.main2.run import paths as main2_paths

    cfg2 = yaml.safe_load(cfg_path.read_text())
    t0, t1 = cfg2["s2_thresholds"]
    by_tier: dict[str, list[tuple[float, float, float, float]]] = {}
    for f in sorted(audited_dir.glob("*.jsonl.gz")):
        with gzip.open(f) as stream:
            head = json.loads(next(stream))
            tier = head["tier"]
            for raw in stream:
                c = json.loads(raw)
                kind = c["cell"]
                y = np.array(
                    [head["labels"][x] if head["labels"][x] is not None else -1 for x in c["ids"]],
                    dtype=int,
                )
                n = len(y)
                for mode, _size, _seed, _wave, _edge in main2_paths(cfg2, kind):
                    a = json.loads(next(stream))
                    if not (kind == "S2" and c["k"] and mode == "forced"):
                        continue
                    specs = c["specs"]
                    groups = [j for w in a["waves"] for j in w["calls"] if j >= n]
                    members = [specs[j][2] for j in groups]
                    obs = a["group_obs"]
                    top = np.array([np.argmax(p) for p in obs])
                    none = np.array([p[0] for p in obs], dtype=float)
                    best = np.array([max(p) for p in obs], dtype=float)
                    single = (top > 0) & (top <= np.array(list(map(len, members))))
                    closed = (top == 0) & (none > t0)
                    one = single & (none + best >= t1)
                    pos_cnt = np.array([int((y[xs] == 1).sum()) for xs in members])
                    is_empty = pos_cnt == 0
                    eo = float((~closed[is_empty]).mean()) if is_empty.any() else float("nan")
                    es = float(one[is_empty].mean()) if is_empty.any() else float("nan")
                    nc = float(closed[~is_empty].mean()) if (~is_empty).any() else float("nan")
                    ns = float(one[~is_empty].mean()) if (~is_empty).any() else float("nan")
                    by_tier.setdefault(tier, []).append((eo, nc, ns, es))

    for tier, tuples in by_tier.items():
        arr = np.array(tuples, dtype=float)
        means = np.nanmean(arr, axis=0)
        st = MAIN1_POOLED_GROUP_RISK_STATS["S2", tier]
        assert st.empty_open_rate == pytest.approx(float(means[0]), abs=1e-6)
        assert st.nonempty_close_rate == pytest.approx(float(means[1]), abs=1e-6)
        assert st.nonempty_single_rate == pytest.approx(float(means[2]), abs=1e-6)
        assert st.empty_single_rate == pytest.approx(float(means[3]), abs=1e-6)


@pytest.mark.parametrize(
    ("task_id", "bge_fee", "limit_k"),
    [
        ("semceb_Q068", 0.059, None),
        ("biodex_reaction", 0.9182, None),
        ("esci_exact", 51.09, 1104),
    ],
)
def test_real_development_snapshots_multiwave_partition_selection_smoke(
    task_id: str, bge_fee: float, limit_k: int | None
):
    """Smoke-test OnlinePartitionSelector (m0=min(64, max(16, floor(0.02N))), wave_size=32, 0.60x C_0.8B) on real snapshots."""
    from pathlib import Path

    snap = Path("runs/acquisition/development-v1")
    if not snap.exists():
        pytest.skip("local development-v1 snapshot not present")

    from eval import load_e16_e17_bundle

    bundle, _ = load_e16_e17_bundle(
        task_id,
        tiers=["tdec_0p8b"],
        snapshot=snap,
        feature_costs={"bge_m3_cos": bge_fee, "bm25": 0.0, "keyword_overlap": 0.0},
    )
    n_cands = len(bundle.candidates)
    m0 = min(64, max(16, int(0.02 * n_cands)))
    c_0p8b = sum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    contract = QueryContract(budget=0.60 * c_0p8b, limit=limit_k, wave_size=32)
    pol = OnlinePartitionSelector(
        inner=CrossPartitionPolicy("tdec_0p8b", mode="global_shift", seed=20261213),
        probe_tier="tdec_0p8b",
        sample_size=m0,
        selection_objective="budgeted_utility",
        feature_access="sample_then_full",
        allow_group_pruning=False,
        min_net_gain=0.05,
        seed=20261213,
    )
    out = run(contract, pol, bundle)
    rep = audit_trace(out, bundle)
    assert rep.actual_settled_total <= contract.budget + 1e-9
    sel = json.loads(dict(out.components)["partition_selection"])
    assert sel["observed_count"] == m0
    assert sel["chosen_name"] in {"single", "bm25_z4", "keyword_z4", "bge_q4"}


def test_same_wave_cross_tier_s4_and_s0_does_not_leave_orphaned_pending_commitment():
    """When a batched wave dispatches an S4 entity action alongside a different-tier S0 action on the same pair,
    direct S0 resolution takes precedence without leaving an orphaned S4:pending commitment."""
    from system.contracts import Proposal

    tie_vec = [0.0, 0.0, 1.0, 0.0, 0.0]  # identical level => tie => S4:pending if unresolved
    rows = [{"candidate_id": "p0", "entity_keys": ["E0", "E1"], "label": 1}]
    s0 = [
        {"candidate_id": "p0", "tier": "tdec_2b", "prompt_tokens": 100, "prob_true": 0.90},
        {"candidate_id": "p0", "tier": "tdec_4b", "prompt_tokens": 200, "prob_true": 0.92},
    ]
    entities = [
        {"tier": "tdec_4b", "entity_key": "E0", "prompt_tokens": 50, "probs": tie_vec},
        {"tier": "tdec_4b", "entity_key": "E1", "prompt_tokens": 50, "probs": tie_vec},
    ]
    bundle, _ = load_custom_bundle(
        rows, s0, entities_df=entities, rates={"tdec_2b": 1_000.0, "tdec_4b": 1_000.0}
    )

    class ScriptedCrossTierWave:
        def propose_wave(self, state, catalog, contract):
            if state.wave == 0:
                # Dispatch both 4B S4 atoms BEFORE 2B S0 in the same wave!
                return Proposal(
                    (
                        catalog.entities["tdec_4b", "E0"],
                        catalog.entities["tdec_4b", "E1"],
                        catalog.point["tdec_2b", "p0"],
                    ),
                    "cross-tier S4+S0 wave",
                )
            return Proposal((), "complete")

    out = run(
        QueryContract(budget=5.0, wave_size=4),
        ScriptedCrossTierWave(),
        bundle,
        admissions={"S4": "1d"},
    )
    rep = audit_trace(out, bundle)
    assert out.pending == ()
    assert rep.pending_count == 0
    assert out.decisions[0].source == "S0"
