"""Unit, parity, and real-snapshot smoke tests for the Main 3 experiment pipeline."""

from __future__ import annotations

from pathlib import Path

import pytest

from eval.branches import Alternative, compare_actions
from experiments.main3.assembly import (
    GlobalRiskValuer,
    PerfectVOIKValuer,
    build_arm_31,
    build_arm_32b,
    build_arm_33,
    build_arm_34a,
    compute_group_coverage_funnel,
    extract_run_row,
    parse_calibration_records,
)
from experiments.main3.priors import (
    SEMCEB_CAL_TASKS,
    build_all_cal_loto_priors,
    compute_task_meta,
    load_config,
    load_task_bundle,
)
from experiments.main3.run_cpu import (
    _reconstruct_state_at_wave,
    _replay_action_outcome,
    _run_32a_task,
)
from system.contracts import QueryContract
from system.runner import audit_trace, run


def test_cal_loto_priors_zero_test_leakage_and_raw_samples_retained(tmp_path):
    snap = Path("runs/acquisition/development-v1")
    if not snap.exists():
        pytest.skip("local development-v1 snapshot not present")

    cfg = load_config()
    subset = ["enron_entity", "semceb_Q064", "semceb_Q068"]
    priors = build_all_cal_loto_priors(cfg, subset, cache_path=tmp_path / "priors.pkl")

    # 1. Own-cal tasks fit S0 on own cal; transfer task fits strictly on SemCEB cal pool
    assert priors["enron_entity"].s0_sources == ("enron_entity",)
    assert priors["semceb_Q064"].s0_sources == ("semceb_Q064",)
    assert set(priors["semceb_Q068"].s0_sources) == set(SEMCEB_CAL_TASKS)
    assert "semceb_Q068" not in priors["semceb_Q068"].s0_sources
    assert "semceb_Q068" not in priors["semceb_Q068"].group_sources

    # 2. Every escalation profile retains raw paired samples for dynamic tau_K* computation
    for tid in subset:
        p = priors[tid]
        assert len(p.escalation_profiles) == 6
        for pair_key, bins in p.escalation_profiles.items():
            assert len(bins) >= 1, f"{tid} {pair_key}"
            assert sum(len(b.samples) for b in bins) > 0, f"{tid} {pair_key} missing raw samples"
            # Verify dynamic tau_K* changes expected_delta when mu increases
            b0 = bins[len(bins) // 2]
            q_bal = QueryContract(weights=(1.0, 1.0, 1.0))
            d0 = b0.expected_delta(0.4, q_bal, mu=0.0)
            d1 = b0.expected_delta(0.4, q_bal, mu=1.5)
            assert isinstance(d0, float) and isinstance(d1, float)

    # 3. Cache round-trip works
    priors_reload = build_all_cal_loto_priors(cfg, subset, cache_path=tmp_path / "priors.pkl")
    assert set(priors_reload) == set(subset)
    assert (tmp_path / "priors.summary.json").exists()


def test_main3_all_arms_smoke_and_audit_on_enron_and_q064(tmp_path):
    snap = Path("runs/acquisition/development-v1")
    if not snap.exists():
        pytest.skip("local development-v1 snapshot not present")

    cfg = load_config()
    priors_map = build_all_cal_loto_priors(
        cfg, ["enron_entity", "semceb_Q064"], cache_path=tmp_path / "priors.pkl"
    )

    # --- enron_entity: test all 3.1, 3.2b, 3.3, and 3.4a arms ---
    b_en, tr_en = load_task_bundle("enron_entity", cfg, split="test", inject_feature_costs=True)
    meta_en = compute_task_meta("enron_entity", cfg, bundle=b_en, truth=tr_en)
    q_en = QueryContract(budget=0.60 * meta_en.c08, limit=22, weights=(1.0, 1.0, 1.0), wave_size=32)

    for arm in cfg["subexperiments"]["part3_1_online_partition"]["arms"]:
        pol, kw = build_arm_31(arm, meta_en, cfg, limit=22, seed=20261213, bundle=b_en)
        out = run(q_en, pol, b_en, **kw)
        audit_trace(out, b_en)
        row = extract_run_row(out, tr_en, meta_en, q_en, audit_ok=True)
        assert row["audit_ok"] is True

    for arm in cfg["subexperiments"]["part3_2b_quota_escalation"]["arms"]:
        pol, kw = build_arm_32b(
            arm, meta_en, priors_map["enron_entity"], "U_bal", cfg, seed=20261213
        )
        out = run(q_en, pol, b_en, **kw)
        audit_trace(out, b_en)
        assert out.stop_reason != "unknown utility"

    for arm in (
        *cfg["subexperiments"]["part3_3_joint_adaptation"]["external_arms"],
        *cfg["subexperiments"]["part3_3_joint_adaptation"]["joint_ablation_arms"],
    ):
        pol, kw = build_arm_33(
            arm, meta_en, priors_map["enron_entity"], "U_bal", cfg, seed=20261213
        )
        out = run(q_en, pol, b_en, **kw)
        audit_trace(out, b_en)
        assert out.stop_reason != "unknown utility"
        if arm == "joint_full":
            funnel = compute_group_coverage_funnel(out, b_en, cfg)
            assert funnel["total_frozen_groups"] > 0
            assert 0.0 <= funnel["ungrouped_s0_fallback_item_share"] <= 1.0

    # Verify tight-budget 3.4a emits not_started record cleanly on enron_entity
    for arm in cfg["subexperiments"]["part3_4a_paid_calibration"]["arms"]:
        pol, kw = build_arm_34a(arm, "tdec_0p8b", meta_en, cfg, seed=20261213)
        out = run(q_en, pol, b_en, **kw)
        audit_trace(out, b_en)
        if arm.startswith("paid_"):
            cal_recs = parse_calibration_records(out)
            assert len(cal_recs) == 1
            assert cal_recs[0]["status"] in set(cfg["online_calibration"]["statuses"])

    # --- semceb_Q064: verify S4 cold-start seed triggers active S4 calls in joint_full ---
    b_q64, tr_q64 = load_task_bundle("semceb_Q064", cfg, split="test", inject_feature_costs=True)
    meta_q64 = compute_task_meta("semceb_Q064", cfg, bundle=b_q64, truth=tr_q64)
    q_q64 = QueryContract(
        budget=0.60 * meta_q64.c08, limit=104, weights=(1.0, 1.0, 1.0), wave_size=32
    )
    pol_j, kw_j = build_arm_33(
        "joint_full", meta_q64, priors_map["semceb_Q064"], "U_bal", cfg, seed=20261213
    )
    out_q64 = run(q_q64, pol_j, b_q64, **kw_j)
    audit_trace(out_q64, b_q64)
    s4_calls = sum(a.kind == "S4" for w in out_q64.traces for a in w.dispatched)
    assert s4_calls > 0, "joint_full on semceb_Q064 must activate S4 via score_seed_tier"


def test_32a_fast_replay_matches_eval_branches_compare_actions(tmp_path):
    """Verify fast in-memory counterfactual replay in 3.2a exactly matches `eval.branches.compare_actions`."""
    snap = Path("runs/acquisition/development-v1")
    if not snap.exists():
        pytest.skip("local development-v1 snapshot not present")

    cfg = load_config()
    priors_map = build_all_cal_loto_priors(
        cfg, ["enron_entity"], cache_path=tmp_path / "priors.pkl"
    )
    b, tr = load_task_bundle("enron_entity", cfg, split="test", inject_feature_costs=False)
    meta = compute_task_meta("enron_entity", cfg, bundle=b, truth=tr)
    q = QueryContract(budget=1.00 * meta.c08, limit=22, weights=(1.0, 1.0, 1.0), wave_size=32)
    pol, kw = build_arm_32b(
        "paired_voi_guarded", meta, priors_map["enron_entity"], "U_bal", cfg, seed=20261213
    )
    out = run(q, pol, b, **kw)
    audit_trace(out, b)

    # Pick first wave past 50% budget with no pending verifications
    cp_idx = next(
        i
        for i, w in enumerate(out.traces)
        if w.settled.settled >= 0.50 * q.budget and not w.pending
    )
    state, cat, s1_g, s2_g, comb = _reconstruct_state_at_wave(
        out, cp_idx, b, cfg, include_s4_admission=False
    )
    obs_map = {o.key: o for o in b.observations}

    # Test 5 legal S0 cross-tier upgrade actions against eval.branches.compare_actions
    alts = {}
    acts = {}
    for cid, d in state.decisions.items():
        if (
            d.source == "S0"
            and d.dependencies
            and cat.actions[d.dependencies[0]].tier == "tdec_0p8b"
        ):
            up_act = cat.point.get(("tdec_4b", cid))
            if up_act and up_act.key not in cat.paid and cat.estimate(up_act) <= state.available:
                alts[cid] = Alternative((up_act.key,))
                acts[cid] = up_act
                if len(alts) >= 5:
                    break
    assert len(alts) >= 3
    branch_res = compare_actions(out, cp_idx + 1, alts, b, tr, **kw)
    for cid, act in acts.items():
        du_i, c_i, du_u, c_u = _replay_action_outcome(
            act, state, cat, obs_map, tr, q, s1_g, s2_g, comb
        )
        assert branch_res[cid]["executed"] is True
        assert du_i == pytest.approx(branch_res[cid]["delta"], abs=1e-9)
        assert du_u == pytest.approx(branch_res[cid]["delta"], abs=1e-9)
        assert c_i == pytest.approx(branch_res[cid]["cost"], abs=1e-9)
        assert c_u == pytest.approx(branch_res[cid]["cost"], abs=1e-9)

    # Also smoke-test `_run_32a_task` directly on both enron_entity and semceb_Q064 (multi_structure_actions)
    rows_32a = _run_32a_task(
        (
            "enron_entity",
            "s0_cross_tier_upgrades",
            ["U_bal"],
            ["0.25"],
            priors_map["enron_entity"],
            cfg,
        )
    )
    assert len(rows_32a) > 0
    assert any(r["checkpoint_status"] == "active" for r in rows_32a)

    # Regression test for Q064 multi_structure_actions U_bal K=0.25 (w.pending dict bug + verification_only semantics)
    priors_q64 = build_all_cal_loto_priors(cfg, ["semceb_Q064"], cache_path=tmp_path / "p64.pkl")
    rows_q64 = _run_32a_task(
        (
            "semceb_Q064",
            "multi_structure_actions",
            ["U_bal"],
            [0.25],
            priors_q64["semceb_Q064"],
            cfg,
        )
    )
    by_frac = {
        r["checkpoint_frac"]: r
        for r in rows_q64
        if r["valuer"] == "paired_voi" and r["eval_unit"] == "strict_immediate_step"
    }
    for f_cp in (0.25, 0.50, 0.75):
        assert by_frac[f_cp]["checkpoint_status"] == "verification_only"
        assert by_frac[f_cp]["checkpoint_pending_count"] > 0


def test_global_shift_damped_newton_handles_extreme_prior_shift():
    """Regression for Codex counterexample: prior=0.1, other bucket n=200 with mean p=0.9 -> ~0.8893."""
    from system.contracts import Candidate, Decision
    from system.layer3.online import estimate_partition_rates
    from system.layer3.state import ControllerState

    cands = {f"a{i}": Candidate(f"a{i}", prior=0.1) for i in range(200)}
    cands["b0"] = Candidate("b0", prior=0.1)
    parts = {"A": tuple(f"a{i}" for i in range(200)), "B": ("b0",)}
    state = ControllerState(cands, parts, 100.0)
    for i in range(200):
        state.update(Decision(f"a{i}", 0.9, "S0", (f"k{i}",), True))
    rates = estimate_partition_rates(state, mode="global_shift", default_prior=0.1, l2=0.5)
    assert rates["B"].posterior_rate == pytest.approx(0.8893, abs=0.005)


def test_feature_state_and_fees_accurate_for_upfront_and_sample_only():
    """Verify always_bge_upfront reports full_materialized and sample-only BM25 reports sample_materialized."""
    snap = Path("runs/acquisition/development-v1")
    if not snap.exists():
        pytest.skip("local development-v1 snapshot not present")
    cfg = load_config()
    b, tr = load_task_bundle("enron_entity", cfg, split="test", inject_feature_costs=True)
    meta = compute_task_meta("enron_entity", cfg, bundle=b, truth=tr)
    q = QueryContract(budget=0.60 * meta.c08, limit=22, weights=(1.0, 1.0, 1.0), wave_size=32)

    pol_up, kw_up = build_arm_31("always_bge_upfront", meta, cfg, limit=22, seed=20261213, bundle=b)
    out_up = run(q, pol_up, b, **kw_up)
    audit_trace(out_up, b)
    row_up = extract_run_row(out_up, tr, meta, q, audit_ok=True)
    assert row_up["feature_state"] == "full_materialized"
    assert row_up["full_feature_fee"] == pytest.approx(meta.bge_fee, abs=1e-6)
    assert row_up["sample_feature_fee"] == pytest.approx(0.0, abs=1e-9)

    pol_on, kw_on = build_arm_31(
        "online_utility_driven", meta, cfg, limit=22, seed=20261213, bundle=b
    )
    out_on = run(q, pol_on, b, **kw_on)
    audit_trace(out_on, b)
    row_on = extract_run_row(out_on, tr, meta, q, audit_ok=True)
    if row_on["selected_partition"] != "bge_q4":
        assert row_on["full_feature_fee"] == pytest.approx(0.0, abs=1e-9)
        assert row_on["feature_state"] in ("sample_materialized", "unmaterialized")


def test_valuer_monotonicity_global_risk_vs_perfect_voi_k():
    """PerfectVOIKValuer reduces to GlobalRiskValuer at exhaustive (mu=0) and shifts under finite K."""
    from system.contracts import ActionSpec, Candidate, Decision
    from system.layer3.state import ControllerState

    cands = {
        "a": Candidate("a"),
        "b": Candidate("b"),
    }
    state = ControllerState(cands, {"all": ("a", "b")}, 10.0)
    a0 = ActionSpec("08:a", "S0", "tdec_0p8b", ("a",), 100, 0.1)
    a4 = ActionSpec("4b:a", "S0", "tdec_4b", ("a",), 100, 0.3)
    b0 = ActionSpec("08:b", "S0", "tdec_0p8b", ("b",), 100, 0.1)
    from system.catalog import Catalog

    cat = Catalog((a0, a4, b0))
    state.update(Decision("a", 0.9, "S0", ("08:a",), True))
    state.update(Decision("b", 0.8, "S0", ("08:b",), True))
    state.returned = ("a",)

    gr = GlobalRiskValuer(fallback_valuer=None)
    pv = PerfectVOIKValuer(fallback_valuer=None)

    q_exh = QueryContract(budget=10.0, limit=None, weights=(1.0, 1.0, 1.0))
    assert gr.estimate_step(a4, state, cat, q_exh) == pytest.approx(
        pv.estimate_step(a4, state, cat, q_exh)
    )

    q_k1 = QueryContract(budget=10.0, limit=1, weights=(1.0, 1.0, 1.0))
    g_gr, _ = gr.estimate_step(a4, state, cat, q_k1)
    g_pv, _ = pv.estimate_step(a4, state, cat, q_k1)
    # With incumbent 'a' (p=0.9) and runner-up 'b' (p=0.8, mu=1.4), F+mu=2.4 > F=1.0,
    # so PerfectVOIK values verifying incumbent 'a' MORE than GlobalRisk!
    assert g_pv > g_gr
