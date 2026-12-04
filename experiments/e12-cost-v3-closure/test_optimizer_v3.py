#!/usr/bin/env python3
"""Comprehensive Behavioral Test Suite for Optimizer V3 (Phase B.8)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

E12_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(E12_DIR))

from optimizer_v3 import (
    ActiveGraphPlanExecutor,
    EntityFactorizedPlanExecutor,
    ExecutionState,
    GroupTestPlanExecutor,
    ItemWisePlanExecutor,
    NullPlanExecutor,
    OptimizerV3Config,
    ProxyProvider,
    QueryExecutionEnv,
    ReferenceProvider,
    compile_admissible_plans,
    evaluate_trial_external,
    predict_remaining_cost_ht_ridge,
    run_optimizer_v3,
)

OBJ_BAL = {"R_TP": 1.0, "L_FP": 1.0, "L_FN": 1.0}


def test_ht_weighted_ridge_unbiased() -> None:
    """Fix 1: Under 5x top-stratum oversampling on conditional pass-through (OP-14),
    unweighted Ridge severely overestimates cost, while HT-weighted Ridge stays accurate!
    """
    rng = np.random.default_rng(42)
    n = 3000
    x = rng.uniform(100.0, 500.0, size=n)
    # Top 10% items pass filter and incur cost 100 + 0.5*x; bottom 90% rejected and cost only 5.0
    is_top = np.zeros(n, dtype=bool)
    is_top[:300] = True
    true_cost = np.where(is_top, 100.0 + 0.5 * x, 5.0)

    # Average over 30 seeds to test true statistical unbiasedness!
    errs_unw, errs_ht = [], []
    for s in range(30):
        r_s = np.random.default_rng(42 + s)
        p_top = r_s.choice(np.arange(300), size=50, replace=False)
        p_bot = r_s.choice(np.arange(300, n), size=50, replace=False)
        p_idx = np.concatenate([p_top, p_bot])
        # Remaining-population HT weights (N_h - n_h) / n_h!
        w_rem = np.concatenate([np.full(50, (300.0 - 50.0) / 50.0), np.full(50, (2700.0 - 50.0) / 50.0)])
        rem_mask = np.ones(n, dtype=bool)
        rem_mask[p_idx] = False
        rem_idx = np.flatnonzero(rem_mask)

        true_rem = float(true_cost[rem_idx].sum())
        pred_unw = predict_remaining_cost_ht_ridge(true_cost[p_idx], np.ones(100), x[p_idx], x[rem_idx])
        pred_ht = predict_remaining_cost_ht_ridge(true_cost[p_idx], w_rem, x[p_idx], x[rem_idx])
        errs_unw.append((pred_unw - true_rem) / true_rem)
        errs_ht.append((pred_ht - true_rem) / true_rem)

    mean_bias_unw = float(np.mean(errs_unw))
    mean_bias_ht = abs(float(np.mean(errs_ht)))
    mape_ht = float(np.mean(np.abs(errs_ht)))
    assert mean_bias_unw > 1.5, f"Expected unweighted to be heavily biased, got {mean_bias_unw:.3f}"
    assert mean_bias_ht < 0.03 and mape_ht < 0.12, f"Expected HT unbiased, got bias={mean_bias_ht:.3f}, mape={mape_ht:.3f}"
    print(f"[PASS] test_ht_weighted_ridge_unbiased: unw_bias={mean_bias_unw:+.1%}, ht_bias={float(np.mean(errs_ht)):+.2%}, ht_mape={mape_ht:.1%}")


def test_deployable_label_isolation_and_single_billing() -> None:
    """Verify deployable mode NEVER reads y_true, bills reference calls, and deduplicates shared model calls."""
    rng = np.random.default_rng(7)
    n = 600
    y_true = (rng.random(n) < 0.20).astype(int)
    p_strong = np.clip(np.where(y_true == 1, 0.85, 0.15) + rng.normal(0, 0.08, n), 0.01, 0.99)
    p_cheap = np.clip(np.where(y_true == 1, 0.78, 0.22) + rng.normal(0, 0.12, n), 0.01, 0.99)
    c_strong = np.full(n, 3.0)
    c_cheap = np.full(n, 1.0)
    x_len = np.full(n, 300.0)

    # Deployable reference provider: oracle_y_true is strictly None!
    ref = ReferenceProvider(
        mode="local_reference_model",
        source_name="t_decision_1_9b",
        deployable=True,
        ref_probs=p_strong,
        ref_item_costs=c_strong,
        ref_model_call_prefix="model::strong",
        oracle_y_true=None,
    )
    plans = {
        "NULL_ALL_REJECT": NullPlanExecutor("NULL_ALL_REJECT", n, 0),
        "NULL_ALL_ACCEPT": NullPlanExecutor("NULL_ALL_ACCEPT", n, 1),
        "B0_Strong": ItemWisePlanExecutor(
            "B0_Strong", operator_family="B0", model_family="strong", call_prefix="model::strong",
            probs=p_strong, item_costs=c_strong, static_len=x_len,
        ),
        "B0_Cheap": ItemWisePlanExecutor(
            "B0_Cheap", operator_family="B0", model_family="cheap", call_prefix="model::cheap",
            probs=p_cheap, item_costs=c_cheap, static_len=x_len,
        ),
    }
    env = QueryExecutionEnv(
        qid="SYN_ISO", n_total=n, op_type="filter",
        clusters=[f"c{i}" for i in range(n)], right_clusters=None,
        static_len=x_len, b0_plan_name="B0_Strong", plans=plans, reference=ref,
    )
    cfg = OptimizerV3Config(n_probe_stage1=20, n_probe_max=60)
    out = run_optimizer_v3(env, budget_abs=900.0, obj=OBJ_BAL, cfg=cfg, seed=123, c_b0_ref=1800.0)

    assert out["deployable"] is True
    assert out["reference_mode"] == "local_reference_model"
    assert out["stage_costs"]["reference"] > 0.0
    # Shared call deduplication: every probed item paid model::strong ONCE (in reference), NOT twice!
    strong_keys = [k for k in out["call_keys"] if k.startswith("model::strong::")]
    assert len(strong_keys) == len(set(strong_keys))
    assert len(out["pred_final"]) == n
    ext = evaluate_trial_external(out, y_true, OBJ_BAL, budget_abs=900.0, c_b0=1800.0)
    assert ext["actual_u"] > 0.05
    print(f"[PASS] test_deployable_label_isolation_and_single_billing: plan={out['chosen_plan']}, ref_cost={out['stage_costs']['reference']:.1f}, U={ext['actual_u']:.4f}")


def test_precall_budget_reservation_and_infeasible_states() -> None:
    """Verify Round-1 pre-call budget guard prevents blowup and returns explicit INFEASIBLE_BUDGET / INFEASIBLE_RECALL."""
    n = 400
    x_len = np.full(n, 300.0)
    y_true = np.zeros(n, dtype=int)
    y_true[:40] = 1
    p_b0 = np.where(y_true == 1, 0.70, 0.25)
    p_b0[:20] = 0.15  # half of positives missed -> recall ~ 0.50!
    c_b0 = np.full(n, 10.0)  # total = 4000

    ref = ReferenceProvider(
        mode="offline_oracle_y_true", source_name="oracle", deployable=False, oracle_y_true=y_true
    )
    plans = {
        "NULL_ALL_REJECT": NullPlanExecutor("NULL_ALL_REJECT", n, 0),
        "B0_Heavy": ItemWisePlanExecutor(
            "B0_Heavy", operator_family="B0", model_family="heavy", call_prefix="model::heavy",
            probs=p_b0, item_costs=c_b0, static_len=x_len,
        ),
    }
    env = QueryExecutionEnv(
        qid="SYN_TIGHT", n_total=n, op_type="filter",
        clusters=[f"c{i}" for i in range(n)], right_clusters=None,
        static_len=x_len, b0_plan_name="B0_Heavy", plans=plans, reference=ref,
    )

    # Case 1a: Impossible budget B = 20.0 with NULL disabled -> explicit INFEASIBLE_BUDGET, 0 calls wasted!
    cfg_b = OptimizerV3Config(n_probe_stage1=20, min_probe_size=10, include_null_plans=False)
    out_b = run_optimizer_v3(env, budget_abs=20.0, obj=OBJ_BAL, cfg=cfg_b, seed=1)
    assert out_b["constraint_status"] == "INFEASIBLE_BUDGET"
    assert out_b["budget_infeasible"] is True
    assert out_b["actual_total_cost"] == 0.0

    # Case 1b: Ultra-tight budget B = 20.0 with NULL enabled -> OK_NULL_ONLY, 0 calls wasted!
    cfg_b2 = OptimizerV3Config(n_probe_stage1=20, min_probe_size=10, include_null_plans=True)
    out_b2 = run_optimizer_v3(env, budget_abs=20.0, obj=OBJ_BAL, cfg=cfg_b2, seed=1)
    assert out_b2["constraint_status"] == "OK_NULL_ONLY"
    assert out_b2["actual_total_cost"] == 0.0

    # Case 2: Impossible recall SLA (min_recall=0.999 with noisy model)
    cfg_r = OptimizerV3Config(objective_mode="min_recall", min_recall=0.999, n_probe_stage1=40, n_probe_max=40, probe_mode="uniform_seq")
    out_r = run_optimizer_v3(env, budget_abs=5000.0, obj=OBJ_BAL, cfg=cfg_r, seed=2)
    assert out_r["constraint_status"] == "INFEASIBLE_RECALL"
    assert out_r["recall_infeasible"] is True
    assert out_r["best_effort_unmet_sla"] is True
    print("[PASS] test_precall_budget_reservation_and_infeasible_states")


def test_dependency_aware_billing_group_entity_graph() -> None:
    """Verify OP-03 group full billing, OP-08 entity reuse, and OP-17 active on-demand graph execution."""
    # 1. OP-03 Group Test: 16 items -> 2 groups of 8. Group 0 closed (cost 10), Group 1 open (cost 10 + 8*2 = 26)
    st = ExecutionState()
    grp_of = np.array([0] * 8 + [1] * 8)
    grp_members = {0: list(range(8)), 1: list(range(8, 16))}
    op03 = GroupTestPlanExecutor(
        "OP03_test", model_family="dm", group_call_prefix="grp::dm", item_call_prefix="item::dm",
        group_of_item=grp_of, group_members=grp_members,
        group_open_mask=np.array([False, True]),
        group_costs=np.array([10.0, 10.0]),
        item_probs=np.full(16, 0.6), item_costs=np.full(16, 2.0),
    )
    # Probing item 0 MUST bill full group 0 cost = 10.0 (NOT 10/8 = 1.25!)
    inc0 = op03.estimate_probe_increment_cost(st, np.array([0]))
    assert abs(inc0 - 10.0) < 1e-9
    op03.materialize_on_indices(st, np.array([0]), stage="probe")
    assert abs(st.total_cost - 10.0) < 1e-9
    # Probing item 3 (same group 0) MUST cost 0.0!
    assert abs(op03.estimate_probe_increment_cost(st, np.array([3])) - 0.0) < 1e-9
    # Probing item 8 (open group 1) MUST bill group 1 (10) + all 8 item calls (16) = 26.0!
    inc8 = op03.estimate_probe_increment_cost(st, np.array([8]))
    assert abs(inc8 - 26.0) < 1e-9
    op03.materialize_on_indices(st, np.array([8]), stage="probe")
    assert abs(st.total_cost - 36.0) < 1e-9

    # 2. OP-08 Entity Factorized: 3 entities -> 6 directed pairs
    st2 = ExecutionState()
    pairs = [("e0", "e1"), ("e0", "e2"), ("e1", "e0"), ("e1", "e2"), ("e2", "e0"), ("e2", "e1")]
    op08 = EntityFactorizedPlanExecutor(
        "OP08_test", operator_family="OP08", model_family="dm", entity_call_prefix="ent::dm",
        item_entity_ids=pairs, entity_costs={"e0": 5.0, "e1": 5.0, "e2": 5.0},
        probs=np.full(6, 0.5), static_len=np.full(6, 200.0), cpu_combo_cost_per_item=0.01,
    )
    # Pair 0 ("e0","e1") bills e0+e1 = 10.0 + 0.01 cpu
    op08.materialize_on_indices(st2, np.array([0]), stage="probe")
    assert abs(st2.total_cost - 10.01) < 1e-9
    # Pair 1 ("e0","e2") bills ONLY e2 = 5.0 + 0.01 cpu (e0 reused for free!)
    op08.materialize_on_indices(st2, np.array([1]), stage="probe")
    assert abs(st2.total_cost - 15.02) < 1e-9
    # Executing all remaining pairs bills 0 extra entity calls (only 4 * 0.01 cpu!)
    op08.execute_remaining(st2, np.array([2, 3, 4, 5]))
    assert abs(st2.total_cost - 15.06) < 1e-9

    # 3. OP-17 Active-EQ on 10 entities (2 equivalence classes of size 5 -> 90 directed edges!)
    st3 = ExecutionState()
    ents = [f"v{i}" for i in range(10)]
    cls = {f"v{i}": (0 if i < 5 else 1) for i in range(10)}
    lids, rids, bprobs = [], [], []
    for u in ents:
        for v in ents:
            if u == v:
                continue
            lids.append(u)
            rids.append(v)
            bprobs.append(0.95 if cls[u] == cls[v] else 0.05)
    op17 = ActiveGraphPlanExecutor(
        "OP17_test", model_family="dm", judge_call_prefix="judge::dm",
        left_ids=lids, right_ids=rids, base_probs=np.array(bprobs),
        base_costs=np.ones(len(lids)), static_len=np.full(len(lids), 300.0), mode="active_eq",
    )
    res_all = op17.materialize_on_indices(st3, np.arange(len(lids)), stage="exec")
    # Lexicographical active-EQ on 2 cliques of 5: 4 + 5 + 4 = 13 queries out of 90 directed edges (85.6% savings!)
    assert st3.total_cost <= 15.0, f"Expected <=15 active queries on 90 edges, got {st3.total_cost}"
    preds = (res_all["probs"] >= 0.5).astype(int)
    truth = np.array([1 if cls[u] == cls[v] else 0 for u, v in zip(lids, rids)])
    assert np.array_equal(preds, truth), "Active-EQ should achieve 100% accuracy on exact equivalence relation!"
    print(f"[PASS] test_dependency_aware_billing_group_entity_graph: OP17 queried {int(st3.total_cost)}/{len(lids)} edges (100% acc)")


def test_zero_positive_insufficient_support_branch() -> None:
    """Verify 0 positives in Stage 1 enters explicit insufficient_support_zero_pos branch and never marks proxy invalid."""
    rng = np.random.default_rng(99)
    n = 1500
    y_true = np.zeros(n, dtype=int)
    y_true[:5] = 1  # ultra-sparse 0.33%
    proxy_scores = np.where(y_true == 1, 0.99, rng.uniform(0.0, 0.5, size=n))
    p_b0 = np.where(y_true == 1, 0.95, 0.02)

    ref = ReferenceProvider(mode="offline_oracle_y_true", source_name="oracle", deployable=False, oracle_y_true=y_true)
    proxy = ProxyProvider("bge", proxy_scores, np.full(n, 0.05))
    plans = {
        "NULL_ALL_REJECT": NullPlanExecutor("NULL_ALL_REJECT", n, 0),
        "B0": ItemWisePlanExecutor("B0", operator_family="B0", model_family="dm", call_prefix="m::b0", probs=p_b0, item_costs=np.ones(n), static_len=np.full(n, 200.0)),
    }
    env = QueryExecutionEnv(
        qid="SYN_SPARSE", n_total=n, op_type="filter",
        clusters=[f"c{i}" for i in range(n)], right_clusters=None,
        static_len=np.full(n, 200.0), b0_plan_name="B0", plans=plans, reference=ref, proxy=proxy,
    )
    cfg = OptimizerV3Config(probe_mode="adaptive_gated", n_probe_stage1=20, n_probe_max=80, allow_zero_pos_enrichment=True)
    # Pick a seed where initial 20 samples miss the 5 positives (probability ~93.5%)
    out = run_optimizer_v3(env, budget_abs=2000.0, obj=OBJ_BAL, cfg=cfg, seed=12345)
    assert out["gate_state"].startswith("insufficient_support_zero_pos"), f"Got {out['gate_state']}"
    assert out["proxy_auc_est"] is None
    assert out["probe_pos_ref"] >= 1, "Zero-pos enrichment should discover positives in subsequent rounds!"
    print(f"[PASS] test_zero_positive_insufficient_support_branch: gate={out['gate_state']}, discovered_pos={out['probe_pos_ref']}")


def test_compiler_preconditions_and_antipatterns() -> None:
    n = 100
    z = np.full(n, 0.5)
    c = np.ones(n)
    x = np.full(n, 200.0)
    plans = {
        "NULL_ALL_REJECT": NullPlanExecutor("NULL_ALL_REJECT", n, 0),
        "B0_9B": ItemWisePlanExecutor("B0_9B", operator_family="B0", model_family="td9b", call_prefix="a", probs=z, item_costs=c, static_len=x),
        "OP08_9B": ItemWisePlanExecutor("OP08_9B", operator_family="OP08", model_family="td9b", call_prefix="b", probs=z, item_costs=c, static_len=x),
        "OP06_Filt": ItemWisePlanExecutor("OP06_Filt", operator_family="OP06", model_family="td9b", call_prefix="c", probs=z, item_costs=c, static_len=x),
        "OP20_VOI": ItemWisePlanExecutor("OP20_VOI", operator_family="OP20a_voi", model_family="hybrid", call_prefix="d", probs=z, item_costs=c, static_len=x),
    }
    adm, rej = compile_admissible_plans(
        plans,
        allowed_model_families={"td9b"},
        query_meta={"op_type": "filter", "is_1d_order": False},
    )
    assert set(adm.keys()) == {"NULL_ALL_REJECT", "B0_9B"}
    assert len(rej) == 3
    print(f"[PASS] test_compiler_preconditions_and_antipatterns: admitted={sorted(adm.keys())}, rejected={len(rej)}")


if __name__ == "__main__":
    test_ht_weighted_ridge_unbiased()
    test_deployable_label_isolation_and_single_billing()
    test_precall_budget_reservation_and_infeasible_states()
    test_dependency_aware_billing_group_entity_graph()
    test_zero_positive_insufficient_support_branch()
    test_compiler_preconditions_and_antipatterns()
    print("ALL OPTIMIZER V3 BEHAVIORAL TESTS PASSED!")
