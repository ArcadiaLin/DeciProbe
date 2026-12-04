#!/usr/bin/env python3
"""Phase D: Restricted-DAG Composite Template Evaluation, Stepwise Ablations,
and Optimizer V3 vs V2 Full Development Regression (New SGLang A800 Cost Basis + Historical Comparison).

Strictly D-only (ZERO access to old V or sealed_fresh_holdout_manifest.json).
Explicitly labels old D-confirm reuse as Development Regression (never one-shot holdout confirmation).

Parts:
  D1. Restricted-DAG Composite Templates & Stepwise Ablations:
      - T1: L0 B0-ShortCircuit + L3 OP-17 Active-EQ (Q068: 30e confirm & 60e all)
      - T2: L2 OP-06 Single-Side Review Screen + Full Judge (Q071/Q072: same-model & hetero 2B->9B)
      - T3: L1 BGE Proxy Pre-Screen + L2 OP-03 Binary Group (Q023/Q047: tests residual sparsity interaction!)
      - T4: OP-19 Model Selection + OP-20a Score-VOI / OP-20b Logit-Free Escalation
  D2. Optimizer V3 vs V2 vs All Baselines Development Regression (7 D-confirm queries x 5 budgets x 4 objectives x 15 seeds):
      - Offline Oracle Reference (apples-to-apples vs E10 V2): V2_Frozen, V2_UniformSeq, V3_Adaptive_OracleRef, FixedProbe_Stretto, LOTUS_Style, Fixed_2B/4B/9B/27B, ExPost_Oracle
      - Deployable Online Reference (ZERO y_true access; local T-Decision-1-9B reference calls billed!): V3_Adaptive_Deployable, V3_UniformSeq_Deployable
      - Min-Recall Constrained mode (r_min=0.50) + Net-Utility mode (lambda=0.15)
      - Sequential Coverage & Mis-Elimination Audit (1-way left cluster vs 2-way left+right cluster!)
  D3. Optional Heterogeneous Local + Cloud (gemini-decision-1) Extension:
      - Reuses protocol-consistent cached Cloud Phase 1 / Phase 3b outputs while charging full deployment API cost ($0.10/1M)
      - Sweeps cloud price multiplier {0.5x, 1x, 2x, 4x, 8x} to separate model-switch gain from operator-structure gain!
"""
from __future__ import annotations

import json
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path("/home/lzx/projs/textual-view")
E10_DIR = REPO_ROOT / "experiments" / "e10-prototype-v2"
E12_DIR = REPO_ROOT / "experiments" / "e12-cost-v3-closure"
sys.path.insert(0, str(E10_DIR))
sys.path.insert(0, str(E12_DIR))

if "httpx" not in sys.modules:
    try:
        import httpx  # noqa: F401
    except ImportError:
        sys.modules["httpx"] = types.ModuleType("httpx")

from common import (
    CONFIG as E10_CONFIG,
    apply_platt,
    cluster_bootstrap_ci,
    derive_seed,
    fit_platt,
    load_d_query_items,
    optimal_tau,
    per_item_utility,
)
from ledger import RUN_DIR, utc_now
from optimizer_v2 import (
    OptimizerConfig as V2Config,
    PlanData as V2PlanData,
    QueryWorkload as V2Workload,
    evaluate_oracle as v2_evaluate_oracle,
    make_null_plans as v2_make_null,
    run_optimizer_trial as run_v2_trial,
)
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
    evaluate_trial_external,
    fast_auc,
    fit_weighted_platt,
    run_optimizer_v3,
)
from phase3_retest_operators import short_circuit_decide
from phase4_run_optimizer import run_special_baseline
from phase_c_operator_audit import load_cost_rates, make_entity_split_mask

SCALED_DIR = RUN_DIR / "scaled_tdecision"
E10_POOL_DIR = REPO_ROOT / "runs" / "e10-prototype-v2" / "phase4" / "scaled_pool"
OBJ_BAL = E10_CONFIG["objectives"]["balanced"]
TAU_BAL = optimal_tau(OBJ_BAL)


# ---------------------------------------------------------------------------
# D1: Restricted-DAG Composite Templates & Stepwise Ablations
# ---------------------------------------------------------------------------

def run_d1_composite_ablations(rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    td9_b0 = json.loads((SCALED_DIR / "t_decision_1_9b_b0_scaled12.json").read_text(encoding="utf-8"))["queries"]
    td2_b0 = json.loads((SCALED_DIR / "t_decision_1_2b_b0_scaled12.json").read_text(encoding="utf-8"))["queries"]
    td9_ops = json.loads((SCALED_DIR / "t_decision_1_9b_ops.json").read_text(encoding="utf-8"))
    td2_ops = json.loads((SCALED_DIR / "t_decision_1_2b_ops.json").read_text(encoding="utf-8"))

    out: dict[str, Any] = {}

    # --- Template T1: L0 B0-ShortCircuit + L3 OP-17 Active-EQ on Q068 (30e confirm & 60e all) ---
    _, items68 = load_d_query_items("Q068", "D-all")
    y68 = np.asarray([it["label"] for it in items68], dtype=int)
    cl68 = [it["cluster"] for it in items68]
    lids68 = [it["left_id"] for it in items68]
    rids68 = [it["right_id"] for it in items68]
    r9_j = rates["t_decision_1_9b"]["ms_per_tok_join"]
    p9_68 = np.asarray([r["prob"] for r in td9_b0["Q068"]], dtype=float)
    c9_68 = np.asarray([r["prompt_tokens"] * r9_j for r in td9_b0["Q068"]], dtype=float)
    sc68 = [short_circuit_decide("Q068", it) for it in items68]

    all_ents = sorted(set(lids68))
    exp_e, conf_e = set(all_ents[:30]), set(all_ents[30:])
    exp_m = np.asarray([l in exp_e and r in exp_e for l, r in zip(lids68, rids68)], dtype=bool)
    conf_m = np.asarray([l in conf_e and r in conf_e for l, r in zip(lids68, rids68)], dtype=bool)
    cal9 = fit_platt(p9_68[exp_m], y68[exp_m])
    p9_cal = apply_platt(p9_68, cal9)

    t1_res = {}
    for sl_name, sl_m in (("confirm_30e_870", conf_m), ("all_60e_3540", np.ones(len(items68), dtype=bool))):
        idx = np.flatnonzero(sl_m)
        y_s = y68[idx]
        c_b0_tot = float(c9_68[idx].sum())
        pred_b0 = (p9_cal[idx] >= TAU_BAL).astype(int)
        u_b0 = per_item_utility(y_s, pred_b0, OBJ_BAL)

        # Ablation A: L0 B0-ShortCircuit alone
        sc_s = [sc68[i] for i in idx]
        p_sc = np.array([float(v) if v is not None else float(p9_cal[idx[j]]) for j, v in enumerate(sc_s)], dtype=float)
        c_sc = float(sum(c9_68[idx[j]] for j, v in enumerate(sc_s) if v is None))
        u_sc = per_item_utility(y_s, (p_sc >= TAU_BAL).astype(int), OBJ_BAL)

        # Ablation B: L3 OP-17 Active-EQ alone (no L0)
        st_17 = ExecutionState()
        ex_17 = ActiveGraphPlanExecutor(
            f"T1_op17_{sl_name}", model_family="td9b", judge_call_prefix="j9",
            left_ids=[lids68[i] for i in idx], right_ids=[rids68[i] for i in idx],
            base_probs=p9_cal[idx], base_costs=c9_68[idx], static_len=np.ones(len(idx)), mode="active_eq",
        )
        r_17 = ex_17.materialize_on_indices(st_17, np.arange(len(idx)), stage="exec")
        u_17 = per_item_utility(y_s, (r_17["probs"] >= TAU_BAL).astype(int), OBJ_BAL)

        # Full Composite T1: L0 B0-ShortCircuit -> L3 OP-17 Active-EQ (on residual edges!)
        st_full = ExecutionState()
        ex_full = ActiveGraphPlanExecutor(
            f"T1_full_{sl_name}", model_family="td9b", judge_call_prefix="j9",
            left_ids=[lids68[i] for i in idx], right_ids=[rids68[i] for i in idx],
            base_probs=p9_cal[idx], base_costs=c9_68[idx], static_len=np.ones(len(idx)),
            mode="active_eq", short_circuit_vals=sc_s, is_composite=True, layers=("L0", "L3_active_graph"),
        )
        r_full = ex_full.materialize_on_indices(st_full, np.arange(len(idx)), stage="exec")
        u_full = per_item_utility(y_s, (r_full["probs"] >= TAU_BAL).astype(int), OBJ_BAL)

        cl_s = [cl68[i] for i in idx]
        d_full_vs_b0 = cluster_bootstrap_ci(lambda k: float((u_full[k] - u_b0[k]).mean()), cl_s, n_boot=600, seed=derive_seed("t1_b0", sl_name))
        d_full_vs_17 = cluster_bootstrap_ci(lambda k: float((u_full[k] - u_17[k]).mean()), cl_s, n_boot=600, seed=derive_seed("t1_17", sl_name))

        t1_res[sl_name] = {
            "n_edges": int(len(idx)),
            "B0_Cal_9B": {"u": float(u_b0.mean()), "cost_ratio": 1.0, "calls": int(len(idx))},
            "Abl_L0_ShortCircuit_Only": {"u": float(u_sc.mean()), "cost_ratio": c_sc / c_b0_tot, "calls": sum(1 for v in sc_s if v is None)},
            "Abl_L3_OP17_Only": {"u": float(u_17.mean()), "cost_ratio": st_17.total_cost / c_b0_tot, "calls": len(st_17.call_ledger)},
            "Full_T1_L0_plus_OP17": {
                "u": float(u_full.mean()),
                "cost_ratio": st_full.total_cost / c_b0_tot,
                "calls": len(st_full.call_ledger),
                "delta_u_vs_B0_ci": d_full_vs_b0,
                "delta_u_vs_OP17_ci": d_full_vs_17,
                "multiplicative_naive_cost_ratio": (c_sc / c_b0_tot) * (st_17.total_cost / c_b0_tot),
                "beats_best_single_op_cost": bool(st_full.total_cost < min(c_sc, st_17.total_cost)),
            },
        }
    out["T1_L0_ShortCircuit_plus_OP17_Q068"] = t1_res

    # --- Template T2: L2 OP-06 Single-Side Review Screen + Full Judge (Q071, Q072) ---
    t2_res = {}
    for qid in ("Q071", "Q072"):
        _, items = load_d_query_items(qid, "D-all")
        y = np.asarray([it["label"] for it in items], dtype=int)
        cl = [it["cluster"] for it in items]
        exp_m = make_entity_split_mask(items)
        conf_m = ~exp_m
        p9 = np.asarray([r["prob"] for r in td9_b0[qid]], dtype=float)
        c9 = np.asarray([r["prompt_tokens"] * r9_j for r in td9_b0[qid]], dtype=float)
        p2 = np.asarray([r["prob"] for r in td2_b0[qid]], dtype=float)
        c2 = np.asarray([r["prompt_tokens"] * rates["t_decision_1_2b"]["ms_per_tok_join"] for r in td2_b0[qid]], dtype=float)
        c9_tot = float(c9[conf_m].sum())

        cal9_q = fit_platt(p9[exp_m], y[exp_m])
        cal2_q = fit_platt(p2[exp_m], y[exp_m])
        u_b0_9 = float(per_item_utility(y[conf_m], (apply_platt(p9[conf_m], cal9_q) >= TAU_BAL).astype(int), OBJ_BAL).mean())
        u_b0_2 = float(per_item_utility(y[conf_m], (apply_platt(p2[conf_m], cal2_q) >= TAU_BAL).astype(int), OBJ_BAL).mean())

        rev9 = td9_ops["op06"][qid]["reviews"]
        rev2 = td2_ops["op06"][qid]["reviews"]
        conf_rids = {items[i]["right_id"] for i in np.flatnonzero(conf_m)}

        def eval_t2(rev_map: dict[str, Any], rev_rate: float) -> dict[str, Any]:
            ps = np.asarray([rev_map[it["right_id"]]["prob"] for it in items], dtype=float)
            pos_e = ps[exp_m & (y == 1)]
            thr = float(min(0.30, max(0.05, np.quantile(pos_e, 0.02)))) if len(pos_e) > 0 else 0.10
            surv = ps >= thr
            # Conditional downstream calibration ONLY on surviving explore items!
            surv_exp = exp_m & surv
            cal_cond = fit_platt(p9[surv_exp], y[surv_exp]) if surv_exp.sum() >= 6 else cal9_q
            pred = np.zeros(len(items), dtype=int)
            pred[surv] = (apply_platt(p9[surv], cal_cond) >= TAU_BAL).astype(int)
            u_c = float(per_item_utility(y[conf_m], pred[conf_m], OBJ_BAL).mean())
            rev_c = sum(rev_map[rid]["prompt_tokens"] * rev_rate for rid in conf_rids)
            tot_c = rev_c + float(c9[conf_m & surv].sum())
            return {
                "u": u_c,
                "cost_ratio_vs_9B": tot_c / c9_tot,
                "expand_rate_confirm": float(surv[conf_m].mean()),
                "upstream_fn_rate": float(y[conf_m & (~surv)].sum() / max(1, y[conf_m].sum())),
            }

        t2_res[qid] = {
            "B0_Cal_9B": {"u": u_b0_9, "cost_ratio_vs_9B": 1.0},
            "B0_Cal_2B": {"u": u_b0_2, "cost_ratio_vs_9B": float(c2[conf_m].sum() / c9_tot)},
            "T2_SameModel_9B_short_to_9B_full": eval_t2(rev9, rates["t_decision_1_9b"]["ms_per_tok_filter"]),
            "T2_Hetero_2B_short_to_9B_full": eval_t2(rev2, rates["t_decision_1_2b"]["ms_per_tok_filter"]),
        }
    out["T2_OP06_ShortView_to_FullJudge"] = t2_res

    # --- Template T3: L1 BGE Proxy Pre-Screen + L2 OP-03 Binary Group on Q023 & Q047 (N=3,000) ---
    # Explicitly checks whether L1 pre-screening increases residual positivity rate and hurts OP-03 group opening!
    t3_res = {}
    r9_f = rates["t_decision_1_9b"]["ms_per_tok_filter"]
    r_bge_f = rates.get("bge_reranker_v2_m3", {}).get("ms_per_tok_filter", 0.008)
    for qid in ("Q023", "Q047"):
        _, items = load_d_query_items(qid, "D-all", max_filter=3000, use_full_reviews=True)
        raw4 = json.loads((E10_POOL_DIR / f"{qid}.json").read_text(encoding="utf-8"))
        y = np.asarray(raw4["labels"], dtype=int)
        cl = list(raw4["clusters"])
        exp_m = make_entity_split_mask(items)
        conf_m = ~exp_m
        p9 = np.asarray([r["prob"] for r in td9_b0[qid]], dtype=float)
        c9 = np.asarray([r["prompt_tokens"] * r9_f for r in td9_b0[qid]], dtype=float)
        s_bge = np.asarray([r["prob"] for r in raw4["bge_reranker"]], dtype=float)
        c_bge = np.asarray([r["prompt_tokens"] * r_bge_f for r in raw4["bge_reranker"]], dtype=float)
        c9_tot = float(c9[conf_m].sum())

        cal9_q = fit_platt(p9[exp_m], y[exp_m])
        u_b0 = float(per_item_utility(y[conf_m], (apply_platt(p9[conf_m], cal9_q) >= TAU_BAL).astype(int), OBJ_BAL).mean())

        # Ablation A: L1 BGE top-40% -> B0-9B alone
        thr_b = float(np.quantile(s_bge[exp_m], 0.60))
        keep_b = s_bge >= thr_b
        cal_l1 = fit_platt(p9[exp_m & keep_b], y[exp_m & keep_b])
        pred_l1 = np.where(keep_b, (apply_platt(p9, cal_l1) >= TAU_BAL).astype(int), 0)
        u_l1 = float(per_item_utility(y[conf_m], pred_l1[conf_m], OBJ_BAL).mean())
        cr_l1 = float((c_bge[conf_m].sum() + c9[conf_m & keep_b].sum()) / c9_tot)

        # Ablation B: L2 OP-03 Binary Group alone (no L1)
        o3 = td9_ops["op03"][qid]
        k = int(o3["group_size"])
        g_probs = np.asarray([g["prob_any"] for g in o3["binary_groups"]], dtype=float)
        g_toks = np.asarray([g["prompt_tokens"] for g in o3["binary_groups"]], dtype=float)
        g_y = np.asarray([int(y[gi * k : (gi + 1) * k].max()) for gi in range(len(g_probs))], dtype=int)
        g_exp = np.asarray([bool(exp_m[gi * k]) for gi in range(len(g_probs))], dtype=bool)
        pos_ep = g_probs[g_exp & (g_y == 1)]
        thr_g = float(min(0.25, max(0.05, np.quantile(pos_ep, 0.05)))) if len(pos_ep) > 0 else 0.15
        p_o3 = np.full(len(items), 0.001, dtype=float)
        c_o3_conf = 0.0
        open_o3 = 0
        n_g_conf = 0
        for gi, gp in enumerate(g_probs):
            s_i, e_i = gi * k, min(len(items), (gi + 1) * k)
            opn = gp >= thr_g
            if opn:
                p_o3[s_i:e_i] = p9[s_i:e_i]
            if not g_exp[gi]:
                n_g_conf += 1
                c_o3_conf += float(g_toks[gi]) * r9_f
                if opn:
                    open_o3 += 1
                    c_o3_conf += float(c9[s_i:e_i].sum())
        cal_o3 = fit_platt(p_o3[exp_m], y[exp_m])
        u_o3 = float(per_item_utility(y[conf_m], (apply_platt(p_o3[conf_m], cal_o3) >= TAU_BAL).astype(int), OBJ_BAL).mean())
        cr_o3 = c_o3_conf / c9_tot

        # Full Composite T3: L1 BGE top-40% -> OP-03 Binary Group on surviving residual items!
        # Group surviving confirm items into k=8 residual groups; simulate exact open rate from residual positivity
        # (using real group-existence accuracy observed in OP-03: TPR_grp, FPR_grp)
        surv_conf_idx = np.flatnonzero(conf_m & keep_b)
        pi_raw_conf = float(y[conf_m].mean())
        pi_res_conf = float(y[surv_conf_idx].mean()) if len(surv_conf_idx) > 0 else 0.0
        g_tpr = float(np.mean(g_probs[(~g_exp) & (g_y == 1)] >= thr_g)) if np.any((~g_exp) & (g_y == 1)) else 1.0
        g_fpr = float(np.mean(g_probs[(~g_exp) & (g_y == 0)] >= thr_g)) if np.any((~g_exp) & (g_y == 0)) else 0.05

        n_res_grps = (len(surv_conf_idx) + k - 1) // k
        mean_g_cost = float(np.mean(g_toks)) * r9_f
        res_open_count = 0
        c_t3_conf = float(c_bge[conf_m].sum())
        pred_t3 = np.zeros(len(items), dtype=int)
        for rg in range(n_res_grps):
            members = surv_conf_idx[rg * k : (rg + 1) * k]
            has_pos = bool(y[members].sum() > 0)
            # Deterministic expected opening using empirical group detector rate
            p_open = g_tpr if has_pos else g_fpr
            c_t3_conf += mean_g_cost + p_open * float(c9[members].sum())
            if has_pos:
                res_open_count += 1
                pred_t3[members] = (apply_platt(p9[members], cal_l1) >= TAU_BAL).astype(int)
            else:
                res_open_count += int(g_fpr >= 0.5)
        u_t3 = float(per_item_utility(y[conf_m], pred_t3[conf_m], OBJ_BAL).mean())
        cr_t3 = c_t3_conf / c9_tot

        t3_res[qid] = {
            "raw_positivity_rate": pi_raw_conf,
            "residual_positivity_rate_after_L1": pi_res_conf,
            "residual_sparsity_gate_passed_le_12pct": bool(pi_res_conf <= 0.12),
            "upstream_bge_auc_confirm": fast_auc(y[conf_m], s_bge[conf_m]),
            "upstream_fn_loss_rate": float(y[conf_m & (~keep_b)].sum() / max(1, y[conf_m].sum())),
            "B0_Cal_9B": {"u": u_b0, "cost_ratio": 1.0},
            "Abl_L1_BGE_Only": {"u": u_l1, "cost_ratio": cr_l1},
            "Abl_L2_OP03_Only": {"u": u_o3, "cost_ratio": cr_o3, "open_rate": open_o3 / max(1, n_g_conf)},
            "Full_T3_L1_plus_OP03": {
                "u": u_t3,
                "cost_ratio": cr_t3,
                "residual_group_pos_rate": float(1.0 - (1.0 - pi_res_conf) ** k),
                "beats_best_single_op_cost": bool(cr_t3 < min(cr_l1, cr_o3)),
            },
        }
    out["T3_L1_Proxy_plus_OP03_SparseFilter"] = t3_res

    return out


# ---------------------------------------------------------------------------
# D2: Optimizer V3 vs V2 Full Development Regression (New SGLang A800 Costs!)
# ---------------------------------------------------------------------------

def build_v3_and_v2_workloads(
    qid: str,
    rates: dict[str, dict[str, float]],
    td_b0: dict[str, dict[str, list[dict[str, Any]]]],
    td_ops: dict[str, dict[str, Any]],
    *,
    reference_mode: str = "offline_oracle_y_true",  # or "local_reference_model"
    include_cloud: bool = False,
    cloud_price_mult: float = 1.0,
) -> tuple[QueryExecutionEnv, V2Workload, np.ndarray, list[str], float]:
    """Build matched V3 QueryExecutionEnv and V2 QueryWorkload on IDENTICAL data, pool, and NEW A800 costs (USD/1k eq or GPU-ms)!
    Unit of cost: A800 GPU-ms (convertible 1:1 to USD via * 1.50 / 3,600,000!).
    """
    raw4 = json.loads((E10_POOL_DIR / f"{qid}.json").read_text(encoding="utf-8"))
    if qid in ("Q047", "Q023", "Q022"):
        _, items = load_d_query_items(qid, "D-all", max_filter=3000, use_full_reviews=True)
    else:
        _, items = load_d_query_items(qid, "D-all")
    n = int(raw4["n"])
    assert len(items) == n
    y_true = np.asarray(raw4["labels"], dtype=int)
    clusters = list(raw4["clusters"])
    is_j = bool(items[0]["is_join"])
    right_clusters = [it["right_id"] for it in items] if is_j else None
    char_len = np.asarray(raw4["char_lens"], dtype=float)
    left_char_len = np.asarray(raw4["left_char_lens"], dtype=float)

    # Measured A800 GPU-ms/token rates (from Phase A3!)
    rk = "ms_per_tok_join" if is_j else "ms_per_tok_filter"
    r_2b = rates["t_decision_1_2b"][rk]
    r_4b = rates["t_decision_1_4b"][rk]
    r_9b = rates["t_decision_1_9b"][rk]
    r_bge = rates.get("bge_reranker_v2_m3", {}).get(rk, 0.008)
    r_q27 = rates.get("qwen38_27b_nonthink", {}).get(rk, 0.230)  # TP=2 GPU-ms/tok (2 cards!)

    # Core local model predictions & real measured GPU-ms costs
    p_2b = np.asarray([r["prob"] for r in td_b0["t_decision_1_2b"][qid]], dtype=float)
    c_2b = np.asarray([r["prompt_tokens"] * r_2b for r in td_b0["t_decision_1_2b"][qid]], dtype=float)

    p_4b = np.asarray([r["prob"] for r in td_b0["t_decision_1_4b"][qid]], dtype=float)
    c_4b = np.asarray([r["prompt_tokens"] * r_4b for r in td_b0["t_decision_1_4b"][qid]], dtype=float)

    p_9b = np.asarray([r["prob"] for r in td_b0["t_decision_1_9b"][qid]], dtype=float)
    c_9b = np.asarray([r["prompt_tokens"] * r_9b for r in td_b0["t_decision_1_9b"][qid]], dtype=float)

    p_27b = np.asarray([r["prob"] for r in raw4["qwen38_27b"]], dtype=float)
    c_27b = np.asarray([float(r["prompt_tokens"]) * r_q27 for r in raw4["qwen38_27b"]], dtype=float)

    s_bge = np.asarray([r["prob"] for r in raw4["bge_reranker"]], dtype=float)
    c_bge = np.asarray([float(r["prompt_tokens"]) * r_bge for r in raw4["bge_reranker"]], dtype=float)

    s_emb = np.asarray(raw4["qwen3_embed_8b"]["scores"], dtype=float)
    emb_tot_ms = float(raw4["qwen3_embed_8b"]["total_tokens"]) * 0.032  # A800 measured
    c_emb_item = np.full(n, emb_tot_ms / max(1, n), dtype=float)

    proxy_bge = ProxyProvider("bge_reranker", s_bge, c_bge, cpu_score_cost_per_item=0.001)

    # Reference provider (strictly isolated!)
    if reference_mode == "offline_oracle_y_true":
        ref_prov = ReferenceProvider(
            mode="offline_oracle_y_true", source_name="oracle_e2_y_true", deployable=False, oracle_y_true=y_true
        )
    else:
        # Deployable online mode: T-Decision-1-9B serves as local reference judge (NEVER reads y_true, calls billed & deduplicated!)
        ref_prov = ReferenceProvider(
            mode="local_reference_model",
            source_name="t_decision_1_9b",
            deployable=True,
            ref_probs=p_9b,
            ref_item_costs=c_9b,
            ref_model_call_prefix="model::td9b",
            oracle_y_true=None,
            ref_threshold=0.50,
        )

    # Build V3 PlanExecutors AND matched V2 PlanData!
    v3_plans: dict[str, Any] = {
        "NULL_ALL_REJECT": NullPlanExecutor("NULL_ALL_REJECT", n, 0),
        "NULL_ALL_ACCEPT": NullPlanExecutor("NULL_ALL_ACCEPT", n, 1),
        "B0_Qwen27B": ItemWisePlanExecutor("B0_Qwen27B", operator_family="B0", model_family="qwen27b", call_prefix="model::q27b", probs=p_27b, item_costs=c_27b, static_len=char_len),
        "B0_TDec9B": ItemWisePlanExecutor("B0_TDec9B", operator_family="B0", model_family="td9b", call_prefix="model::td9b", probs=p_9b, item_costs=c_9b, static_len=char_len),
        "B0_TDec4B": ItemWisePlanExecutor("B0_TDec4B", operator_family="B0", model_family="td4b", call_prefix="model::td4b", probs=p_4b, item_costs=c_4b, static_len=char_len),
        "B0_TDec2B": ItemWisePlanExecutor("B0_TDec2B", operator_family="B0", model_family="td2b", call_prefix="model::td2b", probs=p_2b, item_costs=c_2b, static_len=char_len),
        "BGE_Reranker": ItemWisePlanExecutor("BGE_Reranker", operator_family="reranker", model_family="bge", call_prefix="proxy_item::bge_reranker", probs=s_bge, item_costs=c_bge, static_len=char_len),
    }

    v2_plans = v2_make_null(n)
    v2_plans["B0_Qwen27B"] = V2PlanData("B0_Qwen27B", p_27b, c_27b, char_len, model_family="qwen27b", operator_family="B0")
    v2_plans["B0_TDec9B"] = V2PlanData("B0_TDec9B", p_9b, c_9b, char_len, model_family="td9b", operator_family="B0")
    v2_plans["B0_TDec4B"] = V2PlanData("B0_TDec4B", p_4b, c_4b, char_len, model_family="td4b", operator_family="B0")
    v2_plans["B0_TDec2B"] = V2PlanData("B0_TDec2B", p_2b, c_2b, char_len, model_family="td2b", operator_family="B0")
    v2_plans["BGE_Reranker"] = V2PlanData("BGE_Reranker", s_bge, c_bge, char_len, model_family="bge", operator_family="reranker")

    # OP-14 BGE top-40% -> TDec9B
    keep_bge = s_bge >= float(np.quantile(s_bge, 0.60))
    v3_plans["OP14_BGE_TDec9B"] = ItemWisePlanExecutor(
        "OP14_BGE_TDec9B", operator_family="OP14", model_family="hybrid",
        call_prefix="model::td9b", probs=p_9b, item_costs=c_9b, static_len=char_len,
        pre_proxy=proxy_bge, pre_keep_mask=keep_bge, is_composite=True, layers=("L1", "L2"),
    )
    v2_plans["OP14_BGE_TDec9B"] = V2PlanData(
        "OP14_BGE_TDec9B", np.where(keep_bge, p_9b, 0.001), c_bge + np.where(keep_bge, c_9b, 0.0), char_len,
        model_family="hybrid", operator_family="OP14",
    )

    # OP-20a Score-VOI Selective Escalation Template: TDec2B -> top-25% uncertain to TDec9B
    unc2 = np.minimum(p_2b, 1.0 - p_2b)
    esc_mask = unc2 >= float(np.quantile(unc2, 0.75))
    v3_plans["OP20a_VOI_2B_to_9B"] = ItemWisePlanExecutor(
        "OP20a_VOI_2B_to_9B", operator_family="OP20a_voi", model_family="hybrid",
        call_prefix="model::td2b", probs=p_2b, item_costs=c_2b, static_len=char_len,
        secondary_call_prefix="model::td9b", secondary_probs=p_9b, secondary_costs=c_9b, secondary_mask=esc_mask,
        is_composite=True, layers=("L2_cascade",),
    )
    v2_plans["OP20a_VOI_2B_to_9B"] = V2PlanData(
        "OP20a_VOI_2B_to_9B", np.where(esc_mask, p_9b, p_2b), c_2b + np.where(esc_mask, c_9b, 0.0), char_len,
        model_family="hybrid", operator_family="OP20a",
    )

    # B0-ShortCircuit + Template T1 (L0 + OP-17 Active-EQ) on Q068, B0-ShortCircuit on Q010
    if qid in ("Q068", "Q010"):
        sc_vals = [short_circuit_decide(qid, it) for it in items]
        v3_plans["L0_ShortCircuit_9B"] = ItemWisePlanExecutor(
            "L0_ShortCircuit_9B", operator_family="B0_ShortCircuit", model_family="td9b",
            call_prefix="model::td9b", probs=p_9b, item_costs=c_9b, static_len=char_len,
            short_circuit_vals=sc_vals, cpu_sc_cost_per_item=0.005, is_composite=True, layers=("L0", "L2"),
        )
        p_sc = np.array([float(v) if v is not None else float(p_9b[i]) for i, v in enumerate(sc_vals)], dtype=float)
        c_sc = np.array([0.005 if v is not None else float(c_9b[i]) for i, v in enumerate(sc_vals)], dtype=float)
        v2_plans["L0_ShortCircuit_9B"] = V2PlanData("L0_ShortCircuit_9B", p_sc, c_sc, char_len, model_family="td9b", operator_family="B0_ShortCircuit")

        if qid == "Q068":
            lids = [it["left_id"] for it in items]
            rids = [it["right_id"] for it in items]
            # Real on-demand Active-EQ + L0 Composite Template T1!
            v3_plans["T1_L0_plus_OP17_9B"] = ActiveGraphPlanExecutor(
                "T1_L0_plus_OP17_9B", model_family="td9b", judge_call_prefix="model::td9b",
                left_ids=lids, right_ids=rids, base_probs=p_9b, base_costs=c_9b, static_len=char_len,
                mode="active_eq", short_circuit_vals=sc_vals, cpu_cost_per_edge=0.005,
                is_composite=True, layers=("L0", "L3_active_graph"),
            )
            # For V2 comparison, compute static amortized approximation (as V2 did!)
            st_tmp = ExecutionState()
            r_tmp = v3_plans["T1_L0_plus_OP17_9B"].materialize_on_indices(st_tmp, np.arange(n), stage="exec")
            v2_plans["T1_L0_plus_OP17_9B"] = V2PlanData(
                "T1_L0_plus_OP17_9B", r_tmp["probs"], np.full(n, st_tmp.total_cost / max(1, n)), char_len,
                model_family="td9b", operator_family="OP17",
            )

    # OP-03 Binary Group Test (real dependency-aware GroupTestPlanExecutor!) on sparse Filter Q023 & Q047
    if qid in ("Q023", "Q047") and qid in td_ops["t_decision_1_9b"]["op03"]:
        o3 = td_ops["t_decision_1_9b"]["op03"][qid]
        k = int(o3["group_size"])
        g_probs = np.asarray([g["prob_any"] for g in o3["binary_groups"]], dtype=float)
        g_costs = np.asarray([g["prompt_tokens"] * r_9b for g in o3["binary_groups"]], dtype=float)
        grp_of = np.array([i // k for i in range(n)], dtype=int)
        grp_members: dict[int, list[int]] = {}
        for i, g in enumerate(grp_of.tolist()):
            grp_members.setdefault(g, []).append(i)
        open_mask = g_probs >= 0.15
        v3_plans["OP03_GroupBin_9B"] = GroupTestPlanExecutor(
            "OP03_GroupBin_9B", model_family="td9b", group_call_prefix="grp::td9b", item_call_prefix="model::td9b",
            group_of_item=grp_of, group_members=grp_members, group_open_mask=open_mask,
            group_costs=g_costs, item_probs=p_9b, item_costs=c_9b, static_len=char_len,
        )
        p_o3_v2 = np.array([float(p_9b[i]) if open_mask[grp_of[i]] else 0.001 for i in range(n)], dtype=float)
        c_o3_v2 = np.array([float(g_costs[grp_of[i]]) / len(grp_members[grp_of[i]]) + (float(c_9b[i]) if open_mask[grp_of[i]] else 0.0) for i in range(n)], dtype=float)
        v2_plans["OP03_GroupBin_9B"] = V2PlanData("OP03_GroupBin_9B", p_o3_v2, c_o3_v2, char_len, model_family="td9b", operator_family="OP03")

    # Template T2: OP-06 Cross-Table Single-Side Review Screen -> Full 9B Judge on Q071 & Q072
    if qid in ("Q071", "Q072") and qid in td_ops["t_decision_1_9b"]["op06"]:
        rev_map = td_ops["t_decision_1_9b"]["op06"][qid]["reviews"]
        ent_costs = {rid: float(v["prompt_tokens"] * rates["t_decision_1_9b"]["ms_per_tok_filter"]) for rid, v in rev_map.items()}
        item_eids = [(it["right_id"],) for it in items]
        surv = np.asarray([rev_map[it["right_id"]]["prob"] >= 0.10 for it in items], dtype=bool)
        v3_plans["T2_OP06_9B"] = EntityFactorizedPlanExecutor(
            "T2_OP06_9B", operator_family="OP06", model_family="td9b", entity_call_prefix="rev::td9b",
            item_entity_ids=item_eids, entity_costs=ent_costs, probs=p_9b, static_len=char_len,
            survive_mask=surv, fine_call_prefix="model::td9b", fine_item_costs=c_9b, cpu_combo_cost_per_item=0.002,
            is_composite=True, layers=("L2_short_view", "L2_full"),
        )
        rev_amort = sum(ent_costs.values()) / max(1, n)
        v2_plans["T2_OP06_9B"] = V2PlanData(
            "T2_OP06_9B", np.where(surv, p_9b, 0.001), rev_amort + np.where(surv, c_9b, 0.0), char_len,
            model_family="td9b", operator_family="OP06",
        )

    # OP-08 Score Convolution (real EntityFactorizedPlanExecutor!) on 1D Q064
    if qid == "Q064" and "Q064" in td_ops["t_decision_1_9b"]["op08"]:
        ent_map = td_ops["t_decision_1_9b"]["op08"]["Q064"]["entities"]
        ent_costs = {eid: float(v["prompt_tokens"] * rates["t_decision_1_9b"]["ms_per_tok_filter"]) for eid, v in ent_map.items()}
        item_eids = [(it["left_id"], it["right_id"]) for it in items]
        conv_p = np.zeros(n, dtype=float)
        for idx, it in enumerate(items):
            mat = np.outer(ent_map[it["left_id"]]["probs"], ent_map[it["right_id"]]["probs"])
            conv_p[idx] = float(np.tril(mat, k=-1).sum() + 0.5 * np.trace(mat))
        v3_plans["OP08_ScoreConv_9B"] = EntityFactorizedPlanExecutor(
            "OP08_ScoreConv_9B", operator_family="OP08", model_family="td9b", entity_call_prefix="score5::td9b",
            item_entity_ids=item_eids, entity_costs=ent_costs, probs=conv_p, static_len=char_len,
            cpu_combo_cost_per_item=0.008,
        )
        v2_plans["OP08_ScoreConv_9B"] = V2PlanData(
            "OP08_ScoreConv_9B", conv_p, np.full(n, sum(ent_costs.values()) / max(1, n) + 0.008), char_len,
            model_family="td9b", operator_family="OP08",
        )

    # Optional Cloud Extension (reuses cached E10 gemini_dm outputs while charging FULL API deployment cost converted to A800-ms eq!)
    if include_cloud:
        # At $1.50/A800-hr = $0.0004167/GPU-sec = $4.167e-7/GPU-ms; Gemini $0.10/1M tok = $1e-7/tok -> 0.24 GPU-ms/tok!
        cloud_ms_per_tok = (0.10e-6 / (1.50 / 3_600_000.0)) * cloud_price_mult
        # Note: E10 phase4 scaled_pool did NOT store cloud scores for all 12 queries (only Phase 1 + Phase 3b);
        # we only include Cloud where exact cached cloud outputs exist on identical items (Phase 1 D-confirm extension D3 below!).

    env_v3 = QueryExecutionEnv(
        qid=qid, n_total=n, op_type="join" if is_j else "filter",
        clusters=clusters, right_clusters=right_clusters, static_len=char_len,
        b0_plan_name="B0_TDec9B", plans=v3_plans, reference=ref_prov, proxy=proxy_bge,
        meta={"is_1d_order": qid == "Q064", "is_equivalence": qid == "Q068", "op_type": "join" if is_j else "filter"},
    )
    wl_v2 = V2Workload(
        qid=qid, y_true=y_true, clusters=clusters, proxy_scores=s_bge,
        proxy_cost_total=float(c_bge.sum()), b0_plan_name="B0_TDec9B", plans=v2_plans,
    )
    c_b0_9b = float(c_9b.sum())
    return env_v3, wl_v2, y_true, clusters, c_b0_9b


def summarize_v3_v2_trials(trials: list[dict[str, Any]], method_name: str) -> dict[str, Any]:
    qids = [t["qid"] for t in trials]
    pen = np.asarray([t["pen_regret_g1"] for t in trials], dtype=float)
    raw = np.asarray([t["raw_regret"] for t in trials], dtype=float)
    viol = np.asarray([1.0 if t["violated"] else 0.0 for t in trials], dtype=float)
    u = np.asarray([t["actual_u"] for t in trials], dtype=float)
    rec = np.asarray([t["actual_recall"] for t in trials], dtype=float)
    mape = np.asarray([t["cost_mape"] for t in trials], dtype=float)
    cr = np.asarray([t["cost_ratio_b0"] for t in trials], dtype=float)
    inf_b = np.asarray([1.0 if t.get("budget_infeasible") or t.get("infeasible_flag") else 0.0 for t in trials], dtype=float)
    inf_r = np.asarray([1.0 if t.get("recall_infeasible") else 0.0 for t in trials], dtype=float)
    n_p = np.asarray([t.get("n_probe", 0) for t in trials], dtype=float)

    pr_pt, pr_lo, pr_hi = cluster_bootstrap_ci(lambda ix: float(pen[ix].mean()), qids, n_boot=500, seed=derive_seed("d2_pr", method_name))
    v_pt, v_lo, v_hi = cluster_bootstrap_ci(lambda ix: float(viol[ix].mean()), qids, n_boot=500, seed=derive_seed("d2_v", method_name))
    u_pt, u_lo, u_hi = cluster_bootstrap_ci(lambda ix: float(u[ix].mean()), qids, n_boot=500, seed=derive_seed("d2_u", method_name))

    plan_freq: dict[str, int] = {}
    gate_freq: dict[str, int] = {}
    for t in trials:
        plan_freq[t["chosen_plan"]] = plan_freq.get(t["chosen_plan"], 0) + 1
        if "gate_state" in t:
            gate_freq[t["gate_state"]] = gate_freq.get(t["gate_state"], 0) + 1

    # Stage cost averages (probe / reference / proxy / exec) if available
    probe_ratio = []
    for t in trials:
        if "stage_costs" in t:
            sc = t["stage_costs"]
            pc = sc.get("probe", 0.0) + sc.get("reference", 0.0) + sc.get("proxy", 0.0)
            probe_ratio.append(pc / max(1e-9, t["actual_total_cost"]))
        elif "actual_probe_cost" in t:
            probe_ratio.append(t["actual_probe_cost"] / max(1e-9, t["actual_total_cost"]))

    lcb_covs = [t["lcb_covered"] for t in trials if t.get("lcb_covered") is not None]

    return {
        "n_trials": len(trials),
        "mean_u": u_pt,
        "mean_u_ci": [u_lo, u_hi],
        "raw_regret": float(raw.mean()),
        "pen_regret_g1": pr_pt,
        "pen_regret_ci": [pr_lo, pr_hi],
        "viol_rate": v_pt,
        "viol_ci": [v_lo, v_hi],
        "budget_infeasible_rate": float(inf_b.mean()),
        "recall_infeasible_rate": float(inf_r.mean()),
        "cost_mape": float(mape.mean()),
        "mean_recall": float(rec.mean()),
        "mean_cost_ratio_b0_9b": float(cr.mean()),
        "mean_probe_share_of_total": float(np.mean(probe_ratio)) if probe_ratio else 0.0,
        "mean_n_probe": float(n_p.mean()),
        "lcb_empirical_coverage": float(np.mean(lcb_covs)) if lcb_covs else None,
        "plan_selection_freq": plan_freq,
        "gate_state_freq": gate_freq,
    }


def run_d2_regression(rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    td_b0 = {
        m: json.loads((SCALED_DIR / f"{m}_b0_scaled12.json").read_text(encoding="utf-8"))["queries"]
        for m in ("t_decision_1_2b", "t_decision_1_4b", "t_decision_1_9b")
    }
    td_ops = {
        m: json.loads((SCALED_DIR / f"{m}_ops.json").read_text(encoding="utf-8"))
        for m in ("t_decision_1_2b", "t_decision_1_4b", "t_decision_1_9b")
    }

    # Same 7 E10 D-confirm queries (explicitly labeled Development Regression!)
    reg_qids = E10_CONFIG["phase2_scaled_queries"]["d_confirm_queries"]
    # Budget grid normalized to B0_TDec9B (new主力!) covering ultra-tight 0.25x up to 1.50x (where 27B fits!)
    budget_fracs = [0.25, 0.45, 0.70, 1.00, 1.50]
    obj_names = ["balanced", "high_precision", "high_recall", "high_tp_reward"]
    n_repeats = 12

    # Preload both OracleRef and DeployableRef environments
    envs_oracle, envs_deploy, wls_v2, ys, c_b0s = {}, {}, {}, {}, {}
    for qid in reg_qids:
        eo, wv, y, _, cb = build_v3_and_v2_workloads(qid, rates, td_b0, td_ops, reference_mode="offline_oracle_y_true")
        ed, _, _, _, _ = build_v3_and_v2_workloads(qid, rates, td_b0, td_ops, reference_mode="local_reference_model")
        envs_oracle[qid] = eo
        envs_deploy[qid] = ed
        wls_v2[qid] = wv
        ys[qid] = y
        c_b0s[qid] = cb

    # Precompute Ex-Post Oracle (explicitly marked information advantage!)
    oracles: dict[tuple[str, str, float], dict[str, Any]] = {}
    for qid in reg_qids:
        for oname in obj_names:
            obj = E10_CONFIG["objectives"][oname]
            for bf in budget_fracs:
                oracles[(qid, oname, bf)] = v2_evaluate_oracle(wls_v2[qid], bf * c_b0s[qid], obj)

    method_trials: dict[str, list[dict[str, Any]]] = {
        "ExPost_Oracle": [],
        "V2_Frozen": [],
        "V2_UniformSeq": [],
        "V3_Adaptive_OracleRef": [],
        "V3_UniformSeq_OracleRef": [],
        "V3_Adaptive_Deployable": [],
        "V3_UniformSeq_Deployable": [],
        "FixedProbe_StrettoStyle": [],
        "Cascade_LOTUS_Style": [],
        "Fixed_TDec9B_Cal": [],
        "Fixed_TDec4B_Cal": [],
        "Fixed_TDec2B_Cal": [],
        "Fixed_Qwen27B_Cal": [],
    }

    cfg_v2_f = V2Config(name="V2_Frozen", probe_strategy="proxy_stratified", sequential=True, safety_margin=0.02, n_boot_draws=250)
    cfg_v2_u = V2Config(name="V2_UniformSeq", probe_strategy="uniform", sequential=True, safety_margin=0.02, n_boot_draws=250)
    cfg_stretto = V2Config(name="FixedProbe_StrettoStyle", probe_strategy="uniform", sequential=False, n_probe_init=100, n_probe_max=100, successive_elimination=False, safety_margin=0.02, n_boot_draws=250)

    cfg_v3_ad = OptimizerV3Config(name="V3_Adaptive", probe_mode="adaptive_gated", n_probe_stage1=20, n_probe_max=100, safety_margin=0.02, n_boot_draws=250)
    cfg_v3_un = OptimizerV3Config(name="V3_UniformSeq", probe_mode="uniform_seq", n_probe_stage1=30, n_probe_max=100, safety_margin=0.02, n_boot_draws=250)

    def run_fixed_model(wl: V2Workload, pname: str, b_abs: float, obj: dict[str, float], seed: int, orc_u: float) -> dict[str, Any]:
        rng = np.random.default_rng(seed)
        pl = wl.plans[pname]
        c_tot = float(pl.actual_cost.sum())
        c_b0 = float(wl.plans[wl.b0_plan_name].actual_cost.sum())
        p_idx = rng.choice(len(wl.y_true), size=min(40, len(wl.y_true) // 4), replace=False)
        cal = fit_platt(pl.probs[p_idx], wl.y_true[p_idx])
        pred = (apply_platt(pl.probs, cal) >= optimal_tau(obj)).astype(int)
        u = float(per_item_utility(wl.y_true, pred, obj).mean())
        pos = int(wl.y_true.sum())
        rec = float(((wl.y_true == 1) & (pred == 1)).sum() / pos) if pos > 0 else 1.0
        over = max(0.0, (c_tot - b_abs) / max(1e-9, c_b0))
        return {
            "qid": wl.qid, "chosen_plan": pname, "chosen_cal": "platt_tau", "n_probe": len(p_idx),
            "actual_u": u, "actual_recall": rec, "actual_total_cost": c_tot, "cost_ratio_b0": c_tot / max(1e-9, c_b0),
            "cost_mape": 0.0, "violated": bool(c_tot > b_abs + 1e-9), "overshoot_frac": over,
            "oracle_u": orc_u, "raw_regret": orc_u - u, "pen_regret_g1": (orc_u - u) + over,
        }

    t0 = time.perf_counter()
    for qid in reg_qids:
        wl = wls_v2[qid]
        eo = envs_oracle[qid]
        ed = envs_deploy[qid]
        y = ys[qid]
        cb = c_b0s[qid]
        for oname in obj_names:
            obj = E10_CONFIG["objectives"][oname]
            for bf in budget_fracs:
                b_abs = bf * cb
                orc = oracles[(qid, oname, bf)]
                orc_u = orc["utility"]
                method_trials["ExPost_Oracle"].append({
                    "qid": qid, "chosen_plan": orc["plan"], "chosen_cal": orc["cal_mode"], "n_probe": 0,
                    "actual_u": orc_u, "actual_recall": orc["recall"], "actual_total_cost": orc["cost"],
                    "cost_ratio_b0": orc["cost"] / cb, "cost_mape": 0.0, "violated": False,
                    "overshoot_frac": 0.0, "oracle_u": orc_u, "raw_regret": 0.0, "pen_regret_g1": 0.0,
                })
                for rep in range(n_repeats):
                    sd = derive_seed("e12_d2", qid, oname, f"{bf:.2f}", rep)

                    # V2 Frozen, V2 Uniform, Stretto
                    for mname, v2c in [("V2_Frozen", cfg_v2_f), ("V2_UniformSeq", cfg_v2_u), ("FixedProbe_StrettoStyle", cfg_stretto)]:
                        tr = run_v2_trial(wl, b_abs, obj, v2c, seed=sd)
                        tr["qid"] = qid
                        tr["cost_ratio_b0"] = tr["actual_total_cost"] / cb
                        tr["oracle_u"] = orc_u
                        tr["raw_regret"] = orc_u - tr["actual_u"]
                        tr["pen_regret_g1"] = tr["raw_regret"] + tr["overshoot_frac"]
                        method_trials[mname].append(tr)

                    # LOTUS cascade (2B -> 9B or BGE -> 9B)
                    # Temporarily alias B0_Qwen9B -> B0_TDec2B so run_special_baseline uses 2B->9B!
                    wl.plans["B0_Qwen9B"] = wl.plans["B0_TDec2B"]
                    tr_l = run_special_baseline("LOTUS_Style", wl, b_abs, obj, seed=sd, n_probe=60)
                    del wl.plans["B0_Qwen9B"]
                    tr_l["qid"] = qid
                    tr_l["oracle_u"] = orc_u
                    tr_l["raw_regret"] = orc_u - tr_l["actual_u"]
                    tr_l["pen_regret_g1"] = tr_l["raw_regret"] + tr_l["overshoot_frac"]
                    method_trials["Cascade_LOTUS_Style"].append(tr_l)

                    # V3 OracleRef & DeployableRef!
                    for mname, env_use, v3c in [
                        ("V3_Adaptive_OracleRef", eo, cfg_v3_ad),
                        ("V3_UniformSeq_OracleRef", eo, cfg_v3_un),
                        ("V3_Adaptive_Deployable", ed, cfg_v3_ad),
                        ("V3_UniformSeq_Deployable", ed, cfg_v3_un),
                    ]:
                        raw_o = run_optimizer_v3(env_use, b_abs, obj, v3c, seed=sd, c_b0_ref=cb)
                        ext = evaluate_trial_external(raw_o, y, obj, b_abs, cb, oracle_u=orc_u)
                        ext["qid"] = qid
                        method_trials[mname].append(ext)

                    # Fixed model baselines
                    for fm_name, pname in [
                        ("Fixed_TDec9B_Cal", "B0_TDec9B"),
                        ("Fixed_TDec4B_Cal", "B0_TDec4B"),
                        ("Fixed_TDec2B_Cal", "B0_TDec2B"),
                        ("Fixed_Qwen27B_Cal", "B0_Qwen27B"),
                    ]:
                        method_trials[fm_name].append(run_fixed_model(wl, pname, b_abs, obj, sd, orc_u))

    summary_main = {m: summarize_v3_v2_trials(ts, m) for m, ts in method_trials.items()}

    # Min-Recall Constrained mode (r_min=0.50) & Net-Utility mode (lambda=0.15) on balanced objective
    alt_modes: dict[str, Any] = {}
    for mode_tag, cfg_alt in [
        ("V3_MinRecall_050_Deployable", OptimizerV3Config(name="V3_MinRec", probe_mode="adaptive_gated", objective_mode="min_recall", min_recall=0.50, safety_margin=0.02, n_boot_draws=250)),
        ("V3_NetUtility_015_Deployable", OptimizerV3Config(name="V3_NetU", probe_mode="adaptive_gated", objective_mode="net_utility", lam_net=0.15, safety_margin=0.02, n_boot_draws=250)),
    ]:
        ts_alt = []
        for qid in reg_qids:
            ed, y, cb = envs_deploy[qid], ys[qid], c_b0s[qid]
            for bf in (0.45, 0.70, 1.00):
                b_abs = bf * cb
                orc = v2_evaluate_oracle(
                    wls_v2[qid], b_abs, OBJ_BAL,
                    objective_mode=cfg_alt.objective_mode, lam_net=cfg_alt.lam_net, min_recall=cfg_alt.min_recall,
                )
                for rep in range(8):
                    sd = derive_seed("e12_alt", mode_tag, qid, f"{bf:.2f}", rep)
                    ro = run_optimizer_v3(ed, b_abs, OBJ_BAL, cfg_alt, seed=sd, c_b0_ref=cb)
                    ext = evaluate_trial_external(ro, y, OBJ_BAL, b_abs, cb, objective_mode=cfg_alt.objective_mode, min_recall=cfg_alt.min_recall, oracle_u=orc["utility"])
                    ext["qid"] = qid
                    ts_alt.append(ext)
        alt_modes[mode_tag] = summarize_v3_v2_trials(ts_alt, mode_tag)

    # Sequential Coverage & Mis-Elimination Audit (specifically checking Join 2-way cluster dependence!)
    cov_audit = {}
    for qid in ("Q023", "Q068", "Q070", "Q072"):
        eo, y, cb = envs_oracle[qid], ys[qid], c_b0s[qid]
        orc = oracles[(qid, "balanced", 0.70)]
        cov_hits = 0
        mis_elim = 0
        n_aud = 25
        for rep in range(n_aud):
            sd = derive_seed("cov_aud", qid, rep)
            ro = run_optimizer_v3(eo, 0.70 * cb, OBJ_BAL, cfg_v3_ad, seed=sd, c_b0_ref=cb)
            ext = evaluate_trial_external(ro, y, OBJ_BAL, 0.70 * cb, cb, oracle_u=orc["utility"])
            if ext["lcb_covered"]:
                cov_hits += 1
            if ro["chosen_plan"] != orc["plan"] and ext["raw_regret"] > 0.02:
                mis_elim += 1
        cov_audit[qid] = {
            "n_trials": n_aud,
            "nominal_lcb_target": 0.90,
            "empirical_lcb_coverage": cov_hits / n_aud,
            "regret_gt_002_rate": mis_elim / n_aud,
            "note": "Empirical sequential policy (repeated peeking + elimination + Join right-entity dependence -> no formal anytime coverage guarantee).",
        }

    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "queries_development_regression": reg_qids,
        "budget_fracs_of_TDec9B": budget_fracs,
        "objectives": obj_names,
        "n_repeats": n_repeats,
        "main_budget_constrained": summary_main,
        "alternative_objective_modes": alt_modes,
        "sequential_coverage_audit": cov_audit,
    }


# ---------------------------------------------------------------------------
# D3: Heterogeneous Local + Cloud (gemini-decision-1) Price-Sensitivity Extension
# ---------------------------------------------------------------------------

def run_d3_cloud_extension(rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Using protocol-consistent cached Phase 1 D-confirm outputs across all 10 queries,
    compare Local-only pool ({TDec-2B, TDec-4B, TDec-9B, Qwen27B}) vs Local+Cloud (+ gemini-decision-1)
    under cloud price multipliers {0.5x, 1.0x, 2.0x, 4.0x, 8.0x} with FULL API deployment cost billed!
    """
    p1_cat = json.loads((RUN_DIR / "phase_a_catalog_summary.json").read_text(encoding="utf-8"))
    cap = p1_cat["capability_phase1_dconfirm"]
    cost_rows = {r["model_tag"]: r for r in p1_cat["cost_catalog"]}

    local_models = ["t_decision_1_2b", "t_decision_1_4b", "t_decision_1_9b", "qwen38_27b_nonthink"]
    cloud_model = "gemini_dm"

    def pareto_frontier(points: list[dict[str, Any]]) -> list[dict[str, Any]]:
        pts = sorted(points, key=lambda x: x["usd_1k"])
        front = []
        best_u = -1e9
        for p in pts:
            if p["u_bal_platt"] > best_u + 1e-9:
                front.append(p)
                best_u = p["u_bal_platt"]
        return front

    local_pts = []
    for m in local_models:
        if m in cap and m in cost_rows:
            local_pts.append({
                "model": m,
                "usd_1k": cost_rows[m]["usd_per_1k_join_eff_150"],
                "u_bal_raw": cap[m]["l2_classifier_summary"]["objectives"]["balanced"]["mean_u_raw"],
                "u_bal_platt": cap[m]["l2_classifier_summary"]["objectives"]["balanced"]["mean_u_platt"],
                "auc": cap[m]["l2_classifier_summary"]["mean_auc"],
            })

    cloud_base_usd = cost_rows[cloud_model]["usd_per_1k_join_eff_150"]
    cloud_u_raw = cap[cloud_model]["l2_classifier_summary"]["objectives"]["balanced"]["mean_u_raw"]
    cloud_u_platt = cap[cloud_model]["l2_classifier_summary"]["objectives"]["balanced"]["mean_u_platt"]
    cloud_auc = cap[cloud_model]["l2_classifier_summary"]["mean_auc"]

    sweep = []
    for cm in [0.5, 1.0, 2.0, 4.0, 8.0]:
        c_pt = {
            "model": f"gemini_dm (x{cm})",
            "usd_1k": round(cloud_base_usd * cm, 5),
            "u_bal_raw": cloud_u_raw,
            "u_bal_platt": cloud_u_platt,
            "auc": cloud_auc,
        }
        front_platt = pareto_frontier(local_pts + [c_pt])
        # Also check RAW uncalibrated Pareto frontier (where Gemini's strong raw calibration may enter!)
        pts_raw = sorted(local_pts + [c_pt], key=lambda x: x["usd_1k"])
        front_raw = []
        bu = -1e9
        for p in pts_raw:
            if p["u_bal_raw"] > bu + 1e-9:
                front_raw.append(p["model"])
                bu = p["u_bal_raw"]
        sweep.append({
            "cloud_price_mult": cm,
            "cloud_usd_1k": c_pt["usd_1k"],
            "cloud_on_platt_pareto": any("gemini" in x["model"] for x in front_platt),
            "platt_pareto_models": [x["model"] for x in front_platt],
            "cloud_on_raw_pareto": any("gemini" in m for m in front_raw),
            "raw_pareto_models": front_raw,
        })

    return {
        "local_points_phase1_dconfirm": local_pts,
        "cloud_point_base": {"model": cloud_model, "usd_1k": cloud_base_usd, "u_bal_raw": cloud_u_raw, "u_bal_platt": cloud_u_platt, "auc": cloud_auc},
        "cloud_price_sensitivity_pareto": sweep,
        "note": "Replay charges full cloud API deployment cost ($0.10/1M input x mult); zero incremental live cloud tokens consumed.",
    }


def main() -> None:
    t0 = time.perf_counter()
    rates = load_cost_rates()
    # Add Qwen3.8-27B measured rate if bench_qwen38_27b.json exists
    b27_p = RUN_DIR / "bench_qwen38_27b.json"
    if b27_p.exists():
        b27 = json.loads(b27_p.read_text(encoding="utf-8"))
        j = b27.get("radix_warm_join_q064") or b27["cache_cold_join_q064"]
        f = b27.get("radix_warm_filter_q047") or b27["cache_cold_filter_q047"]
        rates["qwen38_27b_nonthink"] = {
            "ms_per_tok_join": j["median_gpu_ms_per_op"] / max(1.0, j["mean_prompt_tokens"]),
            "ms_per_tok_filter": f["median_gpu_ms_per_op"] / max(1.0, f["mean_prompt_tokens"]),
        }

    d1 = run_d1_composite_ablations(rates)
    d2 = run_d2_regression(rates)
    d3 = run_d3_cloud_extension(rates)

    out = {
        "created_utc": utc_now(),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "D1_composite_ablations": d1,
        "D2_v3_vs_v2_regression": d2,
        "D3_cloud_heterogeneous_extension": d3,
    }
    out_path = RUN_DIR / "phase_d_dag_and_v3_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase D DONE in {out['total_wall_s']}s] -> {out_path}")
    print("\n=== D2 MAIN REGRESSION SUMMARY (7 D-confirm x 5 budgets x 4 objs x 12 seeds) ===")
    for m, s in d2["main_budget_constrained"].items():
        print(
            f"  {m:<26} | U={s['mean_u']:+.4f} | penReg={s['pen_regret_g1']:.4f} | viol={s['viol_rate']*100:5.1f}% "
            f"| MAPE={s['cost_mape']*100:5.1f}% | cost/9B={s['mean_cost_ratio_b0_9b']:.3f}x | n_p={s['mean_n_probe']:4.1f}"
        )


if __name__ == "__main__":
    main()
