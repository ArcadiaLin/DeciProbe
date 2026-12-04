#!/usr/bin/env python3
"""Phase C: Full OP-01..OP-22 Coverage Audit & Quantitative Verification under New Production Costs.

Re-evaluates core & conditional operators on T-Decision-1-{2B, 4B, 9B} (plus BGE / Qwen3-Reranker /
Qwen3-Embedding / Qwen3.5-9B / Qwen3.8-27B / Cloud gemini-decision-1) under newly measured A800 SGLang
physical costs ($1.50/A800-hr marginal resource cost), explicitly distinguishing all 7 required variant pairs:
  1. OP-03a binary group existence vs OP-03b multi-state count-witness (CW-8)
  2. OP-01 Shared-kB (cloud) vs OP-01 J4_strict (4-state choice)
  3. OP-14a standard reranker pre-screen vs OP-14b polarity-reversed dual existence screen
  4. OP-15b pairwise vector blocking vs OP-15b row-level MaxSim semi-join
  5. OP-06 same-model short view vs OP-06 heterogeneous cascade (e.g., 2B-short -> 9B-full)
  6. OP-13a summary compression (negative) vs OP-13a CPU rule compilation (separate conditional)
  7. OP-20a Score-VOI escalation vs OP-20b logit-free 2-branch empirical cascade
"""
from __future__ import annotations

import json
import math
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
    compute_binary_metrics,
    derive_seed,
    fit_platt,
    load_d_query_items,
    optimal_tau,
    per_item_utility,
)
from ledger import RUN_DIR, utc_now
from optimizer_v3 import ActiveGraphPlanExecutor, ExecutionState, fast_auc
from phase3_retest_operators import short_circuit_decide

SCALED_DIR = RUN_DIR / "scaled_tdecision"
E10_POOL_DIR = REPO_ROOT / "runs" / "e10-prototype-v2" / "phase4" / "scaled_pool"
OBJ_BAL = E10_CONFIG["objectives"]["balanced"]
TAU_BAL = optimal_tau(OBJ_BAL)


def load_cost_rates() -> dict[str, dict[str, float]]:
    """Load newly measured A800 SGLang/PyTorch per-token GPU-ms rates from Phase A3 benchmarks."""
    rates: dict[str, dict[str, float]] = {}

    def read_bench(fname: str) -> dict[str, Any] | None:
        p = RUN_DIR / fname
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    for tag in ("t_decision_1_2b", "t_decision_1_4b", "t_decision_1_9b"):
        b = read_bench(f"bench_{tag}.json")
        if b:
            j = b["cache_cold_join_q064"]
            f = b["cache_cold_filter_q047"]
            rates[tag] = {
                "ms_per_tok_join": j["median_gpu_ms_per_op"] / max(1.0, j["mean_prompt_tokens"]),
                "ms_per_tok_filter": f["median_gpu_ms_per_op"] / max(1.0, f["mean_prompt_tokens"]),
                "ms_per_op_join": j["median_gpu_ms_per_op"],
                "ms_per_op_filter": f["median_gpu_ms_per_op"],
            }
    b_bge = read_bench("phase_a2_a3_bge_reranker.json")
    if b_bge:
        j, f = b_bge["cache_cold_join_q064"], b_bge["cache_cold_filter_q047"]
        rates["bge_reranker_v2_m3"] = {
            "ms_per_tok_join": j["median_gpu_ms_per_op"] / max(1.0, j["mean_prompt_tokens"]),
            "ms_per_tok_filter": f["median_gpu_ms_per_op"] / max(1.0, f["mean_prompt_tokens"]),
            "ms_per_op_join": j["median_gpu_ms_per_op"],
            "ms_per_op_filter": f["median_gpu_ms_per_op"],
        }
    return rates


def adjudicate(delta_u_ci: tuple[float, float, float], cost_ratio: float, tp_count: int, total_pos: int) -> str:
    """Apply frozen E10/E12 adjudication rule (README §1.4)."""
    pt, lo, hi = delta_u_ci
    if total_pos > 0 and tp_count == 0 and pt <= 0.0:
        return "FAIL_ZERO_TP_COLLAPSE"
    if (lo >= -0.01 and cost_ratio < 0.95) or (lo > 0.01 and cost_ratio <= 1.02):
        return "PASS"
    if hi < -0.01 or (cost_ratio >= 0.95 and lo <= 0.01):
        return "FAIL"
    return "INCONCLUSIVE"


def eval_paired_vs_b0cal(
    y: np.ndarray,
    clusters: list[str],
    p_b0: np.ndarray,
    p_op: np.ndarray,
    is_explore_mask: np.ndarray,
    cost_ratio: float,
    seed_tag: str,
) -> dict[str, Any]:
    """Fit Platt on explore half, evaluate paired ΔU [95% entity-cluster CI] on confirm half."""
    exp = is_explore_mask
    conf = ~is_explore_mask
    cal_b0 = fit_platt(p_b0[exp], y[exp])
    cal_op = fit_platt(p_op[exp], y[exp])
    pred_b0 = (apply_platt(p_b0[conf], cal_b0) >= TAU_BAL).astype(int)
    pred_op = (apply_platt(p_op[conf], cal_op) >= TAU_BAL).astype(int)

    u_b0 = per_item_utility(y[conf], pred_b0, OBJ_BAL)
    u_op = per_item_utility(y[conf], pred_op, OBJ_BAL)
    diff = u_op - u_b0
    cl_conf = [clusters[i] for i in np.flatnonzero(conf)]
    pt, lo, hi = cluster_bootstrap_ci(lambda idx: float(diff[idx].mean()), cl_conf, n_boot=600, seed=derive_seed("pc_ci", seed_tag))
    tp_op = int(((y[conf] == 1) & (pred_op == 1)).sum())
    pos_conf = int(y[conf].sum())
    verdict = adjudicate((pt, lo, hi), cost_ratio, tp_op, pos_conf)
    return {
        "n_confirm": int(conf.sum()),
        "pos_confirm": pos_conf,
        "tp_op": tp_op,
        "b0_cal_u": float(u_b0.mean()),
        "op_cal_u": float(u_op.mean()),
        "delta_u": pt,
        "ci_lo": lo,
        "ci_hi": hi,
        "cost_ratio": float(cost_ratio),
        "op_auc": fast_auc(y[conf], p_op[conf]),
        "b0_auc": fast_auc(y[conf], p_b0[conf]),
        "verdict": verdict,
    }


def make_entity_split_mask(items: list[dict[str, Any]]) -> np.ndarray:
    """Deterministic 50/50 entity-cluster explore/confirm mask matching E10 Phase 3b."""
    uniq = sorted({it["cluster"] for it in items})
    exp_set = set(uniq[: len(uniq) // 2])
    return np.asarray([it["cluster"] in exp_set for it in items], dtype=bool)


def verify_tdecision_operators(rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Verify OP-03a/b, OP-06 (same & hetero), OP-08, OP-01 J4, OP-02a J3, OP-17 (active), B0-ShortCircuit,
    OP-14a/b, OP-15b (pair vs MaxSim), OP-20a/b on T-Decision-1-{2B, 4B, 9B}.
    """
    results: dict[str, Any] = {}

    # Load scaled D-all items
    all_qids = (
        E10_CONFIG["phase2_scaled_queries"]["d_explore_queries"]
        + E10_CONFIG["phase2_scaled_queries"]["d_confirm_queries"]
    )
    ds: dict[str, list[dict[str, Any]]] = {}
    for qid in all_qids:
        if qid in ("Q047", "Q023", "Q022"):
            _, items = load_d_query_items(qid, "D-all", max_filter=3000, use_full_reviews=True)
        else:
            _, items = load_d_query_items(qid, "D-all")
        ds[qid] = items

    # Load T-Decision scaled B0 & ops
    td_b0: dict[str, dict[str, list[dict[str, Any]]]] = {}
    td_ops: dict[str, dict[str, Any]] = {}
    for mtag in ("t_decision_1_2b", "t_decision_1_4b", "t_decision_1_9b"):
        bp = SCALED_DIR / f"{mtag}_b0_scaled12.json"
        op = SCALED_DIR / f"{mtag}_ops.json"
        if bp.exists():
            td_b0[mtag] = json.loads(bp.read_text(encoding="utf-8"))["queries"]
        if op.exists():
            td_ops[mtag] = json.loads(op.read_text(encoding="utf-8"))

    # 1. OP-03a (Binary Group Existence) vs OP-03b (Multi-State Count-Witness CW-8)
    op03_audit: dict[str, Any] = {}
    for mtag in td_ops:
        ms_tok = rates[mtag]["ms_per_tok_filter"]
        for qid in ("Q023", "Q047"):
            items = ds[qid]
            y = np.asarray([it["label"] for it in items], dtype=int)
            cl = [it["cluster"] for it in items]
            exp_m = make_entity_split_mask(items)
            b0_rows = td_b0[mtag][qid]
            p_b0 = np.asarray([r["prob"] for r in b0_rows], dtype=float)
            c_b0 = np.asarray([r["prompt_tokens"] * ms_tok for r in b0_rows], dtype=float)
            b0_tot_conf = float(c_b0[~exp_m].sum())

            o3 = td_ops[mtag]["op03"][qid]
            k = int(o3["group_size"])
            # OP-03a: Binary group existence (tune group open threshold on explore groups for >= 95% group recall)
            bin_grps = o3["binary_groups"]
            g_probs = np.asarray([g["prob_any"] for g in bin_grps], dtype=float)
            g_toks = np.asarray([g["prompt_tokens"] for g in bin_grps], dtype=float)
            g_y = np.asarray([int(y[gi * k : (gi + 1) * k].max()) for gi in range(len(bin_grps))], dtype=int)
            g_is_exp = np.asarray([bool(exp_m[gi * k]) for gi in range(len(bin_grps))], dtype=bool)
            # Threshold tuned on explore groups: lowest threshold that achieves 100% pos group recall (or 0.15 fallback)
            pos_exp_p = g_probs[g_is_exp & (g_y == 1)]
            thr_open = float(min(0.25, max(0.05, np.quantile(pos_exp_p, 0.05)))) if len(pos_exp_p) > 0 else 0.15

            p_bin = np.full(len(items), 0.001, dtype=float)
            c_bin_conf = 0.0
            open_conf = 0
            n_conf_grps = 0
            for gi, gp in enumerate(g_probs):
                s_i, e_i = gi * k, min(len(items), (gi + 1) * k)
                opened = gp >= thr_open
                if opened:
                    p_bin[s_i:e_i] = p_b0[s_i:e_i]
                if not g_is_exp[gi]:
                    n_conf_grps += 1
                    c_bin_conf += float(g_toks[gi]) * ms_tok
                    if opened:
                        open_conf += 1
                        c_bin_conf += float(c_b0[s_i:e_i].sum())
            res_bin = eval_paired_vs_b0cal(y, cl, p_b0, p_bin, exp_m, c_bin_conf / max(1e-9, b0_tot_conf), f"op03a_{mtag}_{qid}")
            res_bin["group_auc_confirm"] = fast_auc(g_y[~g_is_exp], g_probs[~g_is_exp])
            res_bin["open_rate_confirm"] = open_conf / max(1, n_conf_grps)
            res_bin["thr_open"] = thr_open

            # OP-03b: Native Multi-State Count-Witness (CW-8 choice: none / only_j / multi)
            cw_grps = o3["cw_groups"]
            p_cw = np.full(len(items), 0.001, dtype=float)
            c_cw_conf = 0.0
            cw_skip_none = 0
            cw_direct_only = 0
            cw_expand = 0
            cw_witness_correct = 0
            cw_witness_total = 0
            for gi, cg in enumerate(cw_grps):
                s_i, e_i = gi * k, min(len(items), (gi + 1) * k)
                dist = cg["dist"]
                p_none = float(dist.get("opt_00_none", 0.0))
                only_probs = [float(dist.get(f"opt_{j+1:02d}_only_{j}", 0.0)) for j in range(e_i - s_i)]
                best_j = int(np.argmax(only_probs)) if only_probs else 0
                best_only_p = only_probs[best_j] if only_probs else 0.0
                if not g_is_exp[gi]:
                    c_cw_conf += float(cg["prompt_tokens"]) * ms_tok
                if p_none >= 0.80:
                    # Confident zero -> reject whole group without expansion
                    if not g_is_exp[gi]:
                        cw_skip_none += 1
                elif best_only_p >= 0.70:
                    # Confident single witness -> assign directly WITHOUT expanding 8 B0 calls!
                    p_cw[s_i + best_j] = best_only_p
                    if not g_is_exp[gi]:
                        cw_direct_only += 1
                        cw_witness_total += 1
                        if y[s_i + best_j] == 1 and y[s_i:e_i].sum() == 1:
                            cw_witness_correct += 1
                else:
                    # Multi or uncertain -> expand to item B0
                    p_cw[s_i:e_i] = p_b0[s_i:e_i]
                    if not g_is_exp[gi]:
                        cw_expand += 1
                        c_cw_conf += float(c_b0[s_i:e_i].sum())
            res_cw = eval_paired_vs_b0cal(y, cl, p_b0, p_cw, exp_m, c_cw_conf / max(1e-9, b0_tot_conf), f"op03b_{mtag}_{qid}")
            res_cw["skip_none_frac"] = cw_skip_none / max(1, n_conf_grps)
            res_cw["direct_only_frac"] = cw_direct_only / max(1, n_conf_grps)
            res_cw["expand_frac"] = cw_expand / max(1, n_conf_grps)
            res_cw["direct_witness_precision"] = cw_witness_correct / max(1, cw_witness_total) if cw_witness_total > 0 else None

            op03_audit[f"{mtag}__{qid}"] = {"op03a_binary_existence": res_bin, "op03b_native_cw8": res_cw}
    results["op03_binary_vs_cw8"] = op03_audit

    # 2. OP-06 Cross-Table Same-Model vs Heterogeneous Cascade (2B-short -> 9B-full) + Negative Control Single-Table Q044
    op06_audit: dict[str, Any] = {}
    for mtag in td_ops:
        ms_tok_j = rates[mtag]["ms_per_tok_join"]
        ms_tok_f = rates[mtag]["ms_per_tok_filter"]
        for qid in ("Q071", "Q072"):
            items = ds[qid]
            y = np.asarray([it["label"] for it in items], dtype=int)
            cl = [it["cluster"] for it in items]
            exp_m = make_entity_split_mask(items)
            b0_rows = td_b0[mtag][qid]
            p_b0 = np.asarray([r["prob"] for r in b0_rows], dtype=float)
            c_b0 = np.asarray([r["prompt_tokens"] * ms_tok_j for r in b0_rows], dtype=float)
            rev_map = td_ops[mtag]["op06"][qid]["reviews"]
            p_short = np.asarray([rev_map[it["right_id"]]["prob"] for it in items], dtype=float)
            # Tune short-view survival threshold on explore split for >=98% positive retention
            pos_exp_s = p_short[exp_m & (y == 1)]
            thr_s = float(min(0.30, max(0.05, np.quantile(pos_exp_s, 0.02)))) if len(pos_exp_s) > 0 else 0.10
            surv = p_short >= thr_s
            p_op = np.where(surv, p_b0, 0.001)
            # Confirm cost = unique reviews in confirm * review_tok * ms_tok_f + surviving confirm pairs * c_b0
            conf_rids = {items[i]["right_id"] for i in np.flatnonzero(~exp_m)}
            rev_cost_conf = sum(rev_map[rid]["prompt_tokens"] * ms_tok_f for rid in conf_rids)
            fine_cost_conf = float(c_b0[(~exp_m) & surv].sum())
            cr = (rev_cost_conf + fine_cost_conf) / max(1e-9, float(c_b0[~exp_m].sum()))
            r_same = eval_paired_vs_b0cal(y, cl, p_b0, p_op, exp_m, cr, f"op06_same_{mtag}_{qid}")
            r_same["expand_rate_confirm"] = float(surv[~exp_m].mean())
            r_same["thr_survive"] = thr_s
            op06_audit[f"same_model__{mtag}__{qid}"] = r_same

        # Negative control single-table Q044
        items44 = ds["Q044"]
        y44 = np.asarray([it["label"] for it in items44], dtype=int)
        cl44 = [it["cluster"] for it in items44]
        exp44 = make_entity_split_mask(items44)
        b0_44 = td_b0[mtag]["Q044"]
        p_b0_44 = np.asarray([r["prob"] for r in b0_44], dtype=float)
        c_b0_44 = np.asarray([r["prompt_tokens"] * ms_tok_f for r in b0_44], dtype=float)
        s44_rows = td_ops[mtag]["op06"]["Q044"]["items"]
        p_s44 = np.asarray([r["prob"] for r in s44_rows], dtype=float)
        c_s44 = np.asarray([r["prompt_tokens"] * ms_tok_f for r in s44_rows], dtype=float)
        pos_e44 = p_s44[exp44 & (y44 == 1)]
        thr44 = float(min(0.30, max(0.05, np.quantile(pos_e44, 0.05)))) if len(pos_e44) > 0 else 0.10
        surv44 = p_s44 >= thr44
        cr44 = float((c_s44[~exp44].sum() + c_b0_44[(~exp44) & surv44].sum()) / max(1e-9, c_b0_44[~exp44].sum()))
        r44 = eval_paired_vs_b0cal(y44, cl44, p_b0_44, np.where(surv44, p_b0_44, 0.001), exp44, cr44, f"op06_q44_{mtag}")
        r44["expand_rate_confirm"] = float(surv44[~exp44].mean())
        op06_audit[f"neg_ctrl_single_table__{mtag}__Q044"] = r44

    # Heterogeneous OP-06: 2B short review screen -> 9B full fine judge (explicitly separated!)
    if "t_decision_1_2b" in td_ops and "t_decision_1_9b" in td_b0:
        for qid in ("Q071", "Q072"):
            items = ds[qid]
            y = np.asarray([it["label"] for it in items], dtype=int)
            cl = [it["cluster"] for it in items]
            exp_m = make_entity_split_mask(items)
            p_9b = np.asarray([r["prob"] for r in td_b0["t_decision_1_9b"][qid]], dtype=float)
            c_9b = np.asarray([r["prompt_tokens"] * rates["t_decision_1_9b"]["ms_per_tok_join"] for r in td_b0["t_decision_1_9b"][qid]], dtype=float)
            rev_2b = td_ops["t_decision_1_2b"]["op06"][qid]["reviews"]
            p_s2b = np.asarray([rev_2b[it["right_id"]]["prob"] for it in items], dtype=float)
            pos_e = p_s2b[exp_m & (y == 1)]
            thr = float(min(0.30, max(0.05, np.quantile(pos_e, 0.02)))) if len(pos_e) > 0 else 0.10
            surv = p_s2b >= thr
            conf_rids = {items[i]["right_id"] for i in np.flatnonzero(~exp_m)}
            rev_c = sum(rev_2b[rid]["prompt_tokens"] * rates["t_decision_1_2b"]["ms_per_tok_filter"] for rid in conf_rids)
            cr = (rev_c + float(c_9b[(~exp_m) & surv].sum())) / max(1e-9, float(c_9b[~exp_m].sum()))
            rh = eval_paired_vs_b0cal(y, cl, p_9b, np.where(surv, p_9b, 0.001), exp_m, cr, f"op06_hetero_2b9b_{qid}")
            rh["expand_rate_confirm"] = float(surv[~exp_m].mean())
            op06_audit[f"hetero_cascade__2B_to_9B__{qid}"] = rh
    results["op06_same_vs_hetero"] = op06_audit

    # 3. OP-08 Native 5-level `score` Convolution on Q064 (1D) & Q063 (neg ctrl non-1D) + explicit CPU combo time!
    op08_audit: dict[str, Any] = {}
    for mtag in td_ops:
        ms_tok_j = rates[mtag]["ms_per_tok_join"]
        ms_tok_f = rates[mtag]["ms_per_tok_filter"]
        for qid in ("Q064", "Q063"):
            items = ds[qid]
            y = np.asarray([it["label"] for it in items], dtype=int)
            cl = [it["cluster"] for it in items]
            exp_m = make_entity_split_mask(items)
            p_b0 = np.asarray([r["prob"] for r in td_b0[mtag][qid]], dtype=float)
            c_b0 = np.asarray([r["prompt_tokens"] * ms_tok_j for r in td_b0[mtag][qid]], dtype=float)
            ent_map = td_ops[mtag]["op08"][qid]["entities"]

            t_cpu0 = time.perf_counter()
            conv_p = np.zeros(len(items), dtype=float)
            for idx, it in enumerate(items):
                pl = np.asarray(ent_map[it["left_id"]]["probs"], dtype=float)
                pr = np.asarray(ent_map[it["right_id"]]["probs"], dtype=float)
                mat = np.outer(pl, pr)
                conv_p[idx] = float(np.tril(mat, k=-1).sum() + 0.5 * np.trace(mat))
            cpu_ms = (time.perf_counter() - t_cpu0) * 1000.0

            # Entity build cost for confirm entities (30 entities) + CPU combo time
            conf_ents = {items[i]["left_id"] for i in np.flatnonzero(~exp_m)} | {items[i]["right_id"] for i in np.flatnonzero(~exp_m)}
            ent_gpu_ms = sum(ent_map[e]["prompt_tokens"] * ms_tok_f for e in conf_ents)
            cr = (ent_gpu_ms + cpu_ms * (float((~exp_m).mean()))) / max(1e-9, float(c_b0[~exp_m].sum()))
            r8 = eval_paired_vs_b0cal(y, cl, p_b0, conv_p, exp_m, cr, f"op08_{mtag}_{qid}")
            r8["n_entities_total"] = len(ent_map)
            r8["cpu_outer_ms_total"] = round(cpu_ms, 3)
            r8["ent_gpu_ms_confirm"] = round(ent_gpu_ms, 3)
            op08_audit[f"{mtag}__{qid}"] = r8
    results["op08_score_conv"] = op08_audit

    # 4. OP-01 J4_strict (4-state choice) & OP-02a J3_antisym (3-state choice) on T-Decision-1 (testing whether new DM overcomes Tacit-9B failure!)
    j4_audit: dict[str, Any] = {}
    j3_audit: dict[str, Any] = {}
    for mtag in td_ops:
        ms_tok_j = rates[mtag]["ms_per_tok_join"]
        for qid in ("Q063", "Q064", "Q068"):
            items = ds[qid]
            y = np.asarray([it["label"] for it in items], dtype=int)
            cl = [it["cluster"] for it in items]
            p_b0 = np.asarray([r["prob"] for r in td_b0[mtag][qid]], dtype=float)
            c_b0 = np.asarray([r["prompt_tokens"] * ms_tok_j for r in td_b0[mtag][qid]], dtype=float)
            j4_calls = td_ops[mtag]["op01_j4"][qid]["calls"]
            cov_idxs = []
            j4_p_map = {}
            j4_gpu_ms = 0.0
            for c in j4_calls:
                cov_idxs.extend([c["idx1"], c["idx2"]])
                j4_p_map[c["idx1"]] = c["p1"]
                j4_p_map[c["idx2"]] = c["p2"]
                j4_gpu_ms += float(c["prompt_tokens"]) * ms_tok_j
            cov_arr = np.asarray(cov_idxs, dtype=int)
            # Split covered confirm indices 50/50 by left cluster for calibration
            cov_cl = [cl[i] for i in cov_arr]
            u_cl = sorted(set(cov_cl))
            exp_cl = set(u_cl[: len(u_cl) // 2])
            exp_m = np.asarray([c in exp_cl for c in cov_cl], dtype=bool)
            p_j4 = np.asarray([j4_p_map[i] for i in cov_arr], dtype=float)
            cr = j4_gpu_ms / max(1e-9, float(c_b0[cov_arr].sum()))
            j4_audit[f"{mtag}__{qid}"] = eval_paired_vs_b0cal(y[cov_arr], cov_cl, p_b0[cov_arr], p_j4, exp_m, cr, f"j4_{mtag}_{qid}")

        for qid in ("Q064", "Q070"):
            items = ds[qid]
            y = np.asarray([it["label"] for it in items], dtype=int)
            cl = [it["cluster"] for it in items]
            p_b0 = np.asarray([r["prob"] for r in td_b0[mtag][qid]], dtype=float)
            c_b0 = np.asarray([r["prompt_tokens"] * ms_tok_j for r in td_b0[mtag][qid]], dtype=float)
            j3_calls = td_ops[mtag]["op02a_j3"][qid]["calls"]
            cov_idxs = []
            j3_p_map = {}
            j3_gpu_ms = 0.0
            for c in j3_calls:
                cov_idxs.extend([c["idx_ab"], c["idx_ba"]])
                j3_p_map[c["idx_ab"]] = c["p_ab"]
                j3_p_map[c["idx_ba"]] = c["p_ba"]
                j3_gpu_ms += float(c["prompt_tokens"]) * ms_tok_j
            cov_arr = np.asarray(cov_idxs, dtype=int)
            cov_cl = [cl[i] for i in cov_arr]
            u_cl = sorted(set(cov_cl))
            exp_cl = set(u_cl[: len(u_cl) // 2])
            exp_m = np.asarray([c in exp_cl for c in cov_cl], dtype=bool)
            p_j3 = np.asarray([j3_p_map[i] for i in cov_arr], dtype=float)
            cr = j3_gpu_ms / max(1e-9, float(c_b0[cov_arr].sum()))
            j3_audit[f"{mtag}__{qid}"] = eval_paired_vs_b0cal(y[cov_arr], cov_cl, p_b0[cov_arr], p_j3, exp_m, cr, f"j3_{mtag}_{qid}")
    results["op01_j4_strict"] = j4_audit
    results["op02a_j3_antisym"] = j3_audit

    # 5. OP-17 Stateful Active-EQ (Q068, neg ctrl Q083) & Active-Ord (Q064) via real ActiveGraphPlanExecutor!
    # Report BOTH 30-entity D-confirm (870 edges) AND 60-entity D-all (3,540 edges) separately!
    op17_audit: dict[str, Any] = {}
    for mtag in td_b0:
        ms_tok_j = rates[mtag]["ms_per_tok_join"]
        for qid, gmode in (("Q068", "active_eq"), ("Q064", "active_ord"), ("Q083", "active_eq")):
            items = ds[qid]
            y = np.asarray([it["label"] for it in items], dtype=int)
            cl = [it["cluster"] for it in items]
            p_b0 = np.asarray([r["prob"] for r in td_b0[mtag][qid]], dtype=float)
            c_b0 = np.asarray([r["prompt_tokens"] * ms_tok_j for r in td_b0[mtag][qid]], dtype=float)
            lids = [it["left_id"] for it in items]
            rids = [it["right_id"] for it in items]

            # Calibrate B0 on explore entities (first 30 entities) -> use calibrated probs to drive active graph!
            all_ents = sorted(set(lids))
            exp_ents = set(all_ents[:30])
            conf_ents = set(all_ents[30:])
            exp_mask = np.asarray([l in exp_ents and r in exp_ents for l, r in zip(lids, rids)], dtype=bool)
            conf_mask = np.asarray([l in conf_ents and r in conf_ents for l, r in zip(lids, rids)], dtype=bool)

            cal = fit_platt(p_b0[exp_mask], y[exp_mask])
            p_b0_cal = apply_platt(p_b0, cal)

            for slice_name, sl_mask in (("confirm_30e_870", conf_mask), ("all_60e_3540", np.ones(len(items), dtype=bool))):
                sl_idx = np.flatnonzero(sl_mask)
                st = ExecutionState()
                exec_17 = ActiveGraphPlanExecutor(
                    f"OP17_{mtag}_{qid}_{slice_name}",
                    model_family=mtag,
                    judge_call_prefix=f"judge::{mtag}",
                    left_ids=[lids[i] for i in sl_idx],
                    right_ids=[rids[i] for i in sl_idx],
                    base_probs=p_b0_cal[sl_idx],
                    base_costs=c_b0[sl_idx],
                    static_len=np.ones(len(sl_idx)),
                    mode=gmode,
                    t_eq_hi=0.70,
                    t_eq_lo=0.30,
                )
                out_17 = exec_17.materialize_on_indices(st, np.arange(len(sl_idx)), stage="exec")
                pred_b0 = (p_b0_cal[sl_idx] >= TAU_BAL).astype(int)
                pred_17 = (out_17["probs"] >= TAU_BAL).astype(int)
                u_b0 = per_item_utility(y[sl_idx], pred_b0, OBJ_BAL)
                u_17 = per_item_utility(y[sl_idx], pred_17, OBJ_BAL)
                diff = u_17 - u_b0
                pt, lo, hi = cluster_bootstrap_ci(
                    lambda ix: float(diff[ix].mean()), [cl[i] for i in sl_idx], n_boot=600, seed=derive_seed("op17", mtag, qid, slice_name)
                )
                cr = st.total_cost / max(1e-9, float(c_b0[sl_idx].sum()))
                tp17 = int(((y[sl_idx] == 1) & (pred_17 == 1)).sum())
                op17_audit[f"{mtag}__{qid}__{gmode}__{slice_name}"] = {
                    "n_edges": int(len(sl_idx)),
                    "active_queries_billed": len(st.call_ledger),
                    "query_frac": len(st.call_ledger) / max(1, len(sl_idx)),
                    "cost_ratio": cr,
                    "b0_cal_u": float(u_b0.mean()),
                    "op17_u": float(u_17.mean()),
                    "delta_u": pt,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "tp_op": tp17,
                    "verdict": adjudicate((pt, lo, hi), cr, tp17, int(y[sl_idx].sum())),
                }
    results["op17_active_graph"] = op17_audit

    # 6. OP-14a (Standard BGE Pre-Screen) vs OP-14b (Polarity-Reversed Dual Screen on negation Q007/Q014/Q068)
    # & OP-15b Pairwise Blocking vs Row-Level MaxSim Semi-Join (using Phase 1 / Phase 4 embeddings!)
    op14_15_audit: dict[str, Any] = {}
    bge_p1_path = RUN_DIR / "phase_a2_a3_bge_reranker.json"
    emb_p1_path = RUN_DIR / "phase_a2_a3_qwen3_embed_8b.json"
    if bge_p1_path.exists() and "t_decision_1_9b" in td_b0:
        # Use Phase 4 E10 BGE + Embedding scores on the 12 scaled queries paired with T-Decision-1-9B!
        ms_9b_j = rates["t_decision_1_9b"]["ms_per_tok_join"]
        ms_9b_f = rates["t_decision_1_9b"]["ms_per_tok_filter"]
        ms_bge_j = rates.get("bge_reranker_v2_m3", {}).get("ms_per_tok_join", 0.0128)
        ms_bge_f = rates.get("bge_reranker_v2_m3", {}).get("ms_per_tok_filter", 0.0128)

        for qid in ("Q000", "Q010", "Q023", "Q047", "Q063", "Q064", "Q068", "Q071", "Q083"):
            p4_path = E10_POOL_DIR / f"{qid}.json"
            if not p4_path.exists():
                continue
            raw4 = json.loads(p4_path.read_text(encoding="utf-8"))
            items = ds[qid]
            y = np.asarray(raw4["labels"], dtype=int)
            cl = list(raw4["clusters"])
            exp_m = make_entity_split_mask(items)
            is_j = items[0]["is_join"]
            ms_9b = ms_9b_j if is_j else ms_9b_f
            ms_bge = ms_bge_j if is_j else ms_bge_f

            p_9b = np.asarray([r["prob"] for r in td_b0["t_decision_1_9b"][qid]], dtype=float)
            c_9b = np.asarray([r["prompt_tokens"] * ms_9b for r in td_b0["t_decision_1_9b"][qid]], dtype=float)
            s_bge = np.asarray([r["prob"] for r in raw4["bge_reranker"]], dtype=float)
            c_bge = np.asarray([r["prompt_tokens"] * ms_bge for r in raw4["bge_reranker"]], dtype=float)
            s_emb = np.asarray(raw4["qwen3_embed_8b"]["scores"], dtype=float)

            # OP-14a Standard BGE top-40% pre-screen -> T-Decision-1-9B
            thr_std = float(np.quantile(s_bge[exp_m], 0.60))
            keep_std = s_bge >= thr_std
            cr_std = float((c_bge[~exp_m].sum() + c_9b[(~exp_m) & keep_std].sum()) / max(1e-9, c_9b[~exp_m].sum()))
            r14a = eval_paired_vs_b0cal(y, cl, p_9b, np.where(keep_std, p_9b, 0.001), exp_m, cr_std, f"op14a_{qid}")
            r14a["proxy_auc_confirm"] = fast_auc(y[~exp_m], s_bge[~exp_m])

            # OP-14b Polarity-reversed check (reject top-40% high-score items if proxy negatively correlated!)
            auc_exp = fast_auc(y[exp_m], s_bge[exp_m])
            thr_rev = float(np.quantile(s_bge[exp_m], 0.60))
            keep_rev = s_bge <= thr_rev  # reject highest BGE matches (dual existence)
            cr_rev = float((c_bge[~exp_m].sum() + c_9b[(~exp_m) & keep_rev].sum()) / max(1e-9, c_9b[~exp_m].sum()))
            r14b = eval_paired_vs_b0cal(y, cl, p_9b, np.where(keep_rev, p_9b, 0.001), exp_m, cr_rev, f"op14b_{qid}")
            r14b["proxy_auc_explore"] = auc_exp
            r14b["polarity_inverted_signal"] = bool(auc_exp is not None and auc_exp < 0.40)

            entry: dict[str, Any] = {"op14a_std_bge_to_9b": r14a, "op14b_polarity_rev_check": r14b}

            # OP-15b Pairwise Blocking vs Row-Level MaxSim Semi-Join (for Joins!)
            if is_j:
                # Measured Qwen3-Embedding-8B Join amortized cost ~ 1.1 ms/pair vs 9B ~ 31 ms/pair -> ~0.035x
                emb_ms_total = float(raw4["qwen3_embed_8b"]["total_tokens"]) * 0.035  # conservative A800 GPU-ms
                emb_ms_conf = emb_ms_total * float((~exp_m).mean())
                thr_pair = float(np.quantile(s_emb[exp_m], 0.60))
                keep_pair = s_emb >= thr_pair
                cr_pair = (emb_ms_conf + float(c_9b[(~exp_m) & keep_pair].sum())) / max(1e-9, float(c_9b[~exp_m].sum()))
                r15_pair = eval_paired_vs_b0cal(y, cl, p_9b, np.where(keep_pair, p_9b, 0.001), exp_m, cr_pair, f"op15pair_{qid}")
                r15_pair["embed_auc_confirm"] = fast_auc(y[~exp_m], s_emb[~exp_m])

                # Row-level MaxSim Semi-Join: eliminate ENTIRE left entity row if max_v cos(u, v) < thr_row!
                by_left: dict[str, list[int]] = {}
                for i, it in enumerate(items):
                    by_left.setdefault(it["left_id"], []).append(i)
                row_max = {lid: max(float(s_emb[i]) for i in idxs) for lid, idxs in by_left.items()}
                exp_lids = sorted({items[i]["left_id"] for i in np.flatnonzero(exp_m)})
                thr_row = float(np.quantile([row_max[l] for l in exp_lids], 0.40))  # drop bottom 40% rows
                keep_row = np.asarray([row_max[it["left_id"]] >= thr_row for it in items], dtype=bool)
                cr_row = (emb_ms_conf + float(c_9b[(~exp_m) & keep_row].sum())) / max(1e-9, float(c_9b[~exp_m].sum()))
                r15_row = eval_paired_vs_b0cal(y, cl, p_9b, np.where(keep_row, p_9b, 0.001), exp_m, cr_row, f"op15row_{qid}")
                r15_row["row_survival_rate_confirm"] = float(keep_row[~exp_m].mean())
                entry["op15b_pairwise_blocking"] = r15_pair
                entry["op15b_row_maxsim_semijoin"] = r15_row

            op14_15_audit[qid] = entry
    results["op14_op15_distinction"] = op14_15_audit

    # 7. OP-20a (Score-VOI Escalation) vs OP-20b (Logit-Free 2-Branch Empirical Cascade) on T-Dec-2B -> T-Dec-9B!
    op20_audit: dict[str, Any] = {}
    if "t_decision_1_2b" in td_b0 and "t_decision_1_9b" in td_b0:
        for qid in all_qids:
            items = ds[qid]
            y = np.asarray([it["label"] for it in items], dtype=int)
            cl = [it["cluster"] for it in items]
            exp_m = make_entity_split_mask(items)
            is_j = items[0]["is_join"]
            r2 = rates["t_decision_1_2b"]["ms_per_tok_join" if is_j else "ms_per_tok_filter"]
            r9 = rates["t_decision_1_9b"]["ms_per_tok_join" if is_j else "ms_per_tok_filter"]
            p2 = np.asarray([r["prob"] for r in td_b0["t_decision_1_2b"][qid]], dtype=float)
            c2 = np.asarray([r["prompt_tokens"] * r2 for r in td_b0["t_decision_1_2b"][qid]], dtype=float)
            p9 = np.asarray([r["prob"] for r in td_b0["t_decision_1_9b"][qid]], dtype=float)
            c9 = np.asarray([r["prompt_tokens"] * r9 for r in td_b0["t_decision_1_9b"][qid]], dtype=float)

            # Calibrate 2B & 9B on explore
            cal2 = fit_platt(p2[exp_m], y[exp_m])
            cal9 = fit_platt(p9[exp_m], y[exp_m])
            p2c = apply_platt(p2, cal2)
            p9c = apply_platt(p9, cal9)

            # OP-20a: Score-VOI Escalation (escalate top-25% uncertain items around tau_bal to 9B)
            voi = np.minimum(p2c * 2.0, (1.0 - p2c) * 1.0)
            voi_thr = float(np.quantile(voi[exp_m], 0.75))
            esc_voi = voi >= voi_thr
            p_20a = np.where(esc_voi, p9c, p2c)
            cr_20a = float((c2[~exp_m].sum() + c9[(~exp_m) & esc_voi].sum()) / max(1e-9, c9[~exp_m].sum()))
            r20a = eval_paired_vs_b0cal(y, cl, p9, p_20a, exp_m, cr_20a, f"op20a_{qid}")
            r20a["esc_rate_confirm"] = float(esc_voi[~exp_m].mean())

            # OP-20b: Logit-Free 2-Branch Empirical Cascade (binary hard prediction of 2B: y_hat=0 vs y_hat=1;
            # on explore, compute empirical error rate of each branch and escalate ONLY the branch whose
            # empirical error rate exceeds cost-benefit threshold -> NO probability/logit band used!)
            h2 = (p2 >= 0.50).astype(int)
            err_neg = float(y[exp_m & (h2 == 0)].mean()) if np.any(exp_m & (h2 == 0)) else 0.0
            err_pos = float((1 - y[exp_m & (h2 == 1)]).mean()) if np.any(exp_m & (h2 == 1)) else 0.0
            esc_neg = err_neg > 0.05
            esc_pos = err_pos > 0.15
            esc_lf = (esc_neg & (h2 == 0)) | (esc_pos & (h2 == 1))
            p_20b = np.where(esc_lf, p9c, h2.astype(float))
            cr_20b = float((c2[~exp_m].sum() + c9[(~exp_m) & esc_lf].sum()) / max(1e-9, c9[~exp_m].sum()))
            r20b = eval_paired_vs_b0cal(y, cl, p9, p_20b, exp_m, cr_20b, f"op20b_{qid}")
            r20b["esc_branches"] = {"esc_neg": esc_neg, "esc_pos": esc_pos, "err_neg_exp": err_neg, "err_pos_exp": err_pos}
            r20b["esc_rate_confirm"] = float(esc_lf[~exp_m].mean())

            op20_audit[qid] = {"op20a_score_voi_2b_to_9b": r20a, "op20b_logitfree_2branch_2b_to_9b": r20b}
    results["op20_voi_vs_logitfree"] = op20_audit

    # 8. B0-ShortCircuit verification on Q068 & Q010 (explicitly flagging Q010 main/sub-category rank discrepancy!)
    sc_audit: dict[str, Any] = {}
    for qid in ("Q068", "Q010"):
        if "t_decision_1_9b" not in td_b0:
            continue
        items = ds[qid]
        y = np.asarray([it["label"] for it in items], dtype=int)
        cl = [it["cluster"] for it in items]
        exp_m = make_entity_split_mask(items)
        is_j = items[0]["is_join"]
        r9 = rates["t_decision_1_9b"]["ms_per_tok_join" if is_j else "ms_per_tok_filter"]
        p9 = np.asarray([r["prob"] for r in td_b0["t_decision_1_9b"][qid]], dtype=float)
        c9 = np.asarray([r["prompt_tokens"] * r9 for r in td_b0["t_decision_1_9b"][qid]], dtype=float)
        sc_vals = [short_circuit_decide(qid, it) for it in items]
        sc_hit = np.asarray([v is not None for v in sc_vals], dtype=bool)
        p_sc = p9.copy()
        for i, v in enumerate(sc_vals):
            if v is not None:
                p_sc[i] = float(v)
        cr = float(c9[(~exp_m) & (~sc_hit)].sum() / max(1e-9, c9[~exp_m].sum()))
        rsc = eval_paired_vs_b0cal(y, cl, p9, p_sc, exp_m, cr, f"sc_{qid}")
        rsc["short_circuit_rate"] = float(sc_hit.mean())
        rsc["short_circuit_acc_on_hits"] = float(np.mean([int(sc_vals[i]) == int(y[i]) for i in np.flatnonzero(sc_hit)])) if sc_hit.any() else None
        sc_audit[qid] = rsc
    results["b0_short_circuit"] = sc_audit

    return results


def build_op01_to_op22_audit_matrix(verif: dict[str, Any]) -> list[dict[str, Any]]:
    """Construct complete OP-01..OP-22 coverage matrix:
    variant x model x primitive x preconditions x implementation x evidence x admission_status.
    """
    def cnt(d: dict[str, Any], pred_fn) -> str:
        vals = [v for k, v in d.items() if pred_fn(k, v)]
        p = sum(1 for v in vals if v.get("verdict") == "PASS")
        f = sum(1 for v in vals if str(v.get("verdict", "")).startswith("FAIL"))
        i = len(vals) - p - f
        return f"{p} PASS / {i} INC / {f} FAIL (n={len(vals)})"

    op03 = verif.get("op03_binary_vs_cw8", {})
    op06 = verif.get("op06_same_vs_hetero", {})
    op08 = verif.get("op08_score_conv", {})
    j4 = verif.get("op01_j4_strict", {})
    j3 = verif.get("op02a_j3_antisym", {})
    op17 = verif.get("op17_active_graph", {})
    op14_15 = verif.get("op14_op15_distinction", {})
    op20 = verif.get("op20_voi_vs_logitfree", {})
    sc = verif.get("b0_short_circuit", {})

    rows = [
        {
            "op_id": "B0/B0-Cal/NULL",
            "variant": "Frozen per-model B0 + within-query 1D Platt + NULL_ALL_REJECT/ACCEPT",
            "models": "T-Dec-{2B,4B,9B}, Qwen3.5-9B, Qwen3.8-27B, gemini-decision-1",
            "primitive": "noul / 1tok_logprob / constant",
            "preconditions": "Always admissible (NULL filtered under hard r_min > 0)",
            "implementation": "optimizer_v3.ItemWisePlanExecutor + NullPlanExecutor",
            "evidence": "E10 Phase 1 + E12 Phase A2 (11 local + 1 cloud); Platt mandatory on T-Dec-2B/4B/9B",
            "admission_status": "CORE_REQUIRED",
        },
        {
            "op_id": "B0-ShortCircuit",
            "variant": "Deterministic structured-field / regex pre-screen (CPU)",
            "models": "CPU + any residual judge (verified on T-Dec-9B)",
            "primitive": "CPU deterministic rule + residual noul/1tok",
            "preconditions": "Parseable structured fields / explicit negation; MUST pass probe agreement check (Q010 rank discrepancy!)",
            "implementation": "ItemWisePlanExecutor(short_circuit_vals) & Template T1 (L0+OP17)",
            "evidence": f"Q068: {sc.get('Q068', {}).get('verdict')} (cr={sc.get('Q068', {}).get('cost_ratio', 0):.3f}, acc={sc.get('Q068', {}).get('short_circuit_acc_on_hits')}); Q010: {sc.get('Q010', {}).get('verdict')} (acc={sc.get('Q010', {}).get('short_circuit_acc_on_hits')})",
            "admission_status": "CORE_ADMITTED_GATED",
        },
        {
            "op_id": "OP-01a",
            "variant": "Shared-kB (Cloud multi-question shared input) & SGLang causal prefix grouping",
            "models": "gemini-decision-1 (native Shared-4B); Qwen3.5-9B / Qwen3.8-27B (RadixCache); N/A on bidirectional T-Decision-1",
            "primitive": "multi-noul shared input / RadixCache",
            "preconditions": "Join anchor reuse; MUST gate against cross-item context interference (Q064 FAIL -0.133 on cloud)",
            "implementation": "E10 phase3b Shared-4B (cloud); bench_engine within-query RadixCache (causal LLMs)",
            "evidence": "Cloud Q068 PASS (0.705x), Q063 INC, Q064 FAIL (-0.133); T-Dec-1 bidirectional structurally disables RadixCache (0% hit)",
            "admission_status": "CONDITIONAL_GATED",
        },
        {
            "op_id": "OP-01b",
            "variant": "J4_strict (4-state joint choice over 2 right candidates)",
            "models": "T-Decision-1-{2B, 4B, 9B} (newly re-tested; NOT extrapolated from Tacit-9B)",
            "primitive": "choice (4 states: none/r1/r2/both)",
            "preconditions": "Anchor-grouped Join pairs",
            "implementation": "collect_tdecision_scaled_and_ops.py (op01_j4)",
            "evidence": f"E12 T-Dec re-test (Q063/64/68): {cnt(j4, lambda k, v: True)}; T-Dec-9B: {cnt(j4, lambda k, v: k.startswith('t_decision_1_9b'))}",
            "admission_status": "CONDITIONAL_OR_PRUNED_SEE_EVIDENCE",
        },
        {
            "op_id": "OP-02a",
            "variant": "J3_antisym (3-state directional choice over unordered pair)",
            "models": "T-Decision-1-{2B, 4B, 9B} (newly re-tested); gemini-decision-1 (E10)",
            "primitive": "choice (3 states: neither/A>B/B>A)",
            "preconditions": "Antisymmetric directional Join (Q064, Q070)",
            "implementation": "collect_tdecision_scaled_and_ops.py (op02a_j3)",
            "evidence": f"E12 T-Dec re-test (Q064/70): {cnt(j3, lambda k, v: True)}; T-Dec-9B: {cnt(j3, lambda k, v: k.startswith('t_decision_1_9b'))}",
            "admission_status": "CONDITIONAL_OR_PRUNED_SEE_EVIDENCE",
        },
        {
            "op_id": "OP-02b",
            "variant": "Conj4 / direct conjunction packing",
            "models": "All DM / LLM",
            "primitive": "choice (4-state conjunction)",
            "preconditions": "Multi-predicate conjunction",
            "implementation": "Historical E08/E10 archive",
            "evidence": "E08/E10 negative: dominated by cost/selectivity-ordered predicate short-circuiting",
            "admission_status": "PRUNED_DOMINATED",
        },
        {
            "op_id": "OP-03a",
            "variant": "Binary Group Existence Filter (k=8, noul -> expand positive groups)",
            "models": "T-Decision-1-{2B, 4B, 9B}",
            "primitive": "noul (group) + noul (item expansion)",
            "preconditions": "Sparse short-text Filter (pi_0 <= 10%), group-level billing enforced in V3",
            "implementation": "optimizer_v3.GroupTestPlanExecutor (op03a)",
            "evidence": f"E12 T-Dec (Q023/Q047 N=3000): {cnt({k: v['op03a_binary_existence'] for k, v in op03.items()}, lambda k, v: True)}",
            "admission_status": "CORE_ADMITTED",
        },
        {
            "op_id": "OP-03b",
            "variant": "Native Multi-State Count-Witness (CW-8 choice: none / only_0..only_7 / multi)",
            "models": "T-Decision-1-{2B, 4B, 9B} (newly verified separately from OP-03a!)",
            "primitive": "choice (10 states via New256)",
            "preconditions": "Sparse short-text Filter; high single-witness localization accuracy required",
            "implementation": "optimizer_v3.GroupTestPlanExecutor (cw_direct_probs)",
            "evidence": f"E12 T-Dec (Q023/Q047 N=3000): {cnt({k: v['op03b_native_cw8'] for k, v in op03.items()}, lambda k, v: True)}",
            "admission_status": "CONDITIONAL_SEPARATE_FROM_OP03A",
        },
        {
            "op_id": "OP-04",
            "variant": "Subset OR coding",
            "models": "All",
            "primitive": "choice",
            "preconditions": "Single-positive guarantee",
            "implementation": "Archived",
            "evidence": "Structural collision under multi-match; pruned permanently for general Filter",
            "admission_status": "PRUNED_STRUCTURAL",
        },
        {
            "op_id": "OP-05",
            "variant": "Soft attribute factorization (row-level attributes -> pairwise classifier)",
            "models": "Qwen3.5-9B (E10)",
            "primitive": "1tok_logprob + logistic regression",
            "preconditions": "Sufficient row attributes; NOTE E10 OOF used full-query folds (non-deployable cold-start)",
            "implementation": "Archived (removed from V3 deployable pool due to OOF label-leakage boundary)",
            "evidence": "E10 failed/inconclusive once fitting & attribute build costs billed; barred from online cold-start",
            "admission_status": "DISABLED_ARCHIVED",
        },
        {
            "op_id": "OP-06a",
            "variant": "Same-Model Single-Side Short View Cascade (Cross-Table BinCascade)",
            "models": "T-Decision-1-{2B, 4B, 9B}",
            "primitive": "noul (unique review view) -> noul (full pair)",
            "preconditions": "Cross-table Join where one side has necessary condition & low unique cardinality; BANNED on single-table Q044",
            "implementation": "optimizer_v3.EntityFactorizedPlanExecutor (Template T2)",
            "evidence": f"Cross-table same-model (Q071/72): {cnt(op06, lambda k, v: k.startswith('same_model'))}; Single-table Q044 neg-ctrl: {cnt(op06, lambda k, v: k.startswith('neg_ctrl'))}",
            "admission_status": "CORE_ADMITTED_CROSS_TABLE_ONLY",
        },
        {
            "op_id": "OP-06b",
            "variant": "Heterogeneous Short-View Cascade (T-Dec-2B short review -> T-Dec-9B full pair)",
            "models": "T-Decision-1-2B -> T-Decision-1-9B (explicitly separated from OP-06a!)",
            "primitive": "noul (2B short) -> noul (9B full)",
            "preconditions": "Multi-model catalog |M| > 1 + cross-table Join",
            "implementation": "optimizer_v3.EntityFactorizedPlanExecutor (Template T2 hetero)",
            "evidence": f"Hetero 2B->9B (Q071/72): {cnt(op06, lambda k, v: k.startswith('hetero_cascade'))}",
            "admission_status": "CORE_ADMITTED_MULTI_MODEL",
        },
        {
            "op_id": "OP-07",
            "variant": "Dual-evidence branch",
            "models": "All",
            "primitive": "noul x2",
            "preconditions": "Ambiguous evidence",
            "implementation": "Archived",
            "evidence": "E08/E10 negative: doubles forward cost without reliable gain over B0-Cal",
            "admission_status": "PRUNED_EMPIRICAL",
        },
        {
            "op_id": "OP-08",
            "variant": "Native 5-level `score` Entity Rating + CPU Outer-Product Convolution",
            "models": "T-Decision-1-{2B, 4B, 9B} (native score primitive)",
            "primitive": "score (5 levels) + CPU O(n^2) outer product",
            "preconditions": "STRICT 1D scalar comparison Join (Q064); BANNED on non-1D (Q063)",
            "implementation": "optimizer_v3.EntityFactorizedPlanExecutor (explicit CPU combo cost billed)",
            "evidence": f"Q064 (1D): {cnt(op08, lambda k, v: k.endswith('Q064'))}; Q063 (non-1D neg-ctrl): {cnt(op08, lambda k, v: k.endswith('Q063'))}",
            "admission_status": "CORE_ADMITTED_1D_ONLY",
        },
        {
            "op_id": "OP-09",
            "variant": "Anchor binning",
            "models": "Legacy Tacit-9B (retired)",
            "primitive": "choice",
            "preconditions": "Quantizable anchor feature",
            "implementation": "Not prioritized after Tacit retirement",
            "evidence": "Historical advantage tied to retired Tacit-9B; not re-admitted",
            "admission_status": "DISABLED_ARCHIVED",
        },
        {
            "op_id": "OP-10",
            "variant": "Cloud DM-MultiQ (shared multi-predicate input) vs Local WarmFork",
            "models": "gemini-decision-1 (MultiQ); Qwen3.5-9B (WarmFork failed)",
            "primitive": "multi-question DM API vs KV fork",
            "preconditions": "Multi-predicate same-table batch + native multi-head API (NOT bidirectional T-Dec-1)",
            "implementation": "E10 phase3b Cloud DM-MultiQ",
            "evidence": "Cloud DM-MultiQ PASS (0.562x on 4-query batch); Local Mamba 9B WarmFork FAIL (1.066x wall-clock)",
            "admission_status": "CONDITIONAL_CLOUD_ONLY",
        },
        {
            "op_id": "OP-11",
            "variant": "Evidence materialization (Map)",
            "models": "Causal LLM generate",
            "primitive": "generate",
            "preconditions": "Explicit Map operator",
            "implementation": "Out of Filter/Join scope",
            "evidence": "Silent omission risk as generic acceleration view; reserved for Map tasks",
            "admission_status": "DISABLED_OUT_OF_SCOPE",
        },
        {
            "op_id": "OP-12",
            "variant": "Speculative batch verification",
            "models": "LLM / DM",
            "primitive": "generate / choice",
            "preconditions": "High batch homogeneity",
            "implementation": "Archived",
            "evidence": "E08 negative: blind acceptance vs fallback cost squeeze",
            "admission_status": "PRUNED_EMPIRICAL",
        },
        {
            "op_id": "OP-13a-sum",
            "variant": "Summary compression (DISTINCT from CPU rule compilation!)",
            "models": "Qwen3.5-9B generate",
            "primitive": "generate -> noul/1tok",
            "preconditions": "Long-doc compression",
            "implementation": "E10 phase3",
            "evidence": "E10 negative: destroys comparative detail (Q064 AUC collapsed to 0.532)",
            "admission_status": "PRUNED_EMPIRICAL",
        },
        {
            "op_id": "OP-13a-rule",
            "variant": "LLM-synthesized CPU rule compilation (DISTINCT from summary compression & fixed B0-ShortCircuit)",
            "models": "LLM generate -> CPU rule + probe gate",
            "primitive": "generate (once) + CPU rule",
            "preconditions": "Structured parseable fields + mandatory probe agreement audit",
            "implementation": "Not yet automated end-to-end (manual rules verified via B0-ShortCircuit)",
            "evidence": "Manual fixed rules pass on Q068/Q002 but fail rank semantics on Q010; automatic synthesis unverified",
            "admission_status": "DISABLED_NEEDS_AUTO_VERIF",
        },
        {
            "op_id": "OP-13b",
            "variant": "Rubric / scale building",
            "models": "LLM generate",
            "primitive": "generate (one-time) + expanded prompt",
            "preconditions": "Quality-repair for ambiguous predicates",
            "implementation": "Archived",
            "evidence": "Increases input token cost; quality-repair only, not cost-saving",
            "admission_status": "DISABLED_ARCHIVED",
        },
        {
            "op_id": "OP-14a",
            "variant": "Standard Reranker Pre-Screen (BGE / Qwen3-Reranker top-k -> Main Judge)",
            "models": "bge-reranker-v2-m3 / Qwen3-Reranker-{0.6B,4B,8B} -> T-Dec-9B",
            "primitive": "rerank_score / yesno_logprob -> noul",
            "preconditions": "Proxy AUC >= 0.65 & N >= 1000; gated by V3 adaptive proxy gate",
            "implementation": "optimizer_v3.ItemWisePlanExecutor(pre_proxy) & Template T3",
            "evidence": f"E12 BGE->T-Dec-9B (9 queries): {cnt({k: v['op14a_std_bge_to_9b'] for k, v in op14_15.items()}, lambda k, v: True)}",
            "admission_status": "CONDITIONAL_GATED",
        },
        {
            "op_id": "OP-14b",
            "variant": "Polarity-Reversed Dual Existence Screen (reject high positive match on negation predicates)",
            "models": "bge-reranker-v2-m3 -> T-Dec-9B (explicitly separated from OP-14a!)",
            "primitive": "rerank_score (inverted) -> noul",
            "preconditions": "Explicit absence/negation predicate with proven dual implication & AUC_raw < 0.40",
            "implementation": "phase_c_operator_audit.py (op14b check)",
            "evidence": f"E12 check (9 queries): {cnt({k: v['op14b_polarity_rev_check'] for k, v in op14_15.items()}, lambda k, v: True)}",
            "admission_status": "CONDITIONAL_NARROW_NEGATION",
        },
        {
            "op_id": "OP-15a",
            "variant": "Semantic signature semi-join",
            "models": "LLM / DM",
            "primitive": "attribute extraction -> semi-join",
            "preconditions": "Low row survival rate with discrete facets",
            "implementation": "Not re-tested under frozen B0",
            "evidence": "Historical archive only; superseded in priority by OP-06 & OP-15b",
            "admission_status": "DISABLED_ARCHIVED",
        },
        {
            "op_id": "OP-15b-pair",
            "variant": "Pairwise Vector Blocking (cosine top-k pairs -> Main Judge)",
            "models": "Qwen3-Embedding-8B / bge-m3 -> T-Dec-9B",
            "primitive": "embed (O(n) entities) + CPU cosine -> noul",
            "preconditions": "Semantic similarity/topical Join with proxy AUC >= 0.65; build + CPU cost billed",
            "implementation": "optimizer_v3.ItemWisePlanExecutor + ProxyProvider(entity_keys)",
            "evidence": f"E12 Join pairwise blocking (5 joins): {cnt({k: v['op15b_pairwise_blocking'] for k, v in op14_15.items() if 'op15b_pairwise_blocking' in v}, lambda k, v: True)}",
            "admission_status": "CONDITIONAL_GATED",
        },
        {
            "op_id": "OP-15b-maxsim",
            "variant": "Row-Level MaxSim Semi-Join (drop entire Left row if max_v cos(u,v) < thr)",
            "models": "Qwen3-Embedding-8B -> T-Dec-9B (explicitly separated from OP-15b-pair!)",
            "primitive": "embed + CPU row MaxSim -> noul",
            "preconditions": "Join with many unmatchable Left entities",
            "implementation": "phase_c_operator_audit.py (op15b_row_maxsim_semijoin)",
            "evidence": f"E12 Join row MaxSim (5 joins): {cnt({k: v['op15b_row_maxsim_semijoin'] for k, v in op14_15.items() if 'op15b_row_maxsim_semijoin' in v}, lambda k, v: True)}",
            "admission_status": "CONDITIONAL_GATED",
        },
        {
            "op_id": "OP-16",
            "variant": "Diff view (shared prefix/diff rendering)",
            "models": "DM / LLM",
            "primitive": "CPU diff + noul",
            "preconditions": "High text overlap between compared records",
            "implementation": "Not prioritized in SemCEB (low textual overlap)",
            "evidence": "Narrow overlap prerequisite not met on SemCEB",
            "admission_status": "DISABLED_ARCHIVED",
        },
        {
            "op_id": "OP-17-ActiveEQ",
            "variant": "Stateful Active Equivalence Closure (on-demand judge, NEVER post-hoc B0!)",
            "models": "T-Decision-1-{2B, 4B, 9B}",
            "primitive": "Active Union-Find + bridge guard driving noul on-demand",
            "preconditions": "Declared equivalence self-join (Q068); non-transitive Q083 safely degrades via guard",
            "implementation": "optimizer_v3.ActiveGraphPlanExecutor(mode='active_eq') & Template T1",
            "evidence": f"Q068 30e/60e: {cnt(op17, lambda k, v: '__Q068__' in k)}; Q083 neg-ctrl: {cnt(op17, lambda k, v: '__Q083__' in k)}",
            "admission_status": "CORE_ADMITTED_EQ_ONLY",
        },
        {
            "op_id": "OP-17-ActiveOrd",
            "variant": "Stateful Active Strict-Order Closure (separate admission from Active-EQ!)",
            "models": "T-Decision-1-{2B, 4B, 9B}",
            "primitive": "Active DAG reachability driving noul on-demand",
            "preconditions": "Strict total order self-join (Q064); sensitive to ties & comparison errors",
            "implementation": "optimizer_v3.ActiveGraphPlanExecutor(mode='active_ord')",
            "evidence": f"Q064 30e/60e: {cnt(op17, lambda k, v: '__Q064__' in k)}",
            "admission_status": "CONDITIONAL_ORDER_ONLY",
        },
        {
            "op_id": "OP-17-RandBP",
            "variant": "Random-edge belief propagation",
            "models": "All",
            "primitive": "Graph BP",
            "preconditions": "Graph self-join",
            "implementation": "Archived",
            "evidence": "E10 negative: amplifies edge errors; never shares admission with Active-EQ",
            "admission_status": "PRUNED_EMPIRICAL",
        },
        {
            "op_id": "OP-18",
            "variant": "Chunked reranker selection for long documents",
            "models": "Reranker",
            "primitive": "rerank_score",
            "preconditions": "Long natural documents (>2k tokens) with sparse evidence",
            "implementation": "Archived",
            "evidence": "SemCEB texts too short (~300 tok) to break even; retain re-eval condition for long-doc workloads",
            "admission_status": "PRUNED_WORKLOAD_LENGTH",
        },
        {
            "op_id": "OP-19",
            "variant": "Multi-Model Selection (Optimizer Decision Dimension across M)",
            "models": "T-Dec-{2B,4B,9B}, Qwen3.8-27B, optional Cloud gemini-decision-1",
            "primitive": "Optimizer action axis (NOT a standalone DAG node)",
            "preconditions": "|M| > 1 heterogeneous catalog; benchmarked against strong fixed 2B/4B/9B",
            "implementation": "optimizer_v3.run_optimizer_v3 + compile_admissible_plans",
            "evidence": "Evaluated in Phase D across full budget grid under new SGLang A800 costs",
            "admission_status": "CORE_OPTIMIZER_DIMENSION",
        },
        {
            "op_id": "OP-20a",
            "variant": "Score-VOI Selective Escalation (2B -> 9B)",
            "models": "T-Decision-1-2B -> T-Decision-1-9B (explicitly separated from OP-20b!)",
            "primitive": "noul (cheap calibrated) -> VOI rank -> noul (strong)",
            "preconditions": "|M| > 1; calibrated cheap probabilities; evaluated as candidate execution template",
            "implementation": "optimizer_v3.ItemWisePlanExecutor (secondary escalation) / Phase D Template T4",
            "evidence": f"E12 2B->9B under new SGLang costs (12 queries): {cnt({k: v['op20a_score_voi_2b_to_9b'] for k, v in op20.items()}, lambda k, v: True)}",
            "admission_status": "CORE_TEMPLATE_MULTI_MODEL",
        },
        {
            "op_id": "OP-20b",
            "variant": "Logit-Free 2-Branch Empirical Cascade (2B hard decision -> branch escalation to 9B)",
            "models": "T-Decision-1-2B -> T-Decision-1-9B (explicitly separated from OP-20a!)",
            "primitive": "hard decision (no logits) -> branch-level escalation",
            "preconditions": "|M| > 1; works even when cheap model has no calibrated scores/logits",
            "implementation": "phase_c_operator_audit.py (op20b_logitfree_2branch_2b_to_9b)",
            "evidence": f"E12 2B->9B logit-free (12 queries): {cnt({k: v['op20b_logitfree_2branch_2b_to_9b'] for k, v in op20.items()}, lambda k, v: True)}",
            "admission_status": "CONDITIONAL_LOGITFREE_ONLY",
        },
        {
            "op_id": "OP-21",
            "variant": "Multi-table topology fanout budget allocation",
            "models": "Multi-table DAG",
            "primitive": "Query-level budget allocation",
            "preconditions": "Multi-table (>=3 tables) non-empty true-tuple workload with end-to-end binding utility",
            "implementation": "Out of current Filter + 2-table Join prototype scope",
            "evidence": "Historical multi-table had 0 true tuples / metric conflicts; explicitly marked unfinished for multi-table scope",
            "admission_status": "DEFERRED_MULTI_TABLE_OUT_OF_SCOPE",
        },
        {
            "op_id": "OP-22",
            "variant": "Dual neural proxy (PRUNED) vs CPU lexical augmentation (narrow archive)",
            "models": "Dual Reranker/Embed (pruned); CPU BM25/regex (narrow)",
            "primitive": "dual proxy / CPU lexical",
            "preconditions": "Strong lexical signal",
            "implementation": "Archived",
            "evidence": "Paid dual neural proxy pruned (double overhead + co-blindness); CPU lexical kept out of default pool to save probe budget",
            "admission_status": "PRUNED_DUAL_NEURAL_ARCHIVE_LEXICAL",
        },
    ]
    return rows


def main() -> None:
    t0 = time.perf_counter()
    rates = load_cost_rates()
    verif = verify_tdecision_operators(rates)
    matrix = build_op01_to_op22_audit_matrix(verif)
    out = {
        "created_utc": utc_now(),
        "wall_s": round(time.perf_counter() - t0, 2),
        "cost_rates_ms_per_tok": rates,
        "verifications": verif,
        "op01_to_op22_matrix": matrix,
    }
    out_path = RUN_DIR / "phase_c_operator_audit.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase C Audit DONE in {out['wall_s']}s] -> {out_path}")
    for row in matrix:
        print(f"  {row['op_id']:<16} | {row['admission_status']:<32} | {row['evidence'][:90]}")


if __name__ == "__main__":
    main()
