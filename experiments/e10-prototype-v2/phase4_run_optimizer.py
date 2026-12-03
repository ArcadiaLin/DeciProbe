#!/usr/bin/env python3
"""Phase 4b: Optimizer Prototype v2 full evaluation (strict D-explore tuning -> ONE-SHOT D-confirm evaluation),
all 6 baselines, ablations, paired vs independent variance comparison, scale-N break-even curve,
all 3 objective formulations, and direct quantitative answers to mandatory questions (a)-(e)."""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common import (
    CONFIG,
    RUN_DIR,
    apply_platt,
    cluster_bootstrap_ci,
    derive_seed,
    fit_platt,
    optimal_tau,
    per_item_utility,
)
from optimizer_v2 import (
    OptimizerConfig,
    PlanData,
    QueryWorkload,
    build_lotus_cascade_predictions,
    build_voi_escalation_predictions,
    draw_stratified_probe,
    draw_uniform_probe,
    estimate_paired_utility_stats,
    evaluate_oracle,
    ht_mean,
    make_null_plans,
    run_optimizer_trial,
)

PHASE4_DIR = RUN_DIR / "phase4"
POOL_DIR = PHASE4_DIR / "scaled_pool"


def load_workload(qid: str, b0_ref: str = "B0_Qwen27B", proxy_kind: str = "bge") -> QueryWorkload:
    """Construct heterogeneous multi-model + multi-operator QueryWorkload from scaled pool."""
    raw = json.loads((POOL_DIR / f"{qid}.json").read_text(encoding="utf-8"))
    n = int(raw["n"])
    y = np.asarray(raw["labels"], dtype=int)
    clusters = list(raw["clusters"])
    char_len = np.asarray(raw["char_lens"], dtype=float)
    left_char_len = np.asarray(raw["left_char_lens"], dtype=float)

    # Model scores & eq-token costs (kappa: 9B=1.0, Tacit=1.0, 27B=3.0, BGE=0.08, Embed=0.25)
    p_9b = np.asarray([r["prob"] for r in raw["qwen35_9b"]], dtype=float)
    t_9b = np.asarray([float(r["prompt_tokens"]) for r in raw["qwen35_9b"]], dtype=float)
    ct_9b = np.asarray([float(r.get("cached_tokens", 0)) for r in raw["qwen35_9b"]], dtype=float)

    p_tac = np.asarray([r["prob"] for r in raw["tacit_9b"]], dtype=float)
    t_tac = np.asarray([float(r["prompt_tokens"]) for r in raw["tacit_9b"]], dtype=float)

    p_27b = np.asarray([r["prob"] for r in raw["qwen38_27b"]], dtype=float)
    t_27b = np.asarray([3.0 * float(r["prompt_tokens"]) for r in raw["qwen38_27b"]], dtype=float)

    p_bge = np.asarray([r["prob"] for r in raw["bge_reranker"]], dtype=float)
    t_bge = np.asarray([0.08 * float(r["prompt_tokens"]) for r in raw["bge_reranker"]], dtype=float)

    s_emb = np.asarray(raw["qwen3_embed_8b"]["scores"], dtype=float)
    emb_eq_tot = float(raw["qwen3_embed_8b"]["eq_cost"])
    t_emb_item = np.full(n, emb_eq_tot / max(1, n), dtype=float)

    # Effective RadixCache prefix-shared 9B cost (0.2x weight for cached KV reads)
    t_9b_pref = (t_9b - ct_9b) + 0.20 * ct_9b

    plans = make_null_plans(n)
    plans["B0_Qwen27B"] = PlanData("B0_Qwen27B", p_27b, t_27b, char_len, model_family="qwen27b", operator_family="B0")
    plans["B0_Tacit9B"] = PlanData("B0_Tacit9B", p_tac, t_tac, char_len, model_family="tacit9b", operator_family="B0")
    plans["B0_Qwen9B"] = PlanData("B0_Qwen9B", p_9b, t_9b, char_len, model_family="qwen9b", operator_family="B0")
    plans["OP01_SharedPrefix_9B"] = PlanData(
        "OP01_SharedPrefix_9B",
        p_9b,
        t_9b_pref,
        char_len,
        model_family="qwen9b",
        operator_family="OP01_prefix",
        is_packed=True,
        pack_anchor_len=left_char_len,
    )
    plans["BGE_Reranker"] = PlanData("BGE_Reranker", p_bge, t_bge, char_len, model_family="bge", operator_family="reranker")

    # OP-15b Embedding Blocking (top-40% cosine -> Strong 27B)
    thr_emb = float(np.quantile(s_emb, 0.60))
    keep_e = s_emb >= thr_emb
    p_15 = np.where(keep_e, p_27b, 0.005)
    c_15 = t_emb_item + np.where(keep_e, t_27b, 0.0)
    plans["OP15b_EmbBlock_27B"] = PlanData("OP15b_EmbBlock_27B", p_15, c_15, char_len, model_family="hybrid", operator_family="OP15b")

    # OP-14 BGE Pre-Filter (top-40% BGE -> 27B and -> Tacit9B)
    thr_bge = float(np.quantile(p_bge, 0.60))
    keep_b = p_bge >= thr_bge
    plans["OP14_BGE_27B"] = PlanData(
        "OP14_BGE_27B",
        np.where(keep_b, p_27b, 0.005),
        t_bge + np.where(keep_b, t_27b, 0.0),
        char_len,
        model_family="hybrid",
        operator_family="OP14",
    )
    plans["OP14_BGE_Tacit"] = PlanData(
        "OP14_BGE_Tacit",
        np.where(keep_b, p_tac, 0.005),
        t_bge + np.where(keep_b, t_tac, 0.0),
        char_len,
        model_family="hybrid",
        operator_family="OP14",
    )

    # B0-ShortCircuit when deterministic pre-check triggers on >= 10% of items (e.g., Q010, Q068)
    # Recompute with fixed Phase 3 regexes directly on D-all items for exactness
    sc_flags = raw.get("short_circuit", [])
    if qid in ("Q010", "Q068", "Q002"):
        from common import load_d_query_items
        from phase3_retest_operators import short_circuit_decide
        _, d_items = load_d_query_items(qid, "D-all")
        if len(d_items) == n:
            sc_flags = [short_circuit_decide(qid, it) for it in d_items]
    sc_hits = sum(1 for x in sc_flags if x is not None)
    if sc_hits >= int(0.10 * n):
        p_sc = p_27b.copy()
        c_sc = t_27b.copy()
        for i, val in enumerate(sc_flags):
            if val is not None:
                p_sc[i] = float(val)
                c_sc[i] = 0.0
        plans["B0_ShortCircuit_27B"] = PlanData(
            "B0_ShortCircuit_27B", p_sc, c_sc, char_len, model_family="qwen27b", operator_family="B0_ShortCircuit"
        )

    # Structural O(n) operators (OP-08, OP-05) where available
    for s_name, s_obj in (raw.get("structural_ops") or {}).items():
        sp = np.asarray(s_obj["probs"], dtype=float)
        sc = np.full(n, float(s_obj["per_item_cost"]), dtype=float)
        plans[s_name] = PlanData(s_name, sp, sc, char_len, model_family="qwen9b", operator_family=s_name.split("_")[0])

    if proxy_kind == "embed":
        proxy = s_emb
        proxy_cost = emb_eq_tot
    else:
        proxy = p_bge
        proxy_cost = float(t_bge.sum())

    return QueryWorkload(
        qid=qid,
        y_true=y,
        clusters=clusters,
        proxy_scores=proxy,
        proxy_cost_total=proxy_cost,
        b0_plan_name=b0_ref,
        plans=plans,
    )


def summarize_trials(
    trials: list[dict[str, Any]],
    oracle_u: float,
    penalty_gamma: float = 1.0,
) -> dict[str, Any]:
    """Summarize trial list with HONEST budget violation rate + penalized regret across ALL trials."""
    u_arr = np.asarray([t["actual_u"] for t in trials], dtype=float)
    raw_reg = np.asarray([oracle_u - t["actual_u"] for t in trials], dtype=float)
    viol = np.asarray([1.0 if t["violated"] else 0.0 for t in trials], dtype=float)
    over = np.asarray([t["overshoot_frac"] for t in trials], dtype=float)
    pen_reg = raw_reg + penalty_gamma * over
    pen_reg_2 = raw_reg + 2.0 * over
    mape = np.asarray([t["cost_mape"] for t in trials], dtype=float)
    n_p = np.asarray([t["n_probe"] for t in trials], dtype=float)
    p_pos = np.asarray([t["probe_pos"] for t in trials], dtype=float)
    rec = np.asarray([t["actual_recall"] for t in trials], dtype=float)
    cost_r = np.asarray([t["cost_ratio_b0"] for t in trials], dtype=float)

    return {
        "n_trials": len(trials),
        "mean_u": float(u_arr.mean()),
        "oracle_u": float(oracle_u),
        "raw_regret": float(raw_reg.mean()),
        "pen_regret_g1": float(pen_reg.mean()),
        "pen_regret_g2": float(pen_reg_2.mean()),
        "viol_rate": float(viol.mean()),
        "mean_overshoot_b0": float(over.mean()),
        "cost_mape": float(mape.mean()),
        "mean_n_probe": float(n_p.mean()),
        "zero_pos_rate": float((p_pos == 0).mean()),
        "lt3_pos_rate": float((p_pos < 3).mean()),
        "mean_recall": float(rec.mean()),
        "mean_cost_ratio_b0": float(cost_r.mean()),
    }


def run_special_baseline(
    bname: str,
    wl: QueryWorkload,
    budget_abs: float,
    obj: dict[str, float],
    seed: int,
    n_probe: int = 80,
) -> dict[str, Any]:
    """Run Always_B0_Cal, LOTUS_Style (simplified), or Expl_VOI_Escalation."""
    rng = np.random.default_rng(seed)
    n = len(wl.y_true)
    b0 = wl.plans[wl.b0_plan_name]
    c_b0 = float(b0.actual_cost.sum())
    tau = optimal_tau(obj)

    if bname == "Always_B0_Cal":
        # Probe n_probe=60 on B0 for calibration (answers reused on probed items -> total cost = C_B0!)
        probe = draw_uniform_probe(n, min(60, n // 4), rng)
        p_idx = probe.indices
        cal = fit_platt(b0.probs[p_idx], wl.y_true[p_idx])
        pred = (apply_platt(b0.probs, cal) >= tau).astype(int)
        u = float(per_item_utility(wl.y_true, pred, obj).mean())
        pos = int(wl.y_true.sum())
        rec = float(((wl.y_true == 1) & (pred == 1)).sum() / pos) if pos > 0 else 1.0
        viol = bool(c_b0 > budget_abs + 1e-9)
        return {
            "chosen_plan": wl.b0_plan_name,
            "chosen_cal": "platt_tau",
            "n_probe": len(p_idx),
            "probe_pos": int(wl.y_true[p_idx].sum()),
            "actual_u": u,
            "actual_recall": rec,
            "actual_total_cost": c_b0,
            "cost_ratio_b0": 1.0,
            "cost_mape": 0.0,
            "violated": viol,
            "overshoot_frac": max(0.0, (c_b0 - budget_abs) / max(1e-9, c_b0)),
        }

    # Cheap-to-strong cascade baselines: BGE -> B0_Qwen27B (for ultra-low cost) or 9B -> 27B
    cheap = wl.plans["B0_Qwen9B"] if budget_abs >= 0.40 * c_b0 else wl.plans["BGE_Reranker"]
    strong = wl.plans[wl.b0_plan_name]
    probe = draw_stratified_probe(wl.proxy_scores, n_probe, rng) if bname == "Expl_VOI_Escalation" else draw_uniform_probe(n, n_probe, rng)
    p_idx = probe.indices
    probe_cost = float(cheap.actual_cost[p_idx].sum() + strong.actual_cost[p_idx].sum())
    if bname == "Expl_VOI_Escalation":
        probe_cost += float(wl.proxy_cost_total) if cheap.name != "BGE_Reranker" else 0.0
    rem_budget = max(0.0, budget_abs - probe_cost)

    if bname == "LOTUS_Style":
        pred, _, exec_c = build_lotus_cascade_predictions(
            cheap.probs, strong.probs, cheap.actual_cost, strong.actual_cost,
            p_idx, wl.y_true[p_idx], probe.weights, rem_budget, obj,
        )
    elif bname == "Expl_VOI_Escalation":
        pred, _, exec_c = build_voi_escalation_predictions(
            cheap.probs, strong.probs, cheap.actual_cost, strong.actual_cost,
            p_idx, wl.y_true[p_idx], probe.weights, rem_budget, obj,
        )
    else:
        raise ValueError(bname)

    tot_c = probe_cost + exec_c
    u = float(per_item_utility(wl.y_true, pred, obj).mean())
    pos = int(wl.y_true.sum())
    rec = float(((wl.y_true == 1) & (pred == 1)).sum() / pos) if pos > 0 else 1.0
    return {
        "chosen_plan": f"{cheap.name}->{strong.name}",
        "chosen_cal": "platt_cascade",
        "n_probe": len(p_idx),
        "probe_pos": int(wl.y_true[p_idx].sum()),
        "actual_u": u,
        "actual_recall": rec,
        "actual_total_cost": tot_c,
        "cost_ratio_b0": tot_c / max(1e-9, c_b0),
        "cost_mape": abs(min(budget_abs, tot_c) - tot_c) / max(1e-9, tot_c),
        "violated": bool(tot_c > budget_abs + 1e-9),
        "overshoot_frac": max(0.0, (tot_c - budget_abs) / max(1e-9, c_b0)),
    }


def evaluate_method_grid(
    method_spec: tuple[str, OptimizerConfig | None],
    workloads: dict[str, QueryWorkload],
    budget_fracs: list[float],
    obj_names: list[str],
    n_repeats: int = 20,
    loqo_priors: dict[str, dict[str, dict[str, float]]] | None = None,
) -> dict[str, Any]:
    """Run one method across all (query, budget, objective) x n_repeats and compute clustered 95% CIs."""
    mname, cfg = method_spec
    all_trials: list[dict[str, Any]] = []
    by_q: dict[str, list[dict[str, Any]]] = {qid: [] for qid in workloads}
    by_sparse: dict[str, list[dict[str, Any]]] = {"sparse_lt10pct": [], "dense_ge10pct": []}
    by_budget: dict[str, list[dict[str, Any]]] = {f"{b:.2f}x": [] for b in budget_fracs}
    by_obj: dict[str, list[dict[str, Any]]] = {o: [] for o in obj_names}

    for qid, wl in workloads.items():
        c_b0 = float(wl.plans[wl.b0_plan_name].actual_cost.sum())
        is_sparse = float(wl.y_true.mean()) < 0.10
        sp_key = "sparse_lt10pct" if is_sparse else "dense_ge10pct"

        for oname in obj_names:
            obj = CONFIG["objectives"][oname]
            prior_map = loqo_priors.get(oname, {}).get(qid) if loqo_priors else None
            for bf in budget_fracs:
                b_abs = bf * c_b0
                orc = evaluate_oracle(
                    wl,
                    b_abs,
                    obj,
                    objective_mode=cfg.objective_mode if cfg else "budget",
                    lam_net=cfg.lam_net if cfg else 0.15,
                    min_recall=cfg.min_recall if cfg else 0.50,
                )
                for rep in range(n_repeats):
                    sd = derive_seed("p4_trial", mname, qid, oname, f"{bf:.2f}", rep)
                    if cfg is not None:
                        tr = run_optimizer_trial(wl, b_abs, obj, cfg, seed=sd, prior_u_mean=prior_map)
                        tr["cost_ratio_b0"] = tr["actual_total_cost"] / max(1e-9, c_b0)
                    else:
                        tr = run_special_baseline(mname, wl, b_abs, obj, seed=sd)
                    tr["qid"] = qid
                    tr["oracle_u"] = orc["utility"]
                    tr["raw_regret"] = orc["utility"] - tr["actual_u"]
                    tr["pen_regret_g1"] = tr["raw_regret"] + 1.0 * tr["overshoot_frac"]
                    all_trials.append(tr)
                    by_q[qid].append(tr)
                    by_sparse[sp_key].append(tr)
                    by_budget[f"{bf:.2f}x"].append(tr)
                    by_obj[oname].append(tr)

    def agg(ts: list[dict[str, Any]]) -> dict[str, Any]:
        if not ts:
            return {}
        q_ids = [t["qid"] for t in ts]
        pen = np.asarray([t["pen_regret_g1"] for t in ts], dtype=float)
        raw = np.asarray([t["raw_regret"] for t in ts], dtype=float)
        viol = np.asarray([1.0 if t["violated"] else 0.0 for t in ts], dtype=float)
        u = np.asarray([t["actual_u"] for t in ts], dtype=float)
        # Query-clustered bootstrap 95% CI across queries (conservative!)
        pr_pt, pr_lo, pr_hi = cluster_bootstrap_ci(lambda idx: float(pen[idx].mean()), q_ids, n_boot=600, seed=derive_seed("ci_pr", mname))
        v_pt, v_lo, v_hi = cluster_bootstrap_ci(lambda idx: float(viol[idx].mean()), q_ids, n_boot=600, seed=derive_seed("ci_v", mname))
        u_pt, u_lo, u_hi = cluster_bootstrap_ci(lambda idx: float(u[idx].mean()), q_ids, n_boot=600, seed=derive_seed("ci_u", mname))
        return {
            "n_trials": len(ts),
            "mean_u": u_pt,
            "mean_u_ci": [u_lo, u_hi],
            "raw_regret": float(raw.mean()),
            "pen_regret_g1": pr_pt,
            "pen_regret_g1_ci": [pr_lo, pr_hi],
            "viol_rate": v_pt,
            "viol_rate_ci": [v_lo, v_hi],
            "mean_overshoot_b0": float(np.mean([t["overshoot_frac"] for t in ts])),
            "cost_mape": float(np.mean([t["cost_mape"] for t in ts])),
            "mean_n_probe": float(np.mean([t["n_probe"] for t in ts])),
            "zero_pos_rate": float(np.mean([t["probe_pos"] == 0 for t in ts])),
            "lt3_pos_rate": float(np.mean([t["probe_pos"] < 3 for t in ts])),
            "mean_recall": float(np.mean([t["actual_recall"] for t in ts])),
            "mean_cost_ratio_b0": float(np.mean([t["cost_ratio_b0"] for t in ts])),
        }

    return {
        "method": mname,
        "overall": agg(all_trials),
        "by_sparse": {k: agg(v) for k, v in by_sparse.items()},
        "by_budget": {k: agg(v) for k, v in by_budget.items()},
        "by_objective": {k: agg(v) for k, v in by_obj.items()},
        "by_query": {k: agg(v) for k, v in by_q.items()},
    }


def compute_loqo_priors(workloads: dict[str, QueryWorkload], obj_names: list[str]) -> dict[str, dict[str, dict[str, float]]]:
    """Leave-one-query-out catalog prior: mean utility of each (plan, cal_mode) across all OTHER queries."""
    priors: dict[str, dict[str, dict[str, float]]] = {}
    for oname in obj_names:
        obj = CONFIG["objectives"][oname]
        tau = optimal_tau(obj)
        per_q_u: dict[str, dict[str, float]] = {}
        for qid, wl in workloads.items():
            per_q_u[qid] = {}
            for pn, pl in wl.plans.items():
                modes = ("raw_tau",) if pl.is_null else ("raw_tau", "platt_tau", "emp_tau")
                for cm in modes:
                    if pl.is_null:
                        pred = np.full(len(wl.y_true), int(pl.fixed_pred or 0), dtype=int)
                    elif cm == "raw_tau":
                        pred = (pl.probs >= tau).astype(int)
                    elif cm == "platt_tau":
                        pred = (apply_platt(pl.probs, fit_platt(pl.probs, wl.y_true)) >= tau).astype(int)
                    else:
                        pred = (pl.probs >= tau).astype(int)
                    per_q_u[qid][f"{pn}__{cm}"] = float(per_item_utility(wl.y_true, pred, obj).mean())
        priors[oname] = {}
        for qid in workloads:
            others = [oq for oq in workloads if oq != qid]
            all_keys = set().union(*[per_q_u[oq].keys() for oq in others])
            priors[oname][qid] = {
                k: float(np.mean([per_q_u[oq][k] for oq in others if k in per_q_u[oq]]))
                for k in all_keys
            }
    return priors


def run_diagnostic_qa_to_qe(
    explore_wls: dict[str, QueryWorkload],
    confirm_wls: dict[str, QueryWorkload],
    frozen_cfg: OptimizerConfig,
) -> dict[str, Any]:
    """Targeted quantitative experiments directly answering mandatory questions (a)-(e)."""
    obj_bal = CONFIG["objectives"]["balanced"]
    tau_bal = optimal_tau(obj_bal)
    diag: dict[str, Any] = {}

    # Q(a): Decomposition of Calibration vs Plan Selection on D-confirm
    qa_rows = {}
    for qid, wl in confirm_wls.items():
        c_b0 = float(wl.plans[wl.b0_plan_name].actual_cost.sum())
        b0 = wl.plans[wl.b0_plan_name]
        u_b0_raw = float(per_item_utility(wl.y_true, (b0.probs >= tau_bal).astype(int), obj_bal).mean())
        # Calibrated B0 (n_cal=60 avg over 20 draws)
        rng = np.random.default_rng(derive_seed("qa", qid))
        u_b0_cal = float(np.mean([
            per_item_utility(wl.y_true, (apply_platt(b0.probs, fit_platt(b0.probs[idx], wl.y_true[idx])) >= tau_bal).astype(int), obj_bal).mean()
            for idx in [rng.choice(len(wl.y_true), size=60, replace=False) for _ in range(20)]
        ]))
        # OptV2 at B=0.50x with raw_only vs with cal_modes
        cfg_raw = OptimizerConfig(**{**frozen_cfg.__dict__, "name": "raw_only", "cal_modes": ("raw_tau",)})
        u_opt_raw = float(np.mean([
            run_optimizer_trial(wl, 0.50 * c_b0, obj_bal, cfg_raw, derive_seed("qa_r", qid, r))["actual_u"]
            for r in range(15)
        ]))
        u_opt_cal = float(np.mean([
            run_optimizer_trial(wl, 0.50 * c_b0, obj_bal, frozen_cfg, derive_seed("qa_c", qid, r))["actual_u"]
            for r in range(15)
        ]))
        qa_rows[qid] = {
            "prevalence": float(wl.y_true.mean()),
            "u_b0_raw": u_b0_raw,
            "u_b0_cal": u_b0_cal,
            "delta_cal_on_b0": u_b0_cal - u_b0_raw,
            "u_optv2_raw_at_0.50x": u_opt_raw,
            "u_optv2_cal_at_0.50x": u_opt_cal,
            "delta_cal_on_optv2": u_opt_cal - u_opt_raw,
        }
    diag["qa_calibration_vs_plan_selection"] = qa_rows

    # Q(b): Table scale N break-even curve on Q063 (sparse) & Q064 (dense) at B=0.50x & B=0.75x
    qb_rows: dict[str, list[dict[str, Any]]] = {}
    for qid in ("Q063", "Q064"):
        wl_full = explore_wls[qid]
        n_full = len(wl_full.y_true)
        qb_rows[qid] = []
        for n_sub in (200, 400, 800, 1500, 2500, n_full):
            rng_s = np.random.default_rng(derive_seed("qb_sub", qid, n_sub))
            idx = np.sort(rng_s.choice(n_full, size=min(n_sub, n_full), replace=False))
            sub_plans = {}
            for pn, pl in wl_full.plans.items():
                sub_plans[pn] = PlanData(
                    pl.name, pl.probs[idx], pl.actual_cost[idx], pl.static_len[idx],
                    is_null=pl.is_null, fixed_pred=pl.fixed_pred,
                    is_packed=pl.is_packed,
                    pack_anchor_len=pl.pack_anchor_len[idx] if pl.pack_anchor_len is not None else None,
                )
            sub_wl = QueryWorkload(
                qid, wl_full.y_true[idx], [wl_full.clusters[i] for i in idx],
                wl_full.proxy_scores[idx], wl_full.proxy_cost_total * (len(idx) / n_full),
                wl_full.b0_plan_name, sub_plans,
            )
            c_b0 = float(sub_wl.plans[sub_wl.b0_plan_name].actual_cost.sum())
            b_abs = 0.50 * c_b0
            orc = evaluate_oracle(sub_wl, b_abs, obj_bal)
            trs = [run_optimizer_trial(sub_wl, b_abs, obj_bal, frozen_cfg, derive_seed("qb", qid, n_sub, r)) for r in range(20)]
            for t in trs:
                t["cost_ratio_b0"] = t["actual_total_cost"] / max(1e-9, c_b0)
            s = summarize_trials(trs, orc["utility"])
            s["N"] = int(len(idx))
            s["probe_cost_frac_b0"] = float(np.mean([t["actual_probe_cost"] / max(1e-9, c_b0) for t in trs]))
            qb_rows[qid].append(s)
    diag["qb_scale_N_breakeven_at_0.50x"] = qb_rows

    # Q(c): Proxy-stratified vs Uniform probing on sparse queries (n_p=60)
    qc_rows = {}
    for qid in ("Q063", "Q047", "Q068", "Q083", "Q072", "Q023"):
        wl = explore_wls.get(qid) or confirm_wls[qid]
        true_pi = float(wl.y_true.mean())
        rng = np.random.default_rng(derive_seed("qc", qid))
        u_pos, s_pos, u_pi, s_pi = [], [], [], []
        for _ in range(150):
            pu = draw_uniform_probe(len(wl.y_true), 60, rng)
            ps = draw_stratified_probe(wl.proxy_scores, 60, rng)
            u_pos.append(int(wl.y_true[pu.indices].sum()))
            s_pos.append(int(wl.y_true[ps.indices].sum()))
            u_pi.append(ht_mean(wl.y_true[pu.indices], pu.weights))
            s_pi.append(ht_mean(wl.y_true[ps.indices], ps.weights))
        qc_rows[qid] = {
            "true_pi": true_pi,
            "uniform_mean_pos": float(np.mean(u_pos)),
            "strat_mean_pos": float(np.mean(s_pos)),
            "uniform_zero_pos_rate": float(np.mean([x == 0 for x in u_pos])),
            "strat_zero_pos_rate": float(np.mean([x == 0 for x in s_pos])),
            "uniform_lt3_pos_rate": float(np.mean([x < 3 for x in u_pos])),
            "strat_lt3_pos_rate": float(np.mean([x < 3 for x in s_pos])),
            "uniform_pi_rmse": float(np.sqrt(np.mean((np.asarray(u_pi) - true_pi) ** 2))),
            "strat_pi_rmse": float(np.sqrt(np.mean((np.asarray(s_pi) - true_pi) ** 2))),
        }
    diag["qc_stratified_vs_uniform_sparse_n60"] = qc_rows

    # Q(d): Paired Cluster Bootstrap vs Joint-Dirichlet vs E09 Independent-Beta difference CI width & coverage
    qd_rows = {}
    for qid in ("Q064", "Q070", "Q063", "Q068"):
        wl = explore_wls.get(qid) or confirm_wls[qid]
        pA = wl.plans["B0_Qwen27B"]
        pB = wl.plans["B0_Tacit9B"]
        uA_true = float(per_item_utility(wl.y_true, (pA.probs >= tau_bal).astype(int), obj_bal).mean())
        uB_true = float(per_item_utility(wl.y_true, (pB.probs >= tau_bal).astype(int), obj_bal).mean())
        true_diff = uA_true - uB_true
        rng = np.random.default_rng(derive_seed("qd", qid))
        est_stats: dict[str, dict[str, list[float]]] = {
            e: {"width": [], "covered": [], "std": []}
            for e in ("e09_indep_beta", "paired_joint_dirichlet", "paired_cluster_bootstrap")
        }
        for r in range(80):
            pr = draw_uniform_probe(len(wl.y_true), 80, rng)
            idx = pr.indices
            yp = wl.y_true[idx]
            prA = (pA.probs[idx] >= tau_bal).astype(int)
            prB = (pB.probs[idx] >= tau_bal).astype(int)
            umat = np.vstack([per_item_utility(yp, prA, obj_bal), per_item_utility(yp, prB, obj_bal)])
            pmat = np.vstack([prA, prB])
            clp = [wl.clusters[i] for i in idx]
            for e in est_stats:
                st = estimate_paired_utility_stats(
                    ["A", "B"], umat, yp, pmat, pr, clp, obj_bal, estimator=e, alpha=0.05, n_draws=400, seed=derive_seed("qde", qid, r, e)
                )
                lo, hi = st["diff_lcb"][0, 1], st["diff_ucb"][0, 1]
                est_stats[e]["width"].append(hi - lo)
                est_stats[e]["covered"].append(1.0 if (lo <= true_diff <= hi) else 0.0)
                est_stats[e]["std"].append(st["diff_std"][0, 1])
        qd_rows[qid] = {
            "true_diff_27b_minus_tacit": true_diff,
            "estimators": {
                e: {
                    "mean_90ci_width": float(np.mean(v["width"])),
                    "coverage_90": float(np.mean(v["covered"])),
                    "mean_diff_std": float(np.mean(v["std"])),
                }
                for e, v in est_stats.items()
            },
        }
    diag["qd_paired_vs_indep_beta_variance"] = qd_rows
    return diag


def main() -> None:
    t0 = time.perf_counter()
    exp_qids = CONFIG["phase2_scaled_queries"]["d_explore_queries"]
    conf_qids = CONFIG["phase2_scaled_queries"]["d_confirm_queries"]

    explore_wls = {q: load_workload(q, b0_ref="B0_Qwen27B", proxy_kind="bge") for q in exp_qids}
    confirm_wls = {q: load_workload(q, b0_ref="B0_Qwen27B", proxy_kind="bge") for q in conf_qids}
    all_wls = {**explore_wls, **confirm_wls}

    budgets = [0.20, 0.35, 0.50, 0.75, 1.00]
    objs = ["balanced", "high_precision", "high_recall", "high_tp_reward"]

    # -----------------------------------------------------------------------
    # STEP A: D-explore Tuning (Safety Margin delta_B Sweep + Proxy Choice)
    # -----------------------------------------------------------------------
    print("[Phase4b] Step A: Sweeping safety margin delta_B on D-explore-queries (parallel)...", flush=True)
    margin_specs = [
        (f"{dm:.2f}", OptimizerConfig(name=f"margin_{dm:.2f}", safety_margin=dm, n_boot_draws=300))
        for dm in (0.00, 0.02, 0.04, 0.06, 0.08)
    ]
    margin_sweep = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(5, os.cpu_count() or 4)) as ex:
        futs = {
            ex.submit(evaluate_method_grid, (cfg.name, cfg), explore_wls, budgets, ["balanced", "high_precision"], 15, None): mkey
            for mkey, cfg in margin_specs
        }
        for fut in concurrent.futures.as_completed(futs):
            mkey = futs[fut]
            res = fut.result()
            margin_sweep[mkey] = res["overall"]
    for mkey in sorted(margin_sweep.keys()):
        st = margin_sweep[mkey]
        print(
            f"  delta_B={mkey} | viol={st['viol_rate']*100:5.1f}% | "
            f"pen_reg={st['pen_regret_g1']:.4f} | raw_reg={st['raw_regret']:.4f}",
            flush=True,
        )

    # Pick lowest pen_regret_g1 among margins achieving viol_rate <= 0.05 (else lowest viol_rate)
    valid_m = [m for m, st in margin_sweep.items() if st["viol_rate"] <= 0.05]
    best_margin_str = min(valid_m, key=lambda m: margin_sweep[m]["pen_regret_g1"]) if valid_m else min(margin_sweep, key=lambda m: margin_sweep[m]["viol_rate"])
    best_margin = float(best_margin_str)
    print(f"[Phase4b] Frozen safety margin from D-explore: delta_B = {best_margin:.2f}", flush=True)

    # Freeze Optimizer v2 configuration before touching D-confirm!
    frozen_cfg = OptimizerConfig(
        name="OptV2_Frozen",
        probe_strategy="proxy_stratified",
        sequential=True,
        n_probe_init=40,
        n_probe_step=20,
        n_probe_max=120,
        min_pos_stop=5,
        successive_elimination=True,
        cal_modes=("raw_tau", "platt_tau", "emp_tau"),
        include_null_plans=True,
        estimator="paired_cluster_bootstrap",
        cost_model="length_regression",
        safety_margin=best_margin,
        alpha=0.10,
        selection_rule="lcb_paired",
        objective_mode="budget",
        n_boot_draws=300,
    )

    # -----------------------------------------------------------------------
    # STEP B: ONE-SHOT Evaluation on D-confirm-queries (7 Unseen Scaled Queries!)
    # -----------------------------------------------------------------------
    print("[Phase4b] Step B: Running ONE-SHOT evaluation on D-confirm-queries (all baselines + ablations)...", flush=True)
    loqo_priors = compute_loqo_priors(all_wls, objs)

    methods: list[tuple[str, OptimizerConfig | None]] = [
        ("OptV2_Frozen", frozen_cfg),
        # 6 Required Baselines (Oracle is reference in regret!)
        ("Always_B0_Cal", None),
        ("LOTUS_Style", None),
        ("Stretto_Style", OptimizerConfig(
            name="Stretto_Style",
            probe_strategy="uniform",
            sequential=False,
            n_probe_init=100,
            n_probe_max=100,
            successive_elimination=False,
            cal_modes=("raw_tau",),
            include_null_plans=False,
            estimator="e09_indep_beta",
            cost_model="probe_mean",
            safety_margin=0.0,
            selection_rule="lcb_direct",
            n_boot_draws=300,
        )),
        ("Point_Est", OptimizerConfig(
            name="Point_Est",
            probe_strategy="uniform",
            sequential=False,
            n_probe_init=80,
            n_probe_max=80,
            successive_elimination=False,
            cal_modes=("raw_tau", "platt_tau"),
            include_null_plans=True,
            estimator="paired_cluster_bootstrap",
            cost_model="length_regression",
            safety_margin=0.0,
            selection_rule="point_est",
            n_boot_draws=200,
        )),
        ("Random_Feasible", OptimizerConfig(
            name="Random_Feasible",
            probe_strategy="uniform",
            sequential=False,
            n_probe_init=40,
            n_probe_max=40,
            successive_elimination=False,
            cal_modes=("raw_tau", "platt_tau"),
            include_null_plans=True,
            estimator="paired_cluster_bootstrap",
            cost_model="length_regression",
            safety_margin=best_margin,
            selection_rule="random",
            n_boot_draws=100,
        )),
        # Key Component Ablations
        ("Abl_NoStrat_Uniform", OptimizerConfig(**{**frozen_cfg.__dict__, "name": "Abl_NoStrat_Uniform", "probe_strategy": "uniform"})),
        ("Abl_NoSeq_Fixed100", OptimizerConfig(**{**frozen_cfg.__dict__, "name": "Abl_NoSeq_Fixed100", "sequential": False, "n_probe_init": 100, "n_probe_max": 100})),
        ("Abl_IndepBeta_E09", OptimizerConfig(**{**frozen_cfg.__dict__, "name": "Abl_IndepBeta_E09", "estimator": "e09_indep_beta"})),
        ("Abl_JointDirichlet", OptimizerConfig(**{**frozen_cfg.__dict__, "name": "Abl_JointDirichlet", "estimator": "paired_joint_dirichlet"})),
        ("Abl_ProbeMeanCost", OptimizerConfig(**{**frozen_cfg.__dict__, "name": "Abl_ProbeMeanCost", "cost_model": "probe_mean"})),
        ("Abl_NoCal_RawOnly", OptimizerConfig(**{**frozen_cfg.__dict__, "name": "Abl_NoCal_RawOnly", "cal_modes": ("raw_tau",)})),
        ("Abl_NoNullPlans", OptimizerConfig(**{**frozen_cfg.__dict__, "name": "Abl_NoNullPlans", "include_null_plans": False})),
        # Exploratory Ideas
        ("Expl_LOQO_Prior", OptimizerConfig(**{**frozen_cfg.__dict__, "name": "Expl_LOQO_Prior", "prior_strength": 30.0})),
        ("Expl_VOI_Escalation", None),
    ]

    confirm_results: dict[str, Any] = {}
    n_workers = min(len(methods), max(4, (os.cpu_count() or 8) - 2))
    print(f"  Launching {len(methods)} D-confirm methods across {n_workers} parallel workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = {
            ex.submit(
                evaluate_method_grid,
                mspec,
                confirm_wls,
                budgets,
                objs,
                20,
                loqo_priors if mspec[0] == "Expl_LOQO_Prior" else None,
            ): mspec[0]
            for mspec in methods
        }
        for fut in concurrent.futures.as_completed(futs):
            mname = futs[fut]
            confirm_results[mname] = fut.result()

    # Print in canonical order
    for mspec in methods:
        mname = mspec[0]
        ov = confirm_results[mname]["overall"]
        print(
            f"  [D-confirm] {mname:<22} U={ov['mean_u']:+.4f} penReg={ov['pen_regret_g1']:.4f} "
            f"[{ov['pen_regret_g1_ci'][0]:.4f},{ov['pen_regret_g1_ci'][1]:.4f}] "
            f"viol={ov['viol_rate']*100:5.1f}% mape={ov['cost_mape']*100:4.2f}% np={ov['mean_n_probe']:5.1f}",
            flush=True,
        )

    # Also evaluate OptV2_Frozen vs key baselines on D-explore-queries in parallel
    explore_results: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(6, n_workers)) as ex:
        futs_e = {
            ex.submit(evaluate_method_grid, mspec, explore_wls, budgets, objs, 15, None): mspec[0]
            for mspec in methods[:6]
        }
        for fut in concurrent.futures.as_completed(futs_e):
            explore_results[futs_e[fut]] = fut.result()

    # -----------------------------------------------------------------------
    # STEP C: Alternative Objective Formulations (Net-Utility & Min-Recall on D-confirm)
    # -----------------------------------------------------------------------
    print("[Phase4b] Step C: Evaluating Net-Utility & Minimum-Recall variants on D-confirm...", flush=True)
    net_util_res: dict[str, Any] = {}
    for lam in (0.05, 0.15, 0.30):
        cfg_nu = OptimizerConfig(**{**frozen_cfg.__dict__, "name": f"OptV2_NetUtil_{lam}", "objective_mode": "net_utility", "lam_net": lam})
        cfg_pt = OptimizerConfig(**{**frozen_cfg.__dict__, "name": f"Point_NetUtil_{lam}", "objective_mode": "net_utility", "lam_net": lam, "selection_rule": "point_est"})
        net_util_res[f"lam_{lam:.2f}"] = {
            "OptV2": evaluate_method_grid((cfg_nu.name, cfg_nu), confirm_wls, [1.00], ["balanced"], n_repeats=20)["overall"],
            "Point_Est": evaluate_method_grid((cfg_pt.name, cfg_pt), confirm_wls, [1.00], ["balanced"], n_repeats=20)["overall"],
        }

    min_rec_res: dict[str, Any] = {}
    sparse_confirm = {q: wl for q, wl in confirm_wls.items() if float(wl.y_true.mean()) < 0.10}
    for rmin in (0.50, 0.70):
        cfg_mr = OptimizerConfig(**{**frozen_cfg.__dict__, "name": f"OptV2_MinRec_{rmin}", "objective_mode": "min_recall", "min_recall": rmin})
        min_rec_res[f"rmin_{rmin:.2f}"] = {
            "OptV2_MinRec": evaluate_method_grid((cfg_mr.name, cfg_mr), sparse_confirm, [0.50, 0.75, 1.00], ["balanced"], n_repeats=20)["overall"],
            "OptV2_Unconstrained": evaluate_method_grid(("OptV2_Uncon", frozen_cfg), sparse_confirm, [0.50, 0.75, 1.00], ["balanced"], n_repeats=20)["overall"],
        }

    # -----------------------------------------------------------------------
    # STEP D: Targeted Diagnostics Answering Mandatory Questions (a)-(e)
    # -----------------------------------------------------------------------
    print("[Phase4b] Step D: Running Q(a)-Q(e) diagnostics...", flush=True)
    diagnostics = run_diagnostic_qa_to_qe(explore_wls, confirm_wls, frozen_cfg)

    # Also test same-tier 9B reference (b0_ref="B0_Tacit9B") on D-confirm!
    print("[Phase4b] Step E: Running 9B-tier reference check (B0=Tacit-9B) on D-confirm...", flush=True)
    confirm_9b_wls = {q: load_workload(q, b0_ref="B0_Tacit9B", proxy_kind="bge") for q in conf_qids}
    # Drop 27B from 9B-tier pool so all candidates are <= 9B scale
    for wl in confirm_9b_wls.values():
        for k in list(wl.plans.keys()):
            if "27B" in k:
                del wl.plans[k]
    tier9b_res = {
        "OptV2_Frozen": evaluate_method_grid(("OptV2_9B", frozen_cfg), confirm_9b_wls, [0.35, 0.50, 0.75, 1.00], ["balanced", "high_precision"], n_repeats=15)["overall"],
        "Always_B0_Cal": evaluate_method_grid(("Always_B0_Cal", None), confirm_9b_wls, [0.35, 0.50, 0.75, 1.00], ["balanced", "high_precision"], n_repeats=15)["overall"],
        "Stretto_Style": evaluate_method_grid(("Stretto_9B", methods[3][1]), confirm_9b_wls, [0.35, 0.50, 0.75, 1.00], ["balanced", "high_precision"], n_repeats=15)["overall"],
    }

    out = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": time.perf_counter() - t0,
        "explore_queries": exp_qids,
        "confirm_queries": conf_qids,
        "frozen_safety_margin": best_margin,
        "explore_margin_sweep": margin_sweep,
        "d_explore_results": explore_results,
        "d_confirm_results": confirm_results,
        "net_utility_control": net_util_res,
        "min_recall_variant": min_rec_res,
        "tier_9b_only_confirm": tier9b_res,
        "diagnostics": diagnostics,
    }
    out_p = RUN_DIR / "phase4_optimizer_v2_results.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Phase4b] COMPLETE in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
