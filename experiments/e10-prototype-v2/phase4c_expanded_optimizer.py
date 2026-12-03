#!/usr/bin/env python3
"""Phase 4c: Side-by-side Optimizer Prototype v2 comparison on Original E10 Pool vs Phase 3b Expanded Operator Pool
(adding OP-17, OP-06, OP-03, OP-02a, OP-01_J4 strictly on their valid query domains), preserving all original E10 results intact."""
from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common import CONFIG, RUN_DIR, derive_seed
from optimizer_v2 import OptimizerConfig, PlanData, QueryWorkload, evaluate_oracle, run_optimizer_trial
from phase4_run_optimizer import evaluate_method_grid, load_workload

P3B_ADDITIONS = RUN_DIR / "phase3b" / "extended_pool_additions.json"
P4_ORIG = RUN_DIR / "phase4_optimizer_v2_results.json"


def load_expanded_workload(qid: str, additions: dict[str, dict[str, Any]], include_neg_op17: bool = False) -> QueryWorkload:
    wl = load_workload(qid, b0_ref="B0_Qwen27B", proxy_kind="bge")
    raw = json.loads((RUN_DIR / "phase4" / "scaled_pool" / f"{qid}.json").read_text(encoding="utf-8"))
    char_len = np.asarray(raw["char_lens"], dtype=float)
    for pname, pobj in (additions.get(qid) or {}).items():
        # By default respect OP-17's transitivity guard (skip Q083 non-transitive negative control unless explicitly tested)
        if not include_neg_op17 and qid == "Q083" and pname.startswith("OP17_"):
            continue
        wl.plans[pname] = PlanData(
            name=pname,
            probs=np.asarray(pobj["probs"], dtype=float),
            actual_cost=np.asarray(pobj["actual_cost"], dtype=float),
            static_len=char_len,
            model_family=pobj.get("model_family", ""),
            operator_family=pobj.get("operator_family", ""),
        )
    return wl


def audit_plan_selection_counts(
    wls: dict[str, QueryWorkload],
    cfg: OptimizerConfig,
    budgets: list[float],
    obj_name: str = "balanced",
    n_repeats: int = 15,
) -> dict[str, dict[str, int]]:
    """Record how often the optimizer dynamically selects each plan per query (e.g., OP-17/OP-06/OP-03/OP-01)."""
    obj = CONFIG["objectives"][obj_name]
    out: dict[str, dict[str, int]] = {}
    for qid, wl in wls.items():
        c_b0 = float(wl.plans[wl.b0_plan_name].actual_cost.sum())
        cnt: Counter[str] = Counter()
        for bf in budgets:
            for rep in range(n_repeats):
                sd = derive_seed("p4c_sel", cfg.name, qid, obj_name, f"{bf:.2f}", rep)
                tr = run_optimizer_trial(wl, bf * c_b0, obj, cfg, seed=sd)
                cnt[tr["chosen_plan"]] += 1
        out[qid] = dict(cnt.most_common())
    return out


def compute_oracle_mean_utility(wls: dict[str, QueryWorkload], budgets: list[float], objs: list[str]) -> dict[str, float]:
    per_q: dict[str, list[float]] = {q: [] for q in wls}
    all_u = []
    for qid, wl in wls.items():
        c_b0 = float(wl.plans[wl.b0_plan_name].actual_cost.sum())
        for oname in objs:
            obj = CONFIG["objectives"][oname]
            for bf in budgets:
                u = evaluate_oracle(wl, bf * c_b0, obj)["utility"]
                per_q[qid].append(u)
                all_u.append(u)
    res = {"overall": float(np.mean(all_u))}
    for q, vals in per_q.items():
        res[q] = float(np.mean(vals))
    return res


def main() -> None:
    t0 = time.perf_counter()
    additions = json.loads(P3B_ADDITIONS.read_text(encoding="utf-8"))
    orig_p4 = json.loads(P4_ORIG.read_text(encoding="utf-8"))
    best_margin = float(orig_p4["frozen_safety_margin"])

    exp_qids = CONFIG["phase2_scaled_queries"]["d_explore_queries"]
    conf_qids = CONFIG["phase2_scaled_queries"]["d_confirm_queries"]
    budgets = [0.20, 0.35, 0.50, 0.75, 1.00]
    objs = ["balanced", "high_precision", "high_recall", "high_tp_reward"]

    orig_conf_wls = {q: load_workload(q) for q in conf_qids}
    expd_conf_wls = {q: load_expanded_workload(q, additions) for q in conf_qids}
    orig_exp_wls = {q: load_workload(q) for q in exp_qids}
    expd_exp_wls = {q: load_expanded_workload(q, additions) for q in exp_qids}

    # Exact same frozen configs from Phase 4b (zero retuning!)
    cfg_optv2 = OptimizerConfig(
        name="OptV2_Frozen_Expanded",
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
    cfg_unif = OptimizerConfig(**{**cfg_optv2.__dict__, "name": "UnifSeq_Expanded", "probe_strategy": "uniform"})
    cfg_stretto = OptimizerConfig(
        name="Stretto_Expanded",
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
    )
    cfg_point = OptimizerConfig(
        name="PointEst_Expanded",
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
    )

    methods = [
        ("OptV2_Frozen_Expanded", cfg_optv2),
        ("UnifSeq_Expanded", cfg_unif),
        ("Stretto_Expanded", cfg_stretto),
        ("PointEst_Expanded", cfg_point),
    ]

    print("[Phase 4c] Running Expanded-Pool comparison on D-confirm (parallel)...", flush=True)
    expd_confirm_res: dict[str, Any] = {}
    expd_explore_res: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        futs_c = {ex.submit(evaluate_method_grid, ms, expd_conf_wls, budgets, objs, 20, None): ms[0] for ms in methods}
        futs_e = {ex.submit(evaluate_method_grid, ms, expd_exp_wls, budgets, objs, 15, None): ms[0] for ms in methods[:2]}
        for f in concurrent.futures.as_completed(futs_c):
            expd_confirm_res[futs_c[f]] = f.result()
        for f in concurrent.futures.as_completed(futs_e):
            expd_explore_res[futs_e[f]] = f.result()

    orc_orig_c = compute_oracle_mean_utility(orig_conf_wls, budgets, objs)
    orc_expd_c = compute_oracle_mean_utility(expd_conf_wls, budgets, objs)
    orc_orig_e = compute_oracle_mean_utility(orig_exp_wls, budgets, objs)
    orc_expd_e = compute_oracle_mean_utility(expd_exp_wls, budgets, objs)

    sel_confirm = audit_plan_selection_counts(expd_conf_wls, cfg_unif, budgets, "balanced", n_repeats=15)
    sel_explore = audit_plan_selection_counts(expd_exp_wls, cfg_unif, budgets, "balanced", n_repeats=15)

    out = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": time.perf_counter() - t0,
        "added_plans_by_query": {q: sorted(list(v.keys())) for q, v in additions.items()},
        "oracle_utility_confirm": {"original_pool": orc_orig_c, "expanded_pool": orc_expd_c},
        "oracle_utility_explore": {"original_pool": orc_orig_e, "expanded_pool": orc_expd_e},
        "d_confirm_original_ref": {
            "OptV2_Frozen": orig_p4["d_confirm_results"]["OptV2_Frozen"]["overall"],
            "Abl_NoStrat_Uniform": orig_p4["d_confirm_results"]["Abl_NoStrat_Uniform"]["overall"],
            "Stretto_Style": orig_p4["d_confirm_results"]["Stretto_Style"]["overall"],
            "Point_Est": orig_p4["d_confirm_results"]["Point_Est"]["overall"],
        },
        "d_confirm_expanded": expd_confirm_res,
        "d_explore_expanded": expd_explore_res,
        "plan_selection_counts_balanced": {"D-confirm": sel_confirm, "D-explore": sel_explore},
    }
    out_p = RUN_DIR / "phase4c_expanded_optimizer_results.json"
    out_p.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Phase 4c: Original Pool vs Expanded Pool (D-confirm) ===", flush=True)
    print(f"Oracle mean U: orig={orc_orig_c['overall']:+.4f} -> expanded={orc_expd_c['overall']:+.4f} (delta={orc_expd_c['overall']-orc_orig_c['overall']:+.4f})")
    for orig_k, exp_k in (
        ("OptV2_Frozen", "OptV2_Frozen_Expanded"),
        ("Abl_NoStrat_Uniform", "UnifSeq_Expanded"),
        ("Stretto_Style", "Stretto_Expanded"),
        ("Point_Est", "PointEst_Expanded"),
    ):
        o = out["d_confirm_original_ref"][orig_k]
        e = expd_confirm_res[exp_k]["overall"]
        print(
            f"  {orig_k:<21}: ORIG U={o['mean_u']:+.4f} penReg={o['pen_regret_g1']:.4f} viol={o['viol_rate']*100:4.1f}% | "
            f"EXPD U={e['mean_u']:+.4f} penReg={e['pen_regret_g1']:.4f} viol={e['viol_rate']*100:4.1f}% np={e['mean_n_probe']:4.1f}"
        )
    print("\n=== Per-Query Utility Lift on Affected Queries (UnifSeq Original vs Expanded, D-confirm) ===")
    for q in ["Q044", "Q023", "Q068", "Q072"]:
        uo = orig_p4["d_confirm_results"]["Abl_NoStrat_Uniform"]["by_query"][q]
        ue = expd_confirm_res["UnifSeq_Expanded"]["by_query"][q]
        print(
            f"  {q}: Orc {orc_orig_c[q]:+.4f}->{orc_expd_c[q]:+.4f} | "
            f"UnifSeq U {uo['mean_u']:+.4f}->{ue['mean_u']:+.4f} | penReg {uo['pen_regret_g1']:.4f}->{ue['pen_regret_g1']:.4f} | "
            f"top_plans={list(sel_confirm[q].items())[:4]}"
        )
    print(f"\n[Phase 4c] COMPLETE in {time.perf_counter()-t0:.1f}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
