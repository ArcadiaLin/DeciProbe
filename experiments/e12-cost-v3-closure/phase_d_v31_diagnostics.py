#!/usr/bin/env python3
"""Separate v3.1 Root-Cause Diagnostics (preserves frozen v3.0 results in phase_d_dag_and_v3_results.json untouched!).

Verifies two root-cause diagnoses discovered in frozen v3.0:
  1. T1-v3.1 (Isolated L0 ShortCircuit + OP-17 Active-EQ): Do NOT feed heuristic L0 hits into
     OP-17 Union-Find / neq graph closure (prevents 7.3% L0 error from poisoning graph transitivity).
  2. Deployable Ref-v3.1: Compare uncalibrated T-Decision-1-9B (ECE=0.104) vs well-calibrated
     Qwen3.8-27B non-think (ECE=0.045) as deployable local reference model (ZERO y_true access!).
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

from common import CONFIG as E10_CONFIG, apply_platt, derive_seed, fit_platt, load_d_query_items, optimal_tau, per_item_utility
from ledger import RUN_DIR, utc_now
from optimizer_v2 import evaluate_oracle as v2_evaluate_oracle
from optimizer_v3 import ActiveGraphPlanExecutor, ExecutionState, OptimizerV3Config, ReferenceProvider, evaluate_trial_external, run_optimizer_v3
from phase3_retest_operators import short_circuit_decide
from phase_c_operator_audit import load_cost_rates
from phase_d_dag_and_v3_eval import build_v3_and_v2_workloads, summarize_v3_v2_trials

SCALED_DIR = RUN_DIR / "scaled_tdecision"
OBJ_BAL = E10_CONFIG["objectives"]["balanced"]
TAU_BAL = optimal_tau(OBJ_BAL)


def diag_t1_isolated(rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    td9_b0 = json.loads((SCALED_DIR / "t_decision_1_9b_b0_scaled12.json").read_text(encoding="utf-8"))["queries"]
    _, items68 = load_d_query_items("Q068", "D-all")
    y68 = np.asarray([it["label"] for it in items68], dtype=int)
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

    out = {}
    for sl_name, sl_m in (("confirm_30e_870", conf_m), ("all_60e_3540", np.ones(len(items68), dtype=bool))):
        idx = np.flatnonzero(sl_m)
        y_s = y68[idx]
        c_b0_tot = float(c9_68[idx].sum())
        sc_s = [sc68[i] for i in idx]
        # Isolated composition: L0 decides hit edges; ONLY unresolved edges run Active-EQ WITHOUT L0 mutating Union-Find/neq!
        unres_pos = [j for j, v in enumerate(sc_s) if v is None]
        st = ExecutionState()
        ex = ActiveGraphPlanExecutor(
            f"T1_v31_iso_{sl_name}", model_family="td9b", judge_call_prefix="j9",
            left_ids=[lids68[idx[j]] for j in unres_pos], right_ids=[rids68[idx[j]] for j in unres_pos],
            base_probs=p9_cal[[idx[j] for j in unres_pos]], base_costs=c9_68[[idx[j] for j in unres_pos]],
            static_len=np.ones(len(unres_pos)), mode="active_eq",
        )
        r_unres = ex.materialize_on_indices(st, np.arange(len(unres_pos)), stage="exec")
        p_comb = np.zeros(len(idx), dtype=float)
        for j, v in enumerate(sc_s):
            if v is not None:
                p_comb[j] = float(v)
        for k_pos, j in enumerate(unres_pos):
            p_comb[j] = float(r_unres["probs"][k_pos])
        u_iso = float(per_item_utility(y_s, (p_comb >= TAU_BAL).astype(int), OBJ_BAL).mean())
        u_b0 = float(per_item_utility(y_s, (p9_cal[idx] >= TAU_BAL).astype(int), OBJ_BAL).mean())
        out[sl_name] = {
            "B0_Cal_9B_u": u_b0,
            "T1_v31_isolated_u": u_iso,
            "T1_v31_isolated_cost_ratio": st.total_cost / c_b0_tot,
            "T1_v31_isolated_calls": len(st.call_ledger),
        }
    return out


def diag_deployable_ref_27b(rates: dict[str, dict[str, float]]) -> dict[str, Any]:
    td_b0 = {
        m: json.loads((SCALED_DIR / f"{m}_b0_scaled12.json").read_text(encoding="utf-8"))["queries"]
        for m in ("t_decision_1_2b", "t_decision_1_4b", "t_decision_1_9b")
    }
    td_ops = {
        m: json.loads((SCALED_DIR / f"{m}_ops.json").read_text(encoding="utf-8"))
        for m in ("t_decision_1_2b", "t_decision_1_4b", "t_decision_1_9b")
    }
    reg_qids = E10_CONFIG["phase2_scaled_queries"]["d_confirm_queries"]
    budget_fracs = [0.25, 0.45, 0.70, 1.00, 1.50]
    obj_names = ["balanced", "high_precision", "high_recall", "high_tp_reward"]
    cfg_v3_ad = OptimizerV3Config(name="V31_Ref27B", probe_mode="adaptive_gated", n_probe_stage1=20, n_probe_max=100, safety_margin=0.02, n_boot_draws=200)

    trials_27b_ref = []
    for qid in reg_qids:
        ed, wl, y, _, cb = build_v3_and_v2_workloads(qid, rates, td_b0, td_ops, reference_mode="local_reference_model")
        # Swap deployable reference from uncalibrated TDec9B (ECE=0.104) to well-calibrated Qwen3.8-27B (ECE=0.045)!
        p27 = wl.plans["B0_Qwen27B"].probs
        c27 = wl.plans["B0_Qwen27B"].actual_cost
        ed.reference = ReferenceProvider(
            mode="local_reference_model",
            source_name="qwen38_27b_nonthink",
            deployable=True,
            ref_probs=p27,
            ref_item_costs=c27,
            ref_model_call_prefix="model::q27b",
            oracle_y_true=None,
            ref_threshold=0.50,
        )
        for oname in obj_names:
            obj = E10_CONFIG["objectives"][oname]
            for bf in budget_fracs:
                b_abs = bf * cb
                orc = v2_evaluate_oracle(wl, b_abs, obj)
                for rep in range(6):
                    sd = derive_seed("v31_ref27", qid, oname, f"{bf:.2f}", rep)
                    ro = run_optimizer_v3(ed, b_abs, obj, cfg_v3_ad, seed=sd, c_b0_ref=cb)
                    ext = evaluate_trial_external(ro, y, obj, b_abs, cb, oracle_u=orc["utility"])
                    ext["qid"] = qid
                    trials_27b_ref.append(ext)
    return summarize_v3_v2_trials(trials_27b_ref, "V31_Deployable_RefQwen27B")


def main() -> None:
    t0 = time.perf_counter()
    rates = load_cost_rates()
    b27_p = RUN_DIR / "bench_qwen38_27b.json"
    if b27_p.exists():
        b27 = json.loads(b27_p.read_text(encoding="utf-8"))
        j = b27.get("radix_warm_join_q064") or b27["cache_cold_join_q064"]
        f = b27.get("radix_warm_filter_q047") or b27["cache_cold_filter_q047"]
        rates["qwen38_27b_nonthink"] = {
            "ms_per_tok_join": j["median_gpu_ms_per_op"] / max(1.0, j["mean_prompt_tokens"]),
            "ms_per_tok_filter": f["median_gpu_ms_per_op"] / max(1.0, f["mean_prompt_tokens"]),
        }
    res = {
        "created_utc": utc_now(),
        "note": "Separate v3.1 root-cause diagnostics; frozen v3.0 results remain untouched in phase_d_dag_and_v3_results.json.",
        "T1_v31_isolated_L0_plus_OP17": diag_t1_isolated(rates),
        "V31_Deployable_RefQwen27B": diag_deployable_ref_27b(rates),
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    out_p = RUN_DIR / "phase_d_v31_diagnostics.json"
    out_p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
