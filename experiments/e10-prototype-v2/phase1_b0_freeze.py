#!/usr/bin/env python3
"""Phase 1: Unified & Frozen B0 Protocol across 4 models on 10 D-only queries (D-explore + one-shot D-confirm)."""
from __future__ import annotations

import asyncio
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from common import (
    CONFIG,
    RUN_DIR,
    DurableGeminiDMClient,
    DurableSGLangClient,
    apply_platt,
    cluster_bootstrap_ci,
    compute_binary_metrics,
    derive_seed,
    extract_label_probs,
    fit_empirical_tau,
    fit_isotonic,
    fit_platt,
    load_d_query_items,
    optimal_tau,
    parse_dm_noul,
    per_item_utility,
    sha256_json,
)
from prompts_b0 import (
    DM_VARIANTS,
    LLM_VARIANTS,
    build_gemini_dm_payload,
    build_llm_prompt,
    build_tacit_item,
)

TORCH_PY = "/home/lzx/projs/textual-view/experiments/semstats-semceb-sf1000/.venv/bin/python"
LOCAL_RUNNER = str(EXP_DIR / "local_gpu_runner.py")
PHASE1_DIR = RUN_DIR / "phase1"


def load_phase1_dataset() -> dict[str, dict[str, Any]]:
    """Load 10 balanced D-only queries with verified positive counts in both D-explore and D-confirm."""
    queries = CONFIG["phase1_queries"]
    ds: dict[str, dict[str, Any]] = {}
    for qid in queries:
        ds[qid] = {}
        for subsplit in ("D-explore", "D-confirm"):
            # Initial slice sizing
            if qid == "Q047":
                meta, items = load_d_query_items(qid, subsplit, max_filter=300)
            elif qid in ("Q000", "Q007", "Q014", "Q044"):
                meta, items = load_d_query_items(qid, subsplit, max_filter=250)
                if sum(it["label"] for it in items) < 5:
                    meta, items = load_d_query_items(qid, subsplit, max_filter=300)
            elif qid == "Q071":
                meta, items = load_d_query_items(qid, subsplit, max_left=20, max_right=20)
            else:
                meta, items = load_d_query_items(qid, subsplit, max_left=20, max_right=20)
                if sum(it["label"] for it in items) < 5:
                    meta, items = load_d_query_items(qid, subsplit, max_left=25, max_right=25)
            pos = sum(it["label"] for it in items)
            print(f"[Phase1 data] {qid} {subsplit:<9} n={len(items):4d} pos={pos:3d} ({pos/max(1,len(items))*100:5.1f}%)", flush=True)
            assert pos >= 3, f"{qid} {subsplit} has too few positives ({pos})"
            ds[qid][subsplit] = {"meta": meta, "items": items}
    return ds


async def run_qwen35_all(ds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run all 4 LLM variants on local SGLang Qwen3.5-9B (GPU 1)."""
    client = DurableSGLangClient(concurrency=24, use_cache=True)
    out: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {}
    t0 = time.perf_counter()
    for var in LLM_VARIANTS:
        out[var] = {}
        for qid, sp_dict in ds.items():
            out[var][qid] = {}
            for subsplit, pack in sp_dict.items():
                built = [build_llm_prompt(var, it) for it in pack["items"]]
                prompts = [b["full_prompt"] for b in built]
                recs, dt = await client.run_batch(prompts, max_tokens=1, logprobs=20, cache_tag=f"p1_{var}")
                rows = []
                for b, r in zip(built, recs):
                    p, mass = extract_label_probs(r["top_logprobs"], b["pos_labels"], b["neg_labels"])
                    rows.append({
                        "prob": float(p),
                        "mass": float(mass),
                        "prompt_tokens": int(r["prompt_tokens"]),
                        "cached_tokens": int(r["cached_tokens"]),
                    })
                out[var][qid][subsplit] = rows
        print(
            f"[Qwen3.5-9B] finished {var} (live={client.live_calls} cache={client.cache_hits} wall={time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
    return out


def prepare_and_launch_local_gpu_jobs(ds: dict[str, dict[str, Any]]) -> tuple[subprocess.Popen, subprocess.Popen, dict[str, Any]]:
    """Serialize inputs for Tacit-9B (GPU 2) and Qwen3.8-27B non-thinking (GPU 3) and launch BOTH in parallel!"""
    PHASE1_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Tacit-9B (4 DM variants)
    tacit_jobs: list[dict[str, Any]] = []
    tacit_index: list[tuple[str, str, str, int]] = []
    for var in DM_VARIANTS:
        for qid, sp_dict in ds.items():
            for subsplit, pack in sp_dict.items():
                for idx, it in enumerate(pack["items"]):
                    tacit_jobs.append(build_tacit_item(var, it))
                    tacit_index.append((var, qid, subsplit, idx))
    tacit_in = PHASE1_DIR / "tacit_in.json"
    tacit_out = PHASE1_DIR / "tacit_out.json"
    tacit_in.write_text(json.dumps(tacit_jobs), encoding="utf-8")

    # 2. Qwen3.8-27B non-thinking (4 LLM variants)
    q27_jobs: list[dict[str, Any]] = []
    q27_index: list[tuple[str, str, str, int]] = []
    for var in LLM_VARIANTS:
        for qid, sp_dict in ds.items():
            for subsplit, pack in sp_dict.items():
                for idx, it in enumerate(pack["items"]):
                    q27_jobs.append(build_llm_prompt(var, it))
                    q27_index.append((var, qid, subsplit, idx))
    q27_in = PHASE1_DIR / "q27_in.json"
    q27_out = PHASE1_DIR / "q27_out.json"
    q27_in.write_text(json.dumps(q27_jobs), encoding="utf-8")

    env_tacit = dict(os.environ, CUDA_VISIBLE_DEVICES="2")
    env_q27 = dict(os.environ, CUDA_VISIBLE_DEVICES="3")

    p_tacit = subprocess.Popen(
        [TORCH_PY, LOCAL_RUNNER, "--task", "tacit", "--input", str(tacit_in), "--output", str(tacit_out), "--batch-size", "16"],
        env=env_tacit,
    )
    p_q27 = subprocess.Popen(
        [TORCH_PY, LOCAL_RUNNER, "--task", "qwen27b", "--input", str(q27_in), "--output", str(q27_out), "--batch-size", "12"],
        env=env_q27,
    )
    print(f"[Phase1] Launched parallel GPU jobs: Tacit-9B(GPU2, n={len(tacit_jobs)}) & Qwen3.8-27B(GPU3, n={len(q27_jobs)})", flush=True)
    return p_tacit, p_q27, {
        "tacit_index": tacit_index,
        "tacit_out": tacit_out,
        "q27_index": q27_index,
        "q27_out": q27_out,
    }


def unpack_local_gpu_outputs(ds: dict[str, dict[str, Any]], meta: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    tacit_raw = json.loads(meta["tacit_out"].read_text(encoding="utf-8"))
    tacit_res: dict[str, Any] = {}
    for (var, qid, subsplit, idx), r in zip(meta["tacit_index"], tacit_raw["results"]):
        tacit_res.setdefault(var, {}).setdefault(qid, {}).setdefault(subsplit, []).append({
            "prob": float(r["probs"]["Yes"]),
            "mass": float(r["mass"]),
            "prompt_tokens": int(r["prompt_tokens"]),
        })

    q27_raw = json.loads(meta["q27_out"].read_text(encoding="utf-8"))
    q27_res: dict[str, Any] = {}
    for (var, qid, subsplit, idx), r in zip(meta["q27_index"], q27_raw["results"]):
        q27_res.setdefault(var, {}).setdefault(qid, {}).setdefault(subsplit, []).append({
            "prob": float(r["prob"]),
            "mass": float(r["mass"]),
            "prompt_tokens": int(r["prompt_tokens"]),
        })
    return tacit_res, q27_res


async def run_gemini_dm_all(ds: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Run 3 DM variants (D1_famA_9seg, D2_famB_g5, D3_spec_9seg_clean) on gemini-decision-1 LAST."""
    dm = DurableGeminiDMClient(concurrency=int(CONFIG["cloud_budget"]["concurrency"]))
    variants = ["D1_famA_9seg", "D2_famB_g5", "D3_spec_9seg_clean"]

    # First check exact cache hit rate across all 3 variants before making any live calls
    print("[Phase1 Gemini DM] Checking archived + durable disk cache hits...", flush=True)
    for var in variants:
        tot_h, tot_m = 0, 0
        for qid, sp_dict in ds.items():
            for subsplit, pack in sp_dict.items():
                raw_c = pack["meta"].get("filter")
                payloads = [build_gemini_dm_payload(var, it, raw_cond_for_g5=raw_c) for it in pack["items"]]
                h, m = dm.count_cached(payloads)
                tot_h += h
                tot_m += m
        print(f"  {var:<20} cache_hits={tot_h:5d}  live_needed={tot_m:5d}", flush=True)

    out: dict[str, Any] = {}
    for var in variants:
        out[var] = {}
        for qid, sp_dict in ds.items():
            out[var][qid] = {}
            for subsplit, pack in sp_dict.items():
                raw_c = pack["meta"].get("filter")
                payloads = [build_gemini_dm_payload(var, it, raw_cond_for_g5=raw_c) for it in pack["items"]]
                recs, st = await dm.run_batch(payloads, tag=f"phase1_{var}_{qid}_{subsplit}", allow_live=True)
                rows = []
                for r in recs:
                    p, toks = parse_dm_noul(r, "verdict")
                    rows.append({"prob": float(p), "mass": 1.0, "prompt_tokens": int(toks)})
                out[var][qid][subsplit] = rows
                if st["live_calls"] > 0:
                    print(
                        f"  [GeminiDM] {var} {qid} {subsplit:<9} live={st['live_calls']:4d} cache={st['cache_hits']:4d} "
                        f"tok={st['live_input_tokens']:,} cum={st['cum_live_input_tokens']:,}",
                        flush=True,
                    )
    return out


def evaluate_model_variants(
    model_name: str,
    model_res: dict[str, Any],
    ds: dict[str, dict[str, Any]],
    variant_meta: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate all variants on D-explore (selection) and ONCE on D-confirm (confirmation)."""
    variants = list(model_res.keys())
    queries = list(ds.keys())

    def eval_split(subsplit: str) -> dict[str, Any]:
        per_var: dict[str, Any] = {}
        for var in variants:
            q_metrics: dict[str, Any] = {}
            aucs, f1s, eces, briers, toks, masses = [], [], [], [], [], []
            for qid in queries:
                items = ds[qid][subsplit]["items"]
                rows = model_res[var][qid][subsplit]
                y = np.asarray([it["label"] for it in items], dtype=int)
                p = np.asarray([r["prob"] for r in rows], dtype=float)
                m = compute_binary_metrics(y, p, threshold=0.5, obj=CONFIG["objectives"]["balanced"])
                m["mean_tokens"] = float(np.mean([r["prompt_tokens"] for r in rows]))
                m["mean_mass"] = float(np.mean([r["mass"] for r in rows]))
                q_metrics[qid] = m
                aucs.append(m["auc"])
                f1s.append(m["f1"])
                eces.append(m["ece"])
                briers.append(m["brier"])
                toks.append(m["mean_tokens"])
                masses.append(m["mean_mass"])
            per_var[var] = {
                "mean_auc": float(np.mean(aucs)),
                "mean_f1": float(np.mean(f1s)),
                "mean_ece": float(np.mean(eces)),
                "mean_brier": float(np.mean(briers)),
                "mean_tokens": float(np.mean(toks)),
                "mean_mass": float(np.mean(masses)),
                "prompt_structure_compliant": bool(variant_meta[var]["prompt_structure_compliant"]),
                "per_query": q_metrics,
            }

        # Paired entity-clustered bootstrap CI of macro-mean AUC difference vs best variant
        top_var = max(variants, key=lambda v: per_var[v]["mean_auc"])
        paired_vs_top: dict[str, dict[str, float]] = {}
        n_boot = 600
        # Build per-query cluster arrays
        q_cluster_idx: dict[str, list[np.ndarray]] = {}
        for qid in queries:
            items = ds[qid][subsplit]["items"]
            cl_map: dict[str, list[int]] = {}
            for i, it in enumerate(items):
                cl_map.setdefault(it["cluster"], []).append(i)
            q_cluster_idx[qid] = [np.asarray(cl_map[k], dtype=int) for k in sorted(cl_map.keys())]

        rng = np.random.default_rng(derive_seed("phase1_boot", model_name, subsplit))
        boot_aucs: dict[str, list[float]] = {v: [] for v in variants}
        for _ in range(n_boot):
            # Shared cluster draw across all variants on each query (true paired cluster bootstrap!)
            var_q_aucs = {v: [] for v in variants}
            for qid in queries:
                cl_arrs = q_cluster_idx[qid]
                draw = rng.integers(0, len(cl_arrs), size=len(cl_arrs))
                idx = np.concatenate([cl_arrs[d] for d in draw])
                y = np.asarray([ds[qid][subsplit]["items"][i]["label"] for i in idx], dtype=int)
                if len(np.unique(y)) < 2:
                    continue
                for v in variants:
                    p = np.asarray([model_res[v][qid][subsplit][i]["prob"] for i in idx], dtype=float)
                    var_q_aucs[v].append(float(roc_auc_score(y, p)))
            for v in variants:
                if var_q_aucs[v]:
                    boot_aucs[v].append(float(np.mean(var_q_aucs[v])))

        top_arr = np.asarray(boot_aucs[top_var])
        for v in variants:
            diff = top_arr - np.asarray(boot_aucs[v])
            paired_vs_top[v] = {
                "diff_point": float(per_var[top_var]["mean_auc"] - per_var[v]["mean_auc"]),
                "ci_lo": float(np.quantile(diff, 0.025)),
                "ci_hi": float(np.quantile(diff, 0.975)),
                "tied_within_ci": bool(np.quantile(diff, 0.025) <= 0.0),
            }
        return {"per_variant": per_var, "top_raw_auc": top_var, "paired_vs_top": paired_vs_top}

    exp_res = eval_split("D-explore")
    conf_res = eval_split("D-confirm")

    # Apply exact selection rule on D-explore
    tied_exp = [v for v in variants if exp_res["paired_vs_top"][v]["tied_within_ci"]]
    # Tie-breaker: (1) prompt_structure.md compliant, (2) fewer mean_tokens, (3) higher mean_auc
    selected_explore = sorted(
        tied_exp,
        key=lambda v: (
            not exp_res["per_variant"][v]["prompt_structure_compliant"],
            round(exp_res["per_variant"][v]["mean_tokens"], 2),
            -exp_res["per_variant"][v]["mean_auc"],
        ),
    )[0]

    # One-shot confirmation on D-confirm
    conf_diff = conf_res["paired_vs_top"][selected_explore]
    rank_reversed_sig = not conf_diff["tied_within_ci"]

    # Combined D winner if rank reversed significantly
    if rank_reversed_sig:
        comb_auc = {
            v: 0.5 * (exp_res["per_variant"][v]["mean_auc"] + conf_res["per_variant"][v]["mean_auc"])
            for v in variants
        }
        final_frozen = max(variants, key=lambda v: comb_auc[v])
        protocol_sensitive = True
    else:
        final_frozen = selected_explore
        protocol_sensitive = False

    return {
        "model": model_name,
        "D-explore": exp_res,
        "D-confirm": conf_res,
        "tied_on_explore": tied_exp,
        "selected_on_explore": selected_explore,
        "confirmed_within_ci": not rank_reversed_sig,
        "protocol_sensitive": protocol_sensitive,
        "frozen_variant": final_frozen,
    }


def evaluate_b0_cal(
    frozen_variants: dict[str, str],
    all_model_res: dict[str, dict[str, Any]],
    ds: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare B0 Raw vs B0-Cal (Platt, Isotonic, Empirical-tau) on frozen B0 across 4 objectives.
    Evaluates both (a) D-explore -> D-confirm full transfer and (b) small within-query label sample n_cal in {20, 40, 80}.
    """
    out: dict[str, Any] = {}
    for model_name, var in frozen_variants.items():
        m_out: dict[str, Any] = {"variant": var, "by_objective": {}}
        for obj_name, obj in CONFIG["objectives"].items():
            tau = optimal_tau(obj)
            methods = ["raw_tau", "all_reject", "platt_full_exp", "isotonic_full_exp", "emp_tau_full_exp", "platt_n40", "platt_n80"]
            per_m: dict[str, list[float]] = {k: [] for k in methods}
            per_q_detail: dict[str, dict[str, float]] = {}

            for qid in ds:
                y_exp = np.asarray([it["label"] for it in ds[qid]["D-explore"]["items"]], dtype=int)
                p_exp = np.asarray([r["prob"] for r in all_model_res[model_name][var][qid]["D-explore"]], dtype=float)
                y_conf = np.asarray([it["label"] for it in ds[qid]["D-confirm"]["items"]], dtype=int)
                p_conf = np.asarray([r["prob"] for r in all_model_res[model_name][var][qid]["D-confirm"]], dtype=float)

                u_raw = float(per_item_utility(y_conf, (p_conf >= tau).astype(int), obj).mean())
                u_rej = float(per_item_utility(y_conf, np.zeros_like(y_conf), obj).mean())

                cal_p = fit_platt(p_exp, y_exp)
                u_platt = float(per_item_utility(y_conf, (apply_platt(p_conf, cal_p) >= tau).astype(int), obj).mean())

                ir = fit_isotonic(p_exp, y_exp)
                p_iso = ir.predict(p_conf) if ir is not None else p_conf
                u_iso = float(per_item_utility(y_conf, (p_iso >= tau).astype(int), obj).mean())

                t_emp = fit_empirical_tau(p_exp, y_exp, obj)
                u_emp = float(per_item_utility(y_conf, (p_conf >= t_emp).astype(int), obj).mean())

                # Small-sample within-query calibration (20 repeats from D-explore)
                u_p40_list, u_p80_list = [], []
                rng = np.random.default_rng(derive_seed("b0_cal", model_name, qid, obj_name))
                for _ in range(20):
                    for n_cal, target_list in ((40, u_p40_list), (80, u_p80_list)):
                        k = min(n_cal, len(y_exp))
                        idx = rng.choice(len(y_exp), size=k, replace=False)
                        cp = fit_platt(p_exp[idx], y_exp[idx])
                        target_list.append(
                            float(per_item_utility(y_conf, (apply_platt(p_conf, cp) >= tau).astype(int), obj).mean())
                        )

                vals = {
                    "raw_tau": u_raw,
                    "all_reject": u_rej,
                    "platt_full_exp": u_platt,
                    "isotonic_full_exp": u_iso,
                    "emp_tau_full_exp": u_emp,
                    "platt_n40": float(np.mean(u_p40_list)),
                    "platt_n80": float(np.mean(u_p80_list)),
                }
                for k, v in vals.items():
                    per_m[k].append(v)
                per_q_detail[qid] = vals

            m_out["by_objective"][obj_name] = {
                "mean_utility_confirm": {k: float(np.mean(v)) for k, v in per_m.items()},
                "per_query": per_q_detail,
            }
        out[model_name] = m_out
    return out


def run_q27b_thinking_small_probe(
    ds: dict[str, dict[str, Any]],
    q27_frozen_var: str,
    q27_res: dict[str, Any],
) -> dict[str, Any]:
    """Per user instruction: explore Qwen3.8-27B thinking mode on a small D-explore slice (40 items).
    Report ONLY cost (tokens & GPU seconds) and agreement rate vs Qwen3.8-27B non-thinking mode.
    STRICTLY NEVER compute or report accuracy/AUC/F1/utility against E2 gold labels!
    """
    probe_qids = ["Q000", "Q044", "Q063", "Q064"]
    probe_items: list[dict[str, Any]] = []
    nonthink_preds: list[int] = []
    nonthink_ptoks: list[int] = []
    meta_rows: list[tuple[str, str]] = []

    for qid in probe_qids:
        items = ds[qid]["D-explore"]["items"][:10]
        nt_rows = q27_res[q27_frozen_var][qid]["D-explore"][:10]
        for it, nt in zip(items, nt_rows):
            built = build_llm_prompt(q27_frozen_var, it)
            probe_items.append({"system": built["system"], "user": built["user"]})
            nonthink_preds.append(1 if nt["prob"] >= 0.5 else 0)
            nonthink_ptoks.append(int(nt["prompt_tokens"]))
            meta_rows.append((qid, it["item_id"]))

    in_p = PHASE1_DIR / "q27_think_probe_in.json"
    out_p = PHASE1_DIR / "q27_think_probe_out.json"
    in_p.write_text(json.dumps(probe_items), encoding="utf-8")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="3")
    subprocess.run(
        [TORCH_PY, LOCAL_RUNNER, "--task", "qwen27b_think", "--input", str(in_p), "--output", str(out_p), "--batch-size", "4", "--max-new-tokens", "512"],
        env=env,
        check=True,
    )
    raw = json.loads(out_p.read_text(encoding="utf-8"))
    think_res = raw["results"]

    parsed = [r for r in think_res if r["verdict"] is not None]
    agree = sum(
        1 for r, nt in zip(think_res, nonthink_preds) if r["verdict"] is not None and int(r["verdict"]) == nt
    )
    by_q: dict[str, Any] = {}
    for qid in probe_qids:
        idxs = [i for i, (q, _) in enumerate(meta_rows) if q == qid]
        p_ok = [i for i in idxs if think_res[i]["verdict"] is not None]
        ag = sum(1 for i in p_ok if int(think_res[i]["verdict"]) == nonthink_preds[i])
        by_q[qid] = {
            "n": len(idxs),
            "parsed": len(p_ok),
            "agreement_with_nonthink": ag / max(1, len(p_ok)),
            "mean_prompt_tokens": float(np.mean([think_res[i]["prompt_tokens"] for i in idxs])),
            "mean_completion_tokens": float(np.mean([think_res[i]["completion_tokens"] for i in idxs])),
        }

    return {
        "note": "Thinking mode is E2 gold-label source; STRICTLY reporting cost & non-thinking agreement ONLY (zero gold accuracy).",
        "n_items": len(probe_items),
        "parsed_count": len(parsed),
        "agreement_with_nonthink": agree / max(1, len(parsed)),
        "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in think_res])),
        "mean_completion_tokens": float(np.mean([r["completion_tokens"] for r in think_res])),
        "mean_nonthink_prompt_tokens": float(np.mean(nonthink_ptoks)),
        "token_cost_ratio_vs_nonthink_4x_out": float(
            np.mean([r["prompt_tokens"] + 4 * r["completion_tokens"] for r in think_res])
            / max(1.0, float(np.mean([t + 4 for t in nonthink_ptoks])))
        ),
        "gpu_compute_s": float(raw["gpu_compute_s"]),
        "gpu_s_per_item": float(raw["gpu_compute_s"]) / max(1, raw["live_calls"]),
        "by_query": by_q,
    }


async def main() -> None:
    t_all = time.perf_counter()
    PHASE1_DIR.mkdir(parents=True, exist_ok=True)
    ds = load_phase1_dataset()

    # Step 1: Launch Tacit-9B (GPU 2) & Qwen3.8-27B non-thinking (GPU 3) in parallel while running Qwen3.5-9B (GPU 1)!
    p_tacit, p_q27, local_meta = prepare_and_launch_local_gpu_jobs(ds)
    qwen35_res = await run_qwen35_all(ds)

    rc_t = p_tacit.wait()
    rc_27 = p_q27.wait()
    if rc_t != 0 or rc_27 != 0:
        raise RuntimeError(f"Local GPU jobs failed: tacit_rc={rc_t}, q27_rc={rc_27}")
    tacit_res, q27_res = unpack_local_gpu_outputs(ds, local_meta)

    # Step 2: Run Gemini DM LAST (reusing archived cache first)
    gemini_res = await run_gemini_dm_all(ds)

    all_res = {
        "qwen35_9b": qwen35_res,
        "tacit_9b": tacit_res,
        "qwen38_27b_nonthink": q27_res,
        "gemini_dm": gemini_res,
    }

    # Save raw per-item scores for downstream reuse
    (PHASE1_DIR / "phase1_raw_scores.json").write_text(json.dumps(all_res), encoding="utf-8")

    # Step 3: Evaluate & Freeze per model
    evals = {
        "qwen35_9b": evaluate_model_variants("qwen35_9b", qwen35_res, ds, LLM_VARIANTS),
        "tacit_9b": evaluate_model_variants("tacit_9b", tacit_res, ds, DM_VARIANTS),
        "qwen38_27b_nonthink": evaluate_model_variants("qwen38_27b_nonthink", q27_res, ds, LLM_VARIANTS),
        "gemini_dm": evaluate_model_variants("gemini_dm", gemini_res, ds, DM_VARIANTS),
    }

    frozen_variants = {m: e["frozen_variant"] for m, e in evals.items()}

    # Step 4: Evaluate B0-Cal
    b0_cal = evaluate_b0_cal(frozen_variants, all_res, ds)

    # Step 5: Small-scale Qwen3.8-27B thinking-mode cost & agreement probe (zero gold eval)
    think_probe = run_q27b_thinking_small_probe(ds, frozen_variants["qwen38_27b_nonthink"], q27_res)

    # Step 6: Save frozen protocol JSON + full Phase 1 results
    frozen_protocol = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": CONFIG["seed"],
        "queries_used": CONFIG["phase1_queries"],
        "selection_rule": "Highest mean AUC on D-explore; 95% paired cluster-bootstrap CI ties broken by (1) prompt_structure.md compliance, (2) fewer input tokens; confirmed once on D-confirm.",
        "models": {
            m: {
                "frozen_variant": evals[m]["frozen_variant"],
                "selected_on_explore": evals[m]["selected_on_explore"],
                "confirmed_within_ci": evals[m]["confirmed_within_ci"],
                "protocol_sensitive": evals[m]["protocol_sensitive"],
                "explore_mean_auc": evals[m]["D-explore"]["per_variant"][evals[m]["frozen_variant"]]["mean_auc"],
                "confirm_mean_auc": evals[m]["D-confirm"]["per_variant"][evals[m]["frozen_variant"]]["mean_auc"],
                "confirm_mean_f1": evals[m]["D-confirm"]["per_variant"][evals[m]["frozen_variant"]]["mean_f1"],
                "confirm_mean_tokens": evals[m]["D-confirm"]["per_variant"][evals[m]["frozen_variant"]]["mean_tokens"],
                "prompt_structure_compliant": evals[m]["D-explore"]["per_variant"][evals[m]["frozen_variant"]]["prompt_structure_compliant"],
            }
            for m in evals
        },
        "b0_cal_default": "platt_1d_within_query (with calibration label/inference cost accounted explicitly)",
    }
    frozen_protocol["protocol_sha256"] = sha256_json(frozen_protocol)

    frozen_path = EXP_DIR / "frozen_b0_protocol.json"
    frozen_path.write_text(json.dumps(frozen_protocol, indent=2, ensure_ascii=False), encoding="utf-8")

    results_out = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": time.perf_counter() - t_all,
        "frozen_protocol": frozen_protocol,
        "evaluations": evals,
        "b0_cal": b0_cal,
        "qwen38_27b_thinking_probe": think_probe,
    }
    res_path = RUN_DIR / "phase1_b0_results.json"
    res_path.write_text(json.dumps(results_out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ PHASE 1 SUMMARY ================", flush=True)
    for m, ev in evals.items():
        print(f"\nModel: {m}  --> FROZEN: {ev['frozen_variant']} (explore={ev['selected_on_explore']}, confirmed={ev['confirmed_within_ci']}, sensitive={ev['protocol_sensitive']})")
        for v in ev["D-explore"]["per_variant"]:
            e = ev["D-explore"]["per_variant"][v]
            c = ev["D-confirm"]["per_variant"][v]
            tie = "TIE" if ev["D-explore"]["paired_vs_top"][v]["tied_within_ci"] else "   "
            print(
                f"  {v:<22} compliant={str(e['prompt_structure_compliant']):<5} {tie} | "
                f"EXP AUC={e['mean_auc']:.4f} F1={e['mean_f1']:.4f} ECE={e['mean_ece']:.4f} tok={e['mean_tokens']:5.1f} | "
                f"CONF AUC={c['mean_auc']:.4f} F1={c['mean_f1']:.4f} ECE={c['mean_ece']:.4f}"
            )
    print(f"\n[27B Thinking Probe] n={think_probe['n_items']} agree_vs_nonthink={think_probe['agreement_with_nonthink']*100:.1f}% "
          f"mean_out_tok={think_probe['mean_completion_tokens']:.1f} cost_ratio={think_probe['token_cost_ratio_vs_nonthink_4x_out']:.2f}x "
          f"gpu_s/item={think_probe['gpu_s_per_item']:.2f}s", flush=True)
    print(f"\nSaved: {frozen_path} & {res_path} (total wall={time.perf_counter()-t_all:.1f}s)", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
