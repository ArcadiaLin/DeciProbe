#!/usr/bin/env python3
"""Phase A Synthesis: 3-Layer Model Capability & Cost Catalog (11 Local + 1 Cloud Reference).

Outputs runs/e12-cost-v3-closure/phase_a_catalog_summary.json with:
  - Layer 1: Observable physical resource ledger (never guessing unobservable cloud resources)
  - Layer 2: Unified economic numeraire (USD / 1k ops, Marginal Resource Cost vs Opportunity Cost)
  - Layer 3: Strictly separated kappa_physical, kappa_workload, kappa_economic + dual P_GPU x P_cloud sensitivity
  - Complete Phase 1 D-confirm capability table (L1 proxy & L2 classifier) + paired entity-cluster 95% CIs
"""
from __future__ import annotations

import json
import sys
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

from common import CONFIG as E10_CONFIG, apply_platt, compute_binary_metrics, derive_seed, fit_platt, optimal_tau, per_item_utility
from ledger import CONFIG, RUN_DIR, utc_now
from phase1_b0_freeze import load_phase1_dataset
from prompts_b0 import DM_VARIANTS


def paired_ci_models(
    ds: dict[str, Any],
    scores_a: dict[str, dict[str, list[dict[str, Any]]]],
    scores_b: dict[str, dict[str, list[dict[str, Any]]]],
    seed_tag: str,
    n_boot: int = 800,
) -> dict[str, Any]:
    queries = list(ds.keys())
    obj_bal = E10_CONFIG["objectives"]["balanced"]
    tau_bal = optimal_tau(obj_bal)
    q_cl: dict[str, list[np.ndarray]] = {}
    cal_a, cal_b = {}, {}

    def get_p(row: dict[str, Any]) -> float:
        v = float(row["prob"] if "prob" in row else row["score"])
        return min(max(v, 1e-6), 1.0 - 1e-6) if (0.0 <= v <= 1.0) else float(1.0 / (1.0 + np.exp(-5.0 * v)))

    for qid in queries:
        items = ds[qid]["D-confirm"]["items"]
        cm: dict[str, list[int]] = {}
        for i, it in enumerate(items):
            cm.setdefault(it["cluster"], []).append(i)
        q_cl[qid] = [np.asarray(cm[k], dtype=int) for k in sorted(cm.keys())]
        ye = np.asarray([it["label"] for it in ds[qid]["D-explore"]["items"]], dtype=int)
        pae = np.asarray([get_p(r) for r in scores_a[qid]["D-explore"]], dtype=float)
        pbe = np.asarray([get_p(r) for r in scores_b[qid]["D-explore"]], dtype=float)
        cal_a[qid] = fit_platt(pae, ye)
        cal_b[qid] = fit_platt(pbe, ye)

    from optimizer_v3 import fast_auc

    def eval_once(q_idx: dict[str, np.ndarray]) -> dict[str, float]:
        da, df, dur, dup = [], [], [], []
        for qid in queries:
            idx = q_idx[qid]
            y = np.asarray([ds[qid]["D-confirm"]["items"][i]["label"] for i in idx], dtype=int)
            if len(np.unique(y)) < 2:
                continue
            pa = np.asarray([get_p(scores_a[qid]["D-confirm"][i]) for i in idx], dtype=float)
            pb = np.asarray([get_p(scores_b[qid]["D-confirm"][i]) for i in idx], dtype=float)
            auc_a = fast_auc(y, pa) or 0.5
            auc_b = fast_auc(y, pb) or 0.5
            da.append(auc_a - auc_b)
            p_a05 = (pa >= 0.5).astype(int)
            p_b05 = (pb >= 0.5).astype(int)
            tp_a = int(((y == 1) & (p_a05 == 1)).sum())
            fp_a = int(((y == 0) & (p_a05 == 1)).sum())
            fn_a = int(((y == 1) & (p_a05 == 0)).sum())
            f1_a = (2.0 * tp_a) / max(1, 2 * tp_a + fp_a + fn_a)
            tp_b = int(((y == 1) & (p_b05 == 1)).sum())
            fp_b = int(((y == 0) & (p_b05 == 1)).sum())
            fn_b = int(((y == 1) & (p_b05 == 0)).sum())
            f1_b = (2.0 * tp_b) / max(1, 2 * tp_b + fp_b + fn_b)
            df.append(f1_a - f1_b)
            ua_r = float(per_item_utility(y, (pa >= tau_bal).astype(int), obj_bal).mean())
            ub_r = float(per_item_utility(y, (pb >= tau_bal).astype(int), obj_bal).mean())
            dur.append(ua_r - ub_r)
            ua_p = float(per_item_utility(y, (apply_platt(pa, cal_a[qid]) >= tau_bal).astype(int), obj_bal).mean())
            ub_p = float(per_item_utility(y, (apply_platt(pb, cal_b[qid]) >= tau_bal).astype(int), obj_bal).mean())
            dup.append(ua_p - ub_p)
        return {"d_auc": float(np.mean(da)), "d_f1": float(np.mean(df)), "d_u_raw": float(np.mean(dur)), "d_u_platt": float(np.mean(dup))}

    full = {qid: np.arange(len(ds[qid]["D-confirm"]["items"]), dtype=int) for qid in queries}
    pt = eval_once(full)
    rng = np.random.default_rng(derive_seed("a_ci", seed_tag))
    boots = {k: [] for k in pt}
    for _ in range(n_boot):
        qi = {qid: np.concatenate([q_cl[qid][d] for d in rng.integers(0, len(q_cl[qid]), size=len(q_cl[qid]))]) for qid in queries}
        b = eval_once(qi)
        for k, v in b.items():
            boots[k].append(v)
    return {
        k: {"point": pt[k], "ci_lo": float(np.quantile(boots[k], 0.025)), "ci_hi": float(np.quantile(boots[k], 0.975))}
        for k in pt
    }


def usd_per_1k_from_gpu_ms(gpu_ms_per_op: float, a800_rate: float = 1.50) -> float:
    return (gpu_ms_per_op * 1000.0 / 1000.0 / 3600.0) * a800_rate


def main() -> None:
    ds = load_phase1_dataset()
    p1_e10 = json.loads((Path(CONFIG["paths"]["e10_run_dir"]) / "phase1/phase1_raw_scores.json").read_text(encoding="utf-8"))
    p1_frozen = json.loads((Path(CONFIG["paths"]["e10_dir"]) / "frozen_b0_protocol.json").read_text(encoding="utf-8"))
    td_prev = json.loads((Path(CONFIG["paths"]["tdecision_prev_scratch"]) / "tdecision_vs_tacit_summary.json").read_text(encoding="utf-8"))

    # Reconstruct 2B & 9B per-query scores for paired CIs
    def unpack_td_scratch(fname: str, var_want: str) -> dict[str, dict[str, list[dict[str, Any]]]]:
        raw = json.loads((Path(CONFIG["paths"]["tdecision_prev_scratch"]) / fname).read_text(encoding="utf-8"))["results"]
        out: dict[str, dict[str, list[dict[str, Any]]]] = {}
        ptr = 0
        for v in DM_VARIANTS:
            for qid, sp_dict in ds.items():
                for sp, pack in sp_dict.items():
                    for _ in pack["items"]:
                        if v == var_want:
                            out.setdefault(qid, {}).setdefault(sp, []).append(raw[ptr])
                        ptr += 1
        return out

    scores_map: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        "qwen35_9b": p1_e10["qwen35_9b"][p1_frozen["models"]["qwen35_9b"]["frozen_variant"]],
        "qwen38_27b_nonthink": p1_e10["qwen38_27b_nonthink"][p1_frozen["models"]["qwen38_27b_nonthink"]["frozen_variant"]],
        "gemini_dm": p1_e10["gemini_dm"][p1_frozen["models"]["gemini_dm"]["frozen_variant"]],
        "t_decision_1_2b": unpack_td_scratch("tdecision_2b_out.json", "D2_famB_g5"),
        "t_decision_1_9b": unpack_td_scratch("tdecision_9b_out.json", "D1_famA_9seg"),
    }

    td4_eval_path = RUN_DIR / "phase_a2_tdecision_4b_eval.json"
    td4_raw_path = RUN_DIR / "phase_a2_tdecision_4b_raw.json"
    if td4_eval_path.exists() and td4_raw_path.exists():
        td4_ev = json.loads(td4_eval_path.read_text(encoding="utf-8"))
        td4_raw = json.loads(td4_raw_path.read_text(encoding="utf-8"))["scores"]
        td4_var = td4_ev["eval"]["frozen_variant"]
        scores_map["t_decision_1_4b"] = td4_raw[td4_var]

    for tag, fname in [
        ("bge_m3", "phase_a2_a3_bge_m3.json"),
        ("qwen3_embed_8b", "phase_a2_a3_qwen3_embed_8b.json"),
        ("bge_reranker_v2_m3", "phase_a2_a3_bge_reranker.json"),
        ("qwen3_reranker_06b", "phase_a2_qwen3_reranker_06b.json"),
        ("qwen3_reranker_4b", "phase_a2_qwen3_reranker_4b.json"),
        ("qwen3_reranker_8b", "phase_a2_qwen3_reranker_8b.json"),
    ]:
        p = RUN_DIR / fname
        if p.exists():
            scores_map[tag] = json.loads(p.read_text(encoding="utf-8"))["scores_by_q"]

    # Compute uniform capability metrics across ALL 12 models!
    from phase_a2_rerankers_embed import eval_l1_and_l2

    capability_table: dict[str, Any] = {}
    for mtag, sm in scores_map.items():
        # Normalize key name to "score"
        norm_sm = {
            qid: {
                sp: [{"score": float(r["prob"] if "prob" in r else r["score"]), "prompt_tokens": int(r.get("prompt_tokens", 0))} for r in rows]
                for sp, rows in sp_d.items()
            }
            for qid, sp_d in sm.items()
        }
        capability_table[mtag] = eval_l1_and_l2(mtag, norm_sm, ds)

    # Key paired entity-cluster 95% CIs on D-confirm
    ci_pairs = [
        ("t_decision_1_4b", "t_decision_1_2b"),
        ("t_decision_1_9b", "t_decision_1_4b"),
        ("t_decision_1_4b", "gemini_dm"),
        ("t_decision_1_4b", "qwen38_27b_nonthink"),
        ("t_decision_1_2b", "qwen3_reranker_8b"),
        ("qwen3_reranker_8b", "qwen3_reranker_4b"),
        ("qwen3_reranker_4b", "qwen3_reranker_06b"),
        ("qwen3_reranker_8b", "bge_reranker_v2_m3"),
        ("qwen3_embed_8b", "bge_m3"),
    ]
    paired_cis = {}
    for ma, mb in ci_pairs:
        if ma in scores_map and mb in scores_map:
            paired_cis[f"{ma}_vs_{mb}"] = paired_ci_models(ds, scores_map[ma], scores_map[mb], f"{ma}_{mb}")

    # Assemble 3-Layer Cost Catalog from Phase A3 benchmarks
    def load_opt(fname: str) -> dict[str, Any] | None:
        p = RUN_DIR / fname
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    b_td2 = load_opt("bench_t_decision_1_2b.json")
    b_td4 = load_opt("bench_t_decision_1_4b.json")
    b_td9 = load_opt("bench_t_decision_1_9b.json")
    b_rr06 = load_opt("bench_qwen3_reranker_06b.json")
    b_rr4 = load_opt("bench_qwen3_reranker_4b.json")
    b_rr8 = load_opt("bench_qwen3_reranker_8b.json")
    b_q9 = load_opt("bench_qwen35_9b.json")
    b_q27 = load_opt("bench_qwen38_27b.json")
    b_bger = load_opt("phase_a2_a3_bge_reranker.json")
    b_bgem = load_opt("phase_a2_a3_bge_m3.json")
    b_qemb = load_opt("phase_a2_a3_qwen3_embed_8b.json")

    ref_join_ms = b_td9["cache_cold_join_q064"]["median_gpu_ms_per_op"]
    ref_filt_ms = b_td9["cache_cold_filter_q047"]["median_gpu_ms_per_op"]
    ref_join_usd = usd_per_1k_from_gpu_ms(ref_join_ms, 1.50)

    cost_rows: list[dict[str, Any]] = []

    def add_sglang_row(tag: str, b: dict[str, Any] | None, tp: int = 1) -> None:
        if not b:
            return
        jc = b["cache_cold_join_q064"]
        fc = b["cache_cold_filter_q047"]
        jw = b.get("radix_warm_join_q064")
        fw = b.get("radix_warm_filter_q047")
        j_eff_ms = jw["median_gpu_ms_per_op"] if jw else jc["median_gpu_ms_per_op"]
        f_eff_ms = fw["median_gpu_ms_per_op"] if fw else fc["median_gpu_ms_per_op"]
        j_usd_cold = usd_per_1k_from_gpu_ms(jc["median_gpu_ms_per_op"], 1.50)
        j_usd_eff = usd_per_1k_from_gpu_ms(j_eff_ms, 1.50)
        f_usd_eff = usd_per_1k_from_gpu_ms(f_eff_ms, 1.50)
        cost_rows.append({
            "model_tag": tag,
            "backend": b["backend"],
            "tp": tp,
            "vram_mib": b.get("vram_mib"),
            "prefix_cache_supported": b.get("prefix_cache_supported"),
            "join_cold_gpu_ms": round(jc["median_gpu_ms_per_op"], 3),
            "join_warm_gpu_ms": round(jw["median_gpu_ms_per_op"], 3) if jw else None,
            "join_cache_hit_pct": round(jw["mean_cache_hit_rate"] * 100.0, 1) if jw else 0.0,
            "join_mean_tok": round(jc["mean_prompt_tokens"], 1),
            "filter_cold_gpu_ms": round(fc["median_gpu_ms_per_op"], 3),
            "filter_warm_gpu_ms": round(fw["median_gpu_ms_per_op"], 3) if fw else None,
            "filter_cache_hit_pct": round(fw["mean_cache_hit_rate"] * 100.0, 1) if fw else 0.0,
            "filter_mean_tok": round(fc["mean_prompt_tokens"], 1),
            "c1_latency_join_p50_ms": round(b["single_req_latency_ms"]["join_p50"], 2),
            "usd_per_1k_join_cold_150": round(j_usd_cold, 5),
            "usd_per_1k_join_eff_150": round(j_usd_eff, 5),
            "usd_per_1k_filter_eff_150": round(f_usd_eff, 5),
            "kappa_physical_join": round(jc["median_gpu_ms_per_op"] / ref_join_ms, 4),
            "kappa_workload_join": round(j_eff_ms / ref_join_ms, 4),
            "kappa_economic_join_150": round(j_usd_eff / ref_join_usd, 4),
        })

    for tag, b, tp in [
        ("t_decision_1_2b", b_td2, 1),
        ("t_decision_1_4b", b_td4, 1),
        ("t_decision_1_9b", b_td9, 1),
        ("qwen3_reranker_06b", b_rr06, 1),
        ("qwen3_reranker_4b", b_rr4, 1),
        ("qwen3_reranker_8b", b_rr8, 1),
        ("qwen35_9b", b_q9, 1),
        ("qwen38_27b_nonthink", b_q27, 2),
    ]:
        add_sglang_row(tag, b, tp)

    if b_bger:
        jc, fc = b_bger["cache_cold_join_q064"], b_bger["cache_cold_filter_q047"]
        j_usd = usd_per_1k_from_gpu_ms(jc["median_gpu_ms_per_op"], 1.50)
        f_usd = usd_per_1k_from_gpu_ms(fc["median_gpu_ms_per_op"], 1.50)
        cost_rows.append({
            "model_tag": "bge_reranker_v2_m3",
            "backend": b_bger["backend"],
            "tp": 1,
            "vram_mib": b_bger.get("vram_mib"),
            "prefix_cache_supported": False,
            "join_cold_gpu_ms": round(jc["median_gpu_ms_per_op"], 3),
            "join_warm_gpu_ms": None,
            "join_cache_hit_pct": 0.0,
            "join_mean_tok": round(jc["mean_prompt_tokens"], 1),
            "filter_cold_gpu_ms": round(fc["median_gpu_ms_per_op"], 3),
            "filter_warm_gpu_ms": None,
            "filter_cache_hit_pct": 0.0,
            "filter_mean_tok": round(fc["mean_prompt_tokens"], 1),
            "c1_latency_join_p50_ms": round(b_bger["single_req_latency_ms"]["join_p50"], 2),
            "usd_per_1k_join_cold_150": round(j_usd, 5),
            "usd_per_1k_join_eff_150": round(j_usd, 5),
            "usd_per_1k_filter_eff_150": round(f_usd, 5),
            "kappa_physical_join": round(jc["median_gpu_ms_per_op"] / ref_join_ms, 4),
            "kappa_workload_join": round(jc["median_gpu_ms_per_op"] / ref_join_ms, 4),
            "kappa_economic_join_150": round(j_usd / ref_join_usd, 4),
        })

    for tag, b in [("bge_m3", b_bgem), ("qwen3_embed_8b", b_qemb)]:
        if not b:
            continue
        ja = b["join_q064_amortized"]
        fa = b["filter_q047_adhoc_build"]
        fs = b["filter_q047_preindexed_static"]
        j_usd = usd_per_1k_from_gpu_ms(ja["median_gpu_ms_per_pair_amortized"], 1.50)
        fa_usd = usd_per_1k_from_gpu_ms(fa["median_gpu_ms_per_row"], 1.50)
        fs_usd = usd_per_1k_from_gpu_ms(fs["median_query_gpu_ms_amortized_per_row"], 1.50)
        cost_rows.append({
            "model_tag": tag,
            "backend": b["backend"],
            "tp": 1,
            "vram_mib": b.get("vram_mib"),
            "prefix_cache_supported": False,
            "join_entity_gpu_ms": round(ja["median_gpu_ms_per_entity"], 3),
            "join_cold_gpu_ms": round(ja["median_gpu_ms_per_pair_amortized"], 4),
            "join_cpu_scoring_ms_total": round(ja["median_cpu_scoring_ms_total"], 4),
            "join_mean_tok": round(ja["amortized_tokens_per_pair"], 1),
            "filter_cold_gpu_ms": round(fa["median_gpu_ms_per_row"], 3),
            "filter_static_query_gpu_ms": round(fs["median_query_gpu_ms_amortized_per_row"], 4),
            "filter_mean_tok": round(fa["mean_tokens_per_row"], 1),
            "usd_per_1k_join_cold_150": round(j_usd, 6),
            "usd_per_1k_join_eff_150": round(j_usd, 6),
            "usd_per_1k_filter_eff_150": round(fa_usd, 5),
            "usd_per_1k_filter_static_150": round(fs_usd, 6),
            "kappa_physical_join": round(ja["median_gpu_ms_per_entity"] / ref_join_ms, 4),
            "kappa_workload_join": round(ja["median_gpu_ms_per_pair_amortized"] / ref_join_ms, 4),
            "kappa_economic_join_150": round(j_usd / ref_join_usd, 4),
        })

    # Cloud reference: gemini-decision-1 (unobservable GPU/params strictly null!)
    cloud_tok_join = 407.8
    cloud_usd_1k_base = (cloud_tok_join * 1000.0 / 1e6) * 0.10  # $0.04078 / 1k ops
    cost_rows.append({
        "model_tag": "gemini_dm",
        "backend": "cloud_google_decisions_api",
        "tp": None,
        "vram_mib": None,
        "prefix_cache_supported": False,
        "join_cold_gpu_ms": None,
        "join_warm_gpu_ms": None,
        "join_mean_tok": cloud_tok_join,
        "c1_latency_join_p50_ms": 88.0,
        "usd_per_1k_join_cold_150": round(cloud_usd_1k_base, 5),
        "usd_per_1k_join_eff_150": round(cloud_usd_1k_base, 5),
        "usd_per_1k_join_shared4b": round(cloud_usd_1k_base * 0.705, 5),
        "kappa_physical_join": None,
        "kappa_workload_join": None,
        "kappa_economic_join_150": round(cloud_usd_1k_base / ref_join_usd, 4),
        "note": "Actual API bill ($0.10/1M input, $0 output); GPU-time & params unobservable (not guessed).",
    })

    # Dual Price Sensitivity Matrix: P_GPU x P_cloud_mult -> kappa_economic(gemini / td9b) & (td2b / td9b)
    sensitivity = []
    for p_gpu in CONFIG["pricing_assumptions"]["a800_usd_per_gpu_hour_sensitivity"]:
        u_td9 = usd_per_1k_from_gpu_ms(ref_join_ms, p_gpu)
        u_td2 = usd_per_1k_from_gpu_ms(b_td2["cache_cold_join_q064"]["median_gpu_ms_per_op"], p_gpu) if b_td2 else None
        for cm in CONFIG["pricing_assumptions"]["cloud_price_multipliers"]:
            u_cloud = cloud_usd_1k_base * cm
            sensitivity.append({
                "p_gpu_usd_hr": p_gpu,
                "cloud_mult": cm,
                "td9b_usd_1k": round(u_td9, 5),
                "td2b_usd_1k": round(u_td2, 5) if u_td2 else None,
                "gemini_usd_1k": round(u_cloud, 5),
                "kappa_econ_gemini_vs_td9b": round(u_cloud / u_td9, 3),
                "kappa_econ_gemini_shared4b_vs_td9b": round((u_cloud * 0.705) / u_td9, 3),
            })

    summary = {
        "created_utc": utc_now(),
        "reference_model": "t_decision_1_9b (SGLang v0.5.22 triton BF16, A800 80GB)",
        "pricing_note": {
            "primary": "Marginal Resource Cost: (GPU_sec * num_GPUs / 3600) * P_GPU for local; API bill for cloud.",
            "supplementary_opportunity_cost": "Dedicated rented A800 at utilization u in {0.25, 0.50, 1.00} scales effective local $/op by 1/u.",
        },
        "cost_catalog": cost_rows,
        "dual_price_sensitivity": sensitivity,
        "capability_phase1_dconfirm": capability_table,
        "paired_cis_dconfirm": paired_cis,
    }
    out_path = RUN_DIR / "phase_a_catalog_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Phase A Catalog Synthesized] -> {out_path}")
    print("\n=== 3-LAYER COST CATALOG (Join Q064 D-confirm) ===")
    for r in cost_rows:
        print(
            f"  {r['model_tag']:<20} | cold={str(r.get('join_cold_gpu_ms')):>7}ms | warm={str(r.get('join_warm_gpu_ms')):>7}ms "
            f"| hit={str(r.get('join_cache_hit_pct', '-')):>5}% | $/1k={r.get('usd_per_1k_join_eff_150', 0):.5f} "
            f"| k_phys={str(r.get('kappa_physical_join')):>6} | k_wl={str(r.get('kappa_workload_join')):>6} | k_econ={str(r.get('kappa_economic_join_150')):>6}"
        )


if __name__ == "__main__":
    main()
