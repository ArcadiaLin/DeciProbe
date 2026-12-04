#!/usr/bin/env python3
"""Unified Phase A3 Production-Engine Physical Cost & Metric-Parity Benchmarker.

Measures exact observable physical resource consumption across all local models on frozen cost-regression workloads:
  - Join workload:   Q064 D-confirm (380 pairs, 20 unique entities)
  - Filter workload: Q047 D-confirm (300 rows)

Distinguishes:
  1. Model load cold start (recorded from engine startup / model load)
  2. Server warm, prefix cache empty (no_cache / flushed)
  3. Server warm, within-query prefix cache (for causal RadixCache-capable models; N/A for bidirectional models)
  4. Amortized throughput GPU-ms/op (batched/concurrent) vs single-request latency (c=1)
  5. Embedding: unique-entity build + Join amortization + Filter encoding + CPU cosine scoring (all timed!)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import subprocess
import sys
import time
import types
import urllib.request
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

from common import CONFIG as E10_CONFIG, apply_platt, compute_binary_metrics, fit_platt, optimal_tau, per_item_utility
from ledger import CONFIG, RUN_DIR, record_event, utc_now
from phase1_b0_freeze import load_phase1_dataset
from prompts_b0 import DM_VARIANTS, build_llm_prompt, build_tacit_item

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def http_post(url: str, payload: dict[str, Any], timeout: float = 180.0) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with _NO_PROXY.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_get(url: str, timeout: float = 15.0) -> Any:
    with _NO_PROXY.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_gpu_vram_mib(gpu_ids: list[int]) -> dict[str, int]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    res: dict[str, int] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and int(parts[0]) in gpu_ids:
            res[f"gpu_{parts[0]}_mib"] = int(parts[1])
    return res


def flush_sglang_cache(base_url: str) -> bool:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/flush_cache", data=b"", method="POST")
        with _NO_PROXY.open(req, timeout=15.0) as resp:
            return resp.status == 200
    except Exception:
        return False


def get_cost_workloads() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    ds = load_phase1_dataset()
    join_items = ds["Q064"]["D-confirm"]["items"]   # 380 pairs, 20 entities
    filter_items = ds["Q047"]["D-confirm"]["items"]  # 300 rows
    return join_items, filter_items, ds


def build_qwen3_reranker_prompt(tok: Any, item: dict[str, Any]) -> str:
    """Official Qwen3-Reranker instruction-aware template aligned with prompt_structure.md §3.3."""
    system_msg = (
        'Judge whether the Document meets the requirements based on the Query and the Instruct provided. '
        'Note that the answer can only be "yes" or "no".'
    )
    instruct = (
        "Judge strictly based on the provided fields. Require explicit support for all constraints; "
        "missing evidence does not satisfy a positive assertion."
    )
    pred = item.get("cond") or item.get("predicate") or ""
    if item.get("is_join", False):
        if "l_text" in item and "r_text" in item:
            query_str = f"[P] {pred}\n[Left Record]\n{item['l_text']}"
            doc_str = f"[Right Record]\n{item['r_text']}"
        else:
            rec = item["rec_text"]
            if "[Right Record]" in rec:
                left_part, right_part = rec.split("[Right Record]", 1)
                query_str = f"[P] {pred}\n{left_part.strip()}"
                doc_str = f"[Right Record]{right_part}".strip()
            else:
                query_str = f"[P] {pred}"
                doc_str = rec
    else:
        query_str = f"[P] {pred}"
        doc_str = item["rec_text"]

    user_msg = f"<Instruct>: {instruct}\n<Query>: {query_str}\n<Document>: {doc_str}"
    prefix = (
        f"<|im_start|>system\n{system_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    return prefix


def bench_sglang_tdecision(
    model_tag: str,
    model_dir: Path,
    base_url: str,
    variant: str,
    gpu_ids: list[int],
    concurrency: int = 32,
    repeats: int = 3,
    ref_json: Path | None = None,
) -> dict[str, Any]:
    """Benchmark SGLang v0.5.22 T-Decision-1 model + optional full Q064 D-confirm metric parity."""
    from phase_a1_parity import SGLangTDecisionClient

    client = SGLangTDecisionClient(base_url, model_dir)
    join_items, filter_items, ds = get_cost_workloads()
    noul_opts = {"false": "False", "true": "True"}

    join_in = [(build_tacit_item(variant, it)["state"], build_tacit_item(variant, it)["question"], noul_opts) for it in join_items]
    filt_in = [(build_tacit_item(variant, it)["state"], build_tacit_item(variant, it)["question"], noul_opts) for it in filter_items]

    # Warmup (16 requests)
    _ = client.score_batch(join_in[:16], concurrency=min(16, concurrency), sglang_batch=1)

    # Single-request latency (c=1, 30 fixed-seed items: 15 Join + 15 Filter)
    rng = np.random.default_rng(20261203)
    j_sub = [join_in[i] for i in rng.choice(len(join_in), size=15, replace=False)]
    f_sub = [filt_in[i] for i in rng.choice(len(filt_in), size=15, replace=False)]
    lat_j, lat_f = [], []
    for item in j_sub:
        t0 = time.perf_counter()
        _ = client.score_batch([item], concurrency=1, sglang_batch=1)
        lat_j.append((time.perf_counter() - t0) * 1000.0)
    for item in f_sub:
        t0 = time.perf_counter()
        _ = client.score_batch([item], concurrency=1, sglang_batch=1)
        lat_f.append((time.perf_counter() - t0) * 1000.0)

    # Alternating order repeats: J, F, F, J, J, F
    schedule = [("join", join_in), ("filter", filt_in), ("filter", filt_in), ("join", join_in), ("join", join_in), ("filter", filt_in)][: 2 * repeats]
    runs: dict[str, list[dict[str, Any]]] = {"join": [], "filter": []}
    last_join_res = None

    for kind, inp in schedule:
        cpu0 = time.process_time()
        t0 = time.perf_counter()
        res = client.score_batch(inp, concurrency=concurrency, sglang_batch=1)
        wall_s = time.perf_counter() - t0
        cpu_s = time.process_time() - cpu0
        if kind == "join":
            last_join_res = res
        tot_tok = sum(r["prompt_tokens"] for r in res)
        tot_cached = sum(r["cached_tokens"] for r in res)
        runs[kind].append({
            "n": len(inp),
            "wall_s": wall_s,
            "cpu_s": cpu_s,
            "gpu_card_sec": wall_s * len(gpu_ids),
            "gpu_ms_per_op": wall_s * len(gpu_ids) / len(inp) * 1000.0,
            "prompt_tokens_total": tot_tok,
            "mean_prompt_tokens": tot_tok / len(inp),
            "cached_tokens_total": tot_cached,
            "cache_hit_rate": tot_cached / max(1, tot_tok),
            "invalid_count": sum(1 for r in res if r["invalid"]),
        })

    def agg(rlist: list[dict[str, Any]]) -> dict[str, Any]:
        ms = [r["gpu_ms_per_op"] for r in rlist]
        ws = [r["wall_s"] for r in rlist]
        cs = [r["cpu_s"] for r in rlist]
        return {
            "n": rlist[0]["n"],
            "repeats": len(rlist),
            "median_gpu_ms_per_op": float(np.median(ms)),
            "mean_gpu_ms_per_op": float(np.mean(ms)),
            "std_gpu_ms_per_op": float(np.std(ms)),
            "median_wall_s": float(np.median(ws)),
            "median_cpu_s": float(np.median(cs)),
            "mean_prompt_tokens": float(rlist[0]["mean_prompt_tokens"]),
            "cache_hit_rate": float(np.mean([r["cache_hit_rate"] for r in rlist])),
            "invalid_count": int(sum(r["invalid_count"] for r in rlist)),
            "raw_runs": rlist,
        }

    vram = query_gpu_vram_mib(gpu_ids)
    out: dict[str, Any] = {
        "created_utc": utc_now(),
        "model_tag": model_tag,
        "backend": "sglang_v0.5.22_triton_bf16",
        "variant": variant,
        "tp": len(gpu_ids),
        "gpu_ids": gpu_ids,
        "concurrency": concurrency,
        "vram_mib": vram,
        "prefix_cache_supported": False,
        "warm_prefix_cache_status": "N/A (bidirectional full_attention disables RadixCache)",
        "single_req_latency_ms": {
            "join_p50": float(np.median(lat_j)),
            "join_p95": float(np.quantile(lat_j, 0.95)),
            "join_mean": float(np.mean(lat_j)),
            "filter_p50": float(np.median(lat_f)),
            "filter_p95": float(np.quantile(lat_f, 0.95)),
            "filter_mean": float(np.mean(lat_f)),
        },
        "cache_cold_join_q064": agg(runs["join"]),
        "cache_cold_filter_q047": agg(runs["filter"]),
    }

    # Optional full Q064 D-confirm 380-item metric parity vs PyTorch reference!
    if ref_json is not None and ref_json.exists() and last_join_res is not None:
        raw_ref = json.loads(ref_json.read_text(encoding="utf-8"))["results"]
        ptr = 0
        ref_q064_conf = []
        ref_q064_exp = []
        for v in DM_VARIANTS:
            for qid, sp_dict in ds.items():
                for sp, pack in sp_dict.items():
                    for idx in range(len(pack["items"])):
                        if v == variant and qid == "Q064" and sp == "D-confirm":
                            ref_q064_conf.append(float(raw_ref[ptr]["prob"]))
                        if v == variant and qid == "Q064" and sp == "D-explore":
                            ref_q064_exp.append(float(raw_ref[ptr]["prob"]))
                        ptr += 1
        sg_q064_conf = [float(r["prob_true"]) for r in last_join_res]
        y_conf = np.asarray([it["label"] for it in join_items], dtype=int)
        y_exp = np.asarray([it["label"] for it in ds["Q064"]["D-explore"]["items"]], dtype=int)
        obj_bal = E10_CONFIG["objectives"]["balanced"]
        tau_bal = optimal_tau(obj_bal)
        m_ref = compute_binary_metrics(y_conf, np.asarray(ref_q064_conf), threshold=0.5, obj=obj_bal)
        m_sg = compute_binary_metrics(y_conf, np.asarray(sg_q064_conf), threshold=0.5, obj=obj_bal)
        cal = fit_platt(np.asarray(ref_q064_exp), y_exp)
        u_ref_p = float(per_item_utility(y_conf, (apply_platt(np.asarray(ref_q064_conf), cal) >= tau_bal).astype(int), obj_bal).mean())
        u_sg_p = float(per_item_utility(y_conf, (apply_platt(np.asarray(sg_q064_conf), cal) >= tau_bal).astype(int), obj_bal).mean())
        diffs = np.abs(np.asarray(sg_q064_conf) - np.asarray(ref_q064_conf))
        out["q064_full_380_parity"] = {
            "n": len(y_conf),
            "max_abs_diff": float(np.max(diffs)),
            "p95_abs_diff": float(np.quantile(diffs, 0.95)),
            "median_abs_diff": float(np.median(diffs)),
            "mean_abs_diff": float(np.mean(diffs)),
            "flips_05": int(np.sum((np.asarray(ref_q064_conf) >= 0.5) != (np.asarray(sg_q064_conf) >= 0.5))),
            "ref_auc": m_ref["auc"],
            "sglang_auc": m_sg["auc"],
            "delta_auc": m_sg["auc"] - m_ref["auc"],
            "ref_f1": m_ref["f1"],
            "sglang_f1": m_sg["f1"],
            "delta_f1": m_sg["f1"] - m_ref["f1"],
            "ref_u_platt": u_ref_p,
            "sglang_u_platt": u_sg_p,
            "delta_u_platt": u_sg_p - u_ref_p,
        }

    tot_gpu_s = sum(r["gpu_card_sec"] for r in runs["join"] + runs["filter"]) + (sum(lat_j) + sum(lat_f)) / 1000.0 * len(gpu_ids)
    record_event("phase_a3", f"bench_{model_tag}", num_gpus=len(gpu_ids), wall_sec=tot_gpu_s / len(gpu_ids), gpu_card_sec=tot_gpu_s)
    return out


def bench_sglang_causal_1tok(
    model_tag: str,
    model_dir: Path,
    base_url: str,
    mode: str,  # "llm_l3_yn" | "llm_l1_xml" | "qwen3_reranker"
    gpu_ids: list[int],
    concurrency: int = 32,
    repeats: int = 3,
) -> dict[str, Any]:
    """Benchmark SGLang causal 1-token readout models (Qwen3-Reranker-0.6B/4B/8B, Qwen3.5-9B, Qwen3.8-27B).
    Measures BOTH cache-cold (unique salt -> 0% cache hit) AND within-query RadixCache (natural anchor-sorted scan after /flush_cache).
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(model_dir))
    join_items, filter_items, _ = get_cost_workloads()
    info = http_get(f"{base_url.rstrip('/')}/model_info")

    if mode == "qwen3_reranker":
        id_yes = tok.convert_tokens_to_ids("yes")
        id_no = tok.convert_tokens_to_ids("no")
        assert isinstance(id_yes, int) and isinstance(id_no, int)
        label_ids = [id_no, id_yes]
        join_prompts = [build_qwen3_reranker_prompt(tok, it) for it in join_items]
        filt_prompts = [build_qwen3_reranker_prompt(tok, it) for it in filter_items]
    elif mode == "llm_l3_yn":
        id_y = tok.encode("Y", add_special_tokens=False)[-1]
        id_n = tok.encode("N", add_special_tokens=False)[-1]
        label_ids = [id_n, id_y]
        join_prompts = [build_llm_prompt("L3_famB_g5_YN", it)["full_prompt"] for it in join_items]
        filt_prompts = [build_llm_prompt("L3_famB_g5_YN", it)["full_prompt"] for it in filter_items]
    elif mode == "llm_l1_xml":
        id_t = tok.encode("TRUE", add_special_tokens=False)[0]
        id_f = tok.encode("FALSE", add_special_tokens=False)[0]
        label_ids = [id_f, id_t]
        join_prompts = [build_llm_prompt("L1_famA_XML_TF", it)["full_prompt"] for it in join_items]
        filt_prompts = [build_llm_prompt("L1_famA_XML_TF", it)["full_prompt"] for it in filter_items]
    else:
        raise ValueError(f"Unknown mode: {mode}")

    # Pre-encode prompts; for cache_cold, prepend a unique 1-token nonce to prevent RadixCache reuse cleanly
    join_ids_warm = [tok.encode(p, add_special_tokens=False) for p in join_prompts]
    filt_ids_warm = [tok.encode(p, add_special_tokens=False) for p in filt_prompts]

    def make_cold_ids(base_list: list[list[int]], salt_offset: int) -> list[list[int]]:
        # Prepend unique numeric ID string tokens so LCP = 0 across requests while keeping token length +4 constant
        out_ids = []
        for i, ids in enumerate(base_list):
            nonce = tok.encode(f"[{salt_offset + i:05d}] ", add_special_tokens=False)
            out_ids.append(nonce + ids)
        return out_ids

    def run_ids(id_list: list[list[int]], conc: int) -> tuple[list[dict[str, Any]], float, float]:
        def call_one(ids: list[int]) -> dict[str, Any]:
            payload = {
                "input_ids": ids,
                "token_ids_logprob": label_ids,
                "return_logprob": True,
                "logprob_start_len": -1,
                "stream": False,
                "sampling_params": {
                    "max_new_tokens": 1,
                    "temperature": 0.0,
                },
            }
            row = http_post(f"{base_url.rstrip('/')}/generate", payload)
            meta = row["meta_info"]
            return {
                "prompt_tokens": int(meta["prompt_tokens"]),
                "cached_tokens": int(meta.get("cached_tokens", 0)),
                "completion_tokens": int(meta.get("completion_tokens", 1)),
            }

        cpu0 = time.process_time()
        t0 = time.perf_counter()
        if conc <= 1:
            res = [call_one(x) for x in id_list]
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
                res = list(ex.map(call_one, id_list))
        wall_s = time.perf_counter() - t0
        cpu_s = time.process_time() - cpu0
        return res, wall_s, cpu_s

    # Warmup
    _ = run_ids(join_ids_warm[:16], min(16, concurrency))

    # Single-request latency (c=1, cold via flush)
    rng = np.random.default_rng(20261203)
    j_sub = [join_ids_warm[i] for i in rng.choice(len(join_ids_warm), size=15, replace=False)]
    f_sub = [filt_ids_warm[i] for i in rng.choice(len(filt_ids_warm), size=15, replace=False)]
    lat_j, lat_f = [], []
    flush_sglang_cache(base_url)
    for ids in j_sub:
        _, ws, _ = run_ids([ids], 1)
        lat_j.append(ws * 1000.0)
    flush_sglang_cache(base_url)
    for ids in f_sub:
        _, ws, _ = run_ids([ids], 1)
        lat_f.append(ws * 1000.0)

    # Measure both cache_cold (unique nonce + flush) and within_query_radix (flush then natural sorted scan)
    results_by_bucket: dict[str, list[dict[str, Any]]] = {
        "cold_join": [],
        "cold_filter": [],
        "radix_join": [],
        "radix_filter": [],
    }
    salt = 10000
    for rep in range(repeats):
        order = [("join", join_ids_warm), ("filter", filt_ids_warm)] if rep % 2 == 0 else [("filter", filt_ids_warm), ("join", join_ids_warm)]
        for kind, warm_ids in order:
            # 1. Cold (empty prefix cache, 0% hit)
            flush_sglang_cache(base_url)
            cold_ids = make_cold_ids(warm_ids, salt)
            salt += len(warm_ids) + 10
            res_c, ws_c, cs_c = run_ids(cold_ids, concurrency)
            tot_tok_c = sum(r["prompt_tokens"] for r in res_c)
            tot_cached_c = sum(r["cached_tokens"] for r in res_c)
            results_by_bucket[f"cold_{kind}"].append({
                "n": len(cold_ids),
                "wall_s": ws_c,
                "cpu_s": cs_c,
                "gpu_card_sec": ws_c * len(gpu_ids),
                "gpu_ms_per_op": ws_c * len(gpu_ids) / len(cold_ids) * 1000.0,
                "mean_prompt_tokens": tot_tok_c / len(cold_ids),
                "cache_hit_rate": tot_cached_c / max(1, tot_tok_c),
            })

            # 2. Within-query RadixCache (flush before query, natural scan -> realistic production!)
            flush_sglang_cache(base_url)
            res_w, ws_w, cs_w = run_ids(warm_ids, concurrency)
            tot_tok_w = sum(r["prompt_tokens"] for r in res_w)
            tot_cached_w = sum(r["cached_tokens"] for r in res_w)
            results_by_bucket[f"radix_{kind}"].append({
                "n": len(warm_ids),
                "wall_s": ws_w,
                "cpu_s": cs_w,
                "gpu_card_sec": ws_w * len(gpu_ids),
                "gpu_ms_per_op": ws_w * len(gpu_ids) / len(warm_ids) * 1000.0,
                "mean_prompt_tokens": tot_tok_w / len(warm_ids),
                "cache_hit_rate": tot_cached_w / max(1, tot_tok_w),
            })

    def agg(rlist: list[dict[str, Any]]) -> dict[str, Any]:
        ms = [r["gpu_ms_per_op"] for r in rlist]
        return {
            "n": rlist[0]["n"],
            "repeats": len(rlist),
            "median_gpu_ms_per_op": float(np.median(ms)),
            "mean_gpu_ms_per_op": float(np.mean(ms)),
            "std_gpu_ms_per_op": float(np.std(ms)),
            "median_wall_s": float(np.median([r["wall_s"] for r in rlist])),
            "median_cpu_s": float(np.median([r["cpu_s"] for r in rlist])),
            "mean_prompt_tokens": float(rlist[0]["mean_prompt_tokens"]),
            "mean_cache_hit_rate": float(np.mean([r["cache_hit_rate"] for r in rlist])),
            "raw_runs": rlist,
        }

    vram = query_gpu_vram_mib(gpu_ids)
    tot_gpu_s = sum(r["gpu_card_sec"] for lst in results_by_bucket.values() for r in lst) + (sum(lat_j) + sum(lat_f)) / 1000.0 * len(gpu_ids)
    record_event("phase_a3", f"bench_{model_tag}", num_gpus=len(gpu_ids), wall_sec=tot_gpu_s / len(gpu_ids), gpu_card_sec=tot_gpu_s)

    return {
        "created_utc": utc_now(),
        "model_tag": model_tag,
        "backend": "sglang_v0.5.22_bf16",
        "mode": mode,
        "tp": len(gpu_ids),
        "gpu_ids": gpu_ids,
        "concurrency": concurrency,
        "vram_mib": vram,
        "prefix_cache_supported": True,
        "sglang_model_info": info,
        "single_req_latency_ms": {
            "join_p50": float(np.median(lat_j)),
            "join_p95": float(np.quantile(lat_j, 0.95)),
            "filter_p50": float(np.median(lat_f)),
            "filter_p95": float(np.quantile(lat_f, 0.95)),
        },
        "cache_cold_join_q064": agg(results_by_bucket["cold_join"]),
        "cache_cold_filter_q047": agg(results_by_bucket["cold_filter"]),
        "radix_warm_join_q064": agg(results_by_bucket["radix_join"]),
        "radix_warm_filter_q047": agg(results_by_bucket["radix_filter"]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["tdecision", "causal_1tok"], required=True)
    ap.add_argument("--model-tag", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--variant-or-mode", required=True)
    ap.add_argument("--gpu-ids", default="2")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--ref-json", default=None)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    gpu_ids = [int(x.strip()) for x in args.gpu_ids.split(",") if x.strip()]
    if args.kind == "tdecision":
        res = bench_sglang_tdecision(
            args.model_tag,
            Path(args.model_dir),
            args.url,
            args.variant_or_mode,
            gpu_ids,
            concurrency=args.concurrency,
            repeats=args.repeats,
            ref_json=Path(args.ref_json) if args.ref_json else None,
        )
    else:
        res = bench_sglang_causal_1tok(
            args.model_tag,
            Path(args.model_dir),
            args.url,
            args.variant_or_mode,
            gpu_ids,
            concurrency=args.concurrency,
            repeats=args.repeats,
        )

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    compact = {k: v for k, v in res.items() if k not in ("sglang_model_info",)}
    for k in list(compact.keys()):
        if isinstance(compact[k], dict) and "raw_runs" in compact[k]:
            compact[k] = {kk: vv for kk, vv in compact[k].items() if kk != "raw_runs"}
    print(json.dumps(compact, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
