"""3-layer cost ledger aligned with docs/designs/model-cost-catalog.md.

- Layer 1 (Physical Ledger): append-only per-segment `cost_ledger.jsonl` recording
  cold start separately from steady-state labeling segments (never loses or double-counts
  across restarts/resumes). Tracks initial calls, repair calls, input/cached/output tokens,
  wall_sec, gpu_card_sec (= wall_sec * tp), cpu_sec, vram_mib, host_ram_mib, and SGLang
  /metrics `spec_accept_length`.
- Layer 2 (USD Numeraire): base $1.50/A800-hr marginal GPU cost + sensitivity across
  {$1.00, $1.50, $2.00, $2.50} and cluster utilization u in {0.25, 0.50, 1.00}.
- Layer 3 (Relative Price Coefficients kappa): against T-Decision-1-9B and E2 Qwen3.8-27B.
"""
from __future__ import annotations

import json
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .provenance import read_jsonl_records


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sample_gpu_vram_mib(gpu_ids: list[int]) -> dict[str, int]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10.0,
        )
        res: dict[str, int] = {}
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2 and int(parts[0]) in gpu_ids:
                res[f"gpu_{parts[0]}_mib"] = int(parts[1])
        return res
    except Exception:
        return {}


def sample_host_ram_mib() -> dict[str, int]:
    try:
        info: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                parts = ln.split()
                if len(parts) >= 2 and parts[0] in ("MemTotal:", "MemAvailable:", "Shmem:"):
                    info[parts[0].rstrip(":")] = int(parts[1]) // 1024
        if "MemTotal" in info and "MemAvailable" in info:
            return {
                "total_mib": info["MemTotal"],
                "used_mib": info["MemTotal"] - info["MemAvailable"],
                "available_mib": info["MemAvailable"],
                "shmem_mib": info.get("Shmem", 0),
            }
    except Exception:
        pass
    return {}


def append_ledger_event(ledger_path: Path, event: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    record = dict(event)
    record.setdefault("recorded_at_utc", utc_now())
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def record_cold_start_event(
    ledger_path: Path,
    *,
    stage: str,
    tp: int,
    gpu_ids: list[int],
    wall_sec: float,
    load_weight_sec: float | None = None,
    kv_cache_alloc_sec: float | None = None,
    cuda_graph_sec: float | None = None,
    engine_e2e_sec: float | None = None,
    notes: str = "",
) -> dict[str, Any]:
    ev = {
        "event_type": "cold_start",
        "stage": stage,
        "tp": int(tp),
        "gpu_ids": list(gpu_ids),
        "wall_sec": round(float(wall_sec), 3),
        "gpu_card_sec": round(float(wall_sec) * int(tp), 3),
        "load_weight_sec": load_weight_sec,
        "kv_cache_alloc_sec": kv_cache_alloc_sec,
        "cuda_graph_sec": cuda_graph_sec,
        "engine_e2e_sec": engine_e2e_sec,
        "vram_mib": sample_gpu_vram_mib(gpu_ids),
        "host_ram_mib": sample_host_ram_mib(),
        "notes": notes,
    }
    append_ledger_event(ledger_path, ev)
    return ev


def _empty_bucket() -> dict[str, Any]:
    return {
        "segments": 0,
        "items_completed": 0,
        "items_failed": 0,
        "calls_total": 0,
        "calls_initial": 0,
        "calls_repair": 0,
        "input_tokens": 0,
        "cached_tokens": 0,
        "output_tokens": 0,
        "output_tokens_initial": 0,
        "output_tokens_repair": 0,
        "wall_sec": 0.0,
        "gpu_card_sec": 0.0,
        "cpu_sec": 0.0,
        "spec_accept_lengths": [],
        "vram_max_mib": 0,
        "host_ram_used_max_mib": 0,
    }


def _add_segment(bucket: dict[str, Any], seg: dict[str, Any]) -> None:
    bucket["segments"] += 1
    bucket["items_completed"] += int(seg.get("items_completed", 0))
    bucket["items_failed"] += int(seg.get("items_failed", 0))
    bucket["calls_total"] += int(seg.get("calls_total", 0))
    bucket["calls_initial"] += int(seg.get("calls_initial", 0))
    bucket["calls_repair"] += int(seg.get("calls_repair", 0))
    bucket["input_tokens"] += int(seg.get("input_tokens", 0))
    bucket["cached_tokens"] += int(seg.get("cached_tokens", 0))
    bucket["output_tokens"] += int(seg.get("output_tokens", 0))
    bucket["output_tokens_initial"] += int(seg.get("output_tokens_initial", 0))
    bucket["output_tokens_repair"] += int(seg.get("output_tokens_repair", 0))
    bucket["wall_sec"] += float(seg.get("wall_sec", 0.0))
    bucket["gpu_card_sec"] += float(seg.get("gpu_card_sec", 0.0))
    bucket["cpu_sec"] += float(seg.get("cpu_sec", 0.0))
    sal = seg.get("spec_accept_length")
    if sal is not None and float(sal) > 0:
        bucket["spec_accept_lengths"].append(float(sal))
    vram = seg.get("vram_mib") or {}
    if isinstance(vram, dict) and vram:
        bucket["vram_max_mib"] = max(bucket["vram_max_mib"], max(int(v) for v in vram.values()))
    hram = seg.get("host_ram_mib") or {}
    if isinstance(hram, dict) and "used_mib" in hram:
        bucket["host_ram_used_max_mib"] = max(bucket["host_ram_used_max_mib"], int(hram["used_mib"]))


def _finalize_bucket(bucket: dict[str, Any], cost_cfg: dict[str, Any], op: str | None = None) -> dict[str, Any]:
    items = max(0, int(bucket["items_completed"]))
    wall_s = float(bucket["wall_sec"])
    gpu_s = float(bucket["gpu_card_sec"])
    in_tok = int(bucket["input_tokens"])
    cached_tok = int(bucket["cached_tokens"])
    out_tok = int(bucket["output_tokens"])
    base_price = float(cost_cfg.get("base_gpu_price_usd_per_hr", 1.50))
    prices = [float(p) for p in cost_cfg.get("sensitivity_gpu_prices_usd_per_hr", [1.0, 1.5, 2.0, 2.5])]
    utils = [float(u) for u in cost_cfg.get("utilization_levels", [0.25, 0.50, 1.00])]

    gpu_ms_per_item = (gpu_s * 1000.0 / items) if items > 0 else 0.0
    usd_total_base = (gpu_s / 3600.0) * base_price
    usd_per_1k_base = (usd_total_base / items * 1000.0) if items > 0 else 0.0

    # Layer 2 sensitivity matrix: price x utilization
    sensitivity: dict[str, dict[str, dict[str, float]]] = {}
    for p in prices:
        pkey = f"usd_{p:.2f}_per_hr"
        sensitivity[pkey] = {}
        for u in utils:
            ukey = f"u_{u:.2f}"
            tot = (gpu_s / 3600.0) * p / u
            per1k = (tot / items * 1000.0) if items > 0 else 0.0
            sensitivity[pkey][ukey] = {
                "usd_total": round(tot, 5),
                "usd_per_1k_ops": round(per1k, 5),
            }

    # Layer 3 relative kappa against T-Decision-1-9B (same op if known, else join baseline)
    ref_t9_join = float(cost_cfg.get("ref_t_dec_9b_join_gpu_ms_per_op", 31.274))
    ref_t9_filt = float(cost_cfg.get("ref_t_dec_9b_filter_gpu_ms_per_op", 17.051))
    ref_e2_gpu_ms = (
        float(cost_cfg.get("ref_e2_qwen38_27b_total_wall_hr", 41.09))
        * 3600.0
        * int(cost_cfg.get("ref_e2_qwen38_27b_tp", 2))
        * 1000.0
        / int(cost_cfg.get("ref_e2_qwen38_27b_total_items", 666223))
    )
    kappa_vs_t9_join = round(gpu_ms_per_item / ref_t9_join, 4) if items > 0 else None
    kappa_vs_t9_filter = round(gpu_ms_per_item / ref_t9_filt, 4) if items > 0 else None
    kappa_vs_t9_matched = (
        kappa_vs_t9_filter if op == "filter" else (kappa_vs_t9_join if op == "join" else kappa_vs_t9_join)
    )
    kappa_vs_e2_27b_avg = round(gpu_ms_per_item / ref_e2_gpu_ms, 4) if items > 0 else None

    sals = bucket["spec_accept_lengths"]
    return {
        "segments": bucket["segments"],
        "items_completed": items,
        "items_failed": bucket["items_failed"],
        "calls_total": bucket["calls_total"],
        "calls_initial": bucket["calls_initial"],
        "calls_repair": bucket["calls_repair"],
        "repair_rate": round(bucket["calls_repair"] / max(1, bucket["calls_initial"]), 5),
        "input_tokens": in_tok,
        "cached_tokens": cached_tok,
        "cache_hit_rate": round(cached_tok / max(1, in_tok), 4),
        "output_tokens": out_tok,
        "output_tokens_initial": bucket["output_tokens_initial"],
        "output_tokens_repair": bucket["output_tokens_repair"],
        "mean_input_tokens": round(in_tok / items, 1) if items > 0 else 0.0,
        "mean_output_tokens": round(out_tok / items, 1) if items > 0 else 0.0,
        "wall_sec": round(wall_s, 3),
        "wall_hr": round(wall_s / 3600.0, 4),
        "gpu_card_sec": round(gpu_s, 3),
        "gpu_card_hr": round(gpu_s / 3600.0, 4),
        "cpu_sec": round(float(bucket["cpu_sec"]), 3),
        "throughput_items_per_sec": round(items / wall_s, 3) if wall_s > 0 else 0.0,
        "output_tok_per_sec": round(out_tok / wall_s, 1) if wall_s > 0 else 0.0,
        "gpu_ms_per_op": round(gpu_ms_per_item, 3),
        "spec_accept_length_mean": round(sum(sals) / len(sals), 3) if sals else None,
        "vram_max_mib": bucket["vram_max_mib"],
        "host_ram_used_max_mib": bucket["host_ram_used_max_mib"],
        "layer2_usd_base_150": {
            "usd_total": round(usd_total_base, 4),
            "usd_per_1k_ops": round(usd_per_1k_base, 5),
        },
        "layer2_sensitivity": sensitivity,
        "layer3_kappa": {
            "vs_t_dec_9b_matched_op": kappa_vs_t9_matched,
            "vs_t_dec_9b_join": kappa_vs_t9_join,
            "vs_t_dec_9b_filter": kappa_vs_t9_filter,
            "vs_e2_qwen38_27b_thinking_avg": kappa_vs_e2_27b_avg,
        },
    }


def aggregate_cost_ledger(ledger_path: Path, cost_cfg: dict[str, Any]) -> dict[str, Any]:
    """Aggregate append-only `cost_ledger.jsonl` into Layer 1/2/3 summaries by query/slice/stage/global.

    Deduplicates segments by `segment_id` (if present) so accidental duplicate log writes can never double-count.
    """
    events, corrupted = read_jsonl_records(ledger_path)
    cold_starts: list[dict[str, Any]] = []
    seen_seg_ids: set[str] = set()

    by_query: dict[str, dict[str, Any]] = defaultdict(_empty_bucket)
    query_meta: dict[str, dict[str, str]] = {}
    by_slice: dict[str, dict[str, Any]] = defaultdict(_empty_bucket)
    slice_op: dict[str, str] = {}
    by_stage: dict[str, dict[str, Any]] = defaultdict(_empty_bucket)
    overall = _empty_bucket()

    for ev in events:
        etype = ev.get("event_type")
        if etype == "cold_start":
            cold_starts.append(ev)
            continue
        if etype != "labeling_segment":
            continue
        seg_id = ev.get("segment_id")
        if seg_id is not None:
            if seg_id in seen_seg_ids:
                continue
            seen_seg_ids.add(seg_id)

        stage = str(ev["stage"])
        sl = str(ev["slice"])
        qid = str(ev["query_id"])
        op = str(ev.get("op", ""))
        qkey = f"{stage}::{qid}"
        skey = f"{stage}::{sl}"

        query_meta[qkey] = {"stage": stage, "slice": sl, "query_id": qid, "op": op}
        slice_op[skey] = op

        _add_segment(by_query[qkey], ev)
        _add_segment(by_slice[skey], ev)
        _add_segment(by_stage[stage], ev)
        _add_segment(overall, ev)

    cold_wall = sum(float(c.get("wall_sec", 0.0)) for c in cold_starts)
    cold_gpu = sum(float(c.get("gpu_card_sec", 0.0)) for c in cold_starts)
    base_price = float(cost_cfg.get("base_gpu_price_usd_per_hr", 1.50))

    ref_e2_gpu_hr = float(cost_cfg.get("ref_e2_qwen38_27b_total_wall_hr", 41.09)) * int(
        cost_cfg.get("ref_e2_qwen38_27b_tp", 2)
    )
    stage2_summary = (
        _finalize_bucket(by_stage["stage2_semceb"], cost_cfg)
        if "stage2_semceb" in by_stage
        else None
    )
    e2_total_cost_ratio = (
        round(stage2_summary["gpu_card_hr"] / ref_e2_gpu_hr, 4)
        if stage2_summary and ref_e2_gpu_hr > 0
        else None
    )

    return {
        "generated_at_utc": utc_now(),
        "ledger_path": str(ledger_path),
        "corrupted_ledger_lines": len(corrupted),
        "cold_start_summary": {
            "count": len(cold_starts),
            "wall_sec": round(cold_wall, 3),
            "gpu_card_sec": round(cold_gpu, 3),
            "gpu_card_hr": round(cold_gpu / 3600.0, 4),
            "usd_base_150": round((cold_gpu / 3600.0) * base_price, 4),
            "events": cold_starts,
        },
        "steady_state_overall": _finalize_bucket(overall, cost_cfg),
        "by_stage": {st: _finalize_bucket(b, cost_cfg) for st, b in sorted(by_stage.items())},
        "by_slice": {
            sk: _finalize_bucket(b, cost_cfg, op=slice_op.get(sk))
            for sk, b in sorted(by_slice.items())
        },
        "by_query": {
            qk: {**query_meta[qk], **_finalize_bucket(b, cost_cfg, op=query_meta[qk]["op"])}
            for qk, b in sorted(by_query.items())
        },
        "stage2_semceb_vs_e2_qwen38_27b": {
            "e2_qwen38_27b_gpu_card_hr": round(ref_e2_gpu_hr, 4),
            "e13_qwen4_gpu_card_hr": stage2_summary["gpu_card_hr"] if stage2_summary else None,
            "gpu_card_hr_ratio_qwen4_over_27b": e2_total_cost_ratio,
            "speedup_27b_over_qwen4": (
                round(ref_e2_gpu_hr / stage2_summary["gpu_card_hr"], 3)
                if stage2_summary and stage2_summary["gpu_card_hr"] > 0
                else None
            ),
        },
    }
