"""Three-layer physical & economic cost ledger aligned with docs/designs/model-cost-catalog.md."""
from __future__ import annotations

import datetime as dt
import fcntl
import json
import re
import subprocess
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sample_vram_mib(gpu_ids: list[int]) -> float | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=10,
        )
        by_id: dict[int, float] = {}
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2:
                by_id[int(parts[0])] = float(parts[1])
        vals = [by_id[g] for g in gpu_ids if g in by_id]
        return float(sum(vals)) if vals else None
    except Exception:
        return None


def sample_host_ram_used_mib() -> float | None:
    try:
        info: dict[str, int] = {}
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                toks = v.strip().split()
                if toks and toks[0].isdigit():
                    info[k.strip()] = int(toks[0])  # KiB
        if "MemTotal" in info and "MemAvailable" in info:
            return round((info["MemTotal"] - info["MemAvailable"]) / 1024.0, 1)
    except Exception:
        pass
    return None


def scrape_sglang_metrics(base_url: str) -> dict[str, float]:
    """Scrape Prometheus /metrics from SGLang (proxy bypassed)."""
    out: dict[str, float] = {}
    try:
        with _NO_PROXY.open(f"{base_url.rstrip('/')}/metrics", timeout=5.0) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+eE0-9.]+)", line)
            if not m:
                continue
            name, val_s = m.group(1), m.group(2)
            try:
                val = float(val_s)
            except ValueError:
                continue
            if any(
                k in name
                for k in (
                    "spec_accept_length",
                    "spec_accept_rate",
                    "cache_hit_rate",
                    "prompt_tokens",
                    "generation_tokens",
                )
            ):
                out[name] = val
    except Exception:
        pass
    return out


def extract_spec_accept_length(metrics_after: dict[str, float]) -> float | None:
    for k, v in metrics_after.items():
        if "spec_accept_length" in k and not k.endswith(("_count", "_sum", "_bucket")):
            return float(v)
    return None


def append_ledger_event(ledger_path: Path, event: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(event)
    rec.setdefault("timestamp_utc", utc_now_iso())
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with ledger_path.open("a", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.write(line)
            f.flush()
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)


def load_ledger_events(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    events: list[dict[str, Any]] = []
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def aggregate_cost_ledger(
    events: list[dict[str, Any]],
    *,
    base_gpu_price_per_hr: float = 1.50,
    sensitivity_prices: list[float] | None = None,
    utilization_levels: list[float] | None = None,
    reference_tier: str = "tdec_9b",
) -> dict[str, Any]:
    """Compute 3-layer cost summary (Layer 1 physical, Layer 2 economic, Layer 3 kappa)."""
    sensitivity_prices = sensitivity_prices or [1.00, 1.50, 2.00, 2.50]
    utilization_levels = utilization_levels or [0.25, 0.50, 1.00]

    cold_starts = [e for e in events if e.get("event_type") == "cold_start"]
    segments = [e for e in events if e.get("event_type") == "task_segment"]

    # Deduplicate exact segment_id if re-emitted
    dedup_segments: list[dict[str, Any]] = []
    seen_seg: set[str] = set()
    for e in segments:
        sid = e.get("segment_id")
        if sid and sid in seen_seg:
            continue
        if sid:
            seen_seg.add(sid)
        dedup_segments.append(e)

    def _agg_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
        items = sum(int(r.get("items_written", 0)) for r in rows)
        c_init = sum(int(r.get("calls_initial", 0)) for r in rows)
        c_rep = sum(int(r.get("calls_repair", 0)) for r in rows)
        t_in = sum(int(r.get("input_tokens", 0)) for r in rows)
        t_cache = sum(int(r.get("cached_tokens", 0)) for r in rows)
        t_out = sum(int(r.get("output_tokens", 0)) for r in rows)
        wall = sum(float(r.get("wall_sec", 0.0)) for r in rows)
        gpu_cs = sum(float(r.get("gpu_card_sec", 0.0)) for r in rows)
        cpu_s = sum(float(r.get("cpu_sec", 0.0)) for r in rows)
        vram_vals = [float(r["vram_mib"]) for r in rows if r.get("vram_mib") is not None]
        ram_vals = [float(r["host_ram_mib"]) for r in rows if r.get("host_ram_mib") is not None]
        spec_vals = [float(r["spec_accept_length"]) for r in rows if r.get("spec_accept_length") is not None]

        gpu_ms_per_op = (gpu_cs * 1000.0 / items) if items > 0 else 0.0
        total_usd = (gpu_cs / 3600.0) * base_gpu_price_per_hr
        usd_per_1k = (total_usd * 1000.0 / items) if items > 0 else 0.0

        sens_usd_per_1k = {
            f"${p:.2f}/hr": (gpu_cs / 3600.0) * p * 1000.0 / items if items > 0 else 0.0
            for p in sensitivity_prices
        }
        opp_usd_per_1k = {
            f"u={u:.2f}": usd_per_1k / u if u > 0 else 0.0
            for u in utilization_levels
        }

        return {
            "items_written": items,
            "calls_initial": c_init,
            "calls_repair": c_rep,
            "repair_rate": (c_rep / c_init) if c_init > 0 else 0.0,
            "input_tokens": t_in,
            "cached_tokens": t_cache,
            "cache_hit_rate": (t_cache / t_in) if t_in > 0 else 0.0,
            "output_tokens": t_out,
            "avg_input_tokens": (t_in / items) if items > 0 else 0.0,
            "avg_output_tokens": (t_out / items) if items > 0 else 0.0,
            "wall_sec": wall,
            "gpu_card_sec": gpu_cs,
            "gpu_card_hr": gpu_cs / 3600.0,
            "cpu_sec": cpu_s,
            "throughput_items_per_sec": (items / wall) if wall > 0 else 0.0,
            "gpu_ms_per_op": gpu_ms_per_op,
            "total_usd_base": total_usd,
            "usd_per_1k_ops_base": usd_per_1k,
            "vram_mib_max": max(vram_vals) if vram_vals else None,
            "host_ram_mib_max": max(ram_vals) if ram_vals else None,
            "spec_accept_length_mean": (sum(spec_vals) / len(spec_vals)) if spec_vals else None,
            "sensitivity_usd_per_1k": sens_usd_per_1k,
            "opportunity_usd_per_1k": opp_usd_per_1k,
            "any_reused_from_e13": any(bool(r.get("reused_from_e13")) for r in rows),
        }

    by_tier_task: dict[tuple[str, str], list[dict[str, Any]]] = {}
    by_tier: dict[str, list[dict[str, Any]]] = {}
    for seg in dedup_segments:
        tier = str(seg["tier"])
        tid = str(seg["task_id"])
        by_tier_task.setdefault((tier, tid), []).append(seg)
        by_tier.setdefault(tier, []).append(seg)

    tier_task_summary: dict[str, dict[str, Any]] = {}
    for (tier, tid), rows in sorted(by_tier_task.items()):
        rec = _agg_rows(rows)
        rec["tier"] = tier
        rec["task_id"] = tid
        tier_task_summary[f"{tier}::{tid}"] = rec

    # Add Layer 3 kappa per task relative to reference_tier
    for key, rec in tier_task_summary.items():
        ref_key = f"{reference_tier}::{rec['task_id']}"
        ref = tier_task_summary.get(ref_key)
        if ref and ref["gpu_ms_per_op"] > 0:
            rec["kappa_workload"] = rec["gpu_ms_per_op"] / ref["gpu_ms_per_op"]
            rec["kappa_economic_base"] = rec["usd_per_1k_ops_base"] / ref["usd_per_1k_ops_base"]
        else:
            rec["kappa_workload"] = None
            rec["kappa_economic_base"] = None

    tier_summary: dict[str, dict[str, Any]] = {}
    for tier, rows in sorted(by_tier.items()):
        rec = _agg_rows(rows)
        rec["tier"] = tier
        tier_summary[tier] = rec

    ref_global = tier_summary.get(reference_tier)
    for tier, rec in tier_summary.items():
        if ref_global and ref_global["gpu_ms_per_op"] > 0:
            rec["kappa_workload_global"] = rec["gpu_ms_per_op"] / ref_global["gpu_ms_per_op"]
            rec["kappa_economic_global"] = rec["usd_per_1k_ops_base"] / ref_global["usd_per_1k_ops_base"]
        else:
            rec["kappa_workload_global"] = None
            rec["kappa_economic_global"] = None

    cold_start_summary = {
        "count": len(cold_starts),
        "total_wall_sec": sum(float(e.get("wall_sec", 0.0)) for e in cold_starts),
        "total_gpu_card_sec": sum(float(e.get("gpu_card_sec", 0.0)) for e in cold_starts),
        "events": cold_starts,
    }

    global_inference = _agg_rows(dedup_segments)
    return {
        "base_gpu_price_per_hr": base_gpu_price_per_hr,
        "reference_tier": reference_tier,
        "cold_starts": cold_start_summary,
        "global_inference": global_inference,
        "by_tier": tier_summary,
        "by_tier_task": list(tier_task_summary.values()),
    }


def write_cost_summary_files(
    ledger_path: Path,
    out_json: Path,
    out_csv: Path,
    **kwargs: Any,
) -> dict[str, Any]:
    events = load_ledger_events(ledger_path)
    summary = aggregate_cost_ledger(events, **kwargs)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    flat_rows = []
    for rec in summary["by_tier_task"]:
        row = {k: v for k, v in rec.items() if not isinstance(v, dict)}
        for k, v in rec["sensitivity_usd_per_1k"].items():
            row[f"usd_1k_{k}"] = v
        for k, v in rec["opportunity_usd_per_1k"].items():
            row[f"opp_usd_1k_{k}"] = v
        flat_rows.append(row)
    pd.DataFrame(flat_rows).to_csv(out_csv, index=False)
    return summary
