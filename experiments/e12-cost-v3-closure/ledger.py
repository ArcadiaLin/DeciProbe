#!/usr/bin/env python3
"""Resource ledger & budget guard for E12 (12h wall-clock / 48 A800 GPU-hour caps)."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path("/home/lzx/projs/textual-view")
EXP_DIR = REPO_ROOT / "experiments" / "e12-cost-v3-closure"
CONFIG = json.loads((EXP_DIR / "config.json").read_text(encoding="utf-8"))
RUN_DIR = Path(CONFIG["paths"]["run_dir"])
LEDGER_PATH = RUN_DIR / "resource_ledger.json"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(ts: str) -> float:
    return dt.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_ledger() -> dict[str, Any]:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if LEDGER_PATH.exists():
        return json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    data = {
        "experiment": CONFIG["experiment"],
        "goal_start_utc": CONFIG["goal_start_utc"],
        "config_sha256": file_sha256(EXP_DIR / "config.json"),
        "wall_clock_cap_sec": CONFIG["budgets"]["wall_clock_cap_sec"],
        "gpu_cap_a800_sec": CONFIG["budgets"]["gpu_cap_a800_sec"],
        "cumulative_gpu_card_sec": 0.0,
        "cumulative_cloud_input_tokens": 0,
        "cumulative_cloud_calls": 0,
        "events": [],
    }
    LEDGER_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return data


def record_event(
    stage: str,
    tag: str,
    *,
    num_gpus: int = 0,
    wall_sec: float = 0.0,
    gpu_card_sec: float | None = None,
    cpu_sec: float = 0.0,
    cloud_input_tokens: int = 0,
    cloud_calls: int = 0,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = load_ledger()
    g_sec = float(wall_sec * num_gpus) if gpu_card_sec is None else float(gpu_card_sec)
    ev = {
        "utc": utc_now(),
        "stage": stage,
        "tag": tag,
        "num_gpus": int(num_gpus),
        "wall_sec": round(float(wall_sec), 3),
        "gpu_card_sec": round(g_sec, 3),
        "cpu_sec": round(float(cpu_sec), 3),
        "cloud_input_tokens": int(cloud_input_tokens),
        "cloud_calls": int(cloud_calls),
        "meta": meta or {},
    }
    data["events"].append(ev)
    data["cumulative_gpu_card_sec"] = round(float(data["cumulative_gpu_card_sec"]) + g_sec, 3)
    data["cumulative_cloud_input_tokens"] = int(data["cumulative_cloud_input_tokens"]) + int(cloud_input_tokens)
    data["cumulative_cloud_calls"] = int(data["cumulative_cloud_calls"]) + int(cloud_calls)
    LEDGER_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return check_budget(data)


def check_budget(data: dict[str, Any] | None = None) -> dict[str, Any]:
    if data is None:
        data = load_ledger()
    now_ts = time.time()
    start_ts = parse_utc(data["goal_start_utc"])
    wall_elapsed = max(0.0, now_ts - start_ts)
    gpu_used_sec = float(data["cumulative_gpu_card_sec"])
    summary = {
        "utc": utc_now(),
        "wall_elapsed_sec": round(wall_elapsed, 1),
        "wall_elapsed_hr": round(wall_elapsed / 3600.0, 3),
        "wall_remaining_hr": round((data["wall_clock_cap_sec"] - wall_elapsed) / 3600.0, 3),
        "gpu_used_a800_hr": round(gpu_used_sec / 3600.0, 4),
        "gpu_remaining_a800_hr": round((data["gpu_cap_a800_sec"] - gpu_used_sec) / 3600.0, 4),
        "cloud_input_tokens_used": int(data["cumulative_cloud_input_tokens"]),
        "within_budget": (wall_elapsed < data["wall_clock_cap_sec"]) and (gpu_used_sec < data["gpu_cap_a800_sec"]),
    }
    return summary


if __name__ == "__main__":
    print(json.dumps(check_budget(), indent=2))
