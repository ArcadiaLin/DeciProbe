#!/usr/bin/env python3
"""CLI runner for E14 dataset building, cold-start logging, and per-tier inference."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from src.cost_ledger import append_ledger_event, sample_host_ram_used_mib, sample_vram_mib  # noqa: E402
from src.dataset_builder import DEFAULT_CONFIG, build_all_datasets  # noqa: E402
from src.runners import run_qwen4_off, run_qwen4_thinking, run_tdecision_tier  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-dataset")
    p_build.add_argument("--force", action="store_true")

    p_cs = sub.add_parser("log-cold-start")
    p_cs.add_argument("--server", required=True)
    p_cs.add_argument("--model", required=True)
    p_cs.add_argument("--tp", type=int, required=True)
    p_cs.add_argument("--gpu-ids", required=True, help="Comma-separated GPU IDs, e.g. 2,3")
    p_cs.add_argument("--wall-sec", type=float, required=True)
    p_cs.add_argument("--note", default="")

    p_run = sub.add_parser("run")
    p_run.add_argument("--tier", required=True, choices=["tdec_2b", "tdec_4b", "tdec_9b", "qwen4_off", "qwen4_low", "qwen4_high"])
    p_run.add_argument("--tasks", default="", help="Comma-separated task IDs; empty = all")
    p_run.add_argument("--answer-prefix", default="<answer>")
    p_run.add_argument("--no-e13-reuse", action="store_true")

    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))

    if args.cmd == "build-dataset":
        m = build_all_datasets(args.config, force=args.force)
        print(json.dumps(m, ensure_ascii=False, indent=2))
        return

    if args.cmd == "log-cold-start":
        gids = [int(x) for x in args.gpu_ids.split(",") if x.strip()]
        ledger_path = REPO_ROOT / cfg["paths"]["cost_ledger"]
        append_ledger_event(
            ledger_path,
            {
                "event_type": "cold_start",
                "server": args.server,
                "model": args.model,
                "tp": args.tp,
                "gpu_ids": gids,
                "wall_sec": args.wall_sec,
                "gpu_card_sec": args.wall_sec * args.tp,
                "vram_mib": sample_vram_mib(gids),
                "host_ram_mib": sample_host_ram_used_mib(),
                "note": args.note,
            },
        )
        print(f"Logged cold_start for {args.server}: wall={args.wall_sec:.2f}s, gpu_card_sec={args.wall_sec * args.tp:.2f}s")
        return

    if args.cmd == "run":
        task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()] or None
        tier = args.tier
        if tier in ("tdec_2b", "tdec_4b", "tdec_9b"):
            run_tdecision_tier(cfg, tier, task_ids=task_ids)
        elif tier == "qwen4_off":
            run_qwen4_off(cfg, task_ids=task_ids, answer_prefix=args.answer_prefix)
        elif tier in ("qwen4_low", "qwen4_high"):
            run_qwen4_thinking(cfg, tier, task_ids=task_ids, allow_e13_reuse=not args.no_e13_reuse)


if __name__ == "__main__":
    main()
