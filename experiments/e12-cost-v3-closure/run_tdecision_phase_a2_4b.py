#!/usr/bin/env python3
"""Phase A2: Run T-Decision-1-4B across all 4 DM variants on exact E10 Phase 1 D-only split
(10 queries x 2 splits x 4 variants = 25,760 items) via verified SGLang v0.5.22 server,
freeze B0 protocol on D-explore, and compute B0-Cal + paired CIs vs 2B/9B/27B/Gemini.
"""
from __future__ import annotations

import argparse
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

from ledger import CONFIG, RUN_DIR, record_event, utc_now
from phase1_b0_freeze import evaluate_b0_cal, evaluate_model_variants, load_phase1_dataset
from phase_a1_parity import SGLangTDecisionClient
from prompts_b0 import DM_VARIANTS, build_tacit_item


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:30012")
    ap.add_argument("--model-dir", default="/srv/models/t-tech/T-Decision-1-4B")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--output-raw", default=str(RUN_DIR / "phase_a2_tdecision_4b_raw.json"))
    ap.add_argument("--output-eval", default=str(RUN_DIR / "phase_a2_tdecision_4b_eval.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    ds = load_phase1_dataset()
    client = SGLangTDecisionClient(args.url, Path(args.model_dir))
    noul_opts = {"false": "False", "true": "True"}

    out_raw: dict[str, Any] = {}
    total_items = 0
    total_toks = 0
    for var in DM_VARIANTS:
        tv = time.perf_counter()
        jobs: list[tuple[Any, str, dict[str, str]]] = []
        idx_map: list[tuple[str, str]] = []
        for qid, sp_dict in ds.items():
            for sp, pack in sp_dict.items():
                for it in pack["items"]:
                    ti = build_tacit_item(var, it)
                    jobs.append((ti["state"], ti["question"], noul_opts))
                    idx_map.append((qid, sp))
        res = client.score_batch(jobs, concurrency=args.concurrency, sglang_batch=1)
        for (qid, sp), r in zip(idx_map, res):
            out_raw.setdefault(var, {}).setdefault(qid, {}).setdefault(sp, []).append({
                "prob": float(r["prob_true"]),
                "mass": float(r["mass"]),
                "prompt_tokens": int(r["prompt_tokens"]),
                "cached_tokens": int(r["cached_tokens"]),
            })
        total_items += len(jobs)
        total_toks += sum(int(r["prompt_tokens"]) for r in res)
        print(
            f"[A2 T-Dec-4B] {var:<20} n={len(jobs)} dt={time.perf_counter()-tv:.1f}s "
            f"({(time.perf_counter()-tv)/len(jobs)*1000:.2f} ms/op)",
            flush=True,
        )

    wall_s = time.perf_counter() - t0
    record_event(
        "phase_a2",
        "t_decision_1_4b_phase1",
        num_gpus=1,
        wall_sec=wall_s,
        meta={"n_items": total_items, "total_prompt_tokens": total_toks},
    )

    Path(args.output_raw).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_raw).write_text(
        json.dumps({"created_utc": utc_now(), "wall_s": wall_s, "scores": out_raw}),
        encoding="utf-8",
    )

    ev = evaluate_model_variants("t_decision_1_4b", out_raw, ds, DM_VARIANTS)
    b0_cal = evaluate_b0_cal({"t_decision_1_4b": ev["frozen_variant"]}, {"t_decision_1_4b": out_raw}, ds)

    summary = {
        "created_utc": utc_now(),
        "wall_s": wall_s,
        "ms_per_item": wall_s / max(1, total_items) * 1000.0,
        "total_items": total_items,
        "total_prompt_tokens": total_toks,
        "eval": ev,
        "b0_cal": b0_cal,
    }
    Path(args.output_eval).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[A2 T-Dec-4B DONE] frozen={ev['frozen_variant']} "
        f"(explore={ev['selected_on_explore']}, confirmed={ev['confirmed_within_ci']}, sensitive={ev['protocol_sensitive']})",
        flush=True,
    )
    for v in DM_VARIANTS:
        e = ev["D-explore"]["per_variant"][v]
        c = ev["D-confirm"]["per_variant"][v]
        print(
            f"  {v:<20} EXP AUC={e['mean_auc']:.4f} F1={e['mean_f1']:.4f} ECE={e['mean_ece']:.4f} | "
            f"CONF AUC={c['mean_auc']:.4f} F1={c['mean_f1']:.4f} ECE={c['mean_ece']:.4f} tok={c['mean_tokens']:.1f}",
            flush=True,
        )
    for obj_k, row in b0_cal["t_decision_1_4b"].items():
        print(
            f"  B0-Cal {obj_k:<16}: raw={row['mean_u_raw']:+.4f} platt={row['mean_u_platt']:+.4f} "
            f"p40={row['mean_u_platt_40']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
