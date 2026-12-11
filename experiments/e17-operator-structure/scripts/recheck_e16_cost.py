#!/usr/bin/env python3
"""E17 phase P0 side task: recheck E16 costs and extract the two-tier contrasts.

CPU only, reads E16 artifacts, writes nothing into E16.

Two questions, both answerable from already-landed data:

1. Cost口径 (README §7). E16's 2B segment materialized 72,159 reused rows at zero
   charge, and `movie_positive` reports 2B at 2.5 card-ms/item against 0.8B at
   7.1. This script recomputes every tier's per-item cost as `measured rate x
   tokens` and reports the gap against the ledger's own per-segment allocation.
   If the gap is large for 2B, the E16 claim that `0.8B -> 2B` is the best
   value-per-card-second is overstated.

2. Is 2B a removable middle tier? E16 enumerated all ten two-tier pools but the
   report lists only `2B+9B`. This pulls `0.8B+9B` out of
   `pool_selection_metrics.csv` and contrasts it with `0.8B+2B+9B`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from src import costs as C  # noqa: E402
from src import slices as SL  # noqa: E402

DEFAULT_CONFIG = EXP_DIR / "config" / "default.yaml"


def recheck_rates(cfg: dict[str, Any]) -> dict[str, Any]:
    ledger_path = SL.resolve_path(cfg, "e16_cost_ledger")
    pred_dir = SL.resolve_path(cfg, "e16_predictions_dir")
    rates = C.tier_rates_card_sec_per_1m(ledger_path)

    # Ledger-side totals, separating live segments from zero-cost cache reuse.
    live_items: dict[str, int] = defaultdict(int)
    live_sec: dict[str, float] = defaultdict(float)
    reused: dict[str, int] = defaultdict(int)
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        t = str(ev.get("tier", ""))
        if ev.get("event_type") == "task_segment":
            live_items[t] += int(ev.get("items_written", 0))
            live_sec[t] += float(ev.get("gpu_card_sec", 0.0))
        elif ev.get("event_type") == "cache_reuse":
            reused[t] += int(ev.get("items_reused", 0))

    out: list[dict[str, Any]] = []
    for tier in sorted(set(list(rates) + list(live_items) + list(reused))):
        rate = rates.get(tier)
        per_task: list[dict[str, Any]] = []
        tier_dir = pred_dir / tier
        if tier_dir.exists() and rate is not None:
            for f in sorted(tier_dir.glob("*.jsonl")):
                toks = n = n_reused = 0
                for line in f.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    n += 1
                    toks += int(r.get("prompt_tokens", 0))
                    n_reused += int(bool(r.get("reused_from")))
                if n:
                    per_task.append({
                        "task_id": f.stem, "n_items": n, "n_reused_rows": n_reused,
                        "mean_tokens": toks / n,
                        "recomputed_card_ms_per_item": C.item_card_ms(toks / n, rate),
                    })
        total_items = live_items[tier] + reused[tier]
        out.append({
            "tier": tier,
            "rate_card_sec_per_1m_tokens": rate,
            "live_items": live_items[tier],
            "reused_items": reused[tier],
            "reuse_share_of_all_rows": (reused[tier] / total_items) if total_items else 0.0,
            "ledger_card_sec": live_sec[tier],
            # What a naive "segment seconds / all rows" allocation would report.
            "naive_card_ms_per_item_all_rows": (live_sec[tier] / total_items * 1000.0) if total_items else None,
            "naive_card_ms_per_item_live_only": (live_sec[tier] / live_items[tier] * 1000.0) if live_items[tier] else None,
            "per_task": per_task,
        })
    return {"rates": rates, "tiers": out}


def pool_contrasts(cfg: dict[str, Any]) -> dict[str, Any]:
    """Pull the two-tier vs three-tier pool rows E16 enumerated but did not report."""
    path = SL.resolve_path(cfg, "e16_run_dir") / "pool_selection_metrics.csv"
    if not path.exists():
        return {"available": False, "reason": f"{path} not found"}
    df = pd.read_csv(path)
    pool_col = "pool_id" if "pool_id" in df.columns else None
    if pool_col is None:
        return {"available": False, "reason": f"no pool column in {list(df.columns)}"}

    def _has(s: str, tiers: set[str], exact: bool) -> bool:
        toks = {t.strip() for t in str(s).replace("+", " ").replace(",", " ").split() if t.strip()}
        norm = {t.replace("tdec_", "").replace("p", ".").lower() for t in toks}
        want = {t.replace("tdec_", "").replace("p", ".").lower() for t in tiers}
        return norm == want if exact else want <= norm

    targets = {
        "0.8B+9B": {"tdec_0p8b", "tdec_9b"},
        "0.8B+2B": {"tdec_0p8b", "tdec_2b"},
        "2B+9B": {"tdec_2b", "tdec_9b"},
        "0.8B+2B+9B": {"tdec_0p8b", "tdec_2b", "tdec_9b"},
        "0.8B+2B+4B": {"tdec_0p8b", "tdec_2b", "tdec_4b"},
    }
    found: dict[str, Any] = {}
    for name, tset in targets.items():
        sub = df[df[pool_col].map(lambda s: _has(s, tset, exact=True))]
        found[name] = sub.to_dict("records") if not sub.empty else None
    return {
        "available": True, "pool_column": pool_col, "rows": found,
        "questions": [
            "0.8B+9B vs 0.8B+2B+9B: 差距小则 2B 是可省的中间档，大则 2B 是中等预算的主力档",
            "0.8B+2B+9B vs 0.8B+2B+4B: E16 报告只差 0.0017 且未给配对检验，第三档在 4B/9B 间是否可分",
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="E16 cost recheck and pool contrast extraction (CPU only).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()

    cfg = SL.load_config(args.config)
    run_dir = SL.resolve_path(cfg, "run_dir")
    run_dir.mkdir(parents=True, exist_ok=True)

    report = {"cost_recheck": recheck_rates(cfg), "pool_contrasts": pool_contrasts(cfg)}
    (run_dir / "cost_recheck.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")

    def _fmt(x: Any, nd: int = 2) -> str:
        return f"{x:.{nd}f}" if isinstance(x, (int, float)) and x is not None else "-"

    print(f"{'tier':<14}{'rate':>10}{'reuse%':>9}{'naive ms/item':>16}{'live-only ms/item':>20}")
    for t in report["cost_recheck"]["tiers"]:
        print(
            f"{t['tier']:<14}"
            f"{_fmt(t['rate_card_sec_per_1m_tokens']):>10}"
            f"{t['reuse_share_of_all_rows'] * 100:>8.1f}%"
            f"{_fmt(t['naive_card_ms_per_item_all_rows']):>16}"
            f"{_fmt(t['naive_card_ms_per_item_live_only']):>20}"
        )
    print(f"\n[recheck] wrote {run_dir / 'cost_recheck.json'}")
    pc = report["pool_contrasts"]
    if pc.get("available"):
        for name, rows in pc["rows"].items():
            print(f"  pool {name}: {'found ' + str(len(rows)) + ' row(s)' if rows else 'NOT FOUND in csv'}")
    else:
        print(f"  pool contrasts unavailable: {pc.get('reason')}")


if __name__ == "__main__":
    main()
