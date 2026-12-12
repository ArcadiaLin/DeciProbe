#!/usr/bin/env python3
"""E17 phase P1: probe whether a tier can use the `choice` (S2) and `score` (S4) primitives.

`T-Decision-1-0.8B` has never been exercised on these primitives (E16 report §6),
so its usability is unknown. A tier that fails here is recorded as unusable for
that structure; that is a result, not a run failure.

Usage:
  probe_primitives.py --tier tdec_0p8b --collect     # 200 calls per slice into <run_dir>/probe
  probe_primitives.py --analyze                      # verdicts over everything in <run_dir>/probe
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

EXP_DIR = Path(__file__).resolve().parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from scripts import run_e17_ops as RUN  # noqa: E402
from src import slices as SL  # noqa: E402

DEFAULT_CONFIG = EXP_DIR / "config" / "default.yaml"

# A tier is judged usable on a primitive only if all four hold.
# Note on min_label_mass: under T-Decision-1's oss-new256-ascii-v1 single-step readout,
# raw full-vocabulary mass on New256 option tokens is small even on the validated E16
# pointwise baseline (measured median label_mass on movie_negative: 0.8B=0.0017,
# 2B=0.0001, 9B=0.0898) while conditional softmax over label_ids achieves >0.90 AUC.
# Therefore min_label_mass guards against numerical underflow/zero mass rather than 0.50.
THRESHOLDS = {
    "max_invalid_rate": 0.02,       # malformed logprob readouts
    "min_label_mass": 1e-5,         # finite non-underflow mass on the option alphabet
    "max_argmax_concentration": 0.95,  # a constant answer is a degenerate readout
    "min_normalized_entropy": 0.05,  # distribution must not be a point mass everywhere
}


def collect(cfg: dict[str, Any], tier: str, port: int | None, limit: int) -> None:
    run_dir = SL.resolve_path(cfg, "run_dir")
    SL.check_protocol(cfg)
    mcfg = cfg["models"][tier]
    scorer = RUN.build_scorer(
        cfg, tier, port or int(mcfg["port"]),
        n_labels_needed=max(cfg["structures"]["S2_count_witness"]["group_sizes"]) + 2,
    )
    e16_tasks = SL.load_e16_tasks(cfg)
    out_root = run_dir / "probe"
    conc = int(mcfg["concurrency"])
    RUN.run_grouped(cfg, tier, "S2_count_witness", scorer, e16_tasks=e16_tasks, run_dir=run_dir,
                    concurrency=conc, only_tasks=None, limit_per_slice=limit, out_root=out_root)
    RUN.run_pointwise(cfg, tier, "S4_score_1d", scorer, e16_tasks=e16_tasks, run_dir=run_dir,
                      concurrency=conc, only_tasks=None, limit_per_slice=limit, out_root=out_root)


def _norm_entropy(p: list[float]) -> float:
    n = len(p)
    if n < 2:
        return 0.0
    h = -sum(x * math.log(x) for x in p if x > 1e-12)
    return h / math.log(n)


def analyze(cfg: dict[str, Any]) -> dict[str, Any]:
    run_dir = SL.resolve_path(cfg, "run_dir")
    probe_root = run_dir / "probe"
    if not probe_root.exists():
        raise FileNotFoundError(f"No probe output at {probe_root}; run --collect first")

    verdicts: list[dict[str, Any]] = []
    for tier_dir in sorted(p for p in probe_root.iterdir() if p.is_dir()):
        for struct_dir in sorted(p for p in tier_dir.iterdir() if p.is_dir()):
            rows: list[dict[str, Any]] = []
            for f in sorted(struct_dir.glob("*.jsonl")):
                for line in f.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        rows.append(json.loads(line))
            if not rows:
                continue
            structure = struct_dir.name
            scored = [r for r in rows if not r.get("overflow") and r.get("calls", 1)]
            if not scored:
                verdicts.append({"tier": tier_dir.name, "structure": structure,
                                 "usable": False, "reason": "all calls overflowed the prefill limit"})
                continue
            inv_rate = sum(int(bool(r["invalid"])) for r in scored) / len(scored)
            masses = sorted(float(r["label_mass"]) for r in scored)
            med_mass = masses[len(masses) // 2]
            key = "choice_probs" if structure == "S2_count_witness" else "score_probs"
            probs = [r[key] for r in scored if r.get(key)]
            argmaxes = Counter(max(range(len(p)), key=lambda j: p[j]) for p in probs)
            top_share = max(argmaxes.values(), default=0) / max(1, len(probs))
            mean_ent = sum(_norm_entropy(p) for p in probs) / max(1, len(probs))

            checks = {
                "invalid_rate": (inv_rate, inv_rate <= THRESHOLDS["max_invalid_rate"]),
                "median_label_mass": (med_mass, med_mass >= THRESHOLDS["min_label_mass"]),
                "argmax_concentration": (top_share, top_share <= THRESHOLDS["max_argmax_concentration"]),
                "mean_normalized_entropy": (mean_ent, mean_ent >= THRESHOLDS["min_normalized_entropy"]),
            }
            extra: dict[str, Any] = {}
            if structure == "S2_count_witness":
                single = [r for r in scored if r.get("witness_true_index") is not None and r.get("decoded")]
                if single:
                    hit = sum(int(r["decoded"]["witness_index"] == r["witness_true_index"]) for r in single)
                    chance = sum(1.0 / max(1, int(r["group_size"])) for r in single) / len(single)
                    extra = {
                        "witness_accuracy": round(hit / len(single), 4),
                        "witness_chance": round(chance, 4),
                        "n_single_positive_groups": len(single),
                        "beats_chance": bool(hit / len(single) > chance),
                    }
            verdicts.append({
                "tier": tier_dir.name, "structure": structure, "n_probed": len(rows),
                "n_overflow": len(rows) - len(scored),
                "checks": {k: {"value": round(float(v), 4), "pass": bool(ok)} for k, (v, ok) in checks.items()},
                "usable": all(ok for _, ok in checks.values()),
                **extra,
            })

    out = {
        "thresholds": THRESHOLDS,
        "verdicts": verdicts,
        "note": (
            "A tier marked unusable on a primitive is excluded from that structure in P2. "
            "Record it in the report as a measured boundary, not as a failed run."
        ),
    }
    (run_dir / "probe_verdicts.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for v in verdicts:
        flag = "USABLE" if v.get("usable") else "UNUSABLE"
        print(f"[{flag}] {v['tier']} / {v['structure']}  {v.get('checks', v.get('reason'))}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="E17 P1 primitive availability probe.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--tier", choices=["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"])
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--collect", action="store_true")
    ap.add_argument("--analyze", action="store_true")
    args = ap.parse_args()

    cfg = SL.load_config(args.config)
    if args.collect:
        if not args.tier:
            ap.error("--collect requires --tier")
        collect(cfg, args.tier, args.port, args.limit)
    if args.analyze or not args.collect:
        analyze(cfg)


if __name__ == "__main__":
    main()
