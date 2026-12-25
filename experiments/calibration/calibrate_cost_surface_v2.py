"""Hardware cost surface v2 calibration (query-independent A800 benchmark).

Addresses the three root causes identified in `hardware-cost-surface-v1`:
1. Per-cell untimed warmup before every (L, W) measurement (eliminating first-run
   cold-start / kernel-compilation spikes at short lengths such as L=96, W=32).
2. Higher replication count (5 repeats for L<=2560 and L=5120/W<=16; 3 repeats for
   longer waves) so medians are robust to transient jitter, with all warmups logged
   separately for full auditability.
3. Exact 2D bivariate isotonic projection in log-space (Dykstra's alternating PAVA),
   enforcing both monotonicity non-decreasing in L and non-increasing in W without
   polluting clean neighboring lengths or creating non-monotone W humps.
4. Separate OS worker process per GPU (eliminating shared-GIL HTTP client contention)
   plus an independent held-out off-grid validation suite spanning all wave widths,
   explicitly including W=32.

Zero evaluation task prompts, candidate distributions, or labels are accessed.
Exclusively uses GPU 0 and GPU 1, tears down all project-owned containers in `finally`,
and verifies complete GPU memory release via `nvidia-smi`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from experiments.main3.provenance import git_commit
from system.contracts import ActionSpec
from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.live import check_gpu_exclusive, local_executor
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.measured import EncodedRequest, LocalDM

DEFAULT_V2_DIR = Path("runs/calibration/hardware-cost-surface-v2")
SNAPSHOT_META_SOURCE = Path("runs/main4/workload-a-v1/snapshot")
FALLBACK_META_SOURCE = Path("runs/acquisition/external-natural-v1")

TIERS: tuple[str, ...] = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
L_GRID: tuple[int, ...] = (96, 160, 320, 640, 1280, 2560, 5120, 10240, 18432, 28672)
W_GRID: tuple[int, ...] = (1, 4, 8, 16, 32, 64)
MAX_MEASURED_W_BY_L: dict[int, int] = {
    96: 64,
    160: 64,
    320: 64,
    640: 64,
    1280: 64,
    2560: 64,
    5120: 32,
    10240: 16,
    18432: 8,
    28672: 4,
}
CHOICE_CHECK_POINTS: tuple[tuple[int, int], ...] = (
    (160, 32),
    (320, 1),
    (320, 32),
    (1280, 32),
    (5120, 16),
)
# Independent held-out off-grid (L, W) validation suite (explicitly includes W=32 and non-grid W/L).
VALIDATION_POINTS: tuple[tuple[int, int], ...] = (
    (128, 4),
    (128, 16),
    (128, 32),
    (128, 48),
    (128, 64),
    (224, 8),
    (224, 24),
    (224, 32),
    (224, 64),
    (480, 16),
    (480, 32),
    (480, 48),
    (480, 64),
    (960, 8),
    (960, 32),
    (960, 64),
    (1920, 16),
    (1920, 32),
    (1920, 64),
    (3840, 12),
    (3840, 32),
    (7680, 8),
    (7680, 16),
)
CALIBRATION_SEED = 20261224


def _pava_nondecreasing(values: np.ndarray) -> np.ndarray:
    """Pool-Adjacent-Violators 1D monotone non-decreasing L2 projection."""
    blocks: list[list[float]] = [[float(v), 1.0] for v in values]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] / blocks[i][1] > blocks[i + 1][0] / blocks[i + 1][1] + 1e-15:
            blocks[i][0] += blocks[i + 1][0]
            blocks[i][1] += blocks[i + 1][1]
            blocks.pop(i + 1)
            if i > 0:
                i -= 1
        else:
            i += 1
    out: list[float] = []
    for s, w in blocks:
        out.extend([s / w] * round(w))
    return np.asarray(out, dtype=np.float64)


def _pava_nonincreasing(values: np.ndarray) -> np.ndarray:
    """Pool-Adjacent-Violators 1D monotone non-increasing L2 projection."""
    return -_pava_nondecreasing(-values)


def project_2d_monotone_log(raw_matrix: np.ndarray, *, max_iters: int = 1000) -> np.ndarray:
    """Exact L2-optimal 2D isotonic projection in log-space via Dykstra's algorithm.

    Input shape: (n_waves, n_lengths), strictly positive.
    Output satisfies:
      - non-decreasing along axis 1 (prompt length L)
      - non-increasing along axis 0 (wave batch size W)
    Minimizes sum (log(X) - log(Y))^2 so relative scale is preserved across 3 orders of magnitude.
    """
    y = np.log(np.maximum(np.asarray(raw_matrix, dtype=np.float64), 1e-12))
    x = y.copy()
    p = np.zeros_like(y)
    q = np.zeros_like(y)
    n_w, n_l = y.shape

    for _ in range(max_iters):
        r = x + p
        x_row = np.empty_like(r)
        for wi in range(n_w):
            x_row[wi] = _pava_nondecreasing(r[wi])
        p = r - x_row

        s = x_row + q
        x_new = np.empty_like(s)
        for li in range(n_l):
            x_new[:, li] = _pava_nonincreasing(s[:, li])
        q = s - x_new

        diff = float(np.max(np.abs(x_new - x)))
        x = x_new
        row_ok = bool(np.all(np.diff(x, axis=1) >= -1e-12))
        col_ok = bool(np.all(np.diff(x, axis=0) <= 1e-12))
        if diff < 1e-13 and row_ok and col_ok:
            break

    # Final safety clamp in case of floating rounding at 1e-13 level.
    out = np.exp(x)
    for wi in range(n_w):
        out[wi] = np.maximum.accumulate(out[wi])
    for li in range(n_l):
        out[:, li] = np.minimum.accumulate(out[:, li])
    return np.maximum(out, 1e-9)


def _make_wave_batch(
    rng: np.random.Generator,
    tier: str,
    kind: str,
    length: int,
    wave_size: int,
    label_ids: tuple[int, ...],
    tag: str,
) -> tuple[tuple[ActionSpec, ...], dict[str, EncodedRequest]]:
    n_labels = 2 if kind in ("S0", "S1") else 10
    chosen_labels = tuple(int(x) for x in label_ids[:n_labels])
    members = tuple(f"m{j}" for j in range(8)) if kind == "S2" else ("m0",)
    k_val = 8 if kind == "S2" else 0
    actions: list[ActionSpec] = []
    requests: dict[str, EncodedRequest] = {}
    # Distinct non-special vocabulary tokens in [512, 32768) so zero prefix sharing is possible.
    mat = rng.integers(512, 32768, size=(wave_size, length), dtype=np.int32)
    for idx in range(wave_size):
        toks = tuple(int(x) for x in mat[idx].tolist())
        key = f"benchv2|{tier}|{kind}|L{length}|W{wave_size}|{tag}|{idx}"
        fp = hashlib.sha256(f"{key}|{toks[0]}|{toks[-1]}".encode()).hexdigest()
        actions.append(
            ActionSpec(
                key=key,
                kind=kind,  # type: ignore[arg-type]
                tier=tier,
                members=members,
                tokens=length,
                cost=0.0,
                k=k_val,
                fingerprint=fp,
            )
        )
        requests[key] = EncodedRequest(
            input_ids=toks,
            label_ids=chosen_labels,
            fingerprint=fp,
        )
    return tuple(actions), requests


def _measure_wave(
    tier: str,
    port: int,
    concurrency: int,
    actions: tuple[ActionSpec, ...],
    requests: dict[str, EncodedRequest],
) -> tuple[float, float]:
    dm = LocalDM(requests, {tier: port}, concurrency=concurrency)
    t0 = time.perf_counter()
    obs = dm.execute(actions)
    wall_sec = time.perf_counter() - t0
    if len(obs) != len(actions) or any(o.invalid or o.overflow for o in obs):
        errors = [o.error for o in obs if o.invalid or o.overflow]
        raise RuntimeError(f"benchmark wave failed on {tier}: {errors[:3]}")
    seg_sec = float(dm.segments[-1][3]) if dm.segments else float(wall_sec)
    return float(wall_sec), seg_sec


def _benchmark_one_tier(
    tier: str,
    port: int,
    label_ids: tuple[int, ...],
    concurrency: int,
    repeats: int,
    long_repeats: int,
    val_repeats: int,
) -> dict[str, Any]:
    seed_offset = TIERS.index(tier)
    rng = np.random.default_rng(CALIBRATION_SEED + 97 * seed_offset)
    val_rng = np.random.default_rng(CALIBRATION_SEED + 10000 + 97 * seed_offset)

    warmups: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    # 1. Initial global warmup across representative prefill kernel shapes.
    for w_warm, l_warm in ((1, 160), (8, 1280), (32, 1280), (4, 10240), (1, 28672)):
        acts, reqs = _make_wave_batch(rng, tier, "S0", l_warm, w_warm, label_ids, "gwarm")
        sec, seg = _measure_wave(tier, port, concurrency, acts, reqs)
        warmups.append(
            {
                "tier": tier,
                "phase": "global_warmup",
                "primitive": "noul",
                "length": l_warm,
                "wave_size": w_warm,
                "warmup_idx": 0,
                "wave_seconds": sec,
                "segment_seconds": seg,
                "per_call_sec": sec / w_warm,
            }
        )

    # 2. Primary 2D (L, W) grid for 2-label `noul` (S0/S1), with mandatory per-cell warmup.
    for length in L_GRID:
        w_cap = MAX_MEASURED_W_BY_L[length]
        for w in W_GRID:
            if w > w_cap:
                continue
            n_warm = 2 if length <= 640 else 1
            for wi in range(n_warm):
                acts, reqs = _make_wave_batch(
                    rng, tier, "S0", length, w, label_ids, f"cwarm_{wi}"
                )
                sec, seg = _measure_wave(tier, port, concurrency, acts, reqs)
                warmups.append(
                    {
                        "tier": tier,
                        "phase": "cell_warmup",
                        "primitive": "noul",
                        "length": length,
                        "wave_size": w,
                        "warmup_idx": wi,
                        "wave_seconds": sec,
                        "segment_seconds": seg,
                        "per_call_sec": sec / w,
                    }
                )

            n_rep = repeats if (length <= 2560 or (length == 5120 and w <= 16)) else long_repeats
            cell_pcs: list[float] = []
            for rep in range(n_rep):
                acts, reqs = _make_wave_batch(
                    rng, tier, "S0", length, w, label_ids, f"noul_r{rep}"
                )
                sec, seg = _measure_wave(tier, port, concurrency, acts, reqs)
                pc = sec / w
                cell_pcs.append(pc)
                records.append(
                    {
                        "tier": tier,
                        "primitive": "noul",
                        "length": length,
                        "wave_size": w,
                        "repeat": rep,
                        "wave_seconds": sec,
                        "segment_seconds": seg,
                        "per_call_sec": pc,
                        "rate_s_per_mtok": 1e6 * sec / (w * length),
                    }
                )
            ratio = max(cell_pcs) / min(cell_pcs)
            if ratio > 1.25:
                print(
                    f"[cal-hw-v2][WARN] {tier} L={length} W={w}: max/min={ratio:.3f} "
                    f"pcs_ms={[round(x * 1e3, 3) for x in cell_pcs]}",
                    flush=True,
                )

    # 3. Choice (10-label S2 k=8) parity check with per-point warmup and alternating order.
    ratios: list[float] = []
    for length, w in CHOICE_CHECK_POINTS:
        for kind_w, prim_w in (("S0", "noul"), ("S2", "choice10")):
            acts_w, reqs_w = _make_wave_batch(rng, tier, kind_w, length, w, label_ids, "pwarm")
            sec, seg = _measure_wave(tier, port, concurrency, acts_w, reqs_w)
            warmups.append(
                {
                    "tier": tier,
                    "phase": "parity_warmup",
                    "primitive": prim_w,
                    "length": length,
                    "wave_size": w,
                    "warmup_idx": 0,
                    "wave_seconds": sec,
                    "segment_seconds": seg,
                    "per_call_sec": sec / w,
                }
            )
        n_rep = repeats if length <= 2560 else long_repeats
        c_secs: list[float] = []
        n_secs: list[float] = []
        for rep in range(n_rep):
            acts_n, reqs_n = _make_wave_batch(
                rng, tier, "S0", length, w, label_ids, f"parity_n_r{rep}"
            )
            acts_c, reqs_c = _make_wave_batch(
                rng, tier, "S2", length, w, label_ids, f"parity_c_r{rep}"
            )
            if rep % 2 == 0:
                sn, _ = _measure_wave(tier, port, concurrency, acts_n, reqs_n)
                sc, seg_c = _measure_wave(tier, port, concurrency, acts_c, reqs_c)
            else:
                sc, seg_c = _measure_wave(tier, port, concurrency, acts_c, reqs_c)
                sn, _ = _measure_wave(tier, port, concurrency, acts_n, reqs_n)
            n_secs.append(sn)
            c_secs.append(sc)
            records.append(
                {
                    "tier": tier,
                    "primitive": "choice10",
                    "length": length,
                    "wave_size": w,
                    "repeat": rep,
                    "wave_seconds": sc,
                    "segment_seconds": seg_c,
                    "per_call_sec": sc / w,
                    "rate_s_per_mtok": 1e6 * sc / (w * length),
                }
            )
        ratios.append(float(np.median(c_secs) / max(np.median(n_secs), 1e-9)))

    choice_mult = float(np.clip(np.median(ratios), 0.95, 1.10))
    if abs(choice_mult - 1.0) <= 0.015:
        choice_mult = 1.0

    # 4. Independent held-out off-grid validation waves (for unbiased v1 vs v2 accuracy audit).
    for length, w in VALIDATION_POINTS:
        acts_w, reqs_w = _make_wave_batch(val_rng, tier, "S0", length, w, label_ids, "vwarm")
        sec, seg = _measure_wave(tier, port, concurrency, acts_w, reqs_w)
        warmups.append(
            {
                "tier": tier,
                "phase": "validation_warmup",
                "primitive": "noul",
                "length": length,
                "wave_size": w,
                "warmup_idx": 0,
                "wave_seconds": sec,
                "segment_seconds": seg,
                "per_call_sec": sec / w,
            }
        )
        for rep in range(val_repeats):
            acts, reqs = _make_wave_batch(val_rng, tier, "S0", length, w, label_ids, f"val_r{rep}")
            sec, seg = _measure_wave(tier, port, concurrency, acts, reqs)
            val_records.append(
                {
                    "tier": tier,
                    "primitive": "noul",
                    "length": length,
                    "wave_size": w,
                    "repeat": rep,
                    "wave_seconds": sec,
                    "segment_seconds": seg,
                    "per_call_sec": sec / w,
                    "rate_s_per_mtok": 1e6 * sec / (w * length),
                }
            )

    elapsed = time.perf_counter() - t_start
    print(
        f"[cal-hw-v2] finished {tier} in {elapsed:.1f}s "
        f"(raw choice_ratio median={np.median(ratios):.4f} -> mult={choice_mult:.4f}, "
        f"n_grid_rows={len(records)}, n_val_rows={len(val_records)})",
        flush=True,
    )
    return {
        "tier": tier,
        "elapsed_sec": elapsed,
        "choice_mult": choice_mult,
        "choice_ratios": ratios,
        "warmups": warmups,
        "records": records,
        "validation": val_records,
    }


def _cleanup_project_containers() -> None:
    out = subprocess.run(
        [
            "docker",
            "ps",
            "-aq",
            "--filter",
            "label=project=textual-view-acquisition",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    cids = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    for cid in cids:
        subprocess.run(["docker", "rm", "-f", cid], check=False, capture_output=True)


def _verify_gpus_idle(gpus: tuple[int, ...] = (0, 1)) -> list[dict[str, int]]:
    status = []
    for gpu in gpus:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={gpu}",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        idx, used, total, util = (int(x.strip()) for x in out.split(","))
        if used > 512:
            raise RuntimeError(f"GPU {gpu} still uses {used} MiB after teardown!")
        status.append(
            {"gpu": idx, "memory_used_mib": used, "memory_total_mib": total, "util_pct": util}
        )
    return status


def _load_meta() -> dict[str, Any]:
    src = SNAPSHOT_META_SOURCE if SNAPSHOT_META_SOURCE.exists() else FALLBACK_META_SOURCE
    return Snapshot(src).meta


def _run_worker(args: argparse.Namespace) -> None:
    meta = _load_meta()
    check_gpu_exclusive(args.worker_gpu)
    print(
        f"[cal-hw-v2] worker starting {args.worker_tier} on GPU {args.worker_gpu} "
        f"(port {args.worker_port}, pid={os.getpid()})...",
        flush=True,
    )
    with ExitStack() as stack:
        live = stack.enter_context(
            local_executor(
                args.worker_tier,
                meta,
                {
                    "gpu": args.worker_gpu,
                    "port": args.worker_port,
                    "concurrency": args.concurrency,
                    "model_root": "/srv/models/t-tech",
                },
            )
        )
        result = _benchmark_one_tier(
            live.tier,
            live.port,
            tuple(live.encoder.ids),
            args.concurrency,
            args.repeats,
            args.long_repeats,
            args.val_repeats,
        )
    Path(args.worker_out).write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf-8")


def assemble_surface(
    df_raw: pd.DataFrame, choice_mults: dict[str, float]
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Build hardware-cost-surface-v2 payload, quadratic diagnostic fits, and per-cell audit."""
    noul = df_raw[df_raw["primitive"] == "noul"]
    grouped = noul.groupby(["tier", "length", "wave_size"])["per_call_sec"]

    tiers_payload: dict[str, Any] = {}
    quad_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    l_arr = np.asarray(L_GRID, dtype=np.float64)
    design = np.c_[np.ones_like(l_arr), l_arr / 1e3, (l_arr / 1e3) ** 2]

    for tier in TIERS:
        raw_mat = np.zeros((len(W_GRID), len(L_GRID)), dtype=np.float64)
        cell_meta: dict[tuple[int, int], tuple[int, list[float]]] = {}
        for wi, w in enumerate(W_GRID):
            for li, length in enumerate(L_GRID):
                w_eff = min(w, MAX_MEASURED_W_BY_L[length])
                vals = [float(x) for x in grouped.get_group((tier, length, w_eff)).tolist()]
                raw_mat[wi, li] = float(np.median(vals))
                cell_meta[wi, li] = (w_eff, vals)

        proj_mat = project_2d_monotone_log(raw_mat)
        grid_rows = [[round(float(v), 9) for v in row] for row in proj_mat]

        # Strict verification of BOTH monotonicity axes after rounding.
        arr_rounded = np.asarray(grid_rows, dtype=np.float64)
        if not np.all(np.diff(arr_rounded, axis=1) >= -1e-12):
            raise ValueError(f"{tier}: rounded grid violated non-decreasing in L")
        if not np.all(np.diff(arr_rounded, axis=0) <= 1e-12):
            raise ValueError(f"{tier}: rounded grid violated non-increasing in W")

        for wi, w in enumerate(W_GRID):
            mono_row = arr_rounded[wi]
            coeffs, _ = nnls(design, mono_row)
            pred_q = design @ coeffs
            rel_err = float(np.mean(np.abs(pred_q - mono_row) / np.maximum(mono_row, 1e-9)))
            quad_rows.append(
                {
                    "tier": tier,
                    "wave_size": w,
                    "a0_sec": float(coeffs[0]),
                    "a1_sec_per_ktok": float(coeffs[1]),
                    "a2_sec_per_ktok2": float(coeffs[2]),
                    "mean_abs_rel_err_vs_grid": rel_err,
                }
            )
            for li, length in enumerate(L_GRID):
                w_eff, vals = cell_meta[wi, li]
                med_ms = float(np.median(vals)) * 1e3
                q25, q75 = np.percentile(vals, [25, 75])
                surf_ms = float(arr_rounded[wi, li]) * 1e3
                audit_rows.append(
                    {
                        "tier": tier,
                        "length": length,
                        "wave": w,
                        "measured_wave": w_eff,
                        "n_repeats": len(vals),
                        "replicates_ms": json.dumps([round(v * 1e3, 4) for v in vals]),
                        "min_ms": min(vals) * 1e3,
                        "median_ms": med_ms,
                        "max_ms": max(vals) * 1e3,
                        "max_min_ratio": max(vals) / min(vals),
                        "iqr_pct": float((q75 - q25) / max(np.median(vals), 1e-12)),
                        "surface_ms": surf_ms,
                        "rel_projection_adj": (surf_ms - med_ms) / max(med_ms, 1e-12),
                    }
                )

        tiers_payload[tier] = {
            "lengths": list(L_GRID),
            "waves": list(W_GRID),
            "per_call_sec": grid_rows,
            "choice_multiplier": round(float(choice_mults[tier]), 6),
        }

    payload = {
        "schema": "hardware-cost-surface-v2",
        "context_limit": 32768,
        "default_wave_size": 32,
        "concurrency": 32,
        "projection": "dykstra_2d_log_isotonic_L_nondecreasing_W_nonincreasing",
        "tiers": tiers_payload,
    }
    return payload, pd.DataFrame(quad_rows), pd.DataFrame(audit_rows)


def _eval_validation(
    surf_v1: HardwareCostSurface, surf_v2: HardwareCostSurface, df_val: pd.DataFrame
) -> dict[str, Any]:
    med = (
        df_val.groupby(["tier", "length", "wave_size"], as_index=False)["per_call_sec"]
        .median()
        .rename(columns={"per_call_sec": "measured_sec"})
    )
    med["v1_sec"] = [
        surf_v1.call_cost(str(r.tier), "S0", int(r.length), wave_size=int(r.wave_size))
        for r in med.itertuples(index=False)
    ]
    med["v2_sec"] = [
        surf_v2.call_cost(str(r.tier), "S0", int(r.length), wave_size=int(r.wave_size))
        for r in med.itertuples(index=False)
    ]
    med["v1_abs_rel_err"] = (med["v1_sec"] - med["measured_sec"]).abs() / med["measured_sec"]
    med["v2_abs_rel_err"] = (med["v2_sec"] - med["measured_sec"]).abs() / med["measured_sec"]

    def _stats(sub: pd.DataFrame) -> dict[str, Any]:
        return {
            "n_points": len(sub),
            "v1_mape": round(float(sub["v1_abs_rel_err"].mean()), 5),
            "v2_mape": round(float(sub["v2_abs_rel_err"].mean()), 5),
            "v1_max_rel_err": round(float(sub["v1_abs_rel_err"].max()), 5),
            "v2_max_rel_err": round(float(sub["v2_abs_rel_err"].max()), 5),
            "v1_median_rel_err": round(float(sub["v1_abs_rel_err"].median()), 5),
            "v2_median_rel_err": round(float(sub["v2_abs_rel_err"].median()), 5),
        }

    return {
        "all_offgrid": _stats(med),
        "wave_32_only": _stats(med[med["wave_size"] == 32]),
        "short_le_640_w32": _stats(med[(med["wave_size"] == 32) & (med["length"] <= 640)]),
        "short_le_640_all_w": _stats(med[med["length"] <= 640]),
        "non_w32": _stats(med[med["wave_size"] != 32]),
    }


def _cross_check(out_dir: Path, df_val: pd.DataFrame) -> dict[str, Any]:
    surf_v2 = HardwareCostSurface.load(out_dir)
    v1_dir = Path("runs/calibration/hardware-cost-surface-v1")
    surf_v1 = HardwareCostSurface.load(v1_dir) if v1_dir.exists() else None

    report: dict[str, Any] = {}
    if surf_v1 is not None and not df_val.empty:
        report["offgrid_heldout_validation"] = _eval_validation(surf_v1, surf_v2, df_val)

    batches_csv = Path("runs/main1/length-cost/batches.csv")
    if batches_csv.exists():
        b = pd.read_csv(batches_csv)
        preds_v2 = [
            float(r.n)
            * surf_v2.call_cost(
                str(r.tier),
                str(r.kind),
                max(1, round(float(r.mean_length))),
                wave_size=min(64, max(1, int(r.n))),
            )
            for r in b.itertuples(index=False)
        ]
        b = b.assign(v2_pred=preds_v2)
        v2_rel = float(np.mean(np.abs(b["v2_pred"] - b["seconds"]) / b["seconds"]))
        long_sub = b[b["mean_length"] > 8000]
        entry: dict[str, Any] = {
            "n_batches": len(b),
            "v2_mean_abs_rel_error": round(v2_rel, 5),
            "v2_long_gt_8k_total_bias": round(
                float(long_sub["v2_pred"].sum() / long_sub["seconds"].sum() - 1.0), 5
            ),
        }
        if surf_v1 is not None:
            preds_v1 = [
                float(r.n)
                * surf_v1.call_cost(
                    str(r.tier),
                    str(r.kind),
                    max(1, round(float(r.mean_length))),
                    wave_size=min(64, max(1, int(r.n))),
                )
                for r in b.itertuples(index=False)
            ]
            b = b.assign(v1_pred=preds_v1)
            entry["v1_mean_abs_rel_error"] = round(
                float(np.mean(np.abs(b["v1_pred"] - b["seconds"]) / b["seconds"])), 5
            )
            entry["v1_long_gt_8k_total_bias"] = round(
                float(
                    b[b["mean_length"] > 8000]["v1_pred"].sum()
                    / long_sub["seconds"].sum()
                    - 1.0
                ),
                5,
            )
        report["main1_1416_batches"] = entry

    return report


def _run_coordinator(args: argparse.Namespace) -> None:
    meta = _load_meta()
    gpus = (0, 1)
    ports = (30031, 30032)
    tier_pairs = (("tdec_0p8b", "tdec_2b"), ("tdec_4b", "tdec_9b"))

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_worker_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    for g in gpus:
        check_gpu_exclusive(g)

    all_warmups: list[dict[str, Any]] = []
    all_records: list[dict[str, Any]] = []
    all_val: list[dict[str, Any]] = []
    choice_mults: dict[str, float] = {}
    choice_ratios: dict[str, list[float]] = {}
    t_total0 = time.perf_counter()

    try:
        for pair in tier_pairs:
            procs: list[tuple[str, Path, subprocess.Popen[str]]] = []
            for tier, gpu, port in zip(pair, gpus, ports, strict=True):
                worker_out = tmp_dir / f"{tier}.json"
                cmd = [
                    sys.executable,
                    "-m",
                    "experiments.calibration.calibrate_cost_surface_v2",
                    "--worker-tier",
                    tier,
                    "--worker-gpu",
                    str(gpu),
                    "--worker-port",
                    str(port),
                    "--worker-out",
                    str(worker_out),
                    "--concurrency",
                    str(args.concurrency),
                    "--repeats",
                    str(args.repeats),
                    "--long-repeats",
                    str(args.long_repeats),
                    "--val-repeats",
                    str(args.val_repeats),
                ]
                env = os.environ.copy()
                env.setdefault("PYTHONPATH", ".")
                proc = subprocess.Popen(cmd, text=True, env=env)
                procs.append((tier, worker_out, proc))

            failed: list[str] = []
            for tier, worker_out, proc in procs:
                rc = proc.wait()
                if rc != 0:
                    failed.append(f"{tier}(rc={rc})")
            if failed:
                raise RuntimeError(f"worker(s) failed: {', '.join(failed)}")

            for tier, worker_out, _ in procs:
                data = json.loads(worker_out.read_text(encoding="utf-8"))
                all_warmups.extend(data["warmups"])
                all_records.extend(data["records"])
                all_val.extend(data["validation"])
                choice_mults[tier] = float(data["choice_mult"])
                choice_ratios[tier] = [float(x) for x in data["choice_ratios"]]

            time.sleep(2.0)
            _verify_gpus_idle(gpus)
    finally:
        _cleanup_project_containers()
        gpu_post = _verify_gpus_idle(gpus)

    elapsed_total = time.perf_counter() - t_total0
    df_warm = pd.DataFrame(all_warmups)
    df_raw = pd.DataFrame(all_records)
    df_val = pd.DataFrame(all_val)
    surface_payload, df_quad, df_audit = assemble_surface(df_raw, choice_mults)

    surf_path = out_dir / "surface.json"
    raw_path = out_dir / "raw_measurements.csv"
    warm_path = out_dir / "warmup_measurements.csv"
    val_path = out_dir / "validation_measurements.csv"
    quad_path = out_dir / "quadratic_fits.csv"
    audit_path = out_dir / "grid_audit.csv"

    surf_path.write_text(json.dumps(surface_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    df_raw.to_csv(raw_path, index=False)
    df_warm.to_csv(warm_path, index=False)
    df_val.to_csv(val_path, index=False)
    df_quad.to_csv(quad_path, index=False)
    df_audit.to_csv(audit_path, index=False)

    # Clean up temporary per-worker JSONs after consolidated artifacts are written.
    for p in tmp_dir.glob("*.json"):
        p.unlink()
    tmp_dir.rmdir()

    artifact_paths = {
        "surface.json": surf_path,
        "raw_measurements.csv": raw_path,
        "warmup_measurements.csv": warm_path,
        "validation_measurements.csv": val_path,
        "quadratic_fits.csv": quad_path,
        "grid_audit.csv": audit_path,
    }
    artifacts = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in artifact_paths.items()
    }
    manifest = {
        "schema": "hardware-cost-surface-v2",
        "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit(),
        "seed": CALIBRATION_SEED,
        "protocol": {
            "per_cell_warmup_short_le_640": 2,
            "per_cell_warmup_gt_640": 1,
            "repeats_short_medium": args.repeats,
            "repeats_long": args.long_repeats,
            "val_repeats": args.val_repeats,
            "worker_isolation": "separate_os_process_per_gpu",
            "gpus": list(gpus),
            "projection": "dykstra_2d_log_isotonic_L_nondecreasing_W_nonincreasing",
            "choice_check_points": [list(p) for p in CHOICE_CHECK_POINTS],
            "choice_raw_ratios": choice_ratios,
        },
        "serving": meta["serving"],
        "checkpoints": meta["checkpoints"],
        "elapsed_wall_sec": round(elapsed_total, 2),
        "measured_grid_gpu_card_sec": round(float(df_raw["wave_seconds"].sum()), 2),
        "measured_warmup_gpu_card_sec": round(float(df_warm["wave_seconds"].sum()), 2),
        "measured_val_gpu_card_sec": round(float(df_val["wave_seconds"].sum()), 2),
        "measured_total_gpu_card_sec": round(
            float(
                df_raw["wave_seconds"].sum()
                + df_warm["wave_seconds"].sum()
                + df_val["wave_seconds"].sum()
            ),
            2,
        ),
        "gpu_post_teardown": gpu_post,
        "artifacts": artifacts,
    }
    manifest["version"] = hashlib.sha256(
        json.dumps(manifest["artifacts"], sort_keys=True).encode()
    ).hexdigest()
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    # Verify drop-in compatibility with HardwareCostSurface.load().
    loaded = HardwareCostSurface.load(out_dir)
    assert loaded.version == manifest["version"]

    check_report = _cross_check(out_dir, df_val)
    (out_dir / "cross_check.json").write_text(
        json.dumps(check_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        f"[cal-hw-v2] DONE in {elapsed_total:.1f}s wall "
        f"(total GPU={manifest['measured_total_gpu_card_sec']} card-s: "
        f"grid={manifest['measured_grid_gpu_card_sec']}, "
        f"warmup={manifest['measured_warmup_gpu_card_sec']}, "
        f"val={manifest['measured_val_gpu_card_sec']}). "
        f"max_min_ratio max={df_audit['max_min_ratio'].max():.3f}, "
        f"max |proj_adj|={df_audit['rel_projection_adj'].abs().max():.4f}. "
        f"GPUs released: {gpu_post}.",
        flush=True,
    )
    print("[cal-hw-v2] Cross-check:", json.dumps(check_report, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_V2_DIR)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--long-repeats", type=int, default=3)
    parser.add_argument("--val-repeats", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=32)
    # Internal worker flags
    parser.add_argument("--worker-tier", type=str, default=None)
    parser.add_argument("--worker-gpu", type=int, default=None)
    parser.add_argument("--worker-port", type=int, default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    args = parser.parse_args()

    if args.worker_tier is not None:
        _run_worker(args)
    else:
        _run_coordinator(args)


if __name__ == "__main__":
    main()
