"""Offline query-independent A800 hardware (tier, primitive, L, W) cost surface calibration.

Measures per-request GPU wall-clock card-seconds across all four local Decision Model tiers
(`T-Decision-1-{0.8B,2B,4B,9B}`), prompt token lengths `L in [96, 28672]`, and wave batch
sizes `W in {1, 4, 8, 16, 32, 64}` under the exact frozen SGLang v0.5.22 contract
(`cached_tokens == 0`, `concurrency = 32`, `max_prefill_tokens = 49152`).

Zero evaluation task prompts, candidate distributions, or labels are accessed.
Exclusively uses GPU 0 and GPU 1, tears down all containers in `finally`, and verifies
complete GPU memory release via `nvidia-smi`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from system.contracts import ActionSpec
from system.hardware_cost import DEFAULT_SURFACE_DIR, HardwareCostSurface
from system.layer2.acquisition.live import check_gpu_exclusive, local_executor
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.measured import EncodedRequest, LocalDM

from .provenance import git_commit

SNAPSHOT_META_SOURCE = Path("runs/acquisition/external-natural-v1")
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
    (320, 1),
    (320, 32),
    (1280, 32),
    (5120, 16),
)
CALIBRATION_SEED = 20261216


def _pava_nondecreasing(values: list[float] | np.ndarray) -> list[float]:
    """Pool-Adjacent-Violators monotone non-decreasing projection."""
    blocks: list[list[float]] = [[float(v), 1.0] for v in values]  # [sum, weight]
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
        out.extend([max(1e-9, s / w)] * int(round(w)))
    return out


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
        key = f"bench|{tier}|{kind}|L{length}|W{wave_size}|{tag}|{idx}"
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
) -> float:
    dm = LocalDM(requests, {tier: port}, concurrency=concurrency)
    t0 = time.perf_counter()
    obs = dm.execute(actions)
    elapsed = time.perf_counter() - t0
    if len(obs) != len(actions) or any(o.invalid or o.overflow for o in obs):
        errors = [o.error for o in obs if o.invalid or o.overflow]
        raise RuntimeError(f"benchmark wave failed on {tier}: {errors[:3]}")
    return float(elapsed)


def _benchmark_one_tier(
    tier: str,
    port: int,
    label_ids: tuple[int, ...],
    concurrency: int,
    repeats: int,
) -> tuple[list[dict[str, Any]], float]:
    seed_offset = ["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"].index(tier)
    rng = np.random.default_rng(CALIBRATION_SEED + 97 * seed_offset)

    # 1. Warmup across short, medium, and long prefill kernels (unbilled / excluded from table)
    for w_warm, l_warm in ((1, 160), (8, 1280), (32, 1280), (4, 10240), (1, 28672)):
        acts, reqs = _make_wave_batch(rng, tier, "S0", l_warm, w_warm, label_ids, "warmup")
        _measure_wave(tier, port, concurrency, acts, reqs)

    records: list[dict[str, Any]] = []
    t_start = time.perf_counter()

    # 2. Primary 2D (L, W) grid for 2-label `noul` (S0/S1)
    for length in L_GRID:
        w_cap = MAX_MEASURED_W_BY_L[length]
        for w in W_GRID:
            if w > w_cap:
                continue
            n_rep = repeats if (length <= 5120 or w <= 4) else 1
            samples_sec: list[float] = []
            for rep in range(n_rep):
                acts, reqs = _make_wave_batch(
                    rng, tier, "S0", length, w, label_ids, f"noul_r{rep}"
                )
                sec = _measure_wave(tier, port, concurrency, acts, reqs)
                samples_sec.append(sec)
                records.append(
                    {
                        "tier": tier,
                        "primitive": "noul",
                        "length": length,
                        "wave_size": w,
                        "repeat": rep,
                        "wave_seconds": sec,
                        "per_call_sec": sec / w,
                        "rate_s_per_mtok": 1e6 * sec / (w * length),
                    }
                )

    # 3. Choice (10-label S2 k=8) parity check against matched noul points
    ratios: list[float] = []
    for length, w in CHOICE_CHECK_POINTS:
        c_secs = []
        n_secs = []
        for rep in range(repeats):
            acts_n, reqs_n = _make_wave_batch(
                rng, tier, "S0", length, w, label_ids, f"parity_n_r{rep}"
            )
            acts_c, reqs_c = _make_wave_batch(
                rng, tier, "S2", length, w, label_ids, f"parity_c_r{rep}"
            )
            n_secs.append(_measure_wave(tier, port, concurrency, acts_n, reqs_n))
            c_secs.append(_measure_wave(tier, port, concurrency, acts_c, reqs_c))
            records.append(
                {
                    "tier": tier,
                    "primitive": "choice10",
                    "length": length,
                    "wave_size": w,
                    "repeat": rep,
                    "wave_seconds": c_secs[-1],
                    "per_call_sec": c_secs[-1] / w,
                    "rate_s_per_mtok": 1e6 * c_secs[-1] / (w * length),
                }
            )
        ratios.append(float(np.median(c_secs) / max(np.median(n_secs), 1e-9)))

    choice_mult = float(np.clip(np.median(ratios), 0.95, 1.10))
    # Snap within 1% noise band to 1.0 so identical prefill work isn't perturbed by timer jitter
    if abs(choice_mult - 1.0) <= 0.015:
        choice_mult = 1.0
    print(
        f"[cal-hw] finished {tier} in {time.perf_counter() - t_start:.1f}s "
        f"(raw choice_ratio median={np.median(ratios):.4f} -> mult={choice_mult:.4f})",
        flush=True,
    )
    return records, choice_mult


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


def _assemble_surface(
    df_raw: pd.DataFrame, choice_mults: dict[str, float]
) -> tuple[dict[str, Any], pd.DataFrame]:
    noul = df_raw[df_raw["primitive"] == "noul"]
    med = (
        noul.groupby(["tier", "length", "wave_size"], as_index=False)["per_call_sec"]
        .median()
    )
    tiers_payload: dict[str, Any] = {}
    quad_rows: list[dict[str, Any]] = []
    l_arr = np.asarray(L_GRID, dtype=np.float64)
    design = np.c_[np.ones_like(l_arr), l_arr / 1e3, (l_arr / 1e3) ** 2]

    for tier in ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"):
        sub = med[med["tier"] == tier]
        lookup = {
            (int(r.length), int(r.wave_size)): float(r.per_call_sec)
            for r in sub.itertuples(index=False)
        }
        grid_rows: list[list[float]] = []
        for w in W_GRID:
            raw_row: list[float] = []
            for length in L_GRID:
                w_eff = min(w, MAX_MEASURED_W_BY_L[length])
                raw_row.append(lookup[length, w_eff])
            mono_row = _pava_nondecreasing(raw_row)
            grid_rows.append([round(v, 9) for v in mono_row])

            # Fit diagnostic NNLS quadratic c(L) = a0 + a1*(L/1k) + a2*(L/1k)^2
            coeffs, _ = nnls(design, np.asarray(mono_row, dtype=np.float64))
            pred_q = design @ coeffs
            rel_err = np.mean(np.abs(pred_q - mono_row) / np.maximum(mono_row, 1e-9))
            quad_rows.append(
                {
                    "tier": tier,
                    "wave_size": w,
                    "a0_sec": float(coeffs[0]),
                    "a1_sec_per_ktok": float(coeffs[1]),
                    "a2_sec_per_ktok2": float(coeffs[2]),
                    "mean_abs_rel_err_vs_grid": float(rel_err),
                }
            )

        tiers_payload[tier] = {
            "lengths": list(L_GRID),
            "waves": list(W_GRID),
            "per_call_sec": grid_rows,
            "choice_multiplier": round(float(choice_mults[tier]), 6),
        }

    payload = {
        "schema": "hardware-cost-surface-v1",
        "context_limit": 32768,
        "default_wave_size": 32,
        "concurrency": 32,
        "tiers": tiers_payload,
    }
    return payload, pd.DataFrame(quad_rows)


def _cross_check(out_dir: Path) -> dict[str, Any]:
    surf = HardwareCostSurface.load(out_dir)
    report: dict[str, Any] = {}
    batches_csv = Path("runs/main1/length-cost/batches.csv")
    if batches_csv.exists():
        b = pd.read_csv(batches_csv)
        # Acquisition engine used batch_size=128 with concurrency=32 -> wave_size>=64 steady state
        preds = [
            float(r.n)
            * surf.call_cost(
                str(r.tier),
                str(r.kind),
                max(1, int(round(float(r.mean_length)))),
                wave_size=min(64, max(1, int(r.n))),
            )
            for r in b.itertuples(index=False)
        ]
        b = b.assign(hw_pred=preds)
        e16_rel = float(np.mean(np.abs(b["predicted"] - b["seconds"]) / b["seconds"]))
        hw_rel = float(np.mean(np.abs(b["hw_pred"] - b["seconds"]) / b["seconds"]))
        long_sub = b[b["mean_length"] > 8000]
        report["acquisition_1416_batches"] = {
            "e16_linear_mean_abs_rel_error": round(e16_rel, 4),
            "hw_surface_mean_abs_rel_error": round(hw_rel, 4),
            "long_gt_8k_e16_total_bias": round(
                float(long_sub["predicted"].sum() / long_sub["seconds"].sum() - 1.0), 4
            ),
            "long_gt_8k_hw_total_bias": round(
                float(long_sub["hw_pred"].sum() / long_sub["seconds"].sum() - 1.0), 4
            ),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SURFACE_DIR)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--concurrency", type=int, default=32)
    args = parser.parse_args()

    snap = Snapshot(SNAPSHOT_META_SOURCE)
    gpus = (0, 1)
    ports = (30031, 30032)
    tier_pairs = (("tdec_0p8b", "tdec_2b"), ("tdec_4b", "tdec_9b"))

    for g in gpus:
        check_gpu_exclusive(g)

    all_records: list[dict[str, Any]] = []
    choice_mults: dict[str, float] = {}
    t_total0 = time.perf_counter()

    try:
        for pair in tier_pairs:
            with ExitStack() as stack:
                lives = []
                for tier, gpu, port in zip(pair, gpus, ports, strict=True):
                    print(
                        f"[cal-hw] starting {tier} on GPU {gpu} (port {port})...",
                        flush=True,
                    )
                    live = stack.enter_context(
                        local_executor(
                            tier,
                            snap.meta,
                            {
                                "gpu": gpu,
                                "port": port,
                                "concurrency": args.concurrency,
                                "model_root": "/srv/models/t-tech",
                            },
                        )
                    )
                    lives.append(live)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futs = [
                        pool.submit(
                            _benchmark_one_tier,
                            lv.tier,
                            lv.port,
                            tuple(lv.encoder.ids),
                            args.concurrency,
                            args.repeats,
                        )
                        for lv in lives
                    ]
                    for lv, fut in zip(lives, futs, strict=True):
                        recs, c_mult = fut.result()
                        all_records.extend(recs)
                        choice_mults[lv.tier] = c_mult
            time.sleep(2.0)
            _verify_gpus_idle(gpus)
    finally:
        _cleanup_project_containers()
        gpu_post = _verify_gpus_idle(gpus)

    elapsed_total = time.perf_counter() - t_total0
    df_raw = pd.DataFrame(all_records)
    surface_payload, df_quad = _assemble_surface(df_raw, choice_mults)

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    surf_path = out_dir / "surface.json"
    raw_path = out_dir / "raw_measurements.csv"
    quad_path = out_dir / "quadratic_fits.csv"

    surf_path.write_text(json.dumps(surface_payload, indent=2, sort_keys=True) + "\n")
    df_raw.to_csv(raw_path, index=False)
    df_quad.to_csv(quad_path, index=False)

    manifest = {
        "schema": "hardware-cost-surface-v1",
        "git_commit": git_commit(),
        "seed": CALIBRATION_SEED,
        "serving": snap.meta["serving"],
        "checkpoints": snap.meta["checkpoints"],
        "elapsed_wall_sec": round(elapsed_total, 2),
        "measured_gpu_card_sec": round(float(df_raw["wave_seconds"].sum()), 2),
        "gpu_post_teardown": gpu_post,
        "artifacts": {
            "surface.json": hashlib.sha256(surf_path.read_bytes()).hexdigest(),
            "raw_measurements.csv": hashlib.sha256(raw_path.read_bytes()).hexdigest(),
            "quadratic_fits.csv": hashlib.sha256(quad_path.read_bytes()).hexdigest(),
        },
    }
    manifest["version"] = hashlib.sha256(
        json.dumps(manifest["artifacts"], sort_keys=True).encode()
    ).hexdigest()
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    check_report = _cross_check(out_dir)
    (out_dir / "cross_check.json").write_text(
        json.dumps(check_report, indent=2, sort_keys=True) + "\n"
    )
    print(
        f"[cal-hw] DONE in {elapsed_total:.1f}s wall ({manifest['measured_gpu_card_sec']} card-s). "
        f"GPUs released: {gpu_post}. Cross-check: {check_report}",
        flush=True,
    )


if __name__ == "__main__":
    main()
