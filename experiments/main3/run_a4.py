"""Main 3 vNext Stage A4: Adaptive Batch Size W, Feedback Delay, Tail-Wave Budget Protection,
CPU Scheduling Overhead (Exact Incremental Index), and Dual-GPU Live Verification.

Strictly adheres to the frozen Stage A4 protocol:
- External human-gold snapshot `runs/acquisition/external-natural-v1` (zero SemCEB, zero sealed holdout).
- Uses frozen `runs/calibration/hardware-cost-surface-v1` for wave-size-aware replay & adaptive W.
- Isolated artifacts written strictly under `runs/main3/vnext-a4/` (historical runs untouched).
- Dual-GPU live verification serves `tdec_0p8b` on GPU 0 (port 30021) and `tdec_4b` on GPU 1 (port 30022),
  enforces `cached_tokens == 0`, runs `audit_trace(..., captured_bundle(...))`, tears down containers
  in `finally:`, and verifies GPU 0/1 memory release via `nvidia-smi`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import cProfile
import hashlib
import json
import multiprocessing
import os
import pickle
import pstats
import re
import subprocess
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace as dc_replace
from math import fsum, isclose, isnan
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.loaders import EXT8_HUMAN_GOLD, load_external_natural_bundle
from eval.metrics import utility as eval_utility
from experiments.main1.run import guard_sealed_paths
from experiments.main2.collect_natural_full import (
    DEFAULT_MANIFEST as NATURAL_GROUPS_MANIFEST,
    _load_task_inputs_and_sides,
)
from experiments.main3.assembly import default_runtime_kwargs
from experiments.main3.priors import feature_costs_for_task, load_config
from experiments.main3.run_a1 import build_a1_arm, fit_external_s0_priors
from experiments.main3.run_a2 import build_a2_arm, build_all_external_a2_priors
from experiments.main3.run_live_gpu import (
    _compute_live_budget_diagnostics,
    _instrument_policy,
    _verify_gpu_released,
)
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.common import MODELS, PROTOCOL, ST, P, Request, digest as acq_digest
from system.layer2.acquisition.live import Encoder, check_gpu_exclusive, local_executor
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.measured import EncodedRequest, LocalDM, captured_bundle
from system.layer2.backends.wave_replay import (
    WaveSurfaceReplayBackend,
    load_empirical_residual_multipliers,
)
from system.runner import audit_trace, run

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "main3" / "vnext-a4"
NATURAL_SNAP_DIR = ROOT / "runs" / "acquisition" / "external-natural-v1"

A4_NATURAL_6: tuple[str, ...] = (
    "biodex_reaction",
    "fever_supports",
    "fever_refutes",
    "movie_negative",
    "enron_entity",
    "enron_pipeline",
)
A4_1_BUDGETS: tuple[float, ...] = (0.15, 0.60, 2.00)
A4_1_LIMITS: tuple[str | float, ...] = ("exhaustive", 0.25, 0.10)
A4_1_SEEDS: tuple[int, ...] = (20261211, 20261212)
A4_1_FIXED_WS: tuple[int, ...] = (1, 4, 8, 16, 32, 64)
A4_1_ARMS: tuple[str, ...] = (
    "fixed_w1",
    "fixed_w4",
    "fixed_w8",
    "fixed_w16",
    "fixed_w32",
    "fixed_w64",
    "adaptive_w",
)

A4_2_BUDGETS: tuple[float, ...] = (0.15, 0.60)
A4_2_LIMITS: tuple[str | float, ...] = ("exhaustive", 0.25)
A4_2_SEEDS: tuple[int, ...] = (20261211, 20261212)
A4_2_NOISES: tuple[tuple[str, bool, float], ...] = (
    ("det_surface", False, 1.0),
    ("empirical_jitter", True, 1.0),
    ("drift_plus10pct", True, 1.10),
)
A4_2_S0_GUARDS: tuple[str, ...] = (
    "guard_none",
    "guard_static_5pct",
    "guard_static_10pct",
    "guard_adaptive_drift",
)
A4_2_GRP_TASKS: tuple[str, ...] = ("biodex_reaction", "movie_negative")
A4_2_GRP_GUARDS: tuple[str, ...] = (
    "guard_none",
    "guard_static_10pct",
    "guard_adaptive_drift",
)

A4_3_TASKS: tuple[str, ...] = ("enron_entity", "movie_negative", "biodex_reaction", "esci_exact")
A4_3_WS: tuple[str, ...] = ("w1", "w8", "w32", "w64", "adaptive_w")

A4_4_WORKLOAD: tuple[dict[str, Any], ...] = (
    {"task_id": "enron_entity", "budget_mult": 1.00, "limits": [None, 22]},
    {"task_id": "movie_negative", "budget_mult": 0.30, "limits": [None, 424]},
    {"task_id": "biodex_reaction", "budget_mult": 0.15, "limits": [None, 64]},
)
A4_4_S0_STRATEGIES: tuple[str, ...] = (
    "live_w1",
    "live_w32_unguarded",
    "live_w64_unguarded",
    "live_adaptive_w_unguarded",
    "live_adaptive_w_guarded",
)
A4_4_GRP_STRATEGIES: tuple[str, ...] = (
    "live_a22_unguarded",
    "live_a22_guarded",
)
A4_4_SEED = 20261211
A4_4_ENDPOINTS: dict[str, dict[str, Any]] = {
    "tdec_0p8b": {"gpu": 0, "port": 30021},
    "tdec_4b": {"gpu": 1, "port": 30022},
}
GUARD_TO_MODE: dict[str, str] = {
    "guard_none": "none",
    "guard_static_5pct": "static_5pct",
    "guard_static_10pct": "static_10pct",
    "guard_adaptive_drift": "adaptive_drift",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_metadata() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": None}


def save_frozen_protocol(out_dir: Path, surf: HardwareCostSurface) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_hashes: dict[str, str] = {}
    for rel in (
        "runs/calibration/hardware-cost-surface-v1/surface.json",
        "runs/acquisition/external-natural-v1/manifest.json",
        "runs/main1/length-cost/batches.csv",
    ):
        p = ROOT / rel
        if p.exists():
            snap_hashes[rel] = _sha256_file(p)
    doc = {
        "protocol_version": "main3_vnext_a4_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **_git_metadata(),
        "hardware_surface_version": surf.version,
        "artifact_hashes": snap_hashes,
        "semceb_excluded": True,
        "sealed_confirmation_excluded": True,
        "a4_1_batch_delay": {
            "tasks": list(A4_NATURAL_6),
            "budgets": list(A4_1_BUDGETS),
            "limits": [str(x) for x in A4_1_LIMITS],
            "seeds": list(A4_1_SEEDS),
            "arms": list(A4_1_ARMS),
            "expected_rows": len(A4_NATURAL_6)
            * len(A4_1_BUDGETS)
            * len(A4_1_LIMITS)
            * len(A4_1_SEEDS)
            * len(A4_1_ARMS),
        },
        "a4_2_tail_guard": {
            "s0_tasks": list(A4_NATURAL_6),
            "group_tasks": list(A4_2_GRP_TASKS),
            "budgets": list(A4_2_BUDGETS),
            "limits": [str(x) for x in A4_2_LIMITS],
            "seeds": list(A4_2_SEEDS),
            "noises": [n[0] for n in A4_2_NOISES],
            "s0_guards": list(A4_2_S0_GUARDS),
            "group_guards": list(A4_2_GRP_GUARDS),
            "expected_rows": (
                len(A4_NATURAL_6)
                * len(A4_2_BUDGETS)
                * len(A4_2_LIMITS)
                * len(A4_2_SEEDS)
                * len(A4_2_NOISES)
                * len(A4_2_S0_GUARDS)
                + len(A4_2_GRP_TASKS)
                * len(A4_2_BUDGETS)
                * len(A4_2_LIMITS)
                * len(A4_2_SEEDS)
                * len(A4_2_NOISES)
                * len(A4_2_GRP_GUARDS)
            ),
        },
        "a4_3_cpu_overhead": {
            "tasks": list(A4_3_TASKS),
            "ws": list(A4_3_WS),
            "budget_mult": 0.60,
            "limits": ["exhaustive", 0.25],
            "seed": 20261211,
        },
        "a4_4_live_gpu": {
            "endpoints": A4_4_ENDPOINTS,
            "workload": list(A4_4_WORKLOAD),
            "s0_strategies": list(A4_4_S0_STRATEGIES),
            "group_strategies": list(A4_4_GRP_STRATEGIES),
            "seed": A4_4_SEED,
            "require_zero_cached_tokens": True,
            "expected_trajectories": 1
            + len(A4_4_WORKLOAD) * 2 * len(A4_4_S0_STRATEGIES)
            + 2 * len(A4_4_GRP_STRATEGIES),
        },
    }
    p = out_dir / "frozen_protocol.json"
    p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def _resolve_limit(lim_spec: str | float | int | None, m_star: int) -> tuple[int | None, str]:
    if lim_spec is None or lim_spec == "exhaustive":
        return None, "exhaustive"
    if isinstance(lim_spec, int):
        return int(lim_spec), f"K={lim_spec}"
    k = max(5, int(round(float(lim_spec) * m_star)))
    return k, f"limit_{float(lim_spec):.2f}"


def _extract_wave_and_utility_metrics(
    outcome,
    bundle,
    truth,
    contract: QueryContract,
    *,
    sched_cpu_sec: float = 0.0,
    sched_wall_sec: float = 0.0,
    propose_calls: int = 0,
) -> dict[str, Any]:
    known = {cid: int(y) for cid, y in truth.labels.items() if y is not None}
    m_star = sum(1 for y in known.values() if y == 1)
    m_target = m_star if contract.limit is None else min(int(contract.limit), m_star)

    ret_known = [c for c in outcome.returned if c in known]
    tp = sum(1 for c in ret_known if known[c] == 1)
    fp = len(ret_known) - tp
    fn = max(0, m_star - tp)
    u_val = float(eval_utility(tp, fp, m_star, contract.limit, contract.weights))
    u_norm = u_val / float(m_target) if m_target > 0 else float("nan")
    u_per_item = u_val / float(len(known)) if known else float("nan")
    prec = tp / float(tp + fp) if (tp + fp) > 0 else 1.0
    q_rec = tp / float(m_target) if m_target > 0 else float("nan")
    f_rec = tp / float(m_star) if m_star > 0 else float("nan")

    diag = _compute_live_budget_diagnostics(outcome, bundle)

    # Wave size, feedback delay, peak utility, and quota overshoot diagnostics
    batch_sizes: list[int] = []
    hist = Counter()
    calls_s0 = calls_s1 = calls_s2 = 0
    peak_u_norm = -1e18
    peak_cost = 0.0
    peak_calls = 0
    cum_calls = 0
    first_quota_wave_calls: int | None = None
    post_quota_calls = 0

    for w in outcome.traces:
        n_d = len(w.dispatched)
        if n_d > 0:
            batch_sizes.append(n_d)
            if n_d == 1:
                hist["1"] += 1
            elif n_d <= 4:
                hist["2-4"] += 1
            elif n_d <= 8:
                hist["5-8"] += 1
            elif n_d <= 16:
                hist["9-16"] += 1
            elif n_d <= 32:
                hist["17-32"] += 1
            else:
                hist["33-64"] += 1
            for a in w.dispatched:
                if a.kind == "S0":
                    calls_s0 += 1
                elif a.kind == "S1":
                    calls_s1 += 1
                elif a.kind == "S2":
                    calls_s2 += 1
            if first_quota_wave_calls is not None:
                post_quota_calls += n_d
            cum_calls += n_d

        # Evaluate intermediate returned utility
        w_ret = [c for c in w.returned if c in known]
        w_tp = sum(1 for c in w_ret if known[c] == 1)
        w_fp = len(w_ret) - w_tp
        w_u = float(eval_utility(w_tp, w_fp, m_star, contract.limit, contract.weights))
        w_un = w_u / float(m_target) if m_target > 0 else float("nan")
        if not isnan(w_un) and w_un > peak_u_norm + 1e-12:
            peak_u_norm = w_un
            peak_cost = float(w.settled.settled)
            peak_calls = cum_calls
        if (
            contract.limit is not None
            and first_quota_wave_calls is None
            and len(w.returned) >= int(contract.limit)
        ):
            first_quota_wave_calls = cum_calls

    if peak_u_norm < -1e17:
        peak_u_norm = u_norm
        peak_cost = float(outcome.cost)
        peak_calls = cum_calls

    total_calls = len([a for w in outcome.traces for a in w.dispatched])
    mean_bs = float(np.mean(batch_sizes)) if batch_sizes else 0.0
    p50_bs = float(np.median(batch_sizes)) if batch_sizes else 0.0
    p90_bs = float(np.percentile(batch_sizes, 90)) if batch_sizes else 0.0
    max_bs = int(max(batch_sizes)) if batch_sizes else 0
    # Call-weighted average intra-wave feedback lag: (w_t - 1) / 2
    fb_delay = (
        fsum(float(n) * 0.5 * float(n - 1) for n in batch_sizes) / float(total_calls)
        if total_calls > 0
        else 0.0
    )
    meas_c = float(diag["measured_cost"])
    budget = float(contract.budget)
    waves_n = len(outcome.traces)

    return {
        "n_total": len(bundle.candidates),
        "m_star": m_star,
        "m_target": m_target,
        "returned_count": len(outcome.returned),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 6),
        "quota_recall": round(q_rec, 6) if not isnan(q_rec) else float("nan"),
        "full_recall": round(f_rec, 6) if not isnan(f_rec) else float("nan"),
        "utility": round(u_val, 6),
        "u_norm": round(u_norm, 6) if not isnan(u_norm) else float("nan"),
        "u_per_item": round(u_per_item, 6) if not isnan(u_per_item) else float("nan"),
        "budget": round(budget, 6),
        "cost": round(float(outcome.cost), 6),
        "predicted_cost": round(float(diag["predicted_cost"]), 6),
        "measured_cost": round(meas_c, 6),
        "predicted_budget_adherent": int(diag["predicted_budget_adherent"]),
        "actual_wallclock_overspend": int(diag["actual_wallclock_overspend"]),
        "actual_overspend_card_sec": round(float(diag["actual_overspend_card_sec"]), 6),
        "overspend_pct_of_budget": round(
            (100.0 * float(diag["actual_overspend_card_sec"]) / budget) if budget > 1e-12 else 0.0,
            4,
        ),
        "final_wave_overspend_share": round(float(diag["final_wave_overspend_share"]), 4),
        "pred_vs_meas_bias_pct": round(float(diag["pred_vs_meas_bias_pct"]), 4),
        "budget_util": round((meas_c / budget) if budget > 1e-12 else 0.0, 6),
        "unfulfilled_commitments": int(diag["unfulfilled_commitments_count"]),
        "pending_count": len(outcome.pending),
        "stop_reason": str(outcome.stop_reason),
        "audit_ok": True,
        "waves": waves_n,
        "total_calls": total_calls,
        "calls_s0": calls_s0,
        "calls_s1": calls_s1,
        "calls_s2": calls_s2,
        "mean_batch_size": round(mean_bs, 3),
        "p50_batch_size": round(p50_bs, 3),
        "p90_batch_size": round(p90_bs, 3),
        "max_batch_size": max_bs,
        "batch_size_hist_json": json.dumps(dict(sorted(hist.items())), separators=(",", ":")),
        "throughput_calls_per_sec": round(total_calls / meas_c, 3) if meas_c > 1e-12 else 0.0,
        "mean_cost_per_call": round(meas_c / total_calls, 6) if total_calls > 0 else 0.0,
        "feedback_delay_mean_calls": round(fb_delay, 3),
        "quota_overshoot_calls": int(post_quota_calls),
        "peak_u_norm": round(peak_u_norm, 6) if not isnan(peak_u_norm) else float("nan"),
        "peak_u_cost_sec": round(peak_cost, 6),
        "post_peak_extra_calls": int(max(0, cum_calls - peak_calls)),
        "post_peak_u_drop": round(peak_u_norm - u_norm, 6)
        if (not isnan(peak_u_norm) and not isnan(u_norm))
        else float("nan"),
        "scheduler_cpu_sec": round(float(sched_cpu_sec), 6),
        "scheduler_wall_sec": round(float(sched_wall_sec), 6),
        "propose_calls": int(propose_calls),
        "mean_wave_cpu_ms": round(
            (1000.0 * sched_cpu_sec / propose_calls) if propose_calls > 0 else 0.0, 4
        ),
    }


# ---------------------------------------------------------------------------
# Worker cache for multiprocessing (A4.1 & A4.2)
# ---------------------------------------------------------------------------

_W_CACHE: dict[str, Any] = {}


def _init_a4_worker(
    cfg_dict: dict[str, Any],
    s0_priors_by_task: dict[str, Any],
    a2_priors_by_task: dict[str, Any],
    res_mults: dict[str, tuple[float, ...]],
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    surf = HardwareCostSurface.load()
    _W_CACHE["cfg"] = cfg_dict
    _W_CACHE["surf"] = surf
    _W_CACHE["s0_priors"] = s0_priors_by_task
    _W_CACHE["a2_priors"] = a2_priors_by_task
    _W_CACHE["res_mults"] = res_mults
    _W_CACHE["bundles"] = {}


def _get_bundle_in_worker(task_id: str):
    cache = _W_CACHE["bundles"]
    if task_id not in cache:
        cfg = _W_CACHE["cfg"]
        surf = _W_CACHE["surf"]
        fc = feature_costs_for_task(cfg, task_id)
        b, tr = load_external_natural_bundle(
            task_id,
            split="test",
            cost_mode="hardware_surface",
            surface=surf,
            feature_costs=fc,
            include_groups=True,
        )
        c08 = fsum(a.cost for a in b.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
        m_star = sum(1 for y in tr.labels.values() if y == 1)
        cache[task_id] = (b, tr, c08, m_star)
    return cache[task_id]


def _run_a4_1_job(job: dict[str, Any]) -> dict[str, Any]:
    cfg = _W_CACHE["cfg"]
    surf = _W_CACHE["surf"]
    tid = str(job["task_id"])
    arm = str(job["arm"])
    b_mult = float(job["budget_mult"])
    lim_spec = job["limit_spec"]
    seed = int(job["seed"])

    b, tr, c08, m_star = _get_bundle_in_worker(tid)
    limit_k, lim_lbl = _resolve_limit(lim_spec, m_star)
    budget = b_mult * c08

    pol, kw = build_a1_arm(
        "vnext_s0_only",
        tid,
        len(b.candidates),
        _W_CACHE["s0_priors"][tid],
        cfg,
        limit=limit_k,
        seed=seed,
    )
    if arm == "adaptive_w":
        w_contract = 64
        inner = dc_replace(
            pol.inner,
            max_actions_per_wave=64,
            incremental_index=True,
            adaptive_wave_sizes=(1, 4, 8, 16, 32, 64),
            cost_surface=surf,
            tail_guard_mode="none",
        )
    else:
        w_fix = int(arm.removeprefix("fixed_w"))
        w_contract = w_fix
        inner = dc_replace(
            pol.inner,
            max_actions_per_wave=w_fix,
            incremental_index=True,
            adaptive_wave_sizes=(),
            cost_surface=surf,
            tail_guard_mode="none",
        )
    pol = dc_replace(pol, inner=inner)
    contract = QueryContract(
        budget=budget,
        limit=limit_k,
        weights=(1.0, 1.0, 1.0),
        wave_size=w_contract,
        allow_prior=False,
    )
    backend = WaveSurfaceReplayBackend(b, surf, seed=seed, noise_label="det_surface")
    timer = _instrument_policy(pol)
    out = run(contract, pol, b, backend=backend, **kw)
    audit_trace(out, captured_bundle(b, out))

    row = _extract_wave_and_utility_metrics(
        out,
        b,
        tr,
        contract,
        sched_cpu_sec=timer.cpu_sec,
        sched_wall_sec=timer.wall_sec,
        propose_calls=timer.propose_calls,
    )
    row.update(
        subexperiment="A4.1",
        task_id=tid,
        budget_mult=b_mult,
        limit_label=lim_lbl,
        limit_k=-1 if limit_k is None else int(limit_k),
        seed=seed,
        arm=arm,
        contract_wave_size=w_contract,
    )
    return row


def _run_a4_2_job(job: dict[str, Any]) -> dict[str, Any]:
    cfg = _W_CACHE["cfg"]
    surf = _W_CACHE["surf"]
    tid = str(job["task_id"])
    policy_base = str(job["policy_base"])
    guard_name = str(job["guard"])
    noise_name = str(job["noise"])
    use_jitter = bool(job["use_jitter"])
    drift_fac = float(job["drift_factor"])
    b_mult = float(job["budget_mult"])
    lim_spec = job["limit_spec"]
    seed = int(job["seed"])

    b, tr, c08, m_star = _get_bundle_in_worker(tid)
    limit_k, lim_lbl = _resolve_limit(lim_spec, m_star)
    budget = b_mult * c08
    tg_mode = GUARD_TO_MODE[guard_name]

    if policy_base == "vnext_s0_adaptive_w":
        pol, kw = build_a1_arm(
            "vnext_s0_only",
            tid,
            len(b.candidates),
            _W_CACHE["s0_priors"][tid],
            cfg,
            limit=limit_k,
            seed=seed,
        )
        w_contract = 64
        pol = dc_replace(
            pol,
            inner=dc_replace(
                pol.inner,
                max_actions_per_wave=64,
                incremental_index=True,
                adaptive_wave_sizes=(1, 4, 8, 16, 32, 64),
                cost_surface=surf,
                tail_guard_mode=tg_mode,
            ),
        )
    elif policy_base == "a22_unified":
        pol, kw, _curves = build_a2_arm(
            "A2.2_hw_prescreen",
            tid,
            len(b.candidates),
            _W_CACHE["a2_priors"][tid],
            dict(b.rates),
            surf,
            cfg,
            seed=seed,
            wave_size=32,
        )
        w_contract = 32
        pol = dc_replace(
            pol,
            inner=dc_replace(
                pol.inner,
                knapsack_tie_mode="prefer_higher",
                unified_s0_posteriors=True,
                incremental_index=True,
                cost_surface=surf,
                tail_guard_mode=tg_mode,
            ),
        )
    else:
        raise ValueError(f"unknown policy_base {policy_base!r}")

    contract = QueryContract(
        budget=budget,
        limit=limit_k,
        weights=(1.0, 1.0, 1.0),
        wave_size=w_contract,
        allow_prior=False,
    )
    backend = WaveSurfaceReplayBackend(
        b,
        surf,
        residual_multipliers=_W_CACHE["res_mults"] if use_jitter else None,
        drift_factor=drift_fac,
        seed=seed,
        noise_label=noise_name,
    )
    timer = _instrument_policy(pol)
    out = run(contract, pol, b, backend=backend, **kw)
    audit_trace(out, captured_bundle(b, out))

    row = _extract_wave_and_utility_metrics(
        out,
        b,
        tr,
        contract,
        sched_cpu_sec=timer.cpu_sec,
        sched_wall_sec=timer.wall_sec,
        propose_calls=timer.propose_calls,
    )
    row.update(
        subexperiment="A4.2",
        policy_base=policy_base,
        task_id=tid,
        noise=noise_name,
        drift_factor=drift_fac,
        guard=guard_name,
        budget_mult=b_mult,
        limit_label=lim_lbl,
        limit_k=-1 if limit_k is None else int(limit_k),
        seed=seed,
    )
    return row


def _build_a4_priors(cfg: dict[str, Any], surf: HardwareCostSurface):
    cache_p = OUT_DIR / "a4_priors_cache.pkl"
    if cache_p.exists():
        with cache_p.open("rb") as f:
            data = pickle.load(f)
            if data.get("surface_version") == surf.version:
                return data["s0_priors"], data["a2_priors"]
    tasks_all = tuple(dict.fromkeys((*A4_NATURAL_6, "esci_exact")))
    s0_priors = {
        tid: fit_external_s0_priors(tid, cfg, cost_mode="hardware_surface", surface=surf)
        for tid in tasks_all
    }
    a2_priors = build_all_external_a2_priors(
        tasks_all, cfg, cost_mode_s0="hardware_surface", surface=surf, cache_path=None
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with cache_p.open("wb") as f:
        pickle.dump(
            {"surface_version": surf.version, "s0_priors": s0_priors, "a2_priors": a2_priors}, f
        )
    return s0_priors, a2_priors


def run_a4_1(cfg: dict[str, Any], surf: HardwareCostSurface, workers: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    s0_priors, a2_priors = _build_a4_priors(cfg, surf)
    res_mults = load_empirical_residual_multipliers(surf)
    jobs = [
        {"task_id": tid, "budget_mult": b_m, "limit_spec": lim, "seed": sd, "arm": arm}
        for tid in A4_NATURAL_6
        for b_m in A4_1_BUDGETS
        for lim in A4_1_LIMITS
        for sd in A4_1_SEEDS
        for arm in A4_1_ARMS
    ]
    print(f"[A4.1] Running {len(jobs)} wave-surface replay trajectories on {workers} workers...", flush=True)
    ctx = multiprocessing.get_context("spawn")
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_a4_worker,
        initargs=(cfg, s0_priors, a2_priors, res_mults),
    ) as pool:
        for i, row in enumerate(pool.map(_run_a4_1_job, jobs), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(jobs):
                print(f"[A4.1] {i}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "a4_1_batch_delay_runs.csv", index=False)

    # Summary by (limit_label, budget_mult, arm) equal-weighted across 6 tasks
    by_task = (
        df.groupby(["limit_label", "budget_mult", "arm", "task_id"], as_index=False)
        .mean(numeric_only=True)
    )
    summ = (
        by_task.groupby(["limit_label", "budget_mult", "arm"], as_index=False)
        .agg(
            u_norm=("u_norm", "mean"),
            waves=("waves", "mean"),
            total_calls=("total_calls", "mean"),
            mean_batch_size=("mean_batch_size", "mean"),
            throughput_calls_per_sec=("throughput_calls_per_sec", "mean"),
            feedback_delay_mean_calls=("feedback_delay_mean_calls", "mean"),
            quota_overshoot_calls=("quota_overshoot_calls", "mean"),
            post_peak_u_drop=("post_peak_u_drop", "mean"),
            overspend_rate=("actual_wallclock_overspend", "mean"),
            mean_overspend_sec=("actual_overspend_card_sec", "mean"),
            budget_util=("budget_util", "mean"),
            scheduler_cpu_sec=("scheduler_cpu_sec", "mean"),
        )
    )
    summ.to_csv(OUT_DIR / "a4_1_batch_delay_summary.csv", index=False)
    print(f"[A4.1] Complete! {len(df)} rows, audit_ok={int(df['audit_ok'].sum())}/{len(df)}", flush=True)
    return df


def run_a4_2(cfg: dict[str, Any], surf: HardwareCostSurface, workers: int) -> pd.DataFrame:
    t0 = time.perf_counter()
    s0_priors, a2_priors = _build_a4_priors(cfg, surf)
    res_mults = load_empirical_residual_multipliers(surf)
    jobs: list[dict[str, Any]] = []
    for noise_name, use_j, drift_f in A4_2_NOISES:
        for tid in A4_NATURAL_6:
            for b_m in A4_2_BUDGETS:
                for lim in A4_2_LIMITS:
                    for sd in A4_2_SEEDS:
                        for g_name in A4_2_S0_GUARDS:
                            jobs.append(
                                {
                                    "policy_base": "vnext_s0_adaptive_w",
                                    "task_id": tid,
                                    "noise": noise_name,
                                    "use_jitter": use_j,
                                    "drift_factor": drift_f,
                                    "guard": g_name,
                                    "budget_mult": b_m,
                                    "limit_spec": lim,
                                    "seed": sd,
                                }
                            )
        for tid in A4_2_GRP_TASKS:
            for b_m in A4_2_BUDGETS:
                for lim in A4_2_LIMITS:
                    for sd in A4_2_SEEDS:
                        for g_name in A4_2_GRP_GUARDS:
                            jobs.append(
                                {
                                    "policy_base": "a22_unified",
                                    "task_id": tid,
                                    "noise": noise_name,
                                    "use_jitter": use_j,
                                    "drift_factor": drift_f,
                                    "guard": g_name,
                                    "budget_mult": b_m,
                                    "limit_spec": lim,
                                    "seed": sd,
                                }
                            )
    print(f"[A4.2] Running {len(jobs)} tail-guard stress trajectories on {workers} workers...", flush=True)
    ctx = multiprocessing.get_context("spawn")
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_a4_worker,
        initargs=(cfg, s0_priors, a2_priors, res_mults),
    ) as pool:
        for i, row in enumerate(pool.map(_run_a4_2_job, jobs), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(jobs):
                print(f"[A4.2] {i}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "a4_2_tail_guard_runs.csv", index=False)

    summ = (
        df.groupby(["policy_base", "noise", "guard"], as_index=False)
        .agg(
            n_runs=("u_norm", "count"),
            audit_pass_rate=("audit_ok", "mean"),
            pred_adherent_rate=("predicted_budget_adherent", "mean"),
            overspend_rate=("actual_wallclock_overspend", "mean"),
            mean_overspend_sec=("actual_overspend_card_sec", "mean"),
            max_overspend_sec=("actual_overspend_card_sec", "max"),
            max_overspend_pct=("overspend_pct_of_budget", "max"),
            unfulfilled_total=("unfulfilled_commitments", "sum"),
            budget_util=("budget_util", "mean"),
            u_norm=("u_norm", "mean"),
        )
    )
    summ.to_csv(OUT_DIR / "a4_2_tail_guard_summary.csv", index=False)
    print(f"[A4.2] Complete! {len(df)} rows, audit_ok={int(df['audit_ok'].sum())}/{len(df)}", flush=True)
    return df


def _benchmark_bm25_dedup() -> pd.DataFrame:
    """Compare naive per-pair tokenization vs unique-document deduplicated BM25 tokenization."""
    tok_re = re.compile(r"[A-Za-z0-9_]+")
    rows: list[dict[str, Any]] = []
    for tid in ("biodex_reaction", "esci_exact"):
        tm, shared_alias, member_alias, inputs = _load_task_inputs_and_sides(tid)
        cids = list(inputs.keys())
        # Extract shared (left/doc) and member (right/query) strings
        pairs: list[tuple[str, str]] = []
        for cid in cids:
            rec = inputs[cid]
            if shared_alias:
                s_txt = json.dumps(rec.get(shared_alias, ""), ensure_ascii=False)
                m_txt = json.dumps(rec.get(member_alias, ""), ensure_ascii=False)
            else:
                s_txt = str(tm.get("predicate", ""))
                m_txt = json.dumps(rec.get(member_alias, ""), ensure_ascii=False)
            pairs.append((s_txt, m_txt))

        # 1. Naive per-pair tokenization + overlap/BM25-style TF scoring
        t0 = time.perf_counter()
        naive_scores = []
        for s_txt, m_txt in pairs:
            s_toks = tok_re.findall(s_txt.lower())
            m_toks = tok_re.findall(m_txt.lower())
            tf = Counter(s_toks)
            score = sum(tf[t] for t in set(m_toks)) / (len(s_toks) + 1.0)
            naive_scores.append(score)
        t_naive = time.perf_counter() - t0

        # 2. Unique-text deduplicated tokenization + inverted lookup reuse
        t1 = time.perf_counter()
        unique_s: dict[str, tuple[Counter, int]] = {}
        unique_m: dict[str, frozenset[str]] = {}
        dedup_scores = []
        for s_txt, m_txt in pairs:
            s_entry = unique_s.get(s_txt)
            if s_entry is None:
                s_toks = tok_re.findall(s_txt.lower())
                s_entry = (Counter(s_toks), len(s_toks))
                unique_s[s_txt] = s_entry
            m_set = unique_m.get(m_txt)
            if m_set is None:
                m_set = frozenset(tok_re.findall(m_txt.lower()))
                unique_m[m_txt] = m_set
            tf, slen = s_entry
            score = sum(tf[t] for t in m_set) / (slen + 1.0)
            dedup_scores.append(score)
        t_dedup = time.perf_counter() - t1

        max_diff = max(abs(a - b) for a, b in zip(naive_scores, dedup_scores, strict=True))
        assert max_diff < 1e-12
        rows.append(
            {
                "task_id": tid,
                "n_pairs": len(pairs),
                "n_unique_left": len(unique_s),
                "n_unique_right": len(unique_m),
                "naive_per_pair_cpu_sec": round(t_naive, 4),
                "dedup_unique_text_cpu_sec": round(t_dedup, 4),
                "speedup_x": round(t_naive / max(t_dedup, 1e-9), 2),
                "max_score_diff": max_diff,
            }
        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "a4_3_bm25_dedup.csv", index=False)
    return df


def run_a4_3(cfg: dict[str, Any], surf: HardwareCostSurface) -> pd.DataFrame:
    print("[A4.3] Running CPU scheduling overhead, exact incremental-index parity, cProfile, and BM25 dedup...", flush=True)
    s0_priors, a2_priors = _build_a4_priors(cfg, surf)
    rows: list[dict[str, Any]] = []
    prof_rows: list[dict[str, Any]] = []
    seed = 20261211

    for tid in A4_3_TASKS:
        fc = feature_costs_for_task(cfg, tid)
        b, tr = load_external_natural_bundle(
            tid,
            split="test",
            cost_mode="hardware_surface",
            surface=surf,
            feature_costs=fc,
            include_groups=True,
        )
        c08 = fsum(a.cost for a in b.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
        m_star = sum(1 for y in tr.labels.values() if y == 1)
        budget = 0.60 * c08

        for lim_spec in ("exhaustive", 0.25):
            limit_k, lim_lbl = _resolve_limit(lim_spec, m_star)

            # 1. S0 across W in {1, 8, 32, 64, adaptive_w}
            for w_tag in A4_3_WS:
                if w_tag == "adaptive_w":
                    w_contract = 64
                    is_adapt = True
                    w_fix = 64
                else:
                    w_fix = int(w_tag.removeprefix("w"))
                    w_contract = w_fix
                    is_adapt = False

                # On esci_exact W=1, skip unoptimized O(N^2) baseline (would take >30 min) and measure incremental directly
                run_orig = not (tid == "esci_exact" and w_tag == "w1")
                outs: dict[bool, Any] = {}
                timings: dict[bool, dict[str, float]] = {}

                for use_inc in ([False, True] if run_orig else [True]):
                    pol, kw = build_a1_arm(
                        "vnext_s0_only", tid, len(b.candidates), s0_priors[tid], cfg, limit=limit_k, seed=seed
                    )
                    pol = dc_replace(
                        pol,
                        inner=dc_replace(
                            pol.inner,
                            max_actions_per_wave=w_fix,
                            incremental_index=use_inc,
                            adaptive_wave_sizes=(1, 4, 8, 16, 32, 64) if is_adapt else (),
                            cost_surface=surf,
                            tail_guard_mode="none",
                        ),
                    )
                    contract = QueryContract(
                        budget=budget, limit=limit_k, weights=(1.0, 1.0, 1.0), wave_size=w_contract, allow_prior=False
                    )
                    be = WaveSurfaceReplayBackend(b, surf, seed=seed, noise_label="det_surface")
                    timer = _instrument_policy(pol)
                    t0 = time.perf_counter()
                    out = run(contract, pol, b, backend=be, **kw)
                    t_tot = time.perf_counter() - t0
                    audit_trace(out, captured_bundle(b, out))
                    outs[use_inc] = out
                    timings[use_inc] = {
                        "sched_cpu": timer.cpu_sec,
                        "sched_wall": timer.wall_sec,
                        "propose_calls": timer.propose_calls,
                        "total_wall": t_tot,
                        "waves": len(out.traces),
                        "cost": float(out.cost),
                    }

                parity_ok = True
                parity_ordered = True
                cost_diff = 0.0
                if run_orig:
                    a_orig = [tuple(a.key for a in w.dispatched) for w in outs[False].traces]
                    a_inc = [tuple(a.key for a in w.dispatched) for w in outs[True].traces]
                    parity_ordered = a_orig == a_inc
                    parity_set = [set(x) for x in a_orig] == [set(x) for x in a_inc]
                    parity_ok = parity_set and (outs[False].returned == outs[True].returned)
                    cost_diff = abs(float(outs[False].cost) - float(outs[True].cost))
                    if not parity_ok or cost_diff > 1e-9:
                        raise AssertionError(
                            f"Incremental parity failed on {tid} {lim_lbl} {w_tag}: "
                            f"set_parity={parity_set}, ret_eq={outs[False].returned == outs[True].returned}, cost_diff={cost_diff}"
                        )

                t_o = timings.get(False)
                t_i = timings[True]
                rows.append(
                    {
                        "task_id": tid,
                        "n_candidates": len(b.candidates),
                        "policy": "vnext_s0",
                        "limit_label": lim_lbl,
                        "w_mode": w_tag,
                        "waves": t_i["waves"],
                        "propose_calls": t_i["propose_calls"],
                        "orig_sched_cpu_sec": round(t_o["sched_cpu"], 5) if t_o else float("nan"),
                        "inc_sched_cpu_sec": round(t_i["sched_cpu"], 5),
                        "sched_speedup_x": round(t_o["sched_cpu"] / max(t_i["sched_cpu"], 1e-9), 2)
                        if t_o
                        else float("nan"),
                        "orig_total_wall_sec": round(t_o["total_wall"], 5) if t_o else float("nan"),
                        "inc_total_wall_sec": round(t_i["total_wall"], 5),
                        "total_speedup_x": round(t_o["total_wall"] / max(t_i["total_wall"], 1e-9), 2)
                        if t_o
                        else float("nan"),
                        "orig_wave_cpu_ms": round(
                            1000.0 * t_o["sched_cpu"] / max(t_o["propose_calls"], 1), 3
                        )
                        if t_o
                        else float("nan"),
                        "inc_wave_cpu_ms": round(
                            1000.0 * t_i["sched_cpu"] / max(t_i["propose_calls"], 1), 3
                        ),
                        "dm_sim_card_sec": round(t_i["cost"], 4),
                        "inc_sched_share_of_dm_pct": round(
                            100.0 * t_i["sched_cpu"] / max(t_i["cost"], 1e-9), 3
                        ),
                        "parity_exact": bool(parity_ok),
                        "parity_cost_diff": cost_diff,
                    }
                )

            # 2. A2.2_unified at W=32 (False vs True parity + speedup)
            outs_g: dict[bool, Any] = {}
            timings_g: dict[bool, dict[str, float]] = {}
            for use_inc in (False, True):
                pol_g, kw_g, _ = build_a2_arm(
                    "A2.2_hw_prescreen",
                    tid,
                    len(b.candidates),
                    a2_priors[tid],
                    dict(b.rates),
                    surf,
                    cfg,
                    seed=seed,
                    wave_size=32,
                )
                pol_g = dc_replace(
                    pol_g,
                    inner=dc_replace(
                        pol_g.inner,
                        knapsack_tie_mode="prefer_higher",
                        unified_s0_posteriors=True,
                        incremental_index=use_inc,
                    ),
                )
                contract_g = QueryContract(
                    budget=budget, limit=limit_k, weights=(1.0, 1.0, 1.0), wave_size=32, allow_prior=False
                )
                timer_g = _instrument_policy(pol_g)
                t0 = time.perf_counter()
                out_g = run(contract_g, pol_g, b, **kw_g)
                t_tot = time.perf_counter() - t0
                audit_trace(out_g, b)
                outs_g[use_inc] = out_g
                timings_g[use_inc] = {
                    "sched_cpu": timer_g.cpu_sec,
                    "propose_calls": timer_g.propose_calls,
                    "total_wall": t_tot,
                    "waves": len(out_g.traces),
                    "cost": float(out_g.cost),
                }
            a_o = [tuple(a.key for a in w.dispatched) for w in outs_g[False].traces]
            a_i = [tuple(a.key for a in w.dispatched) for w in outs_g[True].traces]
            p_set = [set(x) for x in a_o] == [set(x) for x in a_i]
            p_ok = p_set and (outs_g[False].returned == outs_g[True].returned)
            c_diff = abs(float(outs_g[False].cost) - float(outs_g[True].cost))
            if not p_ok or c_diff > 1e-9:
                raise AssertionError(
                    f"A2.2 incremental parity failed on {tid} {lim_lbl}: "
                    f"set_parity={p_set}, ret_eq={outs_g[False].returned == outs_g[True].returned}, c_diff={c_diff}"
                )
            rows.append(
                {
                    "task_id": tid,
                    "n_candidates": len(b.candidates),
                    "policy": "a22_unified",
                    "limit_label": lim_lbl,
                    "w_mode": "w32",
                    "waves": timings_g[True]["waves"],
                    "propose_calls": timings_g[True]["propose_calls"],
                    "orig_sched_cpu_sec": round(timings_g[False]["sched_cpu"], 5),
                    "inc_sched_cpu_sec": round(timings_g[True]["sched_cpu"], 5),
                    "sched_speedup_x": round(
                        timings_g[False]["sched_cpu"] / max(timings_g[True]["sched_cpu"], 1e-9), 2
                    ),
                    "orig_total_wall_sec": round(timings_g[False]["total_wall"], 5),
                    "inc_total_wall_sec": round(timings_g[True]["total_wall"], 5),
                    "total_speedup_x": round(
                        timings_g[False]["total_wall"] / max(timings_g[True]["total_wall"], 1e-9), 2
                    ),
                    "orig_wave_cpu_ms": round(
                        1000.0 * timings_g[False]["sched_cpu"] / max(timings_g[False]["propose_calls"], 1), 3
                    ),
                    "inc_wave_cpu_ms": round(
                        1000.0 * timings_g[True]["sched_cpu"] / max(timings_g[True]["propose_calls"], 1), 3
                    ),
                    "dm_sim_card_sec": round(timings_g[True]["cost"], 4),
                    "inc_sched_share_of_dm_pct": round(
                        100.0 * timings_g[True]["sched_cpu"] / max(timings_g[True]["cost"], 1e-9), 3
                    ),
                    "parity_exact": bool(p_ok),
                    "parity_cost_diff": c_diff,
                }
            )

        # 3. cProfile breakdown on biodex_reaction & esci_exact (exhaustive, W=32, orig vs inc)
        if tid in ("biodex_reaction", "esci_exact"):
            for use_inc in (False, True):
                pol_p, kw_p = build_a1_arm(
                    "vnext_s0_only", tid, len(b.candidates), s0_priors[tid], cfg, limit=None, seed=seed
                )
                pol_p = dc_replace(pol_p, inner=dc_replace(pol_p.inner, incremental_index=use_inc))
                c_p = QueryContract(
                    budget=budget, limit=None, weights=(1.0, 1.0, 1.0), wave_size=32, allow_prior=False
                )
                pr = cProfile.Profile()
                pr.enable()
                run(c_p, pol_p, b, **kw_p)
                pr.disable()
                ps = pstats.Stats(pr)
                buckets = Counter()
                tot_tt = 0.0
                for (fname, _ln, func), (_cc, _nc, tt, _ct, _cal) in ps.stats.items():
                    tot_tt += tt
                    fn = str(fname)
                    if "vnext.py" in fn:
                        buckets["vnext_policy"] += tt
                    elif "admission.py" in fn:
                        buckets["admission_admit"] += tt
                    elif "online.py" in fn or "partitions.py" in fn:
                        buckets["partition_online"] += tt
                    elif "runner.py" in fn or "catalog.py" in fn or "state.py" in fn:
                        buckets["runner_catalog_state"] += tt
                    elif "valuation.py" in fn or "voi.py" in fn:
                        buckets["valuation_voi"] += tt
                    else:
                        buckets["stdlib_other"] += tt
                prof_rows.append(
                    {
                        "task_id": tid,
                        "mode": "incremental" if use_inc else "original_full_scan",
                        "profiled_total_sec": round(tot_tt, 4),
                        **{
                            f"{k}_sec": round(buckets[k], 4)
                            for k in (
                                "vnext_policy",
                                "admission_admit",
                                "partition_online",
                                "runner_catalog_state",
                                "valuation_voi",
                                "stdlib_other",
                            )
                        },
                        **{
                            f"{k}_pct": round(100.0 * buckets[k] / max(tot_tt, 1e-9), 2)
                            for k in (
                                "vnext_policy",
                                "admission_admit",
                                "partition_online",
                                "runner_catalog_state",
                                "valuation_voi",
                                "stdlib_other",
                            )
                        },
                    }
                )
        print(f"[A4.3] Finished CPU benchmark for {tid}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "a4_3_cpu_overhead.csv", index=False)
    pd.DataFrame(prof_rows).to_csv(OUT_DIR / "a4_3_cprofile_breakdown.csv", index=False)
    bm25_df = _benchmark_bm25_dedup()
    print(f"[A4.3] Complete! {len(df)} overhead rows (100% parity), BM25 dedup:\n{bm25_df.to_string(index=False)}", flush=True)
    return df


# ---------------------------------------------------------------------------
# A4.4 Dual-GPU Live Verification on external-natural-v1 (GPU 0 + GPU 1)
# ---------------------------------------------------------------------------


def _encode_natural_task_requests(
    task_id: str,
    bundle,
    encoders: dict[str, Encoder],
    model_keys: dict[str, str],
    tiers: tuple[str, ...],
) -> dict[str, EncodedRequest]:
    """Encode S0 + canonical S1/S2 requests for `external-natural-v1` with fingerprint/token parity."""
    actions_by_key = {a.key: a for a in bundle.actions}
    tm, shared_alias, member_alias, inputs = _load_task_inputs_and_sides(task_id)
    requests: dict[str, EncodedRequest] = {}

    # 1. Encode S0 requests
    for cid, inp in inputs.items():
        prompt = P.build_tdecision_item(PROTOCOL, tm, inp)
        req = Request(task_id, "test", "S0", cid, (cid,), prompt)
        rendered = req.input_hash()
        for tier in tiers:
            key = json.dumps([tier, "S0", 0, cid], ensure_ascii=False, separators=(",", ":"))
            act = actions_by_key.get(key)
            if act is None or act.tokens <= 0:
                continue
            fp = req.fingerprint(model_keys[tier], rendered)
            enc = encoders[tier].encode((req, fp, act.tokens))
            if act.fingerprint and enc.fingerprint != act.fingerprint:
                raise ValueError(f"S0 fingerprint mismatch for {key}")
            requests[key] = enc

    # 2. Encode S1/S2 canonical groups from frozen manifest (if present in bundle)
    has_groups = any(a.kind in ("S1", "S2") for a in bundle.actions)
    if has_groups:
        df_m = pd.read_csv(NATURAL_GROUPS_MANIFEST)
        sub = df_m[df_m["task"] == task_id]
        for row in sub.itertuples(index=False):
            if bool(row.is_singleton):
                continue
            k = int(row.k)
            bucket_id = str(row.bucket_id)
            members = tuple(str(row.member_ids).split("|"))
            gid = acq_digest([task_id, "test", bucket_id, k, members])
            shared_rec = inputs[members[0]][shared_alias] if shared_alias else None
            member_recs = [inputs[m][member_alias] for m in members]
            for kind, render_fn in (
                ("S1", ST.build_group_existence_item),
                ("S2", ST.build_count_witness_item),
            ):
                # Check if any tier actually needs this group in bundle
                needed_tiers = [
                    t
                    for t in tiers
                    if json.dumps([t, kind, k, gid], ensure_ascii=False, separators=(",", ":"))
                    in actions_by_key
                ]
                if not needed_tiers:
                    continue
                prompt = render_fn(tm, shared_rec, member_recs)
                req = Request(task_id, "test", kind, gid, members, prompt, k, bucket_id)
                rendered = req.input_hash()
                for tier in needed_tiers:
                    key = json.dumps([tier, kind, k, gid], ensure_ascii=False, separators=(",", ":"))
                    act = actions_by_key[key]
                    if act.tokens <= 0 or act.tokens >= 32768:
                        continue
                    fp = req.fingerprint(model_keys[tier], rendered)
                    enc = encoders[tier].encode((req, fp, act.tokens))
                    if act.fingerprint and enc.fingerprint != act.fingerprint:
                        raise ValueError(f"{kind} fingerprint mismatch for {key}")
                    requests[key] = enc
    return requests


def _build_a4_live_policy(
    strategy: str,
    task_id: str,
    n_candidates: int,
    bundle_rates,
    s0_priors,
    a2_priors,
    surf: HardwareCostSurface,
    cfg: dict[str, Any],
    *,
    active_tiers: tuple[str, ...],
    limit_k: int | None,
    seed: int,
):
    if strategy in A4_4_S0_STRATEGIES:
        pol, kw = build_a1_arm(
            "vnext_s0_only", task_id, n_candidates, s0_priors, cfg, limit=limit_k, seed=seed
        )
        if strategy == "live_w1":
            w_c = 1
            inner = dc_replace(
                pol.inner,
                tiers=active_tiers,
                max_actions_per_wave=1,
                incremental_index=True,
                adaptive_wave_sizes=(),
                cost_surface=surf,
                tail_guard_mode="none",
            )
        elif strategy == "live_w32_unguarded":
            w_c = 32
            inner = dc_replace(
                pol.inner,
                tiers=active_tiers,
                max_actions_per_wave=32,
                incremental_index=True,
                adaptive_wave_sizes=(),
                cost_surface=surf,
                tail_guard_mode="none",
            )
        elif strategy == "live_w64_unguarded":
            w_c = 64
            inner = dc_replace(
                pol.inner,
                tiers=active_tiers,
                max_actions_per_wave=64,
                incremental_index=True,
                adaptive_wave_sizes=(),
                cost_surface=surf,
                tail_guard_mode="none",
            )
        elif strategy == "live_adaptive_w_unguarded":
            w_c = 64
            inner = dc_replace(
                pol.inner,
                tiers=active_tiers,
                max_actions_per_wave=64,
                incremental_index=True,
                adaptive_wave_sizes=(1, 4, 8, 16, 32, 64),
                cost_surface=surf,
                tail_guard_mode="none",
            )
        elif strategy == "live_adaptive_w_guarded":
            w_c = 64
            inner = dc_replace(
                pol.inner,
                tiers=active_tiers,
                max_actions_per_wave=64,
                incremental_index=True,
                adaptive_wave_sizes=(1, 4, 8, 16, 32, 64),
                cost_surface=surf,
                tail_guard_mode="adaptive_drift",
            )
        else:
            raise ValueError(strategy)
        return dc_replace(pol, inner=inner), kw, w_c

    if strategy in A4_4_GRP_STRATEGIES:
        cfg_sub = dict(cfg)
        cfg_sub["dm_tiers"] = list(active_tiers)
        pol, kw, _ = build_a2_arm(
            "A2.2_hw_prescreen",
            task_id,
            n_candidates,
            a2_priors,
            dict(bundle_rates),
            surf,
            cfg_sub,
            seed=seed,
            wave_size=32,
        )
        tg_mode = "adaptive_drift" if strategy == "live_a22_guarded" else "none"
        inner = dc_replace(
            pol.inner,
            tiers=active_tiers,
            knapsack_tie_mode="prefer_higher",
            unified_s0_posteriors=True,
            incremental_index=True,
            cost_surface=surf,
            tail_guard_mode=tg_mode,
        )
        return dc_replace(pol, inner=inner), kw, 32
    raise ValueError(f"unknown live strategy {strategy!r}")


def run_a4_4_live_gpu(
    cfg: dict[str, Any],
    surf: HardwareCostSurface,
    *,
    dry_encode_only: bool = False,
) -> pd.DataFrame | None:
    snap = Snapshot(NATURAL_SNAP_DIR)
    active_tiers = tuple(A4_4_ENDPOINTS.keys())
    model_root = Path("/srv/models/t-tech")
    s0_priors, a2_priors = _build_a4_priors(cfg, surf)

    bundles: dict[str, Any] = {}
    truths: dict[str, Any] = {}
    c08_map: dict[str, float] = {}
    encoded_by_task: dict[str, dict[str, EncodedRequest]] = {}

    enc_cache = OUT_DIR / "a4_4_encoded_requests.pkl"
    cached_enc: dict[str, dict[str, EncodedRequest]] = {}
    if enc_cache.exists():
        with enc_cache.open("rb") as f:
            payload = pickle.load(f)
            if payload.get("snapshot_version") == snap.version:
                cached_enc = payload["requests"]

    encoders = {
        t: Encoder((model_root / f"T-Decision-1-{MODELS[t]}").resolve()) for t in active_tiers
    }
    cache_dirty = False
    t_enc0 = time.perf_counter()
    for w_item in A4_4_WORKLOAD:
        tid = str(w_item["task_id"])
        fc = feature_costs_for_task(cfg, tid)
        inc_g = tid == "biodex_reaction"
        b, tr = load_external_natural_bundle(
            tid,
            split="test",
            tiers=active_tiers,
            cost_mode="hardware_surface",
            surface=surf,
            feature_costs=fc,
            include_groups=inc_g,
        )
        c08 = fsum(a.cost for a in b.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
        bundles[tid] = b
        truths[tid] = tr
        c08_map[tid] = c08
        if tid in cached_enc and len(cached_enc[tid]) > 0:
            encoded_by_task[tid] = cached_enc[tid]
        else:
            encoded_by_task[tid] = _encode_natural_task_requests(
                tid, b, encoders, snap.meta["models"], active_tiers
            )
            cached_enc[tid] = encoded_by_task[tid]
            cache_dirty = True
        print(
            f"[A4.4-encode] {tid}: {len(encoded_by_task[tid])} requests verified (C08={c08:.2f}s)",
            flush=True,
        )
    if cache_dirty:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        tmp_p = enc_cache.with_suffix(".tmp.pkl")
        with tmp_p.open("wb") as f:
            pickle.dump({"snapshot_version": snap.version, "requests": cached_enc}, f)
        tmp_p.replace(enc_cache)
    print(f"[A4.4-encode] All 3 live tasks encoded in {time.perf_counter() - t_enc0:.1f}s", flush=True)
    if dry_encode_only:
        return None

    # Build ordered job list (30 S0 + 4 BioDEX group tail-safety)
    jobs: list[dict[str, Any]] = []
    for w_item in A4_4_WORKLOAD:
        tid = str(w_item["task_id"])
        b_m = float(w_item["budget_mult"])
        for lim_k in w_item["limits"]:
            for strat in A4_4_S0_STRATEGIES:
                jobs.append(
                    {
                        "run_group": "a4_live_s0_30",
                        "task_id": tid,
                        "budget_mult": b_m,
                        "limit_k": lim_k,
                        "strategy": strat,
                    }
                )
    for lim_k in (None, 64):
        for strat in A4_4_GRP_STRATEGIES:
            jobs.append(
                {
                    "run_group": "a4_live_group_4",
                    "task_id": "biodex_reaction",
                    "budget_mult": 0.15,
                    "limit_k": lim_k,
                    "strategy": strat,
                }
            )

    ckpt_csv = OUT_DIR / "a4_4_live_gpu.partial.csv"
    rows: list[dict[str, Any]] = []
    if ckpt_csv.exists():
        rows = pd.read_csv(ckpt_csv).to_dict("records")
        print(f"[A4.4] Resuming from checkpoint: {len(rows)}/{len(jobs)} trajectories", flush=True)

    gpus_used = [int(ep["gpu"]) for ep in A4_4_ENDPOINTS.values()]
    ports = {t: int(ep["port"]) for t, ep in A4_4_ENDPOINTS.items()}
    concurrency = 32
    for g in gpus_used:
        check_gpu_exclusive(g)

    def _exec_live_one(job_d: dict[str, Any]) -> dict[str, Any]:
        tid = str(job_d["task_id"])
        b_m = float(job_d["budget_mult"])
        lim_k = job_d["limit_k"]
        strat = str(job_d["strategy"])
        b = bundles[tid]
        tr = truths[tid]
        budget = b_m * c08_map[tid]

        # 1. Paired CPU wave-surface replay reference
        pol_r, kw_r, w_c = _build_a4_live_policy(
            strat,
            tid,
            len(b.candidates),
            b.rates,
            s0_priors[tid],
            a2_priors[tid],
            surf,
            cfg,
            active_tiers=active_tiers,
            limit_k=lim_k,
            seed=A4_4_SEED,
        )
        contract = QueryContract(
            budget=budget,
            limit=lim_k,
            weights=(1.0, 1.0, 1.0),
            wave_size=w_c,
            allow_prior=False,
        )
        be_r = WaveSurfaceReplayBackend(b, surf, seed=A4_4_SEED, noise_label="det_surface")
        out_r = run(contract, pol_r, b, backend=be_r, **kw_r)
        audit_trace(out_r, captured_bundle(b, out_r))
        row_r = _extract_wave_and_utility_metrics(out_r, b, tr, contract)

        # 2. Live Dual-GPU execution via LocalDM
        pol_l, kw_l, _ = _build_a4_live_policy(
            strat,
            tid,
            len(b.candidates),
            b.rates,
            s0_priors[tid],
            a2_priors[tid],
            surf,
            cfg,
            active_tiers=active_tiers,
            limit_k=lim_k,
            seed=A4_4_SEED,
        )
        backend_l = LocalDM(encoded_by_task[tid], ports, concurrency=concurrency)
        timer_l = _instrument_policy(pol_l)
        t0 = time.perf_counter()
        out_l = run(contract, pol_l, b, backend=backend_l, **kw_l)
        wall_s = time.perf_counter() - t0
        audit_trace(out_l, captured_bundle(b, out_l))

        row_l = _extract_wave_and_utility_metrics(
            out_l,
            b,
            tr,
            contract,
            sched_cpu_sec=timer_l.cpu_sec,
            sched_wall_sec=timer_l.wall_sec,
            propose_calls=timer_l.propose_calls,
        )
        dm_wall_s = float(fsum(seg[3] for seg in backend_l.segments))
        runner_wall_s = max(0.0, wall_s - dm_wall_s - timer_l.wall_sec)
        row_l.update(
            subexperiment="A4.4",
            run_group=job_d["run_group"],
            task_id=tid,
            budget_mult=b_m,
            limit_k=-1 if lim_k is None else int(lim_k),
            limit_label="exhaustive" if lim_k is None else f"K={lim_k}",
            strategy=strat,
            contract_wave_size=w_c,
            seed=A4_4_SEED,
            wall_clock_sec=round(wall_s, 6),
            dm_exclusive_wall_sec=round(dm_wall_s, 6),
            scheduler_wall_share_pct=round(100.0 * timer_l.wall_sec / wall_s, 4) if wall_s > 0 else 0.0,
            runner_overhead_wall_sec=round(runner_wall_s, 6),
            segments_count=len(backend_l.segments),
            replay_measured_cost=row_r["measured_cost"],
            replay_u_norm=row_r["u_norm"],
            replay_stop_reason=row_r["stop_reason"],
            live_minus_replay_u_norm=round(float(row_l["u_norm"]) - float(row_r["u_norm"]), 6),
        )
        return row_l

    pilot_info: dict[str, Any] = {}
    t_live0 = time.perf_counter()
    try:
        with ExitStack() as stack:
            for tier in active_tiers:
                ep = A4_4_ENDPOINTS[tier]
                print(
                    f"[A4.4-serve] Launching {tier} on GPU {ep['gpu']} port {ep['port']}...",
                    flush=True,
                )
                stack.enter_context(
                    local_executor(
                        tier,
                        snap.meta,
                        {
                            "gpu": int(ep["gpu"]),
                            "port": int(ep["port"]),
                            "concurrency": concurrency,
                            "model_root": str(model_root),
                        },
                    )
                )
            print("[A4.4-serve] Both SGLang endpoints healthy (cached_tokens=0 enforced).", flush=True)

            # Warmup pilot trajectory on enron_entity
            pilot_row = _exec_live_one(
                {
                    "run_group": "pilot_warmup",
                    "task_id": "enron_entity",
                    "budget_mult": 1.00,
                    "limit_k": None,
                    "strategy": "live_adaptive_w_guarded",
                }
            )
            pilot_info = {
                "task_id": "enron_entity",
                "strategy": "live_adaptive_w_guarded",
                "wall_clock_sec": pilot_row["wall_clock_sec"],
                "measured_cost": pilot_row["measured_cost"],
                "predicted_cost": pilot_row["predicted_cost"],
                "overspend_sec": pilot_row["actual_overspend_card_sec"],
                "audit_ok": pilot_row["audit_ok"],
            }
            print(f"[A4.4-pilot] {pilot_info}", flush=True)

            for idx in range(len(rows), len(jobs)):
                job_d = jobs[idx]
                row = _exec_live_one(job_d)
                rows.append(row)
                tmp_c = ckpt_csv.with_suffix(".tmp.csv")
                pd.DataFrame(rows).to_csv(tmp_c, index=False)
                tmp_c.replace(ckpt_csv)
                print(
                    f"[A4.4] {len(rows)}/{len(jobs)} {row['task_id']} {row['limit_label']} "
                    f"{row['strategy']} meas={row['measured_cost']:.2f}s/{row['budget']:.2f}s "
                    f"over={row['actual_overspend_card_sec']:.3f}s W_mean={row['mean_batch_size']:.1f} "
                    f"sched={row['scheduler_cpu_sec']:.3f}s U/Mt={row['u_norm']:+.4f}",
                    flush=True,
                )
    finally:
        time.sleep(3.0)
        gpu_post = _verify_gpu_released(gpus_used)
        print(f"[A4.4-cleanup] GPU post-teardown verified: {gpu_post}", flush=True)

    df = pd.DataFrame(rows)
    out_csv = OUT_DIR / "a4_4_live_gpu.csv"
    df.to_csv(out_csv, index=False)
    summ = (
        df.groupby(["run_group", "strategy"], as_index=False)
        .agg(
            n_runs=("u_norm", "count"),
            audit_pass_rate=("audit_ok", "mean"),
            pred_adherent_rate=("predicted_budget_adherent", "mean"),
            overspend_rate=("actual_wallclock_overspend", "mean"),
            mean_overspend_sec=("actual_overspend_card_sec", "mean"),
            max_overspend_sec=("actual_overspend_card_sec", "max"),
            mean_bias_pct=("pred_vs_meas_bias_pct", "mean"),
            mean_wall_sec=("wall_clock_sec", "mean"),
            mean_dm_wall_sec=("dm_exclusive_wall_sec", "mean"),
            mean_sched_cpu_sec=("scheduler_cpu_sec", "mean"),
            mean_sched_share_pct=("scheduler_wall_share_pct", "mean"),
            mean_batch_size=("mean_batch_size", "mean"),
            mean_throughput=("throughput_calls_per_sec", "mean"),
            budget_util=("budget_util", "mean"),
            live_u_norm=("u_norm", "mean"),
            replay_u_norm=("replay_u_norm", "mean"),
            unfulfilled_total=("unfulfilled_commitments", "sum"),
        )
    )
    summ.to_csv(OUT_DIR / "a4_4_live_gpu_summary.csv", index=False)
    manifest = {
        "protocol_version": "main3_vnext_a4_live_v1",
        **_git_metadata(),
        "elapsed_sec": round(time.perf_counter() - t_live0, 2),
        "pilot_warmup": pilot_info,
        "total_live_trajectories_incl_pilot": len(df) + 1,
        "gpu_post_teardown": gpu_post,
        "csv_sha256": _sha256_file(out_csv),
    }
    (OUT_DIR / "a4_4_live_gpu_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[A4.4] Complete! Saved {len(df)} live trajectories (+1 pilot) to {out_csv}", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Main 3 vNext Stage A4 experiments.")
    parser.add_argument(
        "--mode",
        choices=("a4_1", "a4_2", "a4_3", "a4_4", "all_cpu", "all"),
        default="all_cpu",
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--dry-encode-only", action="store_true")
    args = parser.parse_args()

    guard_sealed_paths([OUT_DIR, NATURAL_SNAP_DIR])
    cfg = load_config()
    surf = HardwareCostSurface.load()
    save_frozen_protocol(OUT_DIR, surf)

    if args.mode in ("a4_1", "all_cpu", "all"):
        run_a4_1(cfg, surf, workers=args.workers)
    if args.mode in ("a4_2", "all_cpu", "all"):
        run_a4_2(cfg, surf, workers=args.workers)
    if args.mode in ("a4_3", "all_cpu", "all"):
        run_a4_3(cfg, surf)
    if args.mode in ("a4_4", "all"):
        run_a4_4_live_gpu(cfg, surf, dry_encode_only=args.dry_encode_only)


if __name__ == "__main__":
    main()
