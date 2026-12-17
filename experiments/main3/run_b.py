"""Main 3 vNext Stage B: Complete External-Gold Development Set Regression (8 Tasks × 4 Weights ×
6 Budgets × 6 Limit Regimes × 5 Paired Seeds) with Three-Lens Cost Accounting & BH-FDR Statistics.

Strictly adheres to the frozen Stage B protocol:
- 8 complete external human-gold tasks (`external-natural-v1`, zero SemCEB, zero sealed holdout).
- 4 utility weights (`U_bal`, `U_hp`, `U_hr`, `U_htp`), priors fitted per objective strictly on `cal`.
- 6 budgets (`0.15, 0.30, 0.60, 1.00, 2.00, 3.50`) × 6 limits (`exhaustive` + 5 `LIMIT K` supply ratios)
  × 5 paired execution seeds (`20261211..20261215`) = 5,760 paired cells per arm.
- B.1 Main Matrix (hard-budget `hardware_surface W=32` ledger, 8 arms × 5,760 = 46,080 trajectories):
  * Major baselines: `B0_static_s0_0p8b`, `B1_static_bm25_0p8b`, `B2_unibays_two_stage`, `B3_legacy_joint_s0_only`
  * vNext unified core & ablations: `V0_vnext_s0_w32`, `V0b_vnext_s0_same_part`, `V2_a22_unified_groups`, `V3_a25_pi15_explore`
  * Reuses exact Lens 1 (final utility), Lens 2 (`C(U >= u*(tau))`), and Lens 3 (`Saving(G)`).
- B.2 Wave-Size-Aware Ledger Matrix (`WaveSurfaceReplayBackend`, 3 arms × 5,760 = 17,280 trajectories):
  * `W0_vnext_s0_w32`, `W1_vnext_s0_adaptive_w`, `W2_vnext_s0_adaptive_w_guarded`
- B.3 Stage A3 8-Task Completeness Slice (`esci_exact` & `movie_positive`, 288 trajectories).
- Strictly isolated under `runs/main3/vnext-b/` with atomic per-(task, objective) shard checkpointing.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import pickle
import subprocess
import time
from dataclasses import replace as dc_replace
from math import fsum, isnan
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.loaders import EXT8_HUMAN_GOLD, load_external_natural_bundle
from eval.metrics import utility as eval_utility
from eval.stats import Interval, bh_with_ci, paired_cluster_bootstrap
from experiments.main1.run import guard_sealed_paths
from experiments.main3.assembly import parse_partition_selection
from experiments.main3.eval_group_savings import (
    build_audit_arm,
    compute_cost_to_target,
    compute_group_saving_ledger,
    extract_wave_utility_curve,
    precompute_offline_s0_cal,
)
from experiments.main3.priors import feature_costs_for_task, load_config
from experiments.main3.run_a1 import build_a1_arm, fit_external_s0_priors
from experiments.main3.run_a2 import ExternalA2Priors, build_all_external_a2_priors
from experiments.main3.run_a24_a25 import (
    _parse_structure_exploration,
    build_external_gate_risk_priors,
)
from experiments.main3.run_a3 import (
    STAGE_A3_ARMS,
    STAGE_A3_BUDGETS,
    STAGE_A3_LIMITS,
    STAGE_A3_REGIMES,
    STAGE_A3_SEEDS,
    _build_9b_proxy_labels,
    _eval_against_labels,
    build_a3_arm,
    build_all_a3_priors,
)
from experiments.main3.run_a4 import _extract_wave_and_utility_metrics
from experiments.main3.run_live_gpu import _instrument_policy
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer2.backends.measured import captured_bundle
from system.layer2.backends.wave_replay import WaveSurfaceReplayBackend
from system.runner import audit_trace, run

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "main3" / "vnext-b"
NATURAL_SNAP_DIR = ROOT / "runs" / "acquisition" / "external-natural-v1"

EXT8_TASKS: tuple[str, ...] = (
    "biodex_reaction",
    "esci_exact",
    "fever_supports",
    "fever_refutes",
    "movie_negative",
    "movie_positive",
    "enron_entity",
    "enron_pipeline",
)
STAGE_B_OBJECTIVES: tuple[str, ...] = ("U_bal", "U_hp", "U_hr", "U_htp")
STAGE_B_BUDGETS: tuple[float, ...] = (0.15, 0.30, 0.60, 1.00, 2.00, 3.50)
STAGE_B_LIMITS: tuple[str | float, ...] = ("exhaustive", 0.10, 0.25, 0.50, 1.00, 1.50)
STAGE_B_SEEDS: tuple[int, ...] = (20261211, 20261212, 20261213, 20261214, 20261215)

B1_ARMS: tuple[str, ...] = (
    "V0_vnext_s0_w32",
    "V0b_vnext_s0_same_part",
    "V2_a22_unified_groups",
    "V3_a25_pi15_explore",
    "B0_static_s0_0p8b",
    "B1_static_bm25_0p8b",
    "B2_unibays_two_stage",
    "B3_legacy_joint_s0_only",
)
B2_ARMS: tuple[str, ...] = (
    "W0_vnext_s0_w32",
    "W1_vnext_s0_adaptive_w",
    "W2_vnext_s0_adaptive_w_guarded",
)
B3_NEW_TASKS: tuple[str, ...] = ("esci_exact", "movie_positive")
LENS2_FRACTIONS: tuple[float, ...] = (0.50, 0.75, 0.90)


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
    ):
        p = ROOT / rel
        if p.exists():
            snap_hashes[rel] = _sha256_file(p)
    cells_per_arm = (
        len(EXT8_TASKS)
        * len(STAGE_B_OBJECTIVES)
        * len(STAGE_B_BUDGETS)
        * len(STAGE_B_LIMITS)
        * len(STAGE_B_SEEDS)
    )
    doc = {
        "protocol_version": "main3_vnext_stage_b_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **_git_metadata(),
        "hardware_surface_version": surf.version,
        "artifact_hashes": snap_hashes,
        "semceb_excluded": True,
        "sealed_confirmation_excluded": True,
        "tasks": list(EXT8_TASKS),
        "objectives": list(STAGE_B_OBJECTIVES),
        "budgets": list(STAGE_B_BUDGETS),
        "limits": [str(x) for x in STAGE_B_LIMITS],
        "seeds": list(STAGE_B_SEEDS),
        "cells_per_arm": cells_per_arm,
        "b1_main_matrix": {
            "settlement": "hardware_surface_w32_replay_estimate",
            "arms": list(B1_ARMS),
            "expected_rows": cells_per_arm * len(B1_ARMS),
            "lens2_fractions": list(LENS2_FRACTIONS),
            "lens3_arms": ["V2_a22_unified_groups", "V3_a25_pi15_explore"],
        },
        "b2_wave_ledger": {
            "settlement": "WaveSurfaceReplayBackend_det_surface",
            "arms": list(B2_ARMS),
            "expected_rows": cells_per_arm * len(B2_ARMS),
        },
        "b3_a3_ext2": {
            "tasks": list(B3_NEW_TASKS),
            "regimes": list(STAGE_A3_REGIMES),
            "budgets": list(STAGE_A3_BUDGETS),
            "limits": [x[0] for x in STAGE_A3_LIMITS],
            "seeds": list(STAGE_A3_SEEDS),
            "arms": list(STAGE_A3_ARMS),
            "expected_rows": len(B3_NEW_TASKS)
            * len(STAGE_A3_REGIMES)
            * len(STAGE_A3_BUDGETS)
            * len(STAGE_A3_LIMITS)
            * len(STAGE_A3_SEEDS)
            * len(STAGE_A3_ARMS),
        },
        "statistics": {
            "primary_metric": "equal_weighted_8_task_mean_u_per_m_target",
            "bootstrap_replicates": 1000,
            "bootstrap_seed": 20261213,
            "fdr_method": "benjamini_hochberg_family_alpha_0.05",
        },
    }
    p = out_dir / "frozen_protocol.json"
    p.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return p


def _resolve_limit_b(lim_spec: str | float, m_star: int) -> tuple[int | None, str]:
    if lim_spec == "exhaustive":
        return None, "exhaustive"
    k = max(5, int(round(float(lim_spec) * m_star)))
    return k, f"{float(lim_spec):.2f}"


def build_stage_b_priors(
    cfg: dict[str, Any], surf: HardwareCostSurface
) -> tuple[dict[tuple[str, str], Any], dict[str, ExternalA2Priors], dict[str, dict]]:
    """Build and cache strictly external-cal per-(task, objective) S0 priors + group/gate priors."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_p = OUT_DIR / "stage_b_priors_cache.pkl"
    if cache_p.exists():
        with cache_p.open("rb") as f:
            data = pickle.load(f)
            if (
                data.get("surface_version") == surf.version
                and set(data.get("tasks", ())) == set(EXT8_TASKS)
                and set(data.get("objectives", ())) == set(STAGE_B_OBJECTIVES)
            ):
                return data["s0_by_to"], data["a2_base_by_t"], data["gate_by_t"]

    print("[Stage B] Fitting per-(task, objective) external-cal priors across 8 tasks × 4 weights...", flush=True)
    t0 = time.perf_counter()
    s0_by_to: dict[tuple[str, str], Any] = {}
    for tid in EXT8_TASKS:
        for obj_name in STAGE_B_OBJECTIVES:
            weights = tuple(map(float, cfg["objectives"][obj_name]))
            s0_by_to[tid, obj_name] = fit_external_s0_priors(
                tid, cfg, cost_mode="hardware_surface", surface=surf, weights=weights
            )
    a2_base_by_t = build_all_external_a2_priors(
        EXT8_TASKS, cfg, cost_mode_s0="hardware_surface", surface=surf, cache_path=None
    )
    gate_by_t = build_external_gate_risk_priors(
        EXT8_TASKS, cfg, surface=surf, cache_path=None
    )
    tmp_p = cache_p.with_suffix(".tmp.pkl")
    with tmp_p.open("wb") as f:
        pickle.dump(
            {
                "surface_version": surf.version,
                "tasks": list(EXT8_TASKS),
                "objectives": list(STAGE_B_OBJECTIVES),
                "s0_by_to": s0_by_to,
                "a2_base_by_t": a2_base_by_t,
                "gate_by_t": gate_by_t,
            },
            f,
        )
    tmp_p.replace(cache_p)
    print(f"[Stage B] Priors fitted & cached in {time.perf_counter() - t0:.1f}s", flush=True)
    return s0_by_to, a2_base_by_t, gate_by_t


def build_b1_arm(
    arm_name: str,
    task_id: str,
    n_candidates: int,
    s0_priors,
    a2_priors: ExternalA2Priors,
    gate_priors: dict,
    bundle_rates: dict[str, float],
    surf: HardwareCostSurface,
    cfg: dict[str, Any],
    *,
    limit_k: int | None,
    seed: int,
):
    a1_map = {
        "B0_static_s0_0p8b": "static_s0_0p8b",
        "B1_static_bm25_0p8b": "static_bm25_0p8b",
        "B2_unibays_two_stage": "unibays_two_stage",
        "B3_legacy_joint_s0_only": "legacy_joint_s0_only",
        "V0_vnext_s0_w32": "vnext_s0_only",
    }
    if arm_name in a1_map:
        pol, kw = build_a1_arm(
            a1_map[arm_name],
            task_id,
            n_candidates,
            s0_priors,
            cfg,
            limit=limit_k,
            seed=seed,
        )
        if arm_name == "V0_vnext_s0_w32":
            pol = dc_replace(pol, inner=dc_replace(pol.inner, incremental_index=True))
        return pol, kw

    audit_map = {
        "V0b_vnext_s0_same_part": ("A2.0_same_part", 0.0),
        "V2_a22_unified_groups": ("A2.2_unified", 0.0),
        "V3_a25_pi15_explore": ("A2.5_pi15", 0.05),
    }
    if arm_name in audit_map:
        a_name, alpha = audit_map[arm_name]
        pol, kw, _ = build_audit_arm(
            a_name,
            task_id,
            n_candidates,
            a2_priors,
            gate_priors,
            bundle_rates,
            surf,
            cfg,
            seed=seed,
            wave_size=32,
            alpha=alpha,
        )
        pol = dc_replace(pol, inner=dc_replace(pol.inner, incremental_index=True))
        return pol, kw
    raise ValueError(f"Unknown Stage B.1 arm {arm_name!r}")


# ---------------------------------------------------------------------------
# Per-shard worker state (loads exactly ONE task bundle per shard!)
# ---------------------------------------------------------------------------

_SHARD_CTX: dict[str, Any] = {}


def _init_shard_worker(
    task_id: str,
    obj_name: str,
    cfg: dict[str, Any],
    s0_priors,
    a2_priors_obj: ExternalA2Priors,
    gate_priors: dict,
    include_groups: bool,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    surf = HardwareCostSurface.load()
    fc = feature_costs_for_task(cfg, task_id)
    b, tr = load_external_natural_bundle(
        task_id,
        split="test",
        cost_mode="hardware_surface",
        surface=surf,
        feature_costs=fc,
        include_groups=include_groups,
    )
    c08 = fsum(a.cost for a in b.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    known = {cid: int(y) for cid, y in tr.labels.items() if y is not None}
    m_star = sum(1 for y in known.values() if y == 1)
    weights = tuple(map(float, cfg["objectives"][obj_name]))
    s0_cal_map = precompute_offline_s0_cal(b, weights) if include_groups else {}

    _SHARD_CTX.clear()
    _SHARD_CTX.update(
        task_id=task_id,
        obj_name=obj_name,
        weights=weights,
        cfg=cfg,
        surf=surf,
        bundle=b,
        truth=tr,
        known=known,
        c08=c08,
        m_star=m_star,
        rates_dict=dict(b.rates),
        s0_priors=s0_priors,
        a2_priors=a2_priors_obj,
        gate_priors=gate_priors,
        s0_cal_map=s0_cal_map,
    )


def _extract_b1_row(
    outcome,
    bundle,
    known: dict[str, int],
    m_star: int,
    contract: QueryContract,
    sched_cpu_sec: float,
) -> dict[str, Any]:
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

    calls_s0 = calls_s1 = calls_s2 = 0
    c_08 = c_2 = c_4 = c_9 = 0
    aux_cost = 0.0
    for w in outcome.traces:
        for _ak, ac in w.auxiliary_charges:
            aux_cost += float(ac)
        for a in w.dispatched:
            if a.kind == "S0":
                calls_s0 += 1
            elif a.kind == "S1":
                calls_s1 += 1
            elif a.kind == "S2":
                calls_s2 += 1
            if a.tier == "tdec_0p8b":
                c_08 += 1
            elif a.tier == "tdec_2b":
                c_2 += 1
            elif a.tier == "tdec_4b":
                c_4 += 1
            elif a.tier == "tdec_9b":
                c_9 += 1

    part_info = parse_partition_selection(outcome) or {}
    exp_info = _parse_structure_exploration(outcome) or {}
    overspend = max(0.0, float(outcome.cost) - float(contract.budget))

    return {
        "n_total": len(bundle.candidates),
        "n_known": len(known),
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
        "cost": round(float(outcome.cost), 6),
        "budget": round(float(contract.budget), 6),
        "budget_util": round(float(outcome.cost) / float(contract.budget), 6)
        if contract.budget > 1e-12
        else 0.0,
        "aux_feature_cost": round(aux_cost, 6),
        "overspend": round(overspend, 6),
        "audit_ok": True,
        "stop_reason": str(outcome.stop_reason),
        "waves": len(outcome.traces),
        "unfulfilled_commitments": len(outcome.unfulfilled),
        "calls_s0": calls_s0,
        "calls_s1": calls_s1,
        "calls_s2": calls_s2,
        "calls_0p8b": c_08,
        "calls_2b": c_2,
        "calls_4b": c_4,
        "calls_9b": c_9,
        "selected_partition": str(part_info.get("chosen_name", "")),
        "feature_state": str(part_info.get("feature_access", "")),
        "explore_cost_sec": round(float(exp_info.get("explore_cost_sec", 0.0)), 6),
        "explore_overspend_sec": round(float(exp_info.get("explore_overspend_sec", 0.0)), 6),
        "scheduler_cpu_sec": round(float(sched_cpu_sec), 6),
    }


def _run_b1_cell(cell: tuple[float, str | float, int]):
    b_mult, lim_spec, seed = cell
    ctx = _SHARD_CTX
    tid = ctx["task_id"]
    obj_name = ctx["obj_name"]
    weights = ctx["weights"]
    b = ctx["bundle"]
    tr = ctx["truth"]
    known = ctx["known"]
    m_star = ctx["m_star"]
    budget = float(b_mult) * float(ctx["c08"])
    limit_k, lim_lbl = _resolve_limit_b(lim_spec, m_star)

    contract = QueryContract(
        budget=budget,
        limit=limit_k,
        weights=weights,
        wave_size=32,
        allow_prior=False,
    )

    run_rows: list[dict[str, Any]] = []
    lens2_rows: list[dict[str, Any]] = []
    lens3_rows: list[dict[str, Any]] = []

    curves_by_arm: dict[str, list[tuple[int, float, float]]] = {}
    u_ref_v0 = float("nan")

    for arm in B1_ARMS:
        pol, kw = build_b1_arm(
            arm,
            tid,
            len(b.candidates),
            ctx["s0_priors"],
            ctx["a2_priors"],
            ctx["gate_priors"],
            ctx["rates_dict"],
            ctx["surf"],
            ctx["cfg"],
            limit_k=limit_k,
            seed=seed,
        )
        timer = _instrument_policy(pol)
        out = run(contract, pol, b, **kw)
        audit_trace(out, b, curves=kw.get("curves"))

        row = _extract_b1_row(out, b, known, m_star, contract, timer.cpu_sec)
        row.update(
            subexperiment="B.1",
            task_id=tid,
            objective=obj_name,
            budget_mult=float(b_mult),
            limit_ratio=lim_lbl,
            limit_k=-1 if limit_k is None else int(limit_k),
            seed=int(seed),
            arm=arm,
        )
        run_rows.append(row)

        w_curve = extract_wave_utility_curve(out, b, tr, contract)
        curves_by_arm[arm] = w_curve
        if arm == "V0_vnext_s0_w32":
            u_ref_v0 = float(row["u_norm"])

        if arm in ("V2_a22_unified_groups", "V3_a25_pi15_explore"):
            # Compute explore/pilot overhead cleanly for Lens 3 NetSaving
            if arm == "V3_a25_pi15_explore":
                exp_or_pilot = float(row["explore_cost_sec"])
            else:
                # For A2.2, pilot calls are tagged by pilot reasons in trace
                act_map = {a.key: a for a in b.actions}
                exp_or_pilot = fsum(
                    float(act_map[a.key].cost)
                    for w in out.traces
                    if "pilot" in str(w.reason).lower()
                    for a in w.dispatched
                )
            ledger = compute_group_saving_ledger(
                out,
                b,
                tr,
                ctx["s0_cal_map"],
                contract,
                explore_or_pilot_cost_sec=exp_or_pilot,
            )
            for s_key, pref in (("S1", "s1"), ("S2", "s2"), ("S1+S2", "all")):
                gross_s = float(ledger[f"{pref}_gross_saving_sec"])
                net_s = (
                    float(ledger["all_net_saving_sec"])
                    if pref == "all"
                    else gross_s
                )
                lens3_rows.append(
                    {
                        "task_id": tid,
                        "objective": obj_name,
                        "budget_mult": float(b_mult),
                        "limit_ratio": lim_lbl,
                        "limit_k": -1 if limit_k is None else int(limit_k),
                        "seed": int(seed),
                        "arm": arm,
                        "structure_slice": s_key,
                        "n_groups": int(ledger[f"{pref}_n_groups"]),
                        "k_closed": int(ledger[f"{pref}_n_closed"]),
                        "d_verified": int(ledger[f"{pref}_n_verified"]),
                        "d_unfulfilled": int(ledger[f"{pref}_n_unfulfilled"]),
                        "c_direct_s0_sec": float(ledger[f"{pref}_c_direct_s0_sec"]),
                        "c_group_sec": float(ledger[f"{pref}_c_group_sec"]),
                        "c_fallback_sec": float(ledger[f"{pref}_c_fallback_sec"]),
                        "gross_saving_sec": gross_s,
                        "net_saving_sec": net_s,
                        "explore_or_pilot_cost_sec": float(ledger["explore_or_pilot_cost_sec"])
                        if pref == "all"
                        else 0.0,
                        "lost_s0_tp": int(ledger[f"{pref}_lost_s0_tp"]),
                        "avoided_s0_fp": int(ledger[f"{pref}_avoided_s0_fp"]),
                        "cf_gold_u_delta": float(ledger[f"{pref}_cf_gold_u_delta"]),
                        "final_u_norm": row["u_norm"],
                    }
                )

    for arm, w_curve in curves_by_arm.items():
        for rec in compute_cost_to_target(w_curve, u_ref_v0, fractions=LENS2_FRACTIONS):
            lens2_rows.append(
                {
                    "task_id": tid,
                    "objective": obj_name,
                    "budget_mult": float(b_mult),
                    "limit_ratio": lim_lbl,
                    "limit_k": -1 if limit_k is None else int(limit_k),
                    "seed": int(seed),
                    "arm": arm,
                    "ref_arm": "V0_vnext_s0_w32",
                    **rec,
                }
            )
    return run_rows, lens2_rows, lens3_rows


def _run_b2_cell(cell: tuple[float, str | float, int]) -> list[dict[str, Any]]:
    b_mult, lim_spec, seed = cell
    ctx = _SHARD_CTX
    tid = ctx["task_id"]
    obj_name = ctx["obj_name"]
    weights = ctx["weights"]
    b = ctx["bundle"]
    tr = ctx["truth"]
    m_star = ctx["m_star"]
    surf = ctx["surf"]
    budget = float(b_mult) * float(ctx["c08"])
    limit_k, lim_lbl = _resolve_limit_b(lim_spec, m_star)

    out_rows: list[dict[str, Any]] = []
    for arm in B2_ARMS:
        pol, kw = build_a1_arm(
            "vnext_s0_only",
            tid,
            len(b.candidates),
            ctx["s0_priors"],
            ctx["cfg"],
            limit=limit_k,
            seed=seed,
        )
        if arm == "W0_vnext_s0_w32":
            w_c = 32
            inner = dc_replace(
                pol.inner,
                max_actions_per_wave=32,
                incremental_index=True,
                adaptive_wave_sizes=(),
                cost_surface=surf,
                tail_guard_mode="none",
            )
        elif arm == "W1_vnext_s0_adaptive_w":
            w_c = 64
            inner = dc_replace(
                pol.inner,
                max_actions_per_wave=64,
                incremental_index=True,
                adaptive_wave_sizes=(1, 4, 8, 16, 32, 64),
                cost_surface=surf,
                tail_guard_mode="none",
            )
        elif arm == "W2_vnext_s0_adaptive_w_guarded":
            w_c = 64
            inner = dc_replace(
                pol.inner,
                max_actions_per_wave=64,
                incremental_index=True,
                adaptive_wave_sizes=(1, 4, 8, 16, 32, 64),
                cost_surface=surf,
                tail_guard_mode="adaptive_drift",
            )
        else:
            raise ValueError(arm)
        pol = dc_replace(pol, inner=inner)
        contract = QueryContract(
            budget=budget,
            limit=limit_k,
            weights=weights,
            wave_size=w_c,
            allow_prior=False,
        )
        be = WaveSurfaceReplayBackend(b, surf, seed=seed, noise_label="det_surface")
        timer = _instrument_policy(pol)
        out = run(contract, pol, b, backend=be, **kw)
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
            subexperiment="B.2",
            task_id=tid,
            objective=obj_name,
            budget_mult=float(b_mult),
            limit_ratio=lim_lbl,
            limit_k=-1 if limit_k is None else int(limit_k),
            seed=int(seed),
            arm=arm,
            contract_wave_size=w_c,
        )
        out_rows.append(row)
    return out_rows


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False)
    tmp.replace(path)


def run_b1(cfg: dict[str, Any], surf: HardwareCostSurface, workers: int) -> None:
    s0_by_to, a2_base_by_t, gate_by_t = build_stage_b_priors(cfg, surf)
    cells = [
        (b_m, lim, sd)
        for b_m in STAGE_B_BUDGETS
        for lim in STAGE_B_LIMITS
        for sd in STAGE_B_SEEDS
    ]
    ctx_mp = multiprocessing.get_context("spawn")
    t_all = time.perf_counter()

    shard_dir = OUT_DIR / "shards" / "b1"
    l2_dir = OUT_DIR / "shards" / "b1_lens2"
    l3_dir = OUT_DIR / "shards" / "b1_lens3"
    expected_shard_rows = len(cells) * len(B1_ARMS)

    for tid in EXT8_TASKS:
        # Cap workers on huge esci_exact to keep RAM comfortably bounded
        w_eff = min(workers, 18 if tid == "esci_exact" else workers)
        for obj_name in STAGE_B_OBJECTIVES:
            s_path = shard_dir / f"{tid}__{obj_name}.csv"
            l2_path = l2_dir / f"{tid}__{obj_name}.csv"
            l3_path = l3_dir / f"{tid}__{obj_name}.csv"
            if s_path.exists() and l2_path.exists() and l3_path.exists():
                n_prev = sum(1 for _ in s_path.open()) - 1
                if n_prev == expected_shard_rows:
                    print(f"[B.1] Skip completed shard {tid}__{obj_name} ({n_prev} rows)", flush=True)
                    continue

            t0 = time.perf_counter()
            s0_p = s0_by_to[tid, obj_name]
            a2_obj = dc_replace(a2_base_by_t[tid], s0_priors=s0_p)
            r_all: list[dict[str, Any]] = []
            l2_all: list[dict[str, Any]] = []
            l3_all: list[dict[str, Any]] = []
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=w_eff,
                mp_context=ctx_mp,
                initializer=_init_shard_worker,
                initargs=(tid, obj_name, cfg, s0_p, a2_obj, gate_by_t[tid], True),
            ) as pool:
                for rr, l2r, l3r in pool.map(_run_b1_cell, cells):
                    r_all.extend(rr)
                    l2_all.extend(l2r)
                    l3_all.extend(l3r)
            _atomic_csv(pd.DataFrame(r_all), s_path)
            _atomic_csv(pd.DataFrame(l2_all), l2_path)
            _atomic_csv(pd.DataFrame(l3_all), l3_path)
            print(
                f"[B.1] Finished {tid:16s} {obj_name:5s}: {len(r_all)} runs, "
                f"lens2={len(l2_all)}, lens3={len(l3_all)} in {time.perf_counter() - t0:.1f}s "
                f"(elapsed {time.perf_counter() - t_all:.1f}s)",
                flush=True,
            )

    # Concatenate all 32 shards cleanly
    df_runs = pd.concat(
        [pd.read_csv(shard_dir / f"{tid}__{obj}.csv") for tid in EXT8_TASKS for obj in STAGE_B_OBJECTIVES],
        ignore_index=True,
    )
    df_l2 = pd.concat(
        [pd.read_csv(l2_dir / f"{tid}__{obj}.csv") for tid in EXT8_TASKS for obj in STAGE_B_OBJECTIVES],
        ignore_index=True,
    )
    df_l3 = pd.concat(
        [pd.read_csv(l3_dir / f"{tid}__{obj}.csv") for tid in EXT8_TASKS for obj in STAGE_B_OBJECTIVES],
        ignore_index=True,
    )
    _atomic_csv(df_runs, OUT_DIR / "stage_b1_runs.csv")
    _atomic_csv(df_l2, OUT_DIR / "stage_b1_lens2.csv")
    _atomic_csv(df_l3, OUT_DIR / "stage_b1_lens3.csv")
    print(
        f"[B.1] ALL COMPLETE! {len(df_runs)} trajectories (audit_ok={int(df_runs['audit_ok'].sum())}/{len(df_runs)}, "
        f"overspend>1e-6={int((df_runs['overspend'] > 1e-6).sum())})",
        flush=True,
    )


def run_b2(cfg: dict[str, Any], surf: HardwareCostSurface, workers: int) -> None:
    s0_by_to, a2_base_by_t, gate_by_t = build_stage_b_priors(cfg, surf)
    cells = [
        (b_m, lim, sd)
        for b_m in STAGE_B_BUDGETS
        for lim in STAGE_B_LIMITS
        for sd in STAGE_B_SEEDS
    ]
    ctx_mp = multiprocessing.get_context("spawn")
    t_all = time.perf_counter()
    shard_dir = OUT_DIR / "shards" / "b2"
    expected_shard_rows = len(cells) * len(B2_ARMS)

    for tid in EXT8_TASKS:
        w_eff = min(workers, 18 if tid == "esci_exact" else workers)
        for obj_name in STAGE_B_OBJECTIVES:
            s_path = shard_dir / f"{tid}__{obj_name}.csv"
            if s_path.exists():
                n_prev = sum(1 for _ in s_path.open()) - 1
                if n_prev == expected_shard_rows:
                    print(f"[B.2] Skip completed shard {tid}__{obj_name} ({n_prev} rows)", flush=True)
                    continue
            t0 = time.perf_counter()
            s0_p = s0_by_to[tid, obj_name]
            a2_obj = dc_replace(a2_base_by_t[tid], s0_priors=s0_p)
            r_all: list[dict[str, Any]] = []
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=w_eff,
                mp_context=ctx_mp,
                initializer=_init_shard_worker,
                initargs=(tid, obj_name, cfg, s0_p, a2_obj, gate_by_t[tid], False),
            ) as pool:
                for rr in pool.map(_run_b2_cell, cells):
                    r_all.extend(rr)
            _atomic_csv(pd.DataFrame(r_all), s_path)
            print(
                f"[B.2] Finished {tid:16s} {obj_name:5s}: {len(r_all)} wave-ledger runs in "
                f"{time.perf_counter() - t0:.1f}s (elapsed {time.perf_counter() - t_all:.1f}s)",
                flush=True,
            )

    df_b2 = pd.concat(
        [pd.read_csv(shard_dir / f"{tid}__{obj}.csv") for tid in EXT8_TASKS for obj in STAGE_B_OBJECTIVES],
        ignore_index=True,
    )
    _atomic_csv(df_b2, OUT_DIR / "stage_b2_wave_runs.csv")
    print(
        f"[B.2] ALL COMPLETE! {len(df_b2)} wave-ledger trajectories (audit_ok={int(df_b2['audit_ok'].sum())}/{len(df_b2)})",
        flush=True,
    )


def _run_b3_job(job_args: tuple) -> dict[str, Any]:
    tid, reg, b_m, lim_lbl, lim_ratio, sd, arm, cfg, priors = job_args
    os.environ["OMP_NUM_THREADS"] = "1"
    surf = HardwareCostSurface.load()
    fc = feature_costs_for_task(cfg, tid)
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    b, tr = load_external_natural_bundle(
        tid,
        split="test",
        cost_mode="hardware_surface",
        surface=surf,
        feature_costs=fc,
        include_groups=True,
    )
    # Apply regime-specific Platt calibration onto bundle (matches run_a3.py!)
    b_reg = dc_replace(b, calibration=priors.platt_calibration)
    c08 = fsum(a.cost for a in b.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    known = {cid: int(y) for cid, y in tr.labels.items() if y is not None}
    m_star = sum(1 for y in known.values() if y == 1)
    limit_k = None if lim_ratio is None else max(5, int(round(float(lim_ratio) * m_star)))
    budget = float(b_m) * c08

    y_fixed9b, y_cal9b = _build_9b_proxy_labels(b, set(known), weights)
    pol, kw, _ = build_a3_arm(
        arm, tid, len(b.candidates), priors, surf, cfg, seed=sd, wave_size=32
    )
    # Enable incremental_index on inner VNextGroupPolicy (exact parity, fast on esci_exact!)
    if hasattr(pol, "inner"):
        if hasattr(pol.inner, "incremental_index"):
            pol = dc_replace(pol, inner=dc_replace(pol.inner, incremental_index=True))
        elif hasattr(pol.inner, "inner") and hasattr(pol.inner.inner, "incremental_index"):
            pol = dc_replace(
                pol,
                inner=dc_replace(
                    pol.inner,
                    inner=dc_replace(pol.inner.inner, incremental_index=True),
                ),
            )
    contract = QueryContract(budget=budget, limit=limit_k, weights=weights, wave_size=32, allow_prior=False)
    out = run(contract, pol, b_reg, **kw)
    audit_trace(out, b_reg, curves=kw.get("curves"))

    _ug, g_unorm, _mg, g_tp, g_fp, _pg, _rg = _eval_against_labels(
        out.returned, known, limit_k, weights
    )
    _up9, p9_unorm, _mp9, _tp9, _fp9, _pp9, _rp9 = _eval_against_labels(
        out.returned, y_fixed9b, limit_k, weights
    )
    _uc9, c9_unorm, _mc9, _tc9, _fc9, _pc9, _rc9 = _eval_against_labels(
        out.returned, y_cal9b, limit_k, weights
    )
    return {
        "task_id": tid,
        "regime": reg,
        "budget_mult": float(b_m),
        "limit_label": lim_lbl,
        "limit_k": -1 if limit_k is None else int(limit_k),
        "seed": int(sd),
        "arm": arm,
        "u_norm_gold": round(float(g_unorm), 6),
        "u_norm_9b": round(float(p9_unorm), 6),
        "u_norm_9b_cal": round(float(c9_unorm), 6),
        "tp_gold": int(g_tp),
        "fp_gold": int(g_fp),
        "returned_count": len(out.returned),
        "cost": round(float(out.cost), 6),
        "budget": round(float(budget), 6),
        "overspend": round(max(0.0, float(out.cost) - float(budget)), 6),
        "audit_ok": True,
        "stop_reason": str(out.stop_reason),
    }


def run_b3(cfg: dict[str, Any], surf: HardwareCostSurface, workers: int) -> pd.DataFrame:
    out_csv = OUT_DIR / "stage_b3_a3_ext2_runs.csv"
    t0 = time.perf_counter()
    priors_map = build_all_a3_priors(
        B3_NEW_TASKS, STAGE_A3_REGIMES, cfg, surface=surf, cache_path=OUT_DIR / "b3_a3_priors_cache.pkl"
    )
    jobs = [
        (tid, reg, b_m, lim_lbl, lim_ratio, sd, arm, cfg, priors_map[tid, reg])
        for tid in B3_NEW_TASKS
        for reg in STAGE_A3_REGIMES
        for b_m in STAGE_A3_BUDGETS
        for lim_lbl, lim_ratio in STAGE_A3_LIMITS
        for sd in STAGE_A3_SEEDS
        for arm in STAGE_A3_ARMS
    ]
    print(f"[B.3] Running {len(jobs)} Stage A3 completeness trajectories on esci_exact & movie_positive...", flush=True)
    ctx_mp = multiprocessing.get_context("spawn")
    rows: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(workers, 16), mp_context=ctx_mp) as pool:
        for i, row in enumerate(pool.map(_run_b3_job, jobs), 1):
            rows.append(row)
            if i % 48 == 0 or i == len(jobs):
                print(f"[B.3] {i}/{len(jobs)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    _atomic_csv(df, out_csv)
    print(f"[B.3] Complete! {len(df)} rows, audit_ok={int(df['audit_ok'].sum())}/{len(df)}", flush=True)
    return df


# ---------------------------------------------------------------------------
# Statistical Analysis (Paired 5-seed Mean/SD + 1000-rep Cluster Bootstrap + Family BH-FDR)
# ---------------------------------------------------------------------------


def _compute_paired_contrasts(
    df: pd.DataFrame,
    *,
    baseline_arm: str,
    compare_arms: list[str],
    group_cols: list[str],
    pair_keys: list[str],
    metric_col: str = "u_norm",
    n_boot: int = 1000,
    seed: int = 20261213,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    intervals: list[Interval] = []
    grouped = list(df.groupby(group_cols, dropna=False)) if group_cols else [((), df)]
    cell_keys = [k for k in pair_keys if k != "seed"]

    for g_key, sub in grouped:
        g_dict = (
            dict(zip(group_cols, g_key if isinstance(g_key, tuple) else (g_key,), strict=True))
            if group_cols
            else {}
        )
        base = sub.loc[sub["arm"] == baseline_arm, [*pair_keys, metric_col, "u_per_item", "utility", "cost", "quota_recall"]]
        for arm in compare_arms:
            if arm == baseline_arm:
                continue
            other = sub.loc[sub["arm"] == arm, [*pair_keys, metric_col, "u_per_item", "utility", "cost", "quota_recall"]]
            merged = other.merge(
                base, on=pair_keys, how="outer", validate="one_to_one", indicator=True, suffixes=("_arm", "_base")
            )
            if merged.empty or not merged["_merge"].eq("both").all():
                raise ValueError(f"Unpaired runs for {arm} vs {baseline_arm} in {g_dict}")
            merged["diff"] = merged[f"{metric_col}_arm"] - merged[f"{metric_col}_base"]
            by_cell = merged.groupby(cell_keys, as_index=False).agg(
                arm_u=(f"{metric_col}_arm", "mean"),
                base_u=(f"{metric_col}_base", "mean"),
                arm_upi=("u_per_item_arm", "mean"),
                base_upi=("u_per_item_base", "mean"),
                arm_cost=("cost_arm", "mean"),
                base_cost=("cost_base", "mean"),
                arm_qr=("quota_recall_arm", "mean"),
                base_qr=("quota_recall_base", "mean"),
                arm_seed_sd=(f"{metric_col}_arm", "std"),
                paired_seed_sd=("diff", "std"),
            )
            by_task = by_cell.groupby("task_id", as_index=False).mean(numeric_only=True)
            diffs = by_task["arm_u"].to_numpy() - by_task["base_u"].to_numpy()
            iv = paired_cluster_bootstrap(
                by_task["task_id"].to_numpy(),
                by_task["arm_u"].to_numpy(),
                by_task["base_u"].to_numpy(),
                n_boot=n_boot,
                alpha=0.05,
                seed=seed,
            )
            intervals.append(iv)
            rows.append(
                {
                    **g_dict,
                    "arm": arm,
                    "baseline": baseline_arm,
                    "n_tasks": len(by_task),
                    "arm_u_norm": round(float(by_task["arm_u"].mean()), 6),
                    "base_u_norm": round(float(by_task["base_u"].mean()), 6),
                    "delta_u_norm": round(float(iv.difference), 6),
                    "ci_low": round(float(iv.low), 6),
                    "ci_high": round(float(iv.high), 6),
                    "p_value": round(float(iv.p), 6),
                    "mean_seed_sd": round(float(by_task["arm_seed_sd"].mean()), 6),
                    "mean_paired_seed_sd": round(float(by_task["paired_seed_sd"].mean()), 6),
                    "delta_u_per_item": round(float((by_task["arm_upi"] - by_task["base_upi"]).mean()), 6),
                    "delta_cost": round(float((by_task["arm_cost"] - by_task["base_cost"]).mean()), 6),
                    "delta_quota_recall": round(float((by_task["arm_qr"] - by_task["base_qr"]).mean()), 6),
                    "task_wins": int(np.sum(diffs > 1e-9)),
                    "task_ties": int(np.sum(np.abs(diffs) <= 1e-9)),
                    "task_losses": int(np.sum(diffs < -1e-9)),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["bh_sig_within_table"] = bh_with_ci(intervals, alpha=0.05)
    return out


def _apply_family_bh(tables: list[pd.DataFrame], alpha: float = 0.05) -> list[pd.DataFrame]:
    ivs = [
        Interval(float(r.delta_u_norm), float(r.ci_low), float(r.ci_high), float(r.p_value), 0)
        for t in tables
        for r in t.itertuples()
    ]
    flags = iter(bh_with_ci(ivs, alpha=alpha) if ivs else [])
    res = []
    for t in tables:
        tc = t.copy()
        if not tc.empty:
            tc["bh_significant"] = [next(flags) for _ in range(len(tc))]
        res.append(tc)
    return res


def analyze_stage_b() -> None:
    summ_dir = OUT_DIR / "summary"
    summ_dir.mkdir(parents=True, exist_ok=True)
    pair_keys = ["task_id", "objective", "budget_mult", "limit_ratio", "limit_k", "seed"]

    # 1. Stage B.1 analysis
    b1_path = OUT_DIR / "stage_b1_runs.csv"
    if b1_path.exists():
        df1 = pd.read_csv(b1_path)
        df1["query_mode"] = np.where(df1["limit_ratio"] == "exhaustive", "exhaustive", "limit_k")

        # Contrast family 1: V0_vnext_s0_w32 vs each baseline & mechanism arm by (objective, query_mode, budget_mult)
        t_vs_v0 = _compute_paired_contrasts(
            df1,
            baseline_arm="V0_vnext_s0_w32",
            compare_arms=[a for a in B1_ARMS if a != "V0_vnext_s0_w32"],
            group_cols=["objective", "query_mode", "budget_mult"],
            pair_keys=pair_keys,
        )
        # Contrast family 2: V0_vnext_s0_w32 overall vs baselines by (objective, limit_ratio)
        t_by_lim = _compute_paired_contrasts(
            df1,
            baseline_arm="V0_vnext_s0_w32",
            compare_arms=[a for a in B1_ARMS if a != "V0_vnext_s0_w32"],
            group_cols=["objective", "limit_ratio"],
            pair_keys=pair_keys,
        )
        # Contrast family 3: Orthogonal attribution (V2 vs V0b, V3 vs V2, V0b vs V0)
        t_v2_vs_v0b = _compute_paired_contrasts(
            df1,
            baseline_arm="V0b_vnext_s0_same_part",
            compare_arms=["V2_a22_unified_groups", "V3_a25_pi15_explore"],
            group_cols=["objective", "query_mode", "budget_mult"],
            pair_keys=pair_keys,
        )
        t_v3_vs_v2 = _compute_paired_contrasts(
            df1,
            baseline_arm="V2_a22_unified_groups",
            compare_arms=["V3_a25_pi15_explore"],
            group_cols=["objective", "query_mode", "budget_mult"],
            pair_keys=pair_keys,
        )
        t_vs_v0, t_by_lim, t_v2_vs_v0b, t_v3_vs_v2 = _apply_family_bh(
            [t_vs_v0, t_by_lim, t_v2_vs_v0b, t_v3_vs_v2], alpha=0.05
        )
        t_vs_v0.to_csv(summ_dir / "b1_contrasts_vs_v0.csv", index=False)
        t_by_lim.to_csv(summ_dir / "b1_contrasts_by_limit.csv", index=False)
        pd.concat([t_v2_vs_v0b, t_v3_vs_v2], ignore_index=True).to_csv(
            summ_dir / "b1_orthogonal_attribution.csv", index=False
        )

        # Overall 8-task equal-weighted matrix by (objective, query_mode, budget_mult, arm)
        bt = df1.groupby(["objective", "query_mode", "budget_mult", "arm", "task_id"], as_index=False)[
            ["u_norm", "u_per_item", "precision", "quota_recall", "cost", "budget_util", "calls_s1", "calls_s2", "scheduler_cpu_sec"]
        ].mean()
        ov = bt.groupby(["objective", "query_mode", "budget_mult", "arm"], as_index=False).mean(numeric_only=True)
        ov.to_csv(summ_dir / "b1_overall_curves.csv", index=False)

        # Per-task summary (averaged across 5 seeds, split by objective & query_mode)
        by_t = df1.groupby(["task_id", "objective", "query_mode", "arm"], as_index=False)[
            ["u_norm", "precision", "quota_recall", "cost", "budget_util", "calls_s1", "calls_s2"]
        ].mean()
        by_t.to_csv(summ_dir / "b1_by_task_overview.csv", index=False)

        # Reversed predicate pairs summary
        rev = df1[df1["task_id"].isin(["fever_supports", "fever_refutes", "movie_positive", "movie_negative"])]
        rev_s = rev.groupby(["task_id", "objective", "query_mode", "budget_mult", "arm"], as_index=False)["u_norm"].mean()
        rev_s.to_csv(summ_dir / "b1_reversed_pairs.csv", index=False)

    # 2. Lens 2 summary
    l2_path = OUT_DIR / "stage_b1_lens2.csv"
    if l2_path.exists():
        dl2 = pd.read_csv(l2_path)
        valid_l2 = dl2[dl2["u_target"].notna()].copy()
        valid_l2["query_mode"] = np.where(valid_l2["limit_ratio"] == "exhaustive", "exhaustive", "limit_k")
        l2_sum = (
            valid_l2.groupby(["objective", "query_mode", "target_frac", "arm"], as_index=False)
            .agg(
                valid_cells=("u_target", "count"),
                reached_first_rate=("reached_first", "mean"),
                reached_sustained_rate=("reached_sustained", "mean"),
                rollback_rate=("rolled_back", "mean"),
                median_first_cost_sec=("first_hit_cost_sec", "median"),
                mean_sustained_cost_sec=("sustained_hit_cost_sec", "mean"),
            )
        )
        l2_sum.to_csv(summ_dir / "b1_lens2_summary.csv", index=False)

    # 3. Lens 3 summary
    l3_path = OUT_DIR / "stage_b1_lens3.csv"
    if l3_path.exists():
        dl3 = pd.read_csv(l3_path)
        l3_sum = (
            dl3.groupby(["task_id", "arm", "structure_slice"], as_index=False)
            .agg(
                n_cells=("n_groups", "count"),
                active_cells=("n_groups", lambda s: int((s > 0).sum())),
                mean_groups=("n_groups", "mean"),
                total_k_closed=("k_closed", "sum"),
                total_d_verified=("d_verified", "sum"),
                total_d_unfulfilled=("d_unfulfilled", "sum"),
                mean_direct_s0_equiv_sec=("c_direct_s0_sec", "mean"),
                mean_gross_saving_sec=("gross_saving_sec", "mean"),
                mean_net_saving_sec=("net_saving_sec", "mean"),
                total_lost_s0_tp=("lost_s0_tp", "sum"),
                total_avoided_s0_fp=("avoided_s0_fp", "sum"),
                mean_cf_gold_u_delta=("cf_gold_u_delta", "mean"),
            )
        )
        l3_sum["agg_net_saving_ratio"] = np.where(
            l3_sum["mean_direct_s0_equiv_sec"] > 1e-9,
            l3_sum["mean_net_saving_sec"] / l3_sum["mean_direct_s0_equiv_sec"],
            np.nan,
        )
        l3_sum.to_csv(summ_dir / "b1_lens3_summary.csv", index=False)

    # 4. Stage B.2 Wave-Ledger Contrasts
    b2_path = OUT_DIR / "stage_b2_wave_runs.csv"
    if b2_path.exists():
        df2 = pd.read_csv(b2_path)
        df2["query_mode"] = np.where(df2["limit_ratio"] == "exhaustive", "exhaustive", "limit_k")
        t_b2 = _compute_paired_contrasts(
            df2,
            baseline_arm="W0_vnext_s0_w32",
            compare_arms=["W1_vnext_s0_adaptive_w", "W2_vnext_s0_adaptive_w_guarded"],
            group_cols=["objective", "query_mode", "budget_mult"],
            pair_keys=pair_keys,
        )
        (t_b2,) = _apply_family_bh([t_b2], alpha=0.05)
        t_b2.to_csv(summ_dir / "b2_wave_contrasts.csv", index=False)

        b2_safe = (
            df2.groupby(["objective", "query_mode", "arm"], as_index=False)
            .agg(
                n_runs=("u_norm", "count"),
                u_norm=("u_norm", "mean"),
                overspend_rate=("actual_wallclock_overspend", "mean"),
                mean_overspend_sec=("actual_overspend_card_sec", "mean"),
                max_overspend_sec=("actual_overspend_card_sec", "max"),
                mean_batch_size=("mean_batch_size", "mean"),
                feedback_delay_mean_calls=("feedback_delay_mean_calls", "mean"),
                throughput_calls_per_sec=("throughput_calls_per_sec", "mean"),
                budget_util=("budget_util", "mean"),
            )
        )
        b2_safe.to_csv(summ_dir / "b2_wave_safety_summary.csv", index=False)

    # 5. Stage B.3 combined 8-task A3 completeness table (read-only merge with vnext-a3)
    b3_path = OUT_DIR / "stage_b3_a3_ext2_runs.csv"
    a3_hist = ROOT / "runs" / "main3" / "vnext-a3" / "stage_a3_runs.csv"
    if b3_path.exists() and a3_hist.exists():
        d_new = pd.read_csv(b3_path)
        d_old = pd.read_csv(a3_hist).rename(
            columns={"cost_sec": "cost", "overspend_sec": "overspend"}
        )
        common_cols = ["task_id", "regime", "budget_mult", "limit_label", "seed", "arm", "u_norm_gold", "u_norm_9b", "cost", "overspend", "audit_ok"]
        d_comb = pd.concat([d_old[common_cols], d_new[common_cols]], ignore_index=True)
        d_comb.groupby(["regime", "limit_label", "budget_mult", "arm"], as_index=False).agg(
            n_tasks=("task_id", "nunique"),
            u_norm_gold=("u_norm_gold", "mean"),
            u_norm_9b=("u_norm_9b", "mean"),
            cost=("cost", "mean"),
        ).to_csv(summ_dir / "b3_a3_ext8_combined.csv", index=False)

    print(f"[Stage B] Statistical summaries written to {summ_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Main 3 vNext Stage B full development regression.")
    parser.add_argument(
        "--mode",
        choices=("b1", "b2", "b3", "analyze", "all"),
        default="all",
    )
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()

    guard_sealed_paths([OUT_DIR, NATURAL_SNAP_DIR])
    cfg = load_config()
    surf = HardwareCostSurface.load()
    save_frozen_protocol(OUT_DIR, surf)

    if args.mode in ("b1", "all"):
        run_b1(cfg, surf, workers=args.workers)
    if args.mode in ("b2", "all"):
        run_b2(cfg, surf, workers=args.workers)
    if args.mode in ("b3", "all"):
        run_b3(cfg, surf, workers=args.workers)
    if args.mode in ("analyze", "all"):
        analyze_stage_b()


if __name__ == "__main__":
    main()
