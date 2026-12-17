"""Main 3 vNext Stage A2.4 / A2.5: S0-first paired structure exploration & gate calibration.

Implements `docs/experiments/main3/vnext-optimization-plan.md` §3.4 & §4.2:
- `A2.0_s0_only`: vNext multi-tier S0 baseline (partition + escalation, groups disabled).
- `A2.2_hw_prescreen`: Stage A2.2 hardware-surface pre-screen, group-first pilot, fixed gates.
- `A2.4_fixed_gate`: S0-first paired exploration under `C_explore <= alpha * B`, reuses paid S0,
  updates bucket selectivity & fixed-gate branch frequencies, disables paired disagreement risk updates.
- `A2.4b_risk_fixed_gate`: Ablation sharing the exact `alpha` exploration prefix with `A2.4` and `A2.5`,
  enabling paired S0-disagreement shrinkage risk estimation & risk-based exit while keeping fixed gates.
- `A2.5_gate_cal`: Same `alpha` exploration prefix, counterfactually replays frozen S1/S2 gate grids
  from unpaid-S0 start, shrinks close & single-verify risks toward external-`cal` priors, and
  dynamically selects per-slice gates or exits unprofitable structures.

Pure CPU replay on frozen external-gold snapshots (`external-natural-v1`, `controlled-sparse-v1`,
`selectivity-sweep-v1`). Zero SemCEB tasks/priors; zero access to sealed confirmation sets.
All artifacts written strictly under `runs/main3/vnext-a24-a25/` without modifying A2/A3 outputs.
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
from dataclasses import asdict
from math import fsum, isclose
from pathlib import Path
from typing import Any

import pandas as pd

from eval.loaders import (
    CONTROLLED_REGIME_SPEC,
    EXT8_HUMAN_GOLD,
    load_controlled_sparse_bundle,
    load_external_natural_bundle,
    load_selectivity_sweep_bundle,
)
from experiments.main1.run import guard_sealed_paths
from experiments.main3.assembly import (
    default_runtime_kwargs,
    sample_size_m0,
)
from experiments.main3.priors import feature_costs_for_task, load_config
from experiments.main3.run_a2 import (
    CONTROLLED_TASKS,
    EXT_GROUP_CAL_TASKS,
    STAGE_A2_NATURAL_TASKS as NATURAL_6_TASKS,
    SWEEP_DEFAULT_SEEDS,
    SWEEP_SELECTIVITIES,
    ExternalA2Priors,
    _extract_cal_group_observations,
    _precompute_offline_s0_admissions,
    _summarize_a2_outcome,
    build_a2_arm,
    build_a2_candidate_partitioners,
    build_all_external_a2_priors,
)
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer1.partitions import SinglePartition
from system.layer3.online import OnlinePartitionSelector
from system.layer3.valuation import PairedEscalationVOI
from system.layer3.vnext import (
    DEFAULT_S1_FIXED_GATE,
    DEFAULT_S2_FIXED_GATE,
    FROZEN_S1_GATE_GRID,
    FROZEN_S2_GATE_GRID,
    VNextExplorationGroupPolicy,
)
from system.layer3.voi import COLD_START_GROUP_RISK_STATS, GroupRiskStats
from system.runner import audit_trace, run

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "main3" / "vnext-a24-a25"

PILOT3_TASKS: tuple[str, ...] = ("biodex_reaction", "movie_negative", "enron_entity")
NATURAL_SWEEP_BUDGETS: tuple[float, ...] = (0.15, 0.60, 2.00)
NATURAL_SWEEP_LIMITS: tuple[str | float, ...] = ("exhaustive", 0.25)
NATURAL_SWEEP_SEEDS: tuple[int, ...] = (20261211, 20261212)
NATURAL_SWEEP_ALPHAS: tuple[float, ...] = (0.0, 0.01, 0.03, 0.05, 0.10, 0.20)
CONTROLLED_SWEEP_BUDGETS: tuple[float, ...] = (0.15, 0.60)
CONTROLLED_SWEEP_ALPHAS: tuple[float, ...] = (0.0, 0.03, 0.05, 0.10)

EXPLORE_ARMS: tuple[str, ...] = (
    "A2.4_fixed_gate",
    "A2.4b_risk_fixed_gate",
    "A2.5_gate_cal",
)
BASE_ARMS: tuple[str, ...] = (
    "A2.0_s0_only",
    "A2.2_hw_prescreen",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_metadata() -> dict[str, Any]:
    try:
        commit = (
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        )
        dirty = bool(
            subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip()
        )
        return {"git_commit": commit, "git_dirty": dirty}
    except Exception:
        return {"git_commit": "unknown", "git_dirty": None}


def save_frozen_protocol_manifest(out_dir: Path, cfg: dict[str, Any], surf: HardwareCostSurface) -> Path:
    """Save pre-run frozen configuration, snapshot hashes, gate grids, and sampling rules (§4.2)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_hashes: dict[str, str] = {}
    for rel in (
        "runs/main3/cost-surface/hardware_cost_surface.json",
        "data/snapshots/external-natural-v1/manifest.json",
        "data/snapshots/controlled-sparse-v1/manifest.json",
        "data/snapshots/selectivity-sweep-v1/manifest.json",
    ):
        p = ROOT / rel
        if p.exists():
            snap_hashes[rel] = _sha256_file(p)

    manifest = {
        "protocol_version": "main3_vnext_a24_a25_v1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **_git_metadata(),
        "hardware_surface_version": surf.version,
        "snapshot_hashes": snap_hashes,
        "external_cal_pool": list(EXT_GROUP_CAL_TASKS),
        "semceb_excluded": True,
        "sealed_confirmation_excluded": True,
        "sampling_and_allocation": {
            "design": "seeded_SRSWOR_whole_groups_no_s0_peek",
            "hash_prefix": "a24_srswor",
            "min_groups_for_explore": 6,
            "max_explore_groups_per_slice": 4,
            "min_pairs_for_gate_switch": 2,
            "physical_rho_cap": 0.95,
            "full_pair_pre_dispatch_reservation": True,
            "step2_dense_s0_abort": "bucket_level_all_or_nothing_c_ideal>=0.99*c0",
            "preplanned_s0_ledger_rule": "normal_spend_zero_explore_waiver_forbidden",
        },
        "frozen_gate_grids": {
            "S1_default": list(DEFAULT_S1_FIXED_GATE),
            "S2_default": list(DEFAULT_S2_FIXED_GATE),
            "S1_grid": [list(g) for g in FROZEN_S1_GATE_GRID],
            "S2_grid": [list(g) for g in FROZEN_S2_GATE_GRID],
            "s2_direct_admission_allowed": False,
        },
        "prior_and_shrinkage": {
            "eb_group_prior_m": 20.0,
            "eb_witness_hit_m": 10.0,
            "online_branch_prior_strength": 2.0,
            "online_risk_prior_strength_optimistic": 3.0,
            "online_risk_prior_strength_pessimistic": 1.0,
            "empirical_gate_switch_guard": True,
        },
        "arms": {
            "A2.0_s0_only": "vNext multi-tier S0 baseline (groups off)",
            "A2.2_hw_prescreen": "Stage A2.2 hardware-surface pre-screen, group-first pilot, fixed gates",
            "A2.4_fixed_gate": "S0-first paired exploration under alpha*B, reuse S0, fixed gates, no paired disagreement risk update",
            "A2.4b_risk_fixed_gate": "Same alpha exploration prefix + paired disagreement risk update & exit at fixed gates",
            "A2.5_gate_cal": "Same alpha exploration prefix + counterfactual gate replay, risk shrinkage, dynamic gate selection & exit",
        },
        "sweep_grids": {
            "pilot3_tasks": list(PILOT3_TASKS),
            "natural_tasks": list(NATURAL_6_TASKS),
            "natural_budgets": list(NATURAL_SWEEP_BUDGETS),
            "natural_limits": list(NATURAL_SWEEP_LIMITS),
            "natural_seeds": list(NATURAL_SWEEP_SEEDS),
            "natural_alphas": list(NATURAL_SWEEP_ALPHAS),
            "controlled_tasks": list(CONTROLLED_TASKS),
            "controlled_budgets": list(CONTROLLED_SWEEP_BUDGETS),
            "controlled_alphas": list(CONTROLLED_SWEEP_ALPHAS),
        },
    }
    path = out_dir / "frozen_protocol.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return path


def build_external_gate_risk_priors(
    tasks: tuple[str, ...],
    cfg: dict[str, Any],
    *,
    surface: HardwareCostSurface | None = None,
    cache_path: Path | None = OUT_DIR / "cal_gate_priors_cache.pkl",
) -> dict[str, dict[tuple[str, str, tuple[float, ...]], tuple[GroupRiskStats, float]]]:
    """Fit zero-SemCEB, zero-test-leakage external-`cal` Empirical-Bayes `(GroupRiskStats, witness_hit)`
    at every gate threshold in `FROZEN_S1_GATE_GRID` and `FROZEN_S2_GATE_GRID`.

    Serialized as plain dicts so cached files remain portable across `__main__` imports.
    """
    for tid in tasks:
        if tid.startswith("semceb_") or tid not in EXT8_HUMAN_GOLD:
            raise ValueError(f"SemCEB or non-EXT8 task forbidden: {tid!r}")
    surf = surface if surface is not None else HardwareCostSurface.load()
    stamp = hashlib.sha256(
        json.dumps(
            {
                "version": "vnext_a24_a25_gate_priors_v1",
                "surface_version": surf.version,
                "ext_cal_pool": EXT_GROUP_CAL_TASKS,
                "s1_grid": FROZEN_S1_GATE_GRID,
                "s2_grid": FROZEN_S2_GATE_GRID,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    def _deserialize(raw_map: dict[str, dict[str, dict]]) -> dict[str, dict[tuple[str, str, tuple[float, ...]], tuple[GroupRiskStats, float]]]:
        res = {}
        for t_k, entries in raw_map.items():
            t_out = {}
            for k_str, val in entries.items():
                kd, tr, th_s = k_str.split(":")
                th = tuple(round(float(x), 6) for x in th_s.split(","))
                st = GroupRiskStats(**val["stats"])
                t_out[kd, tr, th] = (st, float(val["witness_hit"]))
            res[t_k] = t_out
        return res

    if cache_path is not None and cache_path.exists():
        try:
            with cache_path.open("rb") as f:
                cached = pickle.load(f)
        except Exception:
            cached = None
        if (
            isinstance(cached, dict)
            and cached.get("__stamp__") == stamp
            and set(tasks) <= set(cached.get("gate_priors", {}))
            and not any(k.startswith("semceb_") for k in cached["gate_priors"])
        ):
            return _deserialize({t: cached["gate_priors"][t] for t in tasks})

    tiers = tuple(cfg["dm_tiers"])
    # Load each external `cal` bundle ONCE and evaluate all S1/S2 gate thresholds in memory!
    from system.layer2.structures import S1_Existence, S2_Witness
    from system.layer3.gates import ExistenceGate, SelectiveVerifyGate

    s1_codec = S1_Existence()
    s2_codec = S2_Witness()
    s1_gates = {g: ExistenceGate(float(g[0])) for g in FROZEN_S1_GATE_GRID}
    s2_gates = {g: SelectiveVerifyGate(float(g[0]), float(g[1])) for g in FROZEN_S2_GATE_GRID}

    cal_obs_s1: dict[tuple[str, tuple[float, ...]], list] = {
        (ct, g): [] for ct in EXT_GROUP_CAL_TASKS for g in FROZEN_S1_GATE_GRID
    }
    cal_obs_s2: dict[tuple[str, tuple[float, ...]], list] = {
        (ct, g): [] for ct in EXT_GROUP_CAL_TASKS for g in FROZEN_S2_GATE_GRID
    }
    for ct in EXT_GROUP_CAL_TASKS:
        cal_b, cal_tr = load_external_natural_bundle(
            ct,
            split="cal",
            tiers=tiers,
            cost_mode="hardware_surface",
            surface=surf,
            raw_s1=True,
            include_groups=True,
        )
        obs_map = {o.key: o for o in cal_b.observations}
        for act in cal_b.actions:
            if act.kind not in ("S1", "S2") or len(act.members) < 2:
                continue
            ys = [cal_tr.labels.get(cid) for cid in act.members]
            if any(y is None for y in ys):
                continue
            n_pos = int(sum(ys))
            is_ne = int(n_pos > 0)
            o = obs_map.get(act.key)
            m = len(act.members)
            if act.kind == "S1":
                invalid_o = o is None or o.invalid or o.overflow
                p_g = 0.0 if invalid_o else float(s1_codec.decode((o,)))
                for g_thr, gate in s1_gates.items():
                    ver_n = m if invalid_o else len(gate.decide(p_g, m))
                    cal_obs_s1[ct, g_thr].append(
                        ("S1", act.tier, m, 0, 0.0, 0.0, is_ne, ver_n, 0, n_pos)
                    )
            else:
                invalid_o = o is None or o.invalid or o.overflow
                dec_s2 = None if invalid_o else s2_codec.decode((o,))
                for g_thr, gate in s2_gates.items():
                    if invalid_o:
                        idxs = tuple(range(m))
                    else:
                        idxs = gate.decide(*dec_s2)
                    s2_hit = int(is_ne and len(idxs) == 1 and ys[idxs[0]] == 1)
                    cal_obs_s2[ct, g_thr].append(
                        ("S2", act.tier, m, 0, 0.0, 0.0, is_ne, len(idxs), s2_hit, n_pos)
                    )

    fit_tasks = tuple(dict.fromkeys((*tasks, *NATURAL_6_TASKS, *CONTROLLED_TASKS)))

    def _rates(rows: list, kind: str, tier: str) -> dict[str, tuple[int, int]]:
        sub = [r for r in rows if r[0] == kind and r[1] == tier]
        emp = [r for r in sub if r[6] == 0]
        non = [r for r in sub if r[6] == 1]
        pos1 = [r for r in non if r[9] == 1]
        nc_pool = pos1 if len(pos1) >= 5 else non
        non_s = [r for r in non if r[7] == 1]
        return {
            "eo": (sum(1 for r in emp if r[7] > 0), len(emp)),
            "es": (sum(1 for r in emp if r[7] == 1), len(emp)),
            "nc": (sum(1 for r in nc_pool if r[7] == 0), len(nc_pool)),
            "ns": (sum(1 for r in nc_pool if r[7] == 1), len(nc_pool)),
            "hit": (sum(r[8] for r in non_s), len(non_s)),
        }

    m_eb = 20.0
    m_eb_hit = 10.0
    ser_all: dict[str, dict[str, dict]] = {}
    out_all: dict[str, dict[tuple[str, str, tuple[float, ...]], tuple[GroupRiskStats, float]]] = {}

    for tid in fit_tasks:
        loto_tasks = tuple(t for t in EXT_GROUP_CAL_TASKS if t != tid)
        t_map: dict[tuple[str, str, tuple[float, ...]], tuple[GroupRiskStats, float]] = {}
        t_ser: dict[str, dict] = {}
        for tr in tiers:
            for kind, grid, obs_dict in (
                ("S1", FROZEN_S1_GATE_GRID, cal_obs_s1),
                ("S2", FROZEN_S2_GATE_GRID, cal_obs_s2),
            ):
                fb = COLD_START_GROUP_RISK_STATS[kind, tr]
                for thr in grid:
                    own_rows = obs_dict.get((tid, thr), [])
                    loto_rates = [_rates(obs_dict[lt, thr], kind, tr) for lt in loto_tasks]

                    def _lmean(mk: str, dv: float) -> float:
                        vs = [d[mk][0] / float(d[mk][1]) for d in loto_rates if d[mk][1] > 0]
                        return (fsum(vs) / len(vs)) if vs else dv

                    own_d = _rates(own_rows, kind, tr)
                    eo = (own_d["eo"][0] + m_eb * _lmean("eo", fb.empty_open_rate)) / (
                        own_d["eo"][1] + m_eb
                    )
                    nc = (own_d["nc"][0] + m_eb * _lmean("nc", fb.nonempty_close_rate)) / (
                        own_d["nc"][1] + m_eb
                    )
                    if kind == "S2":
                        es = min(
                            eo,
                            (own_d["es"][0] + m_eb * _lmean("es", fb.empty_single_rate))
                            / (own_d["es"][1] + m_eb),
                        )
                        ns = (own_d["ns"][0] + m_eb * _lmean("ns", fb.nonempty_single_rate)) / (
                            own_d["ns"][1] + m_eb
                        )
                        if nc + ns > 1.0:
                            ns = max(0.0, 1.0 - nc)
                        hit_w = (own_d["hit"][0] + m_eb_hit * _lmean("hit", 0.80)) / (
                            own_d["hit"][1] + m_eb_hit
                        )
                    else:
                        es = 0.0
                        ns = 0.0
                        hit_w = 1.0
                    st = GroupRiskStats(
                        empty_open_rate=float(eo),
                        nonempty_close_rate=float(nc),
                        nonempty_single_rate=float(ns),
                        empty_single_rate=float(es),
                    )
                    t_map[kind, tr, thr] = (st, float(hit_w))
                    th_s = ",".join(f"{x:.6f}" for x in thr)
                    t_ser[f"{kind}:{tr}:{th_s}"] = {"stats": asdict(st), "witness_hit": float(hit_w)}
        out_all[tid] = t_map
        ser_all[tid] = t_ser

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if cache_path.exists():
            try:
                with cache_path.open("rb") as f:
                    old = pickle.load(f)
                if isinstance(old, dict) and old.get("__stamp__") == stamp:
                    existing = dict(old.get("gate_priors", {}))
            except Exception:
                existing = {}
        existing.update(ser_all)
        tmp = cache_path.with_suffix(f".{os.getpid()}.tmp.pkl")
        with tmp.open("wb") as f:
            pickle.dump({"__stamp__": stamp, "gate_priors": existing}, f)
        tmp.replace(cache_path)

    return {t: out_all[t] for t in tasks}


def build_a24_a25_arm(
    arm_name: str,
    task_id: str,
    n_candidates: int,
    priors: ExternalA2Priors,
    gate_priors: dict[tuple[str, str, tuple[float, ...]], tuple[GroupRiskStats, float]],
    bundle_rates: dict[str, float],
    surface: HardwareCostSurface,
    cfg: dict[str, Any],
    *,
    alpha: float,
    seed: int,
    wave_size: int = 32,
    constructed_single_bucket: bool = False,
    group_structures: tuple[str, ...] = ("S1", "S2"),
) -> tuple[object, dict[str, Any], dict[tuple[str, str], Any]]:
    """Build `(policy, run_kwargs, pred_curves)` for A2.0 / A2.2 / A2.4 / A2.4b / A2.5."""
    if arm_name in ("A2.0_s0_only", "A2.2_hw_prescreen"):
        pol, kw, curves = build_a2_arm(
            arm_name,
            task_id,
            n_candidates,
            priors,
            bundle_rates,
            surface,
            cfg,
            seed=seed,
            wave_size=wave_size,
            constructed_single_bucket=constructed_single_bucket,
        )
        if arm_name == "A2.2_hw_prescreen" and group_structures != ("S1", "S2"):
            from dataclasses import replace as dc_replace

            pol = dc_replace(pol, inner=dc_replace(pol.inner, group_structures=group_structures))
        return pol, kw, curves

    if arm_name == "A2.4_fixed_gate":
        calibrate = False
        tune_gates = False
    elif arm_name == "A2.4b_risk_fixed_gate":
        calibrate = True
        tune_gates = False
    elif arm_name == "A2.5_gate_cal":
        calibrate = True
        tune_gates = True
    else:
        raise ValueError(f"unknown A2.4/A2.5 arm {arm_name!r}")

    tiers = tuple(cfg["dm_tiers"])
    fa = cfg["feature_access"]
    ft_cfg = cfg["first_touch"]
    gr_cfg = cfg["group_routing"]
    max_w = int(cfg["escalation"]["max_actions_per_wave"])
    m0 = sample_size_m0(n_candidates, cfg)
    part_specs = (
        (("single", SinglePartition(), ()),)
        if constructed_single_bucket
        else build_a2_candidate_partitioners(cfg)
    )

    kw = default_runtime_kwargs(cfg, task_id, include_s4_admission=False)
    kw["partitioner"] = SinglePartition()
    hw_curves = surface.as_catalog_curves(wave_size=wave_size)
    kw["curves"] = hw_curves

    esc_valuer = PairedEscalationVOI(
        profiles=priors.s0_priors.boundary_escalation,
        fallback_valuer=None,
    )
    inner = VNextExplorationGroupPolicy(
        tiers=tiers,
        signal_rates=priors.s0_priors.signal_rates,
        escalation_valuer=esc_valuer,
        default_prevalence=float(ft_cfg["default_prior"]),
        prior_strength=float(ft_cfg["prior_items"]),
        frontier_window=max_w,
        ucb_z=1.645,
        ucb_high_tier_quota=max_w,
        enforce_upgrade_break_even=True,
        max_actions_per_wave=max_w,
        enable_groups=True,
        group_structures=group_structures,
        group_sizes=tuple(int(k) for k in gr_cfg["group_sizes"]),
        min_fresh=int(gr_cfg["min_fresh"]),
        enable_prescreen=True,
        tok_ratio_cap=None,
        risk_stats=priors.group_risk_stats,
        length_risk_models={},
        witness_hit_rates=priors.witness_hit_rates,
        prior_groups=float(gr_cfg["prior_groups"]),
        pilot_groups=0,
        min_groups_for_pilot=8,
        min_groups_no_pilot=4,
        max_groups_per_wave=12,
        seed=seed,
        explore_alpha=float(alpha),
        calibrate_risk_and_gates=calibrate,
        allow_gate_tuning=tune_gates,
        s1_gate_grid=FROZEN_S1_GATE_GRID,
        s2_gate_grid=FROZEN_S2_GATE_GRID,
        gate_risk_priors=gate_priors,
        branch_prior_strength=2.0,
        risk_prior_strength=3.0,
        min_groups_for_explore=6,
        max_explore_groups_per_slice=4,
        min_pairs_for_gate_switch=2,
        physical_rho_cap=0.95,
    )
    s1_eo_4b = priors.group_risk_stats["S1", "tdec_4b"].empty_open_rate
    sel = OnlinePartitionSelector(
        inner=inner,
        probe_tier=str(fa["probe_tier"]),
        sample_size=m0,
        candidates=part_specs,
        selection_objective="budgeted_utility",
        feature_access="free_only" if constructed_single_bucket else "sample_then_full",
        max_sample_feature_fraction=float(
            fa["modes"]["sample_then_full"]["max_sample_feature_fraction"]
        ),
        min_net_gain=float(fa["min_net_gain_cs"]),
        allow_group_pruning=True,
        empty_open_rate=s1_eo_4b,
        seed=seed,
        max_probe_budget_fraction=0.04,
        min_budget_probe=16,
        max_paid_feature_budget_share=0.30,
        order_within_buckets=True,
    )
    return sel, kw, hw_curves


def _parse_structure_exploration(outcome) -> dict[str, Any]:
    raw = dict(outcome.components).get("structure_exploration")
    if not raw:
        return {}
    return json.loads(raw)


def _summarize_a24_a25_outcome(
    outcome,
    audit_rep,
    bundle,
    truth,
    s0_admit_map: dict[tuple[str, str], bool],
    m_star: int,
    c08: float,
    contract: QueryContract,
    *,
    arm: str,
    alpha: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    base = _summarize_a2_outcome(
        outcome, audit_rep, bundle, truth, s0_admit_map, m_star, c08, contract
    )
    se = _parse_structure_exploration(outcome)
    if se:
        exp_cap = float(se.get("explore_budget_cap_sec", 0.0))
        exp_cost = float(se.get("explore_cost_sec", 0.0))
        exp_over = float(se.get("explore_overspend_sec", 0.0))
        if exp_over > 1e-9:
            raise RuntimeError(
                f"explore overspend detected on {arm} alpha={alpha}: {exp_cost} > {exp_cap}"
            )
        extra = {
            "explore_budget_cap_sec": round(exp_cap, 6),
            "explore_cost_sec": round(exp_cost, 6),
            "explore_overspend_sec": round(exp_over, 9),
            "legal_groups_total": int(se.get("legal_groups_total", 0)),
            "phys_prescreen_groups": int(se.get("phys_prescreen_groups", 0)),
            "completed_pairs": int(se.get("completed_pairs", 0)),
            "explore_s0_calls": int(se.get("explore_s0_calls", 0)),
            "explore_s1_calls": int(se.get("explore_s1_calls", 0)),
            "explore_s2_calls": int(se.get("explore_s2_calls", 0)),
            "prod_s1_calls": int(se.get("prod_s1_calls", 0)),
            "prod_s2_calls": int(se.get("prod_s2_calls", 0)),
            "gate_changes_count": int(se.get("gate_changes_count", 0)),
            "gate_changes": "; ".join(se.get("gate_changes", ())),
            "explore_stall_stage": str(se.get("explore_stall_stage", "")),
            "stall_stage": str(se.get("stall_stage", "")),
            "prefix_end_wave": int(se.get("prefix_end_wave", 0)),
            "prefix_total_cost_sec": float(se.get("prefix_total_cost_sec", 0.0)),
        }
    else:
        extra = {
            "explore_budget_cap_sec": 0.0,
            "explore_cost_sec": float(base["pilot_cost_sec"]),
            "explore_overspend_sec": 0.0,
            "legal_groups_total": -1,
            "phys_prescreen_groups": -1,
            "completed_pairs": 0,
            "explore_s0_calls": 0,
            "explore_s1_calls": 0,
            "explore_s2_calls": 0,
            "prod_s1_calls": int(base["s1_calls"]),
            "prod_s2_calls": int(base["s2_calls"]),
            "gate_changes_count": 0,
            "gate_changes": "",
            "explore_stall_stage": "legacy_baseline",
            "stall_stage": "active_production"
            if (base["s1_calls"] + base["s2_calls"]) > 0
            else "no_group_dispatch",
            "prefix_end_wave": 0,
            "prefix_total_cost_sec": 0.0,
        }
    return {**base, **extra}, se


def _verify_shared_prefix(
    context_label: str,
    alpha: float,
    arm_outcomes: dict[str, tuple[Any, dict[str, Any]]],
) -> dict[str, Any]:
    """Enforce §4.2 exact prefix identity across A2.4 / A2.4b / A2.5 (and full identity at alpha=0)."""
    ref_arm = "A2.4_fixed_gate"
    if ref_arm not in arm_outcomes:
        return {"prefix_verified": True}
    out_ref, se_ref = arm_outcomes[ref_arm]
    keys_ref_full = [tuple(a.key for a in w.dispatched) for w in out_ref.traces]

    for cmp_arm in ("A2.4b_risk_fixed_gate", "A2.5_gate_cal"):
        if cmp_arm not in arm_outcomes:
            continue
        out_cmp, se_cmp = arm_outcomes[cmp_arm]
        if alpha <= 0.0:
            keys_cmp_full = [tuple(a.key for a in w.dispatched) for w in out_cmp.traces]
            if keys_cmp_full != keys_ref_full or out_cmp.returned != out_ref.returned:
                raise AssertionError(
                    f"alpha=0 equivalence violated on {context_label}: {ref_arm} vs {cmp_arm}"
                )
            if not isclose(out_cmp.cost, out_ref.cost, rel_tol=1e-12, abs_tol=1e-12):
                raise AssertionError(
                    f"alpha=0 cost equivalence violated on {context_label}: {out_ref.cost} vs {out_cmp.cost}"
                )
        else:
            for field_k in (
                "explore_action_keys",
                "prefix_dispatched_keys",
                "prefix_returned",
                "prefix_end_wave",
            ):
                if se_cmp.get(field_k) != se_ref.get(field_k):
                    raise AssertionError(
                        f"shared exploration prefix violated ({field_k}) on {context_label} alpha={alpha}: "
                        f"{ref_arm}={se_ref.get(field_k)!r} vs {cmp_arm}={se_cmp.get(field_k)!r}"
                    )
            for float_k in ("explore_cost_sec", "prefix_total_cost_sec"):
                if not isclose(
                    float(se_cmp.get(float_k, 0.0)),
                    float(se_ref.get(float_k, 0.0)),
                    rel_tol=1e-12,
                    abs_tol=1e-9,
                ):
                    raise AssertionError(
                        f"shared exploration prefix violated ({float_k}) on {context_label} alpha={alpha}"
                    )
    return {
        "prefix_verified": True,
        "explore_action_count": len(se_ref.get("explore_action_keys", ())),
        "prefix_end_wave": int(se_ref.get("prefix_end_wave", 0)),
    }


def _eval_natural_worker(args: tuple) -> list[dict[str, Any]]:
    (
        tid,
        budgets,
        limits,
        seeds,
        alphas,
        include_base_arms,
        explore_arms,
        group_structures,
        priors,
        gate_priors,
    ) = args
    cfg = load_config()
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])
    min_k = int(cfg["quota_grid"]["min_k"])
    surf = HardwareCostSurface.load()
    fc = feature_costs_for_task(cfg, tid)

    bundle, truth = load_external_natural_bundle(
        tid,
        split="test",
        tiers=tuple(cfg["dm_tiers"]),
        cost_mode="hardware_surface",
        surface=surf,
        wave_size=wave_size,
        feature_costs=fc,
        raw_s1=True,
        include_groups=True,
    )
    s0_admit_map = _precompute_offline_s0_admissions(bundle, weights)
    bundle_rates = dict(bundle.rates)
    m_star = int(sum(y for y in truth.labels.values() if y is not None))
    c08 = float(fsum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b"))
    n_cands = len(bundle.candidates)
    struct_tag = "+".join(group_structures)

    rows: list[dict[str, Any]] = []
    for b_mult in budgets:
        budget = b_mult * c08
        for l_spec in limits:
            if l_spec == "exhaustive":
                l_label = "exhaustive"
                k_lim = None
            else:
                ratio = float(l_spec)
                l_label = f"{ratio:.2f}"
                k_lim = max(min_k, round(ratio * m_star))
            contract = QueryContract(
                budget=budget,
                limit=k_lim,
                weights=weights,
                wave_size=wave_size,
                allow_prior=False,
            )
            for seed in seeds:
                if include_base_arms:
                    for arm in BASE_ARMS:
                        t0 = time.perf_counter()
                        pol, kw, pred_curves = build_a24_a25_arm(
                            arm,
                            tid,
                            n_cands,
                            priors,
                            gate_priors,
                            bundle_rates,
                            surf,
                            cfg,
                            alpha=0.0,
                            seed=seed,
                            wave_size=wave_size,
                            group_structures=group_structures,
                        )
                        out = run(contract, pol, bundle, **kw)
                        cpu_ms = (time.perf_counter() - t0) * 1000.0
                        audit_rep = audit_trace(out, bundle, curves=pred_curves)
                        if audit_rep.overspend > 1e-9:
                            raise RuntimeError(f"overspend on {tid}/{arm}: {audit_rep}")
                        metrics, _se = _summarize_a24_a25_outcome(
                            out,
                            audit_rep,
                            bundle,
                            truth,
                            s0_admit_map,
                            m_star,
                            c08,
                            contract,
                            arm=arm,
                            alpha=0.0,
                        )
                        rows.append(
                            {
                                "workload_family": "external_natural_v1",
                                "structures": struct_tag,
                                "task_id": tid,
                                "n_candidates": n_cands,
                                "m_star": m_star,
                                "budget_mult": b_mult,
                                "limit_label": l_label,
                                "limit_k": -1 if k_lim is None else k_lim,
                                "seed": seed,
                                "alpha": -1.0,
                                "arm": arm,
                                "audit_ok": True,
                                "prefix_verified": True,
                                "cpu_run_ms": round(cpu_ms, 2),
                                **metrics,
                            }
                        )

                for alp in alphas:
                    cell_outcomes: dict[str, tuple[Any, dict[str, Any]]] = {}
                    cell_rows: list[dict[str, Any]] = []
                    for arm in explore_arms:
                        t0 = time.perf_counter()
                        pol, kw, pred_curves = build_a24_a25_arm(
                            arm,
                            tid,
                            n_cands,
                            priors,
                            gate_priors,
                            bundle_rates,
                            surf,
                            cfg,
                            alpha=alp,
                            seed=seed,
                            wave_size=wave_size,
                            group_structures=group_structures,
                        )
                        out = run(contract, pol, bundle, **kw)
                        cpu_ms = (time.perf_counter() - t0) * 1000.0
                        audit_rep = audit_trace(out, bundle, curves=pred_curves)
                        if audit_rep.overspend > 1e-9:
                            raise RuntimeError(
                                f"overspend on {tid}/{arm}/alpha={alp}: {audit_rep}"
                            )
                        metrics, se = _summarize_a24_a25_outcome(
                            out,
                            audit_rep,
                            bundle,
                            truth,
                            s0_admit_map,
                            m_star,
                            c08,
                            contract,
                            arm=arm,
                            alpha=alp,
                        )
                        cell_outcomes[arm] = (out, se)
                        cell_rows.append(
                            {
                                "workload_family": "external_natural_v1",
                                "structures": struct_tag,
                                "task_id": tid,
                                "n_candidates": n_cands,
                                "m_star": m_star,
                                "budget_mult": b_mult,
                                "limit_label": l_label,
                                "limit_k": -1 if k_lim is None else k_lim,
                                "seed": seed,
                                "alpha": alp,
                                "arm": arm,
                                "audit_ok": True,
                                "prefix_verified": True,
                                "cpu_run_ms": round(cpu_ms, 2),
                                **metrics,
                            }
                        )
                    _verify_shared_prefix(
                        f"{tid}/b{b_mult}/l{l_label}/s{seed}/{struct_tag}",
                        alp,
                        cell_outcomes,
                    )
                    rows.extend(cell_rows)
    return rows


def _eval_controlled_worker(args: tuple) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tid, priors, gate_priors, budgets, alphas = args
    cfg = load_config()
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])
    surf = HardwareCostSurface.load()

    def _run_bundle_cell(bundle, truth, meta: dict[str, Any]) -> list[dict[str, Any]]:
        s0_admit_map = _precompute_offline_s0_admissions(bundle, weights)
        bundle_rates = dict(bundle.rates)
        m_star = int(sum(y for y in truth.labels.values() if y is not None))
        c08 = float(fsum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b"))
        n_cands = len(bundle.candidates)
        out_rows: list[dict[str, Any]] = []

        for b_mult in budgets:
            contract = QueryContract(
                budget=b_mult * c08,
                limit=None,
                weights=weights,
                wave_size=wave_size,
                allow_prior=False,
            )
            for arm in BASE_ARMS:
                t0 = time.perf_counter()
                pol, kw, pred_curves = build_a24_a25_arm(
                    arm,
                    tid,
                    n_cands,
                    priors,
                    gate_priors,
                    bundle_rates,
                    surf,
                    cfg,
                    alpha=0.0,
                    seed=20261211,
                    wave_size=wave_size,
                    constructed_single_bucket=True,
                )
                out = run(contract, pol, bundle, **kw)
                cpu_ms = (time.perf_counter() - t0) * 1000.0
                audit_rep = audit_trace(out, bundle, curves=pred_curves)
                if audit_rep.overspend > 1e-9:
                    raise RuntimeError(f"controlled overspend on {meta}/{arm}: {audit_rep}")
                metrics, _se = _summarize_a24_a25_outcome(
                    out,
                    audit_rep,
                    bundle,
                    truth,
                    s0_admit_map,
                    m_star,
                    c08,
                    contract,
                    arm=arm,
                    alpha=0.0,
                )
                out_rows.append(
                    {
                        **meta,
                        "n_candidates": n_cands,
                        "m_star": m_star,
                        "prevalence": m_star / float(n_cands),
                        "budget_mult": b_mult,
                        "alpha": -1.0,
                        "arm": arm,
                        "audit_ok": True,
                        "prefix_verified": True,
                        "cpu_run_ms": round(cpu_ms, 2),
                        **metrics,
                    }
                )
            for alp in alphas:
                cell_outcomes: dict[str, tuple[Any, dict[str, Any]]] = {}
                cell_rows: list[dict[str, Any]] = []
                for arm in EXPLORE_ARMS:
                    t0 = time.perf_counter()
                    pol, kw, pred_curves = build_a24_a25_arm(
                        arm,
                        tid,
                        n_cands,
                        priors,
                        gate_priors,
                        bundle_rates,
                        surf,
                        cfg,
                        alpha=alp,
                        seed=20261211,
                        wave_size=wave_size,
                        constructed_single_bucket=True,
                    )
                    out = run(contract, pol, bundle, **kw)
                    cpu_ms = (time.perf_counter() - t0) * 1000.0
                    audit_rep = audit_trace(out, bundle, curves=pred_curves)
                    if audit_rep.overspend > 1e-9:
                        raise RuntimeError(
                            f"controlled overspend on {meta}/{arm}/alpha={alp}: {audit_rep}"
                        )
                    metrics, se = _summarize_a24_a25_outcome(
                        out,
                        audit_rep,
                        bundle,
                        truth,
                        s0_admit_map,
                        m_star,
                        c08,
                        contract,
                        arm=arm,
                        alpha=alp,
                    )
                    cell_outcomes[arm] = (out, se)
                    cell_rows.append(
                        {
                            **meta,
                            "n_candidates": n_cands,
                            "m_star": m_star,
                            "prevalence": m_star / float(n_cands),
                            "budget_mult": b_mult,
                            "alpha": alp,
                            "arm": arm,
                            "audit_ok": True,
                            "prefix_verified": True,
                            "cpu_run_ms": round(cpu_ms, 2),
                            **metrics,
                        }
                    )
                _verify_shared_prefix(f"{meta}/b{b_mult}", alp, cell_outcomes)
                out_rows.extend(cell_rows)
        return out_rows

    sparse_rows: list[dict[str, Any]] = []
    for k_val in (4, 8):
        for regime in CONTROLLED_REGIME_SPEC[k_val]:
            b_sp, tr_sp = load_controlled_sparse_bundle(
                tid,
                k_val,
                regime,
                tiers=tuple(cfg["dm_tiers"]),
                cost_mode="hardware_surface",
                surface=surf,
                wave_size=wave_size,
            )
            sparse_rows.extend(
                _run_bundle_cell(
                    b_sp,
                    tr_sp,
                    {
                        "workload_family": "controlled_sparse_v1",
                        "task_id": tid,
                        "k": k_val,
                        "regime": regime,
                    },
                )
            )

    sweep_rows: list[dict[str, Any]] = []
    for sel_rate in SWEEP_SELECTIVITIES:
        if tid == "biodex_reaction" and sel_rate > 0.30 + 1e-9:
            continue
        for sw_seed in SWEEP_DEFAULT_SEEDS:
            b_sw, tr_sw = load_selectivity_sweep_bundle(
                tid,
                sel_rate,
                sw_seed,
                tiers=tuple(cfg["dm_tiers"]),
                cost_mode="hardware_surface",
                surface=surf,
                wave_size=wave_size,
            )
            sweep_rows.extend(
                _run_bundle_cell(
                    b_sw,
                    tr_sw,
                    {
                        "workload_family": "selectivity_sweep_v1",
                        "task_id": tid,
                        "target_selectivity": sel_rate,
                        "sweep_seed": sw_seed,
                    },
                )
            )
    return sparse_rows, sweep_rows


def _run_pool(worker, jobs: list[tuple], max_workers: int) -> list:
    n_w = min(max_workers, len(jobs), os.cpu_count() or 4)
    if n_w <= 1:
        return [worker(j) for j in jobs]
    ctx = multiprocessing.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_w, mp_context=ctx) as pool:
        return list(pool.map(worker, jobs))


def run_pilot3(max_workers: int = 3) -> pd.DataFrame:
    guard_sealed_paths()
    cfg = load_config()
    surf = HardwareCostSurface.load()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_frozen_protocol_manifest(OUT_DIR, cfg, surf)

    priors_map = build_all_external_a2_priors(PILOT3_TASKS, cfg, surface=surf)
    gate_priors_map = build_external_gate_risk_priors(PILOT3_TASKS, cfg, surface=surf)

    jobs = [
        (
            tid,
            (0.60,),
            ("exhaustive",),
            (20261211,),
            (0.0, 0.05),
            True,
            EXPLORE_ARMS,
            ("S1", "S2"),
            priors_map[tid],
            gate_priors_map[tid],
        )
        for tid in PILOT3_TASKS
    ]
    rows = [r for chunk in _run_pool(_eval_natural_worker, jobs, max_workers) for r in chunk]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "pilot3_runs.csv", index=False)

    # Compute paired deltas against A2.0, A2.2, and same-alpha A2.4
    summary_rows = []
    for tid in PILOT3_TASKS:
        sub = df[df["task_id"] == tid]
        u_a20 = float(sub[sub["arm"] == "A2.0_s0_only"]["u_norm"].iloc[0])
        u_a22 = float(sub[sub["arm"] == "A2.2_hw_prescreen"]["u_norm"].iloc[0])
        for _, row in sub.iterrows():
            alp = float(row["alpha"])
            if alp >= 0.0:
                u_a24 = float(
                    sub[(sub["arm"] == "A2.4_fixed_gate") & (sub["alpha"] == alp)]["u_norm"].iloc[0]
                )
                d_a24 = float(row["u_norm"]) - u_a24
            else:
                d_a24 = float("nan")
            rec = row.to_dict()
            rec["delta_vs_a20"] = round(float(row["u_norm"]) - u_a20, 6)
            rec["delta_vs_a22"] = round(float(row["u_norm"]) - u_a22, 6)
            rec["delta_vs_a24_same_alpha"] = None if pd.isna(d_a24) else round(d_a24, 6)
            summary_rows.append(rec)

    (OUT_DIR / "pilot3_summary.json").write_text(
        json.dumps({"rows": summary_rows, "n_trajectories": len(df)}, indent=2) + "\n"
    )
    return df


def run_natural_sweep(max_workers: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    guard_sealed_paths()
    cfg = load_config()
    surf = HardwareCostSurface.load()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_frozen_protocol_manifest(OUT_DIR, cfg, surf)

    priors_map = build_all_external_a2_priors(NATURAL_6_TASKS, cfg, surface=surf)
    gate_priors_map = build_external_gate_risk_priors(NATURAL_6_TASKS, cfg, surface=surf)

    jobs = [
        (
            tid,
            (b_mult,),
            (l_spec,),
            NATURAL_SWEEP_SEEDS,
            NATURAL_SWEEP_ALPHAS,
            True,
            EXPLORE_ARMS,
            ("S1", "S2"),
            priors_map[tid],
            gate_priors_map[tid],
        )
        for tid in NATURAL_6_TASKS
        for b_mult in NATURAL_SWEEP_BUDGETS
        for l_spec in NATURAL_SWEEP_LIMITS
    ]
    rows = [r for chunk in _run_pool(_eval_natural_worker, jobs, max_workers) for r in chunk]
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "natural_sweep_runs.csv", index=False)

    # Targeted single-structure ablation (S1-only vs S2-only) on BioDEX and Movie- (§4.1 / §4.2)
    ss_jobs = [
        (
            tid,
            (b_mult,),
            ("exhaustive", 0.25),
            NATURAL_SWEEP_SEEDS,
            (0.0, 0.05, 0.10),
            True,
            ("A2.4_fixed_gate", "A2.5_gate_cal"),
            structs,
            priors_map[tid],
            gate_priors_map[tid],
        )
        for tid in ("biodex_reaction", "movie_negative")
        for structs in (("S1",), ("S2",))
        for b_mult in (0.15, 0.60)
    ]
    ss_rows = [r for chunk in _run_pool(_eval_natural_worker, ss_jobs, min(max_workers, 8)) for r in chunk]
    df_ss = pd.DataFrame(ss_rows)
    df_ss.to_csv(OUT_DIR / "natural_single_struct_runs.csv", index=False)

    # Build task-equal summary across budgets, limits, and alphas
    agg_rows = []
    for b_mult in NATURAL_SWEEP_BUDGETS:
        for l_label in ("exhaustive", "0.25"):
            sub = df[(df["budget_mult"] == b_mult) & (df["limit_label"] == l_label)]
            # Task-equal mean (average over seeds per task first, then equal weight across 6 tasks)
            a20_by_t = sub[sub["arm"] == "A2.0_s0_only"].groupby("task_id")["u_norm"].mean()
            a22_by_t = sub[sub["arm"] == "A2.2_hw_prescreen"].groupby("task_id")["u_norm"].mean()
            for arm in BASE_ARMS:
                s_a = sub[sub["arm"] == arm]
                by_t = s_a.groupby("task_id")["u_norm"].mean()
                agg_rows.append(
                    {
                        "budget_mult": b_mult,
                        "limit_label": l_label,
                        "arm": arm,
                        "alpha": -1.0,
                        "u_norm_mean6": round(float(by_t.mean()), 6),
                        "delta_vs_a20": round(float((by_t - a20_by_t).mean()), 6),
                        "delta_vs_a22": round(float((by_t - a22_by_t).mean()), 6),
                        "delta_vs_a24": None,
                        "explore_cost_mean": round(float(s_a["explore_cost_sec"].mean()), 4),
                        "prod_grp_calls_sum": int((s_a["prod_s1_calls"] + s_a["prod_s2_calls"]).sum()),
                        "gate_changes_sum": int(s_a["gate_changes_count"].sum()),
                    }
                )
            for alp in NATURAL_SWEEP_ALPHAS:
                a24_by_t = (
                    sub[(sub["arm"] == "A2.4_fixed_gate") & (sub["alpha"] == alp)]
                    .groupby("task_id")["u_norm"]
                    .mean()
                )
                for arm in EXPLORE_ARMS:
                    s_a = sub[(sub["arm"] == arm) & (sub["alpha"] == alp)]
                    by_t = s_a.groupby("task_id")["u_norm"].mean()
                    agg_rows.append(
                        {
                            "budget_mult": b_mult,
                            "limit_label": l_label,
                            "arm": arm,
                            "alpha": alp,
                            "u_norm_mean6": round(float(by_t.mean()), 6),
                            "delta_vs_a20": round(float((by_t - a20_by_t).mean()), 6),
                            "delta_vs_a22": round(float((by_t - a22_by_t).mean()), 6),
                            "delta_vs_a24": round(float((by_t - a24_by_t).mean()), 6),
                            "explore_cost_mean": round(float(s_a["explore_cost_sec"].mean()), 4),
                            "completed_pairs_sum": int(s_a["completed_pairs"].sum()),
                            "prod_grp_calls_sum": int((s_a["prod_s1_calls"] + s_a["prod_s2_calls"]).sum()),
                            "gate_changes_sum": int(s_a["gate_changes_count"].sum()),
                        }
                    )

    (OUT_DIR / "natural_sweep_summary.json").write_text(
        json.dumps(
            {
                "n_natural_trajectories": len(df),
                "n_single_struct_trajectories": len(df_ss),
                "all_audit_ok": bool(df["audit_ok"].all() and df_ss["audit_ok"].all()),
                "all_prefix_verified": bool(
                    df["prefix_verified"].all() and df_ss["prefix_verified"].all()
                ),
                "max_overspend_sec": float(max(df["overspend_sec"].max(), df_ss["overspend_sec"].max())),
                "max_explore_overspend_sec": float(
                    max(df["explore_overspend_sec"].max(), df_ss["explore_overspend_sec"].max())
                ),
                "summary": agg_rows,
            },
            indent=2,
        )
        + "\n"
    )
    return df, df_ss


def run_controlled_sweep(max_workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    guard_sealed_paths()
    cfg = load_config()
    surf = HardwareCostSurface.load()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_frozen_protocol_manifest(OUT_DIR, cfg, surf)

    priors_map = build_all_external_a2_priors(CONTROLLED_TASKS, cfg, surface=surf)
    gate_priors_map = build_external_gate_risk_priors(CONTROLLED_TASKS, cfg, surface=surf)

    jobs = [
        (
            tid,
            priors_map[tid],
            gate_priors_map[tid],
            CONTROLLED_SWEEP_BUDGETS,
            CONTROLLED_SWEEP_ALPHAS,
        )
        for tid in CONTROLLED_TASKS
    ]
    res_list = _run_pool(_eval_controlled_worker, jobs, max_workers)
    sp_rows = [r for sp, _sw in res_list for r in sp]
    sw_rows = [r for _sp, sw in res_list for r in sw]

    df_sp = pd.DataFrame(sp_rows)
    df_sw = pd.DataFrame(sw_rows)
    df_sp.to_csv(OUT_DIR / "controlled_sparse_runs.csv", index=False)
    df_sw.to_csv(OUT_DIR / "selectivity_sweep_runs.csv", index=False)

    # Separate 0% absolute utility table from 1%-30% normalized utility table!
    sw_zero = df_sw[df_sw["target_selectivity"] == 0.0]
    sw_pos = df_sw[df_sw["target_selectivity"] > 0.0]

    summary = {
        "n_controlled_sparse_trajectories": len(df_sp),
        "n_selectivity_sweep_trajectories": len(df_sw),
        "all_audit_ok": bool(df_sp["audit_ok"].all() and df_sw["audit_ok"].all()),
        "all_prefix_verified": bool(df_sp["prefix_verified"].all() and df_sw["prefix_verified"].all()),
        "max_overspend_sec": float(max(df_sp["overspend_sec"].max(), df_sw["overspend_sec"].max())),
        "max_explore_overspend_sec": float(
            max(df_sp["explore_overspend_sec"].max(), df_sw["explore_overspend_sec"].max())
        ),
        "controlled_sparse_by_regime": df_sp.groupby(["budget_mult", "regime", "arm", "alpha"], as_index=False)
        .agg(
            u_norm=("u_norm", "mean"),
            prod_s1=("prod_s1_calls", "mean"),
            prod_s2=("prod_s2_calls", "mean"),
            gate_changes=("gate_changes_count", "sum"),
            explore_cost=("explore_cost_sec", "mean"),
            completed_pairs=("completed_pairs", "mean"),
        )
        .to_dict(orient="records"),
        "selectivity_sweep_pos": sw_pos.groupby(
            ["budget_mult", "target_selectivity", "arm", "alpha"], as_index=False
        )
        .agg(
            u_norm=("u_norm", "mean"),
            prod_s1=("prod_s1_calls", "mean"),
            prod_s2=("prod_s2_calls", "mean"),
            gate_changes=("gate_changes_count", "sum"),
            explore_cost=("explore_cost_sec", "mean"),
            completed_pairs=("completed_pairs", "mean"),
        )
        .to_dict(orient="records"),
        "selectivity_sweep_zero_abs_utility": sw_zero.groupby(
            ["budget_mult", "arm", "alpha"], as_index=False
        )
        .agg(
            abs_utility=("utility", "mean"),
            fp=("fp", "mean"),
            prod_s1=("prod_s1_calls", "mean"),
            prod_s2=("prod_s2_calls", "mean"),
            gate_changes=("gate_changes_count", "sum"),
            explore_cost=("explore_cost_sec", "mean"),
        )
        .to_dict(orient="records"),
    }
    (OUT_DIR / "controlled_sweep_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return df_sp, df_sw


def main() -> None:
    parser = argparse.ArgumentParser(description="Main 3 vNext Stage A2.4 / A2.5 runner")
    parser.add_argument(
        "--mode",
        choices=("pilot3", "natural_sweep", "controlled_sweep", "all"),
        default="pilot3",
    )
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.mode in ("pilot3", "all"):
        df_p = run_pilot3(max_workers=min(args.workers, 3))
        print(f"[pilot3] done: {len(df_p)} trajectories in {time.perf_counter() - t0:.1f}s")
    if args.mode in ("natural_sweep", "all"):
        t1 = time.perf_counter()
        df_n, df_ss = run_natural_sweep(max_workers=args.workers)
        print(
            f"[natural_sweep] done: {len(df_n)} natural + {len(df_ss)} single-struct "
            f"trajectories in {time.perf_counter() - t1:.1f}s"
        )
    if args.mode in ("controlled_sweep", "all"):
        t2 = time.perf_counter()
        df_sp, df_sw = run_controlled_sweep(max_workers=min(args.workers, 4))
        print(
            f"[controlled_sweep] done: {len(df_sp)} sparse + {len(df_sw)} sweep "
            f"trajectories in {time.perf_counter() - t2:.1f}s"
        )


if __name__ == "__main__":
    main()
