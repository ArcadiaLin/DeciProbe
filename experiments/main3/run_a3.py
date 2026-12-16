"""Main 3 vNext Stage A3 verification: Dual-target boundary-binned Beta calibration &
arrival-stream random 9B pairing on top of frozen Stage A2 winner (`A2.2_hw_prescreen`).

Strictly adheres to `docs/experiments/main3/vnext-optimization-plan.md` (§1.1, §3.4, §4.2):
- External human-gold tasks only (zero SemCEB tasks or priors; zero sealed-holdout access).
- Evaluates the 4-arm Stage A3 ladder under identical budgets, seeds, and `HardwareCostSurface` (`W=32`):
  * `A3.0_frozen_platt`: frozen S0 Platt calibration (`A2.2_hw_prescreen` baseline)
  * `A3.1_offline_beta`: pure offline dual-target PAVA-monotone binned Beta calibration (0 online anchors)
  * `A3.2_probe_reuse_only`: offline binned Beta + VOI-gated random boundary 9B pairing (reuses paid 9B
    judgments for final admission, does NOT update bin calibration table)
  * `A3.3_online_beta`: offline binned Beta + identical VOI-gated random boundary 9B pairing +
    drift-gated single-shrinkage Bayesian log-odds update on Gold bin probabilities
- Separately evaluates three offline prior regimes (`in_domain`, cross-task external `loto`, `cold_start`)
  and reports BOTH Human-Gold Utility (`u_norm_gold`) and Fixed-Protocol 9B Proxy Utility (`u_norm_9b`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import pickle
import time
from dataclasses import asdict, dataclass, replace
from math import fsum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.calibration import fit_platt
from eval.loaders import EXT8_HUMAN_GOLD, load_external_natural_bundle
from eval.metrics import utility as eval_utility
from experiments.main1.run import guard_sealed_paths
from system.catalog import Catalog
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer1.partitions import SinglePartition
from system.layer2.structures import S0_Pointwise
from system.layer3.calibration import FrozenPlatt
from system.layer3.online import OnlinePartitionSelector
from system.layer3.valuation import EscalationBin, PairedEscalationVOI
from system.layer3.vnext import (
    BinnedBetaEstimator,
    BinnedBetaTierTable,
    OnlineBinnedBetaPolicy,
    VNextGroupPolicy,
    fit_boundary_escalation_profile,
    fit_dual_target_binned_beta,
)
from system.layer3.voi import COLD_START_GROUP_RISK_STATS, GroupRiskStats
from system.runner import audit_trace, run

from .assembly import default_runtime_kwargs, parse_partition_selection, sample_size_m0
from .priors import feature_costs_for_task, load_config
from .provenance import git_commit
from .run_a2 import (
    EXT_GROUP_CAL_TASKS,
    STAGE_A2_NATURAL_TASKS,
    _extract_cal_group_observations,
    build_a2_candidate_partitioners,
)

STAGE_A3_TASKS: tuple[str, ...] = STAGE_A2_NATURAL_TASKS
SMOKE_A3_TASKS: tuple[str, ...] = (
    "biodex_reaction",
    "movie_negative",
    "enron_pipeline",
)
STAGE_A3_REGIMES: tuple[str, ...] = (
    "in_domain",
    "loto",
    "cold_start",
)
STAGE_A3_ARMS: tuple[str, ...] = (
    "A3.0_frozen_platt",
    "A3.1_offline_beta",
    "A3.2_probe_reuse_only",
    "A3.3_online_beta",
)
STAGE_A3_BUDGETS: tuple[float, ...] = (0.15, 0.60, 2.00)
SMOKE_A3_BUDGETS: tuple[float, ...] = (0.15, 2.00)
STAGE_A3_LIMITS: tuple[tuple[str, float | None], ...] = (
    ("exhaustive", None),
    ("0.25", 0.25),
)
SMOKE_A3_LIMITS: tuple[tuple[str, float | None], ...] = (("exhaustive", None),)
STAGE_A3_SEEDS: tuple[int, ...] = (20261211, 20261212)
SMOKE_A3_SEEDS: tuple[int, ...] = (20261211,)

COLD_START_SIGNAL_RATES: dict[str, tuple[float, float]] = {
    "tdec_0p8b": (0.80, 0.20),
    "tdec_2b": (0.84, 0.16),
    "tdec_4b": (0.88, 0.12),
    "tdec_9b": (0.92, 0.08),
}
COLD_START_WITNESS_HIT_RATES: dict[str, float] = {
    "tdec_0p8b": 0.70,
    "tdec_2b": 0.76,
    "tdec_4b": 0.82,
    "tdec_9b": 0.88,
}

OUT_DIR = Path("runs/main3/vnext-a3")


@dataclass(frozen=True)
class ExternalA3RegimePriors:
    task_id: str
    regime: str
    sources: tuple[str, ...]
    platt_calibration: tuple[tuple[str, str, str, float, float], ...]
    beta_tables: dict[str, BinnedBetaTierTable]
    signal_rates: dict[str, tuple[float, float]]
    boundary_escalation: dict[str, tuple[EscalationBin, ...]]
    group_risk_stats: dict[tuple[str, str], GroupRiskStats]
    witness_hit_rates: dict[str, float]


def _extract_cal_s0_records(
    task_id: str,
    tiers: tuple[str, ...],
    surface: HardwareCostSurface,
    *,
    ref_tier: str = "tdec_9b",
    ref_thr: float = 0.50,
) -> tuple[
    tuple[tuple[str, str, str, float, float], ...],
    list[tuple[str, dict[str, float], float, float]],
]:
    """Return `(own_platt_cal, item_rows)` from `task_id`'s external `cal` split.

    Each entry in `item_rows` is `(cid, {tier: p_raw}, y_gold, y_ref9b_fixed)`.
    """
    if task_id.startswith("semceb_") or task_id not in EXT8_HUMAN_GOLD:
        raise ValueError(f"SemCEB or non-EXT8 task forbidden: {task_id!r}")
    cal_b, cal_truth = load_external_natural_bundle(
        task_id,
        split="cal",
        tiers=tiers,
        cost_mode="hardware_surface",
        surface=surface,
        feature_costs=(),
        include_groups=False,
    )
    cat = Catalog(cal_b.actions, rates=cal_b.rates, calibration=cal_b.calibration)
    obs_map = {o.key: o for o in cal_b.observations}
    s0_c = S0_Pointwise()

    rows: list[tuple[str, dict[str, float], float, float]] = []
    for cid, y in cal_truth.labels.items():
        if y is None:
            continue
        r_act = cat.point.get((ref_tier, cid))
        if r_act is None:
            continue
        r_obs = obs_map.get(r_act.key)
        if r_obs is None or r_obs.invalid:
            continue
        q_raw_9b = float(s0_c.decode((r_obs,)))
        y_9b = 1.0 if q_raw_9b >= ref_thr else 0.0
        p_by_t: dict[str, float] = {}
        for t in tiers:
            act_t = cat.point.get((t, cid))
            if act_t is None:
                continue
            o_t = obs_map.get(act_t.key)
            if o_t is not None and not o_t.invalid:
                p_by_t[t] = float(s0_c.decode((o_t,)))
        if len(p_by_t) == len(tiers):
            rows.append((str(cid), p_by_t, float(y), y_9b))
    s0_cal = tuple(c for c in cal_b.calibration if c[0] == "S0")
    return s0_cal, rows


def _fit_s0_rates_and_escalation(
    item_rows: list[tuple[str, dict[str, float], float, float]],
    platt_cal: tuple[tuple[str, str, str, float, float], ...],
    tiers: tuple[str, ...],
    allowed_pairs: list[tuple[str, ...]],
    weights: tuple[float, float, float],
) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[EscalationBin, ...]]]:
    """Fit `signal_rates` and `boundary_escalation` from calibrated probabilities on `item_rows`."""
    from scipy.special import expit, logit

    coeff_map = {(kind, tr): (float(a), float(b)) for kind, tr, _bk, a, b in platt_cal if kind == "S0"}

    def _cal_p(tr: str, p_raw: float) -> float:
        ab = coeff_map.get(("S0", tr))
        if ab is None:
            return float(p_raw)
        x = float(logit(np.clip(p_raw, 1e-6, 1.0 - 1e-6)))
        return float(expit(ab[0] * x + ab[1]))

    q = QueryContract(weights=weights)
    counts = {t: [0, 0, 0, 0] for t in tiers}
    cal_probs: list[tuple[dict[str, float], float]] = []
    for _cid, raw_map, y_g, _y9 in item_rows:
        cp = {t: _cal_p(t, raw_map[t]) for t in tiers if t in raw_map}
        cal_probs.append((cp, y_g))
        for t, p_v in cp.items():
            pred = q.gain(p_v) >= -1e-15
            if int(round(y_g)) == 1:
                counts[t][1] += 1
                counts[t][0] += int(pred)
            else:
                counts[t][3] += 1
                counts[t][2] += int(pred)

    sig_rates = {
        t: (
            float((counts[t][0] + 1.0) / (counts[t][1] + 2.0)) if counts[t][1] > 0 else 0.85,
            float((counts[t][2] + 1.0) / (counts[t][3] + 2.0)) if counts[t][3] > 0 else 0.15,
        )
        for t in tiers
    }
    b_esc: dict[str, tuple[EscalationBin, ...]] = {}
    for lo, hi in allowed_pairs:
        recs = [(cp[lo], cp[hi], yg) for cp, yg in cal_probs if lo in cp and hi in cp]
        b_esc[f"{lo}->{hi}"] = (
            fit_boundary_escalation_profile(recs, weights=weights)
            if recs
            else (EscalationBin(0.0, 1.0),)
        )
    return sig_rates, b_esc


def _fit_group_priors_from_obs(
    own_rows: list[tuple],
    loto_by_task: dict[str, list[tuple]],
    tiers: tuple[str, ...],
    *,
    use_own: bool,
) -> tuple[dict[tuple[str, str], GroupRiskStats], dict[str, float]]:
    def _slice_rates(rows: list[tuple], kind: str, tier: str) -> dict[str, tuple[int, int]]:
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
    grp_stats: dict[tuple[str, str], GroupRiskStats] = {}
    hit_rates: dict[str, float] = {}

    for tr in tiers:
        loto_hits = []
        for lt_rows in loto_by_task.values():
            ch, dh = _slice_rates(lt_rows, "S2", tr)["hit"]
            if dh > 0:
                loto_hits.append(ch / float(dh))
        mu_hit = (fsum(loto_hits) / len(loto_hits)) if loto_hits else COLD_START_WITNESS_HIT_RATES.get(tr, 0.80)
        if use_own and own_rows:
            och, odh = _slice_rates(own_rows, "S2", tr)["hit"]
            hit_rates[tr] = float((och + m_eb_hit * mu_hit) / (odh + m_eb_hit))
        else:
            hit_rates[tr] = float(mu_hit)

        for kind in ("S1", "S2"):
            fb = COLD_START_GROUP_RISK_STATS[kind, tr]
            loto_per_task = [_slice_rates(lt_rows, kind, tr) for lt_rows in loto_by_task.values()]

            def _loto_mean(mk: str, dv: float) -> float:
                vals = [d[mk][0] / float(d[mk][1]) for d in loto_per_task if d[mk][1] > 0]
                return (fsum(vals) / len(vals)) if vals else dv

            mu_eo = _loto_mean("eo", fb.empty_open_rate)
            mu_nc = _loto_mean("nc", fb.nonempty_close_rate)
            if use_own and own_rows:
                od = _slice_rates(own_rows, kind, tr)
                eo = (od["eo"][0] + m_eb * mu_eo) / (od["eo"][1] + m_eb)
                nc = (od["nc"][0] + m_eb * mu_nc) / (od["nc"][1] + m_eb)
            else:
                eo = mu_eo
                nc = mu_nc

            if kind == "S2":
                mu_es = _loto_mean("es", fb.empty_single_rate)
                mu_ns = _loto_mean("ns", fb.nonempty_single_rate)
                if use_own and own_rows:
                    od = _slice_rates(own_rows, kind, tr)
                    es = min(eo, (od["es"][0] + m_eb * mu_es) / (od["es"][1] + m_eb))
                    ns = (od["ns"][0] + m_eb * mu_ns) / (od["ns"][1] + m_eb)
                else:
                    es = min(eo, mu_es)
                    ns = mu_ns
                if nc + ns > 1.0:
                    ns = max(0.0, 1.0 - nc)
            else:
                es = 0.0
                ns = 0.0

            grp_stats[kind, tr] = GroupRiskStats(
                empty_open_rate=float(eo),
                nonempty_close_rate=float(nc),
                nonempty_single_rate=float(ns),
                empty_single_rate=float(es),
            )
    return grp_stats, hit_rates


def _serialize_priors(p: ExternalA3RegimePriors) -> dict[str, Any]:
    return {
        "task_id": p.task_id,
        "regime": p.regime,
        "sources": p.sources,
        "platt_calibration": p.platt_calibration,
        "beta_tables": {k: asdict(v) for k, v in p.beta_tables.items()},
        "signal_rates": p.signal_rates,
        "boundary_escalation": {
            k: [asdict(b) for b in bins]
            for k, bins in p.boundary_escalation.items()
        },
        "group_risk_stats": {k: asdict(v) for k, v in p.group_risk_stats.items()},
        "witness_hit_rates": p.witness_hit_rates,
    }


def _deserialize_priors(d: dict[str, Any]) -> ExternalA3RegimePriors:
    return ExternalA3RegimePriors(
        task_id=str(d["task_id"]),
        regime=str(d["regime"]),
        sources=tuple(d["sources"]),
        platt_calibration=tuple(tuple(x) for x in d["platt_calibration"]),
        beta_tables={k: BinnedBetaTierTable(**v) for k, v in d["beta_tables"].items()},
        signal_rates={k: (float(v[0]), float(v[1])) for k, v in d["signal_rates"].items()},
        boundary_escalation={
            k: tuple(
                EscalationBin(
                    **{
                        **b,
                        "samples": tuple(tuple(map(float, s)) for s in b.get("samples", ())),
                    }
                )
                for b in bins
            )
            for k, bins in d["boundary_escalation"].items()
        },
        group_risk_stats={k: GroupRiskStats(**v) for k, v in d["group_risk_stats"].items()},
        witness_hit_rates={k: float(v) for k, v in d["witness_hit_rates"].items()},
    )


def build_all_a3_priors(
    tasks: tuple[str, ...],
    regimes: tuple[str, ...],
    cfg: dict[str, Any],
    *,
    surface: HardwareCostSurface | None = None,
    cache_path: Path | None = OUT_DIR / "a3_priors_cache.pkl",
) -> dict[tuple[str, str], ExternalA3RegimePriors]:
    """Fit zero-SemCEB, zero-test-leakage priors for `(task_id, regime)` across `in_domain`, `loto`, `cold_start`."""
    for tid in tasks:
        if tid.startswith("semceb_") or tid not in EXT8_HUMAN_GOLD:
            raise ValueError(f"SemCEB or non-EXT8 task forbidden: {tid!r}")
    for reg in regimes:
        if reg not in STAGE_A3_REGIMES:
            raise ValueError(f"unknown Stage A3 regime: {reg!r}")

    surf = surface if surface is not None else HardwareCostSurface.load()
    stamp = hashlib.sha256(
        json.dumps(
            {
                "version": "vnext_a3_priors_v1",
                "surface_version": surf.version,
                "ext8_pool": sorted(EXT8_HUMAN_GOLD),
                "ext_group_pool": EXT_GROUP_CAL_TASKS,
                "in_domain_strength": 32.0,
                "loto_strength": 4.0,
                "cold_start_strength": 2.0,
                "loto_cap_per_task": 1000,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    wanted_keys = {(t, r) for t in tasks for r in regimes}
    if cache_path is not None and cache_path.exists():
        try:
            with cache_path.open("rb") as f:
                cached = pickle.load(f)
        except Exception:
            cached = None
        if isinstance(cached, dict) and cached.get("__stamp__") == stamp:
            raw_map = cached.get("priors", {})
            if wanted_keys <= set(raw_map.keys()):
                return {k: _deserialize_priors(raw_map[k]) for k in wanted_keys}

    tiers = tuple(cfg["dm_tiers"])
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    allowed_pairs = [tuple(p) for p in cfg["escalation"]["allowed_pairs"]]
    gr_cfg = cfg["group_routing"]
    s1_thr = float(gr_cfg["s1_gate_threshold"])
    s2_thrs = tuple(float(x) for x in gr_cfg["s2_gate_thresholds"])

    need_cal = any(r in ("in_domain", "loto") for r in regimes)
    s0_cal_by_task: dict[str, tuple[tuple[tuple[str, str, str, float, float], ...], list]] = {}
    grp_cal_by_task: dict[str, list[tuple]] = {}
    if need_cal:
        s0_pool = tuple(sorted(EXT8_HUMAN_GOLD)) if "loto" in regimes else tuple(dict.fromkeys(tasks))
        for ct in s0_pool:
            s0_cal_by_task[ct] = _extract_cal_s0_records(ct, tiers, surf)
        for gt in EXT_GROUP_CAL_TASKS:
            grp_cal_by_task[gt] = _extract_cal_group_observations(
                gt, tiers, surf, s1_thr, (s2_thrs[0], s2_thrs[1])
            )

    built: dict[tuple[str, str], ExternalA3RegimePriors] = {}
    for tid in tasks:
        for reg in regimes:
            if reg == "cold_start":
                beta_tbls = {
                    t: fit_dual_target_binned_beta(t, (), cold_start_strength=2.0) for t in tiers
                }
                empty_esc = {f"{lo}->{hi}": (EscalationBin(0.0, 1.0),) for lo, hi in allowed_pairs}
                built[tid, reg] = ExternalA3RegimePriors(
                    task_id=tid,
                    regime=reg,
                    sources=(),
                    platt_calibration=(),
                    beta_tables=beta_tbls,
                    signal_rates=dict(COLD_START_SIGNAL_RATES),
                    boundary_escalation=empty_esc,
                    group_risk_stats=dict(COLD_START_GROUP_RISK_STATS),
                    witness_hit_rates=dict(COLD_START_WITNESS_HIT_RATES),
                )
            elif reg == "in_domain":
                own_platt, own_items = s0_cal_by_task[tid]
                beta_tbls = {
                    t: fit_dual_target_binned_beta(
                        t,
                        [(rm[t], yg, y9) for _c, rm, yg, y9 in own_items],
                        max_bin_strength=32.0,
                    )
                    for t in tiers
                }
                sig_r, b_esc = _fit_s0_rates_and_escalation(
                    own_items, own_platt, tiers, allowed_pairs, weights
                )
                loto_grp = {gt: rows for gt, rows in grp_cal_by_task.items() if gt != tid}
                own_grp = grp_cal_by_task.get(tid, [])
                grp_st, hit_r = _fit_group_priors_from_obs(own_grp, loto_grp, tiers, use_own=True)
                srcs = (tid,) + tuple(gt for gt in EXT_GROUP_CAL_TASKS if gt != tid)
                built[tid, reg] = ExternalA3RegimePriors(
                    task_id=tid,
                    regime=reg,
                    sources=srcs,
                    platt_calibration=own_platt,
                    beta_tables=beta_tbls,
                    signal_rates=sig_r,
                    boundary_escalation=b_esc,
                    group_risk_stats=grp_st,
                    witness_hit_rates=hit_r,
                )
            elif reg == "loto":
                other_s0_tasks = tuple(ct for ct in sorted(EXT8_HUMAN_GOLD) if ct != tid)
                pooled_items: list[tuple[str, dict[str, float], float, float]] = []
                for ot in other_s0_tasks:
                    _op, o_rows = s0_cal_by_task[ot]
                    ranked = sorted(
                        o_rows,
                        key=lambda r, task_tag=ot: hashlib.sha256(
                            f"a3_loto_cal|{task_tag}|{r[0]}".encode()
                        ).digest(),
                    )
                    pooled_items.extend(ranked[:1000])

                loto_platt = tuple(
                    ("S0", t, "", *fit_platt([(rm[t], yg) for _c, rm, yg, _y9 in pooled_items]))
                    for t in tiers
                )
                beta_tbls = {
                    t: fit_dual_target_binned_beta(
                        t,
                        [(rm[t], yg, y9) for _c, rm, yg, y9 in pooled_items],
                        max_bin_strength=4.0,
                    )
                    for t in tiers
                }
                sig_r, b_esc = _fit_s0_rates_and_escalation(
                    pooled_items, loto_platt, tiers, allowed_pairs, weights
                )
                loto_grp = {gt: rows for gt, rows in grp_cal_by_task.items() if gt != tid}
                grp_st, hit_r = _fit_group_priors_from_obs([], loto_grp, tiers, use_own=False)
                built[tid, reg] = ExternalA3RegimePriors(
                    task_id=tid,
                    regime=reg,
                    sources=other_s0_tasks,
                    platt_calibration=loto_platt,
                    beta_tables=beta_tbls,
                    signal_rates=sig_r,
                    boundary_escalation=b_esc,
                    group_risk_stats=grp_st,
                    witness_hit_rates=hit_r,
                )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        existing_raw: dict[tuple[str, str], dict[str, Any]] = {}
        if cache_path.exists():
            try:
                with cache_path.open("rb") as f:
                    old = pickle.load(f)
                if isinstance(old, dict) and old.get("__stamp__") == stamp:
                    existing_raw = dict(old.get("priors", {}))
            except Exception:
                existing_raw = {}
        for k, v in built.items():
            existing_raw[k] = _serialize_priors(v)
        tmp_p = cache_path.with_suffix(f".{os.getpid()}.tmp.pkl")
        with tmp_p.open("wb") as f:
            pickle.dump({"__stamp__": stamp, "priors": existing_raw}, f)
        tmp_p.replace(cache_path)
    return built


def build_a3_arm(
    arm_name: str,
    task_id: str,
    n_candidates: int,
    priors: ExternalA3RegimePriors,
    surface: HardwareCostSurface,
    cfg: dict[str, Any],
    *,
    seed: int,
    wave_size: int = 32,
) -> tuple[object, dict[str, Any], dict[tuple[str, str], Any]]:
    """Build `(policy, run_kwargs, hw_curves)` for one Stage A3 arm on top of frozen `A2.2`."""
    tiers = tuple(cfg["dm_tiers"])
    fa = cfg["feature_access"]
    ft_cfg = cfg["first_touch"]
    gr_cfg = cfg["group_routing"]
    max_w = int(cfg["escalation"]["max_actions_per_wave"])
    m0 = sample_size_m0(n_candidates, cfg)
    part_specs = build_a2_candidate_partitioners(cfg)

    kw = default_runtime_kwargs(cfg, task_id, include_s4_admission=False)
    kw["partitioner"] = SinglePartition()
    hw_curves = surface.as_catalog_curves(wave_size=wave_size)
    kw["curves"] = hw_curves

    esc_valuer = PairedEscalationVOI(
        profiles=priors.boundary_escalation,
        fallback_valuer=None,
    )
    base_a22 = VNextGroupPolicy(
        tiers=tiers,
        signal_rates=priors.signal_rates,
        escalation_valuer=esc_valuer,
        default_prevalence=float(ft_cfg["default_prior"]),
        prior_strength=float(ft_cfg["prior_items"]),
        frontier_window=max_w,
        ucb_z=1.645,
        ucb_high_tier_quota=max_w,
        enforce_upgrade_break_even=True,
        max_actions_per_wave=max_w,
        enable_groups=True,
        group_structures=("S1", "S2"),
        group_sizes=tuple(int(k) for k in gr_cfg["group_sizes"]),
        min_fresh=int(gr_cfg["min_fresh"]),
        enable_prescreen=True,
        tok_ratio_cap=None,
        risk_stats=priors.group_risk_stats,
        length_risk_models={},
        witness_hit_rates=priors.witness_hit_rates,
        prior_groups=float(gr_cfg["prior_groups"]),
        pilot_groups=2,
        min_groups_for_pilot=8,
        min_groups_no_pilot=4,
        max_groups_per_wave=12,
        seed=seed,
    )

    if arm_name == "A3.0_frozen_platt":
        inner_for_sel: object = base_a22
        kw["estimator"] = FrozenPlatt()
    elif arm_name == "A3.1_offline_beta":
        inner_for_sel = base_a22
        kw["estimator"] = BinnedBetaEstimator(tables=priors.beta_tables, allow_online_update=False)
    elif arm_name == "A3.2_probe_reuse_only":
        inner_for_sel = OnlineBinnedBetaPolicy(
            inner=base_a22,
            tables=priors.beta_tables,
            apply_drift_update=False,
            seed=seed,
        )
        kw["estimator"] = BinnedBetaEstimator(tables=priors.beta_tables, allow_online_update=False)
    elif arm_name == "A3.3_online_beta":
        inner_for_sel = OnlineBinnedBetaPolicy(
            inner=base_a22,
            tables=priors.beta_tables,
            apply_drift_update=True,
            seed=seed,
        )
        kw["estimator"] = BinnedBetaEstimator(tables=priors.beta_tables, allow_online_update=True)
    else:
        raise ValueError(f"unknown Stage A3 arm: {arm_name!r}")

    s1_eo_4b = priors.group_risk_stats["S1", "tdec_4b"].empty_open_rate
    sel = OnlinePartitionSelector(
        inner=inner_for_sel,
        probe_tier=str(fa["probe_tier"]),
        sample_size=m0,
        candidates=part_specs,
        selection_objective="budgeted_utility",
        feature_access="sample_then_full",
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


def _build_9b_proxy_labels(
    bundle,
    known_cids: set[str],
    weights: tuple[float, float, float],
    *,
    ref_tier: str = "tdec_9b",
    fixed_thr: float = 0.50,
) -> tuple[dict[str, int], dict[str, int]]:
    """Return `(fixed_9b_labels, indomain_calibrated_9b_labels)` over `known_cids`."""
    cat = Catalog(bundle.actions, rates=bundle.rates, calibration=bundle.calibration)
    obs_map = {o.key: o for o in bundle.observations}
    s0_c = S0_Pointwise()
    platt = FrozenPlatt()
    q = QueryContract(weights=weights)

    y_fixed: dict[str, int] = {}
    y_cal: dict[str, int] = {}
    for cid in known_cids:
        act = cat.point.get((ref_tier, cid))
        if act is None:
            continue
        o = obs_map.get(act.key)
        if o is None or o.invalid:
            y_fixed[cid] = 0
            y_cal[cid] = 0
        else:
            p_raw = float(s0_c.decode((o,)))
            p_cal = float(platt.estimate(p_raw, act, cat))
            y_fixed[cid] = 1 if p_raw >= fixed_thr else 0
            y_cal[cid] = 1 if q.gain(p_cal) >= -1e-15 else 0
    return y_fixed, y_cal


def _eval_against_labels(
    returned: tuple[str, ...],
    labels: dict[str, int],
    limit_k: int | None,
    weights: tuple[float, float, float],
) -> tuple[float, float, int, int, int, float, float]:
    m_star = sum(1 for y in labels.values() if y == 1)
    ret = [cid for cid in returned if cid in labels]
    tp = sum(1 for cid in ret if labels[cid] == 1)
    fp = len(ret) - tp
    m_target = m_star if limit_k is None else min(int(limit_k), m_star)
    u_val = float(eval_utility(tp, fp, m_star, limit_k, weights))
    u_norm = (u_val / float(m_target)) if m_target > 0 else float("nan")
    prec = (tp / float(len(ret))) if ret else 0.0
    rec = (tp / float(m_target)) if m_target > 0 else float("nan")
    return u_val, u_norm, m_star, tp, fp, prec, rec


def _parse_binned_beta_diagnostics(outcome) -> dict[str, Any]:
    comp = dict(outcome.components)
    raw = comp.get("binned_beta_records")
    if not raw:
        return {
            "paid_anchors_total": 0,
            "paid_anchors_0p8b": 0,
            "paid_anchors_2b": 0,
            "paid_anchors_4b": 0,
            "directed_9b_reviews": 0,
            "anchor_cost_sec": 0.0,
            "z_drift_0p8b": 0.0,
            "z_drift_2b": 0.0,
            "z_drift_4b": 0.0,
            "status_0p8b": "none",
            "status_2b": "none",
            "status_4b": "none",
            "any_drift_adjusted": 0,
            "anchor_signature": "",
        }
    recs = json.loads(raw)
    by_t = {r["target_tier"]: r for r in recs}
    sig_payload = [
        (r["target_tier"], r["anchor_ids_by_bin"])
        for r in sorted(recs, key=lambda x: x["target_tier"])
    ]
    sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode()).hexdigest()[:16]
    return {
        "paid_anchors_total": int(sum(int(r["paid_anchors"]) for r in recs)),
        "paid_anchors_0p8b": int(by_t.get("tdec_0p8b", {}).get("paid_anchors", 0)),
        "paid_anchors_2b": int(by_t.get("tdec_2b", {}).get("paid_anchors", 0)),
        "paid_anchors_4b": int(by_t.get("tdec_4b", {}).get("paid_anchors", 0)),
        "directed_9b_reviews": int(max((int(r["directed_9b_reviews"]) for r in recs), default=0)),
        "anchor_cost_sec": float(fsum(float(r["anchor_cost_sec"]) for r in recs)),
        "z_drift_0p8b": float(by_t.get("tdec_0p8b", {}).get("z_drift", 0.0)),
        "z_drift_2b": float(by_t.get("tdec_2b", {}).get("z_drift", 0.0)),
        "z_drift_4b": float(by_t.get("tdec_4b", {}).get("z_drift", 0.0)),
        "status_0p8b": str(by_t.get("tdec_0p8b", {}).get("status", "none")),
        "status_2b": str(by_t.get("tdec_2b", {}).get("status", "none")),
        "status_4b": str(by_t.get("tdec_4b", {}).get("status", "none")),
        "any_drift_adjusted": int(any(r["status"] == "drift_adjusted" for r in recs)),
        "anchor_signature": sig,
    }


def _worker_run_task_slice(args: tuple[str, tuple[str, ...], tuple[float, ...], tuple[tuple[str, float | None], ...], tuple[int, ...]]) -> list[dict[str, Any]]:
    task_id, regimes, budgets, limits, seeds = args
    guard_sealed_paths([])
    cfg = load_config()
    surf = HardwareCostSurface.load()
    tiers = tuple(cfg["dm_tiers"])
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    wave_size = int(cfg["escalation"]["max_actions_per_wave"])

    priors_map = build_all_a3_priors((task_id,), regimes, cfg, surface=surf)
    feat_costs = feature_costs_for_task(cfg, task_id)
    orig_bundle, truth = load_external_natural_bundle(
        task_id,
        split="test",
        tiers=tiers,
        cost_mode="hardware_surface",
        surface=surf,
        feature_costs=feat_costs,
        include_groups=True,
    )

    known_gold = {cid: int(y) for cid, y in truth.labels.items() if y is not None}
    y_9b_fixed, y_9b_cal = _build_9b_proxy_labels(orig_bundle, set(known_gold), weights)
    n_cand = len(orig_bundle.candidates)
    m_star_gold = sum(1 for y in known_gold.values() if y == 1)
    cat_08 = Catalog(orig_bundle.actions, rates=orig_bundle.rates, feature_costs=orig_bundle.feature_costs)
    c08 = float(fsum(cat_08.price(cat_08.point["tdec_0p8b", c.candidate_id]) for c in orig_bundle.candidates))
    actions_by_key = {a.key: a for a in orig_bundle.actions}

    rows_out: list[dict[str, Any]] = []
    for reg in regimes:
        pri = priors_map[task_id, reg]
        if reg == "in_domain":
            run_bundle = orig_bundle
        else:
            non_s0_cal = tuple(c for c in orig_bundle.calibration if c[0] != "S0")
            run_bundle = replace(
                orig_bundle,
                calibration=(pri.platt_calibration + non_s0_cal) if reg == "loto" else (),
            )

        for b_mult in budgets:
            budget_sec = float(b_mult) * c08
            for lim_label, lim_frac in limits:
                limit_k = None if lim_frac is None else max(1, int(round(float(lim_frac) * m_star_gold)))
                contract = QueryContract(
                    weights=weights,
                    budget=budget_sec,
                    limit=limit_k,
                    wave_size=wave_size,
                )
                for seed in seeds:
                    for arm in STAGE_A3_ARMS:
                        pol, kw, pred_curves = build_a3_arm(
                            arm,
                            task_id,
                            n_cand,
                            pri,
                            surf,
                            cfg,
                            seed=seed,
                            wave_size=wave_size,
                        )
                        t0 = time.perf_counter()
                        out = run(contract, pol, run_bundle, **kw)
                        run_ms = (time.perf_counter() - t0) * 1000.0
                        rep = audit_trace(out, run_bundle, curves=pred_curves)

                        u_g, un_g, ms_g, tp_g, fp_g, pr_g, rc_g = _eval_against_labels(
                            out.returned, known_gold, limit_k, weights
                        )
                        u_9, un_9, ms_9, tp_9, fp_9, pr_9, rc_9 = _eval_against_labels(
                            out.returned, y_9b_fixed, limit_k, weights
                        )
                        u_9c, un_9c, ms_9c, _tp9c, _fp9c, _pr9c, _rc9c = _eval_against_labels(
                            out.returned, y_9b_cal, limit_k, weights
                        )

                        tier_calls = {"tdec_0p8b": 0, "tdec_2b": 0, "tdec_4b": 0, "tdec_9b": 0}
                        s1_calls = 0
                        s2_calls = 0
                        for w in out.traces:
                            for a in w.dispatched:
                                if a.tier in tier_calls:
                                    tier_calls[a.tier] += 1
                                if a.kind == "S1":
                                    s1_calls += 1
                                elif a.kind == "S2":
                                    s2_calls += 1

                        sel = parse_partition_selection(out)
                        cal_diag = _parse_binned_beta_diagnostics(out)

                        rows_out.append(
                            {
                                "regime": reg,
                                "task_id": task_id,
                                "n_candidates": n_cand,
                                "m_star_gold": ms_g,
                                "m_star_9b": ms_9,
                                "m_star_9b_cal": ms_9c,
                                "budget_mult": float(b_mult),
                                "limit_label": lim_label,
                                "limit_k": -1 if limit_k is None else int(limit_k),
                                "seed": int(seed),
                                "arm": arm,
                                "audit_ok": True,
                                "run_ms": round(run_ms, 2),
                                "utility_gold": u_g,
                                "u_norm_gold": un_g,
                                "tp_gold": tp_g,
                                "fp_gold": fp_g,
                                "precision_gold": pr_g,
                                "recall_gold": rc_g,
                                "utility_9b": u_9,
                                "u_norm_9b": un_9,
                                "tp_9b": tp_9,
                                "fp_9b": fp_9,
                                "precision_9b": pr_9,
                                "recall_9b": rc_9,
                                "utility_9b_cal": u_9c,
                                "u_norm_9b_cal": un_9c,
                                "returned_count": len([c for c in out.returned if c in known_gold]),
                                "cost_sec": float(out.cost),
                                "budget_sec": budget_sec,
                                "budget_utilization": (float(out.cost) / budget_sec) if budget_sec > 0 else 0.0,
                                "overspend_sec": float(rep.overspend if rep.overspend > 1e-9 else 0.0),
                                "overspend_flag": int(rep.overspend > 1e-9),
                                "c08_sec": c08,
                                "stop_reason": out.stop_reason,
                                "waves": len(out.traces),
                                "chosen_partition": sel["chosen_name"] if sel else "single",
                                "feature_fee_sec": float(sel["feature_fee"]) if sel else 0.0,
                                "s1_calls": s1_calls,
                                "s2_calls": s2_calls,
                                "calls_0p8b": tier_calls["tdec_0p8b"],
                                "calls_2b": tier_calls["tdec_2b"],
                                "calls_4b": tier_calls["tdec_4b"],
                                "calls_9b": tier_calls["tdec_9b"],
                                **cal_diag,
                            }
                        )
    return rows_out


def summarize_a3_results(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build equal-task-weighted contrast table and per-task table across regimes and budgets."""
    task_means = (
        df.groupby(["regime", "budget_mult", "limit_label", "task_id", "arm"], as_index=False)[
            [
                "u_norm_gold",
                "u_norm_9b",
                "u_norm_9b_cal",
                "cost_sec",
                "paid_anchors_total",
                "anchor_cost_sec",
                "directed_9b_reviews",
                "any_drift_adjusted",
                "overspend_flag",
            ]
        ]
        .mean()
    )

    contrast_rows: list[dict[str, Any]] = []
    pairs = [
        ("A3.1_offline_beta", "A3.0_frozen_platt", "offline_beta_vs_platt"),
        ("A3.2_probe_reuse_only", "A3.1_offline_beta", "anchor_reuse_vs_offline_beta"),
        ("A3.3_online_beta", "A3.2_probe_reuse_only", "pure_calibration_update_gain"),
        ("A3.3_online_beta", "A3.0_frozen_platt", "online_beta_vs_platt"),
        ("A3.3_online_beta", "A3.1_offline_beta", "online_beta_vs_offline_beta"),
    ]
    for (reg, b_mult, lim_lbl), grp in task_means.groupby(["regime", "budget_mult", "limit_label"]):
        piv_g = grp.pivot(index="task_id", columns="arm", values="u_norm_gold")
        piv_9 = grp.pivot(index="task_id", columns="arm", values="u_norm_9b")
        piv_9c = grp.pivot(index="task_id", columns="arm", values="u_norm_9b_cal")

        # Exact anchor pairing rate between A3.2 and A3.3 on raw trajectories in this cell
        raw_sub = df[
            (df["regime"] == reg)
            & (df["budget_mult"] == b_mult)
            & (df["limit_label"] == lim_lbl)
            & (df["arm"].isin(["A3.2_probe_reuse_only", "A3.3_online_beta"]))
        ]
        piv_sig = raw_sub.pivot(index=["task_id", "seed"], columns="arm", values="anchor_signature")
        exact_pair_rate = (
            float((piv_sig["A3.2_probe_reuse_only"] == piv_sig["A3.3_online_beta"]).mean())
            if len(piv_sig) > 0
            else 1.0
        )

        a33_sub = grp[grp["arm"] == "A3.3_online_beta"]
        for lhs, rhs, tag in pairs:
            if lhs not in piv_g.columns or rhs not in piv_g.columns:
                continue
            dg = piv_g[lhs] - piv_g[rhs]
            d9 = piv_9[lhs] - piv_9[rhs]
            d9c = piv_9c[lhs] - piv_9c[rhs]
            contrast_rows.append(
                {
                    "regime": reg,
                    "budget_mult": float(b_mult),
                    "limit_label": lim_lbl,
                    "contrast": tag,
                    "lhs_arm": lhs,
                    "rhs_arm": rhs,
                    "n_tasks": int(len(dg)),
                    "lhs_u_gold": float(piv_g[lhs].mean()),
                    "rhs_u_gold": float(piv_g[rhs].mean()),
                    "delta_u_gold": float(dg.mean()),
                    "wins_gold": int((dg > 1e-9).sum()),
                    "ties_gold": int((dg.abs() <= 1e-9).sum()),
                    "losses_gold": int((dg < -1e-9).sum()),
                    "lhs_u_9b": float(piv_9[lhs].mean()),
                    "rhs_u_9b": float(piv_9[rhs].mean()),
                    "delta_u_9b": float(d9.mean()),
                    "wins_9b": int((d9 > 1e-9).sum()),
                    "ties_9b": int((d9.abs() <= 1e-9).sum()),
                    "losses_9b": int((d9 < -1e-9).sum()),
                    "delta_u_9b_cal": float(d9c.mean()),
                    "a33_mean_anchors": float(a33_sub["paid_anchors_total"].mean()),
                    "a33_anchor_cost_sec": float(a33_sub["anchor_cost_sec"].mean()),
                    "a33_drift_adj_rate": float(a33_sub["any_drift_adjusted"].mean()),
                    "a32_a33_exact_anchor_pair_rate": exact_pair_rate,
                }
            )
    return pd.DataFrame(contrast_rows), task_means


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Main 3 vNext Stage A3 replay verification.")
    ap.add_argument("--mode", choices=("smoke", "stage_a3"), default="stage_a3")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    guard_sealed_paths([])
    t_start = time.perf_counter()
    cfg = load_config()
    surf = HardwareCostSurface.load()

    if args.mode == "smoke":
        tasks = SMOKE_A3_TASKS
        regimes = STAGE_A3_REGIMES
        budgets = SMOKE_A3_BUDGETS
        limits = SMOKE_A3_LIMITS
        seeds = SMOKE_A3_SEEDS
        out_dir = args.out_dir / "smoke"
    else:
        tasks = STAGE_A3_TASKS
        regimes = STAGE_A3_REGIMES
        budgets = STAGE_A3_BUDGETS
        limits = STAGE_A3_LIMITS
        seeds = STAGE_A3_SEEDS
        out_dir = args.out_dir

    out_dir.mkdir(parents=True, exist_ok=True)
    # Warm/populate SHA-256 stamped prior cache in parent before spawning workers
    build_all_a3_priors(tasks, regimes, cfg, surface=surf)

    # Shard by (task_id, (regime,), (budget_mult,), (lim_pair,)) with largest tables scheduled first (LPT)
    task_order = sorted(
        tasks,
        key=lambda t: 0 if t == "biodex_reaction" else (1 if t.startswith("fever_") else 2),
    )
    worker_jobs = [
        (tid, (reg,), (b_m,), (lim_p,), seeds)
        for tid in task_order
        for b_m in sorted(budgets, reverse=True)
        for lim_p in limits
        for reg in regimes
    ]
    n_workers = max(1, min(int(args.workers), len(worker_jobs)))
    all_rows: list[dict[str, Any]] = []
    if n_workers == 1:
        for job in worker_jobs:
            all_rows.extend(_worker_run_task_slice(job))
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for res in ex.map(_worker_run_task_slice, worker_jobs):
                all_rows.extend(res)

    df = pd.DataFrame(all_rows).sort_values(
        ["regime", "budget_mult", "limit_label", "task_id", "seed", "arm"]
    )
    contrasts_df, by_task_df = summarize_a3_results(df)

    runs_csv = out_dir / "stage_a3_runs.csv"
    contrasts_csv = out_dir / "stage_a3_contrasts.csv"
    by_task_csv = out_dir / "stage_a3_by_task.csv"
    manifest_json = out_dir / "manifest.json"

    df.to_csv(runs_csv, index=False)
    contrasts_df.to_csv(contrasts_csv, index=False)
    by_task_df.to_csv(by_task_csv, index=False)

    elapsed_sec = time.perf_counter() - t_start
    manifest = {
        "stage": "Main 3 vNext Stage A3",
        "mode": args.mode,
        "git_commit": git_commit(),
        "hardware_cost_surface_version": surf.version,
        "tasks": list(tasks),
        "regimes": list(regimes),
        "arms": list(STAGE_A3_ARMS),
        "budgets": list(budgets),
        "limits": [k for k, _ in limits],
        "seeds": list(seeds),
        "total_trajectories": int(len(df)),
        "audited_trajectories": int(df["audit_ok"].sum()),
        "overspend_count": int(df["overspend_flag"].sum()),
        "semceb_tasks_included": 0,
        "sealed_holdout_accessed": False,
        "wall_clock_sec": round(elapsed_sec, 2),
    }
    manifest_json.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[Stage A3 ({args.mode})] Completed {len(df)}/{len(df)} audited trajectories "
        f"(overspends={int(df['overspend_flag'].sum())}) in {elapsed_sec:.2f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
