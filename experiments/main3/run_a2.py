"""Main 3 vNext Stage A2 verification: length-aware S1/S2 group cost estimation, zero-GPU pre-screen,
paired S0 pilot/exit, and cal-only length-conditioned group risk ablation.

Strictly adheres to `docs/experiments/main3/vnext-optimization-plan.md` (§1.2, §3.2, §4.2):
- External human-gold tasks only (zero SemCEB tasks or priors; zero sealed-holdout access).
- Evaluates the progressive 5-arm diagnostic ladder under identical budgets, seeds, and settlement:
  * `A2.0_s0_only`: multi-tier S0 + partition + review (`enable_groups=False`)
  * `A2.1_uniform_rate`: + S1/S2 (`k=4, 8`) with uniform per-token linear cost prediction
  * `A2.1_tok90`: + Main 2 `tok_ratio <= 0.90` heuristic pre-screen on uniform per-token cost
  * `A2.2_hw_prescreen`: + `HardwareCostSurface` `(tier, primitive, L, W)` cost prediction &
    zero-GPU physical net-saving / pilot-amortization pre-screen
  * `A2.3_hw_length_risk`: + external `cal`-fitted length-conditioned group risk model
- Keeps constructed workloads (`controlled-sparse-v1`, `selectivity-sweep-v1`) strictly separate
  from natural task means, and isolates `0%` selectivity (`M* = 0`) into its own absolute-utility table.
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
from dataclasses import dataclass
from math import fsum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.loaders import (
    CONTROLLED_REGIME_SPEC,
    EXT8_HUMAN_GOLD,
    load_controlled_sparse_bundle,
    load_external_natural_bundle,
    load_selectivity_sweep_bundle,
)
from eval.metrics import utility as eval_utility
from experiments.main1.run import guard_sealed_paths
from system.catalog import Catalog
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer1.partitions import SinglePartition, ZeroBucketPartition
from system.layer2.structures import S0_Pointwise, S1_Existence, S2_Witness
from system.layer3.calibration import FrozenPlatt
from system.layer3.gates import ExistenceGate, SelectiveVerifyGate
from system.layer3.online import OnlinePartitionSelector
from system.layer3.valuation import PairedEscalationVOI
from system.layer3.vnext import (
    LengthRiskSliceModel,
    VNextGroupPolicy,
    fit_length_conditioned_group_risk,
)
from system.layer3.voi import COLD_START_GROUP_RISK_STATS, GroupRiskStats
from system.runner import audit_trace, run

from .assembly import (
    build_candidate_partitioners,
    default_runtime_kwargs,
    parse_partition_selection,
    sample_size_m0,
)
from .priors import feature_costs_for_task, load_config
from .provenance import git_commit
from .run_a1 import ExternalS0Priors, fit_external_s0_priors

EXT_GROUP_CAL_TASKS: tuple[str, ...] = (
    "biodex_reaction",
    "esci_exact",
    "fever_supports",
    "movie_negative",
    "enron_entity",
    "enron_pipeline",
)
STAGE_A2_NATURAL_TASKS: tuple[str, ...] = (
    "biodex_reaction",
    "fever_supports",
    "fever_refutes",
    "movie_negative",
    "enron_entity",
    "enron_pipeline",
)
SMOKE_A2_TASKS: tuple[str, ...] = (
    "biodex_reaction",
    "enron_entity",
    "movie_negative",
)
CONTROLLED_TASKS: tuple[str, ...] = (
    "biodex_reaction",
    "esci_exact",
    "fever_supports",
    "movie_negative",
)
SWEEP_SELECTIVITIES: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.10, 0.20, 0.30)
SWEEP_DEFAULT_SEEDS: tuple[int, ...] = (20261221,)

STAGE_A2_BUDGETS: tuple[float, ...] = (0.15, 0.60, 2.00)
STAGE_A2_LIMITS: tuple[str | float, ...] = ("exhaustive", 0.25)
STAGE_A2_SEEDS: tuple[int, ...] = (20261211, 20261212)
STAGE_A2_ARMS: tuple[str, ...] = (
    "A2.0_s0_only",
    "A2.1_uniform_rate",
    "A2.1_tok90",
    "A2.2_hw_prescreen",
    "A2.3_hw_length_risk",
)
OUT_DIR = Path("runs/main3/vnext-a2")


@dataclass(frozen=True)
class ExternalA2Priors:
    task_id: str
    s0_priors: ExternalS0Priors
    group_sources: tuple[str, ...]
    group_risk_stats: dict[tuple[str, str], GroupRiskStats]
    witness_hit_rates: dict[str, float]
    length_risk_models: dict[tuple[str, str], LengthRiskSliceModel]


def _extract_cal_group_observations(
    task_id: str,
    tiers: tuple[str, ...],
    surface: HardwareCostSurface,
    s1_threshold: float = 0.50,
    s2_thresholds: tuple[float, float] = (0.90, 0.95),
) -> list[tuple[str, str, int, int, float, float, int, int, int]]:
    """Return `(kind, tier, k, grp_tok, mean_s0_tok, tok_ratio, is_ne, ver_n, s2_hit)` on `cal`."""
    if task_id.startswith("semceb_") or task_id not in EXT8_HUMAN_GOLD:
        raise ValueError(f"SemCEB/non-EXT8 forbidden in vNext group cal pool: {task_id!r}")
    cal_b, cal_tr = load_external_natural_bundle(
        task_id,
        split="cal",
        tiers=tiers,
        cost_mode="hardware_surface",
        surface=surface,
        raw_s1=True,
        include_groups=True,
    )
    obs_map = {o.key: o for o in cal_b.observations}
    s0_tok = {(a.tier, a.members[0]): a.tokens for a in cal_b.actions if a.kind == "S0"}
    s1_gate = ExistenceGate(float(s1_threshold))
    s2_gate = SelectiveVerifyGate(float(s2_thresholds[0]), float(s2_thresholds[1]))
    s1_codec = S1_Existence()
    s2_codec = S2_Witness()

    out: list[tuple[str, str, int, int, float, float, int, int, int, int]] = []
    for act in cal_b.actions:
        if act.kind not in ("S1", "S2") or len(act.members) < 2:
            continue
        ys = [cal_tr.labels.get(cid) for cid in act.members]
        if any(y is None for y in ys):
            continue
        n_pos = int(sum(ys))
        is_ne = int(n_pos > 0)
        o = obs_map.get(act.key)
        s2_hit = 0
        if o is None or o.invalid or o.overflow:
            idxs = tuple(range(len(act.members)))
        elif act.kind == "S1":
            p_g = float(s1_codec.decode((o,)))
            idxs = s1_gate.decide(p_g, len(act.members))
        else:
            p0, p_m, p_ge2 = s2_codec.decode((o,))
            idxs = s2_gate.decide(p0, p_m, p_ge2)
            if is_ne and len(idxs) == 1:
                s2_hit = int(ys[idxs[0]] == 1)
        ver_n = len(idxs)
        m = len(act.members)
        tot_s0 = max(1, sum(s0_tok[act.tier, cid] for cid in act.members))
        out.append(
            (
                act.kind,
                act.tier,
                m,
                int(act.tokens),
                float(tot_s0) / float(m),
                float(act.tokens) / float(tot_s0),
                is_ne,
                ver_n,
                s2_hit,
                n_pos,
            )
        )
    return out


def build_all_external_a2_priors(
    tasks: tuple[str, ...],
    cfg: dict[str, Any],
    *,
    cost_mode_s0: str = "hardware_surface",
    surface: HardwareCostSurface | None = None,
    cache_path: Path | None = OUT_DIR / "cal_priors_cache.pkl",
) -> dict[str, ExternalA2Priors]:
    """Fit zero-SemCEB, zero-test-leakage `cal_loto` priors + `A2.3` length risk models."""
    for tid in tasks:
        if tid.startswith("semceb_") or tid not in EXT8_HUMAN_GOLD:
            raise ValueError(f"SemCEB or non-EXT8 task forbidden: {tid!r}")
    surf = surface if surface is not None else HardwareCostSurface.load()
    stamp = hashlib.sha256(
        json.dumps(
            {
                "version": "vnext_a2_priors_v2_pos1",
                "surface_version": surf.version,
                "cost_mode_s0": cost_mode_s0,
                "ext_cal_pool": EXT_GROUP_CAL_TASKS,
                "s1_thr": cfg["group_routing"]["s1_gate_threshold"],
                "s2_thrs": cfg["group_routing"]["s2_gate_thresholds"],
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()
    if cache_path is not None and cache_path.exists():
        try:
            with cache_path.open("rb") as f:
                cached = pickle.load(f)
        except (AttributeError, pickle.UnpicklingError, EOFError):
            cached = None
        if (
            isinstance(cached, dict)
            and cached.get("__stamp__") == stamp
            and set(tasks) <= set(cached.get("priors", {}))
            and not any(k.startswith("semceb_") for k in cached["priors"])
        ):
            return {t: cached["priors"][t] for t in tasks}
    tiers = tuple(cfg["dm_tiers"])
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    gr_cfg = cfg["group_routing"]
    s1_thr = float(gr_cfg["s1_gate_threshold"])
    s2_thrs = tuple(float(x) for x in gr_cfg["s2_gate_thresholds"])

    cal_obs_by_task: dict[str, list[tuple[str, str, int, int, float, float, int, int, int]]] = {}
    for ct in EXT_GROUP_CAL_TASKS:
        cal_obs_by_task[ct] = _extract_cal_group_observations(
            ct, tiers, surf, s1_thr, (s2_thrs[0], s2_thrs[1])
        )

    def _task_slice_rates(
        rows: list[tuple[str, str, int, int, float, float, int, int, int, int]],
        kind: str,
        tier: str,
    ) -> dict[str, tuple[int, int]]:
        sub = [r for r in rows if r[0] == kind and r[1] == tier]
        emp = [r for r in sub if r[6] == 0]
        non = [r for r in sub if r[6] == 1]
        # Prefer `n_pos == 1` groups for baseline single-positive `nc` and `ns` calibration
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

    out: dict[str, ExternalA2Priors] = {}
    m_eb = 20.0
    m_eb_hit = 10.0

    for tid in tasks:
        if tid.startswith("semceb_") or tid not in EXT8_HUMAN_GOLD:
            raise ValueError(f"SemCEB or non-EXT8 task forbidden: {tid!r}")
        s0_p = fit_external_s0_priors(
            tid, cfg, cost_mode=cost_mode_s0, surface=surf, weights=weights
        )
        loto_tasks = tuple(t for t in EXT_GROUP_CAL_TASKS if t != tid)
        own_rows = cal_obs_by_task.get(tid, [])
        loto_rows = [r for lt in loto_tasks for r in cal_obs_by_task[lt]]

        grp_stats: dict[tuple[str, str], GroupRiskStats] = {}
        hit_rates: dict[str, float] = {}
        len_models: dict[tuple[str, str], LengthRiskSliceModel] = {}

        for tr in tiers:
            # Witness hit rate for S2
            loto_hits = []
            for lt in loto_tasks:
                cnt_h, den_h = _task_slice_rates(cal_obs_by_task[lt], "S2", tr)["hit"]
                if den_h > 0:
                    loto_hits.append(cnt_h / float(den_h))
            mu_hit = (fsum(loto_hits) / len(loto_hits)) if loto_hits else 0.80
            own_ch, own_dh = _task_slice_rates(own_rows, "S2", tr)["hit"]
            hit_rates[tr] = float((own_ch + m_eb_hit * mu_hit) / (own_dh + m_eb_hit))

            for kind in ("S1", "S2"):
                fb = COLD_START_GROUP_RISK_STATS[kind, tr]
                loto_per_task = [
                    _task_slice_rates(cal_obs_by_task[lt], kind, tr) for lt in loto_tasks
                ]

                def _loto_mean(metric_k: str, default_v: float) -> float:
                    vals = [d[metric_k][0] / float(d[metric_k][1]) for d in loto_per_task if d[metric_k][1] > 0]
                    return (fsum(vals) / len(vals)) if vals else default_v

                mu_eo = _loto_mean("eo", fb.empty_open_rate)
                mu_nc = _loto_mean("nc", fb.nonempty_close_rate)
                own_d = _task_slice_rates(own_rows, kind, tr)
                eo = (own_d["eo"][0] + m_eb * mu_eo) / (own_d["eo"][1] + m_eb)
                nc = (own_d["nc"][0] + m_eb * mu_nc) / (own_d["nc"][1] + m_eb)

                if kind == "S2":
                    mu_es = _loto_mean("es", fb.empty_single_rate)
                    mu_ns = _loto_mean("ns", fb.nonempty_single_rate)
                    es = min(eo, (own_d["es"][0] + m_eb * mu_es) / (own_d["es"][1] + m_eb))
                    ns = (own_d["ns"][0] + m_eb * mu_ns) / (own_d["ns"][1] + m_eb)
                    if nc + ns > 1.0:
                        ns = max(0.0, 1.0 - nc)
                else:
                    es = 0.0
                    ns = 0.0

                base_st = GroupRiskStats(
                    empty_open_rate=float(eo),
                    nonempty_close_rate=float(nc),
                    nonempty_single_rate=float(ns),
                    empty_single_rate=float(es),
                )
                grp_stats[kind, tr] = base_st

                # Fit A2.3 length-conditioned risk strictly on allowed external cal records
                # (using empty + single-positive non-empty groups so baseline `q_1(L)` matches `nc_eff`).
                own_sub = [
                    (r[3], r[4], r[5], r[2], r[6], r[7])
                    for r in own_rows
                    if r[0] == kind and r[1] == tr and (r[6] == 0 or r[9] == 1)
                ]
                n_own_emp = sum(1 for r in own_sub if r[4] == 0)
                n_own_non = sum(1 for r in own_sub if r[4] == 1)
                if n_own_emp >= 30 and n_own_non >= 25:
                    train_recs = own_sub
                else:
                    loto_sub = [
                        (r[3], r[4], r[5], r[2], r[6], r[7])
                        for r in loto_rows
                        if r[0] == kind and r[1] == tr and (r[6] == 0 or r[9] == 1)
                    ]
                    train_recs = own_sub + loto_sub
                len_models[kind, tr] = fit_length_conditioned_group_risk(
                    train_recs,
                    kind=kind,
                    tier=tr,
                    base=base_st,
                    min_samples=30,
                    min_events=5,
                    l2_slope=2.0,
                )

        srcs = ((tid,) + loto_tasks) if own_rows else loto_tasks
        out[tid] = ExternalA2Priors(
            task_id=tid,
            s0_priors=s0_p,
            group_sources=srcs,
            group_risk_stats=grp_stats,
            witness_hit_rates=hit_rates,
            length_risk_models=len_models,
        )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if cache_path.exists():
            try:
                with cache_path.open("rb") as f:
                    old = pickle.load(f)
                if isinstance(old, dict) and old.get("__stamp__") == stamp:
                    existing = dict(old.get("priors", {}))
            except Exception:
                existing = {}
        existing.update(out)
        tmp_p = cache_path.with_suffix(f".{os.getpid()}.tmp.pkl")
        with tmp_p.open("wb") as f:
            pickle.dump({"__stamp__": stamp, "priors": existing}, f)
        tmp_p.replace(cache_path)
    return out


def _uniform_rate_curves(rates: dict[str, float], tiers: tuple[str, ...]) -> dict[tuple[str, str], Any]:
    """Uniform per-token linear pricing curve per tier (`A2.1`), identical across S0/S1/S2."""
    curves: dict[tuple[str, str], Any] = {}
    for t in tiers:
        r_val = float(rates[t])
        for kind in ("S0", "S1", "S2", "S4"):
            curves[t, kind] = lambda tok, r=r_val: max(0.0, float(tok)) * r / 1e6
    return curves


def build_a2_candidate_partitioners(cfg: dict[str, Any]):
    """Shared candidate partitioners across A2.0..A2.3 (adds merged small-table lexical scheme)."""
    base = list(build_candidate_partitioners(cfg))
    base.insert(
        2,
        (
            "bm25_z4_m012",
            ZeroBucketPartition(feature="bm25", bins=4, merge=(("0", "1", "2"),)),
            ("bm25",),
        ),
    )
    return tuple(base)


def build_a2_arm(
    arm_name: str,
    task_id: str,
    n_candidates: int,
    priors: ExternalA2Priors,
    bundle_rates: dict[str, float],
    surface: HardwareCostSurface,
    cfg: dict[str, Any],
    *,
    seed: int,
    wave_size: int = 32,
    constructed_single_bucket: bool = False,
) -> tuple[object, dict[str, Any], dict[tuple[str, str], Any]]:
    """Build `(policy, run_kwargs, prediction_curves)` for a Stage A2 diagnostic arm."""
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

    esc_valuer = PairedEscalationVOI(
        profiles=priors.s0_priors.boundary_escalation,
        fallback_valuer=None,
    )
    hw_curves = surface.as_catalog_curves(wave_size=wave_size)
    lin_curves = _uniform_rate_curves(bundle_rates, tiers)

    if arm_name == "A2.0_s0_only":
        enable_groups = False
        enable_prescreen = False
        tok_cap = None
        use_len_risk = False
        pred_curves = hw_curves
    elif arm_name == "A2.1_uniform_rate":
        enable_groups = True
        enable_prescreen = False
        tok_cap = None
        use_len_risk = False
        pred_curves = lin_curves
    elif arm_name == "A2.1_tok90":
        enable_groups = True
        enable_prescreen = False
        tok_cap = 0.90
        use_len_risk = False
        pred_curves = lin_curves
    elif arm_name == "A2.2_hw_prescreen":
        enable_groups = True
        enable_prescreen = True
        tok_cap = None
        use_len_risk = False
        pred_curves = hw_curves
    elif arm_name == "A2.3_hw_length_risk":
        enable_groups = True
        enable_prescreen = True
        tok_cap = None
        use_len_risk = True
        pred_curves = hw_curves
    else:
        raise ValueError(f"unknown Stage A2 arm {arm_name!r}")

    kw["curves"] = pred_curves
    inner = VNextGroupPolicy(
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
        enable_groups=enable_groups,
        group_structures=("S1", "S2"),
        group_sizes=tuple(int(k) for k in gr_cfg["group_sizes"]),
        min_fresh=int(gr_cfg["min_fresh"]),
        enable_prescreen=enable_prescreen,
        tok_ratio_cap=tok_cap,
        risk_stats=priors.group_risk_stats,
        length_risk_models=priors.length_risk_models if use_len_risk else {},
        witness_hit_rates=priors.witness_hit_rates,
        prior_groups=float(gr_cfg["prior_groups"]),
        pilot_groups=2,
        min_groups_for_pilot=8,
        min_groups_no_pilot=4,
        max_groups_per_wave=12,
        seed=seed,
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
        allow_group_pruning=enable_groups,
        empty_open_rate=s1_eo_4b,
        seed=seed,
        max_probe_budget_fraction=0.04,
        min_budget_probe=16,
        max_paid_feature_budget_share=0.30,
        order_within_buckets=True,
    )
    return sel, kw, pred_curves


def _precompute_offline_s0_admissions(bundle, weights: tuple[float, float, float]) -> dict[tuple[str, str], bool]:
    """Precompute offline same-tier S0 admissibility for exact `lost_s0_tp` / `avoided_s0_fp` audit."""
    cat = Catalog(bundle.actions, rates=bundle.rates, calibration=bundle.calibration)
    obs_map = {o.key: o for o in bundle.observations}
    platt = FrozenPlatt()
    s0_c = S0_Pointwise()
    q = QueryContract(weights=weights)
    out: dict[tuple[str, str], bool] = {}
    for (tier, cid), act in cat.point.items():
        o = obs_map.get(act.key)
        if o is None or o.invalid:
            out[tier, cid] = False
        else:
            p = float(platt.estimate(s0_c.decode((o,)), act, cat))
            out[tier, cid] = q.gain(p) >= -1e-15
    return out


def _summarize_a2_outcome(
    outcome,
    audit_rep,
    bundle,
    truth,
    s0_admit_map: dict[tuple[str, str], bool],
    m_star: int,
    c08: float,
    contract: QueryContract,
) -> dict[str, Any]:
    known = {cid: y for cid, y in truth.labels.items() if y is not None}
    ret = [cid for cid in outcome.returned if cid in known]
    tp = sum(1 for cid in ret if known[cid] == 1)
    fp = len(ret) - tp
    m_target = m_star if contract.limit is None else min(int(contract.limit), m_star)
    u_val = float(eval_utility(tp, fp, m_star, contract.limit, contract.weights))
    u_norm = (u_val / float(m_target)) if m_target > 0 else float("nan")

    actions_by_key = {a.key: a for a in bundle.actions}
    tier_calls = {"tdec_0p8b": 0, "tdec_2b": 0, "tdec_4b": 0, "tdec_9b": 0}
    s1_calls = 0
    s2_calls = 0
    group_call_cost = 0.0
    fallback_cost = 0.0
    pilot_cost = 0.0

    for w in outcome.traces:
        is_ver_wave = w.reason == "pointwise verification"
        is_pilot_wave = w.reason.startswith(("group_pilot/", "group_pilot_s0/", "batched/group_pilot/"))
        for a in w.dispatched:
            if a.tier in tier_calls:
                tier_calls[a.tier] += 1
            c_act = float(actions_by_key[a.key].cost)
            if a.kind == "S1":
                s1_calls += 1
                group_call_cost += c_act
            elif a.kind == "S2":
                s2_calls += 1
                group_call_cost += c_act
            elif a.kind == "S0" and is_ver_wave:
                fallback_cost += c_act
            if is_pilot_wave:
                pilot_cost += c_act

    # Offline paired comparison of final closed group members against same-tier S0 + gold truth
    lost_s0_tp = 0
    avoided_s0_fp = 0
    closed_items = 0
    for d in outcome.decisions:
        if d.source in ("S1:closed", "S2:closed") and d.dependencies:
            closed_items += 1
            g_act = actions_by_key.get(d.dependencies[0])
            if g_act is None or d.candidate_id not in known:
                continue
            y_true = known[d.candidate_id]
            s0_would_admit = s0_admit_map.get((g_act.tier, d.candidate_id), False)
            if s0_would_admit:
                if y_true == 1:
                    lost_s0_tp += 1
                else:
                    avoided_s0_fp += 1

    sel = parse_partition_selection(outcome)
    return {
        "utility": u_val,
        "u_norm": u_norm,
        "tp": tp,
        "fp": fp,
        "returned_count": len(ret),
        "precision": (tp / len(ret)) if ret else 0.0,
        "recall_vs_target": (tp / float(m_target)) if m_target > 0 else float("nan"),
        "cost_sec": float(outcome.cost),
        "budget_sec": float(contract.budget),
        "budget_utilization": float(outcome.cost / contract.budget) if contract.budget > 0 else 0.0,
        "overspend_sec": float(audit_rep.overspend if audit_rep.overspend > 1e-9 else 0.0),
        "overspend_flag": int(audit_rep.overspend > 1e-9),
        "c08_sec": c08,
        "stop_reason": outcome.stop_reason,
        "early_stop_no_gain": int(outcome.stop_reason == "no positive gain"),
        "waves": len(outcome.traces),
        "probe_count": int(sel["observed_count"]) if sel else 0,
        "chosen_partition": str(sel["chosen_name"]) if sel else "none",
        "feature_fee_sec": float(sel["feature_fee"]) if sel else 0.0,
        "pilot_cost_sec": round(pilot_cost, 6),
        "group_call_cost_sec": round(group_call_cost, 6),
        "fallback_cost_sec": round(fallback_cost, 6),
        "s1_calls": s1_calls,
        "s2_calls": s2_calls,
        "closed_items": closed_items,
        "lost_s0_tp": lost_s0_tp,
        "avoided_s0_fp": avoided_s0_fp,
        "calls_0p8b": tier_calls["tdec_0p8b"],
        "calls_2b": tier_calls["tdec_2b"],
        "calls_4b": tier_calls["tdec_4b"],
        "calls_9b": tier_calls["tdec_9b"],
    }


def _eval_natural_task_worker(args: tuple) -> list[dict[str, Any]]:
    (
        tid,
        cost_mode,
        budgets,
        limits,
        seeds,
        arms,
        priors,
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
        cost_mode=cost_mode,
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
                for arm in arms:
                    t0 = time.perf_counter()
                    pol, kw, pred_curves = build_a2_arm(
                        arm,
                        tid,
                        n_cands,
                        priors,
                        bundle_rates,
                        surf,
                        cfg,
                        seed=seed,
                        wave_size=wave_size,
                    )
                    out = run(contract, pol, bundle, **kw)
                    cpu_ms = (time.perf_counter() - t0) * 1000.0
                    audit_rep = audit_trace(out, bundle, curves=pred_curves)
                    # Same-curve arms (A2.0, A2.2, A2.3 under hardware_surface; A2.1 under e16_linear)
                    # must have zero overspend.
                    same_basis = (
                        cost_mode == "hardware_surface"
                        and arm in ("A2.0_s0_only", "A2.2_hw_prescreen", "A2.3_hw_length_risk")
                    ) or (cost_mode == "e16_linear" and arm in ("A2.1_uniform_rate", "A2.1_tok90"))
                    if same_basis and audit_rep.overspend > 1e-9:
                        raise RuntimeError(
                            f"unexpected same-basis overspend on {tid}/{arm}/{cost_mode}: {audit_rep}"
                        )
                    metrics = _summarize_a2_outcome(
                        out, audit_rep, bundle, truth, s0_admit_map, m_star, c08, contract
                    )
                    rows.append(
                        {
                            "cost_mode": cost_mode,
                            "task_id": tid,
                            "n_candidates": n_cands,
                            "m_star": m_star,
                            "budget_mult": b_mult,
                            "limit_label": l_label,
                            "limit_k": -1 if k_lim is None else k_lim,
                            "seed": seed,
                            "arm": arm,
                            "audit_ok": True,
                            "cpu_run_ms": round(cpu_ms, 2),
                            **metrics,
                        }
                    )
    return rows


def run_a2_natural_suite(
    *,
    tasks: tuple[str, ...],
    budgets: tuple[float, ...],
    limits: tuple[str | float, ...],
    seeds: tuple[int, ...],
    arms: tuple[str, ...] = STAGE_A2_ARMS,
    cost_modes: tuple[str, ...] = ("hardware_surface",),
    max_workers: int = 6,
) -> pd.DataFrame:
    guard_sealed_paths()
    cfg = load_config()
    surf = HardwareCostSurface.load()
    priors_map = build_all_external_a2_priors(tasks, cfg, surface=surf)

    jobs = [
        (tid, cm, budgets, limits, seeds, arms, priors_map[tid])
        for cm in cost_modes
        for tid in tasks
    ]
    all_rows: list[dict[str, Any]] = []
    n_workers = min(max_workers, len(jobs), os.cpu_count() or 4)
    if n_workers <= 1:
        for j in jobs:
            all_rows.extend(_eval_natural_task_worker(j))
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            for chunk in pool.map(_eval_natural_task_worker, jobs):
                all_rows.extend(chunk)
    return pd.DataFrame(all_rows)


def _eval_controlled_task_worker(args: tuple) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tid, priors, budgets, arms = args
    cfg = load_config()
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])
    surf = HardwareCostSurface.load()

    sparse_rows: list[dict[str, Any]] = []
    for k_val in (4, 8):
        for regime in CONTROLLED_REGIME_SPEC[k_val]:
            bundle, truth = load_controlled_sparse_bundle(
                tid,
                k_val,
                regime,
                tiers=tuple(cfg["dm_tiers"]),
                cost_mode="hardware_surface",
                surface=surf,
                wave_size=wave_size,
            )
            s0_admit_map = _precompute_offline_s0_admissions(bundle, weights)
            bundle_rates = dict(bundle.rates)
            m_star = int(sum(y for y in truth.labels.values() if y is not None))
            c08 = float(
                fsum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
            )
            n_cands = len(bundle.candidates)
            for b_mult in budgets:
                contract = QueryContract(
                    budget=b_mult * c08,
                    limit=None,
                    weights=weights,
                    wave_size=wave_size,
                    allow_prior=False,
                )
                for arm in arms:
                    t0 = time.perf_counter()
                    pol, kw, pred_curves = build_a2_arm(
                        arm,
                        tid,
                        n_cands,
                        priors,
                        bundle_rates,
                        surf,
                        cfg,
                        seed=20261211,
                        wave_size=wave_size,
                        constructed_single_bucket=True,
                    )
                    out = run(contract, pol, bundle, **kw)
                    cpu_ms = (time.perf_counter() - t0) * 1000.0
                    audit_rep = audit_trace(out, bundle, curves=pred_curves)
                    metrics = _summarize_a2_outcome(
                        out, audit_rep, bundle, truth, s0_admit_map, m_star, c08, contract
                    )
                    sparse_rows.append(
                        {
                            "workload_family": "controlled_sparse_v1",
                            "task_id": tid,
                            "k": k_val,
                            "regime": regime,
                            "n_candidates": n_cands,
                            "m_star": m_star,
                            "prevalence": m_star / float(n_cands),
                            "budget_mult": b_mult,
                            "arm": arm,
                            "cpu_run_ms": round(cpu_ms, 2),
                            **metrics,
                        }
                    )

    sweep_rows: list[dict[str, Any]] = []
    for sel_rate in SWEEP_SELECTIVITIES:
        if tid == "biodex_reaction" and sel_rate > 0.30 + 1e-9:
            continue
        for sw_seed in SWEEP_DEFAULT_SEEDS:
            bundle, truth = load_selectivity_sweep_bundle(
                tid,
                sel_rate,
                sw_seed,
                tiers=tuple(cfg["dm_tiers"]),
                cost_mode="hardware_surface",
                surface=surf,
                wave_size=wave_size,
            )
            s0_admit_map = _precompute_offline_s0_admissions(bundle, weights)
            bundle_rates = dict(bundle.rates)
            m_star = int(sum(y for y in truth.labels.values() if y is not None))
            c08 = float(
                fsum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
            )
            n_cands = len(bundle.candidates)
            for b_mult in budgets:
                contract = QueryContract(
                    budget=b_mult * c08,
                    limit=None,
                    weights=weights,
                    wave_size=wave_size,
                    allow_prior=False,
                )
                for arm in arms:
                    t0 = time.perf_counter()
                    pol, kw, pred_curves = build_a2_arm(
                        arm,
                        tid,
                        n_cands,
                        priors,
                        bundle_rates,
                        surf,
                        cfg,
                        seed=20261211,
                        wave_size=wave_size,
                        constructed_single_bucket=True,
                    )
                    out = run(contract, pol, bundle, **kw)
                    cpu_ms = (time.perf_counter() - t0) * 1000.0
                    audit_rep = audit_trace(out, bundle, curves=pred_curves)
                    metrics = _summarize_a2_outcome(
                        out, audit_rep, bundle, truth, s0_admit_map, m_star, c08, contract
                    )
                    sweep_rows.append(
                        {
                            "workload_family": "selectivity_sweep_v1",
                            "task_id": tid,
                            "target_selectivity": sel_rate,
                            "sweep_seed": sw_seed,
                            "n_candidates": n_cands,
                            "m_star": m_star,
                            "realized_selectivity": m_star / float(n_cands),
                            "budget_mult": b_mult,
                            "arm": arm,
                            "cpu_run_ms": round(cpu_ms, 2),
                            **metrics,
                        }
                    )
    return sparse_rows, sweep_rows


def run_a2_controlled_suite(
    *,
    tasks: tuple[str, ...] = CONTROLLED_TASKS,
    budgets: tuple[float, ...] = (0.60, 2.00),
    arms: tuple[str, ...] = STAGE_A2_ARMS,
    max_workers: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    guard_sealed_paths()
    cfg = load_config()
    surf = HardwareCostSurface.load()
    priors_map = build_all_external_a2_priors(tasks, cfg, surface=surf)
    jobs = [(tid, priors_map[tid], budgets, arms) for tid in tasks]

    sparse_all: list[dict[str, Any]] = []
    sweep_all: list[dict[str, Any]] = []
    n_workers = min(max_workers, len(jobs), os.cpu_count() or 4)
    if n_workers <= 1:
        for j in jobs:
            sp_r, sw_r = _eval_controlled_task_worker(j)
            sparse_all.extend(sp_r)
            sweep_all.extend(sw_r)
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as pool:
            for sp_r, sw_r in pool.map(_eval_controlled_task_worker, jobs):
                sparse_all.extend(sp_r)
                sweep_all.extend(sw_r)
    return pd.DataFrame(sparse_all), pd.DataFrame(sweep_all)


def aggregate_a2_natural_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    """Task-equal-weighted adjacent & vs-A2.0 ladder contrasts + cost/error breakdown."""
    key_cols = ["cost_mode", "task_id", "budget_mult", "limit_label", "seed"]
    piv_u = df.pivot(index=key_cols, columns="arm", values="u_norm")
    rows: list[dict[str, Any]] = []
    for (cm, l_lbl, bm), sub in piv_u.groupby(level=["cost_mode", "limit_label", "budget_mult"]):
        by_t = sub.groupby(level="task_id").mean()
        n_t = len(by_t)
        rec: dict[str, Any] = {
            "cost_mode": cm,
            "limit_label": l_lbl,
            "budget_mult": bm,
            "n_tasks": n_t,
        }
        for arm in STAGE_A2_ARMS:
            if arm in by_t.columns:
                rec[arm] = round(float(by_t[arm].mean()), 4)
        base_col = "A2.0_s0_only"
        if base_col in by_t.columns:
            for arm in STAGE_A2_ARMS[1:]:
                if arm in by_t.columns:
                    diff = by_t[arm] - by_t[base_col]
                    rec[f"delta_{arm}_vs_A2.0"] = round(float(diff.mean()), 4)
                    rec[f"wins_{arm}_vs_A2.0"] = f"{int((diff > 1e-9).sum())}/{n_t}"
                    rec[f"ties_{arm}_vs_A2.0"] = f"{int((diff.abs() <= 1e-9).sum())}/{n_t}"
        if "A2.2_hw_prescreen" in by_t.columns and "A2.1_uniform_rate" in by_t.columns:
            d21 = by_t["A2.2_hw_prescreen"] - by_t["A2.1_uniform_rate"]
            rec["delta_A2.2_vs_A2.1"] = round(float(d21.mean()), 4)
        if "A2.2_hw_prescreen" in by_t.columns and "A2.1_tok90" in by_t.columns:
            d_tok = by_t["A2.2_hw_prescreen"] - by_t["A2.1_tok90"]
            rec["delta_A2.2_vs_A2.1_tok90"] = round(float(d_tok.mean()), 4)
        if "A2.3_hw_length_risk" in by_t.columns and "A2.2_hw_prescreen" in by_t.columns:
            d32 = by_t["A2.3_hw_length_risk"] - by_t["A2.2_hw_prescreen"]
            rec["delta_A2.3_vs_A2.2"] = round(float(d32.mean()), 4)

        # Diagnostic means across tasks for each arm
        sub_df = df[
            (df["cost_mode"] == cm) & (df["limit_label"] == l_lbl) & (df["budget_mult"] == bm)
        ]
        diag_by_arm = (
            sub_df.groupby(["arm", "task_id"])[
                [
                    "pilot_cost_sec",
                    "group_call_cost_sec",
                    "fallback_cost_sec",
                    "lost_s0_tp",
                    "avoided_s0_fp",
                    "s1_calls",
                    "s2_calls",
                    "overspend_flag",
                ]
            ]
            .mean()
            .groupby("arm")
            .mean()
        )
        for arm in ("A2.1_uniform_rate", "A2.1_tok90", "A2.2_hw_prescreen", "A2.3_hw_length_risk"):
            if arm in diag_by_arm.index:
                short = arm.split("_")[0] if arm != "A2.1_tok90" else "A2.1_tok90"
                rec[f"{short}_pilot_sec"] = round(float(diag_by_arm.loc[arm, "pilot_cost_sec"]), 4)
                rec[f"{short}_grp_sec"] = round(float(diag_by_arm.loc[arm, "group_call_cost_sec"]), 4)
                rec[f"{short}_fb_sec"] = round(float(diag_by_arm.loc[arm, "fallback_cost_sec"]), 4)
                rec[f"{short}_lost_tp"] = round(float(diag_by_arm.loc[arm, "lost_s0_tp"]), 2)
                rec[f"{short}_avoid_fp"] = round(float(diag_by_arm.loc[arm, "avoided_s0_fp"]), 2)
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "natural", "controlled", "all"), default="smoke")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    t_start = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, str] = {}

    if args.mode == "smoke":
        df = run_a2_natural_suite(
            tasks=SMOKE_A2_TASKS,
            budgets=(0.15, 2.00),
            limits=("exhaustive",),
            seeds=(20261211,),
            cost_modes=("hardware_surface",),
            max_workers=args.workers,
        )
        contrasts = aggregate_a2_natural_contrasts(df)
        print("=== Stage A2 Smoke Contrasts (hardware_surface) ===")
        print(contrasts.to_string(index=False))
        print("\n=== Per-Task Smoke Group Diagnostics ===")
        cols = [
            "task_id",
            "budget_mult",
            "arm",
            "u_norm",
            "s1_calls",
            "s2_calls",
            "pilot_cost_sec",
            "group_call_cost_sec",
            "fallback_cost_sec",
            "lost_s0_tp",
            "avoided_s0_fp",
            "overspend_sec",
        ]
        print(df[cols].to_string(index=False))
        df.to_csv(args.out_dir / "smoke_a2_runs.csv", index=False)
        return

    if args.mode in ("natural", "all"):
        df_nat = run_a2_natural_suite(
            tasks=STAGE_A2_NATURAL_TASKS,
            budgets=STAGE_A2_BUDGETS,
            limits=STAGE_A2_LIMITS,
            seeds=STAGE_A2_SEEDS,
            cost_modes=("hardware_surface", "e16_linear"),
            max_workers=args.workers,
        )
        nat_contrasts = aggregate_a2_natural_contrasts(df_nat)
        by_task = (
            df_nat.groupby(["cost_mode", "task_id", "budget_mult", "limit_label", "arm"], as_index=False)[
                [
                    "u_norm",
                    "tp",
                    "fp",
                    "cost_sec",
                    "budget_utilization",
                    "overspend_sec",
                    "pilot_cost_sec",
                    "group_call_cost_sec",
                    "fallback_cost_sec",
                    "s1_calls",
                    "s2_calls",
                    "lost_s0_tp",
                    "avoided_s0_fp",
                    "feature_fee_sec",
                    "cpu_run_ms",
                ]
            ]
            .mean()
        )
        p_runs = args.out_dir / "stage_a2_natural_runs.csv"
        p_con = args.out_dir / "stage_a2_natural_contrasts.csv"
        p_bt = args.out_dir / "stage_a2_natural_by_task.csv"
        df_nat.to_csv(p_runs, index=False)
        nat_contrasts.to_csv(p_con, index=False)
        by_task.to_csv(p_bt, index=False)
        for p in (p_runs, p_con, p_bt):
            artifacts[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        print("=== Stage A2 Natural Contrasts ===")
        print(nat_contrasts.to_string(index=False))

    if args.mode in ("controlled", "all"):
        df_sparse, df_sweep = run_a2_controlled_suite(max_workers=min(4, args.workers))
        p_sp = args.out_dir / "stage_a2_controlled_sparse.csv"
        p_sw_all = args.out_dir / "stage_a2_selectivity_sweep.csv"
        df_sparse.to_csv(p_sp, index=False)
        df_sweep.to_csv(p_sw_all, index=False)

        # Separate 0% selectivity (zero denominator M* = 0) from >0% selectivities (line 29!)
        df_zero = df_sweep[df_sweep["m_star"] == 0].copy()
        df_pos = df_sweep[df_sweep["m_star"] > 0].copy()
        p_zero = args.out_dir / "stage_a2_zero_selectivity.csv"
        p_pos_sum = args.out_dir / "stage_a2_sweep_positive_summary.csv"
        df_zero[
            [
                "task_id",
                "budget_mult",
                "arm",
                "utility",
                "fp",
                "cost_sec",
                "budget_utilization",
                "s1_calls",
                "s2_calls",
                "pilot_cost_sec",
                "avoided_s0_fp",
            ]
        ].to_csv(p_zero, index=False)
        pos_sum = (
            df_pos.groupby(["task_id", "target_selectivity", "budget_mult", "arm"], as_index=False)[
                [
                    "u_norm",
                    "cost_sec",
                    "budget_utilization",
                    "s1_calls",
                    "s2_calls",
                    "pilot_cost_sec",
                    "lost_s0_tp",
                    "avoided_s0_fp",
                ]
            ]
            .mean()
        )
        pos_sum.to_csv(p_pos_sum, index=False)
        for p in (p_sp, p_sw_all, p_zero, p_pos_sum):
            artifacts[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
        print("=== Stage A2 Controlled Sparse Summary (mean u_norm across k=4,8) ===")
        sp_piv = (
            df_sparse.groupby(["task_id", "regime", "budget_mult", "arm"])["u_norm"]
            .mean()
            .unstack("arm")
        )
        print(sp_piv.round(4).to_string())

    manifest_path = args.out_dir / "manifest.json"
    prev_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    merged_artifacts = {**prev_manifest.get("artifacts", {}), **artifacts}
    manifest = {
        "stage": "main3_vnext_stage_a2",
        "git_commit": git_commit(),
        "natural_tasks": list(STAGE_A2_NATURAL_TASKS),
        "controlled_tasks": list(CONTROLLED_TASKS),
        "budgets": list(STAGE_A2_BUDGETS),
        "limits": [str(x) for x in STAGE_A2_LIMITS],
        "seeds": list(STAGE_A2_SEEDS),
        "arms": list(STAGE_A2_ARMS),
        "wall_seconds": round(time.perf_counter() - t_start, 2),
        "artifacts": merged_artifacts,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
