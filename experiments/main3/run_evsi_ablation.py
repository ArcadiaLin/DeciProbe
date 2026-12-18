"""Round 1 EVSI Active Calibration Ablation (pure CPU offline replay, 8 external tasks).

Answers the core Round 1 question:
    Under identical local execution budget (`B_exec`) and identical separate external
    calibration budget (`B_tune`), does query-utility-driven EVSI active calibration
    outperform uniform sampling / plug-in MAP, and how much gain comes from pure
    calibration propagation vs direct anchor reuse?

Implements the progressive ladder with single-variable isolation:
    - T0_frozen:           Frozen baseline (`B_tune = 0`)
    - T2_map_unif:         Continuous MAP plug-in, uniform partitions, stratified strata
    - T2.5_bayes_unif:     Laplace posterior predictive, uniform partitions, stratified strata
    - T3_evsi_part:        Laplace predictive, EVSI partition selection, stratified strata
    - T4_evsi_part_stratum:Laplace predictive, EVSI `(partition, stratum)` selection
    - T5_evsi_adaptive_n:  Laplace predictive, EVSI `(partition, stratum, n in {1,2,4,8,16})`

Strictly isolated under `runs/main3/evsi-tune-ablation/`:
    - Zero SemCEB tasks or priors; zero sealed-confirmation access.
    - LOTO shrinkage prior `N(mu_0, Sigma_0)` fitted strictly on the other 7 tasks' `cal` splits.
    - Zero unobserved-score leakage (anchors & histograms come strictly from executed `0.8B` calls).
    - Exact decomposition of `u_cal_only` (pure propagation), `u_anchor_only` (direct review on
      exact same anchor set `A_paid`), and `u_full` (combined), evaluated against BOTH `9B`
      reference labels and Human-Gold labels.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
import os
import time
from dataclasses import replace as dc_replace
from math import fsum, isnan, sqrt
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.calibration import fit_platt
from eval.loaders import EXT8_HUMAN_GOLD, load_external_natural_bundle
from eval.metrics import utility as eval_utility
from experiments.main1.run import guard_sealed_paths
from experiments.main3.priors import feature_costs_for_task, load_config
from experiments.main3.run_a1 import build_a1_arm, fit_external_s0_priors
from system.catalog import Catalog
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer2.structures import S0_Pointwise
from system.layer3.evsi_calibration import (
    DEFAULT_BATCH_GRID,
    DriftPrior,
    EVSIActiveCalibrationPolicy,
    EVSICalibrationEstimator,
    fit_laplace_posterior,
    safe_logit,
    safe_sigmoid,
)
from system.runner import audit_trace, run

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "runs" / "main3" / "evsi-tune-ablation"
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
REGIMES: tuple[str, ...] = ("cold_start", "loto", "in_domain")
OBJECTIVES: tuple[str, ...] = ("U_bal", "U_hp", "U_hr")
B_EXEC_MULTS: tuple[float, ...] = (0.30, 0.60)
LIMITS: tuple[str | float, ...] = ("exhaustive", 0.25)
SEEDS: tuple[int, ...] = (20261211, 20261212)
B_TUNE_GRID: tuple[int, ...] = (8, 16, 32, 64)
ACTIVE_ARMS: tuple[str, ...] = (
    "T2_map_unif",
    "T2.5_bayes_unif",
    "T3_evsi_part",
    "T4_evsi_part_stratum",
    "T5_evsi_adaptive_n",
)


def _extract_cal_pairs(
    task_id: str, surf: HardwareCostSurface
) -> tuple[dict[str, tuple[float, float, int]], tuple[tuple[str, str, str, float, float], ...]]:
    """Return `cid -> (raw_0p8b, raw_9b, y_gold)` on `cal` split plus in-domain Platt tuple."""
    b, tr = load_external_natural_bundle(
        task_id,
        split="cal",
        cost_mode="hardware_surface",
        surface=surf,
        feature_costs=(),
        include_groups=False,
    )
    obs_map = {o.key: o for o in b.observations}
    s0 = S0_Pointwise()
    p08_by_c: dict[str, float] = {}
    p9_by_c: dict[str, float] = {}
    for a in b.actions:
        if a.kind != "S0":
            continue
        o = obs_map.get(a.key)
        if o is None or o.invalid:
            continue
        cid = a.members[0]
        if a.tier == "tdec_0p8b":
            p08_by_c[cid] = float(s0.decode((o,)))
        elif a.tier == "tdec_9b":
            p9_by_c[cid] = float(s0.decode((o,)))
    pairs = {}
    for cid, y in tr.labels.items():
        if y is None:
            continue
        if cid in p08_by_c and cid in p9_by_c:
            pairs[cid] = (p08_by_c[cid], p9_by_c[cid], int(y))
    return pairs, b.calibration


def build_loto_calibrations_and_priors(
    surf: HardwareCostSurface,
) -> tuple[
    dict[tuple[str, str], tuple[tuple[str, str, str, float, float], ...]],
    dict[tuple[str, str], DriftPrior],
    dict[str, Any],
]:
    """Build regime-specific Platt calibrations and LOTO empirical-Bayes drift priors `N(mu0, Sigma0)`.

    Zero test-split leakage: uses ONLY `cal` splits, and for `DriftPrior` uses ONLY
    the other 7 tasks' `cal` splits (leave-one-task-out).
    """
    cal_by_task: dict[str, dict[str, tuple[float, float, int]]] = {}
    in_platt_by_task: dict[str, tuple[tuple[str, str, str, float, float], ...]] = {}
    # Also load full multi-tier cal records for LOTO Platt across all 4 tiers
    tier_cal_samples: dict[tuple[str, str], list[tuple[float, float]]] = {}
    s0 = S0_Pointwise()

    for tid in EXT8_TASKS:
        pairs, in_cal = _extract_cal_pairs(tid, surf)
        cal_by_task[tid] = pairs
        in_platt_by_task[tid] = in_cal
        b_cal, tr_cal = load_external_natural_bundle(
            tid,
            split="cal",
            cost_mode="hardware_surface",
            surface=surf,
            feature_costs=(),
            include_groups=False,
        )
        obs_m = {o.key: o for o in b_cal.observations}
        for a in b_cal.actions:
            if a.kind != "S0":
                continue
            y = tr_cal.labels.get(a.members[0])
            o = obs_m.get(a.key)
            if y is None or o is None or o.invalid:
                continue
            tier_cal_samples.setdefault((tid, a.tier), []).append(
                (float(s0.decode((o,))), float(y))
            )

    # Fit LOTO Platt calibration per `(tid, tier)` using other 7 tasks' cal splits (capped at 1000/task)
    cal_map: dict[tuple[str, str], tuple[tuple[str, str, str, float, float], ...]] = {}
    rng_cap = np.random.default_rng(20261218)
    for tid in EXT8_TASKS:
        cal_map[tid, "in_domain"] = in_platt_by_task[tid]
        cal_map[tid, "cold_start"] = ()  # raw uncalibrated scores
        loto_entries = []
        for tier in ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"):
            pooled: list[tuple[float, float]] = []
            for src in EXT8_TASKS:
                if src == tid:
                    continue
                recs = tier_cal_samples.get((src, tier), [])
                if len(recs) > 1000:
                    idx = rng_cap.choice(len(recs), size=1000, replace=False)
                    pooled.extend(recs[i] for i in idx)
                else:
                    pooled.extend(recs)
            a_c, b_c = fit_platt(pooled)
            loto_entries.append(("S0", tier, "", float(a_c), float(b_c)))
        cal_map[tid, "loto"] = tuple(loto_entries)

    # Fit per-task `(da, db)` mapping baseline `0.8B` logit -> `y_9b` on each task's `cal` split,
    # then estimate LOTO shrinkage prior `N(mu0, Sigma0)` from the other 7 tasks!
    weak_prior = DriftPrior(mu0=(0.0, 0.0), sigma0=((1.0, 0.0), (0.0, 4.0)))
    per_task_theta: dict[tuple[str, str], np.ndarray] = {}

    def _apply_platt_08(p_raw: float, cal_tuple) -> float:
        for k, t, _v, a_c, b_c in cal_tuple:
            if k == "S0" and t == "tdec_0p8b":
                return safe_sigmoid(a_c * safe_logit(p_raw) + b_c)
        return p_raw

    for reg in REGIMES:
        for src in EXT8_TASKS:
            pairs = cal_by_task[src]
            z0s = np.array(
                [safe_logit(_apply_platt_08(r08, cal_map[src, reg])) for r08, _r9, _yg in pairs.values()],
                dtype=float,
            )
            y9s = np.array(
                [1.0 if r9 >= 0.5 else 0.0 for _r08, r9, _yg in pairs.values()],
                dtype=float,
            )
            mu_src, _ = fit_laplace_posterior(z0s, y9s, weak_prior)
            per_task_theta[src, reg] = mu_src

    priors_map: dict[tuple[str, str], DriftPrior] = {}
    meta_priors: dict[str, Any] = {}
    for reg in REGIMES:
        for tid in EXT8_TASKS:
            src_thetas = np.vstack([per_task_theta[s, reg] for s in EXT8_TASKS if s != tid])
            emp_mu = src_thetas.mean(axis=0)
            emp_cov = np.cov(src_thetas.T, ddof=1)
            # Shrink mean 50% toward 0 (conservative shrinkage with 7 source tasks)
            mu0 = 0.5 * emp_mu
            # Ledoit-Wolf style 25% diagonal shrinkage + PSD variance floor
            diag_mean = float(np.trace(emp_cov)) / 2.0
            cov_shrunk = 0.75 * emp_cov + 0.25 * np.eye(2) * diag_mean
            cov_shrunk[0, 0] = max(float(cov_shrunk[0, 0]), 0.08)
            cov_shrunk[1, 1] = max(float(cov_shrunk[1, 1]), 0.20)
            cov_shrunk = 0.5 * (cov_shrunk + cov_shrunk.T)
            dp = DriftPrior(
                mu0=(round(float(mu0[0]), 6), round(float(mu0[1]), 6)),
                sigma0=(
                    (round(float(cov_shrunk[0, 0]), 6), round(float(cov_shrunk[0, 1]), 6)),
                    (round(float(cov_shrunk[1, 0]), 6), round(float(cov_shrunk[1, 1]), 6)),
                ),
            )
            priors_map[tid, reg] = dp
            meta_priors[f"{tid}__{reg}"] = {
                "emp_mu": [round(float(x), 4) for x in emp_mu],
                "prior_mu0": list(dp.mu0),
                "prior_sigma0": [list(r) for r in dp.sigma0],
            }

    return cal_map, priors_map, meta_priors


def _admit_with_optional_overrides(
    decisions,
    contract: QueryContract,
    override_probs: dict[str, float] | None = None,
) -> tuple[str, ...]:
    """Exact admission / Top-K selection matching `system.runner` (`DefaultAdmission`)."""
    scored: list[tuple[float, str]] = []
    for d in decisions:
        if not d.eligible:
            continue
        if not contract.allow_prior and d.source == "prior":
            continue
        p = (
            override_probs[d.candidate_id]
            if (override_probs is not None and d.candidate_id in override_probs)
            else d.probability
        )
        if p is None:
            continue
        g = float(contract.gain(p))
        if g >= -1e-15:
            scored.append((g, d.candidate_id))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    if contract.limit is not None:
        scored = scored[: int(contract.limit)]
    return tuple(cid for _g, cid in scored)


def _score_returned(
    returned: tuple[str, ...],
    labels: dict[str, int],
    contract: QueryContract,
) -> tuple[float, int, int]:
    m_star = sum(1 for y in labels.values() if y == 1)
    m_target = m_star if contract.limit is None else min(int(contract.limit), m_star)
    ret = [c for c in returned if c in labels]
    tp = sum(1 for c in ret if labels[c] == 1)
    fp = len(ret) - tp
    u_val = float(eval_utility(tp, fp, m_star, contract.limit, contract.weights))
    u_norm = (u_val / float(m_target)) if m_target > 0 else float("nan")
    return u_norm, tp, fp


_WORKER_CTX: dict[str, Any] = {}


def _init_task_worker(
    task_id: str,
    cfg: dict[str, Any],
    cal_map: dict[tuple[str, str], tuple],
    priors_map: dict[tuple[str, str], DriftPrior],
    s0_priors_by_obj: dict[str, Any],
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
        include_groups=False,
    )
    c08 = fsum(a.cost for a in b.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    known_gold = {cid: int(y) for cid, y in tr.labels.items() if y is not None}
    m_star_gold = sum(1 for y in known_gold.values() if y == 1)

    s0 = S0_Pointwise()
    obs_map = {o.key: o for o in b.observations}
    a9_by_cid = {a.members[0]: a for a in b.actions if a.kind == "S0" and a.tier == "tdec_9b"}
    a08_by_cid = {a.members[0]: a for a in b.actions if a.kind == "S0" and a.tier == "tdec_0p8b"}

    ref9b_label: dict[str, int] = {}
    ref9b_prob: dict[str, float] = {}
    ref9b_cost: dict[str, float] = {}
    raw08_prob: dict[str, float] = {}
    for cid in known_gold:
        a9 = a9_by_cid.get(cid)
        if a9 is not None and a9.key in obs_map and not obs_map[a9.key].invalid:
            p9 = float(s0.decode((obs_map[a9.key],)))
            ref9b_prob[cid] = p9
            ref9b_label[cid] = 1 if p9 >= 0.5 else 0
            ref9b_cost[cid] = float(a9.cost)
        a08 = a08_by_cid.get(cid)
        if a08 is not None and a08.key in obs_map and not obs_map[a08.key].invalid:
            raw08_prob[cid] = float(s0.decode((obs_map[a08.key],)))

    _WORKER_CTX.clear()
    _WORKER_CTX.update(
        task_id=task_id,
        cfg=cfg,
        surf=surf,
        bundle=b,
        c08=c08,
        known_gold=known_gold,
        m_star_gold=m_star_gold,
        ref9b_label=ref9b_label,
        ref9b_prob=ref9b_prob,
        ref9b_cost=ref9b_cost,
        raw08_prob=raw08_prob,
        cal_map=cal_map,
        priors_map=priors_map,
        s0_priors_by_obj=s0_priors_by_obj,
    )


def _run_cell(cell: tuple[str, str, float, str | float, int]) -> list[dict[str, Any]]:
    regime, obj_name, b_mult, lim_spec, seed = cell
    ctx = _WORKER_CTX
    tid = ctx["task_id"]
    cfg = ctx["cfg"]
    b_base = ctx["bundle"]
    cal_tuple = ctx["cal_map"][tid, regime]
    b_reg = dc_replace(b_base, calibration=cal_tuple)
    prior = ctx["priors_map"][tid, regime]
    s0_p = ctx["s0_priors_by_obj"][obj_name]
    weights = tuple(map(float, cfg["objectives"][obj_name]))

    m_star_g = ctx["m_star_gold"]
    limit_k = None if lim_spec == "exhaustive" else max(5, int(round(float(lim_spec) * m_star_g)))
    lim_lbl = "exhaustive" if lim_spec == "exhaustive" else f"{float(lim_spec):.2f}"
    budget_exec = float(b_mult) * float(ctx["c08"])
    contract = QueryContract(
        budget=budget_exec,
        limit=limit_k,
        weights=weights,
        wave_size=32,
        allow_prior=False,
    )

    known_gold = ctx["known_gold"]
    ref9b_label = ctx["ref9b_label"]
    ref9b_prob = ctx["ref9b_prob"]
    ref9b_cost = ctx["ref9b_cost"]
    act_tier_by_key = {a.key: a.tier for a in b_reg.actions}

    def oracle_9b(cid: str) -> tuple[float, float]:
        return float(ref9b_label.get(cid, 0)), float(ref9b_cost.get(cid, 0.0))

    # 1. Run T0_frozen baseline once for this cell
    t0_start = time.perf_counter()
    sel0, kw0 = build_a1_arm(
        "vnext_s0_only", tid, len(b_reg.candidates), s0_p, cfg, limit=limit_k, seed=seed
    )
    pol0 = dc_replace(sel0, inner=dc_replace(sel0.inner, incremental_index=True))
    kw0["estimator"] = EVSICalibrationEstimator(target_tier="tdec_0p8b", use_posterior_predictive=True)
    out0 = run(contract, pol0, b_reg, **kw0)
    audit_trace(out0, b_reg)
    t0_ms = (time.perf_counter() - t0_start) * 1000.0

    u0_9b, tp0_9b, fp0_9b = _score_returned(out0.returned, ref9b_label, contract)
    u0_g, tp0_g, fp0_g = _score_returned(out0.returned, known_gold, contract)
    dec0_by_cid = {d.candidate_id: d for d in out0.decisions}

    # Precompute frozen baseline probability on `tdec_0p8b` for flip tracking
    def _frozen_08_prob(cid: str) -> float:
        r = ctx["raw08_prob"].get(cid, 0.5)
        for k, t, _v, a_c, b_c in cal_tuple:
            if k == "S0" and t == "tdec_0p8b":
                return safe_sigmoid(a_c * safe_logit(r) + b_c)
        return r

    rows: list[dict[str, Any]] = [
        {
            "task_id": tid,
            "regime": regime,
            "objective": obj_name,
            "budget_mult": float(b_mult),
            "limit_ratio": lim_lbl,
            "limit_k": -1 if limit_k is None else int(limit_k),
            "seed": int(seed),
            "b_tune": 0,
            "arm": "T0_frozen",
            "audit_ok": True,
            "exec_cost_sec": round(float(out0.cost), 6),
            "tune_calls_spent": 0,
            "sampling_rate": 0.0,
            "tune_cost_sec": 0.0,
            "param_shift_norm": 0.0,
            "n_08_active": 0,
            "flip_rate": 0.0,
            "flips_toward_9b": 0,
            "flips_away_9b": 0,
            "net_flips_9b": 0,
            "flips_toward_gold": 0,
            "flips_away_gold": 0,
            "net_flips_gold": 0,
            "u_cal_only_9b": round(u0_9b, 6),
            "u_anchor_only_9b": round(u0_9b, 6),
            "u_full_9b": round(u0_9b, 6),
            "u_cal_only_gold": round(u0_g, 6),
            "u_anchor_only_gold": round(u0_g, 6),
            "u_full_gold": round(u0_g, 6),
            "pure_cal_gain_9b": 0.0,
            "direct_anchor_gain_9b": 0.0,
            "pure_cal_above_anchor_9b": 0.0,
            "pure_cal_gain_gold": 0.0,
            "direct_anchor_gain_gold": 0.0,
            "pure_cal_above_anchor_gold": 0.0,
            "wall_ms": round(t0_ms, 2),
        }
    ]

    # 2. Run all active arms across `B_TUNE_GRID`
    for b_tune in B_TUNE_GRID:
        for arm in ACTIVE_ARMS:
            ts = time.perf_counter()
            sel, kw = build_a1_arm(
                "vnext_s0_only", tid, len(b_reg.candidates), s0_p, cfg, limit=limit_k, seed=seed
            )
            sink: dict[str, Any] = {}
            evsi_pol = EVSIActiveCalibrationPolicy(
                inner=dc_replace(sel.inner, incremental_index=True),
                mode=arm,
                prior=prior,
                tune_oracle=oracle_9b,
                tune_budget_calls=int(b_tune),
                fixed_batch_size=4,
                batch_grid=DEFAULT_BATCH_GRID,
                n_qmc=24,
                seed=seed,
                summary_sink=sink,
            )
            pol = dc_replace(sel, inner=evsi_pol)
            kw["estimator"] = EVSICalibrationEstimator(
                target_tier="tdec_0p8b",
                use_posterior_predictive=(arm != "T2_map_unif"),
            )
            out = run(contract, pol, b_reg, **kw)
            audit_trace(out, b_reg)
            w_ms = (time.perf_counter() - ts) * 1000.0

            # Metric 1 & 2: sampling & parameter shift norm
            calls_spent = int(sink.get("tune_calls_spent", 0))
            tune_c = float(sink.get("tune_cost_sec", 0.0))
            part_mus = sink.get("part_mus", {})
            part_cnts = sink.get("part_anchor_counts", {})
            mu0_a, mu0_b = prior.mu0
            if part_mus:
                tot_w = sum(max(1, int(part_cnts.get(p, 0))) for p in part_mus)
                shift_norm = (
                    sum(
                        max(1, int(part_cnts.get(p, 0)))
                        * sqrt((m[0] - mu0_a) ** 2 + (m[1] - mu0_b) ** 2)
                        for p, m in part_mus.items()
                    )
                    / float(tot_w)
                )
            else:
                shift_norm = 0.0

            anchor_recs = sink.get("anchor_records", ())
            anchor_cids = {r["cid"] for r in anchor_recs}
            # Direct 9B override probabilities on paid anchors `A_paid`
            anchor_overrides = {
                cid: (0.999 if ref9b_label.get(cid, 0) == 1 else 0.001)
                for cid in anchor_cids
            }

            # Metric 3: Actual 0.8B decision flips on non-anchor `0.8B`-settled items
            n_08_act = 0
            f_tow_9 = f_aw_9 = f_tow_g = f_aw_g = 0
            for d in out.decisions:
                if d.source != "S0" or d.probability is None or len(d.dependencies) != 1:
                    continue
                if d.candidate_id in anchor_cids:
                    continue
                # Identify target tier `tdec_0p8b`
                if act_tier_by_key.get(d.dependencies[0]) != "tdec_0p8b":
                    continue
                n_08_act += 1
                p_f = _frozen_08_prob(d.candidate_id)
                ad_old = contract.gain(p_f) >= -1e-15
                ad_new = contract.gain(d.probability) >= -1e-15
                if ad_new != ad_old:
                    y9 = ref9b_label.get(d.candidate_id)
                    if y9 is not None:
                        if int(ad_new) == y9:
                            f_tow_9 += 1
                        else:
                            f_aw_9 += 1
                    yg = known_gold.get(d.candidate_id)
                    if yg is not None:
                        if int(ad_new) == yg:
                            f_tow_g += 1
                        else:
                            f_aw_g += 1

            # Metric 4: Exact 3-way utility decomposition (pure cal, direct anchor only, full)
            u_cal_9b, _, _ = _score_returned(out.returned, ref9b_label, contract)
            u_cal_g, _, _ = _score_returned(out.returned, known_gold, contract)

            ret_anchor_only = _admit_with_optional_overrides(
                out0.decisions, contract, anchor_overrides
            )
            u_anc_9b, _, _ = _score_returned(ret_anchor_only, ref9b_label, contract)
            u_anc_g, _, _ = _score_returned(ret_anchor_only, known_gold, contract)

            ret_full = _admit_with_optional_overrides(
                out.decisions, contract, anchor_overrides
            )
            u_full_9b, _, _ = _score_returned(ret_full, ref9b_label, contract)
            u_full_g, _, _ = _score_returned(ret_full, known_gold, contract)

            rows.append(
                {
                    "task_id": tid,
                    "regime": regime,
                    "objective": obj_name,
                    "budget_mult": float(b_mult),
                    "limit_ratio": lim_lbl,
                    "limit_k": -1 if limit_k is None else int(limit_k),
                    "seed": int(seed),
                    "b_tune": int(b_tune),
                    "arm": arm,
                    "audit_ok": True,
                    "exec_cost_sec": round(float(out.cost), 6),
                    "tune_calls_spent": calls_spent,
                    "sampling_rate": round(calls_spent / float(b_tune), 4),
                    "tune_cost_sec": round(tune_c, 6),
                    "param_shift_norm": round(shift_norm, 6),
                    "n_08_active": n_08_act,
                    "flip_rate": round((f_tow_9 + f_aw_9) / float(n_08_act), 6) if n_08_act > 0 else 0.0,
                    "flips_toward_9b": f_tow_9,
                    "flips_away_9b": f_aw_9,
                    "net_flips_9b": f_tow_9 - f_aw_9,
                    "flips_toward_gold": f_tow_g,
                    "flips_away_gold": f_aw_g,
                    "net_flips_gold": f_tow_g - f_aw_g,
                    "u_cal_only_9b": round(u_cal_9b, 6),
                    "u_anchor_only_9b": round(u_anc_9b, 6),
                    "u_full_9b": round(u_full_9b, 6),
                    "u_cal_only_gold": round(u_cal_g, 6),
                    "u_anchor_only_gold": round(u_anc_g, 6),
                    "u_full_gold": round(u_full_g, 6),
                    "pure_cal_gain_9b": round(u_cal_9b - u0_9b, 6),
                    "direct_anchor_gain_9b": round(u_anc_9b - u0_9b, 6),
                    "pure_cal_above_anchor_9b": round(u_full_9b - u_anc_9b, 6),
                    "pure_cal_gain_gold": round(u_cal_g - u0_g, 6),
                    "direct_anchor_gain_gold": round(u_anc_g - u0_g, 6),
                    "pure_cal_above_anchor_gold": round(u_full_g - u_anc_g, 6),
                    "wall_ms": round(w_ms, 2),
                }
            )
    return rows


def run_ablation(tasks: tuple[str, ...], workers: int) -> pd.DataFrame:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    guard_sealed_paths([OUT_DIR, NATURAL_SNAP_DIR])
    cfg = load_config()
    surf = HardwareCostSurface.load()

    t_all = time.perf_counter()
    print("[EVSI Round 1] Building LOTO calibrations & empirical-Bayes drift priors...", flush=True)
    cal_map, priors_map, meta_priors = build_loto_calibrations_and_priors(surf)
    (OUT_DIR / "loto_priors.json").write_text(
        json.dumps(meta_priors, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[EVSI Round 1] Priors ready in {time.perf_counter() - t_all:.1f}s", flush=True)

    # Fit per-(task, objective) S0 escalation priors strictly on `cal`
    s0_priors_all: dict[str, dict[str, Any]] = {}
    for tid in tasks:
        s0_priors_all[tid] = {}
        for obj in OBJECTIVES:
            w = tuple(map(float, cfg["objectives"][obj]))
            s0_priors_all[tid][obj] = fit_external_s0_priors(
                tid, cfg, cost_mode="hardware_surface", surface=surf, weights=w
            )

    cells = [
        (reg, obj, bm, lim, sd)
        for reg in REGIMES
        for obj in OBJECTIVES
        for bm in B_EXEC_MULTS
        for lim in LIMITS
        for sd in SEEDS
    ]
    ctx_mp = multiprocessing.get_context("spawn")
    shard_dir = OUT_DIR / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    dfs = []
    for tid in tasks:
        s_path = shard_dir / f"{tid}.csv"
        expected_rows = len(cells) * (1 + len(B_TUNE_GRID) * len(ACTIVE_ARMS))
        if s_path.exists():
            n_prev = sum(1 for _ in s_path.open()) - 1
            if n_prev == expected_rows:
                print(f"[EVSI Round 1] Skip completed {tid} ({n_prev} rows)", flush=True)
                dfs.append(pd.read_csv(s_path))
                continue
        t0 = time.perf_counter()
        w_eff = min(workers, 16 if tid == "esci_exact" else workers)
        task_rows: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=w_eff,
            mp_context=ctx_mp,
            initializer=_init_task_worker,
            initargs=(tid, cfg, cal_map, priors_map, s0_priors_all[tid]),
        ) as pool:
            for rr in pool.map(_run_cell, cells):
                task_rows.extend(rr)
        df_t = pd.DataFrame(task_rows)
        tmp = s_path.with_suffix(".tmp.csv")
        df_t.to_csv(tmp, index=False)
        tmp.replace(s_path)
        dfs.append(df_t)
        print(
            f"[EVSI Round 1] Finished {tid:16s}: {len(df_t)} rows in {time.perf_counter() - t0:.1f}s "
            f"(audit_ok={int(df_t['audit_ok'].sum())}/{len(df_t)})",
            flush=True,
        )

    df_all = pd.concat(dfs, ignore_index=True)
    tmp_all = (OUT_DIR / "evsi_round1_runs.csv").with_suffix(".tmp.csv")
    df_all.to_csv(tmp_all, index=False)
    tmp_all.replace(OUT_DIR / "evsi_round1_runs.csv")
    print(
        f"[EVSI Round 1] ALL COMPLETE! {len(df_all)} trajectories in {time.perf_counter() - t_all:.1f}s",
        flush=True,
    )
    return df_all


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Round 1 EVSI Active Calibration Ablation.")
    parser.add_argument("--tasks", nargs="*", default=list(EXT8_TASKS))
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    run_ablation(tuple(args.tasks), workers=args.workers)


if __name__ == "__main__":
    main()
