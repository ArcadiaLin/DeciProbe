"""Supplementary §2.3 Replay: 2x2 Factorial Offline Calibration of Simplified (Direct-Admit) S2.

Zero extra GPU calls — pure CPU out-of-sample replay on frozen snapshots:
  1. `runs/acquisition/selectivity-sweep-v1` (cross-prevalence drift 0%–50%, strict zero-overlap
     entity-disjoint for Join & candidate-disjoint for Filter).
  2. `runs/acquisition/external-natural-v1` (all 8 natural external tasks, strict 50/50
     entity/group-disjoint Fold 0 cal -> Fold 1 eval).

2x2 Factorial S2 variants compared against same-domain S0 and frozen S1(0.5):
  - S2_Verify_Fixed : (theta0=0.90, theta1=0.95) + S0 verify on chosen witness (current Main 2)
  - S2_Direct_Fixed : (theta0=0.90, theta1=0.95) + calibrated direct-admit (0 S0 verify)
  - S2_Verify_Cal   : prevalence-agnostic offline-calibrated (theta0*, theta1*) + S0 verify
  - S2_Direct_Cal   : prevalence-agnostic offline-calibrated (theta0*, theta1*) + calibrated direct-admit
  - S2_Auto_Cal     : offline calibration-selected mode (Direct_Cal iff safe & cheaper on cal fold,
                      else Verify_Cal — automatically protecting low-witness-precision tasks like BioDEX)
"""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from eval.calibration import fit_platt
from eval.loaders import frozen_s0
from eval.loaders import manifest as load_manifest
from eval.metrics import OBJECTIVES
from eval.stats import paired_cluster_bootstrap
from experiments.main1.external_gold import EXT8_TASKS
from experiments.main2.eval_controlled_sparse import (
    ALL_TIERS,
    E16_DIR,
    E17_DIR,
    TASK_LABELS,
    TIER_LABELS,
    _configure_matplotlib,
)
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.loaders.e16_e17 import read_rates

SWEEP_SNAPSHOT = Path("runs/acquisition/selectivity-sweep-v1")
SWEEP_MANIFEST = Path("runs/main2/selectivity-sweep/workloads_manifest.csv")
NATURAL_SNAPSHOT = Path("runs/acquisition/external-natural-v1")
DEFAULT_OUT = Path("runs/main2/s2-direct-cal-eval")
DEFAULT_FIG_DEST = Path("docs/experiments/main2/external-gold/figures")

THETA0_GRID: tuple[float, ...] = (0.50, 0.65, 0.80, 0.90)
THETA1_GRID: tuple[float, ...] = (0.60, 0.75, 0.85, 0.95)
CAL_FOCUS_RATES: tuple[float, ...] = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fold_bit(key: str) -> int:
    return hashlib.sha256(key.encode("utf-8")).digest()[0] & 1


def _platt(p: np.ndarray | float, a: float, b: float) -> np.ndarray:
    c = np.clip(p, 1e-6, 1.0 - 1e-6)
    return expit(a * logit(c) + b)


def _admit_u_bal(p: np.ndarray) -> np.ndarray:
    r, f, n = OBJECTIVES["U_bal"]
    return (r + n) * p - f * (1.0 - p) >= -1e-15


def eval_s2_group_list(
    *,
    member_lists: list[tuple[str, ...]],
    s0_map: dict[str, dict[str, Any]],
    s2_map: dict[tuple[str, ...], dict[str, Any]],
    y_map: dict[str, int],
    cl_map: dict[str, str],
    op: str,
    rate: float,
    s0_ab: tuple[float, float],
    theta0: float,
    theta1: float,
    direct: bool,
    witness_ab: tuple[float, float] | None = None,
    n_boot: int = 500,
    boot_seed: int = 20261213,
    epsilon: float = 0.01,
) -> dict[str, Any]:
    """Evaluate one S2 configuration on a list of disjoint groups (incl. optional singletons)."""
    all_ids = [m for ms in member_lists for m in ms]
    n = len(all_ids)
    assert len(set(all_ids)) == n, "duplicate candidate in S2 eval slice"
    y = np.array([y_map[c] for c in all_ids], dtype=int)
    s0_cal = _platt(np.array([float(s0_map[c]["prob_true"]) for c in all_ids]), *s0_ab)
    base_pred = _admit_u_bal(s0_cal)
    s0_cost = np.array([int(s0_map[c]["prompt_tokens"]) * rate / 1e6 for c in all_ids])
    base_cost = float(s0_cost.sum())

    follow = np.zeros(n, dtype=bool)
    direct_pred = np.zeros(n, dtype=bool)
    grp_cost = 0.0
    sv_s0_cost = 0.0
    full_s0_cost = 0.0

    n_multi = 0
    n_closed = 0
    n_sv = 0
    n_sv_true_pos = 0
    n_sv_admit = 0
    n_sv_fp = 0
    n_sv_missed_other = 0
    n_full_open = 0

    pos = 0
    for ms in member_lists:
        m = len(ms)
        sl = slice(pos, pos + m)
        if m == 1:
            follow[pos] = True
            pos += 1
            continue
        n_multi += 1
        obs = s2_map[ms]
        grp_cost += float(obs["prompt_tokens"]) * rate / 1e6
        probs = [float(x) for x in obs["choice_probs"]]
        s_0 = probs[0]
        best = int(np.argmax(probs))
        if best == 0 and s_0 > theta0:
            n_closed += 1
        elif 1 <= best <= m and (s_0 + probs[best]) >= theta1:
            n_sv += 1
            chosen = best - 1
            g_pos = int(y[sl].sum())
            hit = int(y[pos + chosen] == 1)
            n_sv_true_pos += hit
            n_sv_missed_other += g_pos - hit
            if direct:
                p_w = float(_platt(probs[best], *witness_ab)) if witness_ab is not None else probs[best]
                if p_w >= 1.0 / 3.0:
                    direct_pred[pos + chosen] = True
                    n_sv_admit += 1
                    if y[pos + chosen] == 0:
                        n_sv_fp += 1
            else:
                follow[pos + chosen] = True
                sv_s0_cost += float(s0_cost[pos + chosen])
        else:
            n_full_open += 1
            follow[sl] = True
            full_s0_cost += float(s0_cost[sl].sum())
        pos += m

    pred = (follow & base_pred) | direct_pred
    total_cost = grp_cost + float(s0_cost[follow].sum())
    delta = (pred.astype(int) - base_pred.astype(int)) * (3 * y - 1)
    clusters = [cl_map[c] for c in all_ids] if op == "join" else [gi for gi, ms in enumerate(member_lists) for _ in ms]
    ci = paired_cluster_bootstrap(
        clusters, delta.astype(float), np.zeros(n, dtype=float), n_boot=n_boot, seed=boot_seed
    )

    n_pos = int(y.sum())
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    s0_tp = int((base_pred & (y == 1)).sum())

    return {
        "n_items": n,
        "n_multi_groups": n_multi,
        "n_pos": n_pos,
        "realized_prevalence": n_pos / n,
        "cr": total_cost / base_cost,
        "grp_share": grp_cost / base_cost,
        "sv_s0_share": sv_s0_cost / base_cost,
        "full_s0_share": full_s0_cost / base_cost,
        "du": float(ci.difference),
        "ci_lo": float(ci.low),
        "ci_hi": float(ci.high),
        "passed": bool(ci.low >= -epsilon and total_cost < base_cost - 1e-9),
        "s0_recall": s0_tp / n_pos if n_pos else np.nan,
        "recall": tp / n_pos if n_pos else np.nan,
        "precision": tp / (tp + fp) if (tp + fp) > 0 else np.nan,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "closed_rate": n_closed / n_multi if n_multi else np.nan,
        "sv_rate": n_sv / n_multi if n_multi else np.nan,
        "full_open_rate": n_full_open / n_multi if n_multi else np.nan,
        "sv_true_pos_rate": n_sv_true_pos / n_sv if n_sv else np.nan,
        "sv_admit_rate": n_sv_admit / n_sv if n_sv else np.nan,
        "sv_direct_fp_rate": n_sv_fp / n_sv_admit if n_sv_admit else 0.0,
        "sv_missed_other_pos": n_sv_missed_other,
        "fallback_item_rate": float(follow.mean()),
    }


def eval_s1_group_list(
    *,
    member_lists: list[tuple[str, ...]],
    s0_map: dict[str, dict[str, Any]],
    s1_map: dict[tuple[str, ...], dict[str, Any]],
    y_map: dict[str, int],
    cl_map: dict[str, str],
    op: str,
    rate: float,
    s0_ab: tuple[float, float],
    n_boot: int = 500,
    boot_seed: int = 20261213,
    epsilon: float = 0.01,
) -> dict[str, Any]:
    all_ids = [m for ms in member_lists for m in ms]
    n = len(all_ids)
    y = np.array([y_map[c] for c in all_ids], dtype=int)
    s0_cal = _platt(np.array([float(s0_map[c]["prob_true"]) for c in all_ids]), *s0_ab)
    base_pred = _admit_u_bal(s0_cal)
    s0_cost = np.array([int(s0_map[c]["prompt_tokens"]) * rate / 1e6 for c in all_ids])
    base_cost = float(s0_cost.sum())

    follow = np.zeros(n, dtype=bool)
    grp_cost = 0.0
    pos = 0
    for ms in member_lists:
        m = len(ms)
        sl = slice(pos, pos + m)
        if m == 1:
            follow[pos] = True
            pos += 1
            continue
        obs = s1_map[ms]
        grp_cost += float(obs["prompt_tokens"]) * rate / 1e6
        if float(obs["p_group_positive"]) >= 0.5:
            follow[sl] = True
        pos += m

    pred = follow & base_pred
    total_cost = grp_cost + float(s0_cost[follow].sum())
    delta = (pred.astype(int) - base_pred.astype(int)) * (3 * y - 1)
    clusters = [cl_map[c] for c in all_ids] if op == "join" else [gi for gi, ms in enumerate(member_lists) for _ in ms]
    ci = paired_cluster_bootstrap(
        clusters, delta.astype(float), np.zeros(n, dtype=float), n_boot=n_boot, seed=boot_seed
    )
    n_pos = int(y.sum())
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    s0_tp = int((base_pred & (y == 1)).sum())
    return {
        "n_items": n,
        "n_multi_groups": sum(1 for ms in member_lists if len(ms) > 1),
        "n_pos": n_pos,
        "realized_prevalence": n_pos / n,
        "cr": total_cost / base_cost,
        "grp_share": grp_cost / base_cost,
        "sv_s0_share": 0.0,
        "full_s0_share": float(s0_cost[follow].sum()) / base_cost,
        "du": float(ci.difference),
        "ci_lo": float(ci.low),
        "ci_hi": float(ci.high),
        "passed": bool(ci.low >= -epsilon and total_cost < base_cost - 1e-9),
        "s0_recall": s0_tp / n_pos if n_pos else np.nan,
        "recall": tp / n_pos if n_pos else np.nan,
        "precision": tp / (tp + fp) if (tp + fp) > 0 else np.nan,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "closed_rate": np.nan,
        "sv_rate": 0.0,
        "full_open_rate": np.nan,
        "sv_true_pos_rate": np.nan,
        "sv_admit_rate": np.nan,
        "sv_direct_fp_rate": 0.0,
        "sv_missed_other_pos": 0,
        "fallback_item_rate": float(follow.mean()),
    }


def fit_s2_witness_platt(
    unique_cal_groups: list[tuple[str, ...]],
    s2_map: dict[tuple[str, ...], dict[str, Any]],
    y_map: dict[str, int],
) -> tuple[tuple[float, float] | None, int, float]:
    """Fit offline Platt calibration for P(y_chosen = 1 | s_only_best) on calibration groups."""
    pairs: list[tuple[float, int]] = []
    for ms in unique_cal_groups:
        if len(ms) <= 1:
            continue
        obs = s2_map[ms]
        probs = [float(x) for x in obs["choice_probs"]]
        best = int(np.argmax(probs))
        if 1 <= best <= len(ms):
            pairs.append((probs[best], int(y_map[ms[best - 1]])))
    if not pairs:
        return None, 0, float("nan")
    hit_rate = float(np.mean([y for _, y in pairs]))
    if len(pairs) < 8:
        return (1.0, 0.0), len(pairs), hit_rate
    ab = fit_platt(pairs)
    return (float(ab[0]), float(ab[1])), len(pairs), hit_rate


def select_prevalence_agnostic_thresholds(
    *,
    cal_slices: dict[float, list[tuple[str, ...]]],
    s0_map: dict[str, dict[str, Any]],
    s2_map: dict[tuple[str, ...], dict[str, Any]],
    y_map: dict[str, int],
    cl_map: dict[str, str],
    op: str,
    rate: float,
    s0_ab: tuple[float, float],
    direct: bool,
    witness_ab: tuple[float, float] | None,
) -> tuple[float, float, float, float, bool]:
    """Select ONE fixed (theta0*, theta1*) on cal_slices without knowing target test selectivity.

    Safety rule: require `du >= -0.005` AND `ci_lo >= -0.01` on EVERY calibration slice.
    Objective: minimize mean cost ratio across calibration slices.
    Returns: (theta0*, theta1*, cal_mean_cr, cal_worst_ci_lo, found_safe).
    """
    best_cfg: tuple[float, float] | None = None
    best_score = float("inf")
    best_worst_lo = -1.0

    for t0, t1 in product(THETA0_GRID, THETA1_GRID):
        crs: list[float] = []
        worst_lo = float("inf")
        safe = True
        for ms_list in cal_slices.values():
            if not ms_list:
                continue
            r = eval_s2_group_list(
                member_lists=ms_list,
                s0_map=s0_map,
                s2_map=s2_map,
                y_map=y_map,
                cl_map=cl_map,
                op=op,
                rate=rate,
                s0_ab=s0_ab,
                theta0=t0,
                theta1=t1,
                direct=direct,
                witness_ab=witness_ab,
                n_boot=200,
                boot_seed=20261213,
            )
            crs.append(r["cr"])
            worst_lo = min(worst_lo, r["ci_lo"])
            if r["du"] < -0.005 or r["ci_lo"] < -0.01:
                safe = False
                break
        if safe and crs:
            m_cr = float(np.mean(crs))
            if m_cr < best_score - 1e-9:
                best_score = m_cr
                best_cfg = (t0, t1)
                best_worst_lo = worst_lo

    if best_cfg is not None:
        return best_cfg[0], best_cfg[1], best_score, best_worst_lo, True

    # Fallback to frozen conservative (0.90, 0.95) and report its cal stats honestly
    crs = []
    worst_lo = float("inf")
    for ms_list in cal_slices.values():
        if not ms_list:
            continue
        r = eval_s2_group_list(
            member_lists=ms_list,
            s0_map=s0_map,
            s2_map=s2_map,
            y_map=y_map,
            cl_map=cl_map,
            op=op,
            rate=rate,
            s0_ab=s0_ab,
            theta0=0.90,
            theta1=0.95,
            direct=direct,
            witness_ab=witness_ab,
            n_boot=200,
            boot_seed=20261213,
        )
        crs.append(r["cr"])
        worst_lo = min(worst_lo, r["ci_lo"])
    return 0.90, 0.95, float(np.mean(crs)), worst_lo, False


def run_sweep_experiment(
    e16_rates: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Experiment A: Strict zero-overlap cross-prevalence S2 calibration on selectivity-sweep-v1."""
    snap = Snapshot(SWEEP_SNAPSHOT)
    snap.verify()
    w_df = pd.read_csv(SWEEP_MANIFEST)

    cal_summary_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    for task in ("biodex_reaction", "esci_exact", "movie_negative", "fever_supports"):
        op = "join" if task in ("biodex_reaction", "esci_exact") else "filter"
        tm = load_manifest(E16_DIR, E17_DIR, task, "test")
        y_map = {str(r["candidate_id"]): int(r["label"]) for r in tm}
        cl_map = {str(r["candidate_id"]): str(r["group_id"]) for r in tm}

        s0_by_t: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in ALL_TIERS}
        s1_by_tk: dict[tuple[str, int], dict[tuple[str, ...], dict[str, Any]]] = {}
        s2_by_tk: dict[tuple[str, int], dict[tuple[str, ...], dict[str, Any]]] = {}
        for r in snap.rows(task):
            if r["split"] != "test":
                continue
            if r["structure"] == "S0":
                s0_by_t[r["tier"]][r["candidate_id"]] = r
            elif r["structure"] == "S1":
                s1_by_tk.setdefault((r["tier"], int(r["requested_k"])), {})[tuple(r["member_item_ids"])] = r
            elif r["structure"] == "S2":
                s2_by_tk.setdefault((r["tier"], int(r["requested_k"])), {})[tuple(r["member_item_ids"])] = r

        s0_platt = {t: frozen_s0(E16_DIR, E17_DIR, task, t)[3:] for t in ALL_TIERS}
        sub_t = w_df[w_df["task"] == task]
        all_rates = sorted(sub_t["target_selectivity"].unique())

        for k in (4, 8):
            sub_k = sub_t[sub_t["k"] == k]
            # Build STRICTLY DISJOINT calibration (seed1) vs evaluation (seeds 2 & 3)
            if op == "join":
                cal_df = sub_k[sub_k["seed"] == 20261221].copy()
                cal_df["ent"] = [cl_map[s.split("|")[0]] for s in cal_df["member_ids"]]
                cal_df = cal_df[cal_df["ent"].map(_fold_bit) == 0]

                eval_df = sub_k[sub_k["seed"].isin([20261222, 20261223])].copy()
                eval_df["ent"] = [cl_map[s.split("|")[0]] for s in eval_df["member_ids"]]
                eval_df = eval_df[eval_df["ent"].map(_fold_bit) == 1]

                assert not (set(cal_df["ent"]) & set(eval_df["ent"])), f"Entity leak in {task}"
            else:
                eval_df = sub_k[sub_k["seed"].isin([20261222, 20261223])].copy()
                eval_cids = {m for s in eval_df["member_ids"] for m in s.split("|")}
                cal_raw = sub_k[sub_k["seed"] == 20261221]
                mask = [not (set(s.split("|")) & eval_cids) for s in cal_raw["member_ids"]]
                cal_df = cal_raw[mask].copy()

            cal_cids = {m for s in cal_df["member_ids"] for m in s.split("|")}
            ev_cids_check = {m for s in eval_df["member_ids"] for m in s.split("|")}
            assert not (cal_cids & ev_cids_check), f"Candidate leak in {task} k={k}"

            # Unique calibration groups for witness Platt fit (pooled across ALL cal selectivities)
            unique_cal_ms = [tuple(s.split("|")) for s in cal_df["member_ids"].unique()]
            # Calibration slices across the sparse-to-moderate focus band + 30% stress check
            cal_slice_rates = [r for r in (*CAL_FOCUS_RATES, 0.30) if any(np.isclose(all_rates, r))]
            cal_slices: dict[float, list[tuple[str, ...]]] = {}
            for sel in cal_slice_rates:
                ms_s = cal_df[np.isclose(cal_df["target_selectivity"], sel)]["member_ids"].tolist()
                if len(ms_s) >= 5:
                    cal_slices[sel] = [tuple(s.split("|")) for s in ms_s]

            for tier in ALL_TIERS:
                rate = float(e16_rates[tier])
                s0_ab = s0_platt[tier]
                w_ab, cal_n_w, cal_hit = fit_s2_witness_platt(unique_cal_ms, s2_by_tk[(tier, k)], y_map)

                v_t0, v_t1, v_cr, v_lo, v_safe = select_prevalence_agnostic_thresholds(
                    cal_slices=cal_slices,
                    s0_map=s0_by_t[tier],
                    s2_map=s2_by_tk[(tier, k)],
                    y_map=y_map,
                    cl_map=cl_map,
                    op=op,
                    rate=rate,
                    s0_ab=s0_ab,
                    direct=False,
                    witness_ab=None,
                )
                d_t0, d_t1, d_cr, d_lo, d_safe = select_prevalence_agnostic_thresholds(
                    cal_slices=cal_slices,
                    s0_map=s0_by_t[tier],
                    s2_map=s2_by_tk[(tier, k)],
                    y_map=y_map,
                    cl_map=cl_map,
                    op=op,
                    rate=rate,
                    s0_ab=s0_ab,
                    direct=True,
                    witness_ab=w_ab,
                )
                # Auto-selection strictly from calibration fold: enable Direct iff safe AND cheaper than Verify_Cal!
                auto_direct = bool(d_safe and (not v_safe or d_cr < v_cr - 1e-6))
                auto_t0, auto_t1 = (d_t0, d_t1) if auto_direct else (v_t0, v_t1)

                cal_summary_rows.append(
                    {
                        "task": task,
                        "op": op,
                        "tier": tier,
                        "k": k,
                        "cal_unique_groups": len(unique_cal_ms),
                        "cal_witness_groups": cal_n_w,
                        "cal_witness_true_rate": cal_hit,
                        "cal_platt_a": w_ab[0] if w_ab else np.nan,
                        "cal_platt_b": w_ab[1] if w_ab else np.nan,
                        "verify_cal_t0": v_t0,
                        "verify_cal_t1": v_t1,
                        "verify_cal_safe": v_safe,
                        "verify_cal_mean_cr": v_cr,
                        "verify_cal_worst_lo": v_lo,
                        "direct_cal_t0": d_t0,
                        "direct_cal_t1": d_t1,
                        "direct_cal_safe": d_safe,
                        "direct_cal_mean_cr": d_cr,
                        "direct_cal_worst_lo": d_lo,
                        "auto_selected_mode": "S2_Direct_Cal" if auto_direct else "S2_Verify_Cal",
                        "auto_t0": auto_t0,
                        "auto_t1": auto_t1,
                    }
                )

                # Strictly out-of-sample evaluation across ALL selectivities & both held-out seeds
                for sel in all_rates:
                    for sd in (20261222, 20261223):
                        ms_list = [
                            tuple(s.split("|"))
                            for s in eval_df[
                                (eval_df["seed"] == sd) & (np.isclose(eval_df["target_selectivity"], sel))
                            ]["member_ids"]
                        ]
                        common_meta = {
                            "task": task,
                            "op": op,
                            "tier": tier,
                            "k": k,
                            "selectivity": float(sel),
                            "seed": sd,
                        }
                        # S1 reference on the exact same held-out slice
                        r_s1 = eval_s1_group_list(
                            member_lists=ms_list,
                            s0_map=s0_by_t[tier],
                            s1_map=s1_by_tk[(tier, k)],
                            y_map=y_map,
                            cl_map=cl_map,
                            op=op,
                            rate=rate,
                            s0_ab=s0_ab,
                            n_boot=400,
                            boot_seed=sd,
                        )
                        eval_rows.append(common_meta | {"arm": "S1_Fixed"} | r_s1)

                        arm_specs = [
                            ("S2_Verify_Fixed", 0.90, 0.95, False, None),
                            ("S2_Direct_Fixed", 0.90, 0.95, True, w_ab),
                            ("S2_Verify_Cal", v_t0, v_t1, False, None),
                            ("S2_Direct_Cal", d_t0, d_t1, True, w_ab),
                        ]
                        arm_res_map: dict[str, dict[str, Any]] = {}
                        for arm_name, t0, t1, is_dir, wab in arm_specs:
                            res = eval_s2_group_list(
                                member_lists=ms_list,
                                s0_map=s0_by_t[tier],
                                s2_map=s2_by_tk[(tier, k)],
                                y_map=y_map,
                                cl_map=cl_map,
                                op=op,
                                rate=rate,
                                s0_ab=s0_ab,
                                theta0=t0,
                                theta1=t1,
                                direct=is_dir,
                                witness_ab=wab,
                                n_boot=400,
                                boot_seed=sd,
                            )
                            arm_res_map[arm_name] = res
                            eval_rows.append(common_meta | {"arm": arm_name} | res)

                        auto_arm = "S2_Direct_Cal" if auto_direct else "S2_Verify_Cal"
                        eval_rows.append(common_meta | {"arm": "S2_Auto_Cal"} | arm_res_map[auto_arm])

    df_cal = pd.DataFrame(cal_summary_rows)
    df_ev = pd.DataFrame(eval_rows)

    # Aggregate across the 2 held-out seeds per (task, tier, k, selectivity, arm)
    df_agg = (
        df_ev.groupby(["task", "op", "tier", "k", "selectivity", "arm"], as_index=False)
        .agg(
            n_items_mean=("n_items", "mean"),
            cr=("cr", "mean"),
            grp_share=("grp_share", "mean"),
            sv_s0_share=("sv_s0_share", "mean"),
            full_s0_share=("full_s0_share", "mean"),
            du=("du", "mean"),
            ci_lo=("ci_lo", "mean"),
            ci_lo_min=("ci_lo", "min"),
            pass_rate=("passed", "mean"),
            s0_recall=("s0_recall", "mean"),
            recall=("recall", "mean"),
            precision=("precision", "mean"),
            sv_rate=("sv_rate", "mean"),
            sv_true_pos_rate=("sv_true_pos_rate", "mean"),
            sv_direct_fp_rate=("sv_direct_fp_rate", "mean"),
            fallback_item_rate=("fallback_item_rate", "mean"),
        )
    )
    return df_cal, df_ev, df_agg


def run_natural_oos_experiment(e16_rates: dict[str, float]) -> pd.DataFrame:
    """Experiment B: Strict 50/50 entity/group-disjoint out-of-sample S2 replay on all 8 natural tasks."""
    snap = Snapshot(NATURAL_SNAPSHOT)
    snap.verify()
    rows: list[dict[str, Any]] = []

    for task in EXT8_TASKS:
        op = "join" if task in ("biodex_reaction", "esci_exact") else "filter"
        tm = load_manifest(E16_DIR, E17_DIR, task, "test")
        y_map = {str(r["candidate_id"]): int(r["label"]) for r in tm}
        cl_map = {str(r["candidate_id"]): str(r["group_id"]) for r in tm}

        s0_by_t: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in ALL_TIERS}
        s1_by_tk: dict[tuple[str, int], dict[tuple[str, ...], dict[str, Any]]] = {}
        s2_by_tk: dict[tuple[str, int], dict[tuple[str, ...], dict[str, Any]]] = {}
        groups_by_k: dict[int, list[tuple[str, tuple[str, ...]]]] = {4: [], 8: []}
        seen_k: dict[int, set[tuple[str, ...]]] = {4: set(), 8: set()}

        for r in snap.rows(task):
            if r["split"] != "test":
                continue
            if r["structure"] == "S0":
                s0_by_t[r["tier"]][r["candidate_id"]] = r
            elif r["structure"] == "S1":
                ms = tuple(r["member_item_ids"])
                s1_by_tk.setdefault((r["tier"], int(r["requested_k"])), {})[ms] = r
            elif r["structure"] == "S2":
                k_val = int(r["requested_k"])
                ms = tuple(r["member_item_ids"])
                s2_by_tk.setdefault((r["tier"], k_val), {})[ms] = r
                if r["tier"] == "tdec_4b" and ms not in seen_k[k_val]:
                    seen_k[k_val].add(ms)
                    groups_by_k[k_val].append((str(r["group_key"]), ms))

        s0_platt = {t: frozen_s0(E16_DIR, E17_DIR, task, t)[3:] for t in ALL_TIERS}

        for k in (4, 8):
            cal_ms: list[tuple[str, ...]] = []
            eval_ms: list[tuple[str, ...]] = []
            for gk, ms in groups_by_k[k]:
                split_key = cl_map[ms[0]] if op == "join" else gk
                if _fold_bit(split_key) == 0:
                    cal_ms.append(ms)
                else:
                    eval_ms.append(ms)
            cal_cids = {m for ms in cal_ms for m in ms}
            eval_cids = {m for ms in eval_ms for m in ms}
            assert not (cal_cids & eval_cids), f"Natural split leak in {task} k={k}"

            for tier in ALL_TIERS:
                rate = float(e16_rates[tier])
                s0_ab = s0_platt[tier]
                w_ab, cal_n_w, cal_hit = fit_s2_witness_platt(cal_ms, s2_by_tk[(tier, k)], y_map)
                v_t0, v_t1, v_cr, _, v_safe = select_prevalence_agnostic_thresholds(
                    cal_slices={0.0: cal_ms},
                    s0_map=s0_by_t[tier],
                    s2_map=s2_by_tk[(tier, k)],
                    y_map=y_map,
                    cl_map=cl_map,
                    op=op,
                    rate=rate,
                    s0_ab=s0_ab,
                    direct=False,
                    witness_ab=None,
                )
                d_t0, d_t1, d_cr, _, d_safe = select_prevalence_agnostic_thresholds(
                    cal_slices={0.0: cal_ms},
                    s0_map=s0_by_t[tier],
                    s2_map=s2_by_tk[(tier, k)],
                    y_map=y_map,
                    cl_map=cl_map,
                    op=op,
                    rate=rate,
                    s0_ab=s0_ab,
                    direct=True,
                    witness_ab=w_ab,
                )
                auto_direct = bool(d_safe and (not v_safe or d_cr < v_cr - 1e-6))

                r_s1 = eval_s1_group_list(
                    member_lists=eval_ms,
                    s0_map=s0_by_t[tier],
                    s1_map=s1_by_tk[(tier, k)],
                    y_map=y_map,
                    cl_map=cl_map,
                    op=op,
                    rate=rate,
                    s0_ab=s0_ab,
                    n_boot=500,
                )
                base_meta = {
                    "task": task,
                    "op": op,
                    "tier": tier,
                    "k": k,
                    "cal_witness_groups": cal_n_w,
                    "cal_witness_true_rate": cal_hit,
                    "auto_selected_mode": "S2_Direct_Cal" if auto_direct else "S2_Verify_Cal",
                }
                rows.append(base_meta | {"arm": "S1_Fixed"} | r_s1)

                arm_res: dict[str, dict[str, Any]] = {}
                for arm_name, t0, t1, is_dir, wab in (
                    ("S2_Verify_Fixed", 0.90, 0.95, False, None),
                    ("S2_Direct_Fixed", 0.90, 0.95, True, w_ab),
                    ("S2_Verify_Cal", v_t0, v_t1, False, None),
                    ("S2_Direct_Cal", d_t0, d_t1, True, w_ab),
                ):
                    res = eval_s2_group_list(
                        member_lists=eval_ms,
                        s0_map=s0_by_t[tier],
                        s2_map=s2_by_tk[(tier, k)],
                        y_map=y_map,
                        cl_map=cl_map,
                        op=op,
                        rate=rate,
                        s0_ab=s0_ab,
                        theta0=t0,
                        theta1=t1,
                        direct=is_dir,
                        witness_ab=wab,
                        n_boot=500,
                    )
                    arm_res[arm_name] = res
                    rows.append(base_meta | {"arm": arm_name} | res)
                rows.append(
                    base_meta
                    | {"arm": "S2_Auto_Cal"}
                    | arm_res["S2_Direct_Cal" if auto_direct else "S2_Verify_Cal"]
                )
    return pd.DataFrame(rows)


def _plot_factorial_curves(df_agg: pd.DataFrame, dest: Path) -> None:
    _configure_matplotlib()
    tasks = ["biodex_reaction", "esci_exact", "movie_negative", "fever_supports"]
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=180)
    fig.subplots_adjust(hspace=0.36, wspace=0.26, top=0.87, bottom=0.14)

    arm_styles = [
        ("S1_Fixed", "#0f766e", "-", "o", "S1 存在性 (0.5)"),
        ("S2_Verify_Fixed", "#94a3b8", "--", "s", "S2 原版复核 (0.90/0.95)"),
        ("S2_Direct_Fixed", "#d97706", ":", "^", "S2 仅去复核 (0.90/0.95)"),
        ("S2_Verify_Cal", "#2563eb", "-.", "D", "S2 仅校准门限+复核"),
        ("S2_Direct_Cal", "#dc2626", "-", "v", "S2 去复核+校准门限"),
    ]
    for ax, task in zip(axes.flat, tasks, strict=True):
        # Show 9B k=8 (strongest S2 regime)
        sub = df_agg[(df_agg["task"] == task) & (df_agg["tier"] == "tdec_9b") & (df_agg["k"] == 8)]
        sels = sorted(sub["selectivity"].unique())
        xpos = np.arange(len(sels))
        for arm, col, ls, mk, lbl in arm_styles:
            s = sub[sub["arm"] == arm].sort_values("selectivity")
            ys = s["cr"].to_numpy()
            ax.plot(xpos, ys, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=1.8, label=lbl)
            # Mark out-of-sample utility violation (ci_lo_min < -0.01) with hollow X marker
            bad = s["ci_lo_min"].to_numpy() < -0.01
            if bad.any():
                ax.scatter(xpos[bad], ys[bad], marker="x", s=46, color="#7f1d1d", zorder=6)
        ax.axhline(1.0, color="#334155", linestyle="--", linewidth=1.1)
        ax.axvspan(-0.4, min(5.4, len(sels) - 0.6), color="#f1f5f9", alpha=0.55, zorder=0)
        ax.set_title(f"{TASK_LABELS[task]} (9B, k=8 样本外)", fontsize=11.2, fontweight="bold", pad=8)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{r * 100:g}%" for r in sels], fontsize=8.5)
        ax.set_xlabel("测试目标阳性率（× 标示样本外 ΔU 下界 < −0.01 违约）", fontsize=8.8)
        ax.set_ylabel("样本外稳态成本比 (相对 S0)", fontsize=9.2)
        ax.set_ylim(0, max(1.75, float(sub["cr"].max()) + 0.12))
        ax.grid(axis="y", alpha=0.5)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(
        "§2.3 补充重放：S2 2×2 因子分解（去单见证 S0 复核 × 跨选择率离线校准门限，零重叠样本外验证）",
        fontsize=12.4,
        fontweight="bold",
        y=0.95,
    )
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def _plot_auto_heatmap(df_agg: pd.DataFrame, dest: Path) -> None:
    _configure_matplotlib()
    tasks = ["biodex_reaction", "esci_exact", "movie_negative", "fever_supports"]
    row_keys = [(t, k) for t in ALL_TIERS for k in (4, 8)]
    row_labels = [f"{TIER_LABELS[t]} k={k}" for t, k in row_keys]
    code_map = {"S0": 0, "S1": 1, "S2_Auto": 2}
    cmap = ListedColormap(["#e2e8f0", "#0f766e", "#ea580c"])

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.2), dpi=180)
    fig.subplots_adjust(hspace=0.35, wspace=0.22, top=0.87, bottom=0.12)

    for ax, task in zip(axes.flat, tasks, strict=True):
        sub = df_agg[df_agg["task"] == task]
        sels = sorted(sub["selectivity"].unique())
        mat = np.zeros((len(row_keys), len(sels)), dtype=int)
        txt = [["" for _ in sels] for _ in row_keys]
        for r_i, (tier, k_val) in enumerate(row_keys):
            for c_i, sel in enumerate(sels):
                g = sub[(sub["tier"] == tier) & (sub["k"] == k_val) & (sub["selectivity"] == sel)]
                s1 = g[g["arm"] == "S1_Fixed"].iloc[0]
                s2a = g[g["arm"] == "S2_Auto_Cal"].iloc[0]
                cands = [(1.0, "S0")]
                if s1["pass_rate"] >= 0.99 and s1["cr"] < 1.0 - 1e-9 and s1["ci_lo_min"] >= -0.01:
                    cands.append((float(s1["cr"]), "S1"))
                if s2a["pass_rate"] >= 0.99 and s2a["cr"] < 1.0 - 1e-9 and s2a["ci_lo_min"] >= -0.01:
                    cands.append((float(s2a["cr"]), "S2_Auto"))
                best_cr, w = min(cands)
                mat[r_i, c_i] = code_map[w]
                lbl_w = "S2*" if w == "S2_Auto" else w
                txt[r_i][c_i] = f"{lbl_w}\n{best_cr:.2f}" if w != "S0" else "S0"

        ax.imshow(mat, cmap=cmap, vmin=0, vmax=2, aspect="auto")
        for r_i in range(len(row_keys)):
            for c_i in range(len(sels)):
                fg = "white" if mat[r_i, c_i] > 0 else "#475569"
                ax.text(c_i, r_i, txt[r_i][c_i], ha="center", va="center", fontsize=6.8, color=fg, fontweight="bold")
        ax.set_title(TASK_LABELS[task], fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks(np.arange(len(sels)))
        ax.set_xticklabels([f"{r * 100:g}%" for r in sels], fontsize=8.5)
        ax.set_yticks(np.arange(len(row_keys)))
        ax.set_yticklabels(row_labels, fontsize=8.5)
        ax.set_xlabel("测试目标阳性率（严格零重叠样本外，双验证种子均过线）", fontsize=8.8)

    handles = [
        Patch(facecolor="#e2e8f0", edgecolor="#94a3b8", label="S0 最优"),
        Patch(facecolor="#0f766e", label="S1 存在性最优"),
        Patch(facecolor="#ea580c", label="S2* 离线校准直出/复核自适应最优"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9.8, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(
        "§2.3 补充重放：引入跨选择率离线校准 S2* 后的样本外最优结构热力图（对比原版 S2 仅 3 格胜出）",
        fontsize=12.4,
        fontweight="bold",
        y=0.95,
    )
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def run_all(out_dir: Path = DEFAULT_OUT, fig_dest: Path = DEFAULT_FIG_DEST) -> dict[str, Any]:
    e16_rates = read_rates(E16_DIR / "cost_ledger.jsonl", "task_segment")
    df_cal, df_ev, df_agg = run_sweep_experiment(e16_rates)
    df_nat = run_natural_oos_experiment(e16_rates)

    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dest.mkdir(parents=True, exist_ok=True)
    df_cal.to_csv(out_dir / "s2_cal_params.csv", index=False)
    df_ev.to_csv(out_dir / "s2_sweep_oos_per_seed.csv", index=False)
    df_agg.to_csv(out_dir / "s2_sweep_oos_summary.csv", index=False)
    df_nat.to_csv(out_dir / "s2_natural_oos_summary.csv", index=False)

    _plot_factorial_curves(df_agg, fig_dest / "s23-s2-direct-factorial.png")
    _plot_auto_heatmap(df_agg, fig_dest / "s23-s2-direct-heatmap.png")

    # Compute strict out-of-sample winner counts (S0 vs S1 vs S2_Auto_Cal) across 312 grid cells
    win_counts = {"S0": 0, "S1": 0, "S2_Auto_Cal": 0}
    arm_pass_counts: dict[str, int] = {}
    arm_viol_counts: dict[str, int] = {}
    for arm in ("S1_Fixed", "S2_Verify_Fixed", "S2_Direct_Fixed", "S2_Verify_Cal", "S2_Direct_Cal", "S2_Auto_Cal"):
        sub_a = df_agg[df_agg["arm"] == arm]
        arm_pass_counts[arm] = int(((sub_a["pass_rate"] >= 0.99) & (sub_a["cr"] < 1.0 - 1e-9) & (sub_a["ci_lo_min"] >= -0.01)).sum())
        arm_viol_counts[arm] = int((sub_a["ci_lo_min"] < -0.01).sum())

    for _, g in df_agg.groupby(["task", "tier", "k", "selectivity"]):
        s1 = g[g["arm"] == "S1_Fixed"].iloc[0]
        s2a = g[g["arm"] == "S2_Auto_Cal"].iloc[0]
        cands = [(1.0, "S0")]
        if s1["pass_rate"] >= 0.99 and s1["cr"] < 1.0 - 1e-9 and s1["ci_lo_min"] >= -0.01:
            cands.append((float(s1["cr"]), "S1"))
        if s2a["pass_rate"] >= 0.99 and s2a["cr"] < 1.0 - 1e-9 and s2a["ci_lo_min"] >= -0.01:
            cands.append((float(s2a["cr"]), "S2_Auto_Cal"))
        win_counts[min(cands)[1]] += 1

    nat_pass = (
        df_nat.groupby("arm")
        .agg(passed=("passed", "sum"), violated=("ci_lo", lambda s: int((s < -0.01).sum())), mean_cr=("cr", "mean"))
        .to_dict(orient="index")
    )

    manifest_out = {
        "experiment": "main2_s2_direct_admit_offline_calibration",
        "zero_overlap_verified": True,
        "prevalence_agnostic_threshold_selection": True,
        "sweep_grid_cells": 312,
        "sweep_winner_counts_with_s2_auto": win_counts,
        "sweep_arm_strict_pass_counts_of_312": arm_pass_counts,
        "sweep_arm_oos_utility_violation_counts_of_312": arm_viol_counts,
        "natural_64cells_arm_summary": nat_pass,
        "digests": {
            str(out_dir / fn): _sha256(out_dir / fn)
            for fn in (
                "s2_cal_params.csv",
                "s2_sweep_oos_per_seed.csv",
                "s2_sweep_oos_summary.csv",
                "s2_natural_oos_summary.csv",
            )
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest_out, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest_out, indent=2, ensure_ascii=False))
    return manifest_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline-calibrated direct-admit S2 supplementary replay.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--fig-dest", type=Path, default=DEFAULT_FIG_DEST)
    args = ap.parse_args()
    run_all(args.out, args.fig_dest)


if __name__ == "__main__":
    main()
