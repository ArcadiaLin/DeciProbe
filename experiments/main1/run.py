"""Main1: Cost-utility accounting, pointwise noul baseline, and fallback risk profiles."""

from __future__ import annotations

import argparse
import gzip
import json
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from scipy.special import expit, logit
from scipy.stats import rankdata

from eval.calibration import fit_platt
from eval.loaders import frozen_s0, load_e16_e17_bundle, manifest, records
from eval.metrics import OBJECTIVES, evaluate
from eval.stats import Interval, bh_with_ci, paired_cluster_bootstrap, paired_dyadic_bootstrap
from experiments.main2.analyze import admit as admit_main2
from experiments.main2.analyze import history as e17_s2_history
from experiments.main2.analyze import stats as stats_main2
from experiments.main2.run import paths as main2_paths
from system.contracts import QueryContract
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.loaders.e16_e17 import read_rates
from system.layer2.structures import StrictOrderConvolution
from system.layer3.policies import StaticS0, StaticScore
from system.runner import audit_trace, run

HERE = Path(__file__).parent
SEALED_PATTERNS = ("sealed_fresh_holdout", "frozen_splits.json", "old_V")


def guard_sealed_paths(*paths: Path) -> None:
    for p in paths:
        s = str(p)
        if any(tok in s for tok in SEALED_PATTERNS):
            raise ValueError(f"forbidden sealed confirmation path: {p}")


def apply_platt(probs: np.ndarray, a: float, b: float) -> np.ndarray:
    x = logit(np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6))
    return expit(a * x + b)


def roc_auc_score(y: np.ndarray, scores: np.ndarray) -> float:
    yt = np.asarray(y, dtype=int)
    pos = yt == 1
    n_pos = int(pos.sum())
    n_neg = len(yt) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(np.asarray(scores, dtype=float), method="average")
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    p = np.asarray(probs, dtype=float)
    target = np.asarray(y, dtype=float)
    if len(p) == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / len(p)) * abs(float(p[mask].mean()) - float(target[mask].mean()))
    return float(ece)


def bayes_threshold(weights: tuple[float, float, float]) -> float:
    r_tp, l_fp, l_fn = weights
    return float(l_fp / (r_tp + l_fn + l_fp))


def item_risk(probs: np.ndarray, weights: tuple[float, float, float]) -> np.ndarray:
    """Single-item perfect-information upper bound r(p) = min(A * p, F * (1 - p))."""
    r_tp, l_fp, l_fn = weights
    a = r_tp + l_fn
    f = l_fp
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    return np.minimum(a * p, f * (1.0 - p))


def item_utility_contrib(pred: np.ndarray, y: np.ndarray, weights: tuple[float, float, float]) -> np.ndarray:
    """Per-item realized utility contribution: +R_TP (TP), -L_FP (FP), -L_FN (FN), 0 (TN)."""
    r_tp, l_fp, l_fn = weights
    pr = np.asarray(pred, dtype=bool)
    yt = np.asarray(y, dtype=int)
    out = np.zeros(len(yt), dtype=float)
    out[pr & (yt == 1)] = r_tp
    out[pr & (yt == 0)] = -l_fp
    out[(~pr) & (yt == 1)] = -l_fn
    return out


def utility_transition_decomposition(
    pred_old: np.ndarray,
    pred_new: np.ndarray,
    y: np.ndarray,
    weights: tuple[float, float, float],
) -> dict[str, float | int]:
    """Exact utility transition decomposition satisfying gained + lost == total_du.

    Under weights (R_TP, L_FP, L_FN) with A = R_TP + L_FN and F = L_FP:
      FN -> TP : +A
      FP -> TN : +F
      TP -> FN : -A
      TN -> FP : -F
    """
    r_tp, l_fp, l_fn = weights
    a = float(r_tp + l_fn)
    f = float(l_fp)
    po = np.asarray(pred_old, dtype=bool)
    pn = np.asarray(pred_new, dtype=bool)
    yt = np.asarray(y, dtype=int)

    fn_to_tp = int(((~po) & pn & (yt == 1)).sum())
    fp_to_tn = int((po & (~pn) & (yt == 0)).sum())
    tp_to_fn = int((po & (~pn) & (yt == 1)).sum())
    tn_to_fp = int(((~po) & pn & (yt == 0)).sum())

    err_o = po != (yt == 1)
    err_n = pn != (yt == 1)
    both_wrong = int((err_o & err_n).sum())
    both_right = int(((~err_o) & (~err_n)).sum())

    utility_gained = a * fn_to_tp + f * fp_to_tn
    utility_lost = -(a * tp_to_fn + f * tn_to_fp)
    total_du = utility_gained + utility_lost

    # Verify exact conservation against per-item utility vectors.
    vec_du = float((item_utility_contrib(pn, yt, weights) - item_utility_contrib(po, yt, weights)).sum())
    if not np.isclose(total_du, vec_du, atol=1e-9):
        raise AssertionError(f"utility conservation violated: {total_du} != {vec_du}")

    return {
        "fn_to_tp": fn_to_tp,
        "fp_to_tn": fp_to_tn,
        "tp_to_fn": tp_to_fn,
        "tn_to_fp": tn_to_fp,
        "corrected_items": fn_to_tp + fp_to_tn,
        "introduced_items": tp_to_fn + tn_to_fp,
        "both_wrong_items": both_wrong,
        "both_right_items": both_right,
        "utility_gained": utility_gained,
        "utility_lost": utility_lost,
        "total_du": total_du,
    }


def admit_probs(probs: np.ndarray, weights: tuple[float, float, float]) -> np.ndarray:
    r_tp, l_fp, l_fn = weights
    p = np.asarray(probs, dtype=float)
    return (r_tp + l_fn) * p - l_fp * (1.0 - p) >= -1e-15


def align_gold_frames(g14: pd.DataFrame, g16: pd.DataFrame) -> pd.DataFrame:
    """Join E14 LLM table with E16 DM manifest strictly by (left_doc_id, right_doc_id)."""
    required = {"candidate_id", "split", "left_doc_id", "right_doc_id", "label"}
    if not required <= set(g14.columns) or not required <= set(g16.columns):
        raise ValueError("missing alignment columns")
    extra_16 = ["candidate_id", "split", "left_doc_id", "right_doc_id", "label"]
    if "group_id" in g16.columns and "group_id" not in g14.columns:
        extra_16.append("group_id")
    merged = g14.merge(
        g16[extra_16],
        on=["left_doc_id", "right_doc_id"],
        suffixes=("_14", "_16"),
        validate="one_to_one",
    )
    if len(merged) != len(g14):
        raise ValueError(f"incomplete pair alignment: {len(merged)} != {len(g14)}")
    if not (merged["split_14"] == merged["split_16"]).all():
        raise ValueError("split mismatch between E14 and E16")
    y14 = merged["label_14"].fillna(-9).to_numpy()
    y16 = merged["label_16"].fillna(-9).to_numpy()
    if not np.array_equal(y14, y16):
        raise ValueError("label mismatch between E14 and E16")
    return merged


def evaluate_two_stage_escalation(
    p_low: np.ndarray,
    c_low: np.ndarray,
    p_high: np.ndarray,
    c_high: np.ndarray,
    y: np.ndarray,
    weights: tuple[float, float, float],
    escalate_mask: np.ndarray,
) -> dict[str, float | int | bool]:
    """Two-stage cumulative ledger: C(F) = C_L + sum_{i in F} c_{H,i} = C_L + alpha_cost * C_H.

    Pure-cost break-even (C(F) < C_H) holds iff alpha_cost < 1 - C_L / C_H, where
    alpha_cost = (sum_{i in F} c_{H,i}) / C_H is the cost-weighted escalation fraction.
    When items have heterogeneous lengths and ranking prioritizes high risk / c_{H,i},
    alpha_cost <= alpha_items, so item-count fraction alpha_items can exceed 1 - C_L / C_H
    while actual cost still beats direct high-tier execution.
    """
    esc = np.asarray(escalate_mask, dtype=bool)
    c_l = np.asarray(c_low, dtype=float)
    c_h = np.asarray(c_high, dtype=float)
    if not (len(p_low) == len(c_l) == len(p_high) == len(c_h) == len(esc)):
        raise ValueError("mismatched escalation arrays")
    pred_low = admit_probs(p_low, weights)
    pred_high = admit_probs(p_high, weights)
    pred_final = np.where(esc, pred_high, pred_low)

    total_low_cost = float(c_l.sum())
    total_high_cost = float(c_h.sum())
    incremental_high_cost = float(c_h[esc].sum())
    total_cost = total_low_cost + incremental_high_cost
    alpha_items = float(esc.mean()) if len(esc) else 0.0
    alpha_cost = float(incremental_high_cost / total_high_cost) if total_high_cost > 0 else 0.0
    break_even_alpha_cost = (
        float((total_high_cost - total_low_cost) / total_high_cost) if total_high_cost > 0 else 0.0
    )
    cost_exceeds_high = bool(total_cost > total_high_cost + 1e-12)
    # Exact mathematical equivalence check (up to floating-point tolerance).
    assert cost_exceeds_high == bool(alpha_cost > break_even_alpha_cost + 1e-12)

    known = np.asarray(y, dtype=int) >= 0
    yk = np.asarray(y, dtype=int)[known]
    u_low_vec = item_utility_contrib(pred_low[known], yk, weights)
    u_high_vec = item_utility_contrib(pred_high[known], yk, weights)
    u_final_vec = item_utility_contrib(pred_final[known], yk, weights)

    trans = utility_transition_decomposition(pred_low[known], pred_final[known], yk, weights)
    err_low = pred_low[known] != (yk == 1)
    err_high = pred_high[known] != (yk == 1)
    esc_k = esc[known]
    both_wrong_in_band = int((esc_k & err_low & err_high).sum())
    missed_outside_band = int(((~esc_k) & err_low & (~err_high)).sum())

    tp = int((pred_final[known] & (yk == 1)).sum())
    fp = int((pred_final[known] & (yk == 0)).sum())
    fn = int(((~pred_final[known]) & (yk == 1)).sum())
    n_known = max(len(yk), 1)
    return {
        "alpha": alpha_items,
        "alpha_items": alpha_items,
        "alpha_cost": alpha_cost,
        "sunk_low_cost": total_low_cost,
        "incremental_high_cost": incremental_high_cost,
        "total_cost": total_cost,
        "direct_high_cost": total_high_cost,
        "cost_ratio_vs_high": total_cost / total_high_cost if total_high_cost > 0 else 1.0,
        "cost_exceeds_high": cost_exceeds_high,
        "cost_break_even_alpha": break_even_alpha_cost,
        "u_low_per_item": float(u_low_vec.sum() / n_known),
        "u_high_per_item": float(u_high_vec.sum() / n_known),
        "u_final_per_item": float(u_final_vec.sum() / n_known),
        "du_vs_low": float((u_final_vec - u_low_vec).sum() / n_known),
        "du_vs_high": float((u_final_vec - u_high_vec).sum() / n_known),
        "total_du_vs_low": float(trans["total_du"]),
        "total_full_du_high_minus_low": float((u_high_vec - u_low_vec).sum()),
        "utility_gained_in_band": float(trans["utility_gained"]),
        "utility_lost_in_band": float(trans["utility_lost"]),
        "fn_to_tp_in_band": int(trans["fn_to_tp"]),
        "fp_to_tn_in_band": int(trans["fp_to_tn"]),
        "tp_to_fn_in_band": int(trans["tp_to_fn"]),
        "tn_to_fp_in_band": int(trans["tn_to_fp"]),
        "corrected_in_band": int(trans["corrected_items"]),
        "introduced_in_band": int(trans["introduced_items"]),
        "both_wrong_in_band": both_wrong_in_band,
        "missed_outside_band": missed_outside_band,
        "net_items_in_band": int(trans["corrected_items"] - trans["introduced_items"]),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def summarize_captured_utility(curves_sub: pd.DataFrame) -> pd.DataFrame:
    """Aggregate utility recovery without averaging unstable per-task ratios.

    Reports:
      - equal_task_gain_share: mean_t(du_vs_low) / mean_t(u_high - u_low)
      - total_item_gain_share: sum_t(total_du_vs_low) / sum_t(total_full_du_high_minus_low)
      - tasks_high_not_better: count of tasks where u_high_per_item <= u_low_per_item
    """
    rows = []
    for (pair, req_alpha), g in curves_sub.groupby(["pair", "requested_alpha"], sort=True):
        mean_du = float(g["du_vs_low"].mean())
        mean_full = float((g["u_high_per_item"] - g["u_low_per_item"]).mean())
        sum_du = float(g["total_du_vs_low"].sum())
        sum_full = float(g["total_full_du_high_minus_low"].sum())
        inc_cs = float(g["incremental_high_cost"].sum())
        rows.append(
            {
                "pair": pair,
                "requested_alpha": float(req_alpha),
                "n_tasks": len(g),
                "tasks_high_not_better": int((g["u_high_per_item"] <= g["u_low_per_item"] + 1e-15).sum()),
                "mean_alpha_items": float(g["alpha_items"].mean()),
                "mean_alpha_cost": float(g["alpha_cost"].mean()),
                "mean_cost_break_even_alpha": float(g["cost_break_even_alpha"].mean()),
                "mean_cost_ratio_vs_high": float(g["cost_ratio_vs_high"].mean()),
                "mean_u_low": float(g["u_low_per_item"].mean()),
                "mean_u_final": float(g["u_final_per_item"].mean()),
                "mean_u_high": float(g["u_high_per_item"].mean()),
                "mean_du_vs_low": mean_du,
                "mean_full_du": mean_full,
                "equal_task_gain_share": mean_du / mean_full if abs(mean_full) > 1e-12 else float("nan"),
                "total_du_vs_low": sum_du,
                "total_full_du": sum_full,
                "total_item_gain_share": sum_du / sum_full if abs(sum_full) > 1e-12 else float("nan"),
                "utility_gained_sum": float(g["utility_gained_in_band"].sum()),
                "utility_lost_sum": float(g["utility_lost_in_band"].sum()),
                "incremental_high_cost_sum": inc_cs,
                "du_per_escalation_cs": sum_du / inc_cs if inc_cs > 1e-12 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def rank_escalation_mask(
    p_low: np.ndarray,
    c_high: np.ndarray,
    weights: tuple[float, float, float],
    alpha: float,
) -> np.ndarray:
    """Rank purely by observable single-item Bayes risk per incremental card-second."""
    n = len(p_low)
    if alpha <= 0.0 or n == 0:
        return np.zeros(n, dtype=bool)
    if alpha >= 1.0:
        return np.ones(n, dtype=bool)
    score = item_risk(p_low, weights) / np.maximum(np.asarray(c_high, dtype=float), 1e-12)
    k = round(alpha * n)
    if k <= 0:
        return np.zeros(n, dtype=bool)
    if k >= n:
        return np.ones(n, dtype=bool)
    order = np.lexsort((np.arange(n), -score))
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask


def paired_interval(
    task: str,
    self_join_tasks: set[str],
    ids: list[str],
    clusters: dict[str, str],
    pairs: dict[str, tuple[str, str]] | None,
    a: np.ndarray,
    b: np.ndarray,
    boot_cfg: dict[str, int],
) -> Interval:
    if task in self_join_tasks and pairs is not None:
        left, right = zip(*(pairs[cid] for cid in ids), strict=True)
        return paired_dyadic_bootstrap(left, right, a, b, **boot_cfg)
    return paired_cluster_bootstrap([clusters[cid] for cid in ids], a, b, **boot_cfg)


def compute_gold_comparison(
    cfg: dict, e16: Path, e14: Path, rates: dict[str, float]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare 5 unified-D2 DM tiers and 3 Qwen4 modes on the 6 natural-gold tasks.

    Full cost accounting invariant: ALL test candidates (including the 175 unlabeled
    RotoWire items; n_test_total = 20,046) are charged in prompt_tokens / card_ms_per_item /
    total_card_sec. Only label-dependent quality metrics (AUC, ECE, Acc, Utility) restrict
    to labeled test candidates (n_test_known = 19,871).
    """
    p14 = pd.read_parquet(e14 / "predictions_merged.parquet")
    e14_cost = json.loads((e14 / "cost_summary.json").read_text())
    e14_task_meta = {(r["tier"], r["task_id"]): r for r in e14_cost["by_tier_task"]}

    rows = []
    contrasts = []
    boot_cfg = cfg["bootstrap"]

    for task in cfg["gold_tasks"]:
        g14 = p14[p14["task_id"] == task].copy()
        g16 = pd.read_parquet(
            e16 / "sample_manifest/items" / f"{task}.parquet",
            columns=["candidate_id", "split", "group_id", "left_doc_id", "right_doc_id", "label"],
        )
        m = align_gold_frames(g14, g16)
        cal_m = m[(m["split_14"] == "cal") & m["label_14"].notna()].reset_index(drop=True)
        test_all = m[m["split_14"] == "test"].reset_index(drop=True)
        known_mask = test_all["label_14"].notna().to_numpy()
        test_known = test_all[known_mask].reset_index(drop=True)

        y_cal = cal_m["label_14"].astype(int).to_numpy()
        y_test = test_known["label_14"].astype(int).to_numpy()
        clusters_test = test_known["group_id"].astype(str).tolist()
        n_test_total = len(test_all)
        n_test_known = len(test_known)
        needed_16 = set(m["candidate_id_16"])

        per_tier_u_bal: dict[str, np.ndarray] = {}
        for tier in cfg["extended_dm_tiers"]:
            recs = {
                r["candidate_id"]: r
                for r in records(e16 / "predictions" / tier / f"{task}.jsonl")
                if r["candidate_id"] in needed_16
            }
            p_cal = np.array([recs[c]["prob_true"] for c in cal_m["candidate_id_16"]], dtype=float)
            p_raw_all = np.array([recs[c]["prob_true"] for c in test_all["candidate_id_16"]], dtype=float)
            toks_all = np.array(
                [recs[c]["prompt_tokens"] for c in test_all["candidate_id_16"]], dtype=float
            )
            a, b = fit_platt(list(zip(p_cal, y_cal, strict=True)))
            p_cal_all = apply_platt(p_raw_all, a, b)

            # Full-candidate billing across all n_test_total items (cached_tokens == 0).
            total_cs = float(toks_all.sum() * rates[tier] / 1e6)
            card_ms = float(total_cs * 1000.0 / n_test_total)
            p_raw_k = p_raw_all[known_mask]
            p_cal_k = p_cal_all[known_mask]
            auc = float(roc_auc_score(y_test, p_raw_k))

            for mode, p_use in (("raw", p_raw_k), ("calibrated", p_cal_k)):
                ece = expected_calibration_error(p_use, y_test)
                acc = float(((p_use >= 0.5) == (y_test == 1)).mean())
                rec = {
                    "task": task,
                    "family": "dm",
                    "tier": tier,
                    "mode": mode,
                    "cost_protocol": "e16_task_segment_rate_x_all_test_tokens_nocache",
                    "cache_hit_rate": 0.0,
                    "n_test_total": n_test_total,
                    "n_test_known": n_test_known,
                    "prevalence": float(y_test.mean()),
                    "mean_prompt_tokens": float(toks_all.mean()),
                    "card_ms_per_item": card_ms,
                    "total_card_sec": total_cs,
                    "auc": auc,
                    "ece": ece,
                    "acc_0p5": acc,
                }
                for oname, w in OBJECTIVES.items():
                    pred = admit_probs(p_use, w)
                    vec = item_utility_contrib(pred, y_test, w)
                    rec[oname] = float(vec.mean())
                    if mode == "calibrated" and oname == "U_bal":
                        per_tier_u_bal[tier] = vec
                rows.append(rec)

        for tier in cfg["llm_tiers"]:
            tmeta = e14_task_meta[(tier, task)]
            card_ms = float(tmeta["gpu_ms_per_op"])
            cache_hit = float(tmeta["cache_hit_rate"])
            toks_all = test_all[f"in_tok_{tier}"].to_numpy(dtype=float)
            total_cs = card_ms * n_test_total / 1000.0
            if tier == "qwen4_off":
                p_cal = cal_m["prob_qwen4_off"].to_numpy(dtype=float)
                p_raw_k = test_known["prob_qwen4_off"].to_numpy(dtype=float)
                a, b = fit_platt(list(zip(p_cal, y_cal, strict=True)))
                p_cal_k = apply_platt(p_raw_k, a, b)
                auc = float(roc_auc_score(y_test, p_raw_k))
                modes = [("raw", p_raw_k), ("calibrated", p_cal_k)]
            else:
                v_k = test_known[f"verdict_{tier}"].to_numpy(dtype=float)
                auc = float("nan")
                modes = [("hard", v_k)]
            for mode, p_use in modes:
                ece = float("nan") if mode == "hard" else expected_calibration_error(p_use, y_test)
                acc = float(((p_use >= 0.5) == (y_test == 1)).mean())
                rec = {
                    "task": task,
                    "family": "llm",
                    "tier": tier,
                    "mode": mode,
                    "cost_protocol": "e14_measured_task_mean_with_radix_cache_tp2",
                    "cache_hit_rate": cache_hit,
                    "n_test_total": n_test_total,
                    "n_test_known": n_test_known,
                    "prevalence": float(y_test.mean()),
                    "mean_prompt_tokens": float(toks_all.mean()),
                    "card_ms_per_item": card_ms,
                    "total_card_sec": total_cs,
                    "auc": auc,
                    "ece": ece,
                    "acc_0p5": acc,
                }
                for oname, w in OBJECTIVES.items():
                    pred = (p_use >= 0.5) if mode == "hard" else admit_probs(p_use, w)
                    vec = item_utility_contrib(pred, y_test, w)
                    rec[oname] = float(vec.mean())
                    if mode in ("calibrated", "hard") and oname == "U_bal":
                        per_tier_u_bal[tier] = vec
                rows.append(rec)

        for lhs, rhs in (
            ("tdec_9b", "qwen4_high"),
            ("tdec_9b", "qwen4_off"),
            ("tdec_4b", "qwen4_off"),
            ("tdec_27b", "tdec_9b"),
            ("tdec_4b", "tdec_2b"),
            ("tdec_2b", "tdec_0p8b"),
        ):
            iv = paired_cluster_bootstrap(
                clusters_test, per_tier_u_bal[lhs], per_tier_u_bal[rhs], **boot_cfg
            )
            contrasts.append(
                {
                    "task": task,
                    "lhs": lhs,
                    "rhs": rhs,
                    "du_bal": iv.difference,
                    "ci_low": iv.low,
                    "ci_high": iv.high,
                    "p_value": iv.p,
                    "clusters": iv.clusters,
                }
            )

    contrasts_df = pd.DataFrame(contrasts)
    contrasts_df["bh_significant"] = bh_with_ci(
        [
            Interval(r.du_bal, r.ci_low, r.ci_high, r.p_value, int(r.clusters))
            for r in contrasts_df.itertuples()
        ]
    )
    return pd.DataFrame(rows), contrasts_df


def classify_task_group(task: str, has_local_cal: bool) -> tuple[str, str]:
    """Disjoint task taxonomy separating external natural-gold from SemCEB E02-reference."""
    if not task.startswith("semceb_"):
        if not has_local_cal:
            raise ValueError(f"external task missing local cal: {task}")
        return "external_in_task", "natural_gold"
    if has_local_cal:
        return "semceb_entity_split", "e02_qwen3_27b_reference"
    return "semceb_transfer", "e02_qwen3_27b_reference"


def load_dev_s0_table(
    cfg: dict, e16: Path, e17: Path, snapshot_dir: Path, rates: dict[str, float]
) -> dict[str, dict]:
    """Load all 19 evaluation tasks across the 4 optimizer DM tiers from development-v1."""
    snap = Snapshot(snapshot_dir)
    tasks_meta = json.loads((e16 / "sample_manifest/tasks.json").read_text())
    tiers = cfg["dm_tiers"]
    self_joins = set(cfg["self_join_tasks"])
    partial_tasks = set(cfg["partial_label_tasks"])

    out: dict[str, dict] = {}
    for tmeta in tasks_meta:
        task = tmeta["id"]
        test_rows = manifest(e16, e17, task, "test")
        if not test_rows:
            continue
        cal_rows = manifest(e16, e17, task, "cal")
        has_local_cal = any(r["label"] is not None for r in cal_rows)
        cal_regime, label_source = classify_task_group(task, has_local_cal)

        cids = [str(r["candidate_id"]) for r in test_rows]
        cid_idx = {cid: i for i, cid in enumerate(cids)}
        y = np.array([-1 if r["label"] is None else int(r["label"]) for r in test_rows], dtype=int)
        clusters = {str(r["candidate_id"]): str(r["group_id"]) for r in test_rows}

        pairs = None
        if task in self_joins:
            pair_rows = pq.read_table(
                e16 / "sample_manifest/items" / f"{task}.parquet",
                columns=["candidate_id", "left_doc_id", "right_doc_id"],
            ).to_pylist()
            wanted = set(cids)
            pairs = {
                str(r["candidate_id"]): (str(r["left_doc_id"]), str(r["right_doc_id"]))
                for r in pair_rows
                if str(r["candidate_id"]) in wanted
            }
            assert pairs.keys() == wanted

        platt_params = {tier: frozen_s0(e16, e17, task, tier)[3:] for tier in tiers}
        p_raw = {tier: np.empty(len(cids), dtype=float) for tier in tiers}
        toks = {tier: np.empty(len(cids), dtype=float) for tier in tiers}
        seen = {tier: 0 for tier in tiers}

        for row in snap.rows(task, tiers):
            if row["structure"] == "S0":
                cid = str(row["candidate_id"])
                if cid in cid_idx:
                    idx = cid_idx[cid]
                    t = row["tier"]
                    p_raw[t][idx] = float(row["prob_true"])
                    toks[t][idx] = float(row["prompt_tokens"])
                    seen[t] += 1
        for tier in tiers:
            if seen[tier] != len(cids):
                raise ValueError(
                    f"incomplete S0 test coverage for {task}/{tier}: {seen[tier]} != {len(cids)}"
                )

        p_cal = {tier: apply_platt(p_raw[tier], *platt_params[tier]) for tier in tiers}
        costs = {tier: toks[tier] * rates[tier] / 1e6 for tier in tiers}

        # Load ALL local cal rows for cost accounting (even when some cal rows lack labels)
        # and filter to labeled cal rows only for utility scoring.
        cal_data = None
        if has_local_cal:
            cal_ids = [str(r["candidate_id"]) for r in cal_rows]
            cal_map = {cid: i for i, cid in enumerate(cal_ids)}
            if set(cal_map) & set(cid_idx):
                raise ValueError(f"cal/test candidate overlap in {task}")
            y_cal = np.array([-1 if r["label"] is None else int(r["label"]) for r in cal_rows], dtype=int)
            p_raw_cal = {tier: np.empty(len(cal_ids), dtype=float) for tier in tiers}
            toks_cal = {tier: np.empty(len(cal_ids), dtype=float) for tier in tiers}
            seen_cal = {tier: 0 for tier in tiers}
            for row in snap.rows(task, tiers):
                if row["structure"] == "S0":
                    cid = str(row["candidate_id"])
                    if cid in cal_map:
                        idx = cal_map[cid]
                        t = row["tier"]
                        p_raw_cal[t][idx] = float(row["prob_true"])
                        toks_cal[t][idx] = float(row["prompt_tokens"])
                        seen_cal[t] += 1
            for tier in tiers:
                assert seen_cal[tier] == len(cal_ids)
            cal_data = {
                "y": y_cal,
                "p_cal": {tier: apply_platt(p_raw_cal[tier], *platt_params[tier]) for tier in tiers},
                "costs": {tier: toks_cal[tier] * rates[tier] / 1e6 for tier in tiers},
            }

        out[task] = {
            "task": task,
            "cal_regime": cal_regime,
            "label_source": label_source,
            "is_external": not task.startswith("semceb_"),
            "complete_labels": task not in partial_tasks and bool((y >= 0).all()),
            "cids": cids,
            "y": y,
            "clusters": clusters,
            "pairs": pairs,
            "platt": platt_params,
            "p_raw": p_raw,
            "p_cal": p_cal,
            "tokens": toks,
            "costs": costs,
            "cal_data": cal_data,
        }
    return out


def compute_dev_s0_and_escalation(
    cfg: dict, dev_s0: dict[str, dict]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tiers = cfg["dm_tiers"]
    self_joins = set(cfg["self_join_tasks"])
    boot_cfg = cfg["bootstrap"]
    fractions = cfg["escalation_fractions"]
    ratio_grid = cfg["risk_ratio_grid"]

    # Build pooled D-explore calibration pool for SemCEB transfer tasks.
    e16 = Path(cfg["e16_dir"])
    e17 = Path(cfg["e17_dir"])
    snap = Snapshot(Path(cfg["snapshot"]))
    semceb_cal_tasks = ["semceb_Q000", "semceb_Q047", "semceb_Q071"]
    pooled_semceb_cal = {
        "y": [],
        "p_cal": {t: [] for t in tiers},
        "costs": {t: [] for t in tiers},
    }
    rates = read_rates(e16 / "cost_ledger.jsonl", "task_segment")
    semceb_transfer_platt = {t: frozen_s0(e16, e17, "semceb_Q023", t)[3:] for t in tiers}
    for q in semceb_cal_tasks:
        crows = manifest(e16, e17, q, "cal")
        cmap = {str(r["candidate_id"]): i for i, r in enumerate(crows)}
        yq = np.array([-1 if r["label"] is None else int(r["label"]) for r in crows], dtype=int)
        pq_raw = {t: np.empty(len(crows), dtype=float) for t in tiers}
        tq = {t: np.empty(len(crows), dtype=float) for t in tiers}
        for row in snap.rows(q, tiers):
            if row["structure"] == "S0" and str(row["candidate_id"]) in cmap:
                idx = cmap[str(row["candidate_id"])]
                pq_raw[row["tier"]][idx] = float(row["prob_true"])
                tq[row["tier"]][idx] = float(row["prompt_tokens"])
        pooled_semceb_cal["y"].append(yq)
        for t in tiers:
            pooled_semceb_cal["p_cal"][t].append(apply_platt(pq_raw[t], *semceb_transfer_platt[t]))
            pooled_semceb_cal["costs"][t].append(tq[t] * rates[t] / 1e6)
    pooled_cal = {
        "y": np.concatenate(pooled_semceb_cal["y"]),
        "p_cal": {t: np.concatenate(pooled_semceb_cal["p_cal"][t]) for t in tiers},
        "costs": {t: np.concatenate(pooled_semceb_cal["costs"][t]) for t in tiers},
    }

    s0_rows = []
    pair_rows = []
    curve_rows = []
    policy_rows = []

    for task, d in sorted(dev_s0.items()):
        y = d["y"]
        known = y >= 0
        yk = y[known]
        known_ids = [cid for cid, ok in zip(d["cids"], known, strict=True) if ok]
        n_total = len(y)
        n_known = len(yk)

        for tier in tiers:
            for mode, p_arr in (("raw", d["p_raw"][tier]), ("calibrated", d["p_cal"][tier])):
                pk = p_arr[known]
                auc = float(roc_auc_score(yk, pk)) if np.unique(yk).size == 2 else float("nan")
                ece = expected_calibration_error(pk, yk)
                rec = {
                    "task": task,
                    "cal_regime": d["cal_regime"],
                    "label_source": d["label_source"],
                    "is_external": d["is_external"],
                    "complete_labels": d["complete_labels"],
                    "tier": tier,
                    "mode": mode,
                    "n_total": n_total,
                    "n_known": n_known,
                    "prevalence": float(yk.mean()),
                    "total_card_sec": float(d["costs"][tier].sum()),
                    "card_ms_per_item": float(d["costs"][tier].mean() * 1000.0),
                    "auc": auc,
                    "ece": ece,
                }
                for oname, w in OBJECTIVES.items():
                    pred = admit_probs(pk, w)
                    vec = item_utility_contrib(pred, yk, w)
                    rec[oname] = float(vec.mean())
                    if oname == "U_bal":
                        rec["tp_bal"] = int((pred & (yk == 1)).sum())
                        rec["fp_bal"] = int((pred & (yk == 0)).sum())
                        rec["fn_bal"] = int(((~pred) & (yk == 1)).sum())
                s0_rows.append(rec)

        cal_ref = d["cal_data"] if d["cal_data"] is not None else pooled_cal
        for low_tier, high_tier in combinations(tiers, 2):
            p_l = d["p_cal"][low_tier]
            p_h = d["p_cal"][high_tier]
            c_l = d["costs"][low_tier]
            c_h = d["costs"][high_tier]

            for oname, w in OBJECTIVES.items():
                pred_l_k = admit_probs(p_l[known], w)
                pred_h_k = admit_probs(p_h[known], w)
                err_l = (pred_l_k != (yk == 1)).astype(float)
                err_h = (pred_h_k != (yk == 1)).astype(float)
                if err_l.std() > 0 and err_h.std() > 0:
                    err_corr = float(np.corrcoef(err_l, err_h)[0, 1])
                else:
                    err_corr = float("nan")
                p_fix_given_err = (
                    float(((err_l == 1) & (err_h == 0)).sum() / (err_l == 1).sum())
                    if (err_l == 1).any()
                    else 0.0
                )
                p_break_given_ok = (
                    float(((err_l == 0) & (err_h == 1)).sum() / (err_l == 0).sum())
                    if (err_l == 0).any()
                    else 0.0
                )
                u_l_vec = item_utility_contrib(pred_l_k, yk, w)
                u_h_vec = item_utility_contrib(pred_h_k, yk, w)
                full_res = evaluate_two_stage_escalation(
                    p_l, c_l, p_h, c_h, y, w, np.ones(n_total, dtype=bool)
                )
                trans = utility_transition_decomposition(pred_l_k, pred_h_k, yk, w)
                iv = (
                    paired_interval(
                        task, self_joins, known_ids, d["clusters"], d["pairs"], u_h_vec, u_l_vec, boot_cfg
                    )
                    if oname == "U_bal"
                    else Interval(float((u_h_vec - u_l_vec).mean()), float("nan"), float("nan"), 1.0, 0)
                )
                delta_direct_cs = float(c_h.sum() - c_l.sum())
                pair_rows.append(
                    {
                        "task": task,
                        "cal_regime": d["cal_regime"],
                        "label_source": d["label_source"],
                        "is_external": d["is_external"],
                        "complete_labels": d["complete_labels"],
                        "objective": oname,
                        "low_tier": low_tier,
                        "high_tier": high_tier,
                        "pair": f"{low_tier}->{high_tier}",
                        "n_total": n_total,
                        "n_known": n_known,
                        "low_cost_cs": float(c_l.sum()),
                        "high_cost_cs": float(c_h.sum()),
                        "delta_direct_cost_cs": delta_direct_cs,
                        "cost_break_even_alpha": float(full_res["cost_break_even_alpha"]),
                        "u_low": float(u_l_vec.mean()),
                        "u_high": float(u_h_vec.mean()),
                        "du_high_minus_low": float((u_h_vec - u_l_vec).mean()),
                        "utility_gained": float(trans["utility_gained"]),
                        "utility_lost": float(trans["utility_lost"]),
                        "total_du": float(trans["total_du"]),
                        "du_per_direct_swap_cs": (
                            float(trans["total_du"] / delta_direct_cs)
                            if delta_direct_cs > 1e-12
                            else 0.0
                        ),
                        "ci_low": iv.low,
                        "ci_high": iv.high,
                        "p_value": iv.p,
                        "error_corr": err_corr,
                        "p_fix_given_low_err": p_fix_given_err,
                        "p_introduce_given_low_ok": p_break_given_ok,
                        "fn_to_tp": int(trans["fn_to_tp"]),
                        "fp_to_tn": int(trans["fp_to_tn"]),
                        "tp_to_fn": int(trans["tp_to_fn"]),
                        "tn_to_fp": int(trans["tn_to_fp"]),
                        "corrected_total": int(trans["corrected_items"]),
                        "introduced_total": int(trans["introduced_items"]),
                        "both_wrong_total": int(trans["both_wrong_items"]),
                        "net_items_total": int(trans["corrected_items"] - trans["introduced_items"]),
                    }
                )

                if oname == "U_bal":
                    for alpha in fractions:
                        mask = rank_escalation_mask(p_l, c_h, w, alpha)
                        res = evaluate_two_stage_escalation(p_l, c_l, p_h, c_h, y, w, mask)
                        curve_rows.append(
                            {
                                "task": task,
                                "cal_regime": d["cal_regime"],
                                "label_source": d["label_source"],
                                "is_external": d["is_external"],
                                "complete_labels": d["complete_labels"],
                                "low_tier": low_tier,
                                "high_tier": high_tier,
                                "pair": f"{low_tier}->{high_tier}",
                                "requested_alpha": float(alpha),
                                **res,
                            }
                        )

                    # Deployable cal-selected risk/cost threshold: enforce cost-weighted
                    # fraction alpha_cost <= 0.95 * cost_break_even_alpha on cal.
                    yc = cal_ref["y"]
                    yc_known = yc >= 0
                    plc = cal_ref["p_cal"][low_tier]
                    phc = cal_ref["p_cal"][high_tier]
                    clc = cal_ref["costs"][low_tier]
                    chc = cal_ref["costs"][high_tier]
                    be_cal = float((chc.sum() - clc.sum()) / chc.sum())
                    ul_cal = item_utility_contrib(admit_probs(plc[yc_known], w), yc[yc_known], w).sum()
                    uh_cal = item_utility_contrib(admit_probs(phc[yc_known], w), yc[yc_known], w).sum()
                    lam_cal = max(
                        0.5 * float(max(uh_cal - ul_cal, 0.0)) / max(float(chc.sum() - clc.sum()), 1e-9),
                        0.05,
                    )
                    score_cal = item_risk(plc, w) / np.maximum(chc, 1e-12)
                    best_thr = float("inf")
                    best_obj = 0.0
                    for thr in ratio_grid:
                        m_cal = score_cal >= thr
                        alpha_cost_cal = float(chc[m_cal].sum() / chc.sum()) if chc.sum() > 0 else 0.0
                        if alpha_cost_cal > 0.95 * be_cal:
                            continue
                        r_cal = evaluate_two_stage_escalation(plc, clc, phc, chc, yc, w, m_cal)
                        net_cal = float(r_cal["total_du_vs_low"]) - lam_cal * float(
                            r_cal["incremental_high_cost"]
                        )
                        if net_cal > best_obj + 1e-12:
                            best_obj = net_cal
                            best_thr = float(thr)

                    score_test = item_risk(p_l, w) / np.maximum(c_h, 1e-12)
                    mask_test = (
                        score_test >= best_thr if np.isfinite(best_thr) else np.zeros(n_total, dtype=bool)
                    )
                    res_test = evaluate_two_stage_escalation(p_l, c_l, p_h, c_h, y, w, mask_test)
                    policy_rows.append(
                        {
                            "task": task,
                            "cal_regime": d["cal_regime"],
                            "label_source": d["label_source"],
                            "is_external": d["is_external"],
                            "complete_labels": d["complete_labels"],
                            "low_tier": low_tier,
                            "high_tier": high_tier,
                            "pair": f"{low_tier}->{high_tier}",
                            "selected_threshold": best_thr if np.isfinite(best_thr) else -1.0,
                            **res_test,
                        }
                    )

    curves_df = pd.DataFrame(curve_rows)
    ext8_curves = curves_df[(curves_df["cal_regime"] == "external_in_task") & curves_df["complete_labels"]]
    captured_summary_df = summarize_captured_utility(ext8_curves)

    return (
        pd.DataFrame(s0_rows),
        pd.DataFrame(pair_rows),
        curves_df,
        captured_summary_df,
        pd.DataFrame(policy_rows),
    )


@dataclass(frozen=True)
class MidpointBand:
    """Main2 diagnose.py window: raw convolution probability centered at 0.5."""

    width: float

    def combine(self, left, right):
        p, tie = StrictOrderConvolution().combine(left, right)
        return p, tie or abs(p - 0.5) < self.width


@dataclass(frozen=True)
class RawUtilityBand:
    """Raw convolution probability centered at query Bayes threshold tau*."""

    width: float
    tau: float

    def combine(self, left, right):
        p, tie = StrictOrderConvolution().combine(left, right)
        return p, tie or abs(p - self.tau) <= self.width


@dataclass(frozen=True)
class CalibratedUtilityBand:
    """Platt-calibrated S4 probability centered at query Bayes threshold tau*."""

    width: float
    a: float
    b: float
    tau: float

    def combine(self, left, right):
        p, tie = StrictOrderConvolution().combine(left, right)
        p_cal = float(apply_platt(p, self.a, self.b))
        return p, tie or abs(p_cal - self.tau) <= self.width


def compute_s4_window_ablation(cfg: dict) -> pd.DataFrame:
    """Replay Q064 full reuse (degree=29) across three window definitions via system.runner."""
    snap_path = cfg["snapshot"]
    contract = QueryContract(wave_size=128)
    tau = bayes_threshold(OBJECTIVES["U_bal"])
    widths = [0.0, 0.1, 0.2, 0.3, 0.4]
    rows = []

    for tier in cfg["dm_tiers"]:
        bundle, truth = load_e16_e17_bundle("semceb_Q064", tiers=[tier], snapshot=snap_path)
        a_p, b_p = next((a, bp) for kind, tr, _, a, bp in bundle.calibration if kind == "S4" and tr == tier)
        base = run(contract, StaticS0(tier), bundle)
        audit_trace(base, bundle)
        m0 = evaluate(base, truth)
        n = len(bundle.candidates)

        for w in widths:
            variants = [
                ("midpoint_0p5_raw", MidpointBand(w)),
                ("utility_tau_raw", RawUtilityBand(w, tau)),
                ("utility_tau_calibrated", CalibratedUtilityBand(w, a_p, b_p, tau)),
            ]
            for window_kind, comb in variants:
                out = run(
                    contract,
                    StaticScore(tier),
                    bundle,
                    combiner=comb,
                    admissions={"S4": f"Q064:{window_kind}"},
                )
                audit_trace(out, bundle)
                assert out.stop_reason == "complete"
                actions = [act for wave in out.traces for act in wave.dispatched]
                assert sum(act.kind == "S4" for act in actions) == 30
                m = evaluate(out, truth)
                rows.append(
                    {
                        "task": "semceb_Q064",
                        "tier": tier,
                        "window_kind": window_kind,
                        "width": w,
                        "cr": float(out.cost / base.cost),
                        "du": float((m.utility - m0.utility) / n),
                        "noul_fallback_rate": float(sum(act.kind == "S0" for act in actions) / n),
                        "tp": m.tp,
                        "fp": m.fp,
                        "fn": m.fn,
                    }
                )
    return pd.DataFrame(rows)


def compute_controlled_s2_ablation(main2_dir: Path) -> pd.DataFrame:
    """Controlled variable ablation holding gate (0.90, 0.95) fixed while toggling S0 verification."""
    cfg2 = yaml.safe_load((Path("experiments/main2/development.yaml")).read_text())
    old = e17_s2_history()
    t0, t1 = cfg2["s2_thresholds"]
    cell_rows = []

    for f in sorted(main2_dir.glob("*.jsonl.gz")):
        with gzip.open(f) as stream:
            head = json.loads(next(stream))
            task, tier = head["task"], head["tier"]
            for raw in stream:
                c = json.loads(raw)
                kind = c["cell"]
                y = np.array(
                    [head["labels"][x] if head["labels"][x] is not None else -1 for x in c["ids"]],
                    dtype=int,
                )
                n = len(y)
                cost = np.array([s[1] for s in c["specs"][:n]], dtype=float)
                full = float(cost.sum())
                base = admit_main2(c["base"], OBJECTIVES["U_bal"])
                for mode, _size, _seed, _wave, _edge in main2_paths(cfg2, kind):
                    a = json.loads(next(stream))
                    if not (kind == "S2" and c["k"] and mode == "forced"):
                        continue
                    specs = c["specs"]
                    groups = [j for w in a["waves"] for j in w["calls"] if j >= n]
                    members = [specs[j][2] for j in groups]
                    idx = np.concatenate(members)
                    gid = np.repeat(np.arange(len(members)), list(map(len, members)))
                    tail = np.ones(n, dtype=bool)
                    tail[idx] = False
                    s_cost = float(sum(specs[j][1] for j in groups))
                    obs = a["group_obs"]
                    top = np.array([np.argmax(p) for p in obs])
                    none = np.array([p[0] for p in obs], dtype=float)
                    best = np.array([max(p) for p in obs], dtype=float)
                    single = (top > 0) & (top <= np.array(list(map(len, members))))
                    chosen = np.array(
                        [xs[j - 1] if valid else 0 for xs, j, valid in zip(members, top, single)]
                    )
                    legacy = old.get((task, c["bucket"], tier, c["k"]))
                    arms = [
                        ("direct_same_gate", float(t0), float(t1)),
                        ("verify_same_gate", float(t0), float(t1)),
                        ("conservative_same_gate", float(t0), 1.0),
                    ]
                    if legacy is not None:
                        only, empty = [float(v.split("=")[1]) for v in legacy.selected_param.split("|")]
                        arms.append(("E17_legacy_direct", empty, only))

                    for gate_mode, x0, x1 in arms:
                        direct = np.zeros(n, dtype=bool)
                        follow = tail.copy()
                        one = np.zeros(len(groups), dtype=bool)
                        if gate_mode == "E17_legacy_direct":
                            closed = (top == 0) & ((x0 == 1.0) | ((1.0 - none) < x0))
                            one = single & (best >= x1)
                            direct[chosen[one]] = True
                        else:
                            closed = (top == 0) & (none > x0)
                            if gate_mode == "verify_same_gate":
                                one = single & (none + best >= x1)
                                follow[chosen[one]] = True
                            elif gate_mode == "direct_same_gate":
                                one = single & (none + best >= x1)
                                direct[chosen[one]] = True
                        follow[idx[(~(closed | one))[gid]]] = True
                        pred = (follow & base) | direct
                        total = s_cost + float(cost[follow].sum())
                        if gate_mode == "verify_same_gate":
                            assert np.isclose(total, a["cost"], rtol=1e-10)
                        yk = y[y >= 0]
                        pk = pred[y >= 0]
                        bk = base[y >= 0]
                        st = stats_main2(yk, pk, OBJECTIVES["U_bal"])
                        base_st = stats_main2(yk, bk, OBJECTIVES["U_bal"])
                        cell_rows.append(
                            {
                                "task": task,
                                "bucket": c["bucket"],
                                "tier": tier,
                                "k": c["k"],
                                "in_e17_128": legacy is not None,
                                "gate": gate_mode,
                                "cr": total / full,
                                "noul_fallback_ratio": float(cost[follow].sum() / full),
                                "single_witness_rate": float(one.mean()),
                                "full_expand_rate": float((~(closed | one)).mean()),
                                "du": float(np.dot(pk.astype(int) - bk, 3 * yk - 1) / len(yk)),
                                "base_fp": base_st["fp"],
                                "base_fn": base_st["fn"],
                                "extra_fp_vs_s0": st["fp"] - base_st["fp"],
                                "extra_fn_vs_s0": st["fn"] - base_st["fn"],
                                **st,
                            }
                        )

    cells_df = pd.DataFrame(cell_rows)
    summaries = []
    for scope_name, mask in (
        ("all_160_cells", cells_df["gate"] != "E17_legacy_direct"),
        ("e17_aligned_128_cells", cells_df["in_e17_128"]),
        ("q068_4b_8_cells", (cells_df["task"] == "semceb_Q068") & (cells_df["tier"] == "tdec_4b")),
    ):
        sub = cells_df[mask]
        grp = (
            sub.groupby(["gate", "tier"], as_index=False)
            .agg(
                cells=("cr", "size"),
                mean_cr=("cr", "mean"),
                noul_fallback_ratio=("noul_fallback_ratio", "mean"),
                single_witness_rate=("single_witness_rate", "mean"),
                full_expand_rate=("full_expand_rate", "mean"),
                total_fp=("fp", "sum"),
                total_fn=("fn", "sum"),
                extra_fp_vs_s0=("extra_fp_vs_s0", "sum"),
                extra_fn_vs_s0=("extra_fn_vs_s0", "sum"),
                mean_du=("du", "mean"),
            )
        )
        grp.insert(0, "scope", scope_name)
        summaries.append(grp)
    return pd.concat(summaries, ignore_index=True)


def summarize_group_fallback_frame(th: pd.DataFrame) -> pd.DataFrame:
    """Compute group-to-noul fallback metrics excluding zero-denominator slices from rate averages."""
    frame = th.copy()
    frame["struct_cost_share"] = 1.0 - frame["break_even"]
    frame["noul_fallback_share"] = frame["residual_cost"]
    nonempty = frame["groups"] - frame["empty"]
    # Undefined rates when denominator == 0 MUST be NaN, never 0.0.
    frame["empty_open_rate"] = np.where(frame["empty"] > 0, frame["empty_open"] / frame["empty"], np.nan)
    frame["nonempty_close_rate"] = np.where(
        nonempty > 0, frame["nonempty_closed"] / nonempty, np.nan
    )
    frame["single_witness_rate"] = np.where(frame["groups"] > 0, frame["one"] / frame["groups"], np.nan)
    frame["full_expand_rate"] = np.clip(frame["opened"] - frame["single_witness_rate"], 0.0, 1.0)
    frame["cost_inflated"] = frame["cr"] > 1.0 + 1e-12

    primary_groups = frame[frame["primary"]].copy()
    rows = []
    for (kind, tier), g in primary_groups.groupby(["kind", "tier"], sort=True):
        tot_empty = int(g["empty"].sum())
        tot_nonempty = int((g["groups"] - g["empty"]).sum())
        rows.append(
            {
                "kind": kind,
                "tier": tier,
                "cells": len(g),
                "valid_empty_cells": int(g["empty_open_rate"].notna().sum()),
                "valid_nonempty_cells": int(g["nonempty_close_rate"].notna().sum()),
                "mean_cr": float(g["cr"].mean()),
                "median_cr": float(g["cr"].median()),
                "struct_fee_ratio": float(g["struct_cost_share"].mean()),
                "noul_fallback_ratio": float(g["noul_fallback_share"].mean()),
                "open_rate": float(g["opened"].mean()),
                "single_witness_rate": float(g["single_witness_rate"].mean()),
                "full_expand_rate": float(g["full_expand_rate"].mean()),
                "point_call_fraction": float(g["point_fraction"].mean()),
                "empty_open_rate": float(g["empty_open_rate"].mean()),
                "micro_empty_open_rate": (
                    float(g["empty_open"].sum() / tot_empty) if tot_empty > 0 else float("nan")
                ),
                "nonempty_close_rate": float(g["nonempty_close_rate"].mean()),
                "micro_nonempty_close_rate": (
                    float(g["nonempty_closed"].sum() / tot_nonempty)
                    if tot_nonempty > 0
                    else float("nan")
                ),
                "total_false_close_items": int(g["false_close_items"].sum()),
                "cost_inflation_rate": float(g["cost_inflated"].mean()),
                "mean_du": float(g["du"].mean()),
            }
        )
    return pd.DataFrame(rows)


def compute_structure_fallback(
    cfg: dict, main2_dir: Path, rates: dict[str, float]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize S1, S2, and S4 fallback toward pointwise noul from audited Main2 trajectories."""
    th = pd.read_csv(main2_dir / "thresholds.csv")
    outcomes = pd.read_csv(main2_dir / "outcomes.csv")
    forced = outcomes[(outcomes["mode"] == "forced") & (outcomes["goal"] == "U_bal")].copy()

    group_tier_summary = summarize_group_fallback_frame(th)
    s2_gate_comparison = compute_controlled_s2_ablation(main2_dir)
    s4_ablation = compute_s4_window_ablation(cfg)

    # Observed bucket prevalence range in the 20 frozen slices (documenting the [11.30%, 35.08%] gap).
    prev_vals = sorted(
        {
            round(float(v), 6)
            for v in (
                pd.read_csv(Path("runs/main2/questions2/bucket_choices.csv"))["prevalence"]
                if Path("runs/main2/questions2/bucket_choices.csv").exists()
                else []
            )
        }
    )
    low_max = max((p for p in prev_vals if p < 0.20), default=0.1130)
    high_min = min((p for p in prev_vals if p >= 0.20), default=0.3508)
    observed_density_note = (
        f"observed frozen buckets span <= {low_max*100:.2f}% and >= {high_min*100:.2f}% "
        f"(unobserved gap {low_max*100:.2f}%-{high_min*100:.2f}%); domain boundary deferred to Main2"
    )

    # Consolidated factual offline statistics & candidate gates (zero speculative hard cutoff rules).
    prior_rows = []
    for tier in cfg["dm_tiers"]:
        prior_rows.append(
            {
                "mechanism": "S0_pointwise_noul",
                "tier": tier,
                "fallback_target": "none_or_higher_tier_noul",
                "candidate_gate": "tau* = F / (A + F) on calibrated prob",
                "rate_card_s_per_1m_tok": rates[tier],
                "mean_cr_vs_same_tier_s0": 1.0,
                "noul_fallback_call_share": 0.0,
                "valid_empty_open_rate": 0.0,
                "over_fallback_risk_rate": 0.0,
                "mean_du_vs_same_tier_s0": 0.0,
                "pass_cells": "baseline (all 19 eval tasks)",
                "observed_scope_note": "universal zero-precondition primitive & fallback sink",
            }
        )
    for r in group_tier_summary.itertuples():
        p_sub = forced[(forced["kind"] == r.kind) & (forced["tier"] == r.tier)]
        passed = int(p_sub["passed"].sum())
        total = len(p_sub)
        prior_rows.append(
            {
                "mechanism": f"{r.kind}_to_noul",
                "tier": r.tier,
                "fallback_target": (
                    "same_tier_noul (full_group)"
                    if r.kind == "S1"
                    else "same_tier_noul (verified_single_or_full_group)"
                ),
                "candidate_gate": (
                    "p_cal(group_pos) >= 0.50"
                    if r.kind == "S1"
                    else "close: none>0.90; 1-verify: none+only_i>=0.95"
                ),
                "rate_card_s_per_1m_tok": rates[r.tier],
                "mean_cr_vs_same_tier_s0": float(r.mean_cr),
                "noul_fallback_call_share": float(r.point_call_fraction),
                "valid_empty_open_rate": float(r.empty_open_rate),
                "over_fallback_risk_rate": float(r.cost_inflation_rate),
                "mean_du_vs_same_tier_s0": float(r.mean_du),
                "pass_cells": f"{passed}/{total}",
                "observed_scope_note": observed_density_note,
            }
        )
    for tier in cfg["dm_tiers"]:
        s4_f = forced[
            (forced["kind"] == "S4") & (forced["tier"] == tier) & (forced["task"] == "semceb_Q064")
        ]
        s4_neg = forced[
            (forced["kind"] == "S4") & (forced["tier"] == tier) & (forced["task"] == "semceb_Q063")
        ]
        w0 = s4_ablation[
            (s4_ablation["tier"] == tier)
            & (s4_ablation["window_kind"] == "utility_tau_raw")
            & (s4_ablation["width"] == 0.0)
        ]
        w2 = s4_ablation[
            (s4_ablation["tier"] == tier)
            & (s4_ablation["window_kind"] == "utility_tau_raw")
            & (s4_ablation["width"] == 0.2)
        ]
        prior_rows.append(
            {
                "mechanism": "S4_score_to_noul",
                "tier": tier,
                "fallback_target": "same_tier_noul (tie_or_near_boundary_pairs)",
                "candidate_gate": "mode_tie or |p_S4 - tau*| <= w (w in [0.0, 0.3])",
                "rate_card_s_per_1m_tok": rates[tier],
                "mean_cr_vs_same_tier_s0": float(s4_f["cr"].iloc[0]),
                "noul_fallback_call_share": float(w0["noul_fallback_rate"].iloc[0]),
                "valid_empty_open_rate": float("nan"),
                "over_fallback_risk_rate": float(s4_f["cr"].iloc[0] > 1.0),
                "mean_du_vs_same_tier_s0": float(s4_f["du"].iloc[0]),
                "pass_cells": (
                    f"Q064 w=0:{int(s4_f['passed'].iloc[0])}/1 "
                    f"(w=0.2 tau cr={float(w2['cr'].iloc[0]):.3f}, du={float(w2['du'].iloc[0]):+.4f}) "
                    f"| neg Q063 du={float(s4_neg['du'].iloc[0]):+.3f}"
                ),
                "observed_scope_note": "single positive case study (Q064, 30 entities / 870 pairs) + negative controls",
            }
        )

    return group_tier_summary, s2_gate_comparison, s4_ablation, pd.DataFrame(prior_rows)


def main(out_dir: Path, config_path: Path = HERE / "development.yaml") -> None:
    cfg = yaml.safe_load(config_path.read_text())
    e16 = Path(cfg["e16_dir"])
    e17 = Path(cfg["e17_dir"])
    e14 = Path(cfg["e14_dir"])
    snap = Path(cfg["snapshot"])
    main2_dir = Path(cfg["main2_audited"])
    guard_sealed_paths(out_dir, config_path, e16, e17, e14, snap, main2_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    rates = read_rates(e16 / "cost_ledger.jsonl", "task_segment")

    # 1.1 Accounting & 4B structure batch timing backtest (S1, S2, S4; 0 S0 batches)
    timing = pd.read_csv(main2_dir / "timing.csv")
    timing["ape_pct"] = np.abs(timing["estimate"] - timing["actual"]) / timing["actual"] * 100.0
    timing_summary = (
        timing.groupby(["task", "kind"], as_index=False)
        .agg(
            batches=("batch", "size"),
            tokens=("tokens", "sum"),
            actual_card_sec=("actual", "sum"),
            estimated_card_sec=("estimate", "sum"),
            batch_mape_pct=("ape_pct", "mean"),
        )
    )
    timing_summary["bias_pct"] = (
        (timing_summary["estimated_card_sec"] - timing_summary["actual_card_sec"])
        / timing_summary["actual_card_sec"]
        * 100.0
    )
    timing_by_kind = (
        timing.groupby("kind", as_index=False)
        .agg(
            batches=("batch", "size"),
            tokens=("tokens", "sum"),
            actual_card_sec=("actual", "sum"),
            estimated_card_sec=("estimate", "sum"),
            batch_mape_pct=("ape_pct", "mean"),
        )
    )
    timing_by_kind["bias_pct"] = (
        (timing_by_kind["estimated_card_sec"] - timing_by_kind["actual_card_sec"])
        / timing_by_kind["actual_card_sec"]
        * 100.0
    )

    rates_df = pd.DataFrame(
        [
            {
                "tier": tier,
                "rate_card_s_per_1m_tok": rates[tier],
                "relative_to_9b": rates[tier] / rates["tdec_9b"],
                "in_optimizer_pool": tier in cfg["dm_tiers"],
            }
            for tier in cfg["extended_dm_tiers"]
        ]
    )

    # 1.2 Gold comparison (DM 5 tiers vs Qwen4 3 modes, full-candidate cost billing)
    gold_df, gold_contrasts_df = compute_gold_comparison(cfg, e16, e14, rates)

    # 1.2 & 1.3 All 19 dev evaluation tasks S0 & cross-tier escalation
    dev_s0 = load_dev_s0_table(cfg, e16, e17, snap, rates)
    (
        s0_dev_df,
        esc_pairs_df,
        esc_curves_df,
        esc_captured_df,
        esc_policy_df,
    ) = compute_dev_s0_and_escalation(cfg, dev_s0)

    # 1.4 Structure-to-noul fallback cost & risk
    group_tier_df, s2_gates_df, s4_ablation_df, prior_df = compute_structure_fallback(
        cfg, main2_dir, rates
    )

    outputs = {
        "accounting_rates.csv": rates_df,
        "timing_reconciliation.csv": timing_summary,
        "timing_by_structure.csv": timing_by_kind,
        "noul_gold_ladder.csv": gold_df,
        "noul_gold_contrasts.csv": gold_contrasts_df,
        "noul_dev_tasks.csv": s0_dev_df,
        "escalation_pairs.csv": esc_pairs_df,
        "escalation_curves.csv": esc_curves_df,
        "escalation_captured_summary.csv": esc_captured_df,
        "escalation_cal_policy.csv": esc_policy_df,
        "structure_fallback_tiers.csv": group_tier_df,
        "s2_gate_comparison.csv": s2_gates_df,
        "s4_window_ablation.csv": s4_ablation_df,
        "layer3_offline_priors.csv": prior_df,
    }
    for name, frame in outputs.items():
        frame.to_csv(out_dir / name, index=False)

    tracked_inputs = [
        config_path,
        e16 / "cost_ledger.jsonl",
        e16 / "sample_manifest/tasks.json",
        e14 / "predictions_merged.parquet",
        e14 / "cost_summary.json",
        snap / "manifest.json",
        main2_dir / "manifest.json",
        main2_dir / "outcomes.csv",
        main2_dir / "thresholds.csv",
        main2_dir / "reuse.csv",
        main2_dir / "timing.csv",
        *sorted(HERE.glob("*.py")),
    ]
    manifest_payload = {
        "experiment": "main1",
        "config": cfg,
        "summary": {
            "gold_tasks": len(cfg["gold_tasks"]),
            "gold_test_total_candidates": int(
                gold_df[(gold_df["tier"] == "tdec_9b") & (gold_df["mode"] == "calibrated")]["n_test_total"].sum()
            ),
            "gold_test_known_candidates": int(
                gold_df[(gold_df["tier"] == "tdec_9b") & (gold_df["mode"] == "calibrated")]["n_test_known"].sum()
            ),
            "dev_eval_tasks": len(dev_s0),
            "external_complete_eval_tasks": sum(
                1 for v in dev_s0.values() if v["cal_regime"] == "external_in_task" and v["complete_labels"]
            ),
            "semceb_entity_split_tasks": sum(
                1 for v in dev_s0.values() if v["cal_regime"] == "semceb_entity_split"
            ),
            "semceb_transfer_tasks": sum(
                1 for v in dev_s0.values() if v["cal_regime"] == "semceb_transfer"
            ),
            "timing_structures_present": sorted(timing["kind"].unique().tolist()),
            "timing_total_actual_cs": float(timing["actual"].sum()),
            "timing_total_estimated_cs": float(timing["estimate"].sum()),
            "timing_bias_pct": float(
                (timing["estimate"].sum() - timing["actual"].sum()) / timing["actual"].sum() * 100.0
            ),
            "timing_pearson_r": float(timing["actual"].corr(timing["estimate"])),
        },
        "digests": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in sorted([*tracked_inputs, *(out_dir / k for k in outputs)])
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest_payload, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=HERE / "development.yaml")
    args = parser.parse_args()
    main(args.output, args.config)
