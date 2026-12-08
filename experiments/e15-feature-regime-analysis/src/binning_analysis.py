"""Single-dimension & 2D feature binning, correlations, McNemar + BH-FDR, and Bootstrap CIs."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from .features import ALL_TIERS, PROB_TIERS, TASK_ORDER

PRIMARY_TIERS = ["tdec_2b", "tdec_4b", "tdec_9b", "qwen4_off", "qwen4_low"]


def cohens_h(p1: float, p2: float) -> float:
    p1 = min(max(float(p1), 0.0), 1.0)
    p2 = min(max(float(p2), 0.0), 1.0)
    return float(2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2)))


def mcnemar_exact_pvalue(err_a: np.ndarray, err_b: np.ndarray) -> float:
    """Exact two-sided McNemar test on discordant binary error indicators."""
    b_fixes_a = int(((err_a == 1) & (err_b == 0)).sum())
    a_fixes_b = int(((err_a == 0) & (err_b == 1)).sum())
    n_disc = b_fixes_a + a_fixes_b
    if n_disc == 0:
        return 1.0
    return float(binomtest(min(b_fixes_a, a_fixes_b), n_disc, 0.5, alternative="two-sided").pvalue)


def benjamini_hochberg(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.ones(m, dtype=float)
    prev = 1.0
    for rank_idx in range(m - 1, -1, -1):
        i = int(order[rank_idx])
        rank = rank_idx + 1
        val = min(prev, float(pvals[i]) * m / rank)
        q[i] = val
        prev = val
    return [float(min(1.0, max(0.0, x))) for x in q]


def group_bootstrap_delta_ci(
    diff_arr: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Fast vectorized group-clustered bootstrap 95% CI for mean(diff_arr)."""
    pt = float(diff_arr.mean()) if len(diff_arr) > 0 else float("nan")
    if len(diff_arr) <= 1:
        return pt, pt, pt
    # Aggregate sum & count per unique group so resampling is O(n_groups)
    df_tmp = pd.DataFrame({"g": groups, "s": diff_arr})
    grp = df_tmp.groupby("g", sort=False)["s"].agg(["sum", "count"])
    sums = grp["sum"].to_numpy(dtype=float)
    cnts = grp["count"].to_numpy(dtype=float)
    n_g = len(sums)
    if n_g <= 1:
        return pt, pt, pt
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    boot_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975])
    return pt, float(lo), float(hi)


def compute_bucket_tier_metrics(sub: pd.DataFrame, tier: str, mode: str = "raw") -> dict[str, Any]:
    y = sub["label"].to_numpy(dtype=int)
    pred = sub[f"verdict_{tier}"].to_numpy(dtype=int) if mode == "raw" else sub[f"verdict_oof_{tier}"].to_numpy(dtype=int)
    n = len(y)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    acc = (tp + tn) / n if n > 0 else float("nan")
    err = 1.0 - acc if n > 0 else float("nan")
    fpr = fp / (fp + tn) if (fp + tn) > 0 else float("nan")
    fnr = fn / (fn + tp) if (fn + tp) > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    in_tok = sub[f"in_tok_{tier}"].to_numpy(dtype=float)
    cache_tok = sub[f"cache_tok_{tier}"].to_numpy(dtype=float)
    out_tok = sub[f"out_tok_{tier}"].to_numpy(dtype=float)
    lat_ms = sub[f"elapsed_s_{tier}"].to_numpy(dtype=float) * 1000.0
    gpu_ms = sub[f"gpu_ms_{tier}"].to_numpy(dtype=float)
    usd_1k = sub[f"usd_1k_{tier}"].to_numpy(dtype=float)

    return {
        "n": int(n),
        "pos": int(y.sum()),
        "selectivity": float(y.mean()) if n > 0 else float("nan"),
        "low_sample_flag": bool(n < 100),
        "accuracy": float(acc),
        "error_rate": float(err),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "avg_in_tok": float(in_tok.mean()) if n > 0 else float("nan"),
        "avg_out_tok": float(out_tok.mean()) if n > 0 else float("nan"),
        "cache_hit_rate": float(cache_tok.sum() / max(in_tok.sum(), 1.0)),
        "avg_latency_ms": float(lat_ms.mean()) if n > 0 else float("nan"),
        "p95_latency_ms": float(np.percentile(lat_ms, 95)) if n > 0 else float("nan"),
        "gpu_ms_per_op": float(gpu_ms.mean()) if n > 0 else float("nan"),
        "usd_per_1k_ops": float(usd_1k.mean()) if n > 0 else float("nan"),
    }


def compute_pairwise_transition(
    sub: pd.DataFrame,
    tier_a: str,
    tier_b: str,
    mode_a: str,
    mode_b: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    err_a = sub[f"err_{mode_a}_{tier_a}"].to_numpy(dtype=int)
    err_b = sub[f"err_{mode_b}_{tier_b}"].to_numpy(dtype=int)
    diff = (err_a - err_b).astype(float)  # >0 means tier_b has LOWER error than tier_a
    groups = sub["group_id"].to_numpy()
    pt, lo, hi = group_bootstrap_delta_ci(diff, groups, n_boot=n_boot, seed=seed)
    pval = mcnemar_exact_pvalue(err_a, err_b)
    ea_mean = float(err_a.mean())
    eb_mean = float(err_b.mean())
    err_ratio = (ea_mean - eb_mean) / ea_mean if ea_mean > 1e-12 else 0.0
    h = cohens_h(ea_mean, eb_mean)
    cost_a = float(sub[f"usd_1k_{tier_a}"].mean())
    cost_b = float(sub[f"usd_1k_{tier_b}"].mean())
    return {
        "err_a": ea_mean,
        "err_b": eb_mean,
        "delta_err": pt,
        "ci_lo": lo,
        "ci_hi": hi,
        "error_reduction_ratio": float(err_ratio),
        "cohens_h": h,
        "p_value": pval,
        "cost_a_usd_1k": cost_a,
        "cost_b_usd_1k": cost_b,
        "cost_ratio_b_over_a": cost_b / max(cost_a, 1e-12),
        "practical_effect": bool(abs(pt) >= 0.01 or abs(h) >= 0.10),
    }


def _make_quantile_bins(series: pd.Series, q: int = 4) -> tuple[pd.Series, list[str], list[float]]:
    valid = series.dropna()
    if valid.nunique() < 2:
        labels = ["all"]
        return pd.Series(["all"] * len(series), index=series.index), labels, []
    cats, edges = pd.qcut(valid, q=q, duplicates="drop", retbins=True)
    n_bins = len(edges) - 1
    names = [f"Q{i+1}" for i in range(n_bins)]
    binned = pd.cut(series, bins=edges, labels=names, include_lowest=True)
    return binned.astype(str), names, [float(x) for x in edges]


def _make_fixed_count_bins(series: pd.Series, cuts: list[tuple[str, float, float]]) -> tuple[pd.Series, list[str], list[dict[str, Any]]]:
    out = pd.Series(["other"] * len(series), index=series.index)
    for name, lo, hi in cuts:
        mask = (series >= lo) & (series <= hi)
        out.loc[mask] = name
    return out, [c[0] for c in cuts], [{"bin": c[0], "min": c[1], "max": c[2]} for c in cuts]


def run_feature_binning_suite(
    df: pd.DataFrame,
    out_dir: Path,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_defs: dict[str, Any] = {}
    single_metrics_rows: list[dict[str, Any]] = []
    single_trans_rows: list[dict[str, Any]] = []
    two_dim_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []

    transitions = [
        ("thinking_off_to_low", "qwen4_off", "qwen4_low", "raw", "raw"),
        ("thinking_off_oof_to_low", "qwen4_off", "qwen4_low", "oof", "raw"),
        ("thinking_low_to_high", "qwen4_low", "qwen4_high", "raw", "raw"),
        ("dm_2b_to_4b_raw", "tdec_2b", "tdec_4b", "raw", "raw"),
        ("dm_4b_to_9b_raw", "tdec_4b", "tdec_9b", "raw", "raw"),
        ("dm_2b_to_9b_raw", "tdec_2b", "tdec_9b", "raw", "raw"),
        ("dm_2b_to_9b_oof", "tdec_2b", "tdec_9b", "oof", "oof"),
        ("cross_9b_raw_to_low", "tdec_9b", "qwen4_low", "raw", "raw"),
        ("cross_9b_oof_to_low", "tdec_9b", "qwen4_low", "oof", "raw"),
        ("cross_9b_oof_to_off_oof", "tdec_9b", "qwen4_off", "oof", "oof"),
    ]

    # 1. Per-task Spearman feature correlations (observable features vs errors & upgrade gains)
    obs_features = [
        "input_tokens", "left_char_len", "right_char_len", "length_ratio", "sent_len_std",
        "bm25", "tfidf_cos", "keyword_overlap", "entity_name_overlap",
        "negation_cnt", "contrast_cnt", "neg_contrast_total", "constraint_cnt", "multi_condition",
    ]
    for tid in TASK_ORDER:
        g = df[df["task_id"] == tid]
        targets = {
            "err_tdec_2b_raw": g["err_raw_tdec_2b"].to_numpy(float),
            "err_tdec_4b_raw": g["err_raw_tdec_4b"].to_numpy(float),
            "err_tdec_9b_raw": g["err_raw_tdec_9b"].to_numpy(float),
            "err_qwen4_off_raw": g["err_raw_qwen4_off"].to_numpy(float),
            "err_qwen4_low": g["err_raw_qwen4_low"].to_numpy(float),
            "gain_off_to_low": (g["err_raw_qwen4_off"] - g["err_raw_qwen4_low"]).to_numpy(float),
            "gain_2b_to_9b_raw": (g["err_raw_tdec_2b"] - g["err_raw_tdec_9b"]).to_numpy(float),
            "gain_2b_to_9b_oof": (g["err_oof_tdec_2b"] - g["err_oof_tdec_9b"]).to_numpy(float),
            "gain_9b_to_low": (g["err_raw_tdec_9b"] - g["err_raw_qwen4_low"]).to_numpy(float),
        }
        for feat in obs_features:
            x = g[feat].to_numpy(dtype=float)
            valid = np.isfinite(x)
            if valid.sum() < 20 or np.std(x[valid]) < 1e-12:
                continue
            for tname, yv in targets.items():
                y_sub = yv[valid]
                if np.std(y_sub) < 1e-12:
                    continue
                r, p = spearmanr(x[valid], y_sub)
                corr_rows.append({
                    "task_id": tid,
                    "feature": feat,
                    "target": tname,
                    "n": int(valid.sum()),
                    "spearman_r": float(r),
                    "p_value": float(p),
                })

    corr_df = pd.DataFrame(corr_rows)
    if not corr_df.empty:
        corr_df["fdr_q"] = benjamini_hochberg(corr_df["p_value"].tolist())
        corr_df["sig_fdr05"] = corr_df["fdr_q"] < 0.05
    corr_df.to_csv(out_dir / "feature_correlations.csv", index=False)

    # 2. Single-dimension binning (per-task Q1-Q4 + fixed complexity bins + global length & task-type bins)
    def _eval_bin_partition(
        scope: str,
        feature: str,
        sub_df: pd.DataFrame,
        bin_series: pd.Series,
        ordered_bins: list[str],
        boundary_info: Any,
    ) -> None:
        bin_defs[f"{scope}::{feature}"] = boundary_info
        for bname in ordered_bins:
            bsub = sub_df[bin_series == bname]
            if bsub.empty:
                continue
            for tier in ALL_TIERS:
                for mode in (["raw", "oof"] if tier in PROB_TIERS else ["raw"]):
                    m = compute_bucket_tier_metrics(bsub, tier, mode=mode)
                    single_metrics_rows.append({
                        "scope": scope,
                        "feature": feature,
                        "bin": bname,
                        "tier": tier,
                        "mode": mode,
                        **m,
                    })
            for tname, ta, tb, ma, mb in transitions:
                tr = compute_pairwise_transition(bsub, ta, tb, ma, mb, n_boot=n_boot, seed=seed)
                single_trans_rows.append({
                    "scope": scope,
                    "feature": feature,
                    "bin": bname,
                    "n": int(len(bsub)),
                    "low_sample_flag": bool(len(bsub) < 100),
                    "transition": tname,
                    "tier_a": ta,
                    "tier_b": tb,
                    **tr,
                })

    # Per-task single-dimension bins
    for tid in TASK_ORDER:
        g = df[df["task_id"] == tid].copy()
        q_feats = ["input_tokens", "sent_len_std", "bm25", "tfidf_cos", "keyword_overlap"]
        if tid in ("fever_supports", "rotowire_points20", "esci_exact"):
            q_feats.extend(["left_char_len", "right_char_len", "length_ratio", "entity_name_overlap"])
        elif tid in ("enron_entity", "enron_pipeline"):
            q_feats.append("entity_name_overlap")

        for feat in q_feats:
            bser, bnames, edges = _make_quantile_bins(g[feat], q=4)
            if len(bnames) >= 2:
                _eval_bin_partition(tid, feat, g, bser, bnames, {"type": "quantile", "edges": edges, "bins": bnames})

        # Fixed semantic complexity bins (zero label peeking!)
        neg_ser, neg_names, neg_info = _make_fixed_count_bins(
            g["negation_cnt"], [("0", 0, 0), ("1", 1, 1), ("2+", 2, 1e9)]
        )
        _eval_bin_partition(tid, "negation_cnt", g, neg_ser, neg_names, {"type": "fixed", "cuts": neg_info})

        con_ser, con_names, con_info = _make_fixed_count_bins(
            g["contrast_cnt"], [("0", 0, 0), ("1", 1, 1), ("2+", 2, 1e9)]
        )
        _eval_bin_partition(tid, "contrast_cnt", g, con_ser, con_names, {"type": "fixed", "cuts": con_info})

        nc_ser, nc_names, nc_info = _make_fixed_count_bins(
            g["neg_contrast_total"], [("0", 0, 0), ("1", 1, 1), ("2-3", 2, 3), ("4+", 4, 1e9)]
        )
        _eval_bin_partition(tid, "neg_contrast_total", g, nc_ser, nc_names, {"type": "fixed", "cuts": nc_info})

        if g["constraint_cnt"].nunique() >= 2:
            cc_ser, cc_names, cc_info = _make_fixed_count_bins(
                g["constraint_cnt"], [("1-2", 1, 2), ("3-4", 3, 4), ("5+", 5, 1e9)]
            )
            _eval_bin_partition(tid, "constraint_cnt", g, cc_ser, cc_names, {"type": "fixed", "cuts": cc_info})
        if g["multi_condition"].nunique() >= 2:
            mc_ser = g["multi_condition"].map({0: "single", 1: "multi"})
            _eval_bin_partition(tid, "multi_condition", g, mc_ser, ["single", "multi"], {"type": "binary"})

    # Global pooled bins (Category A global length + Category D task/op/dataset)
    len_cuts = [
        ("<300", 0, 299.9),
        ("300-599", 300, 599.9),
        ("600-999", 600, 999.9),
        ("1000-1999", 1000, 1999.9),
        ("2000+", 2000, 1e9),
    ]
    g_len_ser, g_len_names, g_len_info = _make_fixed_count_bins(df["input_tokens"], len_cuts)
    _eval_bin_partition("GLOBAL_POOLED", "input_tokens_global", df, g_len_ser, g_len_names, {"type": "fixed", "cuts": g_len_info})
    _eval_bin_partition("GLOBAL_POOLED", "task_id", df, df["task_id"], TASK_ORDER, {"type": "categorical"})
    _eval_bin_partition("GLOBAL_POOLED", "task_type", df, df["task_type"], ["filter", "join"], {"type": "categorical"})

    # Document dataset distribution shift inside global length bins (§5 requirement)
    dist_shift = pd.crosstab(g_len_ser, df["task_id"], normalize="index") * 100.0
    dist_shift_cnt = pd.crosstab(g_len_ser, df["task_id"])
    dist_shift.to_csv(out_dir / "global_length_dataset_composition_pct.csv")
    dist_shift_cnt.to_csv(out_dir / "global_length_dataset_composition_cnt.csv")

    # Apply BH-FDR per transition family across all single-dim bins
    single_metrics_df = pd.DataFrame(single_metrics_rows)
    single_trans_df = pd.DataFrame(single_trans_rows)
    single_trans_df["fdr_q"] = 1.0
    for tname, grp in single_trans_df.groupby("transition"):
        single_trans_df.loc[grp.index, "fdr_q"] = benjamini_hochberg(grp["p_value"].tolist())
    single_trans_df["sig_fdr05"] = single_trans_df["fdr_q"] < 0.05
    single_trans_df["sig_and_practical"] = single_trans_df["sig_fdr05"] & single_trans_df["practical_effect"]

    single_metrics_df.to_csv(out_dir / "single_dim_metrics.csv", index=False)
    single_trans_df.to_csv(out_dir / "single_dim_transitions.csv", index=False)

    # 3. Targeted 2D Cross-Binning (4x4 and 4x3 grids for heatmaps & interaction effects)
    two_dim_specs: list[tuple[str, str, str, str]] = [
        ("esci_exact", "input_tokens", "bm25", "q4_x_q4"),
        ("fever_supports", "input_tokens", "bm25", "q4_x_q4"),
        ("rotowire_points20", "input_tokens", "bm25", "q4_x_q4"),
        ("enron_entity", "input_tokens", "bm25", "q3_x_q3"),
        ("enron_pipeline", "input_tokens", "bm25", "q3_x_q3"),
        ("movie_positive", "input_tokens", "contrast_cnt", "q4_x_fixed"),
        ("fever_supports", "input_tokens", "neg_contrast_total", "q4_x_fixed"),
        ("esci_exact", "length_ratio", "entity_name_overlap", "q4_x_q4"),
    ]

    for tid, f1, f2, grid_kind in two_dim_specs:
        g = df[df["task_id"] == tid].copy()
        q1 = 3 if grid_kind == "q3_x_q3" else 4
        b1, names1, edges1 = _make_quantile_bins(g[f1], q=q1)
        if grid_kind == "q4_x_fixed":
            b2, names2, _ = _make_fixed_count_bins(g[f2], [("0", 0, 0), ("1", 1, 1), ("2+", 2, 1e9)])
        else:
            b2, names2, edges2 = _make_quantile_bins(g[f2], q=q1)
        bin_defs[f"2D::{tid}::{f1}_x_{f2}"] = {"f1_bins": names1, "f2_bins": names2, "f1_edges": edges1}

        for n1 in names1:
            for n2 in names2:
                cell = g[(b1 == n1) & (b2 == n2)]
                if cell.empty:
                    continue
                row: dict[str, Any] = {
                    "task_id": tid,
                    "feat_x": f1,
                    "feat_y": f2,
                    "bin_x": n1,
                    "bin_y": n2,
                    "n": int(len(cell)),
                    "pos": int(cell["label"].sum()),
                    "selectivity": float(cell["label"].mean()),
                    "low_sample_flag": bool(len(cell) < 100),
                }
                # Per-tier error & cost
                for tier in PRIMARY_TIERS:
                    row[f"err_raw_{tier}"] = float(cell[f"err_raw_{tier}"].mean())
                    row[f"err_oof_{tier}"] = float(cell[f"err_oof_{tier}"].mean())
                    row[f"usd_1k_{tier}"] = float(cell[f"usd_1k_{tier}"].mean())
                # Key gains & exact p-values
                tr_think = compute_pairwise_transition(cell, "qwen4_off", "qwen4_low", "raw", "raw", n_boot=500, seed=seed)
                tr_dm = compute_pairwise_transition(cell, "tdec_2b", "tdec_9b", "raw", "raw", n_boot=500, seed=seed)
                tr_cross = compute_pairwise_transition(cell, "tdec_9b", "qwen4_low", "raw", "raw", n_boot=500, seed=seed)
                row["thinking_gain_pp"] = tr_think["delta_err"] * 100.0
                row["thinking_gain_p"] = tr_think["p_value"]
                row["dm_upgrade_gain_pp"] = tr_dm["delta_err"] * 100.0
                row["dm_upgrade_gain_p"] = tr_dm["p_value"]
                row["cross_9b_to_low_pp"] = tr_cross["delta_err"] * 100.0
                row["cross_9b_to_low_p"] = tr_cross["p_value"]
                # Best tier (raw accuracy winner & cheapest within 0.5pp of best)
                raw_errs = {t: row[f"err_raw_{t}"] for t in PRIMARY_TIERS}
                best_err = min(raw_errs.values())
                row["best_raw_tier"] = min(PRIMARY_TIERS, key=lambda t: (raw_errs[t], row[f"usd_1k_{t}"]))
                row["cheapest_within_05pp"] = min(
                    [t for t in PRIMARY_TIERS if raw_errs[t] <= best_err + 0.005],
                    key=lambda t: row[f"usd_1k_{t}"],
                )
                two_dim_rows.append(row)

    two_dim_df = pd.DataFrame(two_dim_rows)
    if not two_dim_df.empty:
        two_dim_df["thinking_gain_fdr"] = benjamini_hochberg(two_dim_df["thinking_gain_p"].tolist())
        two_dim_df["dm_upgrade_gain_fdr"] = benjamini_hochberg(two_dim_df["dm_upgrade_gain_p"].tolist())
    two_dim_df.to_csv(out_dir / "two_dim_bins.csv", index=False)

    (out_dir / "bin_definitions.json").write_text(
        json.dumps(bin_defs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "n_total": int(len(df)),
        "n_single_metric_rows": int(len(single_metrics_df)),
        "n_single_trans_rows": int(len(single_trans_df)),
        "n_two_dim_cells": int(len(two_dim_df)),
        "n_corr_rows": int(len(corr_df)),
    }
