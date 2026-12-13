"""Stage 1 (§2.1) full development-set 1D & 2D bucketing study and persistent store builder.

Runs strictly offline without modifying or invoking `system/`.
Persists:
  - Zero-label reusable artifacts: `specs.json`, `assignments/<task>.parquet`, `observable_signatures.parquet`/`.csv`
  - Offline diagnostics: `scheme_metrics.parquet`/`.csv`, `bucket_profiles.parquet`/`.csv`,
    `cal_test_stability.csv`, `paired_predicates.csv`, `pruning_table.csv`, `pruning_summary.json`
  - Diagnostic plots: `figures/fig1_task_scheme_heatmap.png`, `figures/fig2_bucket_count_and_2d_tradeoff.png`,
    `figures/fig3_archetypes_and_direction.png`, `figures/fig4_portfolio_pruning.png`
  - Integrity & provenance: `manifest.json`, `SHA256SUMS`
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from .partition_store import (
    SCHEMA_VERSION,
    PartitionStore,
    PrecomputedSplitGrouping,
    apply_spec,
    canonical_1d_id,
    canonical_2d_id,
    encode_unique_bge_m3_multi_gpu,
    extract_pair_texts_for_bge,
    fit_1d_spec,
    fit_2d_spec,
    sha256_file,
    wrap_e16_1d_spec,
)
from .plot import BLUE, GOLD, GREY, INK, RED, STYLE, TEAL, guide, panels, save

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).resolve().parent / "partitions.yaml"

TASK_LABELS = {
    "movie_positive": "Movie (+)",
    "movie_negative": "Movie (−)",
    "fever_supports": "FEVER (sup)",
    "fever_refutes": "FEVER (ref)",
    "enron_entity": "Enron (ent)",
    "enron_pipeline": "Enron (pipe)",
    "enron_nonnews": "Enron (nonnews)*",
    "rotowire_points20": "RotoWire*",
    "esci_exact": "ESCI",
    "biodex_reaction": "BioDEX (250)",
    "semceb_Q000": "Q000 (cal)",
    "semceb_Q010": "Q010",
    "semceb_Q023": "Q023",
    "semceb_Q044": "Q044",
    "semceb_Q047": "Q047 (cal)",
    "semceb_Q063": "Q063",
    "semceb_Q064": "Q064",
    "semceb_Q068": "Q068",
    "semceb_Q070": "Q070",
    "semceb_Q071": "Q071 (cal)",
    "semceb_Q072": "Q072",
    "semceb_Q083": "Q083",
}


# ---------------------------------------------------------------------------
# Offline Statistical Metrics (Truth-Side Only)
# ---------------------------------------------------------------------------

def between_bucket_v_share(y: np.ndarray, buckets: np.ndarray) -> float:
    tot_var = float(np.var(y))
    if tot_var < 1e-12 or len(y) == 0:
        return 0.0
    mu = float(np.mean(y))
    n = len(y)
    b_var = 0.0
    for b in np.unique(buckets):
        m = buckets == b
        if m.any():
            b_var += (int(m.sum()) / n) * (float(y[m].mean()) - mu) ** 2
    return float(b_var / tot_var)


def random_v_share_control(
    y: np.ndarray,
    bucket_counts: tuple[int, ...],
    *,
    n_rep: int,
    seed: int,
    q: float = 0.975,
) -> tuple[float, float]:
    """Vectorized 200x matched-size random partition control on labeled items."""
    n = len(y)
    if len(bucket_counts) <= 1 or n <= 1:
        return 0.0, 0.0
    tot_var = float(np.var(y))
    if tot_var < 1e-12:
        return 0.0, 0.0
    mu = float(np.mean(y))
    rng = np.random.default_rng(seed)
    vs = np.empty(n_rep, dtype=np.float64)
    for r_i in range(n_rep):
        perm_y = y[rng.permutation(n)]
        pos = 0
        b_var = 0.0
        for c in bucket_counts:
            if c > 0:
                sl = perm_y[pos : pos + c]
                pos += c
                b_var += (c / n) * (float(sl.mean()) - mu) ** 2
        vs[r_i] = b_var / tot_var
    return float(np.mean(vs)), float(np.quantile(vs, q))


def classify_direction(rates: list[float], v_share: float, rand_q975: float) -> tuple[str, float]:
    clean = [r for r in rates if np.isfinite(r)]
    if len(clean) <= 1:
        return "single", 0.0
    spread = max(clean) - min(clean)
    x = np.arange(len(clean), dtype=float)
    y = np.asarray(clean, dtype=float)
    corr = float(np.corrcoef(x, y)[0, 1]) if np.std(y) > 1e-12 else 0.0
    if spread < 0.015 and v_share <= max(rand_q975, 1e-6):
        return "flat", corr
    diffs = np.diff(y)
    tol = max(0.005, 0.05 * spread)
    if np.all(diffs >= -tol) and clean[-1] > clean[0]:
        return "monotone_inc", corr
    if np.all(diffs <= tol) and clean[-1] < clean[0]:
        return "monotone_dec", corr
    return "non_monotone", corr


# ---------------------------------------------------------------------------
# Data Loading & Split Isolation Checks
# ---------------------------------------------------------------------------

def load_all_development_tasks(cfg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, pd.DataFrame], dict[str, Any]]:
    sl = import_module("experiments.e17-operator-structure.src.slices")
    e17_cfg = sl.load_config(REPO_ROOT / cfg["e17_config"])
    sl.check_protocol(e17_cfg)

    # Assert forbidden confirmation manifests are never touched
    for forb in e17_cfg["paths"].get("forbidden", []):
        assert "sealed_fresh_holdout" in forb

    e16_bucket_defs = sl.load_bucket_definitions(e17_cfg)
    tasks_meta = sl.load_e16_tasks(e17_cfg)
    entity_parquets = cfg["splits"]["entity_split_parquets"]

    frames: dict[str, pd.DataFrame] = {}
    for meta in tasks_meta:
        tid = meta["id"]
        frame = sl.load_task_frame(e17_cfg, meta).copy()
        if tid in entity_parquets:
            ep = pd.read_parquet(REPO_ROOT / entity_parquets[tid], columns=["candidate_id", "split"])
            assert ep["candidate_id"].is_unique
            split_map = dict(zip(ep["candidate_id"].astype(str), ep["split"].astype(str)))
            frame = frame[frame["candidate_id"].astype(str).isin(split_map)].copy()
            frame["split"] = frame["candidate_id"].astype(str).map(split_map)
            frame = frame.reset_index(drop=True)
            # Assert strict entity disjointness between cal and test
            cal_f = frame[frame["split"] == "cal"]
            tst_f = frame[frame["split"] == "test"]
            cal_ents = set(cal_f["left_doc_id"].astype(str)) | set(cal_f["right_doc_id"].astype(str))
            tst_ents = set(tst_f["left_doc_id"].astype(str)) | set(tst_f["right_doc_id"].astype(str))
            if cal_ents & tst_ents:
                raise AssertionError(f"{tid}: entity overlap between cal and test: {len(cal_ents & tst_ents)}")

        feat_df = sl.load_task_features(e17_cfg, tid)
        feat_cols = [c for c in feat_df.columns if c not in ("source_candidate_key", "split")]
        merged = frame.merge(feat_df[feat_cols], on="candidate_id", validate="one_to_one", how="inner")
        if len(merged) != len(frame):
            raise AssertionError(f"{tid}: feature merge lost candidates ({len(merged)} vs {len(frame)})")

        # Verify zero candidate overlap when both splits exist
        if set(merged["split"].unique()) == {"cal", "test"}:
            c_keys = set(merged.loc[merged["split"] == "cal", "source_candidate_key"])
            t_keys = set(merged.loc[merged["split"] == "test", "source_candidate_key"])
            if c_keys & t_keys:
                raise AssertionError(f"{tid}: source_candidate_key overlap between cal and test")
        frames[tid] = merged

    # Verify Table 1 test domain total = 84,622 (83,992 labeled)
    cal_only = set(cfg["splits"]["cal_only_tasks"])
    eval_test_n = sum(int((frames[m["id"]]["split"] == "test").sum()) for m in tasks_meta if m["id"] not in cal_only)
    eval_test_known = sum(
        int(frames[m["id"]].loc[frames[m["id"]]["split"] == "test", "label"].notna().sum())
        for m in tasks_meta
        if m["id"] not in cal_only
    )
    if eval_test_n != 84622 or eval_test_known != 83992:
        raise AssertionError(f"Development test domain mismatch: got N={eval_test_n}, known={eval_test_known}")

    return e17_cfg, tasks_meta, frames, e16_bucket_defs


# ---------------------------------------------------------------------------
# Dual-GPU BGE-M3 Verification & Throughput Ledger
# ---------------------------------------------------------------------------

def run_bge_m3_dual_gpu_verification(
    cfg: dict[str, Any],
    tasks_meta: list[dict[str, Any]],
    frames: dict[str, pd.DataFrame],
    *,
    gpus: list[int],
    mode: str,
) -> dict[str, Any]:
    e16_summary_path = REPO_ROOT / "runs/e16-bucket-criteria/active_e02_semceb/features/feature_cost_summary.json"
    e16_summary = json.loads(e16_summary_path.read_text(encoding="utf-8"))

    if mode == "skip":
        return {"mode": "skip", "e16_single_gpu_reference": e16_summary}

    selected_meta = tasks_meta
    if mode == "sample":
        keep = {"movie_positive", "fever_supports", "enron_entity", "biodex_reaction", "semceb_Q068", "semceb_Q070"}
        selected_meta = [m for m in tasks_meta if m["id"] in keep]

    task_pairs: dict[str, tuple[list[str], list[str]]] = {}
    all_texts: list[str] = []
    for meta in selected_meta:
        tid = meta["id"]
        df = frames[tid]
        q_lex, d_lex = extract_pair_texts_for_bge(meta, df)
        task_pairs[tid] = (q_lex, d_lex)
        all_texts.extend(q_lex)
        all_texts.extend(d_lex)

    model_dir = Path(cfg["bge_m3"]["model_dir"])
    py_raw = Path(cfg["bge_m3"]["python_bin"])
    py_bin = py_raw if py_raw.is_absolute() else (REPO_ROOT / py_raw)
    print(f"[BGE-M3] Encoding deduplicated texts ({mode}) across GPUs {gpus} from {model_dir} ...", flush=True)
    emb_map, gpu_stats = encode_unique_bge_m3_multi_gpu(
        all_texts,
        model_dir=model_dir,
        gpus=gpus,
        python_bin=py_bin,
        max_length=int(cfg["bge_m3"]["max_length"]),
        batch_size=int(cfg["bge_m3"]["batch_size"]),
    )

    per_task_check = []
    max_diff_all = 0.0
    for meta in selected_meta:
        tid = meta["id"]
        df = frames[tid]
        q_lex, d_lex = task_pairs[tid]
        q_mat = np.stack([emb_map[q] for q in q_lex], axis=0)
        d_mat = np.stack([emb_map[d] for d in d_lex], axis=0)
        recomputed = np.sum(q_mat * d_mat, axis=1).astype(np.float32)
        frozen = df["bge_m3_cos"].to_numpy(dtype=np.float32)
        abs_diff = np.abs(recomputed - frozen)
        max_d = float(abs_diff.max())
        mean_d = float(abs_diff.mean())
        corr = float(np.corrcoef(recomputed, frozen)[0, 1]) if np.std(frozen) > 1e-12 else 1.0
        max_diff_all = max(max_diff_all, max_d)
        if corr < 0.9995 or max_d > 0.02:
            raise AssertionError(f"BGE-M3 reproducibility check failed on {tid}: corr={corr:.6f}, max_diff={max_d:.6f}")
        uniq_n = len(set(q_lex) | set(d_lex))
        per_task_check.append({
            "task_id": tid,
            "n_items": len(df),
            "unique_texts": uniq_n,
            "pearson_r": round(corr, 6),
            "mean_abs_diff": round(mean_d, 6),
            "max_abs_diff": round(max_d, 6),
        })

    print(
        f"[BGE-M3] Verified {len(per_task_check)} tasks ({gpu_stats['n_unique']:,} unique texts) on GPUs {gpus} "
        f"in {gpu_stats['wall_sec']:.2f}s wall ({gpu_stats['total_encode_card_sec']:.2f} encode card-sec) | max_diff={max_diff_all:.5f}",
        flush=True,
    )
    return {
        "mode": mode,
        "dual_gpu_run": gpu_stats,
        "max_abs_diff_vs_e16": round(max_diff_all, 6),
        "per_task_verification": per_task_check,
        "e16_single_gpu_reference": {
            "total_bge_m3_gpu_card_sec": e16_summary["total_bge_m3_gpu_card_sec"],
            "total_cpu_lexical_sec": e16_summary["total_cpu_lexical_sec"],
            "by_task": e16_summary["by_task"],
        },
    }


def check_gpu_memory_clean(gpus: list[int]) -> list[dict[str, Any]]:
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
        check=True,
        capture_output=True,
        text=True,
    )
    status = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        idx = int(parts[0])
        if idx in gpus:
            status.append({
                "gpu": idx,
                "memory_used_mib": int(parts[1]),
                "memory_total_mib": int(parts[2]),
                "utilization_pct": int(parts[3]),
            })
    return status


# ---------------------------------------------------------------------------
# Candidate Scheme Enumeration & Spec Building
# ---------------------------------------------------------------------------

def build_scheme_catalog(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    catalog: list[dict[str, Any]] = [
        {"scheme_id": "single__all__b1", "kind": "single", "family_tag": "single", "n_requested": 1}
    ]
    for feat, variants in cfg["features_1d"].items():
        for var in variants:
            for b in cfg["bucket_counts_1d"]:
                catalog.append({
                    "scheme_id": canonical_1d_id(feat, var, int(b)),
                    "kind": "1d",
                    "feature": feat,
                    "variant": var,
                    "n_requested": int(b),
                    "family_tag": feat,
                })
    for pair in cfg["features_2d"]:
        f1, v1, f2, v2 = pair["feat1"], pair["var1"], pair["feat2"], pair["var2"]
        for b1, b2 in pair["grids"]:
            catalog.append({
                "scheme_id": canonical_2d_id(f1, f2, int(b1), int(b2)),
                "kind": "2d",
                "feat1": f1,
                "var1": v1,
                "feat2": f2,
                "var2": v2,
                "b1": int(b1),
                "b2": int(b2),
                "n_requested": int(b1) * int(b2),
                "family_tag": f"2d:{f1}_x_{f2}",
            })
    return catalog


def build_specs_for_scope(
    df_fit: pd.DataFrame,
    *,
    is_external: bool,
    e16_task_defs: dict[str, Any] | None,
    scheme_catalog: list[dict[str, Any]],
    fit_cfg: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Build all 53 scheme specs on `df_fit` (external: `cal`; SemCEB: unlabeled split self-quantiles)."""
    n_fit = len(df_fit)
    groups_fit = df_fit["group_id"].astype(str).to_numpy()
    n_groups_fit = len(np.unique(groups_fit))
    specs: dict[str, dict[str, Any]] = {}

    specs["single__all__b1"] = {
        "kind": "single",
        "status": "ok",
        "degenerate_reason": None,
        "n_requested_buckets": 1,
        "n_actual_buckets": 1,
        "fit_source": "constant_single",
        "merges": 0,
    }

    # 1. Fit 1D specs
    for entry in scheme_catalog:
        if entry["kind"] != "1d":
            continue
        sid = entry["scheme_id"]
        feat = entry["feature"]
        var = entry["variant"]
        b = int(entry["n_requested"])

        if is_external:
            e16_key = f"{feat}__{var}__k{b}"
            if b in (2, 3, 4) and e16_task_defs and e16_key in e16_task_defs:
                specs[sid] = wrap_e16_1d_spec(e16_task_defs[e16_key], feature=feat, variant=var, n_buckets=b)
                continue
            if b <= 4:
                min_it = int(fit_cfg["e16_min_items"])
                min_gr = int(fit_cfg["e16_min_groups"])
            else:
                min_it = min(int(fit_cfg["e16_min_items"]), max(int(fit_cfg["fine_min_items_floor"]), n_fit // (2 * b)))
                min_gr = min(int(fit_cfg["e16_min_groups"]), max(int(fit_cfg["fine_min_groups_floor"]), n_groups_fit // (2 * b)))
            specs[sid] = fit_1d_spec(
                df_fit[feat].to_numpy(dtype=float),
                groups_fit,
                feature=feat,
                n_buckets=b,
                variant=var,
                min_items=min_it,
                min_groups=min_gr,
                zero_min_share=float(fit_cfg["zero_min_share"]),
                fit_source="cal_fitted",
            )
        else:
            # SemCEB: unlabeled self-quantiles (matches density.py)
            specs[sid] = fit_1d_spec(
                df_fit[feat].to_numpy(dtype=float),
                None,
                feature=feat,
                n_buckets=b,
                variant=var,
                min_items=1,
                min_groups=1,
                zero_min_share=0.0,
                fit_source="unlabeled_self_quantile",
            )

    # 2. Fit 2D specs from marginal 1D specs
    for entry in scheme_catalog:
        if entry["kind"] != "2d":
            continue
        sid = entry["scheme_id"]
        f1, v1, f2, v2 = entry["feat1"], entry["var1"], entry["feat2"], entry["var2"]
        b1, b2 = int(entry["b1"]), int(entry["b2"])

        if is_external and sid == "total_char_len_x_bm25__2x2" and e16_task_defs and sid in e16_task_defs:
            e2 = e16_task_defs[sid]
            s1 = wrap_e16_1d_spec(e2["spec1"], feature=f1, variant="quantile", n_buckets=2)
            s2 = wrap_e16_1d_spec(e2["spec2"], feature=f2, variant=e2["spec2"].get("variant", v2), n_buckets=2)
            cell_min = min(80, max(int(fit_cfg["cell_2d_min_items_floor"]), n_fit // (2 * b1 * b2)))
            specs[sid] = fit_2d_spec(df_fit, s1, s2, grid_shape=(b1, b2), cell_min_items=cell_min, fit_source="e16_frozen_cal")
            continue

        s1_id = canonical_1d_id(f1, v1, b1)
        s2_id = canonical_1d_id(f2, v2, b2)
        s1 = specs[s1_id]
        s2 = specs[s2_id]
        if s2.get("status") != "ok" and v2 == "zero_bucket_then_quantile":
            alt_id = canonical_1d_id(f2, "quantile", b2)
            if specs.get(alt_id, {}).get("status") == "ok":
                s2 = specs[alt_id]

        if is_external:
            cell_min = min(80, max(int(fit_cfg["cell_2d_min_items_floor"]), n_fit // (2 * b1 * b2)))
            f_src = "cal_fitted"
        else:
            cell_min = max(8, n_fit // (4 * b1 * b2))
            f_src = "unlabeled_self_quantile"
        specs[sid] = fit_2d_spec(df_fit, s1, s2, grid_shape=(b1, b2), cell_min_items=cell_min, fit_source=f_src)

    return specs


# ---------------------------------------------------------------------------
# Observable Zero-Label Signatures
# ---------------------------------------------------------------------------

def compute_observable_signature(
    meta: dict[str, Any],
    df_split: pd.DataFrame,
    split_name: str,
    sides: dict[str, Any],
    e16_cost_by_task: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    n = len(df_split)
    row: dict[str, Any] = {
        "task_id": meta["id"],
        "split": split_name,
        "op": meta["op"],
        "role": meta["role"],
        "family": meta["family"],
        "n_candidates": n,
        "n_unique_groups": int(df_split["group_id"].nunique()),
        "short_member_side": bool(sides["short_member_side"]),
        "member_side_ratio": float(sides["member_side_ratio"]) if sides.get("member_side_ratio") is not None else float("nan"),
    }
    if meta["op"] == "join":
        g_sizes = df_split.groupby("group_id").size().to_numpy(dtype=float)
        row["shared_fanout_mean"] = round(float(g_sizes.mean()), 3)
        row["shared_fanout_p50"] = round(float(np.median(g_sizes)), 3)
        row["shared_fanout_p90"] = round(float(np.quantile(g_sizes, 0.90)), 3)
    else:
        row["shared_fanout_mean"] = 1.0
        row["shared_fanout_p50"] = 1.0
        row["shared_fanout_p90"] = 1.0

    for feat in ["bge_m3_cos", "bm25", "keyword_overlap", "tfidf_cos", "total_char_len"]:
        arr = df_split[feat].to_numpy(dtype=float)
        arr = arr[np.isfinite(arr)]
        q25, q50, q75 = np.quantile(arr, [0.25, 0.50, 0.75])
        row[f"{feat}__zero_share"] = round(float((arr <= 0.0).mean()), 5)
        row[f"{feat}__mean"] = round(float(arr.mean()), 5)
        row[f"{feat}__std"] = round(float(arr.std()), 5)
        row[f"{feat}__iqr"] = round(float(q75 - q25), 5)
        row[f"{feat}__p50"] = round(float(q50), 5)

    c_rec = e16_cost_by_task.get(meta["id"], {})
    scale = n / max(1, int(c_rec.get("n_items", n)))
    row["est_cpu_lexical_sec"] = round(float(c_rec.get("cpu_lexical_sec", 0.0)) * scale, 4)
    row["est_bge_m3_single_gpu_sec"] = round(float(c_rec.get("bge_m3_gpu_card_sec", 0.0)) * scale, 4)
    row["bge_m3_reuse_ratio"] = float(c_rec.get("bge_m3_reuse_ratio", 1.0))
    return row


# ---------------------------------------------------------------------------
# Pruning & Portfolio Dominance Analysis
# ---------------------------------------------------------------------------

def build_pruning_analysis(metrics_df: pd.DataFrame, cal_only_tasks: set[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    # Primary evaluation domain: 19 test tasks, with complete-label subset (17 tasks) highlighted
    tst = metrics_df[(metrics_df["split"] == "test") & (~metrics_df["task_id"].isin(cal_only_tasks)) & (metrics_df["status"] == "ok")].copy()
    tst_k8 = tst[tst["k"] == 8].copy()
    complete_tasks = sorted(tst_k8.loc[tst_k8["label_coverage"] == 1.0, "task_id"].unique())
    partial_tasks = sorted(tst_k8.loc[tst_k8["label_coverage"] < 1.0, "task_id"].unique())

    # 1. Per-scheme summary across the 17 complete-label evaluation tasks (k=8 & k=4)
    comp_k8 = tst_k8[tst_k8["task_id"].isin(complete_tasks)].copy()
    comp_k4 = tst[(tst["k"] == 4) & (tst["task_id"].isin(complete_tasks))].copy()

    # Compute deltas relative to single__all__b1 per (task_id, k)
    base_k8 = comp_k8[comp_k8["scheme_id"] == "single__all__b1"].set_index("task_id")
    base_k4 = comp_k4[comp_k4["scheme_id"] == "single__all__b1"].set_index("task_id")

    for df_k, base_k in ((comp_k8, base_k8), (comp_k4, base_k4)):
        df_k["s1_call_saving_vs_single"] = df_k["task_id"].map(base_k["ideal_s1_call_ratio"]) - df_k["ideal_s1_call_ratio"]
        df_k["s2_call_saving_vs_single"] = df_k["task_id"].map(base_k["ideal_s2_call_ratio"]) - df_k["ideal_s2_call_ratio"]
        df_k["skip_empty_gain_vs_single"] = df_k["skip_empty_rate"] - df_k["task_id"].map(base_k["skip_empty_rate"])
        df_k["skip_single_gain_vs_single"] = df_k["skip_single_rate"] - df_k["task_id"].map(base_k["skip_single_rate"])

    scheme_rows = []
    for sid, grp8 in comp_k8.groupby("scheme_id"):
        grp4 = comp_k4[comp_k4["scheme_id"] == sid]
        first = grp8.iloc[0]
        scheme_rows.append({
            "scheme_id": sid,
            "kind": first["kind"],
            "family_tag": first["family_tag"],
            "n_requested_buckets": int(first["n_requested_buckets"]),
            "n_valid_complete_tasks": len(grp8),
            "mean_actual_buckets": round(float(grp8["n_actual_buckets"].mean()), 2),
            "mean_v_share": round(float(grp8["v_share"].mean()), 4),
            "median_v_share": round(float(grp8["v_share"].median()), 4),
            "n_beats_random_975": int(grp8["beats_random_975"].sum()),
            "n_passes_strong_010": int(grp8["passes_strong_010"].sum()),
            "mean_s1_saving_vs_single_k8": round(float(grp8["s1_call_saving_vs_single"].mean()), 4),
            "mean_s2_saving_vs_single_k8": round(float(grp8["s2_call_saving_vs_single"].mean()), 4),
            "mean_s1_saving_vs_single_k4": round(float(grp4["s1_call_saving_vs_single"].mean()), 4),
            "mean_s2_saving_vs_single_k4": round(float(grp4["s2_call_saving_vs_single"].mean()), 4),
            "mean_ideal_s1_ratio_k8": round(float(grp8["ideal_s1_call_ratio"].mean()), 4),
            "mean_ideal_s2_ratio_k8": round(float(grp8["ideal_s2_call_ratio"].mean()), 4),
            "mean_tail_share_k8": round(float(grp8["tail_item_share"].mean()), 4),
            "tasks_with_small_lt8_k8": int((grp8["small_buckets_lt8"] > 0).sum()),
            "mean_small_lt8_share_k8": round(float(grp8["small_bucket_item_share"].mean()), 4),
            "tasks_with_unprobed_lt4_k8": int((grp8["unprobed_buckets_lt4"] > 0).sum()),
        })
    pruning_table = pd.DataFrame(scheme_rows).sort_values(["mean_v_share", "mean_s1_saving_vs_single_k8"], ascending=False).reset_index(drop=True)

    # 2. Incremental candidate-portfolio saturation analysis at B=4 vs +2D (2x2) and all 53 schemes
    portfolios = [
        ("Plan_A_bge4", ["single__all__b1", "bge_m3_cos__quantile__b4"], 5.04, 9.8),
        ("Plan_B_bge_bm25_4", ["single__all__b1", "bge_m3_cos__quantile__b4", "bm25__zero_quantile__b4", "bm25__quantile__b4"], 15.59, 29.8),
        (
            "Plan_C_bge_bm25_kw_4",
            [
                "single__all__b1",
                "bge_m3_cos__quantile__b4",
                "bm25__zero_quantile__b4",
                "bm25__quantile__b4",
                "keyword_overlap__zero_quantile__b4",
                "keyword_overlap__quantile__b4",
            ],
            19.13,
            36.4,
        ),
        (
            "Plan_D_plus_len_4",
            [
                "single__all__b1",
                "bge_m3_cos__quantile__b4",
                "bm25__zero_quantile__b4",
                "bm25__quantile__b4",
                "keyword_overlap__zero_quantile__b4",
                "keyword_overlap__quantile__b4",
                "total_char_len__quantile__b4",
            ],
            23.98,
            45.8,
        ),
        (
            "Plan_E_all_1d_4",
            [
                "single__all__b1",
                "bge_m3_cos__quantile__b4",
                "bm25__zero_quantile__b4",
                "bm25__quantile__b4",
                "keyword_overlap__zero_quantile__b4",
                "keyword_overlap__quantile__b4",
                "total_char_len__quantile__b4",
                "tfidf_cos__zero_quantile__b4",
                "tfidf_cos__quantile__b4",
            ],
            29.30,
            55.8,
        ),
        (
            "Plan_C_plus_2d_2x2",
            [
                "single__all__b1",
                "bge_m3_cos__quantile__b4",
                "bm25__zero_quantile__b4",
                "bm25__quantile__b4",
                "keyword_overlap__zero_quantile__b4",
                "keyword_overlap__quantile__b4",
                "bge_m3_cos_x_bm25__2x2",
                "bge_m3_cos_x_keyword_overlap__2x2",
                "total_char_len_x_bge_m3_cos__2x2",
                "total_char_len_x_bm25__2x2",
            ],
            38.5,
            73.0,
        ),
        ("All_53_Grid_UpperBound", sorted(comp_k8["scheme_id"].unique()), None, None),
    ]

    # Note: for Plan B/C/E, on each task pick the canonical variant (zero_quantile if available else quantile) so each feature counts once!
    def _filter_canonical_one_per_feature(sub: pd.DataFrame, allowed: list[str]) -> pd.DataFrame:
        cand = sub[sub["scheme_id"].isin(allowed)].copy()
        # If both zero_quantile and quantile of the same feature & B are present, prefer zero_quantile
        drop_ids = set()
        present = set(cand["scheme_id"])
        for feat in ("bm25", "keyword_overlap", "tfidf_cos"):
            zq = f"{feat}__zero_quantile__b4"
            qq = f"{feat}__quantile__b4"
            if zq in present and qq in present:
                drop_ids.add(qq)
        return cand[~cand["scheme_id"].isin(drop_ids)]

    full_oracle_vs = comp_k8.groupby("task_id")["v_share"].max()
    full_oracle_s1_save = comp_k8.groupby("task_id")["s1_call_saving_vs_single"].max()
    full_oracle_s2_save = comp_k8.groupby("task_id")["s2_call_saving_vs_single"].max()

    portfolio_records = []
    for pname, allowed, ch_test, ch_all in portfolios:
        if pname == "All_53_Grid_UpperBound":
            sub = comp_k8
        else:
            sub = _filter_canonical_one_per_feature(comp_k8, allowed)
        best_vs = sub.groupby("task_id")["v_share"].max().reindex(complete_tasks).fillna(0.0)
        best_s1 = sub.groupby("task_id")["s1_call_saving_vs_single"].max().reindex(complete_tasks).fillna(0.0)
        best_s2 = sub.groupby("task_id")["s2_call_saving_vs_single"].max().reindex(complete_tasks).fillna(0.0)
        portfolio_records.append({
            "portfolio": pname,
            "est_test_gpu_card_hours": ch_test,
            "est_test_plus_cal_gpu_card_hours": ch_all,
            "mean_best_v_share": round(float(best_vs.mean()), 4),
            "retained_share_of_grid_v_share": round(float(best_vs.sum() / max(1e-9, full_oracle_vs.sum())), 4),
            "mean_best_s1_call_saving_k8": round(float(best_s1.mean()), 4),
            "retained_share_of_grid_s1_saving": round(float(best_s1.sum() / max(1e-9, full_oracle_s1_save.sum())), 4),
            "mean_best_s2_call_saving_k8": round(float(best_s2.mean()), 4),
            "retained_share_of_grid_s2_saving": round(float(best_s2.sum() / max(1e-9, full_oracle_s2_save.sum())), 4),
        })

    # 3. Variant contrast: zero_quantile vs quantile across lexical features at B=4
    variant_contrasts = []
    for feat in ("bm25", "keyword_overlap", "tfidf_cos"):
        zq_df = comp_k8[comp_k8["scheme_id"] == f"{feat}__zero_quantile__b4"].set_index("task_id")
        qq_df = comp_k8[comp_k8["scheme_id"] == f"{feat}__quantile__b4"].set_index("task_id")
        both = sorted(set(zq_df.index) & set(qq_df.index))
        only_zq = sorted(set(zq_df.index) - set(qq_df.index))
        only_qq = sorted(set(qq_df.index) - set(zq_df.index))
        variant_contrasts.append({
            "feature": feat,
            "tasks_both_valid": len(both),
            "tasks_only_zero_quantile_valid": only_zq,
            "tasks_only_quantile_valid": only_qq,
            "mean_v_share_diff_zero_minus_quantile_on_both": round(
                float((zq_df.loc[both, "v_share"] - qq_df.loc[both, "v_share"]).mean()) if both else 0.0, 5
            ),
            "mean_s1_saving_diff_zero_minus_quantile_on_both": round(
                float((zq_df.loc[both, "s1_call_saving_vs_single"] - qq_df.loc[both, "s1_call_saving_vs_single"]).mean()) if both else 0.0, 5
            ),
        })

    # 4. Per-task winners under Plan C vs All-53 Grid
    plan_c_sub = _filter_canonical_one_per_feature(comp_k8, portfolios[2][1])
    per_task_winners = []
    for tid in complete_tasks:
        t_all = comp_k8[comp_k8["task_id"] == tid].sort_values(["v_share", "s1_call_saving_vs_single"], ascending=False)
        t_pc = plan_c_sub[plan_c_sub["task_id"] == tid].sort_values(["v_share", "s1_call_saving_vs_single"], ascending=False)
        top_all = t_all.iloc[0]
        top_pc = t_pc.iloc[0]
        top_s1_all = comp_k8[comp_k8["task_id"] == tid].sort_values("s1_call_saving_vs_single", ascending=False).iloc[0]
        top_s1_pc = plan_c_sub[plan_c_sub["task_id"] == tid].sort_values("s1_call_saving_vs_single", ascending=False).iloc[0]
        per_task_winners.append({
            "task_id": tid,
            "pos_rate": round(float(top_pc["pos_rate"]), 4),
            "plan_c_best_v_share_scheme": str(top_pc["scheme_id"]),
            "plan_c_v_share": round(float(top_pc["v_share"]), 4),
            "grid53_best_v_share_scheme": str(top_all["scheme_id"]),
            "grid53_v_share": round(float(top_all["v_share"]), 4),
            "plan_c_best_s1_saving_scheme": str(top_s1_pc["scheme_id"]),
            "plan_c_s1_saving_k8": round(float(top_s1_pc["s1_call_saving_vs_single"]), 4),
            "grid53_best_s1_saving_scheme": str(top_s1_all["scheme_id"]),
            "grid53_s1_saving_k8": round(float(top_s1_all["s1_call_saving_vs_single"]), 4),
        })

    summary = {
        "complete_eval_tasks": complete_tasks,
        "partial_label_eval_tasks": partial_tasks,
        "portfolios": portfolio_records,
        "lexical_variant_contrasts_b4": variant_contrasts,
        "per_task_plan_c_vs_grid53": per_task_winners,
    }
    return pruning_table, summary


# ---------------------------------------------------------------------------
# Diagnostic Figures
# ---------------------------------------------------------------------------

def render_figures(
    dest: Path,
    metrics_df: pd.DataFrame,
    profiles_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    pruning_summary: dict[str, Any],
    cal_only_tasks: set[str],
) -> list[str]:
    written: list[str] = []
    with mpl.rc_context(STYLE):
        tst8 = metrics_df[(metrics_df["split"] == "test") & (~metrics_df["task_id"].isin(cal_only_tasks)) & (metrics_df["k"] == 8)].copy()
        base8 = tst8[tst8["scheme_id"] == "single__all__b1"].set_index("task_id")
        tst8["s1_save"] = tst8["task_id"].map(base8["ideal_s1_call_ratio"]) - tst8["ideal_s1_call_ratio"]
        tst8["s2_save"] = tst8["task_id"].map(base8["ideal_s2_call_ratio"]) - tst8["ideal_s2_call_ratio"]

        # ---------------- Fig 1: Task x Scheme Heatmap (1D B=4 + 2D 2x2) ----------------
        task_order = [
            "movie_positive", "movie_negative", "fever_supports", "fever_refutes",
            "enron_entity", "enron_pipeline", "esci_exact", "biodex_reaction",
            "rotowire_points20", "enron_nonnews",
            "semceb_Q010", "semceb_Q023", "semceb_Q044", "semceb_Q063",
            "semceb_Q064", "semceb_Q068", "semceb_Q070", "semceb_Q072", "semceb_Q083",
        ]
        cols_show = [
            ("bge_m3_cos__quantile__b4", "BGE-M3\n(4桶)"),
            ("bm25__zero_quantile__b4", "BM25\n(零桶4)"),
            ("keyword_overlap__zero_quantile__b4", "关键词\n(零桶4)"),
            ("tfidf_cos__zero_quantile__b4", "TF-IDF\n(零桶4)"),
            ("total_char_len__quantile__b4", "总长度\n(4桶)"),
            ("total_char_len_x_bge_m3_cos__2x2", "长度×BGE\n(2×2)"),
            ("total_char_len_x_bm25__2x2", "长度×BM25\n(2×2)"),
            ("bge_m3_cos_x_bm25__2x2", "BGE×BM25\n(2×2)"),
            ("bge_m3_cos_x_keyword_overlap__2x2", "BGE×关键词\n(2×2)"),
        ]

        # Fallback to pure quantile in display if zero_quantile had no zeros on that task
        def _lookup_cell(tid: str, sid: str) -> pd.Series | None:
            m = tst8[(tst8["task_id"] == tid) & (tst8["scheme_id"] == sid) & (tst8["status"] == "ok")]
            if len(m) == 0 and "__zero_quantile__" in sid:
                alt = sid.replace("__zero_quantile__", "__quantile__")
                m = tst8[(tst8["task_id"] == tid) & (tst8["scheme_id"] == alt) & (tst8["status"] == "ok")]
            return m.iloc[0] if len(m) > 0 else None

        mat_vs = np.full((len(task_order), len(cols_show)), np.nan)
        mat_s1 = np.full((len(task_order), len(cols_show)), np.nan)
        mat_beat = np.zeros((len(task_order), len(cols_show)), dtype=bool)

        for r_i, tid in enumerate(task_order):
            for c_i, (sid, _) in enumerate(cols_show):
                rec = _lookup_cell(tid, sid)
                if rec is not None:
                    mat_vs[r_i, c_i] = float(rec["v_share"])
                    mat_s1[r_i, c_i] = float(rec["s1_save"]) * 100.0
                    mat_beat[r_i, c_i] = bool(rec["beats_random_975"])

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 8.2), sharey=True)
        fig.subplots_adjust(left=0.11, right=0.98, bottom=0.12, top=0.88, wspace=0.12)
        im1 = ax1.imshow(np.nan_to_num(mat_vs, nan=0.0), aspect="auto", cmap="Blues", vmin=0.0, vmax=0.28)
        im2 = ax2.imshow(np.nan_to_num(mat_s1, nan=0.0), aspect="auto", cmap="YlGnBu", vmin=-1.0, vmax=12.0)

        for c_i in range(len(cols_show)):
            for r_i in range(len(task_order)):
                v1 = mat_vs[r_i, c_i]
                if np.isnan(v1):
                    ax1.text(c_i, r_i, "—", ha="center", va="center", fontsize=8.5, color=GREY)
                else:
                    star = "*" if mat_beat[r_i, c_i] else ""
                    col1 = "white" if v1 >= 0.15 else INK
                    ax1.text(c_i, r_i, f"{v1:.2f}{star}", ha="center", va="center", fontsize=8.2, color=col1)
                v2 = mat_s1[r_i, c_i]
                if np.isnan(v2):
                    ax2.text(c_i, r_i, "—", ha="center", va="center", fontsize=8.5, color=GREY)
                else:
                    col2 = "white" if v2 >= 6.5 else INK
                    ax2.text(c_i, r_i, f"{v2:+.1f}%", ha="center", va="center", fontsize=8.2, color=col2)

        for ax, ttl in [
            (ax1, "A   桶间方差占比 V_share（* 超过 200 次随机桶 97.5% 分位）"),
            (ax2, "B   相对单桶的理想 S1 调用额外节省（%，k=8）"),
        ]:
            ax.set_title(ttl, loc="left", fontsize=12.5)
            ax.set_xticks(range(len(cols_show)))
            ax.set_xticklabels([lbl for _, lbl in cols_show], fontsize=9)
            ax.grid(False)
        ax1.set_yticks(range(len(task_order)))
        ax1.set_yticklabels([TASK_LABELS[t] for t in task_order], fontsize=9.5)
        fig.colorbar(im1, ax=ax1, fraction=0.028, pad=0.02)
        fig.colorbar(im2, ax=ax2, fraction=0.028, pad=0.02)
        save(fig, dest, "fig1_task_scheme_heatmap")
        written.append("fig1_task_scheme_heatmap.png")

        # ---------------- Fig 2: Bucket Count (2/3/4/6/8) & 2D Grid Trade-off ----------------
        comp_tasks = set(pruning_summary["complete_eval_tasks"])

        fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8))
        fig.subplots_adjust(left=0.06, right=0.98, bottom=0.18, top=0.83, wspace=0.26)
        b_vals = [2, 3, 4, 6, 8]
        series_defs = [
            ("BGE-M3 (1D)", [f"bge_m3_cos__quantile__b{b}" for b in b_vals], b_vals, BLUE, "o-"),
            ("BM25 零桶优先 (1D)", [f"bm25__zero_quantile__b{b}" for b in b_vals], b_vals, TEAL, "s-"),
            ("关键词 零桶优先 (1D)", [f"keyword_overlap__zero_quantile__b{b}" for b in b_vals], b_vals, GOLD, "^-"),
            ("TF-IDF 零桶优先 (1D)", [f"tfidf_cos__zero_quantile__b{b}" for b in b_vals], b_vals, GREY, "d--"),
            ("BGE×BM25 (2D 4/6/8)", ["bge_m3_cos_x_bm25__2x2", "bge_m3_cos_x_bm25__2x3", "bge_m3_cos_x_bm25__2x4"], [4, 6, 8], RED, "P-"),
        ]

        for label, sids, xs, color, style in series_defs:
            ys_vs, ys_save, ys_small = [], [], []
            for sid in sids:
                # Resolve zero_quantile -> quantile fallback per task
                vals_vs, vals_sv, vals_sm = [], [], []
                for tid in sorted(comp_tasks):
                    rec = _lookup_cell(tid, sid)
                    if rec is not None:
                        vals_vs.append(float(rec["v_share"]))
                        vals_sv.append(float(rec["s2_save"]) * 100.0)
                        vals_sm.append(float(rec["small_bucket_item_share"]) * 100.0)
                ys_vs.append(np.mean(vals_vs) if vals_vs else np.nan)
                ys_save.append(np.mean(vals_sv) if vals_sv else np.nan)
                ys_small.append(np.mean(vals_sm) if vals_sm else np.nan)
            axes[0].plot(xs, ys_vs, style, color=color, lw=2.2, label=label)
            axes[1].plot(xs, ys_save, style, color=color, lw=2.2, label=label)
            axes[2].plot(xs, ys_small, style, color=color, lw=2.2, label=label)

        for ax, ttl, yl in [
            (axes[0], "A   平均桶间方差占比 V_share", "17 个完整标签任务均值"),
            (axes[1], "B   理想 S2 相对单桶额外节省", "额外调用节省（%，k=8）"),
            (axes[2], "C   少于 8 组的小桶候选占比", "试探受限候选比例（%，k=8）"),
        ]:
            ax.set_title(ttl, loc="left", fontsize=12.5)
            ax.set_xticks(b_vals)
            ax.set_xlabel("请求桶数 B（含二维 2×2 / 2×3 / 2×4）")
            ax.set_ylabel(yl)
            ax.grid(axis="y", color="#e3e9ef")
        axes[0].legend(loc="upper left", fontsize=8.8)
        save(fig, dest, "fig2_bucket_count_and_2d_tradeoff")
        written.append("fig2_bucket_count_and_2d_tradeoff.png")

        # ---------------- Fig 3: Predicate Direction, Sparse & Non-Monotone Archetypes, Cal->Test ----------------
        fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.09, top=0.92, wspace=0.25, hspace=0.35)

        # Panel A: Movie fixed bucket vs recomputed negative score (test, BGE-M3 b4)
        ax = axes[0, 0]
        mv_pos = paired_df[(paired_df["split"] == "test") & (paired_df["anchor"] == "movie_positive") & (paired_df["scheme_id"] == "bge_m3_cos__quantile__b4")].sort_values("bucket_id")
        mv_neg = paired_df[(paired_df["split"] == "test") & (paired_df["anchor"] == "movie_negative") & (paired_df["scheme_id"] == "bge_m3_cos__quantile__b4")].sort_values("bucket_id")
        ax.plot(mv_pos["bucket_id"], mv_pos["anchor_pos_rate"] * 100, "o-", color=BLUE, lw=2.3, label="好评（好评词桶）")
        ax.plot(mv_pos["bucket_id"], mv_pos["other_label_in_anchor_bucket_rate"] * 100, "s--", color=RED, lw=2.3, label="差评（沿用好评桶）")
        ax.plot(mv_neg["bucket_id"], mv_neg["anchor_pos_rate"] * 100, "^-", color=TEAL, lw=2.3, label="差评（差评词新桶）")
        ax.set_title("A   Movie 互补谓词：固定桶翻转 vs 重算分数", loc="left", fontsize=12)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["b0", "b1", "b2", "b3"])
        ax.set_ylim(0, 100)
        ax.set_ylabel("桶内阳性率（%）")
        ax.grid(axis="y", color="#e3e9ef")
        ax.legend(fontsize=8.8)

        # Panel B: Non-monotone & reversed SemCEB queries (Q044, Q064, Q070)
        ax = axes[0, 1]
        for tid, sid, lbl, col, mk in [
            ("semceb_Q044", "keyword_overlap__zero_quantile__b4", "Q044 关键词（反向/低分高密）", RED, "s-"),
            ("semceb_Q064", "keyword_overlap__zero_quantile__b4", "Q064 关键词（非单调峰）", GOLD, "^-"),
            ("semceb_Q070", "bge_m3_cos__quantile__b4", "Q070 BGE-M3（正向单调）", BLUE, "o-"),
        ]:
            sub_p = profiles_df[(profiles_df["task_id"] == tid) & (profiles_df["split"] == "test") & (profiles_df["scheme_id"] == sid) & (profiles_df["k"] == 8)].sort_values("bucket_id")
            if len(sub_p) == 0 and "__zero_quantile__" in sid:
                sub_p = profiles_df[(profiles_df["task_id"] == tid) & (profiles_df["split"] == "test") & (profiles_df["scheme_id"] == sid.replace("__zero_quantile__", "__quantile__")) & (profiles_df["k"] == 8)].sort_values("bucket_id")
            ax.plot(sub_p["bucket_id"], sub_p["pos_rate"] * 100, mk, color=col, lw=2.3, label=lbl)
        ax.set_title("B   SemCEB 正向、反向与非单调桶序典型", loc="left", fontsize=12)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["b0", "b1", "b2", "b3"])
        ax.set_ylabel("桶内阳性率（%）")
        ax.grid(axis="y", color="#e3e9ef")
        ax.legend(fontsize=8.8)

        # Panel C: Sparse enrichment (Q068 BM25 vs BGE-M3; BioDEX BM25 vs BGE-M3)
        ax = axes[1, 0]
        for tid, sid, lbl, col, mk in [
            ("semceb_Q068", "bm25__zero_quantile__b4", "Q068 BM25（0.5%→11.3%）", TEAL, "s-"),
            ("semceb_Q068", "bge_m3_cos__quantile__b4", "Q068 BGE-M3（平坦 ~5%）", GREY, "o--"),
            ("biodex_reaction", "bm25__zero_quantile__b4", "BioDEX BM25（0.7%→6.7%）", GOLD, "^-"),
            ("biodex_reaction", "bge_m3_cos__quantile__b4", "BioDEX BGE-M3（平坦 ~2%）", BLUE, "d--"),
        ]:
            sub_p = profiles_df[(profiles_df["task_id"] == tid) & (profiles_df["split"] == "test") & (profiles_df["scheme_id"] == sid) & (profiles_df["k"] == 8)].sort_values("bucket_id")
            ax.plot(sub_p["bucket_id"], sub_p["pos_rate"] * 100, mk, color=col, lw=2.3, label=lbl)
        ax.set_title("C   稀疏任务富集：词法匹配拉开低密桶，语义向量失效", loc="left", fontsize=12)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["b0", "b1", "b2", "b3"])
        ax.set_ylabel("桶内阳性率（%）")
        ax.grid(axis="y", color="#e3e9ef")
        ax.legend(fontsize=8.8)

        # Panel D: cal -> test bucket positive rate stability on external tasks + Q064
        ax = axes[1, 1]
        for tid, sid, lbl, col in [
            ("fever_supports", "bge_m3_cos__quantile__b4", "FEVER supports (BGE)", BLUE),
            ("esci_exact", "bge_m3_cos__quantile__b4", "ESCI (BGE)", TEAL),
            ("enron_entity", "bm25__quantile__b4", "Enron entity (BM25)", RED),
            ("semceb_Q064", "keyword_overlap__quantile__b4", "Q064 (关键词)", GOLD),
        ]:
            c_p = profiles_df[(profiles_df["task_id"] == tid) & (profiles_df["split"] == "cal") & (profiles_df["scheme_id"] == sid) & (profiles_df["k"] == 8)].sort_values("bucket_id")
            t_p = profiles_df[(profiles_df["task_id"] == tid) & (profiles_df["split"] == "test") & (profiles_df["scheme_id"] == sid) & (profiles_df["k"] == 8)].sort_values("bucket_id")
            if len(c_p) and len(t_p):
                ax.plot(c_p["bucket_id"], c_p["pos_rate"] * 100, "o--", color=col, alpha=0.55, lw=1.6)
                ax.plot(t_p["bucket_id"], t_p["pos_rate"] * 100, "o-", color=col, lw=2.3, label=f"{lbl} (实线test/虚线cal)")
        ax.set_title("D   跨切分稳定性：cal 冻结切点在 test 上的阳性率曲线", loc="left", fontsize=12)
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels(["b0", "b1", "b2", "b3"])
        ax.set_ylabel("桶内阳性率（%）")
        ax.grid(axis="y", color="#e3e9ef")
        ax.legend(fontsize=8.2)

        save(fig, dest, "fig3_archetypes_and_direction")
        written.append("fig3_archetypes_and_direction.png")

        # ---------------- Fig 4: Portfolio Dominance & GPU Budget Pruning ----------------
        ports = [p for p in pruning_summary["portfolios"] if p["est_test_plus_cal_gpu_card_hours"] is not None]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.7))
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.18, top=0.83, wspace=0.25)

        short_names = {
            "Plan_A_bge4": "A: 仅BGE\n(9.8h)",
            "Plan_B_bge_bm25_4": "B: +单桶+BM25\n(29.8h)",
            "Plan_C_bge_bm25_kw_4": "C: +关键词\n(36.4h)",
            "Plan_D_plus_len_4": "D: +总长度\n(45.8h)",
            "Plan_E_all_1d_4": "E: +TF-IDF\n(55.8h)",
            "Plan_C_plus_2d_2x2": "C+二维2×2\n(~73h)",
        }
        xs_h = [p["est_test_plus_cal_gpu_card_hours"] for p in ports]
        ys_v = [p["retained_share_of_grid_v_share"] * 100 for p in ports]
        ys_s1 = [p["retained_share_of_grid_s1_saving"] * 100 for p in ports]
        ys_s2 = [p["retained_share_of_grid_s2_saving"] * 100 for p in ports]

        ax1.plot(xs_h, ys_v, "o-", color=BLUE, lw=2.4, label="保留全53网格最大 V_share 比例")
        ax1.plot(xs_h, ys_s1, "s-", color=TEAL, lw=2.4, label="保留全53网格理想 S1 节省比例")
        ax1.plot(xs_h, ys_s2, "^--", color=RED, lw=2.2, label="保留全53网格理想 S2 节省比例")
        offsets = [(0, 9), (0, 9), (-6, 10), (0, -15), (0, 10), (-6, -15)]
        for p, (dx, dy) in zip(ports, offsets):
            h = p["est_test_plus_cal_gpu_card_hours"]
            v = p["retained_share_of_grid_v_share"] * 100
            ax1.annotate(short_names[p["portfolio"]].splitlines()[0], (h, v), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=8.3)
        ax1.set_title("A   候选分法集保留的理论上限比例 vs 预估补采总卡时", loc="left", fontsize=12)
        ax1.set_xlabel("评测 + 校准侧预估 DM 补采总卡时（GPU h）")
        ax1.set_ylabel("相对 53 方案全网格上界的保留率（%）")
        ax1.set_ylim(30, 102)
        ax1.grid(axis="y", color="#e3e9ef")
        ax1.legend(loc="lower right", fontsize=8.8)

        x_idx = np.arange(len(ports))
        w = 0.36
        ax2.bar(x_idx - w / 2, [p["mean_best_s1_call_saving_k8"] * 100 for p in ports], width=w, color=BLUE, label="理想 S1 相对单桶额外节省")
        ax2.bar(x_idx + w / 2, [p["mean_best_s2_call_saving_k8"] * 100 for p in ports], width=w, color=TEAL, label="理想 S2 相对单桶额外节省")
        ax2.set_title("B   各方案组合下每任务最优分法的平均额外跳过空间", loc="left", fontsize=12)
        ax2.set_xticks(x_idx)
        ax2.set_xticklabels([short_names[p["portfolio"]] for p in ports], fontsize=8.6)
        ax2.set_ylabel("相对单桶的额外调用节省（%，k=8）")
        ax2.grid(axis="y", color="#e3e9ef")
        ax2.legend(loc="upper left", fontsize=8.8)

        save(fig, dest, "fig4_portfolio_pruning")
        written.append("fig4_portfolio_pruning.png")

    return written


# ---------------------------------------------------------------------------
# Main Study Runner
# ---------------------------------------------------------------------------

def run_study(
    out_dir: Path,
    *,
    config_path: Path = DEFAULT_CONFIG,
    bge_mode: str = "full",
    gpus_override: list[int] | None = None,
) -> PartitionStore:
    t_start = time.perf_counter()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory {out_dir} already exists and is non-empty")
    out_dir.mkdir(parents=True, exist_ok=True)
    assign_dir = out_dir / "assignments"
    assign_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sl = import_module("experiments.e17-operator-structure.src.slices")

    e17_cfg, tasks_meta, frames, e16_bucket_defs = load_all_development_tasks(cfg)
    gpus = gpus_override if gpus_override is not None else [int(g) for g in cfg["bge_m3"]["gpus"]]

    # Step 1: Optional dual-GPU BGE-M3 verification & wall-clock throughput measurement (isolated subprocesses -> 100% freed)
    bge_report = run_bge_m3_dual_gpu_verification(cfg, tasks_meta, frames, gpus=gpus, mode=bge_mode)
    gpu_clean_after = check_gpu_memory_clean(gpus) if bge_mode != "skip" else []

    e16_cost_by_task = {r["task_id"]: r for r in bge_report["e16_single_gpu_reference"]["by_task"]} if "by_task" in bge_report.get("e16_single_gpu_reference", {}) else {}
    if not e16_cost_by_task:
        e16_sum = json.loads((REPO_ROOT / "runs/e16-bucket-criteria/active_e02_semceb/features/feature_cost_summary.json").read_text(encoding="utf-8"))
        e16_cost_by_task = {r["task_id"]: r for r in e16_sum["by_task"]}

    # Step 2: Fit specs, persist zero-label candidate assignments, and evaluate all 53 schemes
    scheme_catalog = build_scheme_catalog(cfg)
    scheme_ids = [s["scheme_id"] for s in scheme_catalog]
    scheme_meta_map = {s["scheme_id"]: s for s in scheme_catalog}
    print(f"[PARTITIONS] Evaluating {len(scheme_catalog)} candidate schemes across {len(tasks_meta)} tasks ...", flush=True)

    all_specs: dict[str, dict[str, Any]] = {}
    observable_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    profile_rows: list[dict[str, Any]] = []
    stability_rows: list[dict[str, Any]] = []

    group_sizes = [int(k) for k in cfg["grouping"]["group_sizes"]]
    group_seed = int(cfg["grouping"]["seed"])
    probe_min_g = int(cfg["grouping"]["probe_min_groups"])
    fb_min_g = int(cfg["grouping"]["fallback_min_groups"])
    max_prefill = int(e17_cfg["serving"]["max_prefill_tokens"])

    rand_rep = int(cfg["random_controls"]["repetitions"])
    rand_seed = int(cfg["random_controls"]["seed"])
    rand_q = float(cfg["random_controls"]["beat_quantile"])
    strong_vs = float(cfg["random_controls"]["strong_v_share"])

    for meta in tasks_meta:
        tid = meta["id"]
        df = frames[tid].reset_index(drop=True)
        is_ext = meta["role"] == "primary_external"
        sides = sl.resolve_group_sides(meta, df, sl.measure_sides(meta, df), allow_long_member_side=True)

        assign_table = pd.DataFrame({
            "candidate_id": df["candidate_id"].astype(str),
            "source_candidate_key": df["source_candidate_key"].astype(str),
            "split": df["split"].astype(str),
            "group_id": df["group_id"].astype(str),
        })

        splits_present = [sp for sp in ("cal", "test") if (df["split"] == sp).any()]
        all_specs[tid] = {}

        if is_ext:
            cal_df = df[df["split"] == "cal"].reset_index(drop=True)
            shared_specs = build_specs_for_scope(
                cal_df,
                is_external=True,
                e16_task_defs=e16_bucket_defs.get(tid),
                scheme_catalog=scheme_catalog,
                fit_cfg=cfg["fitting"],
            )
            all_specs[tid]["shared"] = shared_specs
            for sid in scheme_ids:
                assign_table[sid] = apply_spec(df, shared_specs[sid])
        else:
            for sid in scheme_ids:
                assign_table[sid] = np.full(len(df), -1, dtype=np.int16)
            for sp in splits_present:
                sp_mask = (df["split"] == sp).to_numpy()
                sp_df = df[sp_mask].reset_index(drop=True)
                sp_specs = build_specs_for_scope(
                    sp_df,
                    is_external=False,
                    e16_task_defs=None,
                    scheme_catalog=scheme_catalog,
                    fit_cfg=cfg["fitting"],
                )
                all_specs[tid][sp] = sp_specs
                for sid in scheme_ids:
                    assign_table.loc[sp_mask, sid] = apply_spec(sp_df, sp_specs[sid])

        assign_table.to_parquet(assign_dir / f"{tid}.parquet", index=False)

        # Evaluate each split
        split_rate_cache: dict[tuple[str, str], dict[int, tuple[int, float]]] = {}
        for sp in splits_present:
            sp_mask = (df["split"] == sp).to_numpy()
            sp_df = df[sp_mask].reset_index(drop=True)
            sp_assign = assign_table[sp_mask].reset_index(drop=True)
            scope_specs = all_specs[tid]["shared"] if is_ext else all_specs[tid][sp]

            observable_rows.append(compute_observable_signature(meta, sp_df, sp, sides, e16_cost_by_task))

            pre_group = PrecomputedSplitGrouping.build(
                meta,
                sp_df,
                sides=sides,
                seed=group_seed,
                max_prefill_tokens=max_prefill,
            )

            lbl_mask = sp_df["label"].notna().to_numpy()
            y_lbl = sp_df.loc[lbl_mask, "label"].astype(int).to_numpy()
            n_tot = len(sp_df)
            n_lbl = int(lbl_mask.sum())
            pos_cnt = int(y_lbl.sum()) if n_lbl > 0 else 0
            pos_rate = (pos_cnt / n_lbl) if n_lbl > 0 else float("nan")

            rand_cache: dict[tuple[int, ...], tuple[float, float]] = {}

            for sid in scheme_ids:
                spec = scope_specs[sid]
                smeta = scheme_meta_map[sid]
                b_arr = sp_assign[sid].to_numpy(dtype=np.int16)

                if spec.get("status") != "ok":
                    for k in group_sizes:
                        metric_rows.append({
                            "task_id": tid,
                            "role": meta["role"],
                            "family": meta["family"],
                            "op": meta["op"],
                            "split": sp,
                            "scheme_id": sid,
                            "kind": smeta["kind"],
                            "family_tag": smeta["family_tag"],
                            "fit_source": spec.get("fit_source"),
                            "status": "degenerate",
                            "degenerate_reason": spec.get("degenerate_reason"),
                            "k": k,
                            "n_total": n_tot,
                            "n_labeled": n_lbl,
                            "label_coverage": round(n_lbl / max(1, n_tot), 5),
                            "pos_count": pos_cnt,
                            "pos_rate": round(pos_rate, 5) if np.isfinite(pos_rate) else float("nan"),
                            "n_requested_buckets": int(smeta["n_requested"]),
                            "n_actual_buckets": 0,
                            "short_member_side": bool(sides["short_member_side"]),
                        })
                    continue

                b_lbl = b_arr[lbl_mask]
                uniq_all = sorted(int(b) for b in np.unique(b_arr) if b >= 0)
                n_act_present = len(uniq_all)

                if n_lbl > 0 and n_act_present >= 2:
                    vs = between_bucket_v_share(y_lbl, b_lbl)
                    counts_key = tuple(sorted((int((b_lbl == b).sum()) for b in uniq_all if (b_lbl == b).any()), reverse=True))
                    if counts_key not in rand_cache:
                        # Task+split+counts deterministic seed offset
                        s_off = int.from_bytes(tid.encode("utf-8")[:4], "little") + (0 if sp == "cal" else 17)
                        rand_cache[counts_key] = random_v_share_control(
                            y_lbl, counts_key, n_rep=rand_rep, seed=rand_seed + s_off, q=rand_q
                        )
                    r_mean, r_q975 = rand_cache[counts_key]
                else:
                    vs, r_mean, r_q975 = 0.0, 0.0, 0.0

                beats_rand = bool(n_act_present >= 2 and vs > r_q975 and vs > 1e-9)
                passes_010 = bool(beats_rand and vs >= strong_vs)

                # Bucket-level positive rates in natural bucket order
                b_rates_ordered: list[float] = []
                b_shares_labeled: list[tuple[float, float]] = []
                b_map_for_stab: dict[int, tuple[int, float]] = {}
                for b_id in range(int(spec["n_actual_buckets"])):
                    m_all = b_arr == b_id
                    m_l = b_lbl == b_id
                    cnt_all = int(m_all.sum())
                    cnt_l = int(m_l.sum())
                    rb = float(y_lbl[m_l].mean()) if cnt_l > 0 else float("nan")
                    b_rates_ordered.append(rb)
                    b_map_for_stab[b_id] = (cnt_all, rb)
                    if cnt_l > 0:
                        b_shares_labeled.append((rb, cnt_all / max(1, n_tot)))
                split_rate_cache[(sp, sid)] = b_map_for_stab

                if smeta["kind"] == "2d":
                    direction, rank_corr = "2d_grid", float("nan")
                else:
                    direction, rank_corr = classify_direction(b_rates_ordered, vs, r_q975)

                if b_shares_labeled:
                    r_vals = [x[0] for x in b_shares_labeled]
                    r_min, r_max = min(r_vals), max(r_vals)
                    r_spread = r_max - r_min
                    enrichment = (r_max / pos_rate) if (np.isfinite(pos_rate) and pos_rate > 1e-9) else float("nan")
                    sparsest_share = sum(sh for rv, sh in b_shares_labeled if abs(rv - r_min) <= 1e-12)
                else:
                    r_min = r_max = r_spread = enrichment = sparsest_share = float("nan")

                for k in group_sizes:
                    agg_g, per_b_g = pre_group.summarize_buckets(
                        b_arr, k=k, probe_min_groups=probe_min_g, fallback_min_groups=fb_min_g
                    )
                    for pb in per_b_g:
                        profile_rows.append({
                            "task_id": tid,
                            "split": sp,
                            "scheme_id": sid,
                            "kind": smeta["kind"],
                            "family_tag": smeta["family_tag"],
                            **pb,
                        })
                    metric_rows.append({
                        "task_id": tid,
                        "role": meta["role"],
                        "family": meta["family"],
                        "op": meta["op"],
                        "split": sp,
                        "scheme_id": sid,
                        "kind": smeta["kind"],
                        "family_tag": smeta["family_tag"],
                        "fit_source": spec.get("fit_source"),
                        "status": "ok",
                        "degenerate_reason": None,
                        "n_total": n_tot,
                        "n_labeled": n_lbl,
                        "label_coverage": round(n_lbl / max(1, n_tot), 5),
                        "pos_count": pos_cnt,
                        "pos_rate": round(pos_rate, 5) if np.isfinite(pos_rate) else float("nan"),
                        "n_requested_buckets": int(smeta["n_requested"]),
                        "n_actual_buckets": n_act_present,
                        "spec_buckets": int(spec["n_actual_buckets"]),
                        "merges": int(spec.get("merges", 0)),
                        "short_member_side": bool(sides["short_member_side"]),
                        "v_share": round(vs, 6),
                        "rand_mean": round(r_mean, 6),
                        "rand_q975": round(r_q975, 6),
                        "beats_random_975": beats_rand,
                        "passes_strong_010": passes_010,
                        "direction": direction,
                        "bucket_rank_corr": round(rank_corr, 5) if np.isfinite(rank_corr) else float("nan"),
                        "rate_min": round(r_min, 5) if np.isfinite(r_min) else float("nan"),
                        "rate_max": round(r_max, 5) if np.isfinite(r_max) else float("nan"),
                        "rate_spread": round(r_spread, 5) if np.isfinite(r_spread) else float("nan"),
                        "max_enrichment_ratio": round(enrichment, 4) if np.isfinite(enrichment) else float("nan"),
                        "sparsest_bucket_share": round(sparsest_share, 5) if np.isfinite(sparsest_share) else float("nan"),
                        **agg_g,
                    })

        # Step 2b: Cross-split cal -> test stability on all tasks with both cal and test (10 external + Q063 + Q064)
        if set(splits_present) == {"cal", "test"}:
            n_cal = int((df["split"] == "cal").sum())
            n_tst = int((df["split"] == "test").sum())
            for sid in scheme_ids:
                if (
                    ("cal", sid) not in split_rate_cache
                    or ("test", sid) not in split_rate_cache
                ):
                    continue
                c_map = split_rate_cache[("cal", sid)]
                t_map = split_rate_cache[("test", sid)]
                if len(c_map) != len(t_map) or len(c_map) < 2:
                    continue
                b_keys = sorted(c_map.keys())
                c_shares = np.array([c_map[b][0] / max(1, n_cal) for b in b_keys])
                t_shares = np.array([t_map[b][0] / max(1, n_tst) for b in b_keys])
                tv_drift = 0.5 * float(np.abs(c_shares - t_shares).sum())
                empty_on_test = int(sum(1 for b in b_keys if t_map[b][0] == 0))
                c_rates = np.array([c_map[b][1] for b in b_keys], dtype=float)
                t_rates = np.array([t_map[b][1] for b in b_keys], dtype=float)
                vm = np.isfinite(c_rates) & np.isfinite(t_rates)
                if vm.sum() >= 2 and np.std(c_rates[vm]) > 1e-12 and np.std(t_rates[vm]) > 1e-12:
                    rate_corr = float(np.corrcoef(c_rates[vm], t_rates[vm])[0, 1])
                else:
                    rate_corr = float("nan")
                max_rate_diff = float(np.max(np.abs(c_rates[vm] - t_rates[vm]))) if vm.any() else float("nan")
                stability_rows.append({
                    "task_id": tid,
                    "role": meta["role"],
                    "scheme_id": sid,
                    "n_buckets": len(b_keys),
                    "share_tv_drift": round(tv_drift, 5),
                    "empty_buckets_on_test": empty_on_test,
                    "cal_test_rate_corr": round(rate_corr, 5) if np.isfinite(rate_corr) else float("nan"),
                    "max_abs_bucket_rate_shift": round(max_rate_diff, 5) if np.isfinite(max_rate_diff) else float("nan"),
                })

    # Step 3: Paired complementary & anchor-swap predicates (FEVER & Movie, cal & test)
    paired_rows: list[dict[str, Any]] = []
    check_schemes = [
        "bge_m3_cos__quantile__b4",
        "bm25__zero_quantile__b4",
        "keyword_overlap__zero_quantile__b4",
        "bge_m3_cos_x_bm25__2x2",
    ]
    for first, second in cfg["paired_predicates"]:
        for anchor, other in ((first, second), (second, first)):
            df_a = frames[anchor].set_index("source_candidate_key")
            df_b = frames[other].set_index("source_candidate_key")
            if set(df_a.index) != set(df_b.index):
                raise AssertionError(f"Paired source mismatch: {anchor} vs {other}")
            df_b = df_b.loc[df_a.index]
            asgn_a = pd.read_parquet(assign_dir / f"{anchor}.parquet").set_index("source_candidate_key")
            asgn_b = pd.read_parquet(assign_dir / f"{other}.parquet").set_index("source_candidate_key").loc[asgn_a.index]
            if not (df_a["label"].astype(int) + df_b["label"].astype(int) == 1).all():
                raise AssertionError(f"Labels not complementary: {anchor} vs {other}")

            for sp in ("cal", "test"):
                m_sp = (df_a["split"] == sp).to_numpy()
                sub_a, sub_b = df_a[m_sp], df_b[m_sp]
                ba_df, bb_df = asgn_a[m_sp], asgn_b[m_sp]
                for sid in check_schemes:
                    b_anc = ba_df[sid].to_numpy()
                    b_oth = bb_df[sid].to_numpy()
                    if (b_anc < 0).all():
                        continue
                    for b_id in sorted(int(x) for x in np.unique(b_anc) if x >= 0):
                        bm = b_anc == b_id
                        paired_rows.append({
                            "split": sp,
                            "anchor": anchor,
                            "other": other,
                            "scheme_id": sid,
                            "bucket_id": b_id,
                            "n_items": int(bm.sum()),
                            "anchor_pos_rate": round(float(sub_a.loc[bm, "label"].mean()), 5),
                            "other_label_in_anchor_bucket_rate": round(float(sub_b.loc[bm, "label"].mean()), 5),
                            "same_bucket_in_other_scheme_count": int((b_anc[bm] == b_oth[bm]).sum()) if not (b_oth < 0).all() else 0,
                        })

    # Step 4: Write all tables, specs, pruning summary, figures, manifest & SHA256SUMS
    (out_dir / "specs.json").write_text(json.dumps(all_specs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    obs_df = pd.DataFrame(observable_rows)
    obs_df.to_parquet(out_dir / "observable_signatures.parquet", index=False)
    obs_df.to_csv(out_dir / "observable_signatures.csv", index=False)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_parquet(out_dir / "scheme_metrics.parquet", index=False)
    metrics_df.to_csv(out_dir / "scheme_metrics.csv", index=False)

    profiles_df = pd.DataFrame(profile_rows)
    profiles_df.to_parquet(out_dir / "bucket_profiles.parquet", index=False)
    profiles_df.to_csv(out_dir / "bucket_profiles.csv", index=False)

    stab_df = pd.DataFrame(stability_rows)
    stab_df.to_csv(out_dir / "cal_test_stability.csv", index=False)

    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out_dir / "paired_predicates.csv", index=False)

    cal_only_set = set(cfg["splits"]["cal_only_tasks"])
    pruning_table, pruning_summary = build_pruning_analysis(metrics_df, cal_only_set)
    pruning_table.to_csv(out_dir / "pruning_table.csv", index=False)
    (out_dir / "pruning_summary.json").write_text(
        json.dumps(pruning_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    figures = render_figures(fig_dir, metrics_df, profiles_df, paired_df, pruning_summary, cal_only_set)

    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, check=True, capture_output=True, text=True).stdout.strip()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "git_head": git_head,
        "config_path": str(config_path.relative_to(REPO_ROOT)) if config_path.is_relative_to(REPO_ROOT) else str(config_path),
        "config_sha256": sha256_file(config_path),
        "n_tasks_total": len(tasks_meta),
        "n_eval_tasks": len(tasks_meta) - len(cal_only_set),
        "n_cal_only_tasks": len(cal_only_set),
        "n_candidate_schemes": len(scheme_catalog),
        "scheme_ids": scheme_ids,
        "test_total_candidates": 84622,
        "test_labeled_candidates": 83992,
        "bge_m3_verification": bge_report,
        "gpu_memory_after_bge_m3": gpu_clean_after,
        "figures": figures,
        "elapsed_wall_sec": round(time.perf_counter() - t_start, 3),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Compute SHA256SUMS over every persisted artifact (excluding SHA256SUMS itself)
    tracked_files = sorted(
        p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS"
    )
    sums_lines = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in tracked_files]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")

    store = PartitionStore.load(out_dir)
    print(
        f"[DONE] Persisted & verified PartitionStore at {out_dir} "
        f"({len(tracked_files)} files, elapsed={manifest['elapsed_wall_sec']:.2f}s)",
        flush=True,
    )
    return store


def render_report_figures(out_dir: Path, dest: Path, *, config_path: Path = DEFAULT_CONFIG) -> list[str]:
    """Render the four clean 1x2 editorial figures for `docs/experiments/main2/2.1-partition.md`."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cal_only_set = set(cfg["splits"]["cal_only_tasks"])
    metrics_df = pd.read_parquet(out_dir / "scheme_metrics.parquet")
    profiles_df = pd.read_parquet(out_dir / "bucket_profiles.parquet")
    paired_df = pd.read_csv(out_dir / "paired_predicates.csv")
    pruning_summary = json.loads((out_dir / "pruning_summary.json").read_text(encoding="utf-8"))

    tst8 = metrics_df[
        (metrics_df["split"] == "test") & (~metrics_df["task_id"].isin(cal_only_set)) & (metrics_df["k"] == 8)
    ].copy()
    base8 = tst8[tst8["scheme_id"] == "single__all__b1"].set_index("task_id")
    tst8["s1_save"] = tst8["task_id"].map(base8["ideal_s1_call_ratio"]) - tst8["ideal_s1_call_ratio"]
    tst8["s2_save"] = tst8["task_id"].map(base8["ideal_s2_call_ratio"]) - tst8["ideal_s2_call_ratio"]

    def _pick_metric(tid: str, sid: str) -> pd.Series | None:
        m = tst8[(tst8["task_id"] == tid) & (tst8["scheme_id"] == sid) & (tst8["status"] == "ok")]
        if len(m) == 0 and "__zero_quantile__" in sid:
            alt = sid.replace("__zero_quantile__", "__quantile__")
            m = tst8[(tst8["task_id"] == tid) & (tst8["scheme_id"] == alt) & (tst8["status"] == "ok")]
        return m.iloc[0] if len(m) > 0 else None

    def _pick_profile(tid: str, sid: str) -> pd.DataFrame:
        p = profiles_df[
            (profiles_df["task_id"] == tid)
            & (profiles_df["split"] == "test")
            & (profiles_df["scheme_id"] == sid)
            & (profiles_df["k"] == 8)
        ].sort_values("bucket_id")
        if len(p) == 0 and "__zero_quantile__" in sid:
            alt = sid.replace("__zero_quantile__", "__quantile__")
            p = profiles_df[
                (profiles_df["task_id"] == tid)
                & (profiles_df["split"] == "test")
                & (profiles_df["scheme_id"] == alt)
                & (profiles_df["k"] == 8)
            ].sort_values("bucket_id")
        return p

    written: list[str] = []
    with mpl.rc_context(STYLE):
        # 1. partition-direction.png
        fig, a, b = panels("A   Movie 评论  ·  固定好评桶与改算差评词", "B   真实查询的三种桶序  ·  正向、反向与中间峰")
        mv_pos = paired_df[
            (paired_df["split"] == "test")
            & (paired_df["anchor"] == "movie_positive")
            & (paired_df["scheme_id"] == "bge_m3_cos__quantile__b4")
        ].sort_values("bucket_id")
        mv_neg = paired_df[
            (paired_df["split"] == "test")
            & (paired_df["anchor"] == "movie_negative")
            & (paired_df["scheme_id"] == "bge_m3_cos__quantile__b4")
        ].sort_values("bucket_id")
        a.plot(mv_pos["bucket_id"], mv_pos["anchor_pos_rate"] * 100, "o-", color=BLUE, lw=2.5, label="好评（好评词桶）")
        a.plot(mv_pos["bucket_id"], mv_pos["other_label_in_anchor_bucket_rate"] * 100, "s--", color=RED, lw=2.5, label="差评（沿用好评桶）")
        a.plot(mv_neg["bucket_id"], mv_neg["anchor_pos_rate"] * 100, "^-", color=TEAL, lw=2.5, label="差评（改用差评词桶）")
        a.set(
            xticks=range(4),
            xticklabels=["b0", "b1", "b2", "b3"],
            ylim=(0, 100),
            xlabel="BGE-M3 余弦相似度从低到高",
            ylabel="桶内满足谓词的比例（%）",
        )
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9.8, columnspacing=1.0)

        for tid, sid, lbl, col, mk in [
            ("semceb_Q070", "bge_m3_cos__quantile__b4", "Q070 BGE-M3（正向）", BLUE, "o-"),
            ("semceb_Q044", "keyword_overlap__zero_quantile__b4", "Q044 关键词（反向）", RED, "s--"),
            ("semceb_Q064", "keyword_overlap__zero_quantile__b4", "Q064 关键词（中间峰）", GOLD, "^-"),
        ]:
            sub_p = _pick_profile(tid, sid)
            b.plot(sub_p["bucket_id"], sub_p["pos_rate"] * 100, mk, color=col, lw=2.5, label=lbl)
        b.set(
            xticks=range(4),
            xticklabels=["b0", "b1", "b2", "b3"],
            ylim=(0, 85),
            xlabel="对应特征分数从低到高",
            ylabel="桶内满足谓词的比例（%）",
        )
        b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9.8, columnspacing=1.0)
        save(fig, dest, "partition-direction")
        written.append("partition-direction.png")

        # 2. partition-features.png
        fig, a, b = panels("A   语义相似与词面匹配各有所长", "B   稀疏查询的桶内阳性率富集")
        rep_tasks = [
            ("movie_negative", "Movie−"),
            ("fever_supports", "FEVER"),
            ("semceb_Q070", "Q070"),
            ("esci_exact", "ESCI"),
            ("enron_entity", "Enron"),
            ("semceb_Q010", "Q010"),
            ("semceb_Q064", "Q064"),
            ("semceb_Q068", "Q068"),
        ]
        feat_bars = [
            ("bge_m3_cos__quantile__b4", "BGE-M3", BLUE),
            ("bm25__zero_quantile__b4", "BM25", TEAL),
            ("keyword_overlap__zero_quantile__b4", "关键词重合", GOLD),
        ]
        x_base = np.arange(len(rep_tasks))
        for f_i, (sid, lbl, col) in enumerate(feat_bars):
            ys = []
            for tid, _ in rep_tasks:
                rec = _pick_metric(tid, sid)
                ys.append(float(rec["v_share"]) if rec is not None else 0.0)
            a.bar(x_base + 0.26 * (f_i - 1), ys, width=0.24, color=col, label=lbl)
        guide(a, 0.10)
        a.axvline(3.5, color="#c9d3dd", lw=1.1, ls=":")
        a.set_xticks(x_base, [name for _, name in rep_tasks])
        a.set(ylim=(0, 0.27), xlabel="左侧四题由语义主导  ·  右侧四题由词法主导", ylabel="桶间方差占比")
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9.8)

        for tid, sid, lbl, col, mk in [
            ("semceb_Q068", "bm25__zero_quantile__b4", "Q068 同年  ·  BM25", TEAL, "o-"),
            ("semceb_Q068", "bge_m3_cos__quantile__b4", "Q068 同年  ·  BGE-M3", GREY, "o--"),
            ("biodex_reaction", "keyword_overlap__zero_quantile__b4", "BioDEX 反应  ·  关键词", GOLD, "^-"),
            ("biodex_reaction", "bge_m3_cos__quantile__b4", "BioDEX 反应  ·  BGE-M3", BLUE, "^--"),
        ]:
            sub_p = _pick_profile(tid, sid)
            b.plot(sub_p["bucket_id"], sub_p["pos_rate"] * 100, mk, color=col, lw=2.5, label=lbl)
        b.set(
            xticks=range(4),
            xticklabels=["b0", "b1", "b2", "b3"],
            ylim=(0, 13.0),
            xlabel="桶号按对应特征分数从低到高",
            ylabel="桶内阳性率（%）",
        )
        b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9.6, columnspacing=1.4)
        save(fig, dest, "partition-features")
        written.append("partition-features.png")

        # 3. partition-potential.png
        fig, a, b = panels("A   理想关空组可省的逐项调用（k = 8）", "B   理想定位唯一正例可再省的逐项调用（k = 8）")
        pot_tasks = [
            ("semceb_Q068", "Q068 (5.4%)", TEAL),
            ("enron_entity", "Enron (9.0%)", BLUE),
            ("movie_negative", "Movie− (33.9%)", GOLD),
            ("semceb_Q010", "Q010 (36.5%)", RED),
        ]
        pot_schemes = [
            ("single__all__b1", "不分桶"),
            ("bge_m3_cos__quantile__b4", "BGE-M3"),
            ("bm25__zero_quantile__b4", "BM25"),
            ("keyword_overlap__zero_quantile__b4", "关键词"),
            ("bge_m3_cos_x_bm25__2x2", "二维 2×2"),
        ]
        xs_s = np.arange(len(pot_schemes))
        for ax, metric_key, y_top in [
            (a, "skip_empty_rate", 86),
            (b, "skip_single_rate", 34),
        ]:
            for t_i, (tid, t_lbl, col) in enumerate(pot_tasks):
                xs_bar, ys_bar = [], []
                for s_i, (sid, _) in enumerate(pot_schemes):
                    rec = _pick_metric(tid, sid)
                    if rec is not None and np.isfinite(rec[metric_key]):
                        xs_bar.append(s_i + 0.20 * (t_i - 1.5))
                        ys_bar.append(float(rec[metric_key]) * 100.0)
                bars = ax.bar(xs_bar, ys_bar, width=0.185, color=col, label=t_lbl)
                ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8.2)
            ax.set_xticks(xs_s, [lbl for _, lbl in pot_schemes])
            ax.set(ylim=(0, y_top), xlabel="四桶方案与二维 2×2 组合对照", ylabel="占全查询候选比例（%）")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=9.4, columnspacing=0.9)
        save(fig, dest, "partition-potential")
        written.append("partition-potential.png")

        # 4. partition-pruning.png
        fig, a, b = panels("A   桶数从 2 到 8 与二维组合的收益边界", "B   逐步扩充候选分法集的边际跳过收益")
        comp_tasks = sorted(pruning_summary["complete_eval_tasks"])
        b_vals = [2, 3, 4, 6, 8]
        x_pos = np.arange(len(b_vals))
        line_specs = [
            ("BGE-M3", [f"bge_m3_cos__quantile__b{k}" for k in b_vals], [0, 1, 2, 3, 4], BLUE, "o-"),
            ("关键词重合", [f"keyword_overlap__zero_quantile__b{k}" for k in b_vals], [0, 1, 2, 3, 4], GOLD, "^-"),
            ("BM25", [f"bm25__zero_quantile__b{k}" for k in b_vals], [0, 1, 2, 3, 4], TEAL, "s-"),
            ("二维 BGE×BM25", ["bge_m3_cos_x_bm25__2x2", "bge_m3_cos_x_bm25__2x3", "bge_m3_cos_x_bm25__2x4"], [2, 3, 4], RED, "D--"),
        ]
        for lbl, sids, idxs, col, mk in line_specs:
            ys = []
            for sid in sids:
                vals = [float(_pick_metric(tid, sid)["s2_save"]) * 100.0 for tid in comp_tasks if _pick_metric(tid, sid) is not None]
                ys.append(float(np.mean(vals)))
            a.plot([x_pos[i] for i in idxs], ys, mk, color=col, lw=2.5, label=lbl)
        guide(a, 0.0)
        a.set_xticks(x_pos, ["2 桶", "3 桶", "4 桶\n(2×2)", "6 桶\n(2×3)", "8 桶\n(2×4)"])
        a.set(ylim=(-0.5, 4.0), xlabel="请求桶数（括号为对应二维网格）", ylabel="相对不分桶新增的理想 S2 节省（%）")
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=4, fontsize=9.3, columnspacing=0.9)

        ports = [p for p in pruning_summary["portfolios"] if p["est_test_plus_cal_gpu_card_hours"] is not None]
        port_labels = ["仅 BGE", "+BM25", "+关键词", "+总长度", "+TF-IDF", "+二维\n2×2"]
        xp = np.arange(len(ports))
        s1_bars = b.bar(xp - 0.17, [p["mean_best_s1_call_saving_k8"] * 100 for p in ports], width=0.33, color=BLUE, label="理想 S1 额外节省")
        s2_bars = b.bar(xp + 0.17, [p["mean_best_s2_call_saving_k8"] * 100 for p in ports], width=0.33, color=TEAL, label="理想 S2 额外节省")
        b.bar_label(s1_bars, fmt="%.1f", padding=3, fontsize=8.8)
        b.bar_label(s2_bars, fmt="%.1f", padding=3, fontsize=8.8)
        b.set_xticks(xp, port_labels)
        b.set(ylim=(0, 8.0), xlabel="四桶候选分法逐步扩充顺序", ylabel="17 题平均额外调用节省（%）")
        b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, fontsize=9.8)
        save(fig, dest, "partition-pruning")
        written.append("partition-pruning.png")

    return written


def refresh_plots_in_place(out_dir: Path, *, config_path: Path = DEFAULT_CONFIG) -> PartitionStore:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cal_only_set = set(cfg["splits"]["cal_only_tasks"])
    metrics_df = pd.read_parquet(out_dir / "scheme_metrics.parquet")
    profiles_df = pd.read_parquet(out_dir / "bucket_profiles.parquet")
    paired_df = pd.read_csv(out_dir / "paired_predicates.csv")
    pruning_summary = json.loads((out_dir / "pruning_summary.json").read_text(encoding="utf-8"))
    figures = render_figures(out_dir / "figures", metrics_df, profiles_df, paired_df, pruning_summary, cal_only_set)

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    manifest["figures"] = figures
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    tracked_files = sorted(p for p in out_dir.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    sums_lines = [f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}" for p in tracked_files]
    (out_dir / "SHA256SUMS").write_text("\n".join(sums_lines) + "\n", encoding="utf-8")
    return PartitionStore.load(out_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out_dir", type=Path, help="New output folder for persistent Stage 1 bucketing artifacts")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--bge-mode", choices=["full", "sample", "skip"], default="full")
    ap.add_argument("--gpus", type=str, default=None, help="Comma-separated physical GPU IDs (default from config: 0,1)")
    ap.add_argument("--refresh-plots", action="store_true", help="Re-render figures in place and re-verify SHA256SUMS")
    ap.add_argument("--report-figures", type=Path, default=None, help="Render clean 1x2 editorial figures for 2.1-partition.md")
    args = ap.parse_args()
    if args.report_figures is not None:
        render_report_figures(args.out_dir, args.report_figures, config_path=args.config)
        return
    if args.refresh_plots:
        refresh_plots_in_place(args.out_dir, config_path=args.config)
        return
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else None
    run_study(args.out_dir, config_path=args.config, bge_mode=args.bge_mode, gpus_override=gpus)


if __name__ == "__main__":
    main()
