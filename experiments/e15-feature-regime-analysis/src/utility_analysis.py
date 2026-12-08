"""Paired, clustered utility comparisons on label-blind buckets; no cost estimates."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .binning_analysis import benjamini_hochberg
from .utility_inference import load_records
from .utility_protocol import digest, file_hash, freeze_manifest, resolve, selected_items

HISTORICAL_TIERS = ["tdec_2b", "tdec_4b", "tdec_9b", "qwen4_off", "qwen4_low", "qwen4_high"]


def item_utility(y: np.ndarray, pred: np.ndarray, obj: dict[str, float]) -> np.ndarray:
    """Failures stay in the denominator and incur an explicit conservative penalty."""
    y, pred = np.asarray(y), np.asarray(pred)
    out = np.zeros(len(y), dtype=float)
    out[(y == 1) & (pred == 1)] = obj["R_TP"]
    out[(y == 0) & (pred == 1)] = -obj["L_FP"]
    out[(y == 1) & (pred == 0)] = -obj["L_FN"]
    out[~np.isin(pred, [0, 1])] = -max(obj["L_FP"], obj["R_TP"] + obj["L_FN"])
    return out


def crossfit_probabilities(p: np.ndarray, y: np.ndarray, splits: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Two disjoint group folds, independent of buckets and evaluation objectives."""
    p, y, splits, groups = map(np.asarray, (p, y, splits, groups))
    if set(splits) == {"cal", "test"}:
        folds = (splits == "test").astype(int)
    else:
        folds = np.array([int(digest(str(g))[:8], 16) % 2 for g in groups])
    codes, keys = pd.factorize(groups)
    lower, upper = np.full(len(keys), 2), np.full(len(keys), -1)
    np.minimum.at(lower, codes, folds)
    np.maximum.at(upper, codes, folds)
    if np.any(lower != upper):
        raise ValueError("Calibration folds overlap on group_id")
    valid = np.isfinite(p) & (p >= 0) & (p <= 1)
    out = np.full(len(p), np.nan)
    for fold in (0, 1):
        train, test = valid & (folds != fold), valid & (folds == fold)
        if not train.any() or not test.any():
            continue
        if len(np.unique(y[train])) < 2:
            out[test] = (y[train].sum() + 0.5) / (train.sum() + 1)
            continue
        x = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
        lr.fit(x[train, None], y[train])
        out[test] = lr.predict_proba(x[test, None])[:, 1]
    return out


def quantile_partition(values: pd.Series) -> tuple[pd.Series, dict[str, Any]]:
    valid = pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)
    if valid.nunique() < 2:
        labels = pd.Series("all", index=values.index)
        labels[valid.isna()] = "missing"
        return labels, {"type": "constant", "value": float(valid.dropna().iloc[0]) if valid.notna().any() else None}
    _, edges = pd.qcut(valid.dropna(), 4, duplicates="drop", retbins=True)
    names = [f"Q{i + 1}" for i in range(len(edges) - 1)]
    labels = pd.cut(valid, edges, labels=names, include_lowest=True).astype(object).fillna("missing")
    return labels, {"type": "quantile", "edges": edges.tolist(), "bins": names, "missing_bin": True}


def cluster_draws(values: np.ndarray, groups: np.ndarray, n_boot: int, seed: int,
                  masks: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Joint cluster bootstrap, preserving pairing and unequal cluster sizes."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    if masks is None:
        masks = np.ones((len(values), 1))
    codes, keys = pd.factorize(groups, sort=True)
    n_g, n_m, n_v = len(keys), masks.shape[1], values.shape[1]
    sums = np.zeros((n_g, n_m, n_v))
    counts = np.zeros((n_g, n_m))
    np.add.at(sums, codes, masks[:, :, None] * values[:, None, :])
    np.add.at(counts, codes, masks)
    if n_g < 2:
        return np.full((n_boot, n_m, n_v), np.nan), sums[:, 0, :]
    rng = np.random.default_rng(seed)
    chunks = []
    for start in range(0, n_boot, 64):
        weights = rng.multinomial(n_g, np.full(n_g, 1 / n_g), size=min(64, n_boot - start))
        denom = weights @ counts
        numer = (weights @ sums.reshape(n_g, -1)).reshape(-1, n_m, n_v)
        chunks.append(np.divide(numer, denom[:, :, None], out=np.full_like(numer, np.nan), where=denom[:, :, None] > 0))
    return np.concatenate(chunks), sums[:, 0, :]


def cluster_swap_pvalues(group_sums: np.ndarray, points: np.ndarray, n: int,
                         comparisons: list[tuple[int, int]], n_perm: int, seed: int) -> list[float]:
    """Monte Carlo paired swaps of whole clusters; never treats join rows as independent."""
    if len(group_sums) < 2:
        return [float("nan")] * len(comparisons)
    active = np.array([i for i, (a, b) in enumerate(comparisons) if np.any(group_sums[:, b] != group_sums[:, a])])
    counts = np.zeros(len(comparisons))
    if len(active):
        delta = np.column_stack([group_sums[:, comparisons[i][1]] - group_sums[:, comparisons[i][0]] for i in active])
        observed = np.array([abs(points[comparisons[i][1]] - points[comparisons[i][0]]) * n for i in active])
        rng = np.random.default_rng(seed)
        for start in range(0, n_perm, 64):
            signs = rng.integers(0, 2, size=(min(64, n_perm - start), len(group_sums))) * 2 - 1
            counts[active] += (np.abs(signs @ delta) >= observed - 1e-10).sum(axis=0)
    return [float((counts[i] + 1) / (n_perm + 1)) if i in active else 1.0 for i in range(len(comparisons))]


def classification(y: np.ndarray, pred: np.ndarray) -> dict[str, Any]:
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    return {"accuracy": (tp + tn) / len(y), "error_rate": 1 - (tp + tn) / len(y),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "invalid": int((~np.isin(pred, [0, 1])).sum()),
            "fpr": fp / (y == 0).sum() if (y == 0).any() else float("nan"),
            "fnr": fn / (y == 1).sum() if (y == 1).any() else float("nan"),
            "precision": tp / (tp + fp) if tp + fp else float("nan"),
            "recall": tp / (y == 1).sum() if (y == 1).any() else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else float("nan")}


def load_analysis_pool(cfg: dict[str, Any], source: str) -> tuple[pd.DataFrame, list[str], dict[str, Any]]:
    feat_path = resolve(cfg["paths"]["historical_features"])
    frame = pd.read_parquet(feat_path)
    _, selections = selected_items(cfg)
    selected = {(tid, cid) for tid, f in selections.items() for cid in f.candidate_id}
    frame = frame[[((tid, cid) in selected) for tid, cid in zip(frame.task_id, frame.candidate_id)]].copy()
    if len(frame) != len(selected):
        raise ValueError("Feature cache does not cover exactly the selected labeled candidates")
    if frame.duplicated(["task_id", "candidate_id"]).any():
        raise ValueError("Duplicate feature candidates")
    for tid, selected_frame in selections.items():
        expected = selected_frame.set_index("candidate_id")
        actual = frame[frame.task_id == tid].set_index("candidate_id").loc[expected.index]
        if not np.array_equal(actual.label.to_numpy(int), expected.label.to_numpy(int)) or not np.array_equal(actual.group_id, expected.group_id):
            raise ValueError(f"Feature-cache labels/groups no longer match the source dataset: {tid}")
    provenance = {"source": source, "feature_cache_sha256": file_hash(feat_path),
                  "source_note": "Historical input-only feature definitions; semantic complexity is a heuristic proxy."}
    if source == "historical":
        tiers = HISTORICAL_TIERS
        provenance["protocol_note"] = "E14 frozen prompts; off=1-token readout, low/high=generation+possible repairs. Not a pure thinking comparison."
        # Validate/restore failure flags from original records rather than assuming 0.5 is valid.
        prediction_root = resolve(cfg["paths"]["dataset_dir"]).parent / "predictions"
        hashes = {}
        for tier in tiers:
            for tid in cfg["sampling"]["tasks"]:
                p = prediction_root / tier / f"{tid}.jsonl"
                hashes[str(p)] = file_hash(p)
                rows = {r["candidate_id"]: r for r in map(json.loads, p.read_text().splitlines()) if r}
                mask = frame.task_id == tid
                invalid = frame.loc[mask, "candidate_id"].map(lambda c: rows[c].get("invalid", False)).to_numpy(bool)
                indices = frame.index[mask][invalid]
                frame.loc[indices, f"verdict_{tier}"] = -1
                if f"prob_{tier}" in frame:
                    frame.loc[indices, f"prob_{tier}"] = np.nan
        provenance["prediction_sha256"] = hashes
    elif source == "current":
        manifest = freeze_manifest(cfg)
        tiers = list(cfg["tiers"])
        provenance["protocol_id"] = manifest["protocol_id"]
        provenance["protocol_note"] = "utility-v2 shared semantic rules; compare thinking within each readout."
        hashes = {}
        for tier in tiers:
            frame[f"verdict_{tier}"] = -1
            frame[f"prob_{tier}"] = np.nan
            for tid in cfg["sampling"]["tasks"]:
                path = resolve(cfg["paths"]["run_dir"]) / "predictions" / tier / f"{tid}.jsonl"
                rows = load_records(path, manifest["protocol_id"])
                mask = frame.task_id == tid
                if set(frame.loc[mask, "candidate_id"]) != set(rows):
                    raise ValueError(f"Incomplete or mismatched paired pool: {tier}/{tid}")
                hashes[str(path)] = file_hash(path)
                frame.loc[mask, f"verdict_{tier}"] = frame.loc[mask, "candidate_id"].map(lambda c: rows[c]["verdict"] if not rows[c]["invalid"] else -1)
                probabilities = frame.loc[mask, "candidate_id"].map(lambda c: rows[c].get("prob_true") if not rows[c]["invalid"] else np.nan)
                frame.loc[mask, f"prob_{tier}"] = pd.to_numeric(probabilities, errors="coerce").to_numpy(float)
        provenance["prediction_sha256"] = hashes
    else:
        raise ValueError("source must be historical or current")
    return frame.reset_index(drop=True), tiers, provenance


def run_analysis(cfg: dict[str, Any], source: str) -> dict[str, Any]:
    frame, tiers, provenance = load_analysis_pool(cfg, source)
    settings, seed = cfg["analysis"], cfg["seed"]
    pairs = settings["historical_pairs"] if source == "historical" else settings["pairs"]
    out = resolve(cfg["paths"]["run_dir"]) / source
    identity = {"config": cfg, "provenance": provenance,
                "analysis_code_sha256": {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}}
    analysis_id = digest(identity)
    previous = out / "analysis_manifest.json"
    if previous.exists() and json.loads(previous.read_text())["analysis_id"] != analysis_id:
        raise ValueError("Analysis inputs/config/code changed; choose a new run_dir")
    out.mkdir(parents=True, exist_ok=True)
    metrics, contrasts, heterogeneity, boundaries = [], [], [], {}
    objective_names = list(settings["objectives"])
    for tid, task in frame.groupby("task_id", sort=False):
        task = task.copy().reset_index(drop=True)
        y = task.label.to_numpy(int)
        groups = task.group_id.astype(str).to_numpy()
        predictions = {}
        for tier in tiers:
            predictions[(tier, "fixed")] = task[f"verdict_{tier}"].to_numpy(int)
            col = f"prob_{tier}"
            if col in task and task[col].notna().any():
                p = task[col].to_numpy(float)
                task[f"calibrated_{tier}"] = crossfit_probabilities(p, y, task.split.to_numpy(), groups)
        keys, utilities, preds_by_key = [], [], {}
        for mode in ("fixed", "oof_tau"):
            for tier in tiers:
                if mode == "oof_tau" and f"calibrated_{tier}" not in task:
                    continue
                for name, obj in settings["objectives"].items():
                    if mode == "fixed":
                        pred = predictions[(tier, mode)]
                    else:
                        p = task[f"calibrated_{tier}"].to_numpy(float)
                        tau = obj["L_FP"] / (obj["R_TP"] + obj["L_FP"] + obj["L_FN"])
                        pred = np.where(np.isfinite(p), (p >= tau).astype(int), -1)
                    key = (tier, mode, name)
                    keys.append(key)
                    preds_by_key[key] = pred
                    utilities.append(item_utility(y, pred, obj))
        values = np.column_stack(utilities)
        lookup = {key: i for i, key in enumerate(keys)}
        comparisons, comparison_info = [], []
        for mode in ("fixed", "oof_tau"):
            for a, b in pairs:
                for name in objective_names:
                    if (a, mode, name) in lookup and (b, mode, name) in lookup:
                        comparisons.append((lookup[a, mode, name], lookup[b, mode, name]))
                        comparison_info.append((a, b, mode, name))
        partitions = {"overall": pd.Series("all", index=task.index)}
        for feature in settings["features"]:
            partitions[feature], info = quantile_partition(task[feature])
            boundaries[f"{tid}::{feature}"] = info
        for fx, fy in settings["two_dim"]:
            # Persist both axes, including duplicate-edge collapse/missing behavior.
            bx, ix = quantile_partition(task[fx])
            by, iy = quantile_partition(task[fy])
            partitions[f"{fx}__x__{fy}"] = bx.astype(str) + "/" + by.astype(str)
            boundaries[f"{tid}::{fx}__x__{fy}"] = {"x": ix, "y": iy}
        for feature, labels in partitions.items():
            for bucket in sorted(labels.unique()):
                mask = (labels == bucket).to_numpy()
                sub_values, sub_groups = values[mask], groups[mask]
                n, n_g = int(mask.sum()), len(np.unique(sub_groups))
                boot, sums = cluster_draws(sub_values, sub_groups, settings["n_boot"], seed)
                boot = boot[:, 0, :]
                point = sub_values.mean(axis=0)
                lo, hi = np.quantile(boot, [settings["alpha"] / 2, 1 - settings["alpha"] / 2], axis=0)
                pvals = cluster_swap_pvalues(sums, point, n, comparisons, settings["n_permutations"], seed)
                common = {"task_id": tid, "feature": feature, "bin": bucket, "n": n,
                          "n_groups": n_g, "pos": int(y[mask].sum()), "neg": int((y[mask] == 0).sum()),
                          "low_sample": n < settings["min_items"] or n_g < settings["min_groups"]}
                for i, (tier, mode, name) in enumerate(keys):
                    metrics.append({**common, "tier": tier, "mode": mode, "objective": name,
                                    "utility": point[i], "ci_lo": lo[i], "ci_hi": hi[i],
                                    **classification(y[mask], preds_by_key[(tier, mode, name)][mask])})
                for j, ((a, b), (ta, tb, mode, name)) in enumerate(zip(comparisons, comparison_info)):
                    dist = boot[:, b] - boot[:, a]
                    low, high = np.quantile(dist, [settings["alpha"] / 2, 1 - settings["alpha"] / 2])
                    contrasts.append({**common, "tier_a": ta, "tier_b": tb, "mode": mode, "objective": name,
                                      "delta_utility_b_minus_a": point[b] - point[a],
                                      "ci_lo": low, "ci_hi": high, "p_value": pvals[j]})
            # Directly compare upgrade gains across lowest/highest feature buckets.
            ordered = sorted(b for b in labels.unique() if str(b).startswith("Q") and "/" not in str(b))
            if len(ordered) > 1:
                masks = np.column_stack([(labels == ordered[0]).to_numpy(), (labels == ordered[-1]).to_numpy()]).astype(float)
                draws, _ = cluster_draws(values, groups, settings["n_boot"], seed, masks)
                means = np.stack([values[masks[:, i].astype(bool)].mean(0) for i in (0, 1)])
                for (a, b), (ta, tb, mode, name) in zip(comparisons, comparison_info):
                    pt = (means[0, b] - means[0, a]) - (means[1, b] - means[1, a])
                    dist = (draws[:, 0, b] - draws[:, 0, a]) - (draws[:, 1, b] - draws[:, 1, a])
                    finite = dist[np.isfinite(dist)]
                    low, high = np.quantile(finite, [settings["alpha"] / 2, 1 - settings["alpha"] / 2]) if len(finite) else (np.nan, np.nan)
                    p = ((np.abs(finite - pt) >= abs(pt) - 1e-12).sum() + 1) / (len(finite) + 1) if len(finite) else np.nan
                    heterogeneity.append({"task_id": tid, "feature": feature, "tier_a": ta, "tier_b": tb,
                                          "mode": mode, "objective": name, "lower_bin": ordered[0], "upper_bin": ordered[-1],
                                          "delta_gain_lower_minus_upper": pt, "ci_lo": low, "ci_hi": high,
                                          "p_value": p, "test": "centered_cluster_bootstrap"})
        print(f"[{source}] {tid}: {len(task)} paired items, {len(keys)} utility strategies", flush=True)
    metric_df, diff_df, hetero_df = pd.DataFrame(metrics), pd.DataFrame(contrasts), pd.DataFrame(heterogeneity)
    for table in (diff_df, hetero_df):
        table["fdr_q"] = np.nan
        for _, group in table.groupby(["tier_a", "tier_b", "mode", "objective"]):
            valid = group.p_value.notna()
            table.loc[group.index[valid], "fdr_q"] = benjamini_hochberg(group.loc[valid, "p_value"].tolist())
    for name, table in (("bucket_metrics.csv", metric_df), ("paired_utility_differences.csv", diff_df), ("gain_heterogeneity.csv", hetero_df)):
        table.to_csv(out / name, index=False)
    (out / "bin_definitions.json").write_text(json.dumps(boundaries, indent=2, ensure_ascii=False) + "\n")
    result = {"analysis_id": analysis_id, **identity, "n_items": len(frame), "tiers": tiers,
              "output_dir": str(out), "n_metric_rows": len(metric_df), "n_contrasts": len(diff_df),
              "limitations": ["Exploratory analysis; previously inspected labels are not a new holdout.",
                              "OOF uncertainty is conditional on fitted calibration; raw/fixed is the primary comparison.",
                              "Cluster swaps assume exchangeability of model outcomes at the group level.",
                              "Grouping follows E14 query/game IDs; cross-query reused products are not independent new evidence.",
                              "No cost, latency, economic thresholds, or causal architecture claims are estimated."]}
    previous.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    return result
