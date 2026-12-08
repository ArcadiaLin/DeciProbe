"""Metrics, Platt calibration, utility/loss evaluation, clustered bootstrap CIs, and Pareto analysis."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


def optimal_tau(obj: dict[str, float]) -> float:
    r_tp = float(obj["R_TP"])
    l_fp = float(obj["L_FP"])
    l_fn = float(obj["L_FN"])
    return l_fp / (r_tp + l_fp + l_fn)


def per_item_utility(y_true: np.ndarray, y_pred: np.ndarray, obj: dict[str, float]) -> np.ndarray:
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    u = np.zeros(len(y), dtype=float)
    u[(y == 1) & (p == 1)] = float(obj["R_TP"])
    u[(y == 0) & (p == 1)] = -float(obj["L_FP"])
    u[(y == 1) & (p == 0)] = -float(obj["L_FN"])
    return u


def per_item_error_loss(y_true: np.ndarray, y_pred: np.ndarray, obj: dict[str, float]) -> np.ndarray:
    """Direct error loss (L_FP * FP + L_FN * FN); 0 on correct decisions."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    loss = np.zeros(len(y), dtype=float)
    loss[(y == 0) & (p == 1)] = float(obj["L_FP"])
    loss[(y == 1) & (p == 0)] = float(obj["L_FN"])
    return loss


def per_item_utility_regret(y_true: np.ndarray, y_pred: np.ndarray, obj: dict[str, float]) -> np.ndarray:
    """Exact utility regret U_oracle - U_model = (R_TP + L_FN)*FN + L_FP*FP."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_pred, dtype=int)
    reg = np.zeros(len(y), dtype=float)
    reg[(y == 0) & (p == 1)] = float(obj["L_FP"])
    reg[(y == 1) & (p == 0)] = float(obj["R_TP"]) + float(obj["L_FN"])
    return reg


def logit_arr(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(pc / (1.0 - pc))


def fit_platt(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Regularized 1D Platt scaling on logits (identical to E10 common.py)."""
    y_arr = np.asarray(y, dtype=int)
    if len(np.unique(y_arr)) < 2 or len(y_arr) < 4:
        pi = (float(y_arr.sum()) + 0.5) / (len(y_arr) + 1.0)
        return {"a": 1.0, "b": math.log(pi / (1.0 - pi)), "degenerate": 1.0}
    x = logit_arr(probs).reshape(-1, 1)
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    lr.fit(x, y_arr)
    return {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0]), "degenerate": 0.0}


def apply_platt(probs: np.ndarray, cal: dict[str, float]) -> np.ndarray:
    z = cal["a"] * logit_arr(probs) + cal["b"]
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=float), 1e-9, 1.0 - 1e-9)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray | None = None,
) -> dict[str, float]:
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    n = len(y)
    acc = (tp + tn) / n if n > 0 else float("nan")
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    out: dict[str, float] = {
        "n": float(n),
        "pos": float(y.sum()),
        "gold_rate": float(y.mean()) if n > 0 else float("nan"),
        "pred_rate": float(pred.mean()) if n > 0 else float("nan"),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "accuracy": float(acc),
        "error_rate": float(1.0 - acc) if n > 0 else float("nan"),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "fpr": float(fpr),
        "fnr": float(fnr),
    }
    if probs is not None:
        p = np.clip(np.asarray(probs, dtype=float), 1e-9, 1.0 - 1e-9)
        out["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else float("nan")
        out["brier"] = float(np.mean((p - y) ** 2))
        out["ece"] = compute_ece(y, p)
        out["mean_p"] = float(p.mean())
    else:
        out["auc"] = float("nan")
        out["brier"] = float("nan")
        out["ece"] = float("nan")
        out["mean_p"] = float("nan")
    return out


def cluster_bootstrap_ci(
    values_fn,
    clusters: list[str],
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Entity/group-clustered nonparametric bootstrap 95% CI."""
    cl_to_idx: dict[str, list[int]] = {}
    for i, c in enumerate(clusters):
        cl_to_idx.setdefault(str(c), []).append(i)
    cl_keys = sorted(cl_to_idx.keys())
    cl_arrays = [np.asarray(cl_to_idx[k], dtype=int) for k in cl_keys]
    n_cl = len(cl_arrays)
    all_idx = np.arange(len(clusters), dtype=int)
    point = float(values_fn(all_idx))
    if n_cl <= 1:
        return point, point, point
    rng = np.random.default_rng(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_cl, size=n_cl)
        idx = np.concatenate([cl_arrays[d] for d in draw])
        v = float(values_fn(idx))
        if not math.isnan(v):
            boots.append(v)
    if not boots:
        return point, float("nan"), float("nan")
    lo = float(np.quantile(boots, alpha / 2.0))
    hi = float(np.quantile(boots, 1.0 - alpha / 2.0))
    return point, lo, hi


def mark_pareto_frontier(costs: list[float], utilities: list[float]) -> list[bool]:
    """Return True for each point not strictly dominated (lower-or-equal cost AND higher-or-equal utility with at least one strict)."""
    n = len(costs)
    is_pareto = [True] * n
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if costs[j] <= costs[i] + 1e-12 and utilities[j] >= utilities[i] - 1e-12:
                if costs[j] < costs[i] - 1e-12 or utilities[j] > utilities[i] + 1e-12:
                    is_pareto[i] = False
                    break
    return is_pareto
