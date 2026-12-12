"""Shared cost, calibration, utility and bootstrap helpers for E17.

Cost rule (README §7): card-seconds are always `measured rate x tokens`, never a
per-segment wall-clock allocation. This is what makes the E16 recheck possible —
E16's 2B segment contains 72,159 reused rows, so any per-item cost derived from
segment wall time is distorted for that tier.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Measured rates
# ---------------------------------------------------------------------------

def tier_rates_card_sec_per_1m(ledger_path: Path, segment_event: str = "task_segment") -> dict[str, float]:
    """Aggregate measured card-seconds per 1M input tokens, per tier.

    Only segments that actually ran inference contribute. Cache-reuse events carry
    zero cost and zero tokens and must not enter the rate.
    """
    tok: dict[str, float] = {}
    sec: dict[str, float] = {}
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev.get("event_type") != segment_event:
            continue
        if not int(ev.get("items_written", 0)):
            continue
        t = str(ev["tier"])
        n_tok = float(ev.get("input_tokens", 0.0))
        if n_tok <= 0:
            continue
        tok[t] = tok.get(t, 0.0) + n_tok
        sec[t] = sec.get(t, 0.0) + float(ev.get("gpu_card_sec", 0.0))
    return {t: sec[t] / (tok[t] / 1e6) for t in tok if tok[t] > 0}


def segment_rates_card_sec_per_1m(
    ledger_path: Path, segment_event: str = "structure_segment"
) -> dict[tuple[str, str, str, int], float]:
    """Aggregate measured card-seconds per 1M input tokens per (tier, structure, task_id, k).

    Preserves super-linear prefill slowdowns on long grouped tasks (e.g. BioDEX k=8)
    instead of averaging them together with short truncation/score segments.
    """
    tok: dict[tuple[str, str, str, int], float] = {}
    sec: dict[tuple[str, str, str, int], float] = {}
    if not ledger_path.exists():
        return {}
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        ev = json.loads(line)
        if ev.get("event_type") != segment_event:
            continue
        if not int(ev.get("items_written", 0)):
            continue
        n_tok = float(ev.get("input_tokens", 0.0))
        if n_tok <= 0:
            continue
        key = (
            str(ev["tier"]),
            str(ev.get("structure", "")),
            str(ev.get("task_id", "")),
            int(ev.get("k") or 0),
        )
        tok[key] = tok.get(key, 0.0) + n_tok
        sec[key] = sec.get(key, 0.0) + float(ev.get("gpu_card_sec", 0.0))
    return {k: sec[k] / (tok[k] / 1e6) for k in tok if tok[k] > 0}


def item_card_ms(prompt_tokens: float, rate_card_sec_per_1m: float) -> float:
    return float(prompt_tokens) / 1e6 * float(rate_card_sec_per_1m) * 1000.0


# ---------------------------------------------------------------------------
# Platt calibration (fit on cal, frozen, applied to test)
# ---------------------------------------------------------------------------

def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def fit_platt(scores: Sequence[float], labels: Sequence[int], max_iter: int = 100) -> dict[str, float]:
    """Newton-Raphson logistic fit of `label ~ a * score + b`.

    `scores` are already on a real-valued scale (use `logit(p)` for probabilities,
    the raw expected level for S4). Returns degenerate-safe coefficients.
    """
    x = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10 or len(np.unique(y)) < 2:
        base = float(np.clip(y.mean(), 1e-4, 1 - 1e-4)) if len(y) else 0.5
        return {"a": 0.0, "b": float(np.log(base / (1 - base))), "degenerate": 1.0, "n": float(len(x))}
    # Regularized two-parameter logistic fit; line search remains stable on
    # perfectly separable small bins and constant scores.
    from scipy.optimize import minimize
    def loss(params):
        a, b = params
        z = a * x + b
        residual = 1 / (1 + np.exp(-np.clip(z, -40, 40))) - y
        return (np.logaddexp(0, z).sum() - np.dot(y, z) + 0.5e-6 * a*a,
                [np.dot(residual, x) + 1e-6*a, residual.sum()])
    fit = minimize(loss, [1., 0.], jac=True, method="L-BFGS-B", options={"maxiter": max_iter})
    a, b = fit.x
    return {"a": float(a), "b": float(b), "degenerate": 0.0, "n": float(len(x))}


def apply_platt(scores: Sequence[float], cal: dict[str, float]) -> np.ndarray:
    z = cal["a"] * np.asarray(scores, dtype=float) + cal["b"]
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def bayes_threshold(obj: dict[str, float]) -> float:
    """tau* = L_FP / (R_TP + L_FP + L_FN)."""
    return float(obj["L_FP"]) / (float(obj["R_TP"]) + float(obj["L_FP"]) + float(obj["L_FN"]))


def item_utility(label: int, decision: int, obj: dict[str, float]) -> float:
    if label == 1 and decision == 1:
        return float(obj["R_TP"])
    if label == 1 and decision == 0:
        return -float(obj["L_FN"])
    if label == 0 and decision == 1:
        return -float(obj["L_FP"])
    return 0.0


def utility_vector(labels: Sequence[int], decisions: Sequence[int], obj: dict[str, float]) -> np.ndarray:
    return np.array([item_utility(int(y), int(d), obj) for y, d in zip(labels, decisions)], dtype=float)


# ---------------------------------------------------------------------------
# Paired cluster bootstrap
# ---------------------------------------------------------------------------

def paired_cluster_bootstrap(
    clusters: Sequence[str],
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261211,
) -> dict[str, float]:
    """Bootstrap the paired difference mean(a) - mean(b), resampling whole clusters."""
    rng = np.random.default_rng(seed)
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    c = np.asarray([str(x) for x in clusters])
    if len(a) != len(b) or len(a) != len(c):
        raise ValueError("paired bootstrap requires aligned arrays")
    uniq, inverse = np.unique(c, return_inverse=True)
    sums = np.bincount(inverse, weights=a-b)
    counts = np.bincount(inverse)
    d_obs = float(a.mean() - b.mean()) if len(a) else 0.0
    if len(uniq) < 2 or not len(a):
        return {"diff": d_obs, "ci_lo": float("nan"), "ci_hi": float("nan"), "p_two_sided": float("nan"), "n_clusters": int(len(uniq))}
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        pick = rng.integers(len(uniq), size=len(uniq))
        draws[i] = sums[pick].sum() / counts[pick].sum()
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    # Two-sided percentile-inversion p-value: strictly consistent with [lo, hi]
    # even on sparse, skewed distributions (prevents p=0 when 0 lies inside the CI).
    p = 2.0 * min(float((draws <= 0.0).mean()), float((draws >= 0.0).mean()))
    return {
        "diff": d_obs, "ci_lo": float(lo), "ci_hi": float(hi),
        "p_two_sided": float(min(1.0, p)), "n_clusters": int(len(uniq)),
    }


def paired_dyadic_bootstrap(
    left_entities: Sequence[str],
    right_entities: Sequence[str],
    values_a: Sequence[float],
    values_b: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261211,
) -> dict[str, float]:
    """Entity-level dyadic bootstrap for self-join pair data.

    Resamples the shared entity pool E with replacement and weights each observed
    pair (u, v) by w_u * w_v, capturing both left- and right-entity dependence.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    l_keys = [str(x) for x in left_entities]
    r_keys = [str(x) for x in right_entities]
    if len(a) != len(b) or len(a) != len(l_keys) or len(a) != len(r_keys):
        raise ValueError("dyadic bootstrap requires aligned arrays")
    diff = a - b
    d_obs = float(diff.mean()) if len(diff) else 0.0
    uniq = sorted(set(l_keys) | set(r_keys))
    m = len(uniq)
    if m < 2 or not len(diff):
        return {"diff": d_obs, "ci_lo": float("nan"), "ci_hi": float("nan"), "p_two_sided": float("nan"), "n_clusters": m}
    idx = {u: i for i, u in enumerate(uniq)}
    sum_mat = np.zeros((m, m), dtype=float)
    cnt_mat = np.zeros((m, m), dtype=float)
    for lk, rk, val in zip(l_keys, r_keys, diff):
        li, ri = idx[lk], idx[rk]
        sum_mat[li, ri] += val
        cnt_mat[li, ri] += 1.0
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        pick = rng.integers(m, size=m)
        w = np.bincount(pick, minlength=m).astype(float)
        denom = float(w @ cnt_mat @ w)
        draws[i] = float(w @ sum_mat @ w) / denom if denom > 0.0 else d_obs
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    p = 2.0 * min(float((draws <= 0.0).mean()), float((draws >= 0.0).mean()))
    return {
        "diff": d_obs, "ci_lo": float(lo), "ci_hi": float(hi),
        "p_two_sided": float(min(1.0, p)), "n_clusters": m,
    }


def bootstrap_statistic(
    clusters: Sequence[str],
    stat_fn: Callable[[np.ndarray], float],
    n_items: int,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261211,
) -> dict[str, float]:
    """Cluster bootstrap of an arbitrary statistic over item indices.

    `stat_fn` receives an index array into the item arrays and returns a scalar.
    Used for the tier-interaction contrast, which is not a simple paired mean.
    """
    rng = np.random.default_rng(seed)
    c = np.asarray([str(x) for x in clusters])
    uniq = np.unique(c)
    idx_by_cluster = {u: np.flatnonzero(c == u) for u in uniq}
    obs = stat_fn(np.arange(n_items))
    if len(uniq) < 2:
        return {"stat": float(obs), "ci_lo": float("nan"), "ci_hi": float("nan"), "n_clusters": int(len(uniq))}
    draws = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        draws[i] = stat_fn(np.concatenate([idx_by_cluster[u] for u in pick]))
    lo, hi = np.quantile(draws[np.isfinite(draws)], [alpha / 2, 1 - alpha / 2])
    return {"stat": float(obs), "ci_lo": float(lo), "ci_hi": float(hi), "n_clusters": int(len(uniq))}


def benjamini_hochberg(pvals: Sequence[float], alpha: float = 0.05) -> list[bool]:
    p = np.asarray(pvals, dtype=float)
    ok = np.isfinite(p)
    out = np.zeros(len(p), dtype=bool)
    if not ok.any():
        return out.tolist()
    idx = np.flatnonzero(ok)
    order = idx[np.argsort(p[idx])]
    m = len(order)
    thresh = alpha * (np.arange(1, m + 1) / m)
    passed = p[order] <= thresh
    if passed.any():
        last = int(np.flatnonzero(passed)[-1])
        out[order[: last + 1]] = True
    return out.tolist()


# ---------------------------------------------------------------------------
# Prefill cost curve
# ---------------------------------------------------------------------------

def fit_prefill_curve(samples: Iterable[tuple[float, float]]) -> dict[str, float]:
    """Fit card_ms ~ c0 + c1 * tokens + c2 * tokens^2 by least squares.

    The quadratic term is the quantity of interest: with RadixCache disabled and
    bidirectional attention, cost may grow super-linearly in input length. A
    positive c2 means grouped structures save less than the naive 1/k figure.
    """
    pts = [(float(t), float(ms)) for t, ms in samples if t > 0 and math.isfinite(ms)]
    if len(pts) < 8:
        return {"n": float(len(pts)), "c0": float("nan"), "c1": float("nan"), "c2": float("nan"), "r2": float("nan")}
    x = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    A = np.vstack([np.ones_like(x), x, x ** 2]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {
        "n": float(len(pts)), "c0": float(coef[0]), "c1": float(coef[1]), "c2": float(coef[2]),
        "r2": float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "superlinear": bool(coef[2] > 0),
    }
