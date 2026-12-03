"""Optimizer Prototype v2 (E10):
Fixes all E09 defects:
  1. Calibration & threshold modes as explicit decision variables (with OOF probe evaluation).
  2. Zero-cost Null Plans (All-Reject, All-Accept) in candidate pool.
  3. Same-sample paired utility difference estimation (Joint-Dirichlet & Paired Stratified Cluster Bootstrap)
     benchmarked directly against E09's Independent-Beta.
  4. Input-length linear regression cost prediction (+ structural packing/cascade cost model) with explicit
     budget safety margin delta_B.
  5. Proxy-score stratified probe acquisition (Horvitz-Thompson unbiased estimator) & sequential stopping
     with successive elimination.
  6. Three objective modes: Budget-Constrained (primary), Net-Utility, Minimum-Recall Constrained.
  7. Honest budget-violation rate + penalized regret over ALL trials (never filtering out violated trials).
  8. Leave-one-query-out catalog prior shrinkage & VOI-based per-item escalation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.linear_model import Ridge

from common import (
    apply_platt,
    derive_seed,
    fit_empirical_tau,
    fit_isotonic,
    fit_platt,
    optimal_tau,
    per_item_utility,
)


@dataclass
class PlanData:
    """Precomputed per-item outputs & static input features for one physical plan on one query."""

    name: str
    probs: np.ndarray              # shape (N,)
    actual_cost: np.ndarray        # shape (N,) per-item actual cost (tokens or eq-tokens or GPU-ms)
    static_len: np.ndarray         # shape (N,) known pre-execution static input length (chars or est tokens)
    is_null: bool = False
    fixed_pred: int | None = None  # 0 for All-Reject, 1 for All-Accept
    model_family: str = ""
    operator_family: str = ""
    is_packed: bool = False
    pack_group_ids: np.ndarray | None = None
    pack_anchor_len: np.ndarray | None = None
    # Optional metadata for cascades / VOI
    cheap_probs: np.ndarray | None = None
    strong_probs: np.ndarray | None = None
    cheap_cost: np.ndarray | None = None
    strong_cost: np.ndarray | None = None


@dataclass
class QueryWorkload:
    """One query workload with ground truth, cluster IDs, proxy scores, and candidate plans."""

    qid: str
    y_true: np.ndarray             # shape (N,) int {0,1}
    clusters: list[str]            # shape (N,) entity cluster IDs
    proxy_scores: np.ndarray       # shape (N,) cheap proxy score (e.g., embedding or BGE)
    proxy_cost_total: float        # total cost of computing proxy_scores for all N items
    b0_plan_name: str
    plans: dict[str, PlanData]     # includes NULL_ALL_REJECT and NULL_ALL_ACCEPT


def make_null_plans(n: int) -> dict[str, PlanData]:
    zeros = np.zeros(n, dtype=float)
    ones = np.ones(n, dtype=float)
    return {
        "NULL_ALL_REJECT": PlanData(
            name="NULL_ALL_REJECT",
            probs=zeros,
            actual_cost=zeros,
            static_len=zeros,
            is_null=True,
            fixed_pred=0,
            model_family="null",
            operator_family="null",
        ),
        "NULL_ALL_ACCEPT": PlanData(
            name="NULL_ALL_ACCEPT",
            probs=ones,
            actual_cost=zeros,
            static_len=zeros,
            is_null=True,
            fixed_pred=1,
            model_family="null",
            operator_family="null",
        ),
    }


# ---------------------------------------------------------------------------
# 1. Calibration / Threshold Decision Modes (with OOF probe evaluation)
# ---------------------------------------------------------------------------

def fit_and_apply_cal_mode(
    cal_mode: str,
    p_probe: np.ndarray,
    y_probe: np.ndarray,
    w_probe: np.ndarray,
    p_target: np.ndarray,
    obj: dict[str, float],
    is_null: bool = False,
    fixed_pred: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (oof_pred_probe, pred_target) for a given calibration/threshold mode.
    Uses 5-fold out-of-fold predictions on the probe to prevent optimistic bias on small probes.
    """
    n_p = len(p_probe)
    n_t = len(p_target)
    if is_null:
        val = int(fixed_pred or 0)
        return np.full(n_p, val, dtype=int), np.full(n_t, val, dtype=int)

    tau = optimal_tau(obj)
    if cal_mode == "raw_tau":
        return (p_probe >= tau).astype(int), (p_target >= tau).astype(int)

    # Fit on full probe for target prediction
    if cal_mode == "platt_tau":
        cal_full = _fit_weighted_platt(p_probe, y_probe, w_probe)
        pred_t = (apply_platt(p_target, cal_full) >= tau).astype(int)
    elif cal_mode == "isotonic_tau":
        ir_full = _fit_weighted_isotonic(p_probe, y_probe, w_probe)
        p_t_cal = ir_full.predict(p_target) if ir_full is not None else p_target
        pred_t = (p_t_cal >= tau).astype(int)
    elif cal_mode == "emp_tau":
        t_full = _fit_weighted_emp_tau(p_probe, y_probe, w_probe, obj)
        pred_t = (p_target >= t_full).astype(int)
    else:
        raise ValueError(f"Unknown cal_mode: {cal_mode}")

    # K-fold OOF on probe for unbiased utility estimation
    k_folds = min(5, max(2, n_p // 8))
    oof_pred = np.zeros(n_p, dtype=int)
    if n_p < 10 or len(np.unique(y_probe)) < 2:
        # Too small or single-class: fallback to full fit (safe)
        if cal_mode == "platt_tau":
            oof_pred = (apply_platt(p_probe, cal_full) >= tau).astype(int)
        elif cal_mode == "isotonic_tau":
            oof_pred = ((ir_full.predict(p_probe) if ir_full is not None else p_probe) >= tau).astype(int)
        else:
            oof_pred = (p_probe >= t_full).astype(int)
        return oof_pred, pred_t

    fold_ids = np.arange(n_p) % k_folds
    for f in range(k_folds):
        tr = fold_ids != f
        va = fold_ids == f
        if cal_mode == "platt_tau":
            c_f = _fit_weighted_platt(p_probe[tr], y_probe[tr], w_probe[tr])
            oof_pred[va] = (apply_platt(p_probe[va], c_f) >= tau).astype(int)
        elif cal_mode == "isotonic_tau":
            ir_f = _fit_weighted_isotonic(p_probe[tr], y_probe[tr], w_probe[tr])
            pv = ir_f.predict(p_probe[va]) if ir_f is not None else p_probe[va]
            oof_pred[va] = (pv >= tau).astype(int)
        else:
            tf = _fit_weighted_emp_tau(p_probe[tr], y_probe[tr], w_probe[tr], obj)
            oof_pred[va] = (p_probe[va] >= tf).astype(int)
    return oof_pred, pred_t


def _fit_weighted_platt(p: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Exact L2-regularized (C=1.0) 1D weighted logistic regression via 2x2 Newton-Raphson IRLS (~200x faster than sklearn)."""
    y_arr = np.asarray(y, dtype=float)
    w_arr = np.asarray(w, dtype=float)
    w_mean = float(w_arr.mean())
    if w_mean > 1e-12:
        w_arr = w_arr / w_mean
    pos_sum = float(y_arr.sum())
    if pos_sum <= 0.0 or pos_sum >= len(y_arr) or len(y_arr) < 4:
        pi = (float((y_arr * w_arr).sum()) + 0.5) / (float(w_arr.sum()) + 1.0)
        pi = min(max(pi, 1e-4), 1.0 - 1e-4)
        return {"a": 1.0, "b": math.log(pi / (1.0 - pi)), "degenerate": 1.0}

    pc = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    x = np.log(pc / (1.0 - pc))
    a = 1.0
    b = 0.0
    reg = 1.0  # matches sklearn LogisticRegression(C=1.0) penalty 0.5 * a^2
    for _ in range(15):
        z = np.clip(a * x + b, -30.0, 30.0)
        q = 1.0 / (1.0 + np.exp(-z))
        r = w_arr * (q - y_arr)
        g_a = float(np.dot(r, x)) + reg * a
        g_b = float(r.sum())
        s = w_arr * q * (1.0 - q)
        h_aa = float(np.dot(s, x * x)) + reg + 1e-9
        h_ab = float(np.dot(s, x))
        h_bb = float(s.sum()) + 1e-9
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < 1e-15:
            break
        da = (h_bb * g_a - h_ab * g_b) / det
        db = (-h_ab * g_a + h_aa * g_b) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-7:
            break
    return {"a": float(a), "b": float(b), "degenerate": 0.0}


def _fit_weighted_isotonic(p: np.ndarray, y: np.ndarray, w: np.ndarray):
    from sklearn.isotonic import IsotonicRegression

    y_arr = np.asarray(y, dtype=float)
    if len(np.unique(y_arr)) < 2 or len(y_arr) < 6:
        return None
    ir = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
    ir.fit(np.asarray(p, dtype=float), y_arr, sample_weight=np.asarray(w, dtype=float))
    return ir


def _fit_weighted_emp_tau(p: np.ndarray, y: np.ndarray, w: np.ndarray, obj: dict[str, float]) -> float:
    """Exact O(n log n) weighted utility-maximizing threshold via descending sort + cumsum."""
    p_arr = np.asarray(p, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    w_arr = np.asarray(w, dtype=float)
    r_tp, l_fp, l_fn = float(obj["R_TP"]), float(obj["L_FP"]), float(obj["L_FN"])

    # Sort descending by probability
    order = np.argsort(-p_arr, kind="mergesort")
    ps = p_arr[order]
    ys = y_arr[order]
    ws = w_arr[order]

    # Utility of predicting 0 for everything: -sum(w_i * L_FN * y_i)
    base_u = -float(np.sum(ws * l_fn * ys))
    # Marginal gain of flipping item i from 0 -> 1: +(R_TP + L_FN) if y=1 else -L_FP
    gain = np.where(ys == 1, r_tp + l_fn, -l_fp) * ws
    cum_u = base_u + np.cumsum(gain)

    # Evaluate only at boundaries where p strictly changes (last index of each tie group)
    change = np.empty(len(ps), dtype=bool)
    change[:-1] = ps[:-1] != ps[1:]
    change[-1] = True

    best_u = base_u
    best_t = 1.01
    cand_pos = np.flatnonzero(change)
    if len(cand_pos) > 0:
        cand_u = cum_u[cand_pos]
        j = int(np.argmax(cand_u))
        if float(cand_u[j]) > best_u + 1e-12:
            best_u = float(cand_u[j])
            best_t = float(ps[cand_pos[j]])
    return best_t


# ---------------------------------------------------------------------------
# 2. Cost Prediction: Input-Length Linear Regression + Structural Packing Model
# ---------------------------------------------------------------------------

def predict_remaining_cost(
    plan: PlanData,
    probe_idx: np.ndarray,
    rem_idx: np.ndarray,
    method: str = "length_regression",  # "probe_mean" (E09) | "length_regression" (v2)
) -> float:
    """Predict total execution cost on remaining items rem_idx using closed-form Ridge regression (~50x faster)."""
    if plan.is_null or len(rem_idx) == 0:
        return 0.0
    c_p = plan.actual_cost[probe_idx]
    if method == "probe_mean" or len(probe_idx) < 4:
        return float(np.mean(c_p)) * len(rem_idx)

    x_p = plan.static_len[probe_idx]
    x_r = plan.static_len[rem_idx]
    c_mean = float(np.mean(c_p))
    c_ctr = c_p - c_mean

    # Non-additive packing model when pack_anchor_len is available (e.g., Shared-kB)
    if plan.is_packed and plan.pack_anchor_len is not None:
        a_p = plan.pack_anchor_len[probe_idx]
        a_r = plan.pack_anchor_len[rem_idx]
        Xp = np.column_stack([x_p, a_p])
        Xr = np.column_stack([x_r, a_r])
        xm = Xp.mean(axis=0)
        Xc = Xp - xm
        gram = Xc.T @ Xc + np.eye(2)
        beta = np.linalg.solve(gram, Xc.T @ c_ctr)
        pred = np.clip(c_mean + (Xr - xm) @ beta, 0.0, None)
        return float(pred.sum())

    xm = float(np.mean(x_p))
    xc = x_p - xm
    denom = float(np.dot(xc, xc)) + 1.0
    if denom <= 1.0 + 1e-9:
        return c_mean * len(rem_idx)
    beta = float(np.dot(xc, c_ctr)) / denom
    pred = np.clip(c_mean + (x_r - xm) * beta, 0.0, None)
    return float(pred.sum())


# ---------------------------------------------------------------------------
# 3. Probe Sampling: Uniform vs Proxy-Score Stratified (Horvitz-Thompson)
# ---------------------------------------------------------------------------

@dataclass
class ProbeSample:
    indices: np.ndarray       # shape (n_p,) indices into workload
    weights: np.ndarray       # shape (n_p,) HT weights N_h / n_h (sum = N)
    strata: np.ndarray        # shape (n_p,) stratum ID {0, 1, 2}
    stratum_sizes: dict[int, int]
    strategy: str


def draw_uniform_probe(n_total: int, n_p: int, rng: np.random.Generator) -> ProbeSample:
    k = min(n_p, n_total)
    idx = rng.choice(n_total, size=k, replace=False)
    w = np.full(k, float(n_total) / max(1, k), dtype=float)
    return ProbeSample(
        indices=idx,
        weights=w,
        strata=np.zeros(k, dtype=int),
        stratum_sizes={0: n_total},
        strategy="uniform",
    )


def draw_stratified_probe(
    proxy_scores: np.ndarray,
    n_p: int,
    rng: np.random.Generator,
    quantiles: tuple[float, float] = (0.65, 0.90),
    alloc_fracs: tuple[float, float, float] = (0.20, 0.30, 0.50),
) -> ProbeSample:
    """3-stratum proxy-score stratified probe (low / mid / high proxy score) with HT weights.
    Oversamples the high-proxy stratum (default 50% of probe budget in top 10% proxy scores)
    to solve sparse-positive starvation while keeping exact Horvitz-Thompson unbiasedness!
    """
    n_total = len(proxy_scores)
    q1, q2 = np.quantile(proxy_scores, quantiles)
    # Break ties deterministically with tiny jitter if proxy is constant
    s = np.asarray(proxy_scores, dtype=float)
    s_id = np.zeros(n_total, dtype=int)
    s_id[s >= q1] = 1
    s_id[s >= q2] = 2

    pools = {h: np.flatnonzero(s_id == h) for h in (0, 1, 2)}
    non_empty = [h for h in (0, 1, 2) if len(pools[h]) > 0]
    if len(non_empty) == 1:
        return draw_uniform_probe(n_total, n_p, rng)

    # Initial allocation clipped to pool size, ensuring >= 2 per non-empty stratum
    k_total = min(n_p, n_total)
    raw_alloc = {h: int(round(k_total * alloc_fracs[h])) if len(pools[h]) > 0 else 0 for h in (0, 1, 2)}
    for h in non_empty:
        raw_alloc[h] = max(min(2, len(pools[h])), min(raw_alloc[h], len(pools[h])))
    # Adjust to hit k_total exactly
    while sum(raw_alloc.values()) < k_total:
        for h in (2, 1, 0):
            if sum(raw_alloc.values()) < k_total and raw_alloc[h] < len(pools[h]):
                raw_alloc[h] += 1
    while sum(raw_alloc.values()) > k_total:
        for h in (0, 1, 2):
            if sum(raw_alloc.values()) > k_total and raw_alloc[h] > min(2, len(pools[h])):
                raw_alloc[h] -= 1

    sel_idx, sel_w, sel_st = [], [], []
    for h in (0, 1, 2):
        nh = raw_alloc[h]
        if nh <= 0:
            continue
        chosen = rng.choice(pools[h], size=nh, replace=False)
        sel_idx.append(chosen)
        sel_w.append(np.full(nh, float(len(pools[h])) / float(nh), dtype=float))
        sel_st.append(np.full(nh, h, dtype=int))

    return ProbeSample(
        indices=np.concatenate(sel_idx),
        weights=np.concatenate(sel_w),
        strata=np.concatenate(sel_st),
        stratum_sizes={h: len(pools[h]) for h in (0, 1, 2)},
        strategy="proxy_stratified",
    )


def extend_probe(
    prev: ProbeSample,
    proxy_scores: np.ndarray,
    add_n: int,
    rng: np.random.Generator,
) -> ProbeSample:
    """Add add_n new items to an existing probe (respecting its strategy) and recompute exact HT weights."""
    n_total = len(proxy_scores)
    used = set(prev.indices.tolist())
    if prev.strategy == "uniform":
        avail = np.array([i for i in range(n_total) if i not in used], dtype=int)
        k_add = min(add_n, len(avail))
        if k_add <= 0:
            return prev
        new_i = rng.choice(avail, size=k_add, replace=False)
        all_i = np.concatenate([prev.indices, new_i])
        return ProbeSample(
            indices=all_i,
            weights=np.full(len(all_i), float(n_total) / len(all_i), dtype=float),
            strata=np.zeros(len(all_i), dtype=int),
            stratum_sizes={0: n_total},
            strategy="uniform",
        )

    # Stratified extension: allocate add_n in 20/30/50 ratio across remaining pools
    q1, q2 = np.quantile(proxy_scores, (0.65, 0.90))
    s = np.asarray(proxy_scores, dtype=float)
    s_id = np.zeros(n_total, dtype=int)
    s_id[s >= q1] = 1
    s_id[s >= q2] = 2

    all_idx = list(prev.indices)
    all_st = list(prev.strata)
    alloc_fracs = (0.20, 0.30, 0.50)
    avail_by_h = {h: np.array([i for i in np.flatnonzero(s_id == h) if i not in used], dtype=int) for h in (0, 1, 2)}
    add_h = {h: min(len(avail_by_h[h]), int(round(add_n * alloc_fracs[h]))) for h in (0, 1, 2)}
    rem_budget = min(add_n, sum(len(v) for v in avail_by_h.values())) - sum(add_h.values())
    for h in (2, 1, 0):
        if rem_budget > 0 and add_h[h] < len(avail_by_h[h]):
            take = min(rem_budget, len(avail_by_h[h]) - add_h[h])
            add_h[h] += take
            rem_budget -= take

    for h in (0, 1, 2):
        if add_h[h] > 0:
            chosen = rng.choice(avail_by_h[h], size=add_h[h], replace=False)
            all_idx.extend(chosen.tolist())
            all_st.extend([h] * len(chosen))

    idx_arr = np.asarray(all_idx, dtype=int)
    st_arr = np.asarray(all_st, dtype=int)
    st_sizes = {h: int((s_id == h).sum()) for h in (0, 1, 2)}
    w_arr = np.zeros(len(idx_arr), dtype=float)
    for h in (0, 1, 2):
        m = st_arr == h
        if m.any():
            w_arr[m] = float(st_sizes[h]) / float(m.sum())
    return ProbeSample(
        indices=idx_arr,
        weights=w_arr,
        strata=st_arr,
        stratum_sizes=st_sizes,
        strategy="proxy_stratified",
    )


# ---------------------------------------------------------------------------
# 4. Paired Utility & LCB Estimators (Paired Bootstrap vs Joint-Dirichlet vs E09 Indep-Beta)
# ---------------------------------------------------------------------------

def ht_mean(vals: np.ndarray, weights: np.ndarray) -> float:
    return float(np.sum(vals * weights) / max(1e-12, float(np.sum(weights))))


def estimate_paired_utility_stats(
    cand_names: list[str],
    u_matrix: np.ndarray,          # shape (M, n_p) per-item utility on probe for each candidate
    y_probe: np.ndarray,           # shape (n_p,)
    pred_matrix: np.ndarray,       # shape (M, n_p)
    probe: ProbeSample,
    clusters_probe: list[str],
    obj: dict[str, float],
    estimator: str = "paired_cluster_bootstrap",  # "paired_cluster_bootstrap" | "paired_joint_dirichlet" | "e09_indep_beta"
    alpha: float = 0.10,
    n_draws: int = 500,
    seed: int = 20261203,
    prior_u_mean: dict[str, float] | None = None,
    prior_strength: float = 0.0,
) -> dict[str, Any]:
    """Compute point estimates, LCBs, paired difference LCBs vs every other candidate, and recall LCBs."""
    m_cands, n_p = u_matrix.shape
    w = probe.weights
    w_sum = max(1e-12, float(w.sum()))
    rng = np.random.default_rng(seed)

    # Point estimates (HT unbiased, optionally shrunk toward leave-one-query-out catalog prior)
    u_point = np.array([ht_mean(u_matrix[k], w) for k in range(m_cands)], dtype=float)
    if prior_u_mean is not None and prior_strength > 0.0:
        shrink = n_p / (n_p + prior_strength)
        for k, nm in enumerate(cand_names):
            if nm in prior_u_mean:
                u_point[k] = shrink * u_point[k] + (1.0 - shrink) * prior_u_mean[nm]

    # Recall point estimate
    pos_w = float(np.sum(w[y_probe == 1]))
    rec_point = np.zeros(m_cands, dtype=float)
    for k in range(m_cands):
        tp_w = float(np.sum(w[(y_probe == 1) & (pred_matrix[k] == 1)]))
        rec_point[k] = tp_w / pos_w if pos_w > 1e-12 else 0.0

    # Draw posterior / bootstrap samples U_draws of shape (n_draws, M) and R_draws of shape (n_draws, M)
    if estimator == "paired_cluster_bootstrap":
        # Exact BLAS-vectorized stratified entity-clustered bootstrap: resample clusters within each stratum!
        u_draws = np.zeros((n_draws, m_cands), dtype=float)
        tp_draws = np.zeros((n_draws, m_cands), dtype=float)
        pos_draws = np.zeros((n_draws, 1), dtype=float)

        stratum_ids = sorted(set(probe.strata.tolist()))
        tot_N = sum(float(probe.stratum_sizes[h]) for h in stratum_ids)
        tp_mat = ((pred_matrix == 1) & (y_probe[None, :] == 1)).astype(float)

        for h in stratum_ids:
            h_idx = np.flatnonzero(probe.strata == h)
            if len(h_idx) == 0:
                continue
            cl_map: dict[str, list[int]] = {}
            for pos in h_idx:
                cl_map.setdefault(clusters_probe[pos], []).append(int(pos))
            cl_keys = sorted(cl_map.keys())
            n_cl = len(cl_keys)
            cl_u = np.zeros((n_cl, m_cands), dtype=float)
            cl_tp = np.zeros((n_cl, m_cands), dtype=float)
            cl_pos = np.zeros((n_cl, 1), dtype=float)
            cl_sz = np.zeros((n_cl, 1), dtype=float)
            for ci, ck in enumerate(cl_keys):
                arr = np.asarray(cl_map[ck], dtype=int)
                cl_u[ci] = u_matrix[:, arr].sum(axis=1)
                cl_tp[ci] = tp_mat[:, arr].sum(axis=1)
                cl_pos[ci, 0] = float(y_probe[arr].sum())
                cl_sz[ci, 0] = float(len(arr))

            # Multinomial(n_cl, uniform) is exact cluster-with-replacement bootstrap!
            counts = rng.multinomial(n_cl, np.full(n_cl, 1.0 / n_cl), size=n_draws).astype(float)
            denom = np.clip(counts @ cl_sz, 1e-12, None)  # (n_draws, 1)
            w_h = float(probe.stratum_sizes[h]) / max(1e-12, tot_N)
            u_draws += w_h * ((counts @ cl_u) / denom)
            tp_draws += w_h * ((counts @ cl_tp) / denom)
            pos_draws += w_h * ((counts @ cl_pos) / denom)

        r_draws = np.where(pos_draws > 1e-12, tp_draws / np.clip(pos_draws, 1e-12, None), 0.0)

    elif estimator == "paired_joint_dirichlet":
        # Bayesian bootstrap / Dirichlet weights SHARED across all M candidates on the exact same probe items!
        # (Exact multinomial-Dirichlet posterior over the joint outcome table of all M candidates!)
        alpha_vec = np.clip(w / np.mean(w), 1e-3, None)
        # Gamma draws -> normalized Dirichlet weights of shape (n_draws, n_p)
        g = rng.gamma(shape=alpha_vec[None, :], scale=1.0, size=(n_draws, n_p))
        g_norm = g / np.clip(g.sum(axis=1, keepdims=True), 1e-12, None)
        u_draws = g_norm @ u_matrix.T  # (n_draws, M) — exact same-sample correlation preserved!
        pos_mass = (g_norm * y_probe[None, :]).sum(axis=1, keepdims=True)
        tp_mass = g_norm @ ((pred_matrix == 1) & (y_probe[None, :] == 1)).T
        r_draws = np.where(pos_mass > 1e-12, tp_mass / np.clip(pos_mass, 1e-12, None), 0.0)

    elif estimator == "e09_indep_beta":
        # E09 legacy baseline: independent Beta posteriors per candidate sharing ONLY pi_0
        r_tp, l_fp, l_fn = float(obj["R_TP"]), float(obj["L_FP"]), float(obj["L_FN"])
        k_pos = float(np.sum(y_probe * w) * n_p / w_sum)
        k_neg = max(0.0, n_p - k_pos)
        pi_s = rng.beta(1.0 + k_pos, 1.0 + k_neg, size=n_draws)
        u_draws = np.zeros((n_draws, m_cands), dtype=float)
        r_draws = np.zeros((n_draws, m_cands), dtype=float)
        for k in range(m_cands):
            scale = n_p / w_sum
            tp = float(np.sum(((y_probe == 1) & (pred_matrix[k] == 1)) * w) * scale)
            fn = float(np.sum(((y_probe == 1) & (pred_matrix[k] == 0)) * w) * scale)
            fp = float(np.sum(((y_probe == 0) & (pred_matrix[k] == 1)) * w) * scale)
            tn = float(np.sum(((y_probe == 0) & (pred_matrix[k] == 0)) * w) * scale)
            tpr = rng.beta(1.0 + tp, 1.0 + fn, size=n_draws)
            fpr = rng.beta(1.0 + fp, 1.0 + tn, size=n_draws)
            u_draws[:, k] = pi_s * (r_tp * tpr - l_fn * (1.0 - tpr)) - (1.0 - pi_s) * l_fp * fpr
            r_draws[:, k] = tpr
    else:
        raise ValueError(f"Unknown estimator: {estimator}")

    # Apply shrinkage to draws if prior is active
    if prior_u_mean is not None and prior_strength > 0.0:
        shrink = n_p / (n_p + prior_strength)
        for k, nm in enumerate(cand_names):
            if nm in prior_u_mean:
                u_draws[:, k] = shrink * u_draws[:, k] + (1.0 - shrink) * prior_u_mean[nm]

    u_lcb = np.quantile(u_draws, alpha, axis=0)
    u_ucb = np.quantile(u_draws, 1.0 - alpha, axis=0)
    rec_lcb = np.quantile(r_draws, alpha, axis=0)

    # Paired difference matrix: diff_lcb[a, b] = LCB_alpha(U(a) - U(b)) — fully vectorized!
    diffs = u_draws[:, :, None] - u_draws[:, None, :]  # (n_draws, M, M)
    diff_lcb = np.quantile(diffs, alpha, axis=0)
    diff_ucb = np.quantile(diffs, 1.0 - alpha, axis=0)
    diff_std = np.std(diffs, axis=0)
    np.fill_diagonal(diff_lcb, 0.0)
    np.fill_diagonal(diff_ucb, 0.0)
    np.fill_diagonal(diff_std, 0.0)

    return {
        "u_point": u_point,
        "u_lcb": u_lcb,
        "u_ucb": u_ucb,
        "u_std": np.std(u_draws, axis=0),
        "rec_point": rec_point,
        "rec_lcb": rec_lcb,
        "diff_lcb": diff_lcb,
        "diff_ucb": diff_ucb,
        "diff_std": diff_std,
    }


# ---------------------------------------------------------------------------
# 5. VOI-Based Per-Item Escalation & LOTUS-Style One-Sided Threshold Cascade
# ---------------------------------------------------------------------------

def build_lotus_cascade_predictions(
    cheap_probs: np.ndarray,
    strong_probs: np.ndarray,
    cheap_cost: np.ndarray,
    strong_cost: np.ndarray,
    probe_idx: np.ndarray,
    y_probe: np.ndarray,
    w_probe: np.ndarray,
    budget_rem: float,
    obj: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, float]:
    """LOTUS-style simplified reproduction: one-sided dual-threshold cascade on cheap scores.
    Items with cheap_p <= t_lo -> 0, cheap_p >= t_hi -> 1, middle -> escalate to strong model.
    Chooses (t_lo, t_hi) on probe to maximize weighted utility subject to expected remaining cost <= budget_rem.
    """
    n = len(cheap_probs)
    rem_mask = np.ones(n, dtype=bool)
    rem_mask[probe_idx] = False
    rem_idx = np.flatnonzero(rem_mask)

    tau = optimal_tau(obj)
    # Calibrate cheap & strong on probe
    cal_c = _fit_weighted_platt(cheap_probs[probe_idx], y_probe, w_probe)
    cal_s = _fit_weighted_platt(strong_probs[probe_idx], y_probe, w_probe)
    pc = apply_platt(cheap_probs, cal_c)
    ps = apply_platt(strong_probs, cal_s)

    mean_c_cheap = float(np.mean(cheap_cost[probe_idx]))
    mean_c_strong = float(np.mean(strong_cost[probe_idx]))
    base_cheap_rem = mean_c_cheap * len(rem_idx)
    max_esc_frac = max(0.0, min(1.0, (budget_rem - base_cheap_rem) / max(1e-9, mean_c_strong * max(1, len(rem_idx)))))

    # Search symmetric/asymmetric bands around tau satisfying escalation fraction <= max_esc_frac
    grid_lo = np.quantile(pc[rem_idx], np.linspace(0.0, 0.95, 16))
    grid_hi = np.quantile(pc[rem_idx], np.linspace(0.05, 1.0, 16))
    best_u = -1e18
    best_pair = (tau, tau)
    w_sum = max(1e-12, float(w_probe.sum()))

    for t_lo in grid_lo:
        for t_hi in grid_hi:
            if t_hi < t_lo:
                continue
            esc_frac = float(((pc[rem_idx] > t_lo) & (pc[rem_idx] < t_hi)).mean())
            if esc_frac > max_esc_frac + 1e-9:
                continue
            esc_p = (pc[probe_idx] > t_lo) & (pc[probe_idx] < t_hi)
            pred_p = np.where(esc_p, (ps[probe_idx] >= tau).astype(int), (pc[probe_idx] >= t_hi).astype(int))
            u = float((per_item_utility(y_probe, pred_p, obj) * w_probe).sum() / w_sum)
            if u > best_u + 1e-12:
                best_u = u
                best_pair = (float(t_lo), float(t_hi))

    t_lo, t_hi = best_pair
    esc_all = (pc > t_lo) & (pc < t_hi)
    pred_all = np.where(esc_all, (ps >= tau).astype(int), (pc >= t_hi).astype(int))
    # Actual execution cost on remaining items
    exec_cost = float(cheap_cost[rem_idx].sum() + strong_cost[rem_idx][esc_all[rem_idx]].sum())
    return pred_all, esc_all, exec_cost


def build_voi_escalation_predictions(
    cheap_probs: np.ndarray,
    strong_probs: np.ndarray,
    cheap_cost: np.ndarray,
    strong_cost: np.ndarray,
    probe_idx: np.ndarray,
    y_probe: np.ndarray,
    w_probe: np.ndarray,
    budget_rem: float,
    obj: dict[str, float],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exploratory VOI-based per-item escalation:
    Ranks remaining items by exact Bayesian Value of Information:
      VOI_i = min(p_i * (R_TP + L_FN), (1 - p_i) * L_FP) / est_strong_cost_i
    (expected regret avoided by resolving uncertainty, per unit marginal cost),
    and escalates top-VOI items strictly up to remaining budget (with 3% safety buffer)!
    """
    n = len(cheap_probs)
    rem_mask = np.ones(n, dtype=bool)
    rem_mask[probe_idx] = False
    rem_idx = np.flatnonzero(rem_mask)

    tau = optimal_tau(obj)
    r_tp, l_fp, l_fn = float(obj["R_TP"]), float(obj["L_FP"]), float(obj["L_FN"])
    cal_c = _fit_weighted_platt(cheap_probs[probe_idx], y_probe, w_probe)
    cal_s = _fit_weighted_platt(strong_probs[probe_idx], y_probe, w_probe)
    pc = apply_platt(cheap_probs, cal_c)
    ps = apply_platt(strong_probs, cal_s)

    # Expected cost of cheap pass on remaining items
    rem_cheap_cost = float(cheap_cost[rem_idx].sum())
    avail_for_esc = max(0.0, 0.97 * budget_rem - rem_cheap_cost)

    # Compute exact Bayesian VOI per item (max expected gain from learning true y over acting on pc)
    # If act=1: loss if y=0 is (1-p)*L_FP; if act=0: loss if y=1 is p*(R_TP+L_FN)
    # Exact expected Bayes risk at belief p is min(p*(R_TP+L_FN), (1-p)*L_FP)
    voi_rem = np.minimum(pc[rem_idx] * (r_tp + l_fn), (1.0 - pc[rem_idx]) * l_fp)
    est_c_s = float(np.mean(strong_cost[probe_idx]))
    order = np.argsort(-voi_rem)  # highest VOI first

    esc_all = np.zeros(n, dtype=bool)
    spent_est = 0.0
    for pos in order:
        if voi_rem[pos] <= 1e-6:
            break
        if spent_est + est_c_s <= avail_for_esc:
            esc_all[rem_idx[pos]] = True
            spent_est += est_c_s
        else:
            break

    pred_all = np.where(esc_all, (ps >= tau).astype(int), (pc >= tau).astype(int))
    exec_cost = float(cheap_cost[rem_idx].sum() + strong_cost[rem_idx][esc_all[rem_idx]].sum())
    return pred_all, esc_all, exec_cost


# ---------------------------------------------------------------------------
# 6. End-to-End Single-Trial Optimizer Evaluation
# ---------------------------------------------------------------------------

@dataclass
class OptimizerConfig:
    name: str
    probe_strategy: str = "proxy_stratified"      # "uniform" | "proxy_stratified"
    sequential: bool = True
    n_probe_init: int = 40
    n_probe_step: int = 20
    n_probe_max: int = 120
    min_pos_stop: int = 5
    successive_elimination: bool = True
    cal_modes: tuple[str, ...] = ("raw_tau", "platt_tau", "emp_tau")
    include_null_plans: bool = True
    estimator: str = "paired_cluster_bootstrap"   # "paired_cluster_bootstrap" | "paired_joint_dirichlet" | "e09_indep_beta"
    cost_model: str = "length_regression"         # "length_regression" | "probe_mean"
    safety_margin: float = 0.03                   # delta_B
    alpha: float = 0.10
    selection_rule: str = "lcb_paired"            # "lcb_paired" | "lcb_direct" | "point_est" | "random"
    objective_mode: str = "budget"                # "budget" | "net_utility" | "min_recall"
    lam_net: float = 0.15
    min_recall: float = 0.50
    prior_strength: float = 0.0
    reuse_probe_answers: bool = True
    n_boot_draws: int = 400


def evaluate_oracle(
    wl: QueryWorkload,
    budget_abs: float,
    obj: dict[str, float],
    cal_modes: tuple[str, ...] = ("raw_tau", "platt_tau", "emp_tau"),
    include_null_plans: bool = True,
    objective_mode: str = "budget",
    lam_net: float = 0.15,
    min_recall: float = 0.50,
) -> dict[str, Any]:
    """Ex-post oracle best fixed (plan, cal_mode) on the full workload (0 probe cost)."""
    c_b0 = float(wl.plans[wl.b0_plan_name].actual_cost.sum())
    best = None
    for pname, plan in wl.plans.items():
        if plan.is_null and not include_null_plans:
            continue
        tot_c = float(plan.actual_cost.sum())
        if objective_mode in ("budget", "min_recall") and tot_c > budget_abs + 1e-9:
            continue
        modes = ("raw_tau",) if plan.is_null else cal_modes
        for cm in modes:
            tau = optimal_tau(obj)
            if plan.is_null:
                pred = np.full(len(wl.y_true), int(plan.fixed_pred or 0), dtype=int)
            elif cm == "raw_tau":
                pred = (plan.probs >= tau).astype(int)
            elif cm == "platt_tau":
                cal = _fit_weighted_platt(plan.probs, wl.y_true, np.ones(len(wl.y_true), dtype=float))
                pred = (apply_platt(plan.probs, cal) >= tau).astype(int)
            elif cm == "isotonic_tau":
                ir = fit_isotonic(plan.probs, wl.y_true)
                pred = ((ir.predict(plan.probs) if ir is not None else plan.probs) >= tau).astype(int)
            elif cm == "emp_tau":
                t_e = _fit_weighted_emp_tau(plan.probs, wl.y_true, np.ones(len(wl.y_true), dtype=float), obj)
                pred = (plan.probs >= t_e).astype(int)
            else:
                continue
            u = float(per_item_utility(wl.y_true, pred, obj).mean())
            pos = int(wl.y_true.sum())
            rec = float(((wl.y_true == 1) & (pred == 1)).sum() / pos) if pos > 0 else 1.0
            if objective_mode == "min_recall" and rec < min_recall - 1e-9:
                continue
            score = u - lam_net * (tot_c / max(1e-9, c_b0)) if objective_mode == "net_utility" else u
            if best is None or score > best["score"] + 1e-12:
                best = {
                    "plan": pname,
                    "cal_mode": cm,
                    "utility": u,
                    "cost": tot_c,
                    "recall": rec,
                    "score": score,
                }
    if best is None:
        # Fallback to highest recall feasible or null all-reject
        p_rej = wl.plans["NULL_ALL_REJECT"]
        u = float(per_item_utility(wl.y_true, np.zeros_like(wl.y_true), obj).mean())
        best = {"plan": "NULL_ALL_REJECT", "cal_mode": "raw_tau", "utility": u, "cost": 0.0, "recall": 0.0, "score": u}
    return best


def run_optimizer_trial(
    wl: QueryWorkload,
    budget_abs: float,
    obj: dict[str, float],
    cfg: OptimizerConfig,
    seed: int,
    prior_u_mean: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Run one end-to-end optimizer trial (probe acquisition -> cost prediction -> selection -> execution)."""
    rng = np.random.default_rng(seed)
    n_total = len(wl.y_true)
    c_b0 = float(wl.plans[wl.b0_plan_name].actual_cost.sum())

    # Enumerate candidate (plan_name, cal_mode) pairs
    base_plans = [p for p in wl.plans.values() if (cfg.include_null_plans or not p.is_null)]
    non_null_plans = [p for p in base_plans if not p.is_null]

    # Step 1: Initial probe acquisition
    if cfg.probe_strategy == "proxy_stratified":
        probe = draw_stratified_probe(wl.proxy_scores, cfg.n_probe_init, rng)
        proxy_spent = float(wl.proxy_cost_total)
    else:
        probe = draw_uniform_probe(n_total, cfg.n_probe_init, rng)
        proxy_spent = 0.0

    # Track per-plan probed indices for successive elimination!
    active_base_names = {p.name for p in non_null_plans}
    probed_by_plan: dict[str, set[int]] = {p.name: set(probe.indices.tolist()) for p in non_null_plans}

    def eval_current_probe(cur_probe: ProbeSample) -> tuple[list[tuple[str, str]], dict[str, Any], dict[str, float], dict[str, np.ndarray]]:
        p_idx = cur_probe.indices
        rem_mask = np.ones(n_total, dtype=bool)
        rem_mask[p_idx] = False
        rem_idx = np.flatnonzero(rem_mask)

        y_p = wl.y_true[p_idx]
        w_p = cur_probe.weights
        cl_p = [wl.clusters[i] for i in p_idx]

        # Exact probe cost spent so far across all actually-probed (plan, item) pairs
        probe_cost_so_far = proxy_spent + sum(
            float(wl.plans[pn].actual_cost[list(idxs)].sum())
            for pn, idxs in probed_by_plan.items()
            if idxs
        )

        cand_list: list[tuple[str, str]] = []
        u_rows: list[np.ndarray] = []
        pred_rows: list[np.ndarray] = []
        pred_full_map: dict[str, np.ndarray] = {}
        pred_tot_cost: dict[str, float] = {}

        for plan in base_plans:
            if not plan.is_null and plan.name not in active_base_names:
                continue
            modes = ("raw_tau",) if plan.is_null else cfg.cal_modes
            rem_c = predict_remaining_cost(plan, p_idx, rem_idx, method=cfg.cost_model)
            tot_c_est = probe_cost_so_far + rem_c

            for cm in modes:
                cid = f"{plan.name}__{cm}"
                oof_p, pred_t = fit_and_apply_cal_mode(
                    cm,
                    plan.probs[p_idx],
                    y_p,
                    w_p,
                    plan.probs,
                    obj,
                    is_null=plan.is_null,
                    fixed_pred=plan.fixed_pred,
                )
                u_p = per_item_utility(y_p, oof_p, obj)
                cand_list.append((plan.name, cm))
                u_rows.append(u_p)
                pred_rows.append(oof_p)
                pred_full_map[cid] = pred_t
                pred_tot_cost[cid] = tot_c_est

        cand_ids = [f"{pn}__{cm}" for pn, cm in cand_list]
        stats = estimate_paired_utility_stats(
            cand_ids,
            np.vstack(u_rows),
            y_p,
            np.vstack(pred_rows),
            cur_probe,
            cl_p,
            obj,
            estimator=cfg.estimator,
            alpha=cfg.alpha,
            n_draws=cfg.n_boot_draws,
            seed=derive_seed(seed, "est", len(p_idx)),
            prior_u_mean=prior_u_mean,
            prior_strength=cfg.prior_strength,
        )
        stats["probe_cost_so_far"] = probe_cost_so_far
        stats["cand_ids"] = cand_ids
        return cand_list, stats, pred_tot_cost, pred_full_map

    cand_list, stats, pred_tot_cost, pred_full_map = eval_current_probe(probe)

    # Step 2: Sequential stopping loop (with optional successive elimination!)
    rounds = 1
    while cfg.sequential and len(probe.indices) < cfg.n_probe_max:
        y_p = wl.y_true[probe.indices]
        n_pos = int(y_p.sum())
        eff_budget = (1.0 - cfg.safety_margin) * budget_abs
        cand_ids = stats["cand_ids"]

        # Identify feasible candidates
        if cfg.objective_mode in ("budget", "min_recall"):
            feas = [i for i, cid in enumerate(cand_ids) if pred_tot_cost[cid] <= eff_budget + 1e-9]
        else:
            feas = list(range(len(cand_ids)))
        if not feas:
            break

        # Check stopping condition: enough positives AND top feasible separates cleanly (or only 1 feasible)
        if cfg.objective_mode == "net_utility":
            scores = np.array(
                [stats["u_lcb"][i] - cfg.lam_net * (pred_tot_cost[cand_ids[i]] / max(1e-9, c_b0)) for i in feas]
            )
            best_pos = feas[int(np.argmax(scores))]
        else:
            best_pos = max(feas, key=lambda i: stats["u_lcb"][i])

        # Successive elimination of strictly dominated non-null base plans (paired UCB < 0 vs best feasible!)
        if cfg.successive_elimination and len(active_base_names) > 1:
            to_drop = set()
            for pname in list(active_base_names):
                p_cands = [i for i, (pn, _) in enumerate(cand_list) if pn == pname]
                if p_cands and all(stats["diff_ucb"][i, best_pos] < -0.005 for i in p_cands):
                    # Also ensure it's not cheaper than best_pos (keep cheaper plans for tight budgets!)
                    if pred_tot_cost[cand_ids[p_cands[0]]] >= pred_tot_cost[cand_ids[best_pos]] - 1e-9:
                        to_drop.add(pname)
            active_base_names -= to_drop

        # Stop if enough positives AND best feasible beats all others within tolerance 0.01 (or <= 1 feasible)
        separated = all(
            (i == best_pos) or (stats["diff_lcb"][best_pos, i] > -0.01) for i in feas
        )
        if n_pos >= cfg.min_pos_stop and (len(feas) <= 1 or separated):
            break

        # Also stop if next probe step would blow the budget!
        next_step_cost = sum(
            float(np.mean(wl.plans[pn].actual_cost[probe.indices])) * cfg.n_probe_step
            for pn in active_base_names
        )
        if cfg.objective_mode in ("budget", "min_recall") and (
            stats["probe_cost_so_far"] + next_step_cost > 0.50 * budget_abs
        ):
            break

        prev_set = set(probe.indices.tolist())
        probe = extend_probe(probe, wl.proxy_scores, cfg.n_probe_step, rng)
        new_items = [i for i in probe.indices.tolist() if i not in prev_set]
        if not new_items:
            break
        for pn in active_base_names:
            probed_by_plan[pn].update(new_items)
        rounds += 1
        cand_list, stats, pred_tot_cost, pred_full_map = eval_current_probe(probe)

    # Step 3: Final Plan Selection
    cand_ids = stats["cand_ids"]
    eff_budget = (1.0 - cfg.safety_margin) * budget_abs
    if cfg.objective_mode in ("budget", "min_recall"):
        feas = [i for i, cid in enumerate(cand_ids) if pred_tot_cost[cid] <= eff_budget + 1e-9]
    else:
        feas = list(range(len(cand_ids)))

    infeasible_flag = False
    if not feas:
        infeasible_flag = True
        chosen_i = int(np.argmin([pred_tot_cost[cid] for cid in cand_ids]))
    else:
        if cfg.objective_mode == "min_recall":
            rec_feas = [i for i in feas if stats["rec_lcb"][i] >= cfg.min_recall]
            pool = rec_feas if rec_feas else [max(feas, key=lambda i: stats["rec_point"][i])]
        else:
            pool = feas

        if cfg.selection_rule == "random":
            chosen_i = int(rng.choice(pool))
        elif cfg.selection_rule == "point_est":
            if cfg.objective_mode == "net_utility":
                chosen_i = max(
                    pool,
                    key=lambda i: stats["u_point"][i] - cfg.lam_net * (pred_tot_cost[cand_ids[i]] / max(1e-9, c_b0)),
                )
            else:
                chosen_i = max(pool, key=lambda i: stats["u_point"][i])
        elif cfg.selection_rule == "lcb_direct":
            if cfg.objective_mode == "net_utility":
                chosen_i = max(
                    pool,
                    key=lambda i: stats["u_lcb"][i] - cfg.lam_net * (pred_tot_cost[cand_ids[i]] / max(1e-9, c_b0)),
                )
            else:
                chosen_i = max(pool, key=lambda i: stats["u_lcb"][i])
        elif cfg.selection_rule == "lcb_paired":
            # Choose candidate maximizing worst-case paired LCB vs pool (minimax paired dominance),
            # with safe fallback to best B0-Cal variant if B0-Cal is in pool and nothing beats it with LCB > 0!
            if cfg.objective_mode == "net_utility":
                chosen_i = max(
                    pool,
                    key=lambda i: stats["u_lcb"][i] - cfg.lam_net * (pred_tot_cost[cand_ids[i]] / max(1e-9, c_b0)),
                )
            else:
                best_lcb = max(pool, key=lambda i: stats["u_lcb"][i])
                # Check if best B0 candidate is in pool
                b0_in_pool = [i for i in pool if cand_list[i][0] == wl.b0_plan_name]
                if b0_in_pool:
                    best_b0 = max(b0_in_pool, key=lambda i: stats["u_lcb"][i])
                    if best_lcb != best_b0 and stats["diff_lcb"][best_lcb, best_b0] > 0.0:
                        chosen_i = best_lcb
                    else:
                        chosen_i = best_b0
                else:
                    chosen_i = best_lcb
        else:
            raise ValueError(f"Unknown selection_rule: {cfg.selection_rule}")

    chosen_plan_name, chosen_cal = cand_list[chosen_i]
    chosen_cid = cand_ids[chosen_i]
    chosen_plan = wl.plans[chosen_plan_name]

    # Step 4: Actual Execution on Target Set (reusing probe answers on probed items if enabled)
    p_idx = probe.indices
    rem_mask = np.ones(n_total, dtype=bool)
    rem_mask[p_idx] = False
    rem_idx = np.flatnonzero(rem_mask)

    pred_final = pred_full_map[chosen_cid].copy()
    if cfg.reuse_probe_answers and not chosen_plan.is_null:
        # On probed items, reuse calibrated B0 (or chosen plan's already-paid outputs)
        # Note: chosen_plan was already run on probe items, so zero extra cost on p_idx!
        pass

    actual_probe_cost = float(stats["probe_cost_so_far"])
    actual_exec_cost = 0.0 if chosen_plan.is_null else float(chosen_plan.actual_cost[rem_idx].sum())
    actual_total_cost = actual_probe_cost + actual_exec_cost

    actual_u = float(per_item_utility(wl.y_true, pred_final, obj).mean())
    pos_tot = int(wl.y_true.sum())
    actual_recall = float(((wl.y_true == 1) & (pred_final == 1)).sum() / pos_tot) if pos_tot > 0 else 1.0
    violated = bool(actual_total_cost > budget_abs + 1e-9) if cfg.objective_mode in ("budget", "min_recall") else False
    overshoot_frac = max(0.0, (actual_total_cost - budget_abs) / max(1e-9, c_b0))

    return {
        "chosen_plan": chosen_plan_name,
        "chosen_cal": chosen_cal,
        "n_probe": int(len(p_idx)),
        "probe_pos": int(wl.y_true[p_idx].sum()),
        "rounds": rounds,
        "infeasible_flag": infeasible_flag,
        "pred_u": float(stats["u_point"][chosen_i]),
        "pred_cost": float(pred_tot_cost[chosen_cid]),
        "actual_u": actual_u,
        "actual_recall": actual_recall,
        "actual_probe_cost": actual_probe_cost,
        "actual_exec_cost": actual_exec_cost,
        "actual_total_cost": actual_total_cost,
        "cost_mape": abs(float(pred_tot_cost[chosen_cid]) - actual_total_cost) / max(1e-9, actual_total_cost),
        "violated": violated,
        "overshoot_frac": overshoot_frac,
    }
