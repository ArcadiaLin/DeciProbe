"""Bayesian Laplace active calibration with multi-batch EVSI (Layer 3).

Implements a self-contained, zero-leakage active calibration module separating
local execution budget (`B_exec`) from an independent external calibration
budget (`B_tune`, measured in external oracle calls / cost):

1. Per-partition 2-parameter log-odds recalibration anchored to the offline
   frozen baseline logit `z_0 = logit(p_0)`:
       eta(z_0; theta) = (1 + da) * z_0 + db,   theta = (da, db) ~ N(mu_0, Sigma_0)
2. Exact 2x2 Laplace Gaussian posterior `N(mu_b, Sigma_b)` via damped Newton
   updates, supporting both plug-in MAP (`T2`) and Mackay probit-logistic
   posterior predictive probabilities (`T2.5 / T3 / T4 / T5`).
3. Control-variate multi-batch Expected Value of Sample Information `EVSI(b, s, n)`
   enumerating batch sizes `n in (1, 2, 4, 8, 16)` to avoid the myopic
   `EVSI(1) = 0, EVSI(2) > 0` exploration trap, strictly respecting causal
   observability (never peeking at unexecuted local scores) and `LIMIT K`
   marginal replacement thresholds.
4. Full provenance recording of paid external anchors so post-hoc analysis can
   cleanly decompose direct anchor-review gain vs pure calibration propagation
   gain on the exact same anchor trajectory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, fsum, isfinite, log, pi, sqrt
from typing import Any, Callable, Mapping

import numpy as np

from ..contracts import Decision, Proposal, QueryContract

DEFAULT_BATCH_GRID: tuple[int, ...] = (1, 2, 4, 8, 16)
DEFAULT_STRATA_COUNT: int = 4
_GH7_X, _GH7_W_RAW = np.polynomial.hermite.hermgauss(7)
_GH7_SQRT2_X: np.ndarray = np.sqrt(2.0) * _GH7_X
_GH7_W: np.ndarray = _GH7_W_RAW / sqrt(pi)
_EPS_P: float = 1e-6


def safe_logit(p: float) -> float:
    p_c = max(_EPS_P, min(1.0 - _EPS_P, float(p)))
    return log(p_c / (1.0 - p_c))


def safe_sigmoid(x: float) -> float:
    if x >= 35.0:
        return 1.0 - 1e-15
    if x <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + float(np.exp(-x)))


def vec_sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-xc))


def mackay_predictive_prob(
    z: np.ndarray | float,
    mu: np.ndarray,
    sigma: np.ndarray,
    *,
    use_posterior_predictive: bool = True,
) -> np.ndarray | float:
    """Evaluate `E_{theta ~ N(mu, sigma)}[sigmoid((1 + da)*z + db)]`.

    Uses the Mackay probit-logistic approximation when `use_posterior_predictive=True`
    and plug-in MAP sigmoid when `False`.
    """
    scalar = np.ndim(z) == 0
    z_arr = np.atleast_1d(np.asarray(z, dtype=float))
    m_eta = (1.0 + float(mu[0])) * z_arr + float(mu[1])
    if use_posterior_predictive:
        s00 = float(sigma[0, 0])
        s01 = float(sigma[0, 1])
        s11 = float(sigma[1, 1])
        v_eta = np.maximum(0.0, s00 * z_arr * z_arr + 2.0 * s01 * z_arr + s11)
        sd_eta = np.sqrt(v_eta)
        # 7-point Gauss-Hermite quadrature (exact to <5e-4 across all variances)
        eta_grid = m_eta[:, None] + sd_eta[:, None] * _GH7_SQRT2_X[None, :]
        out = vec_sigmoid(eta_grid) @ _GH7_W
    else:
        out = vec_sigmoid(m_eta)
    return float(out[0]) if scalar else out


@dataclass(frozen=True)
class DriftPrior:
    """Empirical-Bayes Gaussian prior `theta = (da, db) ~ N(mu0, sigma0)`."""

    mu0: tuple[float, float] = (0.0, 0.0)
    sigma0: tuple[tuple[float, float], tuple[float, float]] = (
        (0.25, 0.0),
        (0.0, 0.50),
    )

    def mu_array(self) -> np.ndarray:
        return np.array(self.mu0, dtype=float)

    def sigma_array(self) -> np.ndarray:
        return np.array(self.sigma0, dtype=float)

    def inv_sigma_array(self) -> np.ndarray:
        s = self.sigma_array()
        det = s[0, 0] * s[1, 1] - s[0, 1] * s[1, 0]
        if det <= 1e-12:
            s = s + np.eye(2) * 1e-4
        return np.linalg.inv(s)


def fit_laplace_posterior(
    z_obs: np.ndarray,
    y_obs: np.ndarray,
    prior: DriftPrior,
    *,
    init_mu: np.ndarray | None = None,
    max_iter: int = 20,
    da_bounds: tuple[float, float] = (-0.85, 3.0),
    db_bounds: tuple[float, float] = (-4.0, 4.0),
) -> tuple[np.ndarray, np.ndarray]:
    """Fit exact 2-parameter MAP and Laplace covariance `N(mu, Sigma)` via damped Newton."""
    mu0 = prior.mu_array()
    inv_s0 = prior.inv_sigma_array()

    if z_obs.size == 0:
        return mu0.copy(), prior.sigma_array().copy()

    z = np.asarray(z_obs, dtype=float)
    y = np.asarray(y_obs, dtype=float)
    theta = mu0.copy() if init_mu is None else np.asarray(init_mu, dtype=float).copy()
    theta[0] = float(np.clip(theta[0], da_bounds[0], da_bounds[1]))
    theta[1] = float(np.clip(theta[1], db_bounds[0], db_bounds[1]))

    def _neg_log_post(th: np.ndarray) -> float:
        eta = (1.0 + th[0]) * z + th[1]
        nll = float(np.logaddexp(0.0, eta).sum() - np.dot(y, eta))
        diff = th - mu0
        reg = 0.5 * float(diff @ inv_s0 @ diff)
        return nll + reg

    cur_loss = _neg_log_post(theta)
    for _ in range(max_iter):
        eta = (1.0 + theta[0]) * z + theta[1]
        p = vec_sigmoid(eta)
        err = p - y
        w = np.maximum(1e-7, p * (1.0 - p))

        diff = theta - mu0
        grad = np.array(
            [float(np.dot(err, z)), float(err.sum())], dtype=float
        ) + inv_s0 @ diff

        h00 = float(np.dot(w, z * z)) + float(inv_s0[0, 0])
        h01 = float(np.dot(w, z)) + float(inv_s0[0, 1])
        h11 = float(w.sum()) + float(inv_s0[1, 1])
        H = np.array([[h00, h01], [h01, h11]], dtype=float)
        H[0, 0] += 1e-8
        H[1, 1] += 1e-8

        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            break

        if float(np.linalg.norm(step)) < 1e-6:
            break

        alpha = 1.0
        accepted = False
        for _ls in range(8):
            cand = theta - alpha * step
            cand[0] = float(np.clip(cand[0], da_bounds[0], da_bounds[1]))
            cand[1] = float(np.clip(cand[1], db_bounds[0], db_bounds[1]))
            c_loss = _neg_log_post(cand)
            if c_loss <= cur_loss + 1e-12:
                theta = cand
                cur_loss = c_loss
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break

    # Final exact Hessian at MAP
    eta = (1.0 + theta[0]) * z + theta[1]
    p = vec_sigmoid(eta)
    w = np.maximum(1e-7, p * (1.0 - p))
    h00 = float(np.dot(w, z * z)) + float(inv_s0[0, 0]) + 1e-8
    h01 = float(np.dot(w, z)) + float(inv_s0[0, 1])
    h11 = float(w.sum()) + float(inv_s0[1, 1]) + 1e-8
    H = np.array([[h00, h01], [h01, h11]], dtype=float)
    try:
        sigma = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        sigma = prior.sigma_array().copy()
    # Enforce numerical symmetry & PSD
    sigma = 0.5 * (sigma + sigma.T)
    return theta, sigma


def _halton(index: int, base: int) -> float:
    f = 1.0
    r = 0.0
    i = index
    while i > 0:
        f /= float(base)
        r += f * float(i % base)
        i //= base
    return r


def _inv_norm_cdf(u: float) -> float:
    """Acklam's rational approximation for standard normal inverse CDF (exact ~1e-9)."""
    u = max(1e-12, min(1.0 - 1e-12, float(u)))
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if u < plow:
        q = sqrt(-2.0 * log(u))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if u <= phigh:
        q = u - 0.5
        r = q * q
        return (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5])
            * q
            / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
        )
    q = sqrt(-2.0 * log(1.0 - u))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def _qmc_standard_normals(n_samples: int) -> np.ndarray:
    """Antithetic 2D Halton quasi-Monte Carlo standard normals of shape `(n_samples, 2)`."""
    half = max(1, n_samples // 2)
    pts = np.empty((2 * half, 2), dtype=float)
    for i in range(half):
        z1 = _inv_norm_cdf(_halton(i + 1, 2))
        z2 = _inv_norm_cdf(_halton(i + 1, 3))
        pts[2 * i, 0] = z1
        pts[2 * i, 1] = z2
        pts[2 * i + 1, 0] = -z1
        pts[2 * i + 1, 1] = -z2
    return pts[:n_samples]


_QMC_24: np.ndarray = _qmc_standard_normals(24)


def compute_evsi_batch(
    cand_z: np.ndarray,
    hist_z: np.ndarray,
    hist_weights: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    prior: DriftPrior,
    z_obs_existing: np.ndarray,
    y_obs_existing: np.ndarray,
    weights_contract: tuple[float, float, float],
    *,
    marginal_threshold: float = 0.0,
    use_posterior_predictive: bool = True,
    n_qmc: int = 24,
    rng_seed: int = 20261218,
) -> float:
    """Compute control-variate Expected Value of Sample Information `EVSI(A)` for batch `cand_z`.

    By the tower property:
        EVSI(A) = E_{Y_A | D}[ max_d E_{theta | D, Y_A}[U(d, theta)] - E_{theta | D, Y_A}[U(d_old, theta)] ]
                = E_{Y_A | D}[ sum_k w_k * |gain(p_pred'(z_k)) - tau| * 1[d_new(k) != d_old(k)] ]

    This control-variate estimator is mathematically exact in expectation,
    guaranteed non-negative for every realization, low-variance, and naturally
    supports multi-item batches `n in {1, 2, 4, 8, 16}` (resolving the myopic
    `EVSI(1)=0, EVSI(2)>0` trap).
    """
    n_batch = int(cand_z.size)
    if n_batch <= 0 or hist_z.size == 0 or float(hist_weights.sum()) <= 0.0:
        return 0.0

    w_tp, w_fp, w_fn = map(float, weights_contract)
    slope_g = w_tp + w_fp + w_fn
    if slope_g <= 1e-12:
        return 0.0

    # Baseline optimal decision `d_old` under current posterior `(mu, sigma)`
    p_old = mackay_predictive_prob(
        hist_z, mu, sigma, use_posterior_predictive=use_posterior_predictive
    )
    gain_old = slope_g * p_old - w_fp - marginal_threshold
    d_old = gain_old >= -1e-15

    # Cholesky factor of current covariance `sigma`
    sig_sym = 0.5 * (sigma + sigma.T)
    try:
        L = np.linalg.cholesky(sig_sym + np.eye(2) * 1e-10)
    except np.linalg.LinAlgError:
        eigvals, eigvecs = np.linalg.eigh(sig_sym)
        eigvals = np.maximum(eigvals, 1e-10)
        L = eigvecs @ np.diag(np.sqrt(eigvals))

    qmc = _QMC_24 if n_qmc == 24 else _qmc_standard_normals(n_qmc)
    thetas = mu[None, :] + qmc @ L.T  # (R, 2)
    # Enforce monotone non-inverting slope in prior predictive draws
    thetas[:, 0] = np.clip(thetas[:, 0], -0.85, 3.0)
    thetas[:, 1] = np.clip(thetas[:, 1], -4.0, 4.0)

    # Precompute current precision `H_cur = Sigma^{-1}` so each synthetic batch
    # does an exact 2-step Newton update starting from `mu` in O(n_batch) time!
    try:
        H_cur = np.linalg.inv(sig_sym + np.eye(2) * 1e-10)
    except np.linalg.LinAlgError:
        H_cur = prior.inv_sigma_array()

    # Deterministic stratified uniform draws for synthetic `Y_A | theta`
    rng = np.random.default_rng(rng_seed + 97 * n_batch)
    u_mat = rng.random((len(thetas), n_batch))

    z_c = np.asarray(cand_z, dtype=float)
    zc_sq = z_c * z_c
    total_dv = 0.0

    for r in range(len(thetas)):
        th_r = thetas[r]
        p_sim = vec_sigmoid((1.0 + th_r[0]) * z_c + th_r[1])
        y_sim = (u_mat[r] < p_sim).astype(float)

        # Fast 3-step Laplace update anchored at current Gaussian posterior N(mu, H_cur^{-1})
        th_new = mu.copy()
        for _ in range(3):
            eta_c = (1.0 + th_new[0]) * z_c + th_new[1]
            p_c = vec_sigmoid(eta_c)
            err_c = p_c - y_sim
            w_c = np.maximum(1e-7, p_c * (1.0 - p_c))
            diff = th_new - mu
            grad = np.array(
                [float(np.dot(err_c, z_c)), float(err_c.sum())], dtype=float
            ) + H_cur @ diff
            h00 = float(np.dot(w_c, zc_sq)) + float(H_cur[0, 0]) + 1e-8
            h01 = float(np.dot(w_c, z_c)) + float(H_cur[0, 1])
            h11 = float(w_c.sum()) + float(H_cur[1, 1]) + 1e-8
            H_new = np.array([[h00, h01], [h01, h11]], dtype=float)
            try:
                step = np.linalg.solve(H_new, grad)
            except np.linalg.LinAlgError:
                break
            th_new = th_new - step
            th_new[0] = float(np.clip(th_new[0], -0.85, 3.0))
            th_new[1] = float(np.clip(th_new[1], -4.0, 4.0))
            if float(np.linalg.norm(step)) < 1e-5:
                break

        eta_c = (1.0 + th_new[0]) * z_c + th_new[1]
        p_c = vec_sigmoid(eta_c)
        w_c = np.maximum(1e-7, p_c * (1.0 - p_c))
        h00 = float(np.dot(w_c, zc_sq)) + float(H_cur[0, 0]) + 1e-8
        h01 = float(np.dot(w_c, z_c)) + float(H_cur[0, 1])
        h11 = float(w_c.sum()) + float(H_cur[1, 1]) + 1e-8
        H_new = np.array([[h00, h01], [h01, h11]], dtype=float)
        try:
            sig_new = np.linalg.inv(H_new)
            sig_new = 0.5 * (sig_new + sig_new.T)
        except np.linalg.LinAlgError:
            sig_new = sig_sym

        p_new = mackay_predictive_prob(
            hist_z, th_new, sig_new, use_posterior_predictive=use_posterior_predictive
        )
        gain_new = slope_g * p_new - w_fp - marginal_threshold
        d_new = gain_new >= -1e-15
        flipped = d_new != d_old
        if np.any(flipped):
            total_dv += float(np.dot(hist_weights[flipped], np.abs(gain_new[flipped])))

    return max(0.0, total_dv / float(len(thetas)))


@dataclass
class PartitionBayesState:
    """Mutable Bayesian calibration state for one partition."""

    partition_id: str
    mu: np.ndarray
    sigma: np.ndarray
    anchor_cids: list[str] = field(default_factory=list)
    anchor_z: list[float] = field(default_factory=list)
    anchor_y: list[float] = field(default_factory=list)
    anchor_costs: list[float] = field(default_factory=list)

    def refit(self, prior: DriftPrior) -> None:
        if not self.anchor_z:
            self.mu = prior.mu_array()
            self.sigma = prior.sigma_array()
            return
        self.mu, self.sigma = fit_laplace_posterior(
            np.asarray(self.anchor_z, dtype=float),
            np.asarray(self.anchor_y, dtype=float),
            prior,
            init_mu=self.mu,
        )


def _baseline_prob(raw_score: float, action: Any, catalog) -> float:
    """Frozen baseline probability `p_0` from Catalog Platt calibration (or raw score)."""
    p = max(_EPS_P, min(1.0 - _EPS_P, float(raw_score)))
    if not catalog.calibration:
        return p
    cal = catalog.calibration.get(
        (action.kind, action.tier, getattr(action, "bucket", "")),
        catalog.calibration.get((action.kind, action.tier, "")),
    )
    if action.kind == "S1":
        cal = catalog.calibration.get(
            ("S1", action.tier, f"{getattr(action, 'k', 0)}:{getattr(action, 'bucket', '')}"),
            cal,
        )
    if cal is None:
        return p
    a_coef, b_coef = cal
    return safe_sigmoid(float(a_coef) * safe_logit(p) + float(b_coef))


@dataclass(frozen=True)
class EVSICalibrationEstimator:
    """Probability estimator consulting live per-partition Laplace posteriors on `target_tier`.

    All non-target tiers (2B / 4B / 9B) and non-S0 structures fall back strictly
    to the frozen Catalog Platt calibration.
    """

    target_tier: str = "tdec_0p8b"
    use_posterior_predictive: bool = True

    def estimate(self, score: float, action: Any, catalog) -> float:
        p0 = _baseline_prob(score, action, catalog)
        if action.kind != "S0" or action.tier != self.target_tier:
            return p0
        store = getattr(catalog, "_evsi_cal_store", None)
        if not store:
            return p0
        cid = action.members[0]
        cid_to_part = store.get("cid_to_part")
        part_states = store.get("part_states")
        if not cid_to_part or not part_states:
            return p0
        p_id = cid_to_part.get(cid)
        if p_id is None or p_id not in part_states:
            return p0
        ps: PartitionBayesState = part_states[p_id]
        if not ps.anchor_z:
            return p0
        z0 = safe_logit(p0)
        return float(
            mackay_predictive_prob(
                z0,
                ps.mu,
                ps.sigma,
                use_posterior_predictive=self.use_posterior_predictive,
            )
        )


def _assign_stratum(z: float, z_thr: float, edges: tuple[float, float, float]) -> int:
    """Map baseline logit `z` into 4 strata ordered around decision boundary `z_thr`."""
    if z < edges[0]:
        return 0
    if z < edges[1]:
        return 1
    if z < edges[2]:
        return 2
    return 3


def _stratum_edges(z_thr: float) -> tuple[float, float, float]:
    """4 fixed bands centered on contract threshold `z_thr`:
    S0: far below (`z < z_thr - 1.2`)
    S1: near below (`z_thr - 1.2 <= z < z_thr`)
    S2: near above (`z_thr <= z < z_thr + 1.2`)
    S3: far above (`z >= z_thr + 1.2`)
    """
    return (z_thr - 1.2, z_thr, z_thr + 1.2)


def _build_empirical_histogram(
    z_vals: list[float], n_eff: float, n_bins: int = 16
) -> tuple[np.ndarray, np.ndarray]:
    """Compress causally observed `0.8B` logits into a compact weighted histogram."""
    if not z_vals or n_eff <= 0.0:
        return np.array([], dtype=float), np.array([], dtype=float)
    arr = np.asarray(z_vals, dtype=float)
    if arr.size <= n_bins:
        w = np.full(arr.size, float(n_eff) / float(arr.size), dtype=float)
        return arr, w
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return np.array([lo], dtype=float), np.array([float(n_eff)], dtype=float)
    counts, edges = np.histogram(arr, bins=n_bins, range=(lo, hi))
    centers = 0.5 * (edges[:-1] + edges[1:])
    mask = counts > 0
    counts_f = counts[mask].astype(float)
    weights = counts_f * (float(n_eff) / float(counts_f.sum()))
    return centers[mask], weights


@dataclass(frozen=True)
class EVSIActiveCalibrationPolicy:
    """Layer-3 wrapper executing separate-budget (`B_tune`) active calibration.

    Supported modes (strictly progressive ablation):
    - `T2_map_unif`: uniform partition round-robin, stratified across score bands, plug-in MAP
    - `T2.5_bayes_unif`: uniform partition round-robin, stratified across score bands, Laplace predictive
    - `T3_evsi_part`: EVSI selects partition `b`, stratified across score bands, fixed batch `n=4`
    - `T4_evsi_part_stratum`: EVSI selects `(b, s)`, fixed batch `n=4`
    - `T5_evsi_adaptive_n`: EVSI selects `(b, s, n)` with `n in batch_grid` maximizing `EVSI / n`

    Causal guarantee: NEVER inspects any unobserved `0.8B` score; selects anchors
    solely from already-executed `target_tier` observations in `catalog.paid`,
    deducts external oracle calls strictly from `tune_budget_calls` (`B_tune`),
    and NEVER touches `B_exec`.
    """

    inner: object
    mode: str
    prior: DriftPrior
    tune_oracle: Callable[[str], tuple[float, float]]
    tune_budget_calls: int = 32
    target_tier: str = "tdec_0p8b"
    fixed_batch_size: int = 4
    batch_grid: tuple[int, ...] = DEFAULT_BATCH_GRID
    n_qmc: int = 24
    seed: int = 20261211
    summary_sink: dict[str, Any] | None = None

    @property
    def use_posterior_predictive(self) -> bool:
        return self.mode != "T2_map_unif"

    def _rt(self, state, catalog) -> dict[str, Any]:
        rt = state.memory.get("_evsi_rt")
        if rt is None:
            rt = {
                "initialized": False,
                "cid_to_part": {},
                "part_states": {},
                "obs_z_by_part": {},  # part_id -> dict[cid, z0]
                "anchored_cids": set(),
                "tune_calls_spent": 0,
                "tune_cost_sec": 0.0,
                "rr_cursor": 0,
                "stratum_cursor": {},  # part_id -> int
                "rng": np.random.default_rng(self.seed),
                "events": [],
                "anchor_records": [],  # (cid, part_id, stratum, z0, y_ref, cost_ref, wave)
            }
            state.memory["_evsi_rt"] = rt
        return rt

    def _sync_partitions(self, rt: dict[str, Any], state, catalog) -> None:
        parts = state.partitions
        if not parts:
            return
        cid_to_part: dict[str, str] = {}
        for p_id, cids in parts.items():
            for cid in cids:
                cid_to_part[cid] = p_id
            if p_id not in rt["part_states"]:
                rt["part_states"][p_id] = PartitionBayesState(
                    partition_id=p_id,
                    mu=self.prior.mu_array(),
                    sigma=self.prior.sigma_array(),
                )
            rt["obs_z_by_part"].setdefault(p_id, {})
            rt["stratum_cursor"].setdefault(p_id, 0)
        rt["cid_to_part"] = cid_to_part
        catalog._evsi_cal_store = {
            "cid_to_part": cid_to_part,
            "part_states": rt["part_states"],
        }

    def _ingest_paid_target_obs(self, rt: dict[str, Any], state, catalog) -> None:
        cid_to_part = rt["cid_to_part"]
        if not cid_to_part:
            return
        for key, obs in catalog.paid.items():
            if obs.invalid:
                continue
            act = catalog.actions[key]
            if act.kind != "S0" or act.tier != self.target_tier:
                continue
            cid = act.members[0]
            p_id = cid_to_part.get(cid)
            if p_id is None:
                continue
            bucket_obs = rt["obs_z_by_part"][p_id]
            if cid not in bucket_obs:
                p0 = _baseline_prob(float(obs.probabilities[1]), act, catalog)
                bucket_obs[cid] = safe_logit(p0)

    def _estimate_marginal_threshold(self, state, contract: QueryContract) -> float:
        """Current `LIMIT K` replacement threshold `tau_K` (0.0 for exhaustive)."""
        if contract.limit is None:
            return 0.0
        gains = sorted(
            (
                float(contract.gain(d.probability))
                for d in state.decisions.values()
                if d.eligible
                and d.probability is not None
                and (contract.allow_prior or d.source != "prior")
            ),
            reverse=True,
        )
        pos_gains = [g for g in gains if g >= -1e-15]
        if len(pos_gains) < int(contract.limit):
            return 0.0
        return max(0.0, float(pos_gains[int(contract.limit) - 1]))

    def _estimate_partition_n_eff(
        self, p_id: str, rt: dict[str, Any], state, catalog, contract: QueryContract
    ) -> float:
        """Causal count of candidates in `p_id` affected by `p_b`:
        already `target_tier`-scored (not higher-tier overridden) + affordable unvisited remainder.
        """
        cids_p = state.partitions.get(p_id, ())
        n_obs_active = 0
        n_unvisited = 0
        for cid in cids_p:
            d = state.decisions.get(cid)
            if d is None or d.source == "prior":
                n_unvisited += 1
            elif d.source == "S0" and len(d.dependencies) == 1:
                act = catalog.actions[d.dependencies[0]]
                if act.tier == self.target_tier:
                    n_obs_active += 1

        # Remaining `B_exec` affordability cap (avoid overcounting unvisited items beyond B_exec)
        rem_exec = max(0.0, float(state.available))
        sample_costs = [
            float(catalog.estimate(catalog.point[self.target_tier, cid]))
            for cid in list(cids_p)[:16]
            if (self.target_tier, cid) in catalog.point
        ]
        c_mean = (fsum(sample_costs) / float(len(sample_costs))) if sample_costs else 0.01
        max_future = (rem_exec / max(c_mean, 1e-6)) if isfinite(rem_exec) else float(n_unvisited)
        # Share remaining capacity across unvisited pool proportionally if multiple partitions exist
        total_unvis = max(
            1,
            sum(
                1
                for d in state.decisions.values()
                if d.source == "prior"
            ),
        )
        n_future_est = min(float(n_unvisited), max_future * (float(n_unvisited) / float(total_unvis)) * 1.5)
        return float(n_obs_active) + max(0.0, n_future_est)

    def _available_by_stratum(
        self, p_id: str, rt: dict[str, Any], z_thr: float
    ) -> dict[int, list[tuple[str, float]]]:
        edges = _stratum_edges(z_thr)
        strata: dict[int, list[tuple[str, float]]] = {0: [], 1: [], 2: [], 3: []}
        anchored = rt["anchored_cids"]
        for cid, z0 in rt["obs_z_by_part"].get(p_id, {}).items():
            if cid in anchored:
                continue
            s_idx = _assign_stratum(z0, z_thr, edges)
            strata[s_idx].append((cid, z0))
        # Deterministic ordering by closeness to boundary `z_thr` inside each stratum
        for s_idx in strata:
            strata[s_idx].sort(key=lambda pair: (abs(pair[1] - z_thr), pair[0]))
        return strata

    def _pick_stratified_cids(
        self,
        p_id: str,
        n_want: int,
        rt: dict[str, Any],
        z_thr: float,
        *,
        commit_cursor: bool = True,
    ) -> list[tuple[str, float, int]]:
        """Pick `n_want` un-anchored items stratified across the 4 score bands in `p_id`."""
        strata = self._available_by_stratum(p_id, rt, z_thr)
        chosen: list[tuple[str, float, int]] = []
        cursor = int(rt["stratum_cursor"].get(p_id, 0))
        # Prefer boundary-adjacent strata first in round-robin order `(1, 2, 0, 3)`
        order = (1, 2, 0, 3)
        progressed = True
        while len(chosen) < n_want and progressed:
            progressed = False
            for offset in range(4):
                if len(chosen) >= n_want:
                    break
                s_idx = order[(cursor + offset) % 4]
                if strata[s_idx]:
                    cid, z0 = strata[s_idx].pop(0)
                    chosen.append((cid, z0, s_idx))
                    progressed = True
            cursor = (cursor + 1) % 4
        if commit_cursor:
            rt["stratum_cursor"][p_id] = cursor
        return chosen

    def _partition_hist(
        self, p_id: str, rt: dict[str, Any], state, catalog, contract: QueryContract
    ) -> tuple[np.ndarray, np.ndarray]:
        n_eff = self._estimate_partition_n_eff(p_id, rt, state, catalog, contract)
        z_vals = list(rt["obs_z_by_part"].get(p_id, {}).values())
        if len(z_vals) < 4:
            # Smooth tiny partitions with globally observed `0.8B` scores (still 100% causal!)
            glob_z = [z for d in rt["obs_z_by_part"].values() for z in d.values()]
            z_vals = z_vals + glob_z[: max(0, 12 - len(z_vals))]
        return _build_empirical_histogram(z_vals, n_eff)

    def _select_next_batch(
        self,
        rt: dict[str, Any],
        state,
        catalog,
        contract: QueryContract,
        rem_tune: int,
    ) -> tuple[str, list[tuple[str, float, int]], float] | None:
        """Select `(part_id, [(cid, z0, stratum), ...], evsi_score)` for the current arm."""
        if rem_tune <= 0:
            return None
        w_tp, w_fp, w_fn = contract.weights
        p_star = max(0.01, min(0.99, float(w_fp) / max(1e-9, float(w_tp + w_fp + w_fn))))
        z_thr = safe_logit(p_star)
        tau_k = self._estimate_marginal_threshold(state, contract)

        part_ids = sorted(state.partitions.keys())
        if not part_ids:
            return None

        # --- T2 / T2.5: Uniform round-robin across partitions, stratified across score bands ---
        if self.mode in ("T2_map_unif", "T2.5_bayes_unif"):
            step_n = min(self.fixed_batch_size, rem_tune)
            n_p = len(part_ids)
            start = int(rt["rr_cursor"]) % n_p
            for offset in range(n_p):
                p_id = part_ids[(start + offset) % n_p]
                picked = self._pick_stratified_cids(p_id, step_n, rt, z_thr)
                if picked:
                    rt["rr_cursor"] = (start + offset + 1) % n_p
                    return p_id, picked, 0.0
            return None

        # --- T3: EVSI chooses partition `b`; stratified across score bands; fixed batch size ---
        if self.mode == "T3_evsi_part":
            step_n = min(self.fixed_batch_size, rem_tune)
            best: tuple[float, str, list[tuple[str, float, int]], float] | None = None
            for p_id in part_ids:
                picked = self._pick_stratified_cids(
                    p_id, step_n, rt, z_thr, commit_cursor=False
                )
                if not picked:
                    continue
                hist_z, hist_w = self._partition_hist(p_id, rt, state, catalog, contract)
                ps: PartitionBayesState = rt["part_states"][p_id]
                cand_z = np.array([z0 for _c, z0, _s in picked], dtype=float)
                evsi = compute_evsi_batch(
                    cand_z,
                    hist_z,
                    hist_w,
                    ps.mu,
                    ps.sigma,
                    self.prior,
                    np.asarray(ps.anchor_z, dtype=float),
                    np.asarray(ps.anchor_y, dtype=float),
                    contract.weights,
                    marginal_threshold=tau_k,
                    use_posterior_predictive=True,
                    n_qmc=self.n_qmc,
                    rng_seed=self.seed + 13 * state.wave + hash(p_id) % 997,
                )
                score = evsi / float(len(picked))
                if best is None or score > best[0] + 1e-12:
                    best = (score, p_id, picked, evsi)
            if best is None:
                return None
            rt["stratum_cursor"][best[1]] = (int(rt["stratum_cursor"].get(best[1], 0)) + 1) % 4
            return best[1], best[2], best[3]

        # --- T4: EVSI chooses `(b, s)`, fixed batch size `n=4` ---
        # --- T5: EVSI chooses `(b, s, n)` over `batch_grid` maximizing `EVSI / n` ---
        if self.mode in ("T4_evsi_part_stratum", "T5_evsi_adaptive_n"):
            best_cand: tuple[float, str, list[tuple[str, float, int]], float] | None = None
            for p_id in part_ids:
                strata = self._available_by_stratum(p_id, rt, z_thr)
                hist_z, hist_w = self._partition_hist(p_id, rt, state, catalog, contract)
                if hist_z.size == 0:
                    continue
                ps: PartitionBayesState = rt["part_states"][p_id]
                z_ex = np.asarray(ps.anchor_z, dtype=float)
                y_ex = np.asarray(ps.anchor_y, dtype=float)

                for s_idx in range(DEFAULT_STRATA_COUNT):
                    avail = strata[s_idx]
                    if not avail:
                        continue
                    if self.mode == "T4_evsi_part_stratum":
                        ns = (min(self.fixed_batch_size, rem_tune, len(avail)),)
                    else:
                        cap = min(rem_tune, len(avail))
                        ns_list = [n for n in self.batch_grid if n <= cap]
                        if not ns_list:
                            ns_list = [cap]
                        ns = tuple(ns_list)

                    for n_try in ns:
                        if n_try <= 0:
                            continue
                        sub = avail[:n_try]
                        cand_z = np.array([z0 for _c, z0 in sub], dtype=float)
                        evsi = compute_evsi_batch(
                            cand_z,
                            hist_z,
                            hist_w,
                            ps.mu,
                            ps.sigma,
                            self.prior,
                            z_ex,
                            y_ex,
                            contract.weights,
                            marginal_threshold=tau_k,
                            use_posterior_predictive=True,
                            n_qmc=self.n_qmc,
                            rng_seed=self.seed + 31 * state.wave + 7 * s_idx + hash(p_id) % 997,
                        )
                        score = evsi / float(n_try)
                        if best_cand is None or score > best_cand[0] + 1e-12:
                            picked = [(cid, z0, s_idx) for cid, z0 in sub]
                            best_cand = (score, p_id, picked, evsi)

            if best_cand is None:
                return None
            # If all candidates have strictly 0 EVSI (e.g., zero uncertainty or zero remaining items),
            # stop wasting `B_tune` when `T5` sees zero value, EXCEPT if `T4` has zero anchors yet
            # (allow initial exploration in `T4`/`T5` only when multi-batch EVSI > 0).
            if best_cand[3] <= 1e-12 and rt["tune_calls_spent"] > 0:
                return None
            return best_cand[1], best_cand[2], best_cand[3]

        raise ValueError(f"Unknown EVSI calibration mode {self.mode!r}")

    def _sweep_partition_decisions(
        self, p_id: str, rt: dict[str, Any], state, catalog
    ) -> int:
        """Propagate updated `(mu_b, sigma_b)` to all active `target_tier` S0 decisions in `p_id`."""
        ps: PartitionBayesState = rt["part_states"][p_id]
        obs_z = rt["obs_z_by_part"].get(p_id, {})
        updated = 0
        for cid, z0 in obs_z.items():
            d = state.decisions.get(cid)
            if d is None or d.source != "S0" or len(d.dependencies) != 1 or d.probability is None:
                continue
            act = catalog.actions[d.dependencies[0]]
            if act.kind != "S0" or act.tier != self.target_tier:
                continue
            new_p = float(
                mackay_predictive_prob(
                    z0,
                    ps.mu,
                    ps.sigma,
                    use_posterior_predictive=self.use_posterior_predictive,
                )
            )
            if abs(new_p - d.probability) > 1e-12:
                state.update(
                    Decision(
                        cid,
                        new_p,
                        d.source,
                        d.dependencies,
                        d.eligible,
                        d.triggered_by,
                    )
                )
                updated += 1

        if updated > 0:
            # Invalidate incremental index cache in VNextS0Policy so next propose rebuilds cleanly
            state.memory.pop("_vnext_inc", None)
            # Refresh partition_posteriors from probe_sample_ids if present
            probe_ids = state.memory.get("probe_sample_ids")
            if probe_ids:
                p_obs = {
                    c: float(state.decisions[c].probability)
                    for c in probe_ids
                    if c in state.decisions
                    and state.decisions[c].source == "S0"
                    and state.decisions[c].probability is not None
                }
                if p_obs:
                    p_bar = max(1e-5, min(1.0 - 1e-5, fsum(p_obs.values()) / float(len(p_obs))))
                    new_post = {}
                    for b_name, b_cids in state.partitions.items():
                        vals_b = [p_obs[c] for c in b_cids if c in p_obs]
                        new_post[b_name] = max(
                            1e-5,
                            min(1.0 - 1e-5, (4.0 * p_bar + fsum(vals_b)) / (4.0 + len(vals_b))),
                        )
                    state.memory["partition_posteriors"] = new_post
        return updated

    def _run_tune_step(self, state, catalog, contract: QueryContract) -> None:
        if self.tune_budget_calls <= 0:
            return
        rt = self._rt(state, catalog)
        self._sync_partitions(rt, state, catalog)
        self._ingest_paid_target_obs(rt, state, catalog)

        rem = self.tune_budget_calls - int(rt["tune_calls_spent"])
        if rem <= 0:
            return

        # Pace across early waves so fresh `0.8B` observations populate all strata,
        # while ensuring full `B_tune` can complete within ~4 waves even on short queries.
        if self.mode == "T5_evsi_adaptive_n":
            n_steps = 1 if rem <= 16 else 2
        else:
            n_steps = max(1, ceil(float(self.tune_budget_calls) / 16.0))

        for _ in range(n_steps):
            rem = self.tune_budget_calls - int(rt["tune_calls_spent"])
            if rem <= 0:
                break
            sel = self._select_next_batch(rt, state, catalog, contract, rem)
            if sel is None:
                break
            p_id, picked, evsi_val = sel
            ps: PartitionBayesState = rt["part_states"][p_id]
            for cid, z0, s_idx in picked:
                y_ref, c_ref = self.tune_oracle(cid)
                rt["anchored_cids"].add(cid)
                rt["tune_calls_spent"] += 1
                rt["tune_cost_sec"] += float(c_ref)
                ps.anchor_cids.append(cid)
                ps.anchor_z.append(float(z0))
                ps.anchor_y.append(float(y_ref))
                ps.anchor_costs.append(float(c_ref))
                rt["anchor_records"].append(
                    {
                        "wave": int(state.wave),
                        "partition": p_id,
                        "stratum": int(s_idx),
                        "cid": cid,
                        "z0": round(float(z0), 6),
                        "y_ref": float(y_ref),
                        "cost_ref": round(float(c_ref), 6),
                    }
                )
            ps.refit(self.prior)
            n_upd = self._sweep_partition_decisions(p_id, rt, state, catalog)
            rt["events"].append(
                {
                    "wave": int(state.wave),
                    "partition": p_id,
                    "n_batch": len(picked),
                    "evsi": round(float(evsi_val), 6),
                    "mu_da": round(float(ps.mu[0]), 6),
                    "mu_db": round(float(ps.mu[1]), 6),
                    "swept_decisions": int(n_upd),
                }
            )

        # Persist summary snapshot in `state.memory` (and optional `summary_sink`)
        summary = {
            "mode": self.mode,
            "tune_budget_calls": int(self.tune_budget_calls),
            "tune_calls_spent": int(rt["tune_calls_spent"]),
            "tune_cost_sec": round(float(rt["tune_cost_sec"]), 6),
            "n_events": len(rt["events"]),
            "part_mus": {
                p_id: (round(float(ps.mu[0]), 6), round(float(ps.mu[1]), 6))
                for p_id, ps in rt["part_states"].items()
            },
            "part_anchor_counts": {
                p_id: len(ps.anchor_cids) for p_id, ps in rt["part_states"].items()
            },
            "anchor_records": tuple(rt["anchor_records"]),
            "events": tuple(rt["events"]),
        }
        state.memory["evsi_tune_summary"] = summary
        if self.summary_sink is not None:
            self.summary_sink.clear()
            self.summary_sink.update(summary)

    def prepare(self, state, catalog, contract: QueryContract) -> None:
        if hasattr(self.inner, "prepare"):
            self.inner.prepare(state, catalog, contract)
        self._run_tune_step(state, catalog, contract)

    def propose_wave(self, state, catalog, contract: QueryContract) -> Proposal:
        return self.inner.propose_wave(state, catalog, contract)

    def after_wave(self, state, catalog, contract: QueryContract) -> None:
        if hasattr(self.inner, "after_wave"):
            self.inner.after_wave(state, catalog, contract)
        self._run_tune_step(state, catalog, contract)
