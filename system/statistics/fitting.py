"""Fitting primitives. Callers supply authorized calibration inputs or paid pairs."""

from dataclasses import dataclass
from math import log

import numpy as np

from .catalog import Catalog

XI = 1e-6  # clipping constant ξ for logits (系统描述 §5.2)


def clip(p: float, xi: float = XI) -> float:
    return min(1.0 - xi, max(xi, p))


def logit(p: float, xi: float = XI) -> float:
    q = clip(p, xi)
    return log(q / (1.0 - q))


def fit_band(
    catalog: Catalog,
    low: str,
    *,
    target: float = 0.95,
    A: float = 2.0,
    F: float = 1.0,
    grid: int = 60,
) -> tuple[float, float]:
    """Narrowest-mass band around τ0 = F/(A+F) whose outside-band disagreement with the reference
    is at most 1 - target on the calibration split (catalog signal distributions)."""
    s = catalog.signal.get(low)
    if not s:
        return (0.2, 0.8)
    pi = catalog.selectivity_prior
    y1, y0 = s[1], s[0]
    tau0 = F / (A + F)

    def cdf(a, x):
        return np.searchsorted(a, x, side="left") / max(1, len(a))

    best = None
    for lo in np.linspace(0.0, tau0, grid):
        for hi in np.linspace(tau0, 1.0 + 1e-9, grid):
            err = pi * cdf(y1, lo) + (1 - pi) * (1 - cdf(y0, hi))
            if err > 1 - target:
                continue
            mass = pi * (cdf(y1, hi) - cdf(y1, lo)) + (1 - pi) * (cdf(y0, hi) - cdf(y0, lo))
            if best is None or mass < best[0]:
                best = (mass, float(lo), float(hi))
    return (best[1], best[2]) if best else (0.0, 1.0 + 1e-9)


def fit_logistic(
    x: np.ndarray, y: np.ndarray, ridge: float = 1e-3, iters: int = 50
) -> tuple[float, float]:
    """Two-parameter logistic regression y ~ σ(a x + b) by Newton with a small ridge."""
    w = np.array([1.0, 0.0])
    X = np.stack([x, np.ones_like(x)], axis=1)
    for _ in range(iters):
        eta = X @ w
        p = 1.0 / (1.0 + np.exp(-np.clip(eta, -500, 500)))
        grad = X.T @ (p - y) + ridge * w
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(2)
        step = np.linalg.solve(H, grad)
        w = w - step
        if np.max(np.abs(step)) < 1e-9:
            break
    return float(w[0]), float(w[1])


@dataclass(frozen=True)
class MapFit:
    theta: tuple[float, float]
    hessian: tuple[tuple[float, float], tuple[float, float]]
    n: int
    interior: bool
    iterations: int


def map_fit(
    z: np.ndarray,
    y: np.ndarray,
    m: np.ndarray,
    cov: np.ndarray,
    *,
    min_slope: float = 1e-3,
    iters: int = 100,
    tol: float = 1e-10,
) -> MapFit:
    """Regularized MAP point estimate by projected Newton (Θ: 1 + Δa >= min_slope)."""
    z = np.asarray(z, float)
    y = np.asarray(y, float)
    P = np.linalg.inv(np.asarray(cov, float))
    th = np.asarray(m, float).copy()
    th[0] = max(th[0], min_slope - 1.0)
    X = np.stack([z, np.ones_like(z)], axis=1)

    def obj(t):
        eta = (1.0 + t[0]) * z + t[1]
        return float(np.sum(np.logaddexp(0.0, eta) - y * eta) + 0.5 * (t - m) @ P @ (t - m))

    it = 0
    H = P.copy()
    for it in range(1, iters + 1):
        eta = (1.0 + th[0]) * z + th[1]
        s = 1.0 / (1.0 + np.exp(-np.clip(eta, -500.0, 500.0)))
        grad = X.T @ (s - y) + P @ (th - m)
        H = (X * (s * (1 - s))[:, None]).T @ X + P
        step = np.linalg.solve(H, grad)
        f0 = obj(th)
        t_new = th - step
        alpha = 1.0
        while True:
            t_new = th - alpha * step
            t_new[0] = max(t_new[0], min_slope - 1.0)
            if obj(t_new) <= f0 + 1e-12 or alpha < 1e-6:
                break
            alpha *= 0.5
        if np.max(np.abs(t_new - th)) < tol:
            th = t_new
            break
        th = t_new
    eta = (1.0 + th[0]) * z + th[1]
    s = 1.0 / (1.0 + np.exp(-np.clip(eta, -500.0, 500.0)))
    H = (X * (s * (1 - s))[:, None]).T @ X + P
    interior = th[0] > min_slope - 1.0 + 1e-9
    return MapFit(
        (float(th[0]), float(th[1])),
        ((float(H[0, 0]), float(H[0, 1])), (float(H[1, 0]), float(H[1, 1]))),
        len(z),
        bool(interior),
        it,
    )
