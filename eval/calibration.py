"""Offline fitting on the frozen calibration split only."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def fit_platt(samples):
    if not samples:
        raise ValueError("no calibration support")
    p, y = np.array(samples, dtype=float).T
    x = logit(np.clip(p, 1e-6, 1 - 1e-6))
    if len(y) < 10 or np.unique(y).size < 2:
        return 0.0, float(logit(np.clip(y.mean(), 1e-4, 1 - 1e-4)))

    def loss(params):
        a, b = params
        z = a * x + b
        err = expit(z) - y
        return (
            float(np.logaddexp(0, z).sum() - np.dot(y, z) + 0.5e-6 * a * a),
            np.array([np.dot(err, x) + 1e-6 * a, err.sum()]),
        )

    fit = minimize(loss, [1.0, 0.0], jac=True, method="L-BFGS-B", options={"maxiter": 100})
    if not np.isfinite(fit.x).all():
        raise ValueError(fit.message)
    return tuple(map(float, fit.x))
