"""Paired differences, percentile inversion and BH within one predeclared family."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    difference: float
    low: float
    high: float
    p: float
    clusters: int


def _bootstrap(diff, n, draw, n_boot, alpha, seed):
    if not len(diff) or not np.isfinite(diff).all() or not 0 < alpha < 1 or n_boot < 1:
        raise ValueError("invalid bootstrap")
    mean = float(diff.mean())
    if n < 2:
        return Interval(mean, float("nan"), float("nan"), 1.0, n)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_boot):
        weights = np.bincount(rng.integers(0, n, n), minlength=n)
        numerator, denominator = draw(weights)
        samples.append(numerator / denominator if denominator else mean)
    x = np.asarray(samples)
    lo, hi = np.quantile(x, [alpha / 2, 1 - alpha / 2])
    p = min(1.0, 2 * min(float((x <= 0).mean()), float((x >= 0).mean())))
    return Interval(mean, float(lo), float(hi), p, n)


def _difference(a, b):
    x, y = np.asarray(a, float), np.asarray(b, float)
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("unaligned pairs")
    return x - y


def paired_cluster_bootstrap(clusters, a, b, n_boot=1000, alpha=0.05, seed=20261211):
    diff = _difference(a, b)
    if len(clusters) != len(diff):
        raise ValueError("unaligned clusters")
    _, idx = np.unique(clusters, return_inverse=True)
    count = np.bincount(idx)
    sums = np.bincount(idx, weights=diff)
    return _bootstrap(diff, len(count), lambda w: (w @ sums, w @ count), n_boot, alpha, seed)


def paired_dyadic_bootstrap(left, right, a, b, n_boot=1000, alpha=0.05, seed=20261211):
    diff = _difference(a, b)
    if len(left) != len(diff) or len(right) != len(diff):
        raise ValueError("unaligned entities")
    entities, idx = np.unique([*left, *right], return_inverse=True)
    i, j = np.split(idx, 2)

    def draw(w):
        pair = w[i] * w[j]
        return pair @ diff, pair.sum()

    return _bootstrap(diff, len(entities), draw, n_boot, alpha, seed)


def bh_with_ci(intervals, alpha=0.05):
    p = np.asarray([i.p for i in intervals])
    if not 0 < alpha < 1 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("invalid test family")
    order = np.argsort(p)
    accepted = np.flatnonzero(p[order] * len(p) <= alpha * np.arange(1, len(p) + 1))
    cutoff = -1 if not len(accepted) else p[order[accepted[-1]]]
    return [bool(x.p <= cutoff and (x.low > 0 or x.high < 0)) for x in intervals]
