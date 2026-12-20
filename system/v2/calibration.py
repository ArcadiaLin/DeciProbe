"""Partition-local MAP recalibration with an independent tuning budget (§5.2, §5.4).

Frozen start: p_0 = σ(a_t logit(q) + b_t), z = logit(p_0). Bucket b refits θ_b = (Δa, Δb) on
reference anchors by minimizing
    Σ_i [log(1 + e^{η_i}) - ỹ_i η_i] + ½ (θ - m)^T Σ_0^{-1} (θ - m),  η_i = (1 + Δa) z_i + Δb,
subject to 1 + Δa > 0 (order preserving). The Hessian at the solution gives the local Gaussian
approximation used by offline maintenance. Anchor selection rotates across buckets and samples
four score segments split at z_* ± 1.2 around z_* = logit(F / (A + F)), nearest segments first.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np

from .utility import logit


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


def segment_of(z0: float, z_star: float, width: float = 1.2) -> int:
    """Four segments split at z_* - 1.2, z_*, z_* + 1.2."""
    if z0 < z_star - width:
        return 0
    if z0 < z_star:
        return 1
    if z0 < z_star + width:
        return 2
    return 3


SEGMENT_PRIORITY = (1, 2, 0, 3)  # both sides of the boundary first


@dataclass
class AnchorSelector:
    """Round-robin over buckets, cross-segment within a bucket, at most `batch` per wave."""

    A: float
    F: float
    seed: int = 0
    batch: int = 4
    width: float = 1.2
    _rr: int = 0
    _seg_ptr: dict = field(default_factory=dict)
    _rng: random.Random = field(init=False)

    def __post_init__(self):
        self._rng = random.Random(self.seed ^ 0x5EED)

    @property
    def z_star(self) -> float:
        return logit(self.F / (self.A + self.F))

    def select(self, pools: dict[str, dict[str, list[tuple[str, float]]]]) -> list[tuple[str, str, str]]:
        """pools: bucket -> tier -> [(cid, z0)] of eligible low-tier candidates without anchors.

        Returns [(bucket, tier, cid)] (<= batch).
        """
        buckets = sorted(b for b, tiers in pools.items() if any(tiers.values()))
        out: list[tuple[str, str, str]] = []
        taken: set[str] = set()
        guard = 0
        while buckets and len(out) < self.batch and guard < 4 * self.batch * max(1, len(buckets)):
            guard += 1
            b = buckets[self._rr % len(buckets)]
            self._rr += 1
            tiers = pools[b]
            tier = max(sorted(tiers), key=lambda t: len(tiers[t]))
            segs: dict[int, list[str]] = {}
            for cid, z0 in tiers[tier]:
                if cid not in taken:
                    segs.setdefault(segment_of(z0, self.z_star, self.width), []).append(cid)
            if not segs:
                continue
            ptr = self._seg_ptr.get((b, tier), 0)
            for k in range(len(SEGMENT_PRIORITY)):
                seg = SEGMENT_PRIORITY[(ptr + k) % len(SEGMENT_PRIORITY)]
                if segs.get(seg):
                    cid = self._rng.choice(sorted(segs[seg]))
                    out.append((b, tier, cid))
                    taken.add(cid)
                    self._seg_ptr[(b, tier)] = ptr + k + 1
                    break
        return out
