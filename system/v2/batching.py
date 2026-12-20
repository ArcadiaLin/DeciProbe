"""Adaptive wave size and tail-wave protection (§4.1, §4.2).

w* = argmax_w η_K(w, H) / (ĉ_lead(w) [1 + β_H (w - 1)]) over w ∈ {1, 4, 8, 16, 32, 64}.
β_H rises when bucket selectivity is uncertain, the top two buckets' unit gains are close, or the
quota boundary just changed. γ_H >= 1 tracks recent actual/predicted settlement ratios; new work
must satisfy γ_H (Ĉ(W_new) + P_new) <= D_free.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import sqrt

from .utility import batch_score, eta_K

WAVE_SIZES = (1, 4, 8, 16, 32, 64)


@dataclass(frozen=True)
class BatchParams:
    adaptive: bool = True
    fixed: int = 32
    beta0: float = 0.005
    beta_uncertain: float = 2.0
    beta_close: float = 2.0
    beta_boundary: float = 2.0
    uncertain_rel_sd: float = 0.5
    close_ratio: float = 0.1
    sizes: tuple[int, ...] = WAVE_SIZES


def beta_H(params: BatchParams, uncertain: bool, close: bool, boundary_changed: bool) -> float:
    b = params.beta0
    if uncertain:
        b *= params.beta_uncertain
    if close:
        b *= params.beta_close
    if boundary_changed:
        b *= params.beta_boundary
    return b


def choose_wave_size(
    params: BatchParams,
    c_lead,  # callable w -> predicted per-call cost of the top-priority request
    K: float,
    n_returned: int,
    pi_lead: float,
    beta: float,
    n_available: int,
) -> tuple[int, dict]:
    if not params.adaptive:
        return params.fixed, {"mode": "fixed", "w": params.fixed}
    scores = {}
    for w in params.sizes:
        if w > max(1, n_available) and w != params.sizes[0]:
            continue
        scores[w] = batch_score(w, eta_K(w, K, n_returned, pi_lead), c_lead(w), beta)
    w_star = max(sorted(scores), key=lambda w: (scores[w], -w))
    return w_star, {"mode": "adaptive", "w": w_star, "beta": beta, "scores": scores}


@dataclass
class TailGuard:
    enabled: bool = True
    z: float = 1.0
    window: int = 8
    prior: tuple[float, float] = (1.0, 0.05)
    history: deque = field(default_factory=lambda: deque(maxlen=8))

    def __post_init__(self):
        if self.history.maxlen != self.window:
            self.history = deque(self.history, maxlen=self.window)

    def observe(self, predicted: float, actual: float) -> None:
        if predicted > 1e-12:
            self.history.append(actual / predicted)

    def gamma(self) -> float:
        if not self.enabled:
            return 1.0
        h = list(self.history)
        if len(h) < 2:
            m, s = self.prior
        else:
            m = sum(h) / len(h)
            s = sqrt(sum((x - m) ** 2 for x in h) / (len(h) - 1))
        return max(1.0, m + self.z * s)
