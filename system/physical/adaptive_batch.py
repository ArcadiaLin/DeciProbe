"""Width rule of the adaptive pointwise comparator. No access to future observations."""

from dataclasses import dataclass
from math import ceil, inf, sqrt


def n_fill(K: float, n_returned: int, pi_hat: float) -> float:
    """n_fill = ceil((K - |R_H|) / max(π̂, 0.05))."""
    return float(ceil((K - n_returned) / max(pi_hat, 0.05)))


def eta_K(w: int, K: float, n_returned: int, pi_hat: float) -> float:
    """η_K(w, H) = min{1, max(0.15, n_fill / w)}; 1 for exhaustive or full quota."""
    if K == inf or n_returned >= K:
        return 1.0
    return min(1.0, max(0.15, n_fill(K, n_returned, pi_hat) / w))


def batch_score(w: int, eta: float, c_lead: float, beta: float) -> float:
    """η_K(w,H) / (ĉ_lead(w) [1 + β_H (w - 1)])."""
    return eta / (max(c_lead, 1e-15) * (1.0 + beta * (w - 1)))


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
class ScanEstimate:
    """Single-bucket scan. The comparator disables direction learning even in lexical order."""

    n_sample: int = 0
    n_rem: int = 0
    sample_sum: float = 0.0
    pi_rand: float = 0.2

    def local_pi(self) -> float:
        return min(1 - 1e-4, max(1e-4, self.pi_rand))

    def relative_sd(self, kappa: float) -> float:
        pi = max(self.pi_rand, 1e-6)
        return sqrt(pi * (1 - pi) / (kappa + self.n_sample)) / pi
