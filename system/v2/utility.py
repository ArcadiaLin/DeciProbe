"""Closed-form decision rules of System V2 (系统描述 §1.1, §1.3, §3.1, §3.2, §4.1).

Every function here is pure and independently unit-tested. Symbols follow the paper:
A = R_TP + L_FN, F = L_FP, g(p) = A p - F (1 - p).
"""

from __future__ import annotations

from bisect import bisect_left, insort
from collections.abc import Iterable, Mapping
from math import ceil, erf, exp, inf, isfinite, log, pi, sqrt

import numpy as np

XI = 1e-6  # clipping constant ξ for logits (系统描述 §5.2)


# --------------------------------------------------------------------------------------------
# §1.1 utility
# --------------------------------------------------------------------------------------------
def g(p: float, A: float, F: float) -> float:
    """Single-item expected gain g(p) = A p - F (1 - p)."""
    return A * p - F * (1.0 - p)


def utility(returned: Iterable[str], labels: Mapping[str, int], K: float, r_tp, l_fp, l_fn) -> float:
    """U(R, Y; K) = R_TP TP_R - L_FP FP_R - L_FN (min(K, M*) - TP_R)."""
    R = list(dict.fromkeys(returned))
    if len(R) > K:
        raise ValueError("|R| > K")
    tp = sum(int(labels[c]) for c in R)
    fp = len(R) - tp
    m_star = sum(int(v) for v in labels.values())
    return r_tp * tp - l_fp * fp - l_fn * (min(K, m_star) - tp)


def paired_difference(R_pi: Iterable[str], R_ref: Iterable[str], labels: Mapping[str, int], A, F) -> float:
    """D(Y) = U(R_pi) - U(R_ref): only the symmetric difference contributes (§1.1)."""
    a, b = set(R_pi), set(R_ref)
    return sum(g(labels[i], A, F) for i in a - b) - sum(g(labels[i], A, F) for i in b - a)


def tau_K(mu: float, A: float, F: float) -> float:
    """Admission boundary τ*_K(i) = (F + μ_{-i}) / (A + F) (§1.3)."""
    return (F + mu) / (A + F)


def admission_margin(p: float, mu: float, A: float, F: float) -> float:
    """[g(p_i) - μ_{-i}]_+ (§1.3)."""
    return max(0.0, g(p, A, F) - mu)


# --------------------------------------------------------------------------------------------
# §1.3 admission index: V_K, μ_{-i}
# --------------------------------------------------------------------------------------------
class AdmissionIndex:
    """Incremental top-K index over eligible candidates (§1.3).

    Keeps only candidates with g >= 0 in a sorted list (ties by candidate id), so returning,
    μ_{-i} and V_K never re-sort the whole table. Zero gain is admissible.
    """

    def __init__(self, K: float):
        self.K = K
        self._g: dict[str, float] = {}
        self._pos: list[tuple[float, str]] = []

    def __len__(self):
        return len(self._g)

    def gain(self, cid: str) -> float | None:
        return self._g.get(cid)

    def update(self, cid: str, gain: float | None) -> None:
        """Set (or remove with None) the eligible gain of a candidate."""
        old = self._g.pop(cid, None)
        if old is not None and old >= 0:
            j = bisect_left(self._pos, (-old, cid))
            if j < len(self._pos) and self._pos[j] == (-old, cid):
                self._pos.pop(j)
        if gain is None:
            return
        if not isfinite(gain):
            raise ValueError("non-finite gain")
        self._g[cid] = gain
        if gain >= 0:
            insort(self._pos, (-gain, cid))

    def _k(self) -> int:
        return len(self._pos) if self.K == inf else int(min(self.K, len(self._pos)))

    def returned(self) -> tuple[str, ...]:
        """argmax_{R ⊆ E(H), |R| <= K} Σ g: top-K non-negative gains, ties by id."""
        if self.K <= 0:
            return ()
        return tuple(c for _, c in self._pos[: self._k()])

    def V(self) -> float:
        return float(sum(-v for v, _ in self._pos[: self._k()])) if self.K > 0 else 0.0

    def kth(self, k: int) -> float:
        """k-th largest non-negative gain (1-based), or 0 if fewer exist."""
        if k <= 0 or k > len(self._pos):
            return 0.0
        return -self._pos[k - 1][0]

    def mu_minus(self, cid: str | None = None) -> float:
        """μ_{-i}: K-th largest positive gain among other eligible candidates (0 if K=inf)."""
        if self.K == inf or self.K <= 0:
            return 0.0
        K = int(self.K)
        gi = self._g.get(cid) if cid is not None else None
        if gi is not None and gi >= 0:
            rank = bisect_left(self._pos, (-gi, cid))  # 0-based
            if rank < K:
                return self.kth(K + 1)
        return self.kth(K)

    def mu_K(self) -> float:
        """μ for a candidate not yet in the eligible set."""
        return self.mu_minus(None)

    def positives_desc(self) -> np.ndarray:
        return np.fromiter((-v for v, _ in self._pos), dtype=float, count=len(self._pos))


def topk_sum_with_pseudo(E_desc: np.ndarray, E_cum: np.ndarray, pseudo: list[tuple[float, float]], K: float) -> float:
    """V_K over existing gains E plus fractional pseudo admits [(value, count)] (§3.1 共同取前 K).

    Used to evaluate several expected admissions jointly so that shared slots are not counted
    twice. Counts may be fractional (expected admissions).
    """
    vals = sorted(((v, n) for v, n in pseudo if n > 0 and v >= 0), key=lambda x: -x[0])
    if K == inf:
        return float((E_cum[-1] if len(E_cum) else 0.0) + sum(v * n for v, n in vals))
    state = {"rem": float(K), "tot": 0.0, "e": 0}

    def cum(i: int) -> float:
        return float(E_cum[i - 1]) if i > 0 else 0.0

    def consume_existing(limit: int) -> None:
        e, rem = state["e"], state["rem"]
        avail = limit - e
        if avail <= 0 or rem <= 1e-12:
            return
        whole = min(avail, int(rem))
        if whole:
            state["tot"] += cum(e + whole) - cum(e)
            e += whole
            rem -= whole
        if 1e-12 < rem < 1.0 and e < limit:
            state["tot"] += rem * float(E_desc[e])
            rem = 0.0
        state["e"], state["rem"] = e, rem

    negE = -E_desc
    for v, n in vals:
        # existing gains strictly greater than v rank ahead of the pseudo admits
        consume_existing(int(np.searchsorted(negE, -v, side="left")))
        if state["rem"] <= 1e-12:
            return state["tot"]
        t = min(n, state["rem"])
        state["tot"] += v * t
        state["rem"] -= t
    consume_existing(len(E_desc))
    return state["tot"]


# --------------------------------------------------------------------------------------------
# §3.1 evidence values
# --------------------------------------------------------------------------------------------
def r_K(p: float, mu: float, A: float, F: float) -> float:
    """Optimistic perfect-information re-check value r_K(p; μ) = min{p(A-μ), (1-p)(F+μ)}."""
    return max(0.0, min(p * (A - mu), (1.0 - p) * (F + mu)))


def G_first(p: float, h1: float, f1: float, mu: float, A: float, F: float) -> float:
    """First-judgment value Σ_z [p h_{t,z}(A-μ) - (1-p) f_{t,z}(F+μ)]_+ (§3.1).

    h1 = P(Z=1|Y=1, t), f1 = P(Z=1|Y=0, t); h0 = 1-h1, f0 = 1-f1.
    """
    out = 0.0
    for h, f in ((1.0 - h1, 1.0 - f1), (h1, f1)):
        out += max(0.0, p * h * (A - mu) - (1.0 - p) * f * (F + mu))
    return out


def first_touch_admit(p: float, h1: float, f1: float) -> tuple[float, float]:
    """(P(Z=1), P(Y=1 | Z=1)) under the binary-signal model."""
    pz = p * h1 + (1.0 - p) * f1
    return pz, (p * h1 / pz if pz > 0 else 0.0)


def transition_deltas(
    p: float, low_accept: bool, hi_acc_y1: float, hi_acc_y0: float
) -> tuple[float, float]:
    """(d_+, d_-) for a cross-tier re-check (§3.1 跨档复核).

    The four transition frequencies share the same conditional denominator: they are written as
    P_H(Y=y) * P(high decision | Y=y, low-score bin) with the current posterior p = P_H(Y=1).
      d_+ = P(FN->TP) - P(TP->FN),   d_- = P(FP->TN) - P(TN->FP).
    """
    if low_accept:
        d_plus = -p * (1.0 - hi_acc_y1)  # TP -> FN
        d_minus = (1.0 - p) * (1.0 - hi_acc_y0)  # FP -> TN
    else:
        d_plus = p * hi_acc_y1  # FN -> TP
        d_minus = -(1.0 - p) * hi_acc_y0  # TN -> FP
    return d_plus, d_minus


def G_up(d_plus: float, d_minus: float, mu: float, A: float, F: float) -> float:
    """Ĝ_up = (A - μ) d_+ + (F + μ) d_- (§3.1)."""
    return (A - mu) * d_plus + (F + mu) * d_minus


# --------------------------------------------------------------------------------------------
# §3.2 structure cost
# --------------------------------------------------------------------------------------------
def shared_cost_fraction(c0: float, c1: float, Ls: float, Lm: float) -> float:
    """σ = (c0 + c1 L_s) / (c0 + c1 (L_s + L_m)) under the affine model."""
    return (c0 + c1 * Ls) / (c0 + c1 * (Ls + Lm))


def rho_phys_affine(c0: float, c1: float, Ls: float, Lm: float, k: int) -> float:
    """ρ_phys = (c0 + c1 (L_s + k L_m)) / (k (c0 + c1 (L_s + L_m))) = 1 - σ (1 - 1/k)."""
    return (c0 + c1 * (Ls + k * Lm)) / (k * (c0 + c1 * (Ls + Lm)))


def saving_condition_existence(rho: float, q_open: float) -> bool:
    """Existence reduction saves cost iff ρ_phys + q_open < 1."""
    return rho + q_open < 1.0


def saving_condition_witness(rho: float, q1: float, q_all: float, k: int) -> bool:
    """Unique-witness reduction saves cost iff ρ_phys + q1/k + q_all < 1."""
    return rho + q1 / k + q_all < 1.0


def expected_group_cost(c_group: float, c_dir: Iterable[float], p_verify: Iterable[float]) -> float:
    """Ĉ_s(G) = c_s(G) + Σ_{i∈F_G} P(i ∈ D_G | H, s) c_dir,i."""
    return c_group + float(sum(c * q for c, q in zip(c_dir, p_verify, strict=True)))


def skip_utility_delta(n_fp_skip: float, n_tp_skip: float, A: float, F: float) -> float:
    """U_s - U_{d_{P,t}} = F N_FP^skip - A N_TP^skip (§3.2)."""
    return F * n_fp_skip - A * n_tp_skip


def expected_skip_delta(k: float, p: float, r0: float, r1: float, A: float, F: float, mu: float = 0.0) -> float:
    """E[U_s - U_d] = k [ (F+μ) (1-p) r_0 - (A-μ) p r_1 ] for k i.i.d. fresh members (§3.2).

    With μ = 0 this is the paper's exhaustive formula; μ > 0 applies the quota boundary.
    """
    return k * ((F + mu) * (1.0 - p) * r0 - (A - mu) * p * r1)


def iid_open_probability(p: float, k: int) -> float:
    """q_open = 1 - (1-p)^k for an error-free existence gate with i.i.d. positives."""
    return 1.0 - (1.0 - p) ** k


# --------------------------------------------------------------------------------------------
# §1.1 floors: E[min(K, M*)]
# --------------------------------------------------------------------------------------------
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


def expected_min_K_M(mean: float, var: float, K: float) -> float:
    """E[min(K, M)] for M with given mean/variance (normal approx, exact limits).

    E[min(K,M)] = E[M] - E[(M-K)_+]; E[(M-K)_+] = s φ(d) + (m-K)(1-Φ(-d))... with d = (m-K)/s.
    """
    if K == inf:
        return mean
    if var <= 1e-12:
        return min(K, mean)
    s = sqrt(var)
    d = (mean - K) / s
    excess = s * _norm_pdf(d) + (mean - K) * _norm_cdf(d)
    return mean - max(0.0, excess)


# --------------------------------------------------------------------------------------------
# §4.1 adaptive batch
# --------------------------------------------------------------------------------------------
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


# --------------------------------------------------------------------------------------------
# §5.2 calibration helpers
# --------------------------------------------------------------------------------------------
def clip(p: float, xi: float = XI) -> float:
    return min(1.0 - xi, max(xi, p))


def logit(p: float, xi: float = XI) -> float:
    q = clip(p, xi)
    return log(q / (1.0 - q))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = exp(-x)
        return 1.0 / (1.0 + z)
    z = exp(x)
    return z / (1.0 + z)


def platt(q: float, a: float, b: float) -> float:
    """p_0 = σ(a logit(q) + b)."""
    return sigmoid(a * logit(q) + b)
