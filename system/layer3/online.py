"""Paid in-query IPW-Platt calibration and cross-partition propagation controls (§2.6, §3.3, §5.5).

All estimators and policies operate strictly on public candidate metadata and paid
observations settled through the shared BudgetLedger, never reading ground-truth labels
or undispatched observations from ReplayBundle.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection
from dataclasses import dataclass
from math import exp, fsum, isfinite, log, sqrt
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from ..contracts import Decision, Plan, Proposal
from .calibration import FrozenPlatt
from .policies import WavePolicy, batch
from .voi import ActionFeasibility

SamplingScheme = Literal["uniform", "stratified", "right_tail", "poisson"]
PropagationMode = Literal["independent", "global_shift", "kernel", "linear_logit"]


def _u64_uniform(tag: str, seed: int, key: str) -> float:
    digest = hashlib.sha256(f"{tag}|{seed}|{key}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def _rank_bytes(tag: str, seed: int, key: str) -> bytes:
    return hashlib.sha256(f"{tag}|{seed}|{key}".encode()).digest()


def _clip_prob(p: float, clip: float = 1e-6) -> float:
    return max(clip, min(1.0 - clip, float(p)))


def _logit(p: float, clip: float = 1e-6) -> float:
    q = _clip_prob(p, clip)
    return log(q / (1.0 - q))


def apply_platt(p: float, coeff: tuple[float, float], clip: float = 1e-6) -> float:
    """Apply Platt scaling (a, b) on the logit of raw probability p."""
    a, b = coeff
    return float(expit(a * _logit(p, clip) + b))


def _feature_value(candidate, feature: str) -> float | None:
    for name, val in candidate.features:
        if name == feature and isfinite(val):
            return float(val)
    return None


@dataclass(frozen=True)
class CalibrationRecord:
    """Auditable record of a paid in-query calibration probe (§2.6 Rule 3)."""

    target_kind: str
    target_tier: str
    reference_tier: str
    scheme: str
    population_size: int
    covered_partitions: tuple[str, ...]
    sample_ids: tuple[str, ...]
    inclusion_probs: tuple[tuple[str, float], ...]
    probe_cost: float
    prior_coeff: tuple[float, float]
    fitted_coeff: tuple[float, float]
    evidence_keys: tuple[str, ...]
    # Fields below are optional extensions (defaults keep older constructors valid).
    # `scheme` is the requested scheme; `effective_scheme` is what was drawn (e.g. uniform
    # fallback). `inclusion_probs` are the phase-2 corrected probabilities used in the fit;
    # `planned_inclusion_probs` are the design probabilities of every drawn unit.
    effective_scheme: str = ""
    status: str = "fitted"  # fitted | insufficient_samples | single_class
    planned_ids: tuple[str, ...] = ()
    planned_inclusion_probs: tuple[tuple[str, float], ...] = ()
    supported_strata: tuple[str, ...] = ()
    covered_size: int = -1  # -1 means the whole query (no scope restriction)
    phase1_probabilities: tuple[tuple[str, float], ...] = ()
    requested_size: int = 0
    paid_target_count: int = 0
    paid_reference_count: int = 0


def fit_ipw_platt(
    raw_probs: tuple[float, ...] | list[float],
    targets: tuple[float, ...] | list[float],
    inclusion_probs: tuple[float, ...] | list[float],
    *,
    prior_coeff: tuple[float, float] = (1.0, 0.0),
    l2: float = 1e-2,
    clip: float = 1e-6,
) -> tuple[float, float]:
    """Fit Hajek-normalized IPW Platt coefficients (a, b) with L2 prior shrinkage.

    Minimizes:
        sum_i w_i * BCE(expit(a * logit(p_i) + b), y_i)
        + 0.5 * l2 * ((a - a0)^2 + (b - b0)^2)
    where w_i = (1 / pi_i) normalized so mean(w_i) = 1.
    """
    n = len(raw_probs)
    if n == 0 or len(targets) != n or len(inclusion_probs) != n:
        raise ValueError("raw_probs, targets, and inclusion_probs must be non-empty and aligned")
    if l2 < 0 or not isfinite(l2):
        raise ValueError("l2 regularization must be finite and non-negative")

    z = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    inv_pi = np.empty(n, dtype=np.float64)
    for idx, (rp, tg, pi_val) in enumerate(zip(raw_probs, targets, inclusion_probs, strict=True)):
        if not (0.0 <= rp <= 1.0 and 0.0 <= tg <= 1.0):
            raise ValueError("probabilities and targets must lie in [0, 1]")
        if not isfinite(pi_val) or pi_val <= 0.0 or pi_val > 1.0 + 1e-12:
            raise ValueError(f"invalid inclusion probability {pi_val}")
        z[idx] = _logit(rp, clip)
        y[idx] = float(tg)
        inv_pi[idx] = 1.0 / min(1.0, float(pi_val))

    weights = inv_pi * (n / float(np.sum(inv_pi)))
    a0, b0 = float(prior_coeff[0]), float(prior_coeff[1])
    reg = max(float(l2), 1e-9)

    def objective_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        eta = a * z + b
        # Numerically stable BCE: log(1 + exp(eta)) - y * eta = logaddexp(0, eta) - y * eta
        loss_vec = np.logaddexp(0.0, eta) - y * eta
        pred = expit(eta)
        diff = weights * (pred - y)
        loss = float(np.sum(weights * loss_vec)) + 0.5 * reg * ((a - a0) ** 2 + (b - b0) ** 2)
        grad_a = float(np.sum(diff * z)) + reg * (a - a0)
        grad_b = float(np.sum(diff)) + reg * (b - b0)
        return loss, np.array([grad_a, grad_b], dtype=np.float64)

    res = minimize(
        objective_and_grad,
        x0=np.array([a0, b0], dtype=np.float64),
        jac=True,
        method="BFGS",
    )
    a_hat, b_hat = float(res.x[0]), float(res.x[1])
    if not (isfinite(a_hat) and isfinite(b_hat)):
        return a0, b0
    return a_hat, b_hat


@dataclass(frozen=True)
class _ProbeDraw:
    """Internal sampling result with the stratum labels needed for phase-2 nonresponse weighting."""

    sample_ids: tuple[str, ...]
    pi_map: dict[str, float]
    active_parts: tuple[str, ...]
    n_pop: int
    strata: dict[str, str]
    scheme: str
    phase1_pi: dict[str, float]


def _feature_scores(state, pool: list[str], feature: str) -> list[tuple[float, str]]:
    # Missing features are imputed as 0.0. This changes efficiency, not validity: every unit's
    # inclusion probability is still known exactly and stays strictly positive.
    out = []
    for cid in pool:
        fv = _feature_value(state.candidates[cid], feature)
        out.append((0.0 if fv is None else fv, cid))
    return out


def _uniform_draw(pool, m_eff, seed, active_parts) -> _ProbeDraw:
    ranked = sorted(pool, key=lambda cid: _rank_bytes("cal_uniform", seed, cid))
    chosen = tuple(ranked[:m_eff])
    pi_val = m_eff / float(len(pool))
    pi_map = {cid: pi_val for cid in chosen}
    return _ProbeDraw(
        chosen, pi_map, active_parts, len(pool), dict.fromkeys(pool, "all"), "uniform", pi_map
    )


def _draw_calibration_probe(
    state,
    *,
    sample_size: int,
    scheme: SamplingScheme = "uniform",
    covered_partitions: tuple[str, ...] | None = None,
    bias_feature: str = "bm25",
    tail_quantile: float = 0.80,
    tail_fraction: float = 0.50,
    min_inclusion_prob: float = 0.02,
    seed: int = 20261212,
    eligible: Collection[str] | None = None,
) -> _ProbeDraw:
    if sample_size < 0:
        raise ValueError("sample_size must be non-negative")
    if scheme not in ("uniform", "stratified", "right_tail", "poisson"):
        raise ValueError(f"unknown sampling scheme {scheme!r}")
    if not (0.0 < tail_quantile < 1.0 and 0.0 < tail_fraction < 1.0):
        raise ValueError("tail_quantile and tail_fraction must lie in (0, 1)")
    if not (0.0 < min_inclusion_prob <= 1.0):
        raise ValueError("min_inclusion_prob must lie in (0, 1]")

    allowed_parts = (
        tuple(state.partitions.keys())
        if covered_partitions is None
        else tuple(p for p in state.partitions if p in set(covered_partitions))
    )
    eligible_set = None if eligible is None else set(eligible)
    part_pools: dict[str, list[str]] = {}
    for p_name in allowed_parts:
        pool = [
            cid
            for cid in state.partitions[p_name]
            if state.decisions[cid].source != "rule"
            and (eligible_set is None or cid in eligible_set)
        ]
        if pool:
            part_pools[p_name] = pool

    active_parts = tuple(part_pools.keys())
    all_pool = [cid for p_name in active_parts for cid in part_pools[p_name]]
    n_pop = len(all_pool)
    if sample_size == 0 or n_pop == 0:
        return _ProbeDraw((), {}, active_parts, n_pop, dict.fromkeys(all_pool, "all"), scheme, {})

    m_eff = min(sample_size, n_pop)
    if scheme == "uniform":
        return _uniform_draw(all_pool, m_eff, seed, active_parts)

    if scheme == "stratified":
        # Allocate at least 1 item to each covered partition while total budget permits.
        quotas: dict[str, int] = {p: 0 for p in active_parts}
        if m_eff >= len(active_parts):
            for p in active_parts:
                quotas[p] = 1
            rem = m_eff - len(active_parts)
            # Proportional remainder by largest fractional part
            caps = {p: len(part_pools[p]) - 1 for p in active_parts}
            total_cap = sum(caps.values())
            if rem > 0 and total_cap > 0:
                raw_shares = {p: rem * (caps[p] / float(total_cap)) for p in active_parts}
                for p in active_parts:
                    add = min(caps[p], int(raw_shares[p]))
                    quotas[p] += add
                    rem -= add
                order_p = sorted(
                    active_parts,
                    key=lambda p: (-(raw_shares[p] - int(raw_shares[p])), p),
                )
                for p in order_p:
                    if rem <= 0:
                        break
                    if quotas[p] < len(part_pools[p]):
                        quotas[p] += 1
                        rem -= 1
        else:
            # Fewer samples than partitions: restrict covered scope to deterministically chosen strata
            picked_parts = sorted(active_parts, key=lambda p: _rank_bytes("cal_strata", seed, p))[
                :m_eff
            ]
            active_parts = tuple(p for p in active_parts if p in set(picked_parts))
            n_pop = sum(len(part_pools[p]) for p in active_parts)
            quotas = {p: 1 for p in active_parts}

        chosen_list: list[str] = []
        pi_map: dict[str, float] = {}
        strata: dict[str, str] = {}
        for p in active_parts:
            q_p = quotas[p]
            pool_p = part_pools[p]
            strata.update(dict.fromkeys(pool_p, p))
            ranked_p = sorted(pool_p, key=lambda cid: _rank_bytes("cal_strat_item", seed, cid))
            sel_p = ranked_p[:q_p]
            chosen_list.extend(sel_p)
            for cid in sel_p:
                pi_map[cid] = q_p / float(len(pool_p))
        return _ProbeDraw(
            tuple(chosen_list), pi_map, active_parts, n_pop, strata, "stratified", pi_map
        )

    if scheme == "right_tail":
        scored = _feature_scores(state, all_pool, bias_feature)
        vals = np.array([v for v, _ in scored], dtype=np.float64)
        cutoff = float(np.quantile(vals, tail_quantile))
        tail_pool = [cid for v, cid in scored if v >= cutoff]
        body_pool = [cid for v, cid in scored if v < cutoff]
        if not tail_pool or not body_pool or m_eff < 2:
            # No support for a two-stratum design (ties at the cutoff or m < 2): uniform fallback.
            return _uniform_draw(all_pool, m_eff, seed, active_parts)

        # Fixed total size m_eff with at least one unit per stratum (positivity in both strata).
        m_tail = min(len(tail_pool), max(1, min(m_eff - 1, round(m_eff * tail_fraction))))
        m_body = min(len(body_pool), m_eff - m_tail)
        if m_tail + m_body < m_eff:
            m_tail = min(len(tail_pool), m_eff - m_body)

        sel_tail = sorted(tail_pool, key=lambda cid: _rank_bytes("cal_tail", seed, cid))[:m_tail]
        sel_body = sorted(body_pool, key=lambda cid: _rank_bytes("cal_body", seed, cid))[:m_body]
        pi_map = {cid: m_tail / float(len(tail_pool)) for cid in sel_tail}
        pi_map.update({cid: m_body / float(len(body_pool)) for cid in sel_body})
        strata = dict.fromkeys(tail_pool, "tail")
        strata.update(dict.fromkeys(body_pool, "body"))
        return _ProbeDraw(
            tuple(sel_tail + sel_body), pi_map, active_parts, n_pop, strata, "right_tail", pi_map
        )

    # scheme == "poisson": exact per-item inclusion probabilities tilted by observable feature rank
    scored = sorted(_feature_scores(state, all_pool, bias_feature))
    # Tie-averaged ranks so that equal feature values receive equal inclusion probabilities.
    ranks = np.empty(n_pop, dtype=np.float64)
    start = 0
    while start < n_pop:
        stop = start
        while stop + 1 < n_pop and scored[stop + 1][0] == scored[start][0]:
            stop += 1
        ranks[start : stop + 1] = 0.5 * (start + stop)
        start = stop + 1
    raw_w = 1.0 + 3.0 * ranks / float(max(1, n_pop - 1))
    floor_pi = min(min_inclusion_prob, m_eff / float(n_pop))
    probs = np.clip(raw_w * (m_eff / float(np.sum(raw_w))), floor_pi, 1.0)
    # Rescale once if clipping shifted expected total
    for _ in range(4):
        free = (probs > floor_pi + 1e-12) & (probs < 1.0 - 1e-12)
        if not np.any(free):
            break
        target_rem = m_eff - float(np.sum(probs[~free]))
        if target_rem <= 0:
            break
        probs[free] = np.clip(
            probs[free] * (target_rem / float(np.sum(probs[free]))), floor_pi, 1.0
        )

    chosen_poisson: list[str] = []
    phase1: dict[str, float] = {}
    for idx, (_, cid) in enumerate(scored):
        pi_i = float(probs[idx])
        if _u64_uniform("cal_poisson", seed, cid) < pi_i:
            chosen_poisson.append(cid)
            phase1[cid] = pi_i
    pi_poisson = dict(phase1)
    if len(chosen_poisson) > m_eff:
        # Realized Poisson size is random; cap it at m_eff with a uniform phase-2 subsample so the
        # probe never exceeds its planned budget. Use the product of the first-stage
        # probability and the conditional second-stage probability as a two-phase
        # inverse-weight denominator. Marginal inclusion probabilities would require
        # averaging over all possible first-stage draws.
        n_s = len(chosen_poisson)
        kept = set(
            sorted(chosen_poisson, key=lambda cid: _rank_bytes("cal_poisson_cap", seed, cid))[
                :m_eff
            ]
        )
        chosen_poisson = [cid for cid in chosen_poisson if cid in kept]
        pi_poisson = {cid: phase1[cid] * m_eff / float(n_s) for cid in chosen_poisson}
    return _ProbeDraw(
        tuple(chosen_poisson),
        pi_poisson,
        active_parts,
        n_pop,
        dict.fromkeys(all_pool, "all"),
        "poisson",
        phase1,
    )


def sample_calibration_probe(
    state,
    *,
    sample_size: int,
    scheme: SamplingScheme = "uniform",
    covered_partitions: tuple[str, ...] | None = None,
    bias_feature: str = "bm25",
    tail_quantile: float = 0.80,
    tail_fraction: float = 0.50,
    min_inclusion_prob: float = 0.02,
    seed: int = 20261212,
    eligible: Collection[str] | None = None,
) -> tuple[tuple[str, ...], dict[str, float], tuple[str, ...], int]:
    """Draw a reproducible sample with known design weights.

    For capped Poisson draws the returned denominator is the product of
    stage probabilities. Any later missing-response adjustment is separate.

    Returns (sample_ids, inclusion_probs_by_cid, active_partitions, population_size).
    Candidates already deterministically resolved by pre-wave `rule` are excluded, as are
    candidates outside `eligible` when given (e.g. items lacking a target/reference action).
    The realized sample never exceeds `sample_size`.
    """
    draw = _draw_calibration_probe(
        state,
        sample_size=sample_size,
        scheme=scheme,
        covered_partitions=covered_partitions,
        bias_feature=bias_feature,
        tail_quantile=tail_quantile,
        tail_fraction=tail_fraction,
        min_inclusion_prob=min_inclusion_prob,
        seed=seed,
        eligible=eligible,
    )
    return draw.sample_ids, draw.pi_map, draw.active_parts, draw.n_pop


@dataclass(frozen=True)
class IPWPlattEstimator:
    """Scope-aware posterior estimator combining online IPW-Platt with optional FrozenPlatt prior."""

    use_frozen_prior: bool = True

    def estimate(self, p, action, catalog) -> float:
        online_store = getattr(catalog, "_online_ipw_platt", None)
        if online_store:
            entry = online_store.get((action.kind, action.tier))
            if entry is not None:
                coeff, covered_cids = entry
                if covered_cids is None or all(m in covered_cids for m in action.members):
                    return apply_platt(p, coeff)
        if self.use_frozen_prior:
            return FrozenPlatt().estimate(p, action, catalog)
        return float(p)


@dataclass(frozen=True)
class OnlineCalibrationPolicy:
    """Composable WavePolicy wrapper performing paid in-query IPW-Platt calibration (§2.6, §5.5).

    Bills both `target_tier` and `reference_tier` S0 probe actions through the shared
    BudgetLedger, fits IPW-weighted Platt coefficients on paid probe observations within
    the covered partition scope, preserves paid `reference_tier` decisions on probed items
    without double billing, and delegates remaining execution to `inner`.

    Probe dispatch follows a seeded random order and is capped at
    `max_budget_fraction * contract.budget` (paid measured cost plus reserved references).
    When fewer sampled pairs end up paid and valid than planned (budget truncation,
    infeasibility, invalid outputs), inclusion probabilities are corrected per sampling
    stratum (phase-2 response weighting, assuming truncation is ignorable within stratum),
    and strata left without valid evidence are removed from the calibration scope so that
    their candidates fall back to the frozen prior.
    """

    inner: WavePolicy
    target_tier: str
    reference_tier: str = "tdec_9b"
    target_kind: str = "S0"
    sample_size: int = 16
    min_samples: int = 2
    max_budget_fraction: float = 0.25
    scheme: SamplingScheme = "uniform"
    covered_partitions: tuple[str, ...] | None = None
    bias_feature: str = "bm25"
    tail_quantile: float = 0.80
    tail_fraction: float = 0.50
    min_inclusion_prob: float = 0.02
    target_mode: Literal["soft", "hard"] = "soft"
    l2: float = 1e-2
    use_prior_coeff: bool = True
    use_reference_prior: bool = True
    apply_calibration: bool = True
    seed: int = 20261212

    def __post_init__(self):
        if self.sample_size < 0 or self.min_samples < 1:
            raise ValueError("invalid calibration sample bounds")
        if not (0.0 <= self.max_budget_fraction <= 1.0):
            raise ValueError("max_budget_fraction must lie in [0, 1]")
        if self.target_mode not in ("soft", "hard"):
            raise ValueError(f"unknown target_mode {self.target_mode!r}")
        if self.target_kind != "S0":
            raise ValueError("OnlineCalibrationPolicy currently calibrates S0 actions")

    def _prior_coeff(self, catalog) -> tuple[float, float]:
        if self.use_prior_coeff:
            coeff = catalog.calibration.get((self.target_kind, self.target_tier, ""))
            if coeff is not None:
                return float(coeff[0]), float(coeff[1])
        return (1.0, 0.0)

    def _pair(self, catalog, cid):
        return catalog.point[self.target_tier, cid], catalog.point[self.reference_tier, cid]

    @staticmethod
    def _paid_cost(act, catalog) -> float:
        obs = catalog.paid[act.key]
        return float(act.cost if obs.card_seconds is None else obs.card_seconds)

    def _init_plan(self, state, catalog, contract) -> dict:
        mem_key = ("online_cal_state", self.target_tier, self.reference_tier, self.seed)
        if mem_key in state.memory:
            return state.memory[mem_key]

        # Snapshot original catalog calibration prior before any online update
        orig_prior = self._prior_coeff(catalog)
        can_probe = (
            self.sample_size >= self.min_samples
            and self.target_tier != self.reference_tier
            and self.max_budget_fraction > 0.0
        )
        # Sampling frame: only candidates that can actually yield a paired observation.
        eligible = frozenset(
            cid
            for cid in state.candidates
            if state.decisions[cid].source != "rule"
            and (self.target_tier, cid) in catalog.point
            and (self.reference_tier, cid) in catalog.point
        )
        if not eligible:
            can_probe = False

        probe_cap = float("inf")
        eff_sample_size = self.sample_size
        if can_probe and isfinite(contract.budget):
            probe_cap = self.max_budget_fraction * contract.budget
            max_pair = max(
                catalog.estimate(catalog.point[self.target_tier, cid])
                + catalog.estimate(catalog.point[self.reference_tier, cid])
                for cid in eligible
            )
            if max_pair > 0:
                eff_sample_size = min(self.sample_size, int(probe_cap // max_pair))
            if eff_sample_size < self.min_samples:
                can_probe = False

        draw = None
        if can_probe:
            draw = _draw_calibration_probe(
                state,
                sample_size=eff_sample_size,
                scheme=self.scheme,
                covered_partitions=self.covered_partitions,
                bias_feature=self.bias_feature,
                tail_quantile=self.tail_quantile,
                tail_fraction=self.tail_fraction,
                min_inclusion_prob=self.min_inclusion_prob,
                seed=self.seed,
                eligible=eligible,
            )
            if len(draw.sample_ids) < self.min_samples:
                draw = None

        if draw is None:
            sample_ids: tuple[str, ...] = ()
            pi_map: dict[str, float] = {}
            active_parts: tuple[str, ...] = ()
            n_pop, strata, scheme_used, phase1 = 0, {}, self.scheme, {}
        else:
            # Seeded dispatch order independent of stratum so truncation is random within strata.
            sample_ids = tuple(
                sorted(
                    draw.sample_ids,
                    key=lambda cid: _rank_bytes("cal_dispatch", self.seed, cid),
                )
            )
            pi_map, active_parts, n_pop = draw.pi_map, draw.active_parts, draw.n_pop
            strata, scheme_used, phase1 = draw.strata, draw.scheme, draw.phase1_pi

        targetable = {
            cid
            for cid in state.candidates
            if state.decisions[cid].source != "rule" and (self.target_tier, cid) in catalog.point
        }
        covered_cids = (
            None
            if self.covered_partitions is None and targetable <= strata.keys()
            else frozenset(strata)
        )
        info = {
            "sample_ids": sample_ids,
            "pi_map": pi_map,
            "phase1_pi": phase1,
            "strata": strata,
            "scheme_used": scheme_used,
            "active_parts": active_parts,
            "n_pop": n_pop,
            "covered_cids": covered_cids,
            "orig_prior": orig_prior,
            "probe_cap": probe_cap,
            "fitted": False,
            "coeff": None,
            "swept": True,
        }
        state.memory[mem_key] = info
        return info

    def prepare(self, state, catalog, contract) -> None:
        info = self._init_plan(state, catalog, contract)
        if not info["fitted"] and not info["sample_ids"]:
            self._try_fit(info, state, catalog, contract)
        if hasattr(self.inner, "prepare"):
            self.inner.prepare(state, catalog, contract)

    def _probe_spent(self, info: dict, catalog) -> float:
        return fsum(
            self._paid_cost(act, catalog)
            for cid in info["sample_ids"]
            for act in self._pair(catalog, cid)
            if act.key in catalog.paid
        )

    def _try_fit(self, info: dict, state, catalog, contract) -> bool:
        if info["fitted"]:
            return True
        sample_ids = info["sample_ids"]
        strata = info["strata"]
        raw_probs: list[float] = []
        targets: list[float] = []
        valid_ids: list[str] = []
        evidence_keys: list[str] = []
        probe_cost = 0.0
        ref_platt = FrozenPlatt()

        for cid in sample_ids:
            t_act, r_act = self._pair(catalog, cid)
            # Every paid probe call is accounted, including targets whose reference was cut.
            for act in (t_act, r_act):
                if act.key in catalog.paid:
                    probe_cost += self._paid_cost(act, catalog)
                    evidence_keys.append(act.key)
            if t_act.key not in catalog.paid or r_act.key not in catalog.paid:
                continue
            t_obs = catalog.paid[t_act.key]
            r_obs = catalog.paid[r_act.key]
            if t_obs.invalid or r_obs.invalid:
                continue
            p_raw = float(t_obs.probabilities[1])
            q_raw = float(r_obs.probabilities[1])
            q_ref = ref_platt.estimate(q_raw, r_act, catalog) if self.use_reference_prior else q_raw
            y_val = (
                q_ref
                if self.target_mode == "soft"
                else (1.0 if contract.gain(q_ref) >= -1e-15 else 0.0)
            )
            raw_probs.append(p_raw)
            targets.append(y_val)
            valid_ids.append(cid)

        # Phase-2 response correction within strata: pi_eff = pi * (valid / planned).
        planned: dict[str, int] = {}
        for cid in sample_ids:
            planned[strata[cid]] = planned.get(strata[cid], 0) + 1
        responded: dict[str, int] = {}
        for cid in valid_ids:
            responded[strata[cid]] = responded.get(strata[cid], 0) + 1
        eff_pi = {
            cid: info["pi_map"][cid] * responded[strata[cid]] / float(planned[strata[cid]])
            for cid in valid_ids
        }
        supported = tuple(sorted(responded))
        all_strata = set(strata.values())
        if set(supported) != all_strata:
            # Missing support: strata without valid paid evidence leave the calibration scope.
            info["covered_cids"] = frozenset(cid for cid, s in strata.items() if s in responded)

        info["fitted"] = True
        if len(valid_ids) < self.min_samples:
            status = "insufficient_samples"
        elif self.target_mode == "hard" and len(set(targets)) < 2:
            status = "single_class"
        else:
            status = "fitted"

        fitted_coeff = info["orig_prior"]
        if status == "fitted":
            fitted_coeff = fit_ipw_platt(
                raw_probs,
                targets,
                [eff_pi[cid] for cid in valid_ids],
                prior_coeff=info["orig_prior"],
                l2=self.l2,
            )
            if self.apply_calibration:
                info["coeff"] = fitted_coeff
                info["swept"] = False

                online_store = getattr(catalog, "_online_ipw_platt", None)
                if online_store is None:
                    online_store = {}
                    catalog._online_ipw_platt = online_store
                online_store[(self.target_kind, self.target_tier)] = (
                    fitted_coeff,
                    info["covered_cids"],
                )

                # When all partitions are covered, also populate catalog.calibration so default
                # FrozenPlatt works
                if info["covered_cids"] is None:
                    catalog.calibration[(self.target_kind, self.target_tier, "")] = fitted_coeff
                    for cid in state.candidates:
                        act = catalog.point.get((self.target_tier, cid))
                        if act is not None and act.bucket:
                            catalog.calibration[
                                (self.target_kind, self.target_tier, act.bucket)
                            ] = fitted_coeff
            else:
                status = "probe_only"

        paid_t_cnt = sum(
            1 for cid in sample_ids if catalog.point[self.target_tier, cid].key in catalog.paid
        )
        paid_r_cnt = sum(
            1 for cid in sample_ids if catalog.point[self.reference_tier, cid].key in catalog.paid
        )
        if not sample_ids or not evidence_keys:
            status = "not_started"
        record = CalibrationRecord(
            target_kind=self.target_kind,
            target_tier=self.target_tier,
            reference_tier=self.reference_tier,
            scheme=self.scheme,
            population_size=info["n_pop"],
            covered_partitions=info["active_parts"],
            sample_ids=tuple(valid_ids),
            inclusion_probs=tuple((cid, eff_pi[cid]) for cid in valid_ids),
            probe_cost=probe_cost,
            prior_coeff=info["orig_prior"],
            fitted_coeff=fitted_coeff,
            evidence_keys=tuple(evidence_keys),
            effective_scheme=info["scheme_used"],
            status=status,
            planned_ids=tuple(sample_ids),
            phase1_probabilities=tuple(sorted(info["phase1_pi"].items())),
            planned_inclusion_probs=tuple((cid, info["pi_map"][cid]) for cid in sample_ids),
            supported_strata=supported,
            covered_size=-1 if info["covered_cids"] is None else len(info["covered_cids"]),
            requested_size=self.sample_size,
            paid_target_count=paid_t_cnt,
            paid_reference_count=paid_r_cnt,
        )
        records = list(state.memory.get("calibration_records", ()))
        records.append(record)
        state.memory["calibration_records"] = tuple(records)
        state.memory["online_calibration"] = record
        return status == "fitted"

    def after_wave(self, state, catalog, contract) -> None:
        info = self._init_plan(state, catalog, contract)
        sample_ids = info["sample_ids"]
        if not info["fitted"] and sample_ids:
            all_done = all(
                act.key in state.requested for cid in sample_ids for act in self._pair(catalog, cid)
            )
            if all_done:
                self._try_fit(info, state, catalog, contract)

        # An invalid reference probe must not discard the paid, valid target observation of the
        # same item: restore the target-tier S0 decision (calibrated below when in scope).
        for cid in sample_ids:
            t_act, r_act = self._pair(catalog, cid)
            d = state.decisions[cid]
            if (
                d.source == "invalid"
                and d.dependencies == (r_act.key,)
                and t_act.key in catalog.paid
                and not catalog.paid[t_act.key].invalid
            ):
                p_raw = float(catalog.paid[t_act.key].probabilities[1])
                est = getattr(state, "estimator", None)
                p = est.estimate(p_raw, t_act, catalog) if est is not None else p_raw
                state.update(Decision(cid, p, "S0", (t_act.key,), True, ()))
                if info.get("coeff") is not None:
                    info["swept"] = False

        # Enforce exact scoped IPW-Platt probability on target_tier S0 decisions. The first pass
        # after fitting sweeps all decisions (e.g. probed targets whose reference was cut);
        # later passes only touch this wave's updates.
        coeff = info.get("coeff")
        if coeff is not None:
            covered_cids = info["covered_cids"]
            pool = state.updates if info["swept"] else state.decisions
            info["swept"] = True
            for cid, d in list(pool.items()):
                if d.source == "S0" and len(d.dependencies) == 1 and d.probability is not None:
                    act = catalog.actions[d.dependencies[0]]
                    if act.kind == self.target_kind and act.tier == self.target_tier:
                        in_scope = covered_cids is None or cid in covered_cids
                        if in_scope:
                            obs = catalog.paid[act.key]
                            if not obs.invalid:
                                new_p = apply_platt(float(obs.probabilities[1]), coeff)
                                if abs(new_p - d.probability) > 1e-15:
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

        if hasattr(self.inner, "after_wave"):
            self.inner.after_wave(state, catalog, contract)

    def propose_wave(self, state, catalog, contract) -> Proposal:
        info = self._init_plan(state, catalog, contract)
        sample_ids = info["sample_ids"]
        if not info["fitted"] and not sample_ids:
            self._try_fit(info, state, catalog, contract)
        if not info["fitted"] and sample_ids:
            feas = getattr(state, "feasibility", None) or ActionFeasibility()
            left = info["probe_cap"] - self._probe_spent(info, catalog)
            # Reserve references for targets that are already paid.
            left -= fsum(
                catalog.estimate(r)
                for cid in sample_ids
                for t, r in (self._pair(catalog, cid),)
                if t.key in catalog.paid and r.key not in state.requested
            )
            # Stop at the first unaffordable item (prefix of the seeded order) so truncation is
            # never selected on cost.
            target_todo = []
            for cid in sample_ids:
                t_act, r_act = self._pair(catalog, cid)
                if t_act.key in state.requested:
                    continue
                need = catalog.estimate(t_act) + catalog.estimate(r_act)
                if need > left + 1e-12 or not feas.check(t_act, state, catalog, contract).feasible:
                    break
                target_todo.append(t_act)
                left -= need
            if target_todo:
                return batch(state, contract, target_todo, "calibration probe: target")

            # Only probe reference on items where target probe has already been paid
            left = info["probe_cap"] - self._probe_spent(info, catalog)
            ref_todo = []
            for cid in sample_ids:
                t_act, r_act = self._pair(catalog, cid)
                if t_act.key not in catalog.paid or r_act.key in state.requested:
                    continue
                need = catalog.estimate(r_act)
                if need > left + 1e-12 or not feas.check(r_act, state, catalog, contract).feasible:
                    break
                ref_todo.append(r_act)
                left -= need
            if ref_todo:
                return batch(state, contract, ref_todo, "calibration probe: reference")

            # Either all pairs settled or remaining probe items are unaffordable: finalize now
            self._try_fit(info, state, catalog, contract)

        return self.inner.propose_wave(state, catalog, contract)


# ---------------------------------------------------------------------------
# Cross-Partition Information Propagation & Independent Control (§3.3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PartitionRateEstimate:
    partition: str
    total: int
    observed: int
    positive_mass: float
    prior_rate: float
    coordinate: float
    posterior_rate: float
    effective_mode: str = ""


def estimate_partition_rates(
    state,
    *,
    mode: PropagationMode = "independent",
    feature: str = "bm25",
    default_prior: float = 0.5,
    prior_strength: float = 2.0,
    bandwidth: float = 0.5,
    l2: float = 0.5,
) -> dict[str, PartitionRateEstimate]:
    """Estimate conditional positive rates per partition under independent or propagated models."""
    if mode not in ("independent", "global_shift", "kernel", "linear_logit"):
        raise ValueError(f"unknown propagation mode {mode!r}")
    if not (0.0 < default_prior < 1.0) or prior_strength <= 0.0:
        raise ValueError("invalid prior settings")
    if bandwidth <= 0.0 or l2 <= 0.0:
        raise ValueError("bandwidth and l2 must be positive")

    cache_key = (
        getattr(state, "_epoch", 0),
        id(state.partitions),
        mode,
        feature,
        default_prior,
        prior_strength,
        bandwidth,
        l2,
    )
    est_cache = state.memory.get("_part_rates_cache")
    if est_cache is not None and est_cache[0] == cache_key:
        return est_cache[1]

    part_names = list(state.partitions.keys())
    n_parts = len(part_names)
    static_key = (id(state.partitions), feature, default_prior)
    static_cache = state.memory.get("_part_static_cache")
    if static_cache is not None and static_cache[0] == static_key:
        totals, priors, coords, coords_supported = static_cache[1]
    else:
        raw_coords: list[float | None] = []
        priors = []
        totals = []
        for b_name in part_names:
            ids = state.partitions[b_name]
            totals.append(len(ids))
            p_vals = [
                float(state.candidates[cid].prior)
                for cid in ids
                if state.candidates[cid].prior is not None
            ]
            pi0 = (fsum(p_vals) / len(p_vals)) if p_vals else default_prior
            priors.append(_clip_prob(pi0, 1e-4))
            f_vals = [
                fv
                for cid in ids
                if (fv := _feature_value(state.candidates[cid], feature)) is not None
            ]
            raw_coords.append((fsum(f_vals) / len(f_vals)) if f_vals else None)
        coords_supported = all(c is not None for c in raw_coords) and n_parts > 1
        if coords_supported:
            arr = np.array(raw_coords, dtype=np.float64)
            span = float(np.max(arr) - np.min(arr))
            coords = (
                [float((v - np.min(arr)) / span) for v in arr]
                if span > 1e-12
                else [0.0 for _ in part_names]
            )
        else:
            coords = [idx / float(max(1, n_parts - 1)) for idx in range(n_parts)]
        state.memory["_part_static_cache"] = (
            static_key,
            (totals, priors, coords, coords_supported),
        )

    counts: list[int] = []
    masses: list[float] = []
    decisions = state.decisions
    for b_name in part_names:
        n_b = 0
        s_b = 0.0
        for cid in state.partitions[b_name]:
            d = decisions[cid]
            if (
                d.source in ("S0", "S4", "rule", "S1:closed", "S2:closed")
                and d.probability is not None
            ):
                n_b += 1
                s_b += float(d.probability)
        counts.append(n_b)
        masses.append(s_b)

    # Coordinate-based propagation needs an observable coordinate for every partition; the
    # index fallback above only orders partitions, so it must not define kernel/trend distance.
    if mode in ("kernel", "linear_logit") and not coords_supported:
        mode = "independent"
    if sum(counts) == 0 or n_parts <= 1:
        mode = "independent"

    posteriors: list[float] = []
    if mode == "independent":
        for pi0, n_b, s_b in zip(priors, counts, masses, strict=True):
            posteriors.append((prior_strength * pi0 + s_b) / (prior_strength + n_b))
    elif mode == "kernel":
        for i in range(n_parts):
            num = prior_strength * priors[i]
            den = prior_strength
            for j in range(n_parts):
                if counts[j] == 0:
                    continue
                dist_sq = ((coords[i] - coords[j]) / bandwidth) ** 2
                w_ij = exp(-0.5 * dist_sq)
                num += w_ij * masses[j]
                den += w_ij * counts[j]
            posteriors.append(num / den)
    else:
        # Fit the transferred prior without the receiving bucket. Its own
        # observations then enter exactly once in the local posterior.
        logits_list = [_logit(pi0, 1e-4) for pi0 in priors]
        if mode == "global_shift":

            def transferred_prior(idx):
                tot_n = sum(counts) - counts[idx]
                if tot_n == 0:
                    return priors[idx]

                # Strictly convex 1D regularized logistic shift: g'(x) >= l2 > 0 everywhere.
                # Damped Newton with guaranteed bracketed bisection fallback.
                def _grad_hess(xv: float) -> tuple[float, float]:
                    g = l2 * xv
                    h = l2
                    for j in range(n_parts):
                        if j == idx or counts[j] == 0:
                            continue
                        z = logits_list[j] + xv
                        if z >= 0.0:
                            ez = exp(-z)
                            sig = 1.0 / (1.0 + ez)
                        else:
                            ez = exp(z)
                            sig = ez / (1.0 + ez)
                        nj = float(counts[j])
                        g += nj * sig - masses[j]
                        h += nj * sig * (1.0 - sig)
                    return g, h

                x = 0.0
                g_cur = 0.0
                for _ in range(40):
                    g_cur, h_cur = _grad_hess(x)
                    if abs(g_cur) < 1e-11:
                        break
                    step = max(-2.0, min(2.0, g_cur / h_cur))
                    x -= step
                    if abs(step) < 1e-12:
                        break
                if abs(g_cur) >= 1e-8 or not isfinite(x):
                    lo_b, hi_b = -50.0, 50.0
                    while _grad_hess(lo_b)[0] > 0.0:
                        lo_b *= 2.0
                    while _grad_hess(hi_b)[0] < 0.0:
                        hi_b *= 2.0
                    for _ in range(80):
                        mid = 0.5 * (lo_b + hi_b)
                        if _grad_hess(mid)[0] > 0.0:
                            hi_b = mid
                        else:
                            lo_b = mid
                        if hi_b - lo_b < 1e-12:
                            break
                    x = 0.5 * (lo_b + hi_b)
                z_i = logits_list[idx] + x
                return (1.0 / (1.0 + exp(-z_i))) if z_i >= 0.0 else (exp(z_i) / (1.0 + exp(z_i)))
        else:
            logits = np.array(logits_list)
            design = np.ones((n_parts, 2))
            design[:, 1] = np.asarray(coords) - np.mean(coords)

            def transferred_prior(idx):
                n = np.array(counts, dtype=float)
                s = np.array(masses, dtype=float)
                n[idx] = s[idx] = 0
                if not n.any():
                    return priors[idx]

                def objective(params):
                    eta = logits + design @ params
                    loss = n @ np.logaddexp(0.0, eta) - s @ eta + 0.5 * l2 * (params @ params)
                    grad = design.T @ (n * expit(eta) - s) + l2 * params
                    return float(loss), grad

                res = minimize(objective, x0=np.zeros(design.shape[1]), jac=True, method="BFGS")
                if not np.isfinite(res.x).all():
                    return priors[idx]
                return float(expit(logits[idx] + design[idx] @ res.x))

        for idx, (n_b, s_b) in enumerate(zip(counts, masses, strict=True)):
            posteriors.append(
                (prior_strength * transferred_prior(idx) + s_b) / (prior_strength + n_b)
            )

    result = {
        b_name: PartitionRateEstimate(
            partition=b_name,
            total=totals[i],
            observed=counts[i],
            positive_mass=masses[i],
            prior_rate=priors[i],
            coordinate=coords[i],
            posterior_rate=_clip_prob(posteriors[i], 1e-6),
            effective_mode=mode,
        )
        for i, b_name in enumerate(part_names)
    }
    state.memory["_part_rates_cache"] = (cache_key, result)
    return result


@dataclass(frozen=True)
class CrossPartitionPolicy:
    """Partition-scheduling WavePolicy comparing independent vs cross-partition rate propagation (§3.3)."""

    tier: str
    mode: PropagationMode = "independent"
    feature: str = "bm25"
    default_prior: float = 0.5
    prior_strength: float = 2.0
    bandwidth: float = 0.5
    l2: float = 0.5
    ucb_weight: float = 0.0
    initial_probe_per_partition: int = 0
    group_structure: Literal["S0", "S1", "S2"] = "S0"
    k: int = 4
    group_max_rate: float = 0.20
    stop_when_quota_met: bool = True
    stop_on_nonpositive_expected_gain: bool = False
    update_unjudged_priors: bool = False
    seed: int = 20261212

    def __post_init__(self):
        if self.mode not in ("independent", "global_shift", "kernel", "linear_logit"):
            raise ValueError(f"unknown propagation mode {self.mode!r}")
        if self.initial_probe_per_partition < 0 or self.ucb_weight < 0.0:
            raise ValueError("invalid exploration settings")
        if self.group_structure not in ("S0", "S1", "S2"):
            raise ValueError(f"unsupported group_structure {self.group_structure!r}")

    def _ordered_partition_items(self, state, b_name: str) -> tuple[str, ...]:
        key = ("xpart_order", self.seed, b_name)
        if key not in state.memory:
            ids = state.partitions[b_name]
            state.memory[key] = tuple(
                sorted(ids, key=lambda cid: _rank_bytes("xpart_item", self.seed, cid))
            )
        return state.memory[key]

    def _record_rates(self, state) -> dict[str, PartitionRateEstimate]:
        rates = estimate_partition_rates(
            state,
            mode=self.mode,
            feature=self.feature,
            default_prior=self.default_prior,
            prior_strength=self.prior_strength,
            bandwidth=self.bandwidth,
            l2=self.l2,
        )
        snap = {b: est.posterior_rate for b, est in rates.items()}
        state.memory["partition_posteriors"] = snap
        hist = list(state.memory.get("partition_history", ()))
        hist.append((state.wave, snap))
        state.memory["partition_history"] = tuple(hist)
        return rates

    def prepare(self, state, catalog, contract) -> None:
        for b_name in state.partitions:
            self._ordered_partition_items(state, b_name)

    def after_wave(self, state, catalog, contract) -> None:
        rates = self._record_rates(state)
        if not self.update_unjudged_priors:
            return
        paid_deps = tuple(sorted(catalog.paid.keys()))
        if not paid_deps:
            return
        for b_name, est in rates.items():
            for cid in state.partitions[b_name]:
                prev = state.decisions[cid]
                if prev.source == "prior" and (
                    prev.probability is None or abs(prev.probability - est.posterior_rate) > 1e-15
                ):
                    state.update(
                        Decision(
                            cid,
                            est.posterior_rate,
                            "prior",
                            paid_deps,
                            True,
                        )
                    )

    def _quota_satisfied(self, state, contract) -> bool:
        if not self.stop_when_quota_met or contract.limit is None:
            return False
        qualifying = sum(
            1
            for d in state.decisions.values()
            if d.eligible
            and d.probability is not None
            and d.source not in ("prior",)
            and not d.source.startswith(("S1", "S2"))
            and contract.gain(d.probability) >= -1e-15
        )
        return qualifying >= contract.limit

    def propose_wave(self, state, catalog, contract) -> Proposal:
        tier_cov = state.memory.setdefault("_xpart_tier_cov", {})
        full_cov = tier_cov.get(self.tier)
        if full_cov is None:
            full_cov = all((self.tier, x) in catalog.point for x in state.candidates)
            tier_cov[self.tier] = full_cov
        if not full_cov and any(
            (self.tier, x) not in catalog.point
            for x, d in state.decisions.items()
            if d.source == "prior"
        ):
            return Proposal(reason="no coverage")

        if self._quota_satisfied(state, contract):
            return Proposal(reason="quota met")

        decisions = state.decisions
        requested = state.requested
        paid = catalog.paid
        point = catalog.point
        avail_tol = state.available + 1e-12
        tier = self.tier
        unjudged_by_part = {
            b_name: [
                cid
                for cid in self._ordered_partition_items(state, b_name)
                if decisions[cid].source == "prior" and point[tier, cid].key not in requested
            ]
            for b_name in state.partitions
        }
        active_parts = [b for b, rem in unjudged_by_part.items() if rem]
        if not active_parts:
            return Proposal(reason="complete")

        feas = getattr(state, "feasibility", None) or ActionFeasibility()

        # Optional initial micro-probe across partitions before trend commitment
        if self.initial_probe_per_partition > 0:
            probe_actions = []
            for b_name in state.partitions:
                observed_in_b = sum(
                    1 for cid in state.partitions[b_name] if decisions[cid].source != "prior"
                )
                need = self.initial_probe_per_partition - observed_in_b
                if need > 0:
                    for cid in unjudged_by_part[b_name][:need]:
                        act = point[tier, cid]
                        if feas.check(act, state, catalog, contract).feasible:
                            probe_actions.append(act)
            if probe_actions:
                return batch(state, contract, probe_actions, f"partition probe:{self.mode}")

        rates = estimate_partition_rates(
            state,
            mode=self.mode,
            feature=self.feature,
            default_prior=self.default_prior,
            prior_strength=self.prior_strength,
            bandwidth=self.bandwidth,
            l2=self.l2,
        )
        state.memory["partition_posteriors"] = {b: r.posterior_rate for b, r in rates.items()}

        scored_parts = []
        r_tp, l_fp, l_fn = contract.weights
        pos_value = r_tp + l_fn
        no_curves = not catalog.curves
        for idx, b_name in enumerate(state.partitions):
            rem = unjudged_by_part[b_name]
            if not rem:
                continue
            est = rates[b_name]
            eff_rate = min(
                1.0,
                est.posterior_rate + self.ucb_weight / sqrt(1.0 + est.observed),
            )
            affordable_acts = []
            cost_sum = 0.0
            for cid in rem:
                a = point[tier, cid]
                if a.key in paid:
                    continue
                c_est = float(a.cost) if no_curves else catalog.estimate(a)
                if c_est <= avail_tol:
                    affordable_acts.append(a)
                    cost_sum += c_est
            if not affordable_acts:
                continue
            avg_cost = cost_sum / len(affordable_acts)
            # Expected positive yield per card-second from evaluating a candidate in partition b
            expected_step_gain = (
                eff_rate * pos_value
                if contract.limit is not None
                else max(0.0, contract.gain(eff_rate))
                + min(pos_value * eff_rate, l_fp * (1.0 - eff_rate))
            )
            if self.stop_on_nonpositive_expected_gain and contract.gain(eff_rate) <= 0.0:
                continue
            score = expected_step_gain / max(avg_cost, 1e-12)
            scored_parts.append((score, eff_rate, -idx, b_name, affordable_acts, est))

        if not scored_parts:
            has_any_unjudged = any(unjudged_by_part.values())
            if self.stop_on_nonpositive_expected_gain:
                # Check if any partition had affordable actions that were skipped due to negative gain
                any_affordable = any(
                    feas.check(catalog.point[self.tier, cid], state, catalog, contract).feasible
                    for rem in unjudged_by_part.values()
                    for cid in rem
                )
                if any_affordable:
                    return Proposal(
                        reason="no positive gain",
                        estimate=Plan("immediate_stop", 0.0, 0.0, step_gain=0.0, step_cost=0.0),
                    )
            return Proposal(reason="budget exhausted" if has_any_unjudged else "complete")

        scored_parts.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
        _best_score, _best_rate, _, chosen_b, s0_acts, chosen_est = scored_parts[0]

        # Sparse partition routing to group exclusion if enabled and feasible
        if (
            self.group_structure in ("S1", "S2")
            and chosen_est.posterior_rate <= self.group_max_rate
        ):
            groups = catalog.groups.get((self.tier, self.group_structure, self.k), ())
            if groups and state.assembler is not None:
                part_scope = set(state.partitions[chosen_b])
                scoped_groups = [g for g in groups if part_scope.issuperset(g.members)]
                rem_set = set(unjudged_by_part[chosen_b])
                feas_groups = [
                    g
                    for g in state.assembler.assemble(rem_set, scoped_groups)
                    if g.key not in state.requested
                    and feas.check(g, state, catalog, contract).feasible
                ]
                if feas_groups:
                    return batch(
                        state,
                        contract,
                        feas_groups,
                        f"cross_partition:{self.mode}:{chosen_b}:{self.group_structure}",
                    )

        return batch(
            state,
            contract,
            s0_acts,
            f"cross_partition:{self.mode}:{chosen_b}:S0",
        )


_COLD_START_S1_EMPTY_OPEN: float = 0.35


class _SingleFallbackPartitioner:
    def partition(self, candidates, features, catalog):
        return {"all": tuple(c.candidate_id for c in candidates)}


def _infer_partitioner_features(partitioner) -> tuple[str, ...]:
    feat = getattr(partitioner, "feature", None)
    if feat == "__length_complexity__" or type(partitioner).__name__ == "LengthComplexityPartition":
        return ("total_char_len", "constraint_cnt")
    feats = getattr(partitioner, "features", None)
    if isinstance(feats, (tuple, list)):
        return tuple(str(f) for f in feats if f)
    if isinstance(feat, str) and feat and not feat.startswith("__"):
        return (feat,)
    return ()


@dataclass(frozen=True)
class PartitionSelectionRecord:
    """Auditable record of reusable Wave-1 S0 sampling & online partition selection (§3.1, §3.3)."""

    probe_tier: str
    sample_ids: tuple[str, ...]
    observed_count: int
    global_posterior_rate: float
    chosen_name: str
    feature_fee: float
    expected_baseline_cost: float
    expected_chosen_exec_cost: float
    expected_net_saving: float
    candidates_evaluated: tuple[tuple[str, float, float, float], ...]
    bucket_posteriors: tuple[tuple[str, int, float], ...]
    selection_objective: str = "budgeted_utility"
    feature_access: str = "sample_then_full"
    sample_feature_fee: float = 0.0
    expected_baseline_utility: float = 0.0
    expected_chosen_utility: float = 0.0


@dataclass(frozen=True)
class OnlinePartitionSelector:
    """Reusable Wave-1 S0-sampling online partition selector with causal 3-state feature billing.

    Enforces three feature states (`unmaterialized` -> `sample_materialized` -> `full_materialized`):
    paid features are invisible on unsampled items until irrevocably committed, and selection can
    optimize either budget-constrained expected utility (`budgeted_utility`, default) or full-scan
    cost reduction (`cost_saving`).
    """

    inner: WavePolicy
    probe_tier: str = ""
    sample_size: int = 32
    candidates: tuple | None = None
    default_prior: float = 0.25
    prior_strength: float = 2.0
    group_k: int = 4
    group_overhead: float = 0.30
    empty_open_rate: float | None = None
    min_net_gain: float = 0.0
    selection_objective: Literal["budgeted_utility", "cost_saving"] = "budgeted_utility"
    feature_access: Literal["sample_then_full", "free_only"] = "sample_then_full"
    max_sample_feature_fraction: float = 0.15
    allow_group_pruning: bool = True
    stop_when_quota_met: bool = True
    seed: int = 20261212
    max_probe_budget_fraction: float | None = None
    min_budget_probe: int = 8
    max_paid_feature_budget_share: float = 1.0
    order_within_buckets: bool = False

    def __post_init__(self):
        if self.sample_size < 0:
            raise ValueError("sample_size must be non-negative")
        if not (0.0 < self.default_prior < 1.0) or self.prior_strength <= 0.0:
            raise ValueError("invalid prior settings")
        if self.group_k < 2 or not (0.0 <= self.group_overhead <= 2.0):
            raise ValueError("invalid group pricing settings")
        if self.empty_open_rate is not None and not (0.0 <= self.empty_open_rate <= 1.0):
            raise ValueError("empty_open_rate must lie in [0, 1]")
        if self.selection_objective not in ("budgeted_utility", "cost_saving"):
            raise ValueError(f"unknown selection_objective {self.selection_objective!r}")
        if self.feature_access not in ("sample_then_full", "free_only"):
            raise ValueError(f"unknown feature_access {self.feature_access!r}")
        if not (0.0 <= self.max_sample_feature_fraction <= 1.0):
            raise ValueError("max_sample_feature_fraction must lie in [0, 1]")
        if self.max_probe_budget_fraction is not None and not (
            0.0 < self.max_probe_budget_fraction <= 1.0
        ):
            raise ValueError("max_probe_budget_fraction must lie in (0, 1]")
        if self.min_budget_probe < 1:
            raise ValueError("min_budget_probe must be >= 1")
        if not (0.0 < self.max_paid_feature_budget_share <= 1.0):
            raise ValueError("max_paid_feature_budget_share must lie in (0, 1]")

    def _resolve_tier(self, catalog) -> str:
        if self.probe_tier:
            return self.probe_tier
        inner_tier = getattr(self.inner, "tier", "")
        if inner_tier:
            return str(inner_tier)
        tiers = sorted({t for t, _ in catalog.point})
        return tiers[0] if tiers else ""

    def _candidate_specs(self, state) -> tuple[tuple[str, object, tuple[str, ...]], ...]:
        builder = state.memory.get("partition_builder")
        if self.candidates is None:
            raw = state.memory.get("default_partition_candidates") or (
                ("single", _SingleFallbackPartitioner(), ()),
            )
        else:
            raw = self.candidates
        specs: list[tuple[str, object, tuple[str, ...]]] = []
        has_single = False
        for entry in raw:
            if len(entry) == 2:
                name, part_obj = entry
                if isinstance(part_obj, (str, dict)) and callable(builder):
                    part_obj = builder(part_obj)
                req = _infer_partitioner_features(part_obj)
            elif len(entry) == 3:
                name, part_obj, req_raw = entry
                if isinstance(part_obj, (str, dict)) and callable(builder):
                    part_obj = builder(part_obj)
                req = tuple(str(f) for f in req_raw if f)
            else:
                raise ValueError(f"invalid partition candidate entry {entry!r}")
            if str(name) == "single" or type(part_obj).__name__ in (
                "SinglePartition",
                "_SingleFallbackPartitioner",
            ):
                has_single = True
            specs.append((str(name), part_obj, req))
        if not has_single:
            specs.insert(0, ("single", _SingleFallbackPartitioner(), ()))
        return tuple(specs)

    def _init_plan(self, state, catalog, contract) -> dict:
        key = ("online_part_select", id(self))
        if key in state.memory:
            return state.memory[key]
        tier = self._resolve_tier(catalog)
        pool = [
            cid
            for cid, d in state.decisions.items()
            if d.source != "rule" and (tier, cid) in catalog.point
        ]
        ranked = sorted(pool, key=lambda cid: _rank_bytes("part_select_probe", self.seed, cid))
        m_eff = min(self.sample_size, len(ranked))
        if (
            self.max_probe_budget_fraction is not None
            and m_eff > 0
            and isfinite(contract.budget)
            and contract.budget > 0.0
        ):
            head_n = min(len(ranked), max(m_eff, 32))
            c_mean = fsum(catalog.estimate(catalog.point[tier, cid]) for cid in ranked[:head_n]) / head_n
            if c_mean > 1e-12:
                m_bud = max(
                    min(self.min_budget_probe, len(ranked)),
                    int((self.max_probe_budget_fraction * contract.budget) / c_mean),
                )
                m_eff = min(m_eff, m_bud)
        info = {
            "tier": tier,
            "sample_ids": tuple(ranked[:m_eff]),
            "selected": False,
            "sample_feature_spent": 0.0,
        }
        state.memory[key] = info
        return info

    def _confirmed_qualifying(self, state, contract) -> int:
        return sum(
            1
            for d in state.decisions.values()
            if d.eligible
            and d.probability is not None
            and d.source not in ("prior",)
            and not d.source.startswith(("S1", "S2"))
            and contract.gain(d.probability) >= -1e-15
        )

    def _rel_group_cost(self, p_b: float, gamma_k: float, alpha_0: float) -> float:
        q_empty = (1.0 - _clip_prob(p_b, 1e-6)) ** self.group_k
        return min(1.0, gamma_k + 1.0 - (1.0 - alpha_0) * q_empty)

    def _select_partition(self, info: dict, state, catalog, contract) -> None:
        info["selected"] = True
        tier = info["tier"]
        paid_probs = {
            cid: float(state.decisions[cid].probability)
            for cid in info["sample_ids"]
            if state.decisions[cid].source in ("S0", "S4", "rule")
            and state.decisions[cid].probability is not None
        }
        n_obs = len(paid_probs)
        s_obs = fsum(paid_probs.values())
        p_bar = _clip_prob(
            (self.prior_strength * self.default_prior + s_obs) / (self.prior_strength + n_obs),
            1e-6,
        )

        rem_all = [
            cid
            for cid, d in state.decisions.items()
            if d.source == "prior" and (tier, cid) in catalog.point
        ]
        c0_map = {cid: catalog.estimate(catalog.point[tier, cid]) for cid in rem_all}
        c0_mean = (fsum(c0_map.values()) / len(c0_map)) if c0_map else 0.0
        min_act_cost = min(c0_map.values()) if c0_map else 0.0

        has_unlocked_groups = self.allow_group_pruning and any(
            t == tier and kind in ("S1", "S2") for t, kind, _ in catalog.groups
        )
        alpha_0 = (
            float(self.empty_open_rate)
            if self.empty_open_rate is not None
            else _COLD_START_S1_EMPTY_OPEN
        )
        gamma_k = self.group_overhead
        grp_specs = (
            catalog.groups.get((tier, "S1", self.group_k), ()) if has_unlocked_groups else ()
        )
        if grp_specs and c0_mean > 1e-12:
            per_item_grp = fsum(
                catalog.estimate(g) / max(len(g.members), 1) for g in grp_specs
            ) / len(grp_specs)
            gamma_k = per_item_grp / c0_mean

        def _estimate_sample_paid_gamma(sample_cids) -> float:
            """Estimate group per-item cost ratio from sample-materialized S0 lengths only."""
            if not sample_cids or c0_mean <= 1e-12:
                return self.group_overhead
            curve_s1 = catalog.curves.get((tier, "S1"))
            s0_toks = [
                catalog.point[tier, cid].tokens
                for cid in sample_cids
                if (tier, cid) in catalog.point and catalog.point[tier, cid].tokens > 0
            ]
            if not s0_toks:
                return self.group_overhead
            mean_tok = fsum(s0_toks) / len(s0_toks)
            has_ent = all(bool(state.candidates[cid].entities) for cid in sample_cids)
            # Conservative shared instruction/entity prompt estimate from S0 token scale
            shared_tok = min(mean_tok * (0.45 if has_ent else 0.35), 240.0 if has_ent else 120.0)
            est_grp_tok = int(round(shared_tok + self.group_k * max(16.0, mean_tok - shared_tok)))
            if curve_s1 is not None:
                c_grp = float(curve_s1(est_grp_tok))
            elif tier in catalog.rates:
                c_grp = float(est_grp_tok) * float(catalog.rates[tier]) / 1e6
            else:
                return self.group_overhead
            return (c_grp / float(self.group_k)) / c0_mean

        def _free_bucket_rel_group_cost(b_ids: tuple[str, ...], p_b: float, c_b: float) -> float:
            if not has_unlocked_groups or c_b <= 1e-12:
                return 1.0
            b_set = set(b_ids)
            best_rel = 1.0
            for k_cand in (8, 4, self.group_k):
                cand_grps = catalog.groups.get((tier, "S1", k_cand), ())
                if not cand_grps:
                    continue
                used_m: set[str] = set()
                cov_items = 0
                grp_c_sum = 0.0
                s0_c_sum = 0.0
                for g in cand_grps:
                    if len(g.members) < 2 or not b_set.issuperset(g.members) or not used_m.isdisjoint(g.members):
                        continue
                    fresh_m = [m for m in g.members if m in c0_map]
                    if len(fresh_m) < 2:
                        continue
                    used_m.update(g.members)
                    cov_items += len(fresh_m)
                    grp_c_sum += catalog.estimate(g)
                    s0_c_sum += fsum(c0_map[m] for m in fresh_m)
                if cov_items <= 0 or s0_c_sum <= 1e-12:
                    continue
                rem_n = sum(1 for cid in b_ids if cid in c0_map)
                cov_frac = min(1.0, cov_items / float(max(rem_n, 1)))
                gamma_b = grp_c_sum / s0_c_sum
                q_emp = (1.0 - _clip_prob(p_b, 1e-6)) ** k_cand
                rel_cov = min(1.0, gamma_b + 1.0 - (1.0 - alpha_0) * q_emp)
                rel_total = cov_frac * rel_cov + (1.0 - cov_frac) * 1.0
                if rel_total < best_rel:
                    best_rel = rel_total
            return best_rel

        k_rem = None
        if contract.limit is not None:
            k_rem = max(0, int(contract.limit) - self._confirmed_qualifying(state, contract))

        a_pos = float(contract.weights[0] + contract.weights[2])
        items_list = list(state.candidates.values())
        fmap = {cid: dict(c.features) for cid, c in state.candidates.items()}
        # (name, part_obj, full_parts_if_free, post_b, req_feats, full_exec_cost, bud_cost, bud_util, rem_fee)
        evaluated_raw: list[
            tuple[
                str,
                object,
                dict[str, tuple[str, ...]] | None,
                dict[str, float],
                tuple[str, ...],
                float,
                float,
                float,
                float,
            ]
        ] = []

        for name, part_obj, req_feats in self._candidate_specs(state):
            if any(
                not catalog.has_feature(feat)
                and all(_feature_value(c, feat) is None for c in items_list)
                for feat in req_feats
            ):
                continue
            rem_fee = fsum(catalog.feature_fee(feat) for feat in dict.fromkeys(req_feats))
            if rem_fee > 0.0:
                if self.feature_access == "free_only":
                    continue
                if not rem_all or rem_fee + min_act_cost > state.available + 1e-12:
                    continue
                # Evaluate strictly on already sample-materialized items (never reading unsampled items)
                sample_items = [
                    state.candidates[cid]
                    for cid in paid_probs
                    if all(
                        _feature_value(state.candidates[cid], feat) is not None
                        for feat in req_feats
                    )
                ]
                if len(sample_items) < 2:
                    continue
                sample_fmap = {c.candidate_id: dict(c.features) for c in sample_items}
                try:
                    raw_sample_parts = part_obj.partition(sample_items, sample_fmap, catalog)
                except (KeyError, ValueError):
                    continue
                sample_parts = {str(b): tuple(ids) for b, ids in raw_sample_parts.items() if ids}
                if not sample_parts:
                    continue
                post_b: dict[str, float] = {}
                bucket_rows: list[tuple[float, float, float, float, float]] = []
                n_vis = float(len(sample_items))
                paid_has_groups = (
                    self.allow_group_pruning
                    and (
                        has_unlocked_groups
                        or (
                            hasattr(catalog, "has_gated_groups_for")
                            and catalog.has_gated_groups_for(req_feats)
                        )
                    )
                    # Do not credit speculative group pruning to unlock a paid feature when
                    # the table is already dense (`p_bar > 0.20`) and budget covers full scan.
                    and not (p_bar > 0.20 and state.available >= float(len(rem_all)) * c0_mean)
                )
                paid_gamma = (
                    _estimate_sample_paid_gamma([c.candidate_id for c in sample_items])
                    if paid_has_groups
                    else gamma_k
                )
                for b_name, s_ids in sample_parts.items():
                    j_b = [paid_probs[cid] for cid in s_ids if cid in paid_probs]
                    p_b = _clip_prob(
                        (self.prior_strength * p_bar + fsum(j_b))
                        / (self.prior_strength + len(j_b)),
                        1e-6,
                    )
                    post_b[b_name] = p_b
                    n_rem_est = (len(s_ids) / n_vis) * float(len(rem_all))
                    if n_rem_est <= 1e-12:
                        continue
                    rel_c = (
                        self._rel_group_cost(p_b, paid_gamma, alpha_0)
                        if paid_has_groups
                        else 1.0
                    )
                    eff_unit_cost = c0_mean * rel_c
                    eff_unit_util = p_b * a_pos
                    bucket_rows.append(
                        (
                            eff_unit_util / max(eff_unit_cost, 1e-12),
                            n_rem_est,
                            p_b,
                            eff_unit_cost,
                            eff_unit_util,
                        )
                    )
                cached_parts = None
            else:
                try:
                    raw_parts = part_obj.partition(items_list, fmap, catalog)
                except (KeyError, ValueError):
                    continue
                cached_parts = {str(b): tuple(ids) for b, ids in raw_parts.items() if ids}
                if not cached_parts:
                    continue
                post_b = {}
                bucket_rows = []
                for b_name, ids in cached_parts.items():
                    j_b = [paid_probs[cid] for cid in ids if cid in paid_probs]
                    p_b = _clip_prob(
                        (self.prior_strength * p_bar + fsum(j_b))
                        / (self.prior_strength + len(j_b)),
                        1e-6,
                    )
                    post_b[b_name] = p_b
                    rem_b = [cid for cid in ids if cid in c0_map]
                    if not rem_b:
                        continue
                    c_b = fsum(c0_map[cid] for cid in rem_b) / len(rem_b)
                    rel_c = _free_bucket_rel_group_cost(ids, p_b, c_b)
                    eff_unit_cost = c_b * rel_c
                    eff_unit_util = p_b * a_pos
                    bucket_rows.append(
                        (
                            eff_unit_util / max(eff_unit_cost, 1e-12),
                            float(len(rem_b)),
                            p_b,
                            eff_unit_cost,
                            eff_unit_util,
                        )
                    )

            sorted_rows = sorted(bucket_rows, reverse=True)
            if not rem_all or k_rem == 0:
                full_exec_cost = 0.0
                bud_cost = 0.0
                bud_util = 0.0
            else:
                if k_rem is None:
                    full_exec_cost = fsum(n_r * uc for _, n_r, _, uc, _ in sorted_rows)
                else:
                    need = float(k_rem)
                    full_acc = 0.0
                    for _, n_r, p_b, uc, _ in sorted_rows:
                        if need <= 1e-12:
                            break
                        avail_pos = n_r * p_b
                        take_items = n_r if avail_pos <= need + 1e-12 else need / max(p_b, 1e-12)
                        full_acc += take_items * uc
                        need -= take_items * p_b
                    full_exec_cost = full_acc

                b_left = max(0.0, state.available - rem_fee)
                pos_left = float("inf") if k_rem is None else float(k_rem)
                bud_cost = 0.0
                bud_util = 0.0
                for _, n_r, p_b, uc, uu in sorted_rows:
                    if b_left <= 1e-12 or pos_left <= 1e-12:
                        break
                    max_by_b = b_left / max(uc, 1e-12)
                    max_by_q = (
                        n_r
                        if (k_rem is None or n_r * p_b <= pos_left + 1e-12)
                        else pos_left / max(p_b, 1e-12)
                    )
                    take = min(n_r, max_by_b, max_by_q)
                    bud_cost += take * uc
                    bud_util += take * uu
                    b_left -= take * uc
                    if k_rem is not None:
                        pos_left -= take * p_b

            evaluated_raw.append(
                (
                    name,
                    part_obj,
                    cached_parts,
                    post_b,
                    req_feats,
                    full_exec_cost,
                    bud_cost,
                    bud_util,
                    rem_fee,
                )
            )

        single_parts = {"all": tuple(c.candidate_id for c in items_list)}
        single_post = {"all": p_bar}
        single_entry = next((row for row in evaluated_raw if row[0] == "single"), None)
        baseline_full_cost = (
            single_entry[5] if single_entry is not None else float(len(rem_all)) * c0_mean
        )
        baseline_bud_cost = (
            single_entry[6]
            if single_entry is not None
            else min(state.available, baseline_full_cost)
        )
        baseline_bud_util = (
            single_entry[7]
            if single_entry is not None
            else (baseline_bud_cost / max(c0_mean, 1e-12) * p_bar * a_pos if c0_mean > 0 else 0.0)
        )
        lam_base = (
            baseline_bud_util / max(baseline_bud_cost, 1e-9)
            if baseline_bud_cost > 1e-12 and baseline_bud_util > 1e-12
            else 1.0
        )

        chosen_name = "single"
        chosen_part_obj: object = _SingleFallbackPartitioner()
        chosen_parts: dict[str, tuple[str, ...]] | None = single_parts
        chosen_post = single_post
        chosen_feats: tuple[str, ...] = ()
        chosen_exec_cost = (
            baseline_bud_cost
            if self.selection_objective == "budgeted_utility"
            else baseline_full_cost
        )
        chosen_util = baseline_bud_util
        chosen_fee = 0.0
        best_score = 0.0

        summary_rows: list[tuple[str, float, float, float]] = []
        for (
            name,
            part_obj,
            cached_parts,
            post_b,
            req_feats,
            full_exec_cost,
            bud_cost,
            bud_util,
            rem_fee,
        ) in evaluated_raw:
            if self.selection_objective == "cost_saving":
                net_score = baseline_full_cost - (full_exec_cost + rem_fee)
                rep_cost = full_exec_cost
            else:
                delta_u = bud_util - baseline_bud_util
                delta_c = baseline_bud_cost - (bud_cost + rem_fee)
                net_score = (delta_u / lam_base) + delta_c
                rep_cost = bud_cost
            summary_rows.append((name, rep_cost, rem_fee, net_score))
            threshold = 0.0 if name == "single" else max(0.0, float(self.min_net_gain))
            if net_score > best_score + 1e-12 and net_score >= threshold - 1e-12:
                best_score = net_score
                chosen_name = name
                chosen_part_obj = part_obj
                chosen_parts = cached_parts
                chosen_post = post_b
                chosen_feats = req_feats
                chosen_exec_cost = rep_cost
                chosen_util = bud_util
                chosen_fee = rem_fee

        commit_fn = state.memory.get("_commit_paid_feature")
        queued_now: list[tuple[str, float]] = []
        for feat in dict.fromkeys(chosen_feats):
            f_cost = catalog.feature_fee(feat)
            if f_cost > 0.0:
                if callable(commit_fn):
                    commit_fn(feat)
                else:
                    state.queue_auxiliary_charge(f"feature:{feat}", f_cost)
                    catalog.mark_materialized(feat, f_cost)
                    state.available = max(0.0, state.available - f_cost)
                queued_now.append((feat, f_cost))
            else:
                catalog.mark_materialized(feat)

        if chosen_parts is None:
            # Materialization just revealed the full feature column; partition full domain now.
            full_items = list(state.candidates.values())
            full_fmap = {cid: dict(c.features) for cid, c in state.candidates.items()}
            raw_full = chosen_part_obj.partition(full_items, full_fmap, catalog)
            chosen_parts = {str(b): tuple(ids) for b, ids in raw_full.items() if ids}
            chosen_post = {}
            for b_name, ids in chosen_parts.items():
                j_b = [paid_probs[cid] for cid in ids if cid in paid_probs]
                chosen_post[b_name] = _clip_prob(
                    (self.prior_strength * p_bar + fsum(j_b)) / (self.prior_strength + len(j_b)),
                    1e-6,
                )

        if self.order_within_buckets and paid_probs:
            chosen_parts = self._apply_directional_order(chosen_parts, chosen_feats, paid_probs, state)

        state.repartition(chosen_parts)
        state.memory["partition_posteriors"] = dict(chosen_post)
        state.memory["probe_sample_ids"] = frozenset(info["sample_ids"])

        if hasattr(self.inner, "prepare"):
            self.inner.prepare(state, catalog, contract)

        sample_feat_spent = float(info.get("sample_feature_spent", 0.0))
        baseline_rep_cost = (
            baseline_bud_cost
            if self.selection_objective == "budgeted_utility"
            else baseline_full_cost
        )
        record = PartitionSelectionRecord(
            probe_tier=tier,
            sample_ids=info["sample_ids"],
            observed_count=n_obs,
            global_posterior_rate=p_bar,
            chosen_name=chosen_name,
            feature_fee=chosen_fee + (sample_feat_spent if chosen_name != "single" else 0.0),
            expected_baseline_cost=baseline_rep_cost,
            expected_chosen_exec_cost=chosen_exec_cost,
            expected_net_saving=best_score if chosen_name != "single" else 0.0,
            candidates_evaluated=tuple(summary_rows),
            bucket_posteriors=tuple(
                (b_name, len(chosen_parts[b_name]), chosen_post[b_name]) for b_name in chosen_parts
            ),
            selection_objective=self.selection_objective,
            feature_access=self.feature_access,
            sample_feature_fee=sample_feat_spent,
            expected_baseline_utility=baseline_bud_util,
            expected_chosen_utility=chosen_util,
        )
        state.memory["partition_selection"] = record
        info["queued_features"] = tuple(queued_now)
        info["fallback_single"] = (single_parts, single_post, baseline_rep_cost)

    def _apply_directional_order(
        self,
        parts: dict[str, tuple[str, ...]],
        chosen_feats: tuple[str, ...],
        paid_probs: dict[str, float],
        state,
    ) -> dict[str, tuple[str, ...]]:
        """Order candidates within each bucket along probe-inferred feature correlation direction."""
        cand_feats: list[str] = [f for f in chosen_feats if f]
        if not cand_feats:
            # Even when `single` is kept, pick the strongest visible free lexical ranking feature
            for free_f in ("bm25", "keyword_overlap"):
                if any(_feature_value(c, free_f) is not None for c in state.candidates.values()):
                    cand_feats.append(free_f)
        best_feat = None
        best_abs_corr = 0.0
        best_sign = 1.0
        for feat in cand_feats:
            pairs = [
                (_feature_value(state.candidates[cid], feat), prob)
                for cid, prob in paid_probs.items()
            ]
            valid = [(fv, pr) for fv, pr in pairs if fv is not None]
            if len(valid) < 8:
                if chosen_feats and feat == chosen_feats[0]:
                    best_feat = feat
                    best_sign = 1.0
                continue
            xs = np.asarray([fv for fv, _ in valid], dtype=np.float64)
            ys = np.asarray([pr for _, pr in valid], dtype=np.float64)
            sx = float(np.std(xs))
            sy = float(np.std(ys))
            y_span = float(np.max(ys) - np.min(ys))
            if sx <= 1e-12 or sy <= 1e-12:
                if chosen_feats and feat == chosen_feats[0]:
                    best_feat = feat
                    best_sign = 1.0
                continue
            corr = float(np.mean((xs - np.mean(xs)) * (ys - np.mean(ys))) / (sx * sy))
            # Only reverse default descending similarity order on strong negative evidence
            is_reversed = len(valid) >= 16 and y_span >= 0.15 and corr <= -0.20
            if chosen_feats and feat == chosen_feats[0]:
                best_feat = feat
                best_sign = -1.0 if is_reversed else 1.0
                break
            if abs(corr) > best_abs_corr and abs(corr) >= 0.20:
                best_abs_corr = abs(corr)
                best_feat = feat
                best_sign = -1.0 if is_reversed else 1.0

        if best_feat is None:
            return parts
        state.memory["within_bucket_order"] = (best_feat, best_sign)
        ordered: dict[str, tuple[str, ...]] = {}
        for b_name, ids in parts.items():
            ordered[b_name] = tuple(
                cid
                for _k, _idx, cid in sorted(
                    (
                        (
                            -best_sign * (_feature_value(state.candidates[cid], best_feat) or 0.0),
                            idx,
                            cid,
                        )
                        for idx, cid in enumerate(ids)
                    )
                )
            )
        return ordered

    def prepare(self, state, catalog, contract) -> None:
        self._init_plan(state, catalog, contract)
        if hasattr(self.inner, "prepare"):
            self.inner.prepare(state, catalog, contract)

    def after_wave(self, state, catalog, contract) -> None:
        info = self._init_plan(state, catalog, contract)
        if info["selected"] and hasattr(self.inner, "after_wave"):
            self.inner.after_wave(state, catalog, contract)

    def propose_wave(self, state, catalog, contract) -> Proposal:
        info = self._init_plan(state, catalog, contract)
        tier = info["tier"]
        if not info["selected"]:
            if (
                self.stop_when_quota_met
                and contract.limit is not None
                and self._confirmed_qualifying(state, contract) >= contract.limit
            ):
                self._select_partition(info, state, catalog, contract)
                return Proposal(reason="quota met")

            feas = getattr(state, "feasibility", None) or ActionFeasibility()
            left = state.available
            probe_todo = []
            for cid in info["sample_ids"]:
                if state.decisions[cid].source != "prior":
                    continue
                act = catalog.point[tier, cid]
                if act.key in state.requested:
                    continue
                est = catalog.estimate(act)
                if est > left + 1e-12 or not feas.check(act, state, catalog, contract).feasible:
                    break
                probe_todo.append(act)
                left -= est
            if probe_todo:
                probe_prop = batch(state, contract, probe_todo, f"partition probe:{tier}")
                if self.feature_access == "sample_then_full" and probe_prop.actions:
                    disp_cids = tuple(a.members[0] for a in probe_prop.actions)
                    probe_act_cost = fsum(catalog.estimate(a) for a in probe_prop.actions)
                    rem_after_probe = state.available - probe_act_cost
                    sample_cap = self.max_sample_feature_fraction * state.available
                    paid_feats = []
                    for _nm, _po, rfs in self._candidate_specs(state):
                        for f in rfs:
                            if (
                                f not in paid_feats
                                and catalog.has_feature(f)
                                and catalog.feature_fee(f) > 0.0
                            ):
                                paid_feats.append(f)
                    for f in paid_feats:
                        unrevealed_cids = tuple(
                            cid
                            for cid in disp_cids
                            if cid not in catalog.sampled_features.get(f, set())
                        )
                        if not unrevealed_cids:
                            continue
                        s_fee = catalog.sample_feature_fee(f, unrevealed_cids, state.candidates)
                        if (
                            0.0 <= s_fee <= rem_after_probe + 1e-12
                            and info["sample_feature_spent"] + s_fee <= sample_cap + 1e-12
                            and catalog.feature_fee(f)
                            <= self.max_paid_feature_budget_share * state.available + 1e-12
                            and catalog.feature_fee(f) <= state.available - probe_act_cost + 1e-12
                            and (s_fee > 0.0 or catalog.feature_state(f) == "sample_materialized")
                        ):
                            state.queue_feature_sample(f, unrevealed_cids, s_fee)
                            rem_after_probe -= s_fee
                            info["sample_feature_spent"] += s_fee
                return probe_prop

            self._select_partition(info, state, catalog, contract)

        return self.inner.propose_wave(state, catalog, contract)


__all__ = [
    "CalibrationRecord",
    "CrossPartitionPolicy",
    "IPWPlattEstimator",
    "OnlineCalibrationPolicy",
    "OnlinePartitionSelector",
    "PartitionRateEstimate",
    "PartitionSelectionRecord",
    "PropagationMode",
    "SamplingScheme",
    "apply_platt",
    "estimate_partition_rates",
    "fit_ipw_platt",
    "sample_calibration_probe",
]
