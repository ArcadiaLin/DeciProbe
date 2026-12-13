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
            "fitted": len(sample_ids) == 0,
            "coeff": None,
            "swept": True,
        }
        state.memory[mem_key] = info
        return info

    def prepare(self, state, catalog, contract) -> None:
        self._init_plan(state, catalog, contract)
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
                        catalog.calibration[(self.target_kind, self.target_tier, act.bucket)] = (
                            fitted_coeff
                        )

        if not evidence_keys:
            return status == "fitted"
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

    part_names = list(state.partitions.keys())
    n_parts = len(part_names)
    raw_coords: list[float | None] = []
    priors: list[float] = []
    counts: list[int] = []
    masses: list[float] = []
    totals: list[int] = []

    for idx, b_name in enumerate(part_names):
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
            fv for cid in ids if (fv := _feature_value(state.candidates[cid], feature)) is not None
        ]
        raw_coords.append((fsum(f_vals) / len(f_vals)) if f_vals else None)

        n_b = 0
        s_b = 0.0
        for cid in ids:
            d = state.decisions[cid]
            if (
                d.source in ("S0", "S4", "rule", "S1:closed", "S2:closed")
                and d.probability is not None
            ):
                n_b += 1
                s_b += float(d.probability)
        counts.append(n_b)
        masses.append(s_b)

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
        logits = np.array([_logit(pi0, 1e-4) for pi0 in priors])
        design = np.ones((n_parts, 2 if mode == "linear_logit" else 1))
        if mode == "linear_logit":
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

    return {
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
        if any(
            (self.tier, x) not in catalog.point
            for x, d in state.decisions.items()
            if d.source == "prior"
        ):
            return Proposal(reason="no coverage")

        if self._quota_satisfied(state, contract):
            return Proposal(reason="quota met")

        unjudged_by_part = {
            b_name: [
                cid
                for cid in self._ordered_partition_items(state, b_name)
                if state.decisions[cid].source == "prior"
                and catalog.point[self.tier, cid].key not in state.requested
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
                    1 for cid in state.partitions[b_name] if state.decisions[cid].source != "prior"
                )
                need = self.initial_probe_per_partition - observed_in_b
                if need > 0:
                    for cid in unjudged_by_part[b_name][:need]:
                        act = catalog.point[self.tier, cid]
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
        for idx, b_name in enumerate(state.partitions):
            rem = unjudged_by_part[b_name]
            if not rem:
                continue
            est = rates[b_name]
            eff_rate = min(
                1.0,
                est.posterior_rate + self.ucb_weight / sqrt(1.0 + est.observed),
            )
            affordable_acts = [
                catalog.point[self.tier, cid]
                for cid in rem
                if feas.check(catalog.point[self.tier, cid], state, catalog, contract).feasible
            ]
            if not affordable_acts:
                continue
            avg_cost = fsum(catalog.estimate(a) for a in affordable_acts) / len(affordable_acts)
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


_DEFAULT_S1_EMPTY_OPEN: dict[str, float] = {
    "tdec_0p8b": 0.4485,
    "tdec_2b": 0.4013,
    "tdec_4b": 0.3516,
    "tdec_9b": 0.3424,
}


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
    """Auditable record of Wave-1 S0-as-sampling online partition selection (§3.1, §3.3)."""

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


@dataclass(frozen=True)
class OnlinePartitionSelector:
    """Zero-waste Wave-1 S0-as-sampling online partition selector with feature fee accounting.

    Executes pointwise S0 on a uniform sample of candidates (which directly resolves those
    candidates without wasted calls), evaluates candidate partitioners by expected remaining
    execution cost + feature materialization fee, rebinds ControllerState partitions online,
    and delegates subsequent waves to `inner`.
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
    stop_when_quota_met: bool = True
    seed: int = 20261212

    def __post_init__(self):
        if self.sample_size < 0:
            raise ValueError("sample_size must be non-negative")
        if not (0.0 < self.default_prior < 1.0) or self.prior_strength <= 0.0:
            raise ValueError("invalid prior settings")
        if self.group_k < 2 or not (0.0 <= self.group_overhead <= 2.0):
            raise ValueError("invalid group pricing settings")
        if self.empty_open_rate is not None and not (0.0 <= self.empty_open_rate <= 1.0):
            raise ValueError("empty_open_rate must lie in [0, 1]")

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
        info = {
            "tier": tier,
            "sample_ids": tuple(ranked[:m_eff]),
            "selected": False,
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

        has_groups = any(t == tier and kind in ("S1", "S2") for t, kind, _ in catalog.groups)
        alpha_0 = (
            float(self.empty_open_rate)
            if self.empty_open_rate is not None
            else _DEFAULT_S1_EMPTY_OPEN.get(tier, 0.35)
        )
        gamma_k = self.group_overhead
        grp_specs = catalog.groups.get((tier, "S1", self.group_k), ())
        if grp_specs and c0_mean > 1e-12:
            per_item_grp = fsum(catalog.estimate(g) / max(len(g.members), 1) for g in grp_specs) / len(
                grp_specs
            )
            gamma_k = per_item_grp / c0_mean

        k_rem = None
        if contract.limit is not None:
            k_rem = max(0, int(contract.limit) - self._confirmed_qualifying(state, contract))

        items_list = list(state.candidates.values())
        fmap = {cid: dict(c.features) for cid, c in state.candidates.items()}
        evaluated_raw: list[
            tuple[str, dict[str, tuple[str, ...]], dict[str, float], tuple[str, ...], float, float]
        ] = []

        for name, part_obj, req_feats in self._candidate_specs(state):
            if any(
                all(_feature_value(c, feat) is None for c in items_list) for feat in req_feats
            ):
                continue
            fee = fsum(catalog.feature_fee(feat) for feat in dict.fromkeys(req_feats))
            if fee > 0.0 and (not rem_all or fee + min_act_cost > state.available + 1e-12):
                continue
            try:
                raw_parts = part_obj.partition(items_list, fmap, catalog)
            except (KeyError, ValueError):
                continue
            parts = {str(b): tuple(ids) for b, ids in raw_parts.items() if ids}
            if not parts:
                continue

            post_b: dict[str, float] = {}
            bucket_rows: list[tuple[float, int, float, float]] = []
            for b_name, ids in parts.items():
                j_b = [paid_probs[cid] for cid in ids if cid in paid_probs]
                p_b = _clip_prob(
                    (self.prior_strength * p_bar + fsum(j_b)) / (self.prior_strength + len(j_b)),
                    1e-6,
                )
                post_b[b_name] = p_b
                rem_b = [cid for cid in ids if cid in c0_map]
                if not rem_b:
                    continue
                c_b = fsum(c0_map[cid] for cid in rem_b) / len(rem_b)
                rel_c = self._rel_group_cost(p_b, gamma_k, alpha_0) if has_groups else 1.0
                eff_unit_cost = c_b * rel_c
                yield_per_cost = p_b / max(eff_unit_cost, 1e-12)
                bucket_rows.append((yield_per_cost, len(rem_b), p_b, eff_unit_cost))

            if not rem_all or k_rem == 0:
                exec_cost = 0.0
            elif k_rem is None:
                exec_cost = fsum(n_rem * unit_c for _, n_rem, _, unit_c in bucket_rows)
            else:
                need = float(k_rem)
                cost_acc = 0.0
                for _, n_rem, p_b, unit_c in sorted(bucket_rows, reverse=True):
                    if need <= 1e-12:
                        break
                    avail_pos = n_rem * p_b
                    take_items = float(n_rem) if avail_pos <= need + 1e-12 else need / max(p_b, 1e-12)
                    cost_acc += take_items * unit_c
                    need -= take_items * p_b
                exec_cost = cost_acc

            evaluated_raw.append((name, parts, post_b, req_feats, exec_cost, fee))

        single_parts = {"all": tuple(c.candidate_id for c in items_list)}
        single_post = {"all": p_bar}
        baseline_cost = next(
            (ec for nm, _, _, _, ec, _ in evaluated_raw if nm == "single"),
            float(len(rem_all)) * c0_mean,
        )

        chosen_name = "single"
        chosen_parts = single_parts
        chosen_post = single_post
        chosen_feats: tuple[str, ...] = ()
        chosen_exec_cost = baseline_cost
        chosen_fee = 0.0
        best_saving = 0.0

        summary_rows: list[tuple[str, float, float, float]] = []
        for name, parts, post_b, req_feats, exec_cost, fee in evaluated_raw:
            net_saving = baseline_cost - (exec_cost + fee)
            summary_rows.append((name, exec_cost, fee, net_saving))
            threshold = 0.0 if name == "single" else max(0.0, float(self.min_net_gain))
            if net_saving > best_saving + 1e-12 and net_saving >= threshold - 1e-12:
                best_saving = net_saving
                chosen_name = name
                chosen_parts = parts
                chosen_post = post_b
                chosen_feats = req_feats
                chosen_exec_cost = exec_cost
                chosen_fee = fee

        state.repartition(chosen_parts)
        state.memory["partition_posteriors"] = dict(chosen_post)
        queued_now: list[tuple[str, float]] = []
        for feat in dict.fromkeys(chosen_feats):
            f_cost = catalog.feature_fee(feat)
            if f_cost > 0.0:
                state.queue_auxiliary_charge(f"feature:{feat}", f_cost)
                queued_now.append((feat, f_cost))
            else:
                catalog.mark_materialized(feat)
        if chosen_fee > 0.0:
            state.available = max(0.0, state.available - chosen_fee)

        if hasattr(self.inner, "prepare"):
            self.inner.prepare(state, catalog, contract)

        record = PartitionSelectionRecord(
            probe_tier=tier,
            sample_ids=info["sample_ids"],
            observed_count=n_obs,
            global_posterior_rate=p_bar,
            chosen_name=chosen_name,
            feature_fee=chosen_fee,
            expected_baseline_cost=baseline_cost,
            expected_chosen_exec_cost=chosen_exec_cost,
            expected_net_saving=best_saving if chosen_name != "single" else 0.0,
            candidates_evaluated=tuple(summary_rows),
            bucket_posteriors=tuple(
                (b_name, len(chosen_parts[b_name]), chosen_post[b_name]) for b_name in chosen_parts
            ),
        )
        state.memory["partition_selection"] = record
        info["queued_features"] = tuple(queued_now)
        info["fallback_single"] = (single_parts, single_post, baseline_cost)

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
        just_selected = False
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
                return batch(state, contract, probe_todo, f"partition probe:{tier}")

            self._select_partition(info, state, catalog, contract)
            just_selected = True

        prop = self.inner.propose_wave(state, catalog, contract)
        if just_selected and not prop.actions and info.get("queued_features"):
            # Do not pay a feature materialization fee if no post-selection action can run.
            queued_keys = {f"feature:{feat}" for feat, _ in info["queued_features"]}
            refund = fsum(cost for key, cost in state.queued_auxiliary if key in queued_keys)
            state.queued_auxiliary = [
                (k, c) for k, c in state.queued_auxiliary if k not in queued_keys
            ]
            state.available += refund
            single_parts, single_post, baseline_cost = info["fallback_single"]
            state.repartition(single_parts)
            state.memory["partition_posteriors"] = dict(single_post)
            prev_rec: PartitionSelectionRecord = state.memory["partition_selection"]
            state.memory["partition_selection"] = PartitionSelectionRecord(
                probe_tier=prev_rec.probe_tier,
                sample_ids=prev_rec.sample_ids,
                observed_count=prev_rec.observed_count,
                global_posterior_rate=prev_rec.global_posterior_rate,
                chosen_name="single",
                feature_fee=0.0,
                expected_baseline_cost=baseline_cost,
                expected_chosen_exec_cost=baseline_cost,
                expected_net_saving=0.0,
                candidates_evaluated=prev_rec.candidates_evaluated,
                bucket_posteriors=(("all", len(single_parts["all"]), single_post["all"]),),
            )
        return prop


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
