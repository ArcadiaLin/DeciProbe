"""vNext Layer 3 S0 multi-tier Pareto/shadow-price scheduler and boundary-refined escalation.

Implements `docs/experiments/main3/vnext-optimization-plan.md` (§3.1, §3.3, Stage A1):
1. Boundary-anchored paired escalation binning (`fit_boundary_escalation_profile`) that never
   mixes pre-admission (`p_low < tau_0`) and post-admission (`p_low >= tau_0`) populations in a
   single coarse quantile bin on sparse tasks, with Empirical Bayes zero-delta shrinkage.
2. Separation of uniform random probe observations (`probe_sample_ids`) from directional
   priority-scanned prefixes when estimating bucket frontier & tail prevalence.
3. Per-bucket Pareto-frontier tier selection (`Direct high_tier` vs `low_tier + selective upgrade`
   continuation) governed by the endogenous remaining-budget shadow price `lambda_t`, plus a
   bounded high-tier UCB exploration check before declaring `no positive gain` termination.
"""

from __future__ import annotations

import hashlib
import heapq
from bisect import bisect_left, insort
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import ceil, fsum, isfinite, log, prod, sqrt

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from typing import Any

from ..contracts import ActionSpec, Decision, Plan, Proposal
from .calibration import FrozenPlatt
from .gates import ExistenceGate, SelectiveVerifyGate
from .valuation import EscalationBin, PairedEscalationVOI, _replacement_gain, _wave_topk_cache
from .voi import (
    COLD_START_GROUP_RISK_STATS,
    ActionFeasibility,
    GroupRiskStats,
    _coerce_group_stats_key,
    _coerce_group_stats_val,
)


def _merge_small_chunks(
    chunks: list[list[tuple[float, float, float]]], min_size: int
) -> list[list[tuple[float, float, float]]]:
    out = [list(c) for c in chunks if c]
    if len(out) <= 1:
        return out
    i = 0
    while i < len(out) and len(out) > 1:
        if len(out[i]) < min_size:
            if i == 0:
                out[1] = out[0] + out[1]
                out.pop(0)
            elif i == len(out) - 1:
                out[i - 1].extend(out[i])
                out.pop(i)
                i -= 1
            else:
                # Merge with smaller neighbor on the same side of the admission boundary
                if len(out[i - 1]) <= len(out[i + 1]):
                    out[i - 1].extend(out[i])
                    out.pop(i)
                    i -= 1
                else:
                    out[i + 1] = out[i] + out[i + 1]
                    out.pop(i)
        else:
            i += 1
    return out


def fit_boundary_escalation_profile(
    records: Iterable[tuple[float, float, float]],
    *,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
    min_bin_samples: int = 16,
    prior_pseudocount: float = 6.0,
) -> tuple[EscalationBin, ...]:
    """Fit admission-boundary-anchored paired `(p_low, p_high, y_cal)` escalation profiles.

    Unlike global equal-count quantile binning (which collapses `[0.02, 1.0]` into one bin on 2%
    sparse tasks), bins are anchored proportionally on `[0, tau_0)` and `[tau_0, 1]` without
    crossing `tau_0 = F / (A + F)`, and smoothed with `prior_pseudocount` neutral pseudo-samples.
    """
    if min_bin_samples < 1 or prior_pseudocount < 0 or not isfinite(prior_pseudocount):
        raise ValueError("invalid boundary escalation binning parameters")
    cleaned = sorted(
        (
            (float(pl), float(ph), float(tg))
            for pl, ph, tg in records
            if isfinite(pl) and isfinite(ph) and isfinite(tg)
        ),
        key=lambda row: row[0],
    )
    if not cleaned:
        raise ValueError("cannot fit paired escalation profile from empty records")
    for pl, ph, tg in cleaned:
        if not (0.0 <= pl <= 1.0 and 0.0 <= ph <= 1.0 and 0.0 <= tg <= 1.0):
            raise ValueError("paired escalation records must lie in [0, 1]")

    a_pos = float(weights[0] + weights[2])
    f_neg = float(weights[1])
    denom = a_pos + f_neg
    tau0 = (f_neg / denom) if denom > 0.0 else 0.5
    tau0 = max(0.02, min(0.98, tau0))

    below_edges = [tau0 * r for r in (0.0, 0.06, 0.15, 0.30, 0.55, 0.78, 1.0)]
    above_edges = [tau0 + (1.0 - tau0) * r for r in (0.0, 0.15, 0.35, 0.65, 1.000001)]

    below_raw: list[list[tuple[float, float, float]]] = [[] for _ in range(len(below_edges) - 1)]
    above_raw: list[list[tuple[float, float, float]]] = [[] for _ in range(len(above_edges) - 1)]

    for row in cleaned:
        pl = row[0]
        if pl < tau0 - 1e-15:
            placed = False
            for idx in range(len(below_edges) - 1):
                if below_edges[idx] <= pl < below_edges[idx + 1] or idx == len(below_edges) - 2:
                    below_raw[idx].append(row)
                    placed = True
                    break
            if not placed:
                below_raw[-1].append(row)
        else:
            placed = False
            for idx in range(len(above_edges) - 1):
                if above_edges[idx] <= pl < above_edges[idx + 1] or idx == len(above_edges) - 2:
                    above_raw[idx].append(row)
                    placed = True
                    break
            if not placed:
                above_raw[-1].append(row)

    merged_below = _merge_small_chunks(below_raw, min_bin_samples)
    merged_above = _merge_small_chunks(above_raw, min_bin_samples)
    chunks = merged_below + merged_above
    if not chunks:
        chunks = [cleaned]

    k_pseudo = int(round(prior_pseudocount))
    out: list[EscalationBin] = []
    n_below = len(merged_below)
    for idx, chunk in enumerate(chunks):
        if idx == 0:
            lo = 0.0
        elif idx == n_below and merged_below and merged_above:
            lo = tau0
        else:
            lo = 0.5 * (chunks[idx - 1][-1][0] + chunk[0][0])

        if idx == len(chunks) - 1:
            hi = 1.0
        elif idx == n_below - 1 and merged_below and merged_above:
            hi = tau0
        else:
            hi = 0.5 * (chunk[-1][0] + chunks[idx + 1][0][0])

        lo = max(0.0, min(1.0, lo))
        hi = max(lo, min(1.0, hi))

        # Empirical Bayes zero-delta shrinkage via neutral identity samples `(p_med, p_med, p_med)`
        p_med = chunk[len(chunk) // 2][0]
        aug_samples = list(chunk)
        if k_pseudo > 0 and len(chunk) < 128:
            aug_samples.extend([(p_med, p_med, p_med)] * k_pseudo)

        fn_tp = fp_tn = tp_fn = tn_fp = 0.0
        for pl, ph, tg in aug_samples:
            d_l = (pl * a_pos - (1.0 - pl) * f_neg) >= -1e-15
            d_h = (ph * a_pos - (1.0 - ph) * f_neg) >= -1e-15
            if not d_l and d_h:
                fn_tp += tg
                tn_fp += 1.0 - tg
            elif d_l and not d_h:
                fp_tn += 1.0 - tg
                tp_fn += tg
        m = float(len(aug_samples))
        out.append(
            EscalationBin(
                low=lo,
                high=hi,
                p_fn_to_tp=fn_tp / m,
                p_fp_to_tn=fp_tn / m,
                p_tp_to_fn=tp_fn / m,
                p_tn_to_fp=tn_fp / m,
                samples=tuple(aug_samples),
            )
        )
    return tuple(out)


def _pareto_upper_hull(
    points: list[tuple[str, float, float, float, float]]
) -> list[tuple[str, float, float, float, float]]:
    """Origin-anchored upper-left concave Pareto hull over `(tier, plan_cost, plan_gain, direct_cost, direct_gain)`."""
    valid = [pt for pt in points if pt[2] > 1e-15 and pt[1] > 1e-12]
    if not valid:
        return []
    valid.sort(key=lambda pt: (pt[1], -pt[2]))
    hull: list[tuple[str, float, float, float, float]] = []
    for pt in valid:
        if hull and abs(pt[1] - hull[-1][1]) <= 1e-12:
            if pt[2] > hull[-1][2] + 1e-15:
                hull[-1] = pt
            continue
        if hull and pt[2] <= hull[-1][2] + 1e-15:
            continue
        while hull:
            prev_c = hull[-2][1] if len(hull) >= 2 else 0.0
            prev_g = hull[-2][2] if len(hull) >= 2 else 0.0
            cur_c, cur_g = hull[-1][1], hull[-1][2]
            slope_prev = (cur_g - prev_g) / max(cur_c - prev_c, 1e-12)
            slope_new = (pt[2] - cur_g) / max(pt[1] - cur_c, 1e-12)
            if slope_new >= slope_prev - 1e-12:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


def _prevalence_adjusted_bin_delta(
    b_obj: EscalationBin,
    p_low: float,
    pi_bucket: float,
    pi_cal: float,
    contract,
    mu: float,
) -> float:
    """Reweight `EscalationBin` transitions from global `cal` prevalence `pi_cal` to bucket `pi_bucket`."""
    if not b_obj.samples or not (1e-5 < pi_cal < 1.0 - 1e-5):
        return b_obj.expected_delta(p_low, contract, mu)
    r_tp, l_fp, l_fn = contract.weights
    a_pos = float(r_tp + l_fn)
    f_neg = float(l_fp)
    admit_low = (p_low * a_pos - (1.0 - p_low) * f_neg - mu) >= -1e-15
    phs = b_obj._sorted_ph
    m = len(phs)
    denom = a_pos + f_neg
    if denom > 0.0:
        from bisect import bisect_left

        thresh = (f_neg + mu - 1e-15) / denom
        idx = bisect_left(phs, thresh)
        while idx > 0 and (phs[idx - 1] * a_pos - (1.0 - phs[idx - 1]) * f_neg - mu) >= -1e-15:
            idx -= 1
        while idx < m and (phs[idx] * a_pos - (1.0 - phs[idx]) * f_neg - mu) < -1e-15:
            idx += 1
    else:
        idx = 0 if (-f_neg - mu) >= -1e-15 else m

    tot_t = b_obj._pref_t[m]
    tot_f = b_obj._pref_f[m]
    w1 = max(0.05, min(20.0, pi_bucket / pi_cal))
    w0 = max(0.05, min(20.0, (1.0 - pi_bucket) / (1.0 - pi_cal)))
    z_norm = max(1e-9, w1 * tot_t + w0 * tot_f)
    if not admit_low:
        t_hi = w1 * (tot_t - b_obj._pref_t[idx])
        f_hi = w0 * (tot_f - b_obj._pref_f[idx])
        return (t_hi * (a_pos - mu) - f_hi * (f_neg + mu)) / z_norm
    t_lo = w1 * b_obj._pref_t[idx]
    f_lo = w0 * b_obj._pref_f[idx]
    return (f_lo * (f_neg + mu) - t_lo * (a_pos - mu)) / z_norm


class _RemSlice:
    """Lightweight view exposing `bool`, `len`, and `[:k]` prefix without copying full tail."""

    __slots__ = ("_front", "_total")

    def __init__(self, front: list[str], total: int) -> None:
        self._front = front
        self._total = int(total)

    def __bool__(self) -> bool:
        return self._total > 0

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, item):
        return self._front[item]


@dataclass(frozen=True)
class VNextS0Policy:
    """vNext Stage-A1 multi-tier S0 wave policy with Pareto shadow-price scheduling & UCB stop guard."""

    tiers: tuple[str, ...] = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
    signal_rates: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    escalation_valuer: PairedEscalationVOI | None = None
    default_prevalence: float = 0.20
    prior_strength: float = 2.0
    frontier_window: int = 32
    ucb_z: float = 1.645
    ucb_high_tier_quota: int = 32
    enforce_upgrade_break_even: bool = True
    max_actions_per_wave: int = 32
    incremental_index: bool = False
    adaptive_wave_sizes: tuple[int, ...] = ()
    cost_surface: Any = None
    tail_guard_mode: str = "none"
    tail_guard_z: float = 1.645
    tail_guard_min_margin: float = 0.05
    tail_guard_ewma_alpha: float = 0.30

    def __post_init__(self):
        if not self.tiers or len(set(self.tiers)) != len(self.tiers):
            raise ValueError("tiers must be non-empty and unique")
        if not (0.0 < self.default_prevalence < 1.0) or self.prior_strength <= 0.0:
            raise ValueError("invalid prior settings")
        if self.frontier_window < 1 or self.max_actions_per_wave < 1:
            raise ValueError("invalid window or wave cap")
        if self.tail_guard_mode not in ("none", "static_5pct", "static_10pct", "adaptive_drift"):
            raise ValueError(f"invalid tail_guard_mode {self.tail_guard_mode!r}")
        if self.adaptive_wave_sizes:
            norm_ws = tuple(sorted({int(w) for w in self.adaptive_wave_sizes}))
            if any(w < 1 for w in norm_ws):
                raise ValueError("adaptive_wave_sizes must be positive integers")
            object.__setattr__(self, "adaptive_wave_sizes", norm_ws)
        norm_sr: dict[str, tuple[float, float]] = {}
        for t, (tpr, fpr) in self.signal_rates.items():
            tv, fv = float(tpr), float(fpr)
            if not (0.0 <= tv <= 1.0 and 0.0 <= fv <= 1.0):
                raise ValueError("invalid signal rates")
            norm_sr[str(t)] = (tv, fv)
        object.__setattr__(self, "signal_rates", norm_sr)

    def _tier_weights(self) -> tuple[dict[str, float], set[str]]:
        j_map = {
            t: max(0.0, self.signal_rates.get(t, (0.85, 0.15))[0] - self.signal_rates.get(t, (0.85, 0.15))[1])
            for t in self.tiers
        }
        j_max = max(j_map.values(), default=0.5)
        denom = max(j_max, 0.15)
        weights = {t: max(0.15, min(1.0, j_map[t] / denom)) for t in self.tiers}
        # Diagnostic high tiers eligible to verify low-tier zero-gain buckets before early stopping
        high_set = {
            t
            for idx, t in enumerate(self.tiers)
            if idx > 0 and j_map[t] >= max(0.5 * j_max, j_map[self.tiers[0]] + 1e-6)
        }
        if not high_set and len(self.tiers) > 1:
            high_set = {self.tiers[-1]}
        return weights, high_set

    def _single_discovery_gain(self, p: float, tier: str, mu: float, contract) -> float:
        tpr, fpr = self.signal_rates.get(tier, (0.85, 0.15))
        r_tp, l_fp, l_fn = contract.weights
        a_pos = float(r_tp + l_fn)
        f_neg = float(l_fp)
        a_m = a_pos - mu
        f_m = f_neg + mu
        q = 1.0 - p
        b1 = p * tpr * a_m - q * fpr * f_m
        b0 = p * (1.0 - tpr) * a_m - q * (1.0 - fpr) * f_m
        return max(0.0, max(0.0, b1) + max(0.0, b0))

    def _cascade_bonus_cache(self, state, catalog, contract) -> dict[str, tuple[tuple[float, float, str, EscalationBin], ...]]:
        """Precompute per-low-tier calibration bin `(pos_share, neg_share, best_hi_tier, bin)` summaries."""
        if self.escalation_valuer is None:
            return {}
        key = ("_vnext_casc_meta", id(self.escalation_valuer))
        cached = state.memory.get(key)
        if cached is not None:
            return cached
        tier_ranks = {t: i for i, t in enumerate(self.tiers)}
        meta_by_low: dict[str, list[tuple[float, float, str, EscalationBin]]] = {}
        for low_t in self.tiers[:-1]:
            low_r = tier_ranks[low_t]
            hi_candidates = [t for t in self.tiers[low_r + 1 :] if (low_t, t) in self.escalation_valuer._profiles]
            if not hi_candidates:
                continue
            ref_bins = self.escalation_valuer._profiles[low_t, hi_candidates[0]]
            tot_pos = fsum(tg for b in ref_bins for _pl, _ph, tg in b.samples)
            tot_neg = fsum(1.0 - tg for b in ref_bins for _pl, _ph, tg in b.samples)
            if tot_pos <= 1e-9 or tot_neg <= 1e-9:
                continue
            pi_cal = tot_pos / (tot_pos + tot_neg)
            entries = []
            for b_idx, b_ref in enumerate(ref_bins):
                pos_s = fsum(tg for _pl, _ph, tg in b_ref.samples) / tot_pos
                neg_s = fsum(1.0 - tg for _pl, _ph, tg in b_ref.samples) / tot_neg
                for hi_t in hi_candidates:
                    hi_bins = self.escalation_valuer._profiles[low_t, hi_t]
                    if b_idx < len(hi_bins):
                        entries.append((pos_s, neg_s, pi_cal, hi_t, hi_bins[b_idx]))
            meta_by_low[low_t] = entries
        out = {k: tuple(v) for k, v in meta_by_low.items()}
        state.memory[key] = out
        return out

    def _expected_cascade_plan(
        self,
        low_tier: str,
        p_b: float,
        mu: float,
        direct_cost: float,
        direct_gain: float,
        tier_unit_costs: dict[str, float],
        state,
        catalog,
        contract,
    ) -> tuple[float, float]:
        """Expected `(total_cost, total_gain)` of scanning at `low_tier` + selective profitable upgrades."""
        casc_meta = self._cascade_bonus_cache(state, catalog, contract)
        entries = casc_meta.get(low_tier)
        if not entries:
            return direct_cost, direct_gain

        # Group by bin bounds and pick best profitable upgrade target per bin
        by_bin: dict[tuple[float, float], list[tuple[float, float, float, str, EscalationBin]]] = {}
        for pos_s, neg_s, pi_cal, hi_t, b_obj in entries:
            by_bin.setdefault((round(b_obj.low, 6), round(b_obj.high, 6)), []).append(
                (pos_s, neg_s, pi_cal, hi_t, b_obj)
            )

        extra_gain = 0.0
        extra_cost = 0.0
        for group in by_bin.values():
            pos_s, neg_s, pi_cal = group[0][0], group[0][1], group[0][2]
            occ = p_b * pos_s + (1.0 - p_b) * neg_s
            if occ <= 1e-9:
                continue
            p_mid = 0.5 * (group[0][4].low + group[0][4].high)
            best_roi = 0.0
            best_dg = 0.0
            best_dc = 0.0
            for _ps, _ns, _pc, hi_t, b_obj in group:
                c_hi = tier_unit_costs.get(hi_t)
                if c_hi is None or c_hi <= 1e-12:
                    continue
                raw_delta = _prevalence_adjusted_bin_delta(b_obj, p_mid, p_b, pi_cal, contract, mu)
                if raw_delta > 1e-15:
                    roi = raw_delta / c_hi
                    if roi > best_roi:
                        best_roi = roi
                        best_dg = raw_delta
                        best_dc = c_hi
            if best_dg > 1e-15:
                extra_gain += occ * best_dg
                extra_cost += occ * best_dc
        return direct_cost + extra_cost, direct_gain + extra_gain

    def _pair_upgrade_allowance(self, low_tier: str, high_tier: str, state, catalog) -> float:
        base_cache = state.memory.setdefault("_vnext_pair_up_base", {})
        pair = (low_tier, high_tier)
        cache_sig = len(catalog.curves)
        if pair not in base_cache or base_cache[pair][0] != cache_sig:
            domain = [
                cid
                for cid, d in state.decisions.items()
                if d.source != "rule"
                and (low_tier, cid) in catalog.point
                and (high_tier, cid) in catalog.point
            ]
            if not domain:
                base_cache[pair] = (cache_sig, 0.0, frozenset())
            else:
                c_low = fsum(catalog.price(catalog.point[low_tier, cid]) for cid in domain)
                c_high = fsum(catalog.price(catalog.point[high_tier, cid]) for cid in domain)
                base_cache[pair] = (cache_sig, max(0.0, c_high - c_low), frozenset(domain))
        _sig, delta_cap, domain_set = base_cache[pair]
        if not domain_set:
            return 0.0
        spent_up = 0.0
        for key in state.requested:
            act = catalog.actions.get(key)
            if act is None or act.kind != "S0" or act.tier != high_tier:
                continue
            cid = act.members[0]
            if cid in domain_set and catalog.point[low_tier, cid].key in state.requested:
                spent_up += catalog.price(act)
        return max(0.0, delta_cap - spent_up)

    def _pair_upgrade_allowance_incremental(
        self, low_tier: str, high_tier: str, state, catalog
    ) -> float:
        """Exact O(1)-amortized version of `_pair_upgrade_allowance`."""
        base_cache = state.memory.setdefault("_vnext_pair_up_base", {})
        pair = (low_tier, high_tier)
        cache_sig = len(catalog.curves)
        if pair not in base_cache or base_cache[pair][0] != cache_sig:
            domain = [
                cid
                for cid, d in state.decisions.items()
                if d.source != "rule"
                and (low_tier, cid) in catalog.point
                and (high_tier, cid) in catalog.point
            ]
            if not domain:
                base_cache[pair] = (cache_sig, 0.0, frozenset())
            else:
                c_low = fsum(catalog.price(catalog.point[low_tier, cid]) for cid in domain)
                c_high = fsum(catalog.price(catalog.point[high_tier, cid]) for cid in domain)
                base_cache[pair] = (cache_sig, max(0.0, c_high - c_low), frozenset(domain))
        _sig, delta_cap, domain_set = base_cache[pair]
        if not domain_set:
            return 0.0

        # Incrementally maintain `spent_up` per `(low_tier, high_tier)` across requested S0 keys
        inc = state.memory.get("_vnext_inc_pair_spent")
        if inc is None or inc["sig"] != cache_sig:
            inc = {
                "sig": cache_sig,
                "synced_req": set(),
                "req_tiers": {},  # cid -> set of requested S0 tiers
                "spent": {},      # (lo, hi) -> float
            }
            state.memory["_vnext_inc_pair_spent"] = inc

        if len(state.requested) != len(inc["synced_req"]):
            new_keys = state.requested - inc["synced_req"]
            tier_ranks = {t: i for i, t in enumerate(self.tiers)}
            req_tiers = inc["req_tiers"]
            spent_map = inc["spent"]
            for key in new_keys:
                act = catalog.actions.get(key)
                if act is None or act.kind != "S0":
                    continue
                cid = act.members[0]
                t_new = act.tier
                r_new = tier_ranks.get(t_new, -1)
                if r_new < 0:
                    continue
                prev_set = req_tiers.setdefault(cid, set())
                if t_new in prev_set:
                    continue
                c_new = catalog.price(act)
                for t_other in prev_set:
                    r_oth = tier_ranks.get(t_other, -1)
                    if r_oth < 0:
                        continue
                    if r_oth < r_new:
                        # t_other is low, t_new is high
                        b_info = base_cache.get((t_other, t_new))
                        if b_info is not None and cid in b_info[2]:
                            spent_map[t_other, t_new] = spent_map.get((t_other, t_new), 0.0) + c_new
                    elif r_new < r_oth:
                        # t_new is low, t_other is high (was already requested)
                        b_info = base_cache.get((t_new, t_other))
                        if b_info is not None and cid in b_info[2]:
                            c_hi = catalog.price(catalog.point[t_other, cid])
                            spent_map[t_new, t_other] = spent_map.get((t_new, t_other), 0.0) + c_hi
                prev_set.add(t_new)
            inc["synced_req"] = set(state.requested)

        # Ensure pair has been seeded if requested keys existed before base_cache[pair] was populated
        if pair not in inc["spent"]:
            spent_up = 0.0
            req_tiers = inc["req_tiers"]
            for cid, t_set in req_tiers.items():
                if high_tier in t_set and low_tier in t_set and cid in domain_set:
                    spent_up += catalog.price(catalog.point[high_tier, cid])
            inc["spent"][pair] = spent_up
        return max(0.0, delta_cap - inc["spent"][pair])

    def _update_drift_tracker(self, state, catalog) -> None:
        """Track online measured/predicted latency ratio strictly from already-settled waves."""
        if self.tail_guard_mode == "none":
            return
        dt = state.memory.get("_vnext_drift_tracker")
        if dt is None:
            dt = {
                "seen_paid": 0,
                "g_mean": 1.0,
                "g_var": 0.04 * 0.04,
                "g_waves": 0,
                "tier_mean": {},
                "tier_var": {},
                "tier_waves": {},
            }
            state.memory["_vnext_drift_tracker"] = dt
        paid_items = list(catalog.paid.items())
        n_paid = len(paid_items)
        if n_paid <= dt["seen_paid"]:
            return
        new_slice = paid_items[dt["seen_paid"] :]
        dt["seen_paid"] = n_paid
        alpha = float(self.tail_guard_ewma_alpha)
        by_tier_pred: dict[str, float] = {}
        by_tier_meas: dict[str, float] = {}
        for k_act, obs in new_slice:
            if obs.card_seconds is None:
                continue
            act = catalog.actions.get(k_act)
            if act is None:
                continue
            c_pred = float(catalog.estimate(act))
            c_meas = float(obs.card_seconds)
            if c_pred <= 1e-12:
                continue
            by_tier_pred[act.tier] = by_tier_pred.get(act.tier, 0.0) + c_pred
            by_tier_meas[act.tier] = by_tier_meas.get(act.tier, 0.0) + c_meas
        if not by_tier_pred:
            return
        tot_p = fsum(by_tier_pred.values())
        tot_m = fsum(by_tier_meas.values())
        if tot_p > 1e-12:
            r_g = max(0.5, min(2.5, tot_m / tot_p))
            diff = r_g - dt["g_mean"]
            if dt["g_waves"] == 0:
                dt["g_mean"] = r_g
                dt["g_var"] = max(0.03 * 0.03, (r_g - 1.0) ** 2)
            else:
                dt["g_mean"] = (1.0 - alpha) * dt["g_mean"] + alpha * r_g
                dt["g_var"] = (1.0 - alpha) * dt["g_var"] + alpha * (diff * diff)
            dt["g_waves"] += 1
        for tier, tp in by_tier_pred.items():
            if tp <= 1e-12:
                continue
            r_t = max(0.5, min(2.5, by_tier_meas[tier] / tp))
            tw = dt["tier_waves"].get(tier, 0)
            if tw == 0:
                dt["tier_mean"][tier] = r_t
                dt["tier_var"][tier] = max(0.03 * 0.03, (r_t - 1.0) ** 2)
            else:
                pm = dt["tier_mean"][tier]
                d_t = r_t - pm
                dt["tier_mean"][tier] = (1.0 - alpha) * pm + alpha * r_t
                dt["tier_var"][tier] = (1.0 - alpha) * dt["tier_var"][tier] + alpha * (d_t * d_t)
            dt["tier_waves"][tier] = tw + 1

    def after_wave(self, state, catalog, contract) -> None:
        self._update_drift_tracker(state, catalog)

    def _tail_guard_factor(self, state, catalog, tier: str | None = None) -> float:
        if self.tail_guard_mode == "none":
            return 1.0
        if self.tail_guard_mode == "static_5pct":
            return 1.05
        if self.tail_guard_mode == "static_10pct":
            return 1.10
        # adaptive_drift
        self._update_drift_tracker(state, catalog)
        dt = state.memory.get("_vnext_drift_tracker")
        base_min = 1.0 + float(self.tail_guard_min_margin)
        if not dt or dt["g_waves"] == 0:
            return base_min
        g_ucb = dt["g_mean"] + float(self.tail_guard_z) * sqrt(max(0.0, dt["g_var"]))
        fac = max(base_min, g_ucb)
        if tier is not None and dt["tier_waves"].get(tier, 0) >= 2:
            t_ucb = dt["tier_mean"][tier] + float(self.tail_guard_z) * sqrt(
                max(0.0, dt["tier_var"][tier])
            )
            fac = max(fac, t_ucb)
        return min(2.0, fac)

    def _pending_guard_reserve(self, state, catalog, gamma: float) -> float:
        """Extra safety margin above committed nominal cost for queued pending verifications."""
        if self.tail_guard_mode == "none" or not state.pending:
            return 0.0
        by_tier: dict[str, list[ActionSpec]] = {}
        nom_sum = 0.0
        for p in state.pending.values():
            by_tier.setdefault(p.tier, []).append(p)
            nom_sum += float(catalog.estimate(p))
        if self.cost_surface is not None:
            surf_sum = 0.0
            for t, acts in by_tier.items():
                w_t = min(64, max(1, len(acts)))
                surf_sum += fsum(
                    self.cost_surface.call_cost(t, a.kind, a.tokens, wave_size=w_t)
                    if a.tokens > 0
                    else 0.0
                    for a in acts
                )
            eff_sum = max(nom_sum, surf_sum)
        else:
            eff_sum = nom_sum
        return max(0.0, gamma * eff_sum - nom_sum)

    def _predicted_wave_cost(self, actions: list[ActionSpec], catalog) -> float:
        if not actions:
            return 0.0
        if self.cost_surface is None:
            return fsum(float(catalog.estimate(a)) for a in actions)
        by_tier: dict[str, list[ActionSpec]] = {}
        for a in actions:
            by_tier.setdefault(a.tier, []).append(a)
        total = 0.0
        for t, batch_a in by_tier.items():
            w_t = max(1, len(batch_a))
            for a in batch_a:
                if a.kind in ("S1", "S2") and len(a.members) == 1:
                    continue
                if a.tokens <= 0:
                    continue
                total += float(self.cost_surface.call_cost(t, a.kind, a.tokens, wave_size=w_t))
        return total

    def _enforce_tail_guard(
        self,
        selected: list[ActionSpec],
        sel_gains: list[float],
        sel_costs: list[float],
        sel_extra_commits: list[float],
        state,
        catalog,
        avail_guarded: float,
    ) -> tuple[list[ActionSpec], float, float]:
        if self.tail_guard_mode == "none" or not selected:
            return selected, fsum(sel_gains), fsum(sel_costs)
        n = len(selected)
        while n > 0:
            sub = selected[:n]
            gamma = max(self._tail_guard_factor(state, catalog, a.tier) for a in sub)
            pred_w = self._predicted_wave_cost(sub, catalog)
            extra_c = fsum(sel_extra_commits[:n]) * gamma
            if gamma * pred_w + extra_c <= avail_guarded + 1e-12:
                break
            n -= 1
        return selected[:n], fsum(sel_gains[:n]), fsum(sel_costs[:n])

    def _choose_adaptive_wave_cap(
        self,
        wave_pool: list,
        bucket_states: list,
        state,
        catalog,
        contract,
        avail_guarded: float,
        mu_disc: float,
    ) -> int:
        hard_cap = min(int(self.max_actions_per_wave), int(contract.wave_size))
        if not self.adaptive_wave_sizes or not wave_pool:
            return hard_cap
        max_cand = min(int(contract.wave_size), max(1, len(wave_pool)))
        lead_act = wave_pool[0][5]
        t_lead = lead_act.tier
        kind_lead = lead_act.kind
        tok_lead = max(1, int(lead_act.tokens))
        gamma = self._tail_guard_factor(state, catalog, t_lead)

        # Observable uncertainty & bucket competition signals
        top_pi = self.default_prevalence
        top_ucb = self.default_prevalence + 0.1
        if bucket_states:
            # Find highest-prevalence non-empty bucket as lead proxy
            non_empty = [b for b in bucket_states if b[4]]
            if non_empty:
                lead_b = max(non_empty, key=lambda b: b[5])
                top_pi = float(lead_b[5])
                top_ucb = float(lead_b[7])
        rel_unc = (top_ucb - top_pi) / max(top_pi, 0.05)

        # Top-2 distinct-bucket ROI separation from wave_pool
        seen_b: dict[int, float] = {}
        for row in wave_pool:
            b_key = int(row[3])
            if b_key not in seen_b:
                seen_b[b_key] = float(row[0])
                if len(seen_b) >= 2:
                    break
        rois = sorted(seen_b.values(), reverse=True)
        close_buckets = (
            len(rois) >= 2 and rois[0] > 1e-12 and ((rois[0] - rois[1]) / rois[0]) < 0.12
        )

        # Quota & replacement boundary dynamics
        prev_mu = float(state.memory.get("_a4_prev_mu", 0.0))
        mu_shifted = abs(mu_disc - prev_mu) > 1e-9
        state.memory["_a4_prev_mu"] = float(mu_disc)

        beta_stale = 0.002
        if rel_unc > 0.55:
            beta_stale += 0.008
        if close_buckets:
            beta_stale += 0.006

        n_fill_est: float | None = None
        if contract.limit is not None:
            k_lim = int(contract.limit)
            n_ret = len(state.returned)
            if n_ret < k_lim:
                k_gap = max(1, k_lim - n_ret)
                n_fill_est = float(ceil(k_gap / max(top_pi, 0.05)))
                beta_stale += 0.004
            else:
                beta_stale += 0.012 if mu_shifted else 0.004

        best_w = 1
        best_score = -1.0
        for w in self.adaptive_wave_sizes:
            if w > max_cand:
                continue
            if self.cost_surface is not None:
                c_call = float(
                    self.cost_surface.call_cost(t_lead, kind_lead, tok_lead, wave_size=w)
                )
            else:
                c_call = float(catalog.estimate(lead_act))
            if c_call <= 1e-12:
                c_call = 1e-6
            if w > 1 and (float(w) * c_call * gamma) > avail_guarded + 1e-12:
                continue
            retention = 1.0 / (1.0 + beta_stale * float(w - 1))
            quota_fit = 1.0
            if n_fill_est is not None and float(w) > n_fill_est:
                quota_fit = max(0.15, n_fill_est / float(w))
            score = (1.0 / c_call) * retention * quota_fit
            if score > best_score + 1e-15:
                best_score = score
                best_w = int(w)

        w_log = state.memory.setdefault("_a4_wave_log", [])
        w_log.append(
            {
                "wave": int(state.wave),
                "chosen_w": int(best_w),
                "gamma": round(float(gamma), 4),
                "avail_guarded": round(float(avail_guarded), 6),
                "rel_unc": round(float(rel_unc), 4),
                "tier": t_lead,
            }
        )
        return best_w

    def _collect_bucket_states_incremental(
        self,
        state,
        catalog,
        tier_w: dict[str, float],
        high_tiers: set[str],
        wave_cap: int,
        *,
        include_closed_groups: bool,
        unified_s0: bool,
        probe_override: frozenset[str] | None = None,
    ) -> tuple[dict[str, str], dict[str, float], list]:
        """Exact O(W + frontier_window) incremental version of bucket state & posterior scan."""
        probe_set = (
            probe_override
            if probe_override is not None
            else (state.memory.get("probe_sample_ids") or frozenset())
        )
        if not isinstance(probe_set, (set, frozenset)):
            probe_set = frozenset(probe_set)
        sel_rec = state.memory.get("partition_selection")
        p_global_base = (
            float(sel_rec.global_posterior_rate)
            if sel_rec is not None
            else self.default_prevalence
        )
        post_init = state.memory.get("partition_posteriors") or {}
        risk_map = getattr(self, "_risk_map", {})

        cursor_cache = state.memory.get("_vnext_cursors")
        if cursor_cache is None or cursor_cache[0] != id(state.partitions):
            cursor_cache = (id(state.partitions), {b: 0 for b in state.partitions})
            state.memory["_vnext_cursors"] = cursor_cache
        cursors: dict[str, int] = cursor_cache[1]

        sig = (
            id(state.partitions),
            len(probe_set),
            bool(include_closed_groups),
            bool(unified_s0),
        )
        inc = state.memory.get("_vnext_inc_bstate")

        def _compute_contrib(cid: str, b_name: str, p_glob: float):
            d = state.decisions[cid]
            if d.probability is None or not d.dependencies:
                return None
            if d.source == "S0":
                t_obs = catalog.actions[d.dependencies[0]].tier
                is_hi = t_obs in high_tiers
                wt = tier_w.get(t_obs, 0.5)
                prob = float(d.probability)
                return ("S0", wt, prob, is_hi)
            if include_closed_groups and d.source in ("S1:closed", "S2:closed"):
                g_act = catalog.actions[d.dependencies[0]]
                t_obs = g_act.tier
                base_st = risk_map.get((g_act.kind, t_obs))
                nc_rate = base_st.nonempty_close_rate if base_st is not None else 0.15
                p_fc = (p_glob * nc_rate) / max(1e-6, 1.0 - p_glob * (1.0 - nc_rate))
                wt = tier_w.get(t_obs, 0.5) * max(0.25, 1.0 - nc_rate)
                return ("closed", wt, p_fc, False)
            return None

        if inc is None or inc["sig"] != sig:
            cid_to_bucket: dict[str, str] = {}
            cid_to_pos: dict[str, int] = {}
            probe_positions: dict[str, list[tuple[int, str]]] = {}
            nonprobe_s0_idx: dict[str, list[int]] = {}
            nonprobe_s0_val: dict[str, dict[int, tuple[float, float]]] = {}
            nonprobe_cl_idx: dict[str, list[int]] = {}
            nonprobe_cl_val: dict[str, dict[int, tuple[float, float]]] = {}
            n_rem_map: dict[str, int] = {}
            non_prior_cids: set[str] = set()
            w_all_map: dict[str, float] = {}
            s_all_map: dict[str, float] = {}
            n_hi_map: dict[str, int] = {}
            tracked: dict[str, tuple[str, int, str, float, float, bool]] = {}
            p_glob_by_b: dict[str, float] = {}

            for b_name, part in state.partitions.items():
                p_g = float(post_init[b_name]) if (not probe_set and b_name in post_init) else p_global_base
                p_glob_by_b[b_name] = p_g
                p_pos: list[tuple[int, str]] = []
                s0_idx: list[int] = []
                s0_val: dict[int, tuple[float, float]] = {}
                cl_idx: list[int] = []
                cl_val: dict[int, tuple[float, float]] = {}
                rem_cnt = 0
                w_all = 0.0
                s_all = 0.0
                n_hi = 0
                for idx, cid in enumerate(part):
                    cid_to_bucket[cid] = b_name
                    cid_to_pos[cid] = idx
                    d = state.decisions[cid]
                    if d.source == "prior":
                        rem_cnt += 1
                    else:
                        non_prior_cids.add(cid)
                    if cid in probe_set:
                        p_pos.append((idx, cid))
                    c_info = _compute_contrib(cid, b_name, p_g)
                    if c_info is not None:
                        tag, wt, prob, is_hi = c_info
                        w_all += wt
                        s_all += wt * prob
                        if is_hi:
                            n_hi += 1
                        tracked[cid] = (b_name, idx, tag, wt, prob, is_hi)
                        if tag == "S0" and cid not in probe_set:
                            s0_idx.append(idx)
                            s0_val[idx] = (wt, prob)
                        elif tag == "closed":
                            cl_idx.append(idx)
                            cl_val[idx] = (wt, prob)
                probe_positions[b_name] = p_pos
                nonprobe_s0_idx[b_name] = s0_idx
                nonprobe_s0_val[b_name] = s0_val
                nonprobe_cl_idx[b_name] = cl_idx
                nonprobe_cl_val[b_name] = cl_val
                n_rem_map[b_name] = rem_cnt
                w_all_map[b_name] = w_all
                s_all_map[b_name] = s_all
                n_hi_map[b_name] = n_hi

            inc = {
                "sig": sig,
                "paid_len": len(catalog.paid),
                "cid_to_bucket": cid_to_bucket,
                "cid_to_pos": cid_to_pos,
                "probe_positions": probe_positions,
                "nonprobe_s0_idx": nonprobe_s0_idx,
                "nonprobe_s0_val": nonprobe_s0_val,
                "nonprobe_cl_idx": nonprobe_cl_idx,
                "nonprobe_cl_val": nonprobe_cl_val,
                "n_rem": n_rem_map,
                "non_prior": non_prior_cids,
                "w_all": w_all_map,
                "s_all": s_all_map,
                "n_hi": n_hi_map,
                "tracked": tracked,
                "p_glob_by_b": p_glob_by_b,
            }
            state.memory["_vnext_inc_bstate"] = inc
        else:
            paid_len = len(catalog.paid)
            if paid_len > inc["paid_len"]:
                paid_keys = list(catalog.paid.keys())[inc["paid_len"] :]
                inc["paid_len"] = paid_len
                touched_cids: list[str] = []
                seen_t: set[str] = set()
                for k_act in paid_keys:
                    act = catalog.actions[k_act]
                    for m_cid in act.members:
                        if m_cid not in seen_t:
                            seen_t.add(m_cid)
                            touched_cids.append(m_cid)
                cid_to_bucket = inc["cid_to_bucket"]
                cid_to_pos = inc["cid_to_pos"]
                tracked = inc["tracked"]
                non_prior = inc["non_prior"]
                for cid in touched_cids:
                    b_name = cid_to_bucket.get(cid)
                    if b_name is None:
                        continue
                    idx = cid_to_pos[cid]
                    d = state.decisions[cid]
                    if d.source != "prior" and cid not in non_prior:
                        non_prior.add(cid)
                        inc["n_rem"][b_name] -= 1
                    old = tracked.pop(cid, None)
                    if old is not None:
                        ob, oidx, otag, owt, oprob, ohi = old
                        inc["w_all"][ob] -= owt
                        inc["s_all"][ob] -= owt * oprob
                        if ohi:
                            inc["n_hi"][ob] -= 1
                        if otag == "S0" and cid not in probe_set:
                            inc["nonprobe_s0_val"][ob].pop(oidx, None)
                            pos_del = bisect_left(inc["nonprobe_s0_idx"][ob], oidx)
                            if (
                                pos_del < len(inc["nonprobe_s0_idx"][ob])
                                and inc["nonprobe_s0_idx"][ob][pos_del] == oidx
                            ):
                                inc["nonprobe_s0_idx"][ob].pop(pos_del)
                        elif otag == "closed":
                            inc["nonprobe_cl_val"][ob].pop(oidx, None)
                            pos_del = bisect_left(inc["nonprobe_cl_idx"][ob], oidx)
                            if (
                                pos_del < len(inc["nonprobe_cl_idx"][ob])
                                and inc["nonprobe_cl_idx"][ob][pos_del] == oidx
                            ):
                                inc["nonprobe_cl_idx"][ob].pop(pos_del)
                    p_g = inc["p_glob_by_b"][b_name]
                    c_info = _compute_contrib(cid, b_name, p_g)
                    if c_info is not None:
                        tag, wt, prob, is_hi = c_info
                        inc["w_all"][b_name] += wt
                        inc["s_all"][b_name] += wt * prob
                        if is_hi:
                            inc["n_hi"][b_name] += 1
                        tracked[cid] = (b_name, idx, tag, wt, prob, is_hi)
                        if tag == "S0" and cid not in probe_set:
                            insort(inc["nonprobe_s0_idx"][b_name], idx)
                            inc["nonprobe_s0_val"][b_name][idx] = (wt, prob)
                        elif tag == "closed":
                            insort(inc["nonprobe_cl_idx"][b_name], idx)
                            inc["nonprobe_cl_val"][b_name][idx] = (wt, prob)

        win = self.frontier_window if (not include_closed_groups or unified_s0) else max(self.frontier_window, 64)
        bucket_pi_map: dict[str, float] = {}
        bucket_states: list = []
        cid_to_bucket = inc["cid_to_bucket"]

        for b_idx, (b_name, part) in enumerate(state.partitions.items()):
            cur = cursors.get(b_name, 0)
            n_part = len(part)
            while cur < n_part and state.decisions[part[cur]].source != "prior":
                cur += 1
            cursors[b_name] = cur

            p_g = inc["p_glob_by_b"][b_name]
            w_tail = 0.0
            s_tail = 0.0
            for p_idx, p_cid in inc["probe_positions"][b_name]:
                tr = inc["tracked"].get(p_cid)
                if tr is None or tr[2] != "S0":
                    continue
                mul = 1.0 if p_idx >= cur else 0.5
                w_tail += mul * tr[3]
                s_tail += mul * tr[3] * tr[4]
            pi_tail = (self.prior_strength * p_g + s_tail) / (self.prior_strength + w_tail)
            pi_tail = max(1e-5, min(1.0 - 1e-5, pi_tail))

            s0_idxs = inc["nonprobe_s0_idx"][b_name]
            s0_vals = inc["nonprobe_s0_val"][b_name]
            if (not include_closed_groups) or unified_s0:
                k_end = bisect_left(s0_idxs, cur)
            else:
                k_end = len(s0_idxs)
            s0_tail_idxs = s0_idxs[max(0, k_end - win) : k_end]

            cl_idxs = inc["nonprobe_cl_idx"][b_name] if include_closed_groups else []
            if not cl_idxs:
                rec_slice = [s0_vals[i] for i in s0_tail_idxs]
            else:
                cl_vals = inc["nonprobe_cl_val"][b_name]
                cl_tail_idxs = cl_idxs[-win:]
                merged = [(i, s0_vals[i]) for i in s0_tail_idxs] + [
                    (i, cl_vals[i]) for i in cl_tail_idxs
                ]
                merged.sort(key=lambda x: x[0])
                rec_slice = [pair[1] for pair in merged[-win:]]

            w_front = w_tail + fsum(w for w, _ in rec_slice)
            s_front = s_tail + fsum(w * p for w, p in rec_slice)
            pi_front = (self.prior_strength * p_g + s_front) / (self.prior_strength + w_front)
            pi_front = max(1e-5, min(1.0 - 1e-5, pi_front))

            w_all = max(0.0, inc["w_all"][b_name])
            p_ref = max(pi_front, pi_tail)
            denom_ucb = self.prior_strength + w_all + 1.0
            pi_ucb = min(
                1.0 - 1e-5,
                p_ref
                + self.ucb_z * sqrt(p_ref * (1.0 - p_ref) / denom_ucb)
                + 1.0 / (denom_ucb + 1.0),
            )
            n_high_obs = int(inc["n_hi"][b_name])
            bucket_pi_map[b_name] = pi_front

            n_rem = inc["n_rem"][b_name]
            front_cids: list[str] = []
            if n_rem > 0 and cur < n_part:
                need = wave_cap
                for j in range(cur, n_part):
                    c_j = part[j]
                    if state.decisions[c_j].source == "prior":
                        front_cids.append(c_j)
                        if len(front_cids) >= need:
                            break
            rem_view = _RemSlice(front_cids, n_rem)
            bucket_states.append(
                (b_idx, b_name, part, cur, rem_view, pi_front, pi_tail, pi_ucb, n_high_obs)
            )
        return cid_to_bucket, bucket_pi_map, bucket_states

    def _collect_upgrade_candidates_incremental(
        self,
        state,
        catalog,
        contract,
        tier_ranks: dict[str, int],
        cid_to_bucket: dict[str, str],
        bucket_pi_map: dict[str, float],
        incumbents_set: frozenset[str],
        mu_disc: float,
        run_g: float,
        avail_tol: float,
        wave_cap: int,
    ) -> tuple[list, list, dict[tuple[str, str], float]]:
        """Exact O(W + #active_bins) incremental cross-tier S0 escalation collector."""
        upgrade_actions: list[tuple[float, float, float, int, ActionSpec, str]] = []
        knapsack_slices: list[tuple[float, float]] = []
        pair_caps: dict[tuple[str, str], float] = {}
        if self.escalation_valuer is None:
            return upgrade_actions, knapsack_slices, pair_caps

        casc_meta = self._cascade_bonus_cache(state, catalog, contract)
        pi_cal_by_low: dict[str, float] = {
            low_k: rows_k[0][2] for low_k, rows_k in casc_meta.items() if rows_k
        }
        sig = (id(state.partitions), id(self.escalation_valuer), len(catalog.curves))
        idx_state = state.memory.get("_vnext_inc_up")

        def _register_cid(cid: str, prev_t: str, idx_s: dict) -> None:
            prev_r = tier_ranks.get(prev_t, -1)
            if prev_r < 0 or prev_r >= len(self.tiers) - 1:
                return
            d_cur = state.decisions[cid]
            if d_cur.source != "S0" or d_cur.probability is None:
                return
            p_low = float(d_cur.probability)
            b_name = cid_to_bucket.get(cid, "")
            seq = idx_s["cid_first_seq"].get(cid)
            if seq is None:
                seq = idx_s["seq"]
                idx_s["seq"] = seq + 1
                idx_s["cid_first_seq"][cid] = seq
            my_slices: list[tuple] = []
            for tgt_t in self.tiers[prev_r + 1 :]:
                act_u = catalog.point.get((tgt_t, cid))
                if act_u is None or act_u.key in state.requested or act_u.key in catalog.paid:
                    continue
                b_obj = self.escalation_valuer._lookup_bin(prev_t, tgt_t, p_low)
                if b_obj is None:
                    continue
                c_u = float(catalog.estimate(act_u))
                sk = (prev_t, tgt_t, b_name, id(b_obj))
                sl_dict = idx_s["slices"].setdefault(sk, {})
                idx_s["slice_bin"][sk] = b_obj
                sl_dict[cid] = (c_u, p_low, act_u, seq)
                idx_s["slice_cache"].pop(sk, None)
                my_slices.append(sk)
            if my_slices:
                idx_s["cid_slices"][cid] = my_slices

        def _evict_cid(cid: str, idx_s: dict) -> None:
            old_sl = idx_s["cid_slices"].pop(cid, None)
            if not old_sl:
                return
            for sk in old_sl:
                sl_dict = idx_s["slices"].get(sk)
                if sl_dict is not None and cid in sl_dict:
                    sl_dict.pop(cid, None)
                    idx_s["slice_cache"].pop(sk, None)
                    if not sl_dict:
                        idx_s["slices"].pop(sk, None)
                        idx_s["slice_bin"].pop(sk, None)

        if idx_state is None or idx_state["sig"] != sig:
            idx_state = {
                "sig": sig,
                "paid_len": 0,
                "seq": 0,
                "cid_first_seq": {},
                "synced_req": set(),
                "slices": {},
                "slice_bin": {},
                "slice_cache": {},
                "cid_slices": {},
            }
            state.memory["_vnext_inc_up"] = idx_state
            seen_init: dict[str, str] = {}
            for k_paid in catalog.paid:
                act_p = catalog.actions[k_paid]
                if act_p.kind == "S0":
                    cid_p = act_p.members[0]
                    d_p = state.decisions[cid_p]
                    if d_p.source == "S0" and d_p.dependencies:
                        seen_init[cid_p] = catalog.actions[d_p.dependencies[0]].tier
            for cid_p, prev_t in seen_init.items():
                _register_cid(cid_p, prev_t, idx_state)
            idx_state["paid_len"] = len(catalog.paid)
            idx_state["synced_req"] = set(state.requested)
        else:
            # Sync newly paid S0 actions
            n_paid = len(catalog.paid)
            if n_paid > idx_state["paid_len"]:
                new_keys = list(catalog.paid.keys())[idx_state["paid_len"] :]
                idx_state["paid_len"] = n_paid
                touched: list[str] = []
                seen_t: set[str] = set()
                for k_paid in new_keys:
                    act_p = catalog.actions[k_paid]
                    if act_p.kind == "S0":
                        cid_p = act_p.members[0]
                        if cid_p not in seen_t:
                            seen_t.add(cid_p)
                            touched.append(cid_p)
                for cid_p in touched:
                    _evict_cid(cid_p, idx_state)
                    d_p = state.decisions[cid_p]
                    if d_p.source == "S0" and d_p.dependencies:
                        _register_cid(
                            cid_p, catalog.actions[d_p.dependencies[0]].tier, idx_state
                        )
            # Evict any target actions that were requested without settling as S0
            if len(state.requested) != len(idx_state["synced_req"]):
                new_req = state.requested - idx_state["synced_req"]
                idx_state["synced_req"] = set(state.requested)
                for k_req in new_req:
                    act_r = catalog.actions.get(k_req)
                    if act_r is None or act_r.kind != "S0":
                        continue
                    cid_r = act_r.members[0]
                    if cid_r in idx_state["cid_slices"]:
                        _evict_cid(cid_r, idx_state)
                        d_p = state.decisions[cid_r]
                        if d_p.source == "S0" and d_p.dependencies:
                            _register_cid(
                                cid_r, catalog.actions[d_p.dependencies[0]].tier, idx_state
                            )

        r_tp_w, l_fp_w, l_fn_w = contract.weights
        a_pos_w = float(r_tp_w + l_fn_w)
        f_neg_w = float(l_fp_w)
        denom_w = a_pos_w + f_neg_w
        has_inc = bool(incumbents_set)

        grouped_ups: dict[tuple, list[tuple[float, str, ActionSpec]]] = {}
        grouped_gain: dict[tuple, float] = {}
        grouped_first_seq: dict[tuple, int] = {}
        grouped_fast_stats: dict[tuple, tuple[float, int, list[tuple[float, str, ActionSpec]]]] = {}

        for sk, sl_dict in idx_state["slices"].items():
            if not sl_dict:
                continue
            prev_t, tgt_t, b_name, b_id = sk
            if self.enforce_upgrade_break_even:
                cap = pair_caps.get((prev_t, tgt_t))
                if cap is None:
                    cap = self._pair_upgrade_allowance_incremental(prev_t, tgt_t, state, catalog)
                    pair_caps[prev_t, tgt_t] = cap
                eff_cap = min(avail_tol, cap - 1e-12)
            else:
                eff_cap = avail_tol
            if eff_cap < 0.0:
                continue

            b_obj = idx_state["slice_bin"][sk]
            pi_b_cid = bucket_pi_map.get(b_name, self.default_prevalence)
            pi_cal = pi_cal_by_low.get(prev_t, pi_b_cid)

            # Evaluate bin delta for relevant `(adm_l, is_inc)` combinations BEFORE scanning items
            tau_noninc = ((f_neg_w + mu_disc) / denom_w) if denom_w > 0.0 else 0.0
            sg_noninc_f = _prevalence_adjusted_bin_delta(
                b_obj, 0.0, pi_b_cid, pi_cal, contract, mu_disc
            )
            sg_noninc_t = _prevalence_adjusted_bin_delta(
                b_obj, 1.0, pi_b_cid, pi_cal, contract, mu_disc
            )
            if not has_inc:
                if sg_noninc_f <= 1e-15 and sg_noninc_t <= 1e-15:
                    continue
                # Fast path when entire slice shares one `adm_l` and all items fit `eff_cap`
                all_f = b_obj.high < tau_noninc - 1e-12
                all_t = b_obj.low >= tau_noninc + 1e-12
                if all_f or all_t:
                    adm_flag = all_t
                    sg = sg_noninc_t if adm_flag else sg_noninc_f
                    if sg <= 1e-15:
                        continue
                    gk = (prev_t, tgt_t, b_name, b_id, adm_flag, False)
                    sc = idx_state["slice_cache"].get(sk)
                    if sc is None:
                        vals_seq = sorted(
                            ((sq, c_u, cid, act_u) for cid, (c_u, _pl, act_u, sq) in sl_dict.items()),
                            key=lambda x: x[0],
                        )
                        vals = [(c_u, cid, act_u) for _sq, c_u, cid, act_u in vals_seq]
                        first_sq = vals_seq[0][0]
                        tot_c = fsum(x[0] for x in vals)
                        max_c = max(x[0] for x in vals)
                        top_k = (
                            vals
                            if len(vals) <= wave_cap
                            else heapq.nsmallest(wave_cap, vals, key=lambda x: (x[0], x[1]))
                        )
                        sc = (tot_c, max_c, len(vals), wave_cap, top_k, first_sq)
                        idx_state["slice_cache"][sk] = sc
                    tot_c, max_c, cnt_v, cached_wc, top_k, first_sq = sc
                    if max_c <= eff_cap and cached_wc == wave_cap:
                        grouped_gain[gk] = sg
                        grouped_first_seq[gk] = first_sq
                        grouped_fast_stats[gk] = (tot_c, cnt_v, top_k)
                        continue
                    # Partial affordability cut inside slice
                    filt_seq = sorted(
                        (
                            (sq, c_u, cid, act_u)
                            for cid, (c_u, _pl, act_u, sq) in sl_dict.items()
                            if c_u <= eff_cap
                        ),
                        key=lambda x: x[0],
                    )
                    if filt_seq:
                        grouped_first_seq[gk] = filt_seq[0][0]
                        grouped_gain[gk] = sg
                        grouped_ups[gk] = [(c_u, cid, act_u) for _sq, c_u, cid, act_u in filt_seq]
                    continue
                # Straddling bin (`tau_noninc` inside `[b_obj.low, b_obj.high]`)
                for cid, (c_u, p_low, act_u, sq) in sorted(sl_dict.items(), key=lambda kv: kv[1][3]):
                    if c_u > eff_cap:
                        continue
                    adm_l = (p_low * a_pos_w - (1.0 - p_low) * f_neg_w - mu_disc) >= -1e-15
                    sg = sg_noninc_t if adm_l else sg_noninc_f
                    if sg > 1e-15:
                        gk = (prev_t, tgt_t, b_name, b_id, adm_l, False)
                        grouped_gain[gk] = sg
                        if gk not in grouped_first_seq:
                            grouped_first_seq[gk] = sq
                        grouped_ups.setdefault(gk, []).append((c_u, cid, act_u))
            else:
                sg_inc_f = _prevalence_adjusted_bin_delta(
                    b_obj, 0.0, pi_b_cid, pi_cal, contract, run_g
                )
                sg_inc_t = _prevalence_adjusted_bin_delta(
                    b_obj, 1.0, pi_b_cid, pi_cal, contract, run_g
                )
                if (
                    sg_noninc_f <= 1e-15
                    and sg_noninc_t <= 1e-15
                    and sg_inc_f <= 1e-15
                    and sg_inc_t <= 1e-15
                ):
                    continue
                for cid, (c_u, p_low, act_u, sq) in sorted(sl_dict.items(), key=lambda kv: kv[1][3]):
                    if c_u > eff_cap:
                        continue
                    is_inc = cid in incumbents_set
                    mu_val = run_g if is_inc else mu_disc
                    adm_l = (p_low * a_pos_w - (1.0 - p_low) * f_neg_w - mu_val) >= -1e-15
                    if is_inc:
                        sg = sg_inc_t if adm_l else sg_inc_f
                    else:
                        sg = sg_noninc_t if adm_l else sg_noninc_f
                    if sg > 1e-15:
                        gk = (prev_t, tgt_t, b_name, b_id, adm_l, is_inc)
                        grouped_gain[gk] = sg
                        if gk not in grouped_first_seq:
                            grouped_first_seq[gk] = sq
                        grouped_ups.setdefault(gk, []).append((c_u, cid, act_u))

        ordered_gks = sorted(
            grouped_first_seq.keys(), key=lambda g: (grouped_first_seq[g], tier_ranks.get(g[1], 0))
        )
        for gk in ordered_gks:
            sg = grouped_gain[gk]
            if gk in grouped_fast_stats:
                tot_c, cnt_v, top_u = grouped_fast_stats[gk]
            else:
                items_u = grouped_ups[gk]
                tot_c = fsum(x[0] for x in items_u)
                cnt_v = len(items_u)
                top_u = (
                    items_u
                    if cnt_v <= wave_cap
                    else heapq.nsmallest(wave_cap, items_u, key=lambda x: (x[0], x[1]))
                )
            mean_cu = tot_c / cnt_v
            knapsack_slices.append((sg / max(mean_cu, 1e-12), tot_c))
            for rank_idx, (c_u, _cid, act_u) in enumerate(top_u):
                upgrade_actions.append(
                    (sg / max(c_u, 1e-12), sg, c_u, rank_idx, act_u, f"upgrade/{gk[0]}->{gk[1]}")
                )
        return upgrade_actions, knapsack_slices, pair_caps

    def _bucket_posteriors(
        self,
        b_name: str,
        part: tuple[str, ...],
        cursor: int,
        state,
        catalog,
        tier_w: dict[str, float],
        high_tiers: set[str],
    ) -> tuple[float, float, float, int]:
        """Return `(pi_front, pi_tail, pi_ucb, n_high_obs)` separating random probes from priority scan."""
        probe_set = state.memory.get("probe_sample_ids") or frozenset()
        sel_rec = state.memory.get("partition_selection")
        p_global = (
            float(sel_rec.global_posterior_rate)
            if sel_rec is not None
            else self.default_prevalence
        )
        post_init = state.memory.get("partition_posteriors") or {}
        if not probe_set and b_name in post_init:
            p_global = float(post_init[b_name])

        w_tail = 0.0
        s_tail = 0.0
        recent_nonprobe: list[tuple[float, float]] = []
        n_high_obs = 0
        w_all = 0.0
        s_all = 0.0

        for idx, cid in enumerate(part):
            d = state.decisions[cid]
            if d.source != "S0" or d.probability is None or not d.dependencies:
                continue
            t_obs = catalog.actions[d.dependencies[0]].tier
            if t_obs in high_tiers:
                n_high_obs += 1
            wt = tier_w.get(t_obs, 0.5)
            prob = float(d.probability)
            w_all += wt
            s_all += wt * prob
            if cid in probe_set:
                # Unvisited-region random probes get full weight; already-passed probes get half weight
                mul = 1.0 if idx >= cursor else 0.5
                w_tail += mul * wt
                s_tail += mul * wt * prob
            elif idx < cursor:
                recent_nonprobe.append((wt, prob))

        pi_tail = (self.prior_strength * p_global + s_tail) / (self.prior_strength + w_tail)
        pi_tail = max(1e-5, min(1.0 - 1e-5, pi_tail))

        rec_slice = recent_nonprobe[-self.frontier_window :]
        w_front = w_tail + fsum(w for w, _ in rec_slice)
        s_front = s_tail + fsum(w * p for w, p in rec_slice)
        pi_front = (self.prior_strength * p_global + s_front) / (self.prior_strength + w_front)
        pi_front = max(1e-5, min(1.0 - 1e-5, pi_front))

        p_ref = max(pi_front, pi_tail)
        denom_ucb = self.prior_strength + w_all + 1.0
        pi_ucb = min(
            1.0 - 1e-5,
            p_ref
            + self.ucb_z * sqrt(p_ref * (1.0 - p_ref) / denom_ucb)
            + 1.0 / (denom_ucb + 1.0),
        )
        return pi_front, pi_tail, pi_ucb, n_high_obs

    def propose_wave(self, state, catalog, contract) -> Proposal:
        if contract.limit == 0:
            return Proposal(reason="zero limit")

        base_cap = (
            max(int(self.max_actions_per_wave), max(self.adaptive_wave_sizes))
            if self.adaptive_wave_sizes
            else int(self.max_actions_per_wave)
        )
        wave_cap = min(base_cap, int(contract.wave_size))
        feas = getattr(state, "feasibility", None) or ActionFeasibility()
        avail = state.available
        avail_tol = avail + 1e-12
        gamma_global = self._tail_guard_factor(state, catalog)
        avail_guarded = max(0.0, avail - self._pending_guard_reserve(state, catalog, gamma_global))
        tier_w, high_tiers = self._tier_weights()
        tier_ranks = {t: i for i, t in enumerate(self.tiers)}

        topk_info = (
            _wave_topk_cache(state, contract)
            if (contract.limit is not None and len(state.returned) >= contract.limit)
            else None
        )
        mu_disc = topk_info["kth_gain"] if topk_info is not None else 0.0
        run_g = topk_info["runner_up"] if topk_info is not None else 0.0
        incumbents_set = topk_info["incumbents"] if topk_info is not None else frozenset()

        any_unjudged = False
        any_affordable_unjudged = False
        if self.incremental_index:
            cid_to_bucket, bucket_pi_map, bucket_states = self._collect_bucket_states_incremental(
                state,
                catalog,
                tier_w,
                high_tiers,
                wave_cap,
                include_closed_groups=False,
                unified_s0=True,
            )
            upgrade_actions, knapsack_slices, pair_caps = (
                self._collect_upgrade_candidates_incremental(
                    state,
                    catalog,
                    contract,
                    tier_ranks,
                    cid_to_bucket,
                    bucket_pi_map,
                    incumbents_set,
                    mu_disc,
                    run_g,
                    avail_tol,
                    wave_cap,
                )
            )
        else:
            # Maintain per-bucket scan cursors so finding the next unjudged prefix is O(1) amortized
            cursor_cache = state.memory.get("_vnext_cursors")
            if cursor_cache is None or cursor_cache[0] != id(state.partitions):
                cursor_cache = (id(state.partitions), {b: 0 for b in state.partitions})
                state.memory["_vnext_cursors"] = cursor_cache
            cursors: dict[str, int] = cursor_cache[1]

            # Pre-compute bucket posteriors and per-candidate bucket mapping for prevalence-aware upgrades
            cid_to_bucket = {}
            bucket_pi_map = {}
            bucket_states = []

            for b_idx, (b_name, part) in enumerate(state.partitions.items()):
                for c_id in part:
                    cid_to_bucket[c_id] = b_name
                cur = cursors.get(b_name, 0)
                n_part = len(part)
                while cur < n_part and state.decisions[part[cur]].source != "prior":
                    cur += 1
                cursors[b_name] = cur
                pi_front, pi_tail, pi_ucb, n_high_obs = self._bucket_posteriors(
                    b_name, part, cur, state, catalog, tier_w, high_tiers
                )
                bucket_pi_map[b_name] = pi_front
                rem_cids = [cid for cid in part[cur:] if state.decisions[cid].source == "prior"] if cur < n_part else []
                bucket_states.append((b_idx, b_name, part, cur, rem_cids, pi_front, pi_tail, pi_ucb, n_high_obs))

            # 1. Collect grouped cross-tier S0 escalation candidates from already-paid S0 items
            upgrade_actions = []
            knapsack_slices = []
            pair_caps = {}

            if self.escalation_valuer is not None:
                casc_meta = self._cascade_bonus_cache(state, catalog, contract)
                pi_cal_by_low: dict[str, float] = {
                    low_k: rows_k[0][2] for low_k, rows_k in casc_meta.items() if rows_k
                }
                s0_cids = state.memory.get("_vnext_paid_s0")
                if s0_cids is None or s0_cids[0] != len(catalog.paid):
                    seen_s0: dict[str, str] = {}
                    for k_paid in catalog.paid:
                        act_p = catalog.actions[k_paid]
                        if act_p.kind == "S0":
                            cid_p = act_p.members[0]
                            d_p = state.decisions[cid_p]
                            if d_p.source == "S0" and d_p.dependencies:
                                seen_s0[cid_p] = catalog.actions[d_p.dependencies[0]].tier
                    s0_cids = (len(catalog.paid), seen_s0)
                    state.memory["_vnext_paid_s0"] = s0_cids
                seen_s0 = s0_cids[1]

                r_tp_w, l_fp_w, l_fn_w = contract.weights
                a_pos_w = float(r_tp_w + l_fn_w)
                f_neg_w = float(l_fp_w)
                grouped_ups: dict[tuple, list[tuple[float, str, ActionSpec]]] = {}
                grouped_gain: dict[tuple, float] = {}

                for cid, prev_t in seen_s0.items():
                    prev_r = tier_ranks.get(prev_t, -1)
                    if prev_r < 0 or prev_r >= len(self.tiers) - 1:
                        continue
                    d_cur = state.decisions[cid]
                    if d_cur.probability is None:
                        continue
                    p_low = float(d_cur.probability)
                    is_inc = cid in incumbents_set
                    mu_val = run_g if is_inc else mu_disc
                    adm_l = (p_low * a_pos_w - (1.0 - p_low) * f_neg_w - mu_val) >= -1e-15
                    b_for_cid = cid_to_bucket.get(cid, "")
                    pi_b_cid = bucket_pi_map.get(b_for_cid, self.default_prevalence)
                    pi_cal = pi_cal_by_low.get(prev_t, pi_b_cid)

                    for tgt_t in self.tiers[prev_r + 1 :]:
                        act_u = catalog.point.get((tgt_t, cid))
                        if act_u is None or act_u.key in state.requested or act_u.key in catalog.paid:
                            continue
                        c_u = catalog.estimate(act_u)
                        if c_u > avail_tol:
                            continue
                        if self.enforce_upgrade_break_even:
                            cap = pair_caps.get((prev_t, tgt_t))
                            if cap is None:
                                cap = self._pair_upgrade_allowance(prev_t, tgt_t, state, catalog)
                                pair_caps[prev_t, tgt_t] = cap
                            if c_u >= cap - 1e-12:
                                continue
                        b_obj = self.escalation_valuer._lookup_bin(prev_t, tgt_t, p_low)
                        if b_obj is None:
                            continue
                        gk = (prev_t, tgt_t, b_for_cid, id(b_obj), adm_l, is_inc)
                        sg = grouped_gain.get(gk)
                        if sg is None:
                            sg = _prevalence_adjusted_bin_delta(
                                b_obj, p_low, pi_b_cid, pi_cal, contract, mu_val
                            )
                            grouped_gain[gk] = sg
                        if sg > 1e-15:
                            grouped_ups.setdefault(gk, []).append((c_u, cid, act_u))

                for gk, items_u in grouped_ups.items():
                    sg = grouped_gain[gk]
                    mean_cu = fsum(x[0] for x in items_u) / len(items_u)
                    knapsack_slices.append((sg / max(mean_cu, 1e-12), fsum(x[0] for x in items_u)))
                    top_u = (
                        items_u
                        if len(items_u) <= wave_cap
                        else heapq.nsmallest(wave_cap, items_u, key=lambda x: (x[0], x[1]))
                    )
                    for rank_idx, (c_u, _cid, act_u) in enumerate(top_u):
                        upgrade_actions.append(
                            (sg / max(c_u, 1e-12), sg, c_u, rank_idx, act_u, f"upgrade/{gk[0]}->{gk[1]}")
                        )

        # 2. Build per-bucket Pareto-frontier first-touch S0 plans (including BOTH pure S0 & cascade)
        bucket_hulls: list[
            tuple[
                int,
                str,
                list[str],
                int,
                float,
                float,
                float,
                int,
                list[tuple[str, float, float, float, float]],
            ]
        ] = []

        for b_idx, b_name, _part, _cur, rem_cids, pi_front, pi_tail, pi_ucb, n_high_obs in bucket_states:
            if not rem_cids:
                continue
            any_unjudged = True
            front_cids = rem_cids[:wave_cap]

            tier_unit_costs: dict[str, float] = {}
            for t in self.tiers:
                aff_costs = [
                    catalog.estimate(catalog.point[t, cid])
                    for cid in front_cids
                    if (t, cid) in catalog.point
                    and catalog.point[t, cid].key not in state.requested
                    and catalog.estimate(catalog.point[t, cid]) <= avail_tol
                ]
                if aff_costs:
                    any_affordable_unjudged = True
                    tier_unit_costs[t] = fsum(aff_costs) / len(aff_costs)

            if not tier_unit_costs:
                continue

            raw_plans: list[tuple[str, float, float, float, float]] = []
            for t in self.tiers:
                if t not in tier_unit_costs:
                    continue
                c_dir = tier_unit_costs[t]
                g_dir = self._single_discovery_gain(pi_front, t, mu_disc, contract)
                if g_dir <= 1e-15:
                    continue
                # Include BOTH pure un-upgraded first-touch `(c_dir, g_dir)` AND two-stage cascade `(c_plan, g_plan)`
                raw_plans.append((t, c_dir, g_dir, c_dir, g_dir))
                c_plan, g_plan = self._expected_cascade_plan(
                    t, pi_front, mu_disc, c_dir, g_dir, tier_unit_costs, state, catalog, contract
                )
                if c_plan > c_dir + 1e-12 and g_plan > g_dir + 1e-15:
                    raw_plans.append((t, c_plan, g_plan, c_dir, g_dir))

            hull = _pareto_upper_hull(raw_plans)
            bucket_hulls.append(
                (
                    b_idx,
                    b_name,
                    front_cids,
                    len(rem_cids),
                    pi_front,
                    pi_tail,
                    pi_ucb,
                    n_high_obs,
                    hull,
                )
            )

            if hull:
                # Effective volume in bucket b competing for remaining budget
                if contract.limit is None:
                    n_vol = float(len(rem_cids))
                else:
                    k_need = max(float(wave_cap), float(contract.limit - len(state.returned) + wave_cap))
                    n_vol = min(float(len(rem_cids)), k_need / max(pi_tail, 0.02))
                prev_c = 0.0
                prev_g = 0.0
                for _t, c_p, g_p, _cd, _gd in hull:
                    dc = c_p - prev_c
                    dg = g_p - prev_g
                    if dc > 1e-12 and dg > 1e-15:
                        knapsack_slices.append((dg / dc, n_vol * dc))
                    prev_c, prev_g = c_p, g_p

        if not any_unjudged and not upgrade_actions:
            return Proposal(reason="complete")
        if not any_affordable_unjudged and not upgrade_actions:
            return Proposal(reason="budget exhausted" if any_unjudged else "complete")

        # 3. Endogenous budget shadow price `lambda_t` from remaining-budget fractional knapsack
        knapsack_slices.sort(key=lambda item: -item[0])
        acc_cost = 0.0
        lam_t = 0.0
        for slope, slice_cost in knapsack_slices:
            if acc_cost + slice_cost > avail + 1e-12:
                lam_t = slope
                break
            acc_cost += slice_cost

        # 4. Select Pareto-optimal tier `t*(b)` per bucket under `lambda_t` and rank wave candidates
        # Candidate tuple: (priority_roi, step_gain, -step_cost, -b_idx, -a_idx, ActionSpec, label)
        wave_pool: list[tuple[float, float, float, int, int, ActionSpec, str]] = []

        for sg_roi, sg, c_u, rank_idx, act_u, label_u in upgrade_actions:
            wave_pool.append((sg_roi, sg, -c_u, 0, -rank_idx, act_u, label_u))

        for (
            b_idx,
            b_name,
            front_cids,
            _n_rem,
            _pi_f,
            _pi_t,
            _pi_ucb,
            _n_hi,
            hull,
        ) in bucket_hulls:
            if not hull:
                continue
            # Slightly discount `lam_t` by `1 - 1e-6` so the boundary slice itself has strict positive surplus
            eff_lam = lam_t * (1.0 - 1e-6)
            best_pt = max(
                hull,
                key=lambda pt: (pt[2] - eff_lam * pt[1], -pt[1], pt[2]),
            )
            chosen_t, c_plan, g_plan, c_dir, g_dir = best_pt
            # Rank bucket scan wave by actual first-touch ROI `g_dir / c_dir` (preserving directional order within bucket!)
            bucket_roi = max(g_dir / max(c_dir, 1e-12), g_plan / max(c_plan, 1e-12))
            for a_idx, cid in enumerate(front_cids):
                act_s0 = catalog.point.get((chosen_t, cid))
                if act_s0 is None or act_s0.key in state.requested or act_s0.key in catalog.paid:
                    continue
                c_item = catalog.estimate(act_s0)
                if c_item <= avail_tol:
                    wave_pool.append(
                        (
                            bucket_roi,
                            g_dir,
                            -c_item,
                            -b_idx,
                            -a_idx,
                            act_s0,
                            f"{b_name}/{chosen_t}/S0",
                        )
                    )

        # 5. Bounded high-tier UCB exploration check before allowing `no positive gain` stop
        if not wave_pool:
            best_ucb_choice: tuple[float, int, str, str, list[ActionSpec], float] | None = None
            for (
                b_idx,
                b_name,
                front_cids,
                _n_rem,
                _pi_f,
                _pi_t,
                pi_ucb,
                n_high_obs,
                _hull,
            ) in bucket_hulls:
                if n_high_obs >= self.ucb_high_tier_quota:
                    continue
                quota_left = min(wave_cap, self.ucb_high_tier_quota - n_high_obs)
                cand_tiers = [t for t in self.tiers if t in high_tiers] or [self.tiers[-1]]
                for t_exp in cand_tiers:
                    g_ucb = self._single_discovery_gain(pi_ucb, t_exp, mu_disc, contract)
                    if g_ucb <= 1e-15:
                        continue
                    acts_exp = [
                        catalog.point[t_exp, cid]
                        for cid in front_cids[:quota_left]
                        if (t_exp, cid) in catalog.point
                        and catalog.point[t_exp, cid].key not in state.requested
                        and catalog.estimate(catalog.point[t_exp, cid]) <= avail_tol
                    ]
                    if not acts_exp:
                        continue
                    c_mean_exp = fsum(catalog.estimate(a) for a in acts_exp) / len(acts_exp)
                    roi_ucb = g_ucb / max(c_mean_exp, 1e-12)
                    if best_ucb_choice is None or (roi_ucb, -b_idx) > (
                        best_ucb_choice[0],
                        best_ucb_choice[1],
                    ):
                        best_ucb_choice = (roi_ucb, -b_idx, b_name, t_exp, acts_exp, g_ucb)

            if best_ucb_choice is not None:
                _roi, _nb, b_name, t_exp, acts_exp, g_ucb = best_ucb_choice
                selected_exp: list[ActionSpec] = []
                exp_gains: list[float] = []
                exp_costs: list[float] = []
                exp_commits: list[float] = []
                rem_b = avail
                for act in acts_exp:
                    res = feas.check(act, state, catalog, contract, available=rem_b)
                    if res.feasible:
                        selected_exp.append(act)
                        exp_gains.append(g_ucb)
                        exp_costs.append(float(catalog.estimate(act)))
                        exp_commits.append(float(res.commit_cost))
                        rem_b -= res.immediate_cost + res.commit_cost
                selected_exp, tot_g, tot_c = self._enforce_tail_guard(
                    selected_exp, exp_gains, exp_costs, exp_commits, state, catalog, avail_guarded
                )
                if selected_exp:
                    pl = Plan(
                        f"ucb_explore/{b_name}/{t_exp}",
                        tot_c,
                        step_gain=tot_g,
                        step_cost=tot_c,
                    )
                    return Proposal(tuple(selected_exp), pl.name, pl)
                if self.tail_guard_mode != "none":
                    return Proposal(reason="budget guard stop")

            return Proposal(
                reason="no positive gain",
                estimate=Plan("immediate_stop", 0.0, 0.0, step_gain=0.0, step_cost=0.0),
            )

        wave_pool.sort(reverse=True, key=lambda row: row[:5])
        eff_wave_cap = (
            self._choose_adaptive_wave_cap(
                wave_pool, bucket_states, state, catalog, contract, avail_guarded, mu_disc
            )
            if self.adaptive_wave_sizes
            else wave_cap
        )
        selected: list[ActionSpec] = []
        sel_gains: list[float] = []
        sel_costs: list[float] = []
        sel_commits: list[float] = []
        lead_label = ""
        touched_cids: set[str] = set()
        used_pair_spend: dict[tuple[str, str], float] = {}
        rem_avail = avail

        for _prio, sg, neg_c, _nb, _na, act, label in wave_pool:
            if len(selected) >= eff_wave_cap:
                break
            cid = act.members[0]
            if cid in touched_cids:
                continue
            res = feas.check(act, state, catalog, contract, available=rem_avail)
            if not res.feasible:
                continue
            d_cur = state.decisions[cid]
            if self.enforce_upgrade_break_even and d_cur.source == "S0" and len(d_cur.dependencies) == 1:
                prev_t = catalog.actions[d_cur.dependencies[0]].tier
                cap = pair_caps.get((prev_t, act.tier))
                if (
                    cap is not None
                    and used_pair_spend.get((prev_t, act.tier), 0.0) + res.immediate_cost
                    >= cap - 1e-12
                ):
                    continue
                used_pair_spend[prev_t, act.tier] = (
                    used_pair_spend.get((prev_t, act.tier), 0.0) + res.immediate_cost
                )
            if not selected:
                lead_label = label
            selected.append(act)
            touched_cids.add(cid)
            sel_gains.append(sg)
            sel_costs.append(-neg_c)
            sel_commits.append(float(res.commit_cost))
            rem_avail -= res.immediate_cost + res.commit_cost

        had_candidates = bool(selected)
        selected, selected_gains, selected_costs = self._enforce_tail_guard(
            selected, sel_gains, sel_costs, sel_commits, state, catalog, avail_guarded
        )
        if not selected:
            return Proposal(
                reason="budget guard stop"
                if (had_candidates and self.tail_guard_mode != "none")
                else "budget exhausted"
            )

        reason_name = lead_label if len(selected) == 1 else f"batched/{lead_label}"
        plan = Plan(
            reason_name,
            selected_costs,
            step_gain=selected_gains,
            step_cost=selected_costs,
        )
        return Proposal(tuple(selected), reason_name, plan)


# ---------------------------------------------------------------------------
# Stage A2: Length-Conditioned Group Risk & Unified Multi-Structure Scheduler
# ---------------------------------------------------------------------------


def _length_feature_vec(
    group_tokens: int,
    mean_s0_tokens: float,
    tok_ratio: float,
    m: int,
) -> tuple[float, float, float, float]:
    return (
        log(max(float(group_tokens), 16.0)),
        log(max(float(mean_s0_tokens), 16.0)),
        min(2.0, max(0.05, float(tok_ratio))),
        float(m) / 8.0,
    )


def _fit_regularized_logit(
    z_mat: np.ndarray,
    y_vec: np.ndarray,
    base_prob: float,
    *,
    min_samples: int = 30,
    min_events: int = 5,
    l2_slope: float = 2.0,
    prior_intercept_weight: float = 4.0,
) -> tuple[float, ...] | None:
    """Fit L2-shrunk logistic regression, returning `None` if sample support is insufficient."""
    n = int(len(y_vec))
    n_pos = float(np.sum(y_vec))
    if n < min_samples or min(n_pos, n - n_pos) < min_events:
        return None
    b0 = float(logit(min(1.0 - 1e-4, max(1e-4, base_prob))))
    x_aug = np.c_[np.ones(n, dtype=np.float64), z_mat]

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        eta = x_aug @ w
        bce = float(np.sum(np.logaddexp(0.0, eta) - y_vec * eta))
        reg = 0.5 * prior_intercept_weight * float((w[0] - b0) ** 2) + 0.5 * l2_slope * float(
            w[1:] @ w[1:]
        )
        diff = expit(eta) - y_vec
        grad = x_aug.T @ diff
        grad[0] += prior_intercept_weight * (w[0] - b0)
        grad[1:] += l2_slope * w[1:]
        return bce + reg, grad

    init_w = np.zeros(x_aug.shape[1], dtype=np.float64)
    init_w[0] = b0
    res = minimize(loss_and_grad, init_w, jac=True, method="L-BFGS-B", options={"maxiter": 250})
    if not res.success or not np.all(np.isfinite(res.x)):
        return None
    return tuple(float(v) for v in res.x)


@dataclass(frozen=True)
class LengthRiskSliceModel:
    """Length-conditioned group error/fallback model for one `(kind, tier)` slice (A2.3).

    Parameterizes `empty_single = empty_open * P(single | empty, open)` and
    `nonempty_single = (1 - nonempty_close) * P(single | nonempty, open)` so predicted
    `GroupRiskStats` always satisfy probability simplex invariants, and falls back to `base`
    component-wise whenever `cal` sample support is insufficient.
    """

    kind: str
    tier: str
    base: GroupRiskStats
    feature_mean: tuple[float, float, float, float] = (6.5, 5.5, 0.6, 0.75)
    feature_std: tuple[float, float, float, float] = (1.0, 1.0, 0.25, 0.25)
    w_empty_open: tuple[float, ...] | None = None
    w_nonempty_close: tuple[float, ...] | None = None
    w_empty_single_cond: tuple[float, ...] | None = None
    w_nonempty_single_cond: tuple[float, ...] | None = None

    def _eval_head(self, w: tuple[float, ...] | None, z: tuple[float, ...], fallback: float) -> float:
        if w is None or len(w) != len(z) + 1:
            return float(fallback)
        eta = float(w[0]) + fsum(float(w[idx + 1]) * z[idx] for idx in range(len(z)))
        return float(expit(max(-12.0, min(12.0, eta))))

    def predict(
        self,
        group_tokens: int,
        mean_s0_tokens: float,
        tok_ratio: float,
        m: int,
    ) -> GroupRiskStats:
        raw_x = _length_feature_vec(group_tokens, mean_s0_tokens, tok_ratio, m)
        z = tuple(
            max(-3.0, min(3.0, (raw_x[i] - self.feature_mean[i]) / max(self.feature_std[i], 1e-6)))
            for i in range(4)
        )
        eo = self._eval_head(self.w_empty_open, z, self.base.empty_open_rate)
        nc = self._eval_head(self.w_nonempty_close, z, self.base.nonempty_close_rate)
        if self.kind == "S2":
            base_es_cond = (
                self.base.empty_single_rate / self.base.empty_open_rate
                if self.base.empty_open_rate > 1e-9
                else 0.0
            )
            base_ns_cond = (
                self.base.nonempty_single_rate / (1.0 - self.base.nonempty_close_rate)
                if (1.0 - self.base.nonempty_close_rate) > 1e-9
                else 0.0
            )
            es_cond = self._eval_head(self.w_empty_single_cond, z, base_es_cond)
            ns_cond = self._eval_head(self.w_nonempty_single_cond, z, base_ns_cond)
            es = min(eo, max(0.0, eo * es_cond))
            ns = min(max(0.0, 1.0 - nc), max(0.0, (1.0 - nc) * ns_cond))
        else:
            es = 0.0
            ns = 0.0
        return GroupRiskStats(
            empty_open_rate=eo,
            nonempty_close_rate=nc,
            nonempty_single_rate=ns,
            empty_single_rate=es,
        )


def fit_length_conditioned_group_risk(
    records: Iterable[tuple[int, float, float, int, int, int]],
    *,
    kind: str,
    tier: str,
    base: GroupRiskStats,
    min_samples: int = 30,
    min_events: int = 5,
    l2_slope: float = 2.0,
) -> LengthRiskSliceModel:
    """Fit `LengthRiskSliceModel` from `(group_tokens, mean_s0_tok, tok_ratio, m, is_nonempty, ver_n)`."""
    rows = list(records)
    if not rows:
        return LengthRiskSliceModel(kind=kind, tier=tier, base=base)
    x_all = np.asarray(
        [_length_feature_vec(gt, mst, tr, m) for gt, mst, tr, m, _ne, _vn in rows],
        dtype=np.float64,
    )
    mu = tuple(float(v) for v in np.mean(x_all, axis=0))
    sd_raw = np.std(x_all, axis=0)
    sd = tuple(float(v) if float(v) > 1e-6 else 1.0 for v in sd_raw)
    z_all = np.clip((x_all - np.asarray(mu)) / np.asarray(sd), -3.0, 3.0)
    ne_arr = np.asarray([int(r[4]) for r in rows], dtype=np.int64)
    vn_arr = np.asarray([int(r[5]) for r in rows], dtype=np.int64)

    emp_mask = ne_arr == 0
    non_mask = ne_arr == 1
    w_eo = (
        _fit_regularized_logit(
            z_all[emp_mask],
            (vn_arr[emp_mask] > 0).astype(np.float64),
            base.empty_open_rate,
            min_samples=min_samples,
            min_events=min_events,
            l2_slope=l2_slope,
        )
        if np.any(emp_mask)
        else None
    )
    w_nc = (
        _fit_regularized_logit(
            z_all[non_mask],
            (vn_arr[non_mask] == 0).astype(np.float64),
            base.nonempty_close_rate,
            min_samples=min_samples,
            min_events=min_events,
            l2_slope=l2_slope,
        )
        if np.any(non_mask)
        else None
    )

    w_es_c = None
    w_ns_c = None
    if kind == "S2":
        emp_open_mask = emp_mask & (vn_arr > 0)
        if np.any(emp_open_mask):
            base_es_c = (
                base.empty_single_rate / base.empty_open_rate
                if base.empty_open_rate > 1e-9
                else 0.05
            )
            w_es_c = _fit_regularized_logit(
                z_all[emp_open_mask],
                (vn_arr[emp_open_mask] == 1).astype(np.float64),
                base_es_c,
                min_samples=min_samples,
                min_events=min_events,
                l2_slope=l2_slope,
            )
        non_open_mask = non_mask & (vn_arr > 0)
        if np.any(non_open_mask):
            base_ns_c = (
                base.nonempty_single_rate / (1.0 - base.nonempty_close_rate)
                if (1.0 - base.nonempty_close_rate) > 1e-9
                else 0.25
            )
            w_ns_c = _fit_regularized_logit(
                z_all[non_open_mask],
                (vn_arr[non_open_mask] == 1).astype(np.float64),
                base_ns_c,
                min_samples=min_samples,
                min_events=min_events,
                l2_slope=l2_slope,
            )

    return LengthRiskSliceModel(
        kind=kind,
        tier=tier,
        base=base,
        feature_mean=mu,
        feature_std=sd,
        w_empty_open=w_eo,
        w_nonempty_close=w_nc,
        w_empty_single_cond=w_es_c,
        w_nonempty_single_cond=w_ns_c,
    )


def _pareto_plan_hull(
    points: list[tuple[tuple, float, float, float, float]]
) -> list[tuple[tuple, float, float, float, float]]:
    """Origin-anchored upper-left concave Pareto hull over `(plan_id, plan_c, plan_g, step_c, step_g)`."""
    valid = [pt for pt in points if pt[2] > 1e-15 and pt[1] > 1e-12]
    if not valid:
        return []
    valid.sort(key=lambda pt: (pt[1], -pt[2], pt[0]))
    hull: list[tuple[tuple, float, float, float, float]] = []
    for pt in valid:
        if hull and abs(pt[1] - hull[-1][1]) <= 1e-12:
            if pt[2] > hull[-1][2] + 1e-15:
                hull[-1] = pt
            continue
        if hull and pt[2] <= hull[-1][2] + 1e-15:
            continue
        while hull:
            prev_c = hull[-2][1] if len(hull) >= 2 else 0.0
            prev_g = hull[-2][2] if len(hull) >= 2 else 0.0
            cur_c, cur_g = hull[-1][1], hull[-1][2]
            slope_prev = (cur_g - prev_g) / max(cur_c - prev_c, 1e-12)
            slope_new = (pt[2] - cur_g) / max(pt[1] - cur_c, 1e-12)
            if slope_new >= slope_prev - 1e-12:
                hull.pop()
            else:
                break
        hull.append(pt)
    return hull


@dataclass(frozen=True)
class VNextGroupPolicy(VNextS0Policy):
    """Unified Stage-A2 controller comparing S0, Cascade-S0, S1, and S2 on per-bucket Pareto hulls.

    Supports the full Stage-A2 ablation ladder (`docs/experiments/main3/vnext-optimization-plan.md`):
    - `A2.0`: `enable_groups=False` (identical to `VNextS0Policy`).
    - `A2.1`: `enable_groups=True, enable_prescreen=False` with uniform per-token `Catalog.curves`.
    - `A2.1_tok90`: `A2.1` + `tok_ratio_cap=0.90` heuristic pre-screen.
    - `A2.2`: `enable_groups=True, enable_prescreen=True` with `HardwareCostSurface` `Catalog.curves`
      + zero-GPU physical net-saving & pilot-amortization pre-screen.
    - `A2.3`: `A2.2` + `length_risk_models` (`cal`-fitted length-conditioned `LengthRiskSliceModel`).
    """

    enable_groups: bool = True
    group_structures: tuple[str, ...] = ("S1", "S2")
    group_sizes: tuple[int, ...] = (4, 8)
    min_fresh: int = 2
    enable_prescreen: bool = True
    tok_ratio_cap: float | None = None
    risk_stats: Mapping = field(default_factory=lambda: dict(COLD_START_GROUP_RISK_STATS))
    length_risk_models: Mapping = field(default_factory=dict)
    witness_hit_rates: Mapping[str, float] = field(default_factory=dict)
    prior_groups: float = 4.0
    pilot_groups: int = 2
    min_groups_for_pilot: int = 8
    min_groups_no_pilot: int = 4
    max_pilot_budget_fraction: float = 0.12
    max_groups_per_wave: int = 12
    seed: int = 20261211
    knapsack_tie_mode: str = "prefer_higher"
    unified_s0_posteriors: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.min_fresh < 2:
            raise ValueError("min_fresh must be >= 2")
        if self.knapsack_tie_mode not in ("prefer_higher", "prefer_lower"):
            raise ValueError(f"invalid knapsack_tie_mode {self.knapsack_tie_mode!r}")
        if self.tok_ratio_cap is not None and not (0.0 < self.tok_ratio_cap <= 2.0):
            raise ValueError("invalid tok_ratio_cap")
        if self.prior_groups < 0.0 or self.pilot_groups < 0 or self.max_groups_per_wave < 1:
            raise ValueError("invalid group pilot/wave parameters")
        merged_rs = dict(COLD_START_GROUP_RISK_STATS)
        for k, v in self.risk_stats.items():
            merged_rs[_coerce_group_stats_key(k)] = _coerce_group_stats_val(v)
        object.__setattr__(
            self, "risk_stats", {f"{k[0]}:{k[1]}": v for k, v in sorted(merged_rs.items())}
        )
        object.__setattr__(self, "_risk_map", merged_rs)

        norm_lrm: dict[tuple[str, str], LengthRiskSliceModel] = {}
        ser_lrm: dict[str, LengthRiskSliceModel] = {}
        for k, v in self.length_risk_models.items():
            gk = _coerce_group_stats_key(k)
            if isinstance(v, LengthRiskSliceModel):
                mod = v
            elif isinstance(v, Mapping):
                d = dict(v)
                d["base"] = _coerce_group_stats_val(d["base"])
                for fld in ("feature_mean", "feature_std"):
                    if fld in d:
                        d[fld] = tuple(map(float, d[fld]))
                for wfld in (
                    "w_empty_open",
                    "w_nonempty_close",
                    "w_empty_single_cond",
                    "w_nonempty_single_cond",
                ):
                    if d.get(wfld) is not None:
                        d[wfld] = tuple(map(float, d[wfld]))
                mod = LengthRiskSliceModel(**d)
            else:
                raise TypeError(f"unexpected length risk model {type(v)!r}")
            norm_lrm[gk] = mod
            ser_lrm[f"{gk[0]}:{gk[1]}"] = mod
        object.__setattr__(self, "length_risk_models", ser_lrm)
        object.__setattr__(self, "_lrm_map", norm_lrm)
        object.__setattr__(
            self,
            "witness_hit_rates",
            {str(k): max(0.05, min(1.0, float(v))) for k, v in self.witness_hit_rates.items()},
        )

    def _group_stats_for(
        self,
        g: ActionSpec,
        mean_s0_tok: float,
        full_tok_ratio: float,
    ) -> GroupRiskStats:
        key = (g.kind, g.tier)
        lrm = self._lrm_map.get(key)
        if lrm is not None:
            return lrm.predict(g.tokens, mean_s0_tok, full_tok_ratio, len(g.members))
        return self._risk_map.get(key, COLD_START_GROUP_RISK_STATS[key])

    def _bucket_posteriors(
        self,
        b_name: str,
        part: tuple[str, ...],
        cursor: int,
        state,
        catalog,
        tier_w: dict[str, float],
        high_tiers: set[str],
    ) -> tuple[float, float, float, int]:
        """Unbiased bucket posteriors combining probes, S0 items, and closed group evidence."""
        if not self.enable_groups:
            return super()._bucket_posteriors(
                b_name, part, cursor, state, catalog, tier_w, high_tiers
            )
        probe_set = state.memory.get("probe_sample_ids") or frozenset()
        sel_rec = state.memory.get("partition_selection")
        p_global = (
            float(sel_rec.global_posterior_rate)
            if sel_rec is not None
            else self.default_prevalence
        )
        post_init = state.memory.get("partition_posteriors") or {}
        if not probe_set and b_name in post_init:
            p_global = float(post_init[b_name])

        w_tail = 0.0
        s_tail = 0.0
        recent_nonprobe: list[tuple[float, float]] = []
        n_high_obs = 0
        w_all = 0.0
        s_all = 0.0

        for idx, cid in enumerate(part):
            d = state.decisions[cid]
            if d.probability is None or not d.dependencies:
                continue
            if d.source == "S0":
                t_obs = catalog.actions[d.dependencies[0]].tier
                if t_obs in high_tiers:
                    n_high_obs += 1
                wt = tier_w.get(t_obs, 0.5)
                prob = float(d.probability)
                w_all += wt
                s_all += wt * prob
                if cid in probe_set:
                    mul = 1.0 if idx >= cursor else 0.5
                    w_tail += mul * wt
                    s_tail += mul * wt * prob
                elif (not self.unified_s0_posteriors) or idx < cursor:
                    recent_nonprobe.append((wt, prob))
            elif d.source in ("S1:closed", "S2:closed"):
                # Include closed group slots alongside opened S0 verifications in `recent_nonprobe`
                # with Bayes false-close posterior `P(Y=1 | closed)`, while keeping `w_tail/s_tail`
                # strictly restricted to uniform random `probe_set` items.
                g_act = catalog.actions[d.dependencies[0]]
                t_obs = g_act.tier
                base_st = self._risk_map.get((g_act.kind, t_obs))
                nc_rate = base_st.nonempty_close_rate if base_st is not None else 0.15
                p_fc = (p_global * nc_rate) / max(1e-6, 1.0 - p_global * (1.0 - nc_rate))
                wt = tier_w.get(t_obs, 0.5) * max(0.25, 1.0 - nc_rate)
                w_all += wt
                s_all += wt * p_fc
                recent_nonprobe.append((wt, p_fc))

        pi_tail = (self.prior_strength * p_global + s_tail) / (self.prior_strength + w_tail)
        pi_tail = max(1e-5, min(1.0 - 1e-5, pi_tail))

        win = self.frontier_window if self.unified_s0_posteriors else max(self.frontier_window, 64)
        rec_slice = recent_nonprobe[-win:]
        w_front = w_tail + fsum(w for w, _ in rec_slice)
        s_front = s_tail + fsum(w * p for w, p in rec_slice)
        pi_front = (self.prior_strength * p_global + s_front) / (self.prior_strength + w_front)
        pi_front = max(1e-5, min(1.0 - 1e-5, pi_front))

        p_ref = max(pi_front, pi_tail)
        denom_ucb = self.prior_strength + w_all + 1.0
        pi_ucb = min(
            1.0 - 1e-5,
            p_ref
            + self.ucb_z * sqrt(p_ref * (1.0 - p_ref) / denom_ucb)
            + 1.0 / (denom_ucb + 1.0),
        )
        return pi_front, pi_tail, pi_ucb, n_high_obs

    def _contained_groups_index(self, state, catalog) -> dict[tuple[str, str, str, int], tuple[ActionSpec, ...]]:
        """Cache legal partition-contained whole groups ordered along bucket candidate rank."""
        sig = (
            id(state.partitions),
            sum(len(v) for v in catalog.groups.values()),
        )
        cached = state.memory.get("_vnext_grp_index")
        if cached is not None and cached[0] == sig:
            return cached[1]
        out: dict[tuple[str, str, str, int], tuple[ActionSpec, ...]] = {}
        for b_name, part in state.partitions.items():
            if len(part) < self.min_fresh:
                continue
            pos_map = {cid: idx for idx, cid in enumerate(part)}
            b_set = set(part)
            for t in self.tiers:
                for kind in self.group_structures:
                    for k in self.group_sizes:
                        raw_gs = catalog.groups.get((t, kind, k), ())
                        if not raw_gs:
                            continue
                        contained: list[tuple[float, int, ActionSpec]] = []
                        used_cids: set[str] = set()
                        # Assemble non-overlapping whole groups strictly contained in `part`
                        cand_gs = [
                            g
                            for g in raw_gs
                            if len(g.members) >= self.min_fresh
                            and b_set.issuperset(g.members)
                            and catalog.is_action_unlocked(g)
                        ]
                        # Order by frontier position in `part` before greedy disjoint assembly
                        cand_gs.sort(
                            key=lambda g: (
                                min(pos_map[m] for m in g.members),
                                fsum(pos_map[m] for m in g.members) / len(g.members),
                                g.key,
                            )
                        )
                        for order_i, g in enumerate(cand_gs):
                            if used_cids.isdisjoint(g.members):
                                used_cids.update(g.members)
                                contained.append((min(pos_map[m] for m in g.members), order_i, g))
                        if contained:
                            out[b_name, t, kind, k] = tuple(g for _p, _i, g in contained)
        state.memory["_vnext_grp_index"] = (sig, out)
        return out

    def _realized_slice_fallback(
        self,
        b_name: str,
        tier: str,
        kind: str,
        k: int,
        all_groups: tuple[ActionSpec, ...],
        state,
        catalog,
    ) -> tuple[int, float] | None:
        cache = state.memory.setdefault("_vnext_grp_fb_obs", {})
        ck = (b_name, tier, kind, k)
        prev_entry = cache.get(ck)
        paid_cnt_total = len(catalog.paid)
        if prev_entry is not None and prev_entry[0] == paid_cnt_total:
            return prev_entry[1]
        paid_gs = [g for g in all_groups if g.key in catalog.paid]
        if not paid_gs:
            res = None
        else:
            fb_c = 0.0
            base_c = 0.0
            for g in paid_gs:
                fb_keys = state.fallbacks.get(g.key, ())
                fb_c += fsum(
                    catalog.price(catalog.actions[fk]) for fk in fb_keys if fk in catalog.actions
                )
                base_c += fsum(
                    catalog.price(catalog.point[tier, m])
                    for m in g.members
                    if state.decisions[m].source != "rule"
                )
            res = (
                (len(paid_gs), min(1.0, max(0.0, fb_c / base_c)))
                if base_c > 1e-12
                else None
            )
        cache[ck] = (paid_cnt_total, res)
        return res

    def _evaluate_and_step_pilots(
        self,
        mu_disc: float,
        lam_hint: float,
        feas: ActionFeasibility,
        wave_cap: int,
        state,
        catalog,
        contract,
    ) -> Proposal | None:
        """Complete paired S0 checks on any active group pilot and evaluate survival/exit."""
        pilots: dict = state.memory.get("_vnext_grp_pilots")
        if not pilots:
            return None
        pilot_keys_log: set[str] = state.memory.setdefault("pilot_action_keys", set())
        pending_pilot_s0: list[tuple[str, ActionSpec]] = []

        for sk, p_info in pilots.items():
            if p_info.get("evaluated"):
                continue
            g_keys: tuple[str, ...] = p_info["group_keys"]
            if not all(gk in catalog.paid for gk in g_keys):
                continue
            b_name, tier, kind, k = sk
            need_s0: list[ActionSpec] = []
            for gk in g_keys:
                g_act = catalog.actions[gk]
                for cid in g_act.members:
                    d_c = state.decisions[cid]
                    if d_c.source in ("S1:closed", "S2:closed"):
                        pt = catalog.point.get((tier, cid))
                        if pt is not None and pt.key not in catalog.paid and pt.key not in state.requested:
                            need_s0.append(pt)
            if need_s0:
                for pt in need_s0:
                    pending_pilot_s0.append((f"group_pilot_s0/{b_name}/{tier}/{kind}/k{k}", pt))
                continue

            # All pilot groups and their paired member S0 checks are now settled: evaluate survival
            p_info["evaluated"] = True
            c_s0_base = 0.0
            c_grp_real = 0.0
            disagree_loss = 0.0
            for gk in g_keys:
                g_act = catalog.actions[gk]
                fb_set = set(state.fallbacks.get(gk, ()))
                c_grp_real += catalog.price(g_act) + fsum(
                    catalog.price(catalog.actions[fk]) for fk in fb_set if fk in catalog.actions
                )
                for cid in g_act.members:
                    pt = catalog.point[tier, cid]
                    c_s0_base += catalog.price(pt)
                    if pt.key not in fb_set:
                        d_c = state.decisions[cid]
                        if d_c.source == "S0" and d_c.probability is not None:
                            g_miss = contract.gain(float(d_c.probability)) - mu_disc
                            if g_miss > 0.0:
                                disagree_loss += g_miss
            eff_lam = max(lam_hint, 1e-4)
            net_v = -disagree_loss + eff_lam * (c_s0_base - c_grp_real)
            p_info["c_s0_base"] = c_s0_base
            p_info["c_grp_real"] = c_grp_real
            p_info["disagree_loss"] = disagree_loss
            # Exit slice if realized group+fallback cost fails to save vs S0 (unless 0 disagreement
            # and strict cost tie) or if observed missed-positive loss outweighs cost savings.
            if c_grp_real >= 0.98 * c_s0_base and disagree_loss >= 0.0:
                p_info["exited"] = True
            elif disagree_loss > 0.0 and net_v < -1e-9:
                p_info["exited"] = True

        if not pending_pilot_s0:
            return None

        chosen_s0: list[ActionSpec] = []
        lead_reason = pending_pilot_s0[0][0]
        rem_b = state.available
        seen_k: set[str] = set()
        for r_lbl, pt in pending_pilot_s0:
            if len(chosen_s0) >= wave_cap:
                break
            if pt.key in seen_k:
                continue
            res = feas.check(pt, state, catalog, contract, available=rem_b)
            if res.feasible:
                chosen_s0.append(pt)
                seen_k.add(pt.key)
                pilot_keys_log.add(pt.key)
                rem_b -= res.immediate_cost + res.commit_cost
        if not chosen_s0:
            # Budget too tight to finish pilot S0 verification: mark unverified pilots evaluated
            for p_info in pilots.values():
                if not p_info.get("evaluated") and all(
                    gk in catalog.paid for gk in p_info["group_keys"]
                ):
                    p_info["evaluated"] = True
            return None
        tot_c = fsum(catalog.estimate(a) for a in chosen_s0)
        pl = Plan(lead_reason, tot_c, step_gain=0.0, step_cost=tot_c)
        return Proposal(tuple(chosen_s0), lead_reason, pl)

    def _estimate_group_action(
        self,
        g: ActionSpec,
        fresh_cids: list[str],
        pi_b: float,
        mu_disc: float,
        obs_fb: tuple[int, float] | None,
        state,
        catalog,
        contract,
    ) -> tuple[float, float, float, float, float] | None:
        """Return `(c_grp_total, u_grp_total, c_s0_ref, u_s0_ref, min_fresh_s0)` for group `g`."""
        m = len(g.members)
        m_f = len(fresh_cids)
        if m_f < self.min_fresh:
            return None
        t = g.tier
        fresh_pts = [catalog.point[t, cid] for cid in fresh_cids]
        c_s0_list = [catalog.estimate(pt) for pt in fresh_pts]
        c_s0_ref = fsum(c_s0_list)
        if c_s0_ref <= 1e-12:
            return None
        min_fresh_s0 = min(c_s0_list)
        fresh_tok_sum = sum(pt.tokens for pt in fresh_pts)
        if self.tok_ratio_cap is not None and fresh_tok_sum > 0:
            if (float(g.tokens) / float(fresh_tok_sum)) > self.tok_ratio_cap + 1e-12:
                return None

        all_pts = [catalog.point[t, cid] for cid in g.members]
        all_tok_sum = max(1, sum(pt.tokens for pt in all_pts))
        mean_s0_tok = float(all_tok_sum) / float(m)
        full_tok_ratio = float(g.tokens) / float(all_tok_sum)
        st = self._group_stats_for(g, mean_s0_tok, full_tok_ratio)

        # Empty-group probability across all group members (paid low-prob S0 or bucket pi_b)
        member_ps = [
            float(state.decisions[cid].probability)
            if state.decisions[cid].source in ("S0", "rule")
            and state.decisions[cid].probability is not None
            else pi_b
            for cid in g.members
        ]
        q_empty = prod(max(0.0, min(1.0, 1.0 - px)) for px in member_ps)
        q_nonempty = 1.0 - q_empty

        if g.kind == "S1":
            f_prior = q_empty * st.empty_open_rate + q_nonempty
        else:
            empty_exp = max(0.0, st.empty_open_rate - st.empty_single_rate)
            empty_frac = st.empty_single_rate * (1.0 / m) + empty_exp
            nonempty_frac = st.nonempty_single_rate * (1.0 / m) + (1.0 - st.nonempty_single_rate)
            f_prior = q_empty * empty_frac + q_nonempty * nonempty_frac

        if obs_fb is not None:
            n_paid_g, f_obs = obs_fb
            f_hat = (self.prior_groups * f_prior + n_paid_g * f_obs) / (
                self.prior_groups + n_paid_g
            )
        else:
            f_hat = f_prior
        f_hat = max(0.0, min(1.0, f_hat))

        c_grp_imm = catalog.estimate(g)
        c_grp_total = c_grp_imm + f_hat * c_s0_ref

        # Same-tier S0 reference utility vs Group expected utility on the `m_f` fresh items
        tpr, fpr = self.signal_rates.get(t, (0.85, 0.15))
        r_tp, l_fp, l_fn = contract.weights
        a_m = max(0.0, float(r_tp + l_fn) - mu_disc)
        f_m = float(l_fp) + mu_disc
        p = pi_b
        q = 1.0 - p
        b1_s0 = p * tpr * a_m - q * fpr * f_m
        b0_s0 = p * (1.0 - tpr) * a_m - q * (1.0 - fpr) * f_m
        u_s0_item = max(0.0, b1_s0) + max(0.0, b0_s0)
        u_s0_ref = float(m_f) * u_s0_item
        if u_s0_ref <= 1e-15:
            return c_grp_total, 0.0, c_s0_ref, 0.0, min_fresh_s0

        e_pos_cond = max(1.0, (m * p) / max(q_nonempty, 1e-6))
        # `st.nonempty_close_rate` is calibrated at single-positive (`npos == 1`) sparsity `q_1`;
        # a group with `e_pos_cond` expected positives closes falsely with `q_1 ** e_pos_cond`.
        nc_eff = min(1.0, max(0.0, st.nonempty_close_rate ** min(e_pos_cond, 4.0)))
        if g.kind == "S1":
            keep_tp = max(0.0, 1.0 - nc_eff)
            q_others_emp = (1.0 - p) ** max(1, m - 1)
            reach_neg = q_others_emp * st.empty_open_rate + (1.0 - q_others_emp) * keep_tp
        else:
            hit_w = self.witness_hit_rates.get(t, 0.80)
            ns_eff = min(max(0.0, 1.0 - nc_eff), st.nonempty_single_rate)
            full_exp_ne = max(0.0, 1.0 - nc_eff - ns_eff)
            keep_tp = full_exp_ne + ns_eff * min(1.0, hit_w / e_pos_cond)
            q_others_emp = (1.0 - p) ** max(1, m - 1)
            open_neg_emp = max(0.0, st.empty_open_rate - st.empty_single_rate) + (
                st.empty_single_rate / m
            )
            open_neg_ne = full_exp_ne + ns_eff * max(0.0, 1.0 - hit_w) / max(
                1, m - 1
            )
            reach_neg = q_others_emp * open_neg_emp + (1.0 - q_others_emp) * open_neg_ne

        b1_grp = p * keep_tp * tpr * a_m - q * reach_neg * fpr * f_m
        b0_grp = (
            max(0.0, p * keep_tp * (1.0 - tpr) * a_m - q * reach_neg * (1.0 - fpr) * f_m)
            if b0_s0 > 0.0
            else 0.0
        )
        u_grp_item = max(0.0, b1_grp) + b0_grp
        u_grp_total = float(m_f) * u_grp_item
        return c_grp_total, u_grp_total, c_s0_ref, u_s0_ref, min_fresh_s0

    def propose_wave(self, state, catalog, contract) -> Proposal:
        if not self.enable_groups:
            return super().propose_wave(state, catalog, contract)
        if contract.limit == 0:
            return Proposal(reason="zero limit")

        base_cap = (
            max(int(self.max_actions_per_wave), max(self.adaptive_wave_sizes))
            if self.adaptive_wave_sizes
            else int(self.max_actions_per_wave)
        )
        wave_cap = min(base_cap, int(contract.wave_size))
        feas = getattr(state, "feasibility", None) or ActionFeasibility()
        avail = state.available
        avail_tol = avail + 1e-12
        gamma_global = self._tail_guard_factor(state, catalog)
        avail_guarded = max(0.0, avail - self._pending_guard_reserve(state, catalog, gamma_global))
        tier_w, high_tiers = self._tier_weights()
        tier_ranks = {t: i for i, t in enumerate(self.tiers)}

        topk_info = (
            _wave_topk_cache(state, contract)
            if (contract.limit is not None and len(state.returned) >= contract.limit)
            else None
        )
        mu_disc = topk_info["kth_gain"] if topk_info is not None else 0.0
        run_g = topk_info["runner_up"] if topk_info is not None else 0.0
        incumbents_set = topk_info["incumbents"] if topk_info is not None else frozenset()

        # 0. Complete paired S0 checks on any active group pilot first
        last_lam = float(state.memory.get("_vnext_last_lam", 0.0))
        pilot_s0_prop = self._evaluate_and_step_pilots(
            mu_disc, last_lam, feas, wave_cap, state, catalog, contract
        )
        if pilot_s0_prop is not None:
            if self.tail_guard_mode != "none" and pilot_s0_prop.actions:
                p_acts = list(pilot_s0_prop.actions)
                p_costs = [float(catalog.estimate(a)) for a in p_acts]
                p_acts, _pg, p_tot_c = self._enforce_tail_guard(
                    p_acts, [0.0] * len(p_acts), p_costs, [0.0] * len(p_acts), state, catalog, avail_guarded
                )
                if not p_acts:
                    return Proposal(reason="budget guard stop")
                return Proposal(tuple(p_acts), pilot_s0_prop.reason, Plan(pilot_s0_prop.reason, p_tot_c))
            return pilot_s0_prop

        any_unjudged = False
        any_affordable_unjudged = False
        if self.incremental_index:
            cid_to_bucket, bucket_pi_map, bucket_states = self._collect_bucket_states_incremental(
                state,
                catalog,
                tier_w,
                high_tiers,
                wave_cap,
                include_closed_groups=True,
                unified_s0=bool(self.unified_s0_posteriors),
            )
            upgrade_actions, knapsack_slices, pair_caps = (
                self._collect_upgrade_candidates_incremental(
                    state,
                    catalog,
                    contract,
                    tier_ranks,
                    cid_to_bucket,
                    bucket_pi_map,
                    incumbents_set,
                    mu_disc,
                    run_g,
                    avail_tol,
                    wave_cap,
                )
            )
        else:
            cursor_cache = state.memory.get("_vnext_cursors")
            if cursor_cache is None or cursor_cache[0] != id(state.partitions):
                cursor_cache = (id(state.partitions), {b: 0 for b in state.partitions})
                state.memory["_vnext_cursors"] = cursor_cache
            cursors: dict[str, int] = cursor_cache[1]

            cid_to_bucket = {}
            bucket_pi_map = {}
            bucket_states = []

            for b_idx, (b_name, part) in enumerate(state.partitions.items()):
                for c_id in part:
                    cid_to_bucket[c_id] = b_name
                cur = cursors.get(b_name, 0)
                n_part = len(part)
                while cur < n_part and state.decisions[part[cur]].source != "prior":
                    cur += 1
                cursors[b_name] = cur
                pi_front, pi_tail, pi_ucb, n_high_obs = self._bucket_posteriors(
                    b_name, part, cur, state, catalog, tier_w, high_tiers
                )
                bucket_pi_map[b_name] = pi_front
                rem_cids = (
                    [cid for cid in part[cur:] if state.decisions[cid].source == "prior"]
                    if cur < n_part
                    else []
                )
                bucket_states.append(
                    (b_idx, b_name, part, cur, rem_cids, pi_front, pi_tail, pi_ucb, n_high_obs)
                )

            # 1. Cross-tier S0 escalation candidates on already-paid S0 items
            upgrade_actions = []
            knapsack_slices = []
            pair_caps = {}

            if self.escalation_valuer is not None:
                casc_meta = self._cascade_bonus_cache(state, catalog, contract)
                pi_cal_by_low: dict[str, float] = {
                    low_k: rows_k[0][2] for low_k, rows_k in casc_meta.items() if rows_k
                }
                s0_cids = state.memory.get("_vnext_paid_s0")
                if s0_cids is None or s0_cids[0] != len(catalog.paid):
                    seen_s0: dict[str, str] = {}
                    for k_paid in catalog.paid:
                        act_p = catalog.actions[k_paid]
                        if act_p.kind == "S0":
                            cid_p = act_p.members[0]
                            d_p = state.decisions[cid_p]
                            if d_p.source == "S0" and d_p.dependencies:
                                seen_s0[cid_p] = catalog.actions[d_p.dependencies[0]].tier
                    s0_cids = (len(catalog.paid), seen_s0)
                    state.memory["_vnext_paid_s0"] = s0_cids
                seen_s0 = s0_cids[1]

                r_tp_w, l_fp_w, l_fn_w = contract.weights
                a_pos_w = float(r_tp_w + l_fn_w)
                f_neg_w = float(l_fp_w)
                grouped_ups: dict[tuple, list[tuple[float, str, ActionSpec]]] = {}
                grouped_gain: dict[tuple, float] = {}

                for cid, prev_t in seen_s0.items():
                    prev_r = tier_ranks.get(prev_t, -1)
                    if prev_r < 0 or prev_r >= len(self.tiers) - 1:
                        continue
                    d_cur = state.decisions[cid]
                    if d_cur.probability is None:
                        continue
                    p_low = float(d_cur.probability)
                    is_inc = cid in incumbents_set
                    mu_val = run_g if is_inc else mu_disc
                    adm_l = (p_low * a_pos_w - (1.0 - p_low) * f_neg_w - mu_val) >= -1e-15
                    b_for_cid = cid_to_bucket.get(cid, "")
                    pi_b_cid = bucket_pi_map.get(b_for_cid, self.default_prevalence)
                    pi_cal = pi_cal_by_low.get(prev_t, pi_b_cid)

                    for tgt_t in self.tiers[prev_r + 1 :]:
                        act_u = catalog.point.get((tgt_t, cid))
                        if act_u is None or act_u.key in state.requested or act_u.key in catalog.paid:
                            continue
                        c_u = catalog.estimate(act_u)
                        if c_u > avail_tol:
                            continue
                        if self.enforce_upgrade_break_even:
                            cap = pair_caps.get((prev_t, tgt_t))
                            if cap is None:
                                cap = self._pair_upgrade_allowance(prev_t, tgt_t, state, catalog)
                                pair_caps[prev_t, tgt_t] = cap
                            if c_u >= cap - 1e-12:
                                continue
                        b_obj = self.escalation_valuer._lookup_bin(prev_t, tgt_t, p_low)
                        if b_obj is None:
                            continue
                        gk = (prev_t, tgt_t, b_for_cid, id(b_obj), adm_l, is_inc)
                        sg = grouped_gain.get(gk)
                        if sg is None:
                            sg = _prevalence_adjusted_bin_delta(
                                b_obj, p_low, pi_b_cid, pi_cal, contract, mu_val
                            )
                            grouped_gain[gk] = sg
                        if sg > 1e-15:
                            grouped_ups.setdefault(gk, []).append((c_u, cid, act_u))

                for gk, items_u in grouped_ups.items():
                    sg = grouped_gain[gk]
                    mean_cu = fsum(x[0] for x in items_u) / len(items_u)
                    knapsack_slices.append((sg / max(mean_cu, 1e-12), fsum(x[0] for x in items_u)))
                    top_u = (
                        items_u
                        if len(items_u) <= wave_cap
                        else heapq.nsmallest(wave_cap, items_u, key=lambda x: (x[0], x[1]))
                    )
                    for rank_idx, (c_u, _cid, act_u) in enumerate(top_u):
                        upgrade_actions.append(
                            (
                                sg / max(c_u, 1e-12),
                                sg,
                                c_u,
                                rank_idx,
                                act_u,
                                f"upgrade/{gk[0]}->{gk[1]}",
                            )
                        )

        # 2. Per-bucket joint (S0, Cascade-S0, S1, S2) Pareto frontier construction
        grp_index = self._contained_groups_index(state, catalog)
        grp_cursors: dict[tuple[str, str, str, int], int] = state.memory.setdefault(
            "_vnext_grp_cursors", {}
        )
        pilots_map: dict = state.memory.setdefault("_vnext_grp_pilots", {})

        bucket_plans: list[
            tuple[
                int,
                str,
                list[str],
                int,
                float,
                float,
                float,
                int,
                list[tuple[tuple, float, float, float, float]],
                list[tuple[tuple, float, float, float, float]],
                dict[tuple[str, str, int], tuple[list[tuple[ActionSpec, list[str], float, float, float]], int, float]],
            ]
        ] = []

        for (
            b_idx,
            b_name,
            _part,
            _cur,
            rem_cids,
            pi_front,
            pi_tail,
            pi_ucb,
            n_high_obs,
        ) in bucket_states:
            if not rem_cids:
                continue
            any_unjudged = True
            front_cids = rem_cids[:wave_cap]

            tier_unit_costs: dict[str, float] = {}
            for t in self.tiers:
                aff_costs = [
                    catalog.estimate(catalog.point[t, cid])
                    for cid in front_cids
                    if (t, cid) in catalog.point
                    and catalog.point[t, cid].key not in state.requested
                    and catalog.estimate(catalog.point[t, cid]) <= avail_tol
                ]
                if aff_costs:
                    any_affordable_unjudged = True
                    tier_unit_costs[t] = fsum(aff_costs) / len(aff_costs)

            s0_raw_plans: list[tuple[tuple, float, float, float, float]] = []
            for t in self.tiers:
                if t not in tier_unit_costs:
                    continue
                c_dir = tier_unit_costs[t]
                g_dir = self._single_discovery_gain(pi_front, t, mu_disc, contract)
                if g_dir <= 1e-15:
                    continue
                s0_raw_plans.append((("S0", t, 1, "direct"), c_dir, g_dir, c_dir, g_dir))
                c_plan, g_plan = self._expected_cascade_plan(
                    t, pi_front, mu_disc, c_dir, g_dir, tier_unit_costs, state, catalog, contract
                )
                if c_plan > c_dir + 1e-12 and g_plan > g_dir + 1e-15:
                    s0_raw_plans.append((("S0", t, 1, "cascade"), c_plan, g_plan, c_dir, g_dir))

            joint_raw_plans = list(s0_raw_plans)
            slice_group_evals: dict[
                tuple[str, str, int],
                tuple[list[tuple[ActionSpec, list[str], float, float, float]], int, float],
            ] = {}

            for t in self.tiers:
                for kind in self.group_structures:
                    for k in self.group_sizes:
                        sk = (b_name, t, kind, k)
                        p_st = pilots_map.get(sk)
                        if p_st is not None and p_st.get("exited"):
                            continue
                        all_gs = grp_index.get(sk)
                        if not all_gs:
                            continue
                        g_cur = grp_cursors.get(sk, 0)
                        n_all_gs = len(all_gs)
                        while g_cur < n_all_gs:
                            g_cand = all_gs[g_cur]
                            if g_cand.key in state.requested or g_cand.key in catalog.paid:
                                g_cur += 1
                                continue
                            f_chk = [
                                m
                                for m in g_cand.members
                                if state.decisions[m].source == "prior"
                                and catalog.point[t, m].key not in catalog.paid
                                and catalog.point[t, m].key not in state.pending
                            ]
                            if len(f_chk) < self.min_fresh:
                                g_cur += 1
                                continue
                            break
                        grp_cursors[sk] = g_cur
                        if g_cur >= n_all_gs:
                            continue

                        obs_fb = self._realized_slice_fallback(
                            b_name, t, kind, k, all_gs, state, catalog
                        )
                        n_paid_slice = obs_fb[0] if obs_fb is not None else 0

                        # Scan remaining viable groups up to needed window + count total remaining
                        viable_evals: list[tuple[ActionSpec, list[str], float, float, float]] = []
                        n_viable_rem = 0
                        grp_imm_sum = 0.0
                        s0_ref_sum = 0.0
                        grp_tot_sum = 0.0
                        u_grp_sum = 0.0
                        u_s0_sum = 0.0
                        m_fresh_sum = 0

                        for g_cand in all_gs[g_cur:]:
                            if g_cand.key in state.requested or g_cand.key in catalog.paid:
                                continue
                            fresh_m = [
                                m
                                for m in g_cand.members
                                if state.decisions[m].source == "prior"
                                and catalog.point[t, m].key not in catalog.paid
                                and catalog.point[t, m].key not in state.pending
                            ]
                            if len(fresh_m) < self.min_fresh:
                                continue
                            if kind == "S1" and any(
                                catalog.point[t, m].key in catalog.paid
                                and (state.decisions[m].probability or 0.0) >= feas.positive
                                and contract.gain(state.decisions[m].probability or 0.0) >= 0.0
                                for m in g_cand.members
                            ):
                                continue
                            n_viable_rem += 1
                            if len(viable_evals) < max(self.max_groups_per_wave, 8):
                                est_g = self._estimate_group_action(
                                    g_cand,
                                    fresh_m,
                                    pi_front,
                                    mu_disc,
                                    obs_fb,
                                    state,
                                    catalog,
                                    contract,
                                )
                                if est_g is None:
                                    continue
                                c_gt, u_gt, c_s0r, u_s0r, min_fs0 = est_g
                                c_imm_g = catalog.estimate(g_cand)
                                min_req = c_imm_g + min_fs0
                                if min_req <= avail_tol:
                                    any_affordable_unjudged = True
                                    viable_evals.append((g_cand, fresh_m, c_gt, u_gt, min_req))
                                    grp_imm_sum += c_imm_g
                                    s0_ref_sum += c_s0r
                                    grp_tot_sum += c_gt
                                    u_grp_sum += u_gt
                                    u_s0_sum += u_s0r
                                    m_fresh_sum += len(fresh_m)

                        if not viable_evals or m_fresh_sum <= 0:
                            continue

                        n_ev = float(len(viable_evals))
                        mean_c_gt = grp_tot_sum / n_ev
                        mean_c_s0 = s0_ref_sum / n_ev
                        mean_u_gt = u_grp_sum / n_ev
                        mean_u_s0 = u_s0_sum / n_ev
                        mean_imm = grp_imm_sum / n_ev

                        # Pre-screen (active in A2.2 / A2.3; disabled in A2.1)
                        if self.enable_prescreen:
                            if n_paid_slice == 0 and n_viable_rem < self.min_groups_no_pilot:
                                continue
                            saves_cost = mean_c_gt < mean_c_s0 - 1e-12
                            gains_qual = mean_u_gt > mean_u_s0 + 1e-15
                            if not saves_cost and not gains_qual:
                                continue
                            if sk not in pilots_map and n_viable_rem >= self.min_groups_for_pilot:
                                pilot_spent = fsum(
                                    catalog.price(catalog.actions[pk])
                                    for pk in state.memory.get("pilot_action_keys", ())
                                    if pk in catalog.paid
                                )
                                n_p = min(self.pilot_groups, n_viable_rem)
                                c_pilot_full = float(n_p) * (mean_imm + mean_c_s0)
                                if isfinite(contract.budget) and contract.budget > 0.0:
                                    if (
                                        pilot_spent + c_pilot_full
                                        > self.max_pilot_budget_fraction * contract.budget + 1e-12
                                    ):
                                        if n_p > 1:
                                            n_p = 1
                                            c_pilot_full = mean_imm + mean_c_s0
                                        if (
                                            pilot_spent + c_pilot_full
                                            > self.max_pilot_budget_fraction * contract.budget + 1e-12
                                        ):
                                            continue
                                pilot_ovh = float(n_p) * mean_imm
                                avail_after_p = max(0.0, avail - c_pilot_full)
                                post_n = min(
                                    float(max(0, n_viable_rem - n_p)),
                                    avail_after_p / max(mean_c_gt, 1e-9),
                                )
                                exp_total_save = post_n * max(0.0, mean_c_s0 - mean_c_gt)
                                if exp_total_save <= pilot_ovh and not gains_qual:
                                    continue

                        c_per_item = grp_tot_sum / float(m_fresh_sum)
                        u_per_item = u_grp_sum / float(m_fresh_sum)
                        if u_per_item > 1e-15 and c_per_item > 1e-12:
                            joint_raw_plans.append(
                                ((kind, t, k, "group"), c_per_item, u_per_item, c_per_item, u_per_item)
                            )
                            slice_group_evals[t, kind, k] = (viable_evals, n_viable_rem, mean_imm)

            if not joint_raw_plans:
                continue

            s0_hull = _pareto_plan_hull(s0_raw_plans)
            joint_hull = _pareto_plan_hull(joint_raw_plans)
            bucket_plans.append(
                (
                    b_idx,
                    b_name,
                    front_cids,
                    len(rem_cids),
                    pi_front,
                    pi_tail,
                    pi_ucb,
                    n_high_obs,
                    joint_hull,
                    s0_hull,
                    slice_group_evals,
                )
            )

            if joint_hull:
                if contract.limit is None:
                    n_vol = float(len(rem_cids))
                else:
                    k_need = max(
                        float(wave_cap), float(contract.limit - len(state.returned) + wave_cap)
                    )
                    n_vol = min(float(len(rem_cids)), k_need / max(pi_tail, 0.02))
                prev_c = 0.0
                prev_g = 0.0
                for _pid, c_p, g_p, _cs, _gs in joint_hull:
                    dc = c_p - prev_c
                    dg = g_p - prev_g
                    if dc > 1e-12 and dg > 1e-15:
                        knapsack_slices.append((dg / dc, n_vol * dc))
                    prev_c, prev_g = c_p, g_p

        if not any_unjudged and not upgrade_actions:
            return Proposal(reason="complete")
        if not any_affordable_unjudged and not upgrade_actions:
            return Proposal(reason="budget exhausted" if any_unjudged else "complete")

        # 3. Endogenous budget shadow price `lambda_t`
        knapsack_slices.sort(key=lambda item: -item[0])
        acc_cost = 0.0
        lam_t = 0.0
        for slope, slice_cost in knapsack_slices:
            if acc_cost + slice_cost > avail + 1e-12:
                lam_t = slope
                break
            acc_cost += slice_cost
        state.memory["_vnext_last_lam"] = lam_t
        eff_lam = (
            lam_t * (1.0 + 1e-6)
            if self.knapsack_tie_mode == "prefer_lower"
            else lam_t * (1.0 - 1e-6)
        )

        # 4. Select Pareto-optimal plan per bucket under `lambda_t` and assemble wave pool
        # Pool entry: (priority_roi, step_gain, -step_cost, -b_idx, -a_idx, ActionSpec, label, plan_cost_budget, min_req)
        wave_pool: list[
            tuple[float, float, float, int, int, ActionSpec, str, float, float]
        ] = []
        pilot_keys_log: set[str] = state.memory.setdefault("pilot_action_keys", set())

        for sg_roi, sg, c_u, rank_idx, act_u, label_u in upgrade_actions:
            wave_pool.append((sg_roi, sg, -c_u, 0, -rank_idx, act_u, label_u, c_u, c_u))

        for (
            b_idx,
            b_name,
            front_cids,
            _n_rem,
            _pi_f,
            _pi_t,
            _pi_ucb,
            _n_hi,
            joint_hull,
            s0_hull,
            slice_group_evals,
        ) in bucket_plans:
            if not joint_hull:
                continue
            best_pt = max(
                joint_hull,
                key=lambda pt: (pt[2] - eff_lam * pt[1], -pt[1], pt[2]),
            )
            plan_id, c_plan, g_plan, c_step_u, g_step_u = best_pt
            p_kind, p_tier, p_k, _p_mode = plan_id

            if p_kind in ("S1", "S2") and (p_tier, p_kind, p_k) in slice_group_evals:
                viable_evals, n_viable_rem, mean_imm = slice_group_evals[p_tier, p_kind, p_k]
                sk = (b_name, p_tier, p_kind, p_k)
                # Final shadow-price pilot amortization check in A2.2 / A2.3
                use_group_plan = True
                if (
                    self.enable_prescreen
                    and sk not in pilots_map
                    and n_viable_rem >= self.min_groups_for_pilot
                    and s0_hull
                ):
                    best_s0_pt = max(
                        s0_hull,
                        key=lambda pt: (pt[2] - eff_lam * pt[1], -pt[1], pt[2]),
                    )
                    s0_surplus = best_s0_pt[2] - eff_lam * best_s0_pt[1]
                    grp_surplus = g_plan - eff_lam * c_plan
                    n_p = min(self.pilot_groups, n_viable_rem)
                    if isfinite(contract.budget) and contract.budget > 0.0:
                        pilot_spent = fsum(
                            catalog.price(catalog.actions[pk])
                            for pk in pilot_keys_log
                            if pk in catalog.paid
                        )
                        if (
                            pilot_spent + float(n_p) * (mean_imm + best_s0_pt[1] * p_k)
                            > self.max_pilot_budget_fraction * contract.budget + 1e-12
                        ):
                            n_p = 1
                    avail_after_p = max(0.0, avail - float(n_p) * (mean_imm + c_plan * p_k))
                    post_items = min(
                        float(max(0, (n_viable_rem - n_p) * p_k)),
                        avail_after_p / max(c_plan, 1e-9),
                    )
                    if post_items * (grp_surplus - s0_surplus) <= eff_lam * float(n_p) * mean_imm:
                        use_group_plan = False

                if use_group_plan:
                    bucket_roi = g_plan / max(c_plan, 1e-12)
                    # Launch bounded paired pilot first if slice is large enough and untested
                    if (
                        self.pilot_groups > 0
                        and sk not in pilots_map
                        and len(viable_evals) >= 1
                        and n_viable_rem >= self.min_groups_for_pilot
                    ):
                        all_rem_gs = [
                            g_c
                            for g_c in grp_index[sk][grp_cursors.get(sk, 0) :]
                            if g_c.key not in state.requested
                            and g_c.key not in catalog.paid
                            and sum(
                                1
                                for m in g_c.members
                                if state.decisions[m].source == "prior"
                                and catalog.point[p_tier, m].key not in catalog.paid
                            )
                            >= len(g_c.members)
                        ]
                        pool_for_pilot = all_rem_gs if len(all_rem_gs) >= self.pilot_groups else [
                            ve[0] for ve in viable_evals
                        ]
                        pilot_cap_n = min(self.pilot_groups, len(pool_for_pilot))
                        if (
                            self.enable_prescreen
                            and isfinite(contract.budget)
                            and contract.budget > 0.0
                        ):
                            pilot_spent = fsum(
                                catalog.price(catalog.actions[pk])
                                for pk in pilot_keys_log
                                if pk in catalog.paid
                            )
                            if (
                                pilot_spent + float(pilot_cap_n) * (mean_imm + c_plan * p_k)
                                > self.max_pilot_budget_fraction * contract.budget + 1e-12
                            ):
                                pilot_cap_n = 1
                        ranked_p = sorted(
                            pool_for_pilot,
                            key=lambda g_c: hashlib.sha256(
                                f"vnext_pilot|{self.seed}|{g_c.key}".encode()
                            ).digest(),
                        )[:pilot_cap_n]
                        pilots_map[sk] = {
                            "group_keys": tuple(g_c.key for g_c in ranked_p),
                            "tier": p_tier,
                            "exited": False,
                            "evaluated": False,
                        }
                        pilot_acts: list[ActionSpec] = []
                        pilot_gain = 0.0
                        pilot_cost = 0.0
                        rem_p_bud = avail
                        ev_lookup = {ve[0].key: ve for ve in viable_evals}
                        for g_p in ranked_p:
                            if g_p.key in ev_lookup:
                                _g0, _fm, c_gt, u_gt, min_req = ev_lookup[g_p.key]
                            else:
                                c_gt = catalog.estimate(g_p) + fsum(
                                    catalog.estimate(catalog.point[p_tier, m]) for m in g_p.members
                                )
                                u_gt = g_plan * len(g_p.members)
                                min_req = catalog.estimate(g_p) + min(
                                    catalog.estimate(catalog.point[p_tier, m]) for m in g_p.members
                                )
                            if rem_p_bud + 1e-12 < min_req:
                                continue
                            res_p = feas.check(g_p, state, catalog, contract, available=rem_p_bud)
                            if res_p.feasible:
                                pilot_acts.append(g_p)
                                pilot_keys_log.add(g_p.key)
                                pilot_gain += u_gt
                                pilot_cost += c_gt
                                rem_p_bud -= res_p.immediate_cost + res_p.commit_cost
                        if pilot_acts:
                            p_reason = f"group_pilot/{b_name}/{p_tier}/{p_kind}/k{p_k}"
                            return Proposal(
                                tuple(pilot_acts),
                                p_reason,
                                Plan(p_reason, pilot_cost, step_gain=pilot_gain, step_cost=pilot_cost),
                            )
                        pilots_map[sk]["evaluated"] = True
                        continue

                    # Production groups for slice `sk` + residual S0 fallback for uncovered items
                    covered_by_rem_groups = {
                        m
                        for g_c in grp_index[sk][grp_cursors.get(sk, 0) :]
                        if g_c.key not in state.requested
                        and g_c.key not in catalog.paid
                        and sum(
                            1
                            for x in g_c.members
                            if state.decisions[x].source == "prior"
                            and catalog.point[p_tier, x].key not in catalog.paid
                        )
                        >= self.min_fresh
                        for m in g_c.members
                    }
                    for a_idx, (g_act, _fm, c_gt, u_gt, min_req) in enumerate(
                        viable_evals[: self.max_groups_per_wave]
                    ):
                        wave_pool.append(
                            (
                                bucket_roi,
                                u_gt,
                                -c_gt,
                                -b_idx,
                                -a_idx,
                                g_act,
                                f"{b_name}/{p_tier}/{p_kind}/k{p_k}",
                                c_gt,
                                min_req,
                            )
                        )
                    # Uncovered singleton/residual items fall back to best S0 plan on `s0_hull`
                    if s0_hull:
                        best_s0_pt = max(
                            s0_hull,
                            key=lambda pt: (pt[2] - eff_lam * pt[1], -pt[1], pt[2]),
                        )
                        s0_t = best_s0_pt[0][1]
                        s0_cd, s0_gd = best_s0_pt[3], best_s0_pt[4]
                        s0_roi = max(
                            s0_gd / max(s0_cd, 1e-12),
                            best_s0_pt[2] / max(best_s0_pt[1], 1e-12),
                        )
                        for a_idx, cid in enumerate(front_cids):
                            if cid in covered_by_rem_groups:
                                continue
                            act_s0 = catalog.point.get((s0_t, cid))
                            if (
                                act_s0 is None
                                or act_s0.key in state.requested
                                or act_s0.key in catalog.paid
                            ):
                                continue
                            c_item = catalog.estimate(act_s0)
                            if c_item <= avail_tol:
                                wave_pool.append(
                                    (
                                        s0_roi,
                                        s0_gd,
                                        -c_item,
                                        -b_idx,
                                        -(1000 + a_idx),
                                        act_s0,
                                        f"{b_name}/{s0_t}/S0_residual",
                                        c_item,
                                        c_item,
                                    )
                                )
                    continue
                elif s0_hull:
                    best_pt = max(
                        s0_hull,
                        key=lambda pt: (pt[2] - eff_lam * pt[1], -pt[1], pt[2]),
                    )
                    plan_id, c_plan, g_plan, c_step_u, g_step_u = best_pt
                    p_kind, p_tier, p_k, _p_mode = plan_id
                else:
                    continue

            # S0 plan selected for bucket `b_name`
            bucket_roi = max(
                g_step_u / max(c_step_u, 1e-12),
                g_plan / max(c_plan, 1e-12),
            )
            for a_idx, cid in enumerate(front_cids):
                act_s0 = catalog.point.get((p_tier, cid))
                if act_s0 is None or act_s0.key in state.requested or act_s0.key in catalog.paid:
                    continue
                c_item = catalog.estimate(act_s0)
                if c_item <= avail_tol:
                    wave_pool.append(
                        (
                            bucket_roi,
                            g_step_u,
                            -c_item,
                            -b_idx,
                            -a_idx,
                            act_s0,
                            f"{b_name}/{p_tier}/S0",
                            c_item,
                            c_item,
                        )
                    )

        # 5. Bounded high-tier UCB exploration check before allowing `no positive gain` stop
        if not wave_pool:
            best_ucb_choice: tuple[float, int, str, str, list[ActionSpec], float] | None = None
            for (
                b_idx,
                b_name,
                front_cids,
                _n_rem,
                _pi_f,
                _pi_t,
                pi_ucb,
                n_high_obs,
                _jh,
                _sh,
                _sge,
            ) in bucket_plans:
                if n_high_obs >= self.ucb_high_tier_quota:
                    continue
                quota_left = min(wave_cap, self.ucb_high_tier_quota - n_high_obs)
                cand_tiers = [t for t in self.tiers if t in high_tiers] or [self.tiers[-1]]
                for t_exp in cand_tiers:
                    g_ucb = self._single_discovery_gain(pi_ucb, t_exp, mu_disc, contract)
                    if g_ucb <= 1e-15:
                        continue
                    acts_exp = [
                        catalog.point[t_exp, cid]
                        for cid in front_cids[:quota_left]
                        if (t_exp, cid) in catalog.point
                        and catalog.point[t_exp, cid].key not in state.requested
                        and catalog.estimate(catalog.point[t_exp, cid]) <= avail_tol
                    ]
                    if not acts_exp:
                        continue
                    c_mean_exp = fsum(catalog.estimate(a) for a in acts_exp) / len(acts_exp)
                    roi_ucb = g_ucb / max(c_mean_exp, 1e-12)
                    if best_ucb_choice is None or (roi_ucb, -b_idx) > (
                        best_ucb_choice[0],
                        best_ucb_choice[1],
                    ):
                        best_ucb_choice = (roi_ucb, -b_idx, b_name, t_exp, acts_exp, g_ucb)

            if best_ucb_choice is not None:
                _roi, _nb, b_name, t_exp, acts_exp, g_ucb = best_ucb_choice
                selected_exp: list[ActionSpec] = []
                exp_gains: list[float] = []
                exp_costs: list[float] = []
                exp_commits: list[float] = []
                rem_b = avail
                for act in acts_exp:
                    res = feas.check(act, state, catalog, contract, available=rem_b)
                    if res.feasible:
                        selected_exp.append(act)
                        exp_gains.append(g_ucb)
                        exp_costs.append(float(catalog.estimate(act)))
                        exp_commits.append(float(res.commit_cost))
                        rem_b -= res.immediate_cost + res.commit_cost
                selected_exp, tot_g, tot_c = self._enforce_tail_guard(
                    selected_exp, exp_gains, exp_costs, exp_commits, state, catalog, avail_guarded
                )
                if selected_exp:
                    pl = Plan(
                        f"ucb_explore/{b_name}/{t_exp}",
                        tot_c,
                        step_gain=tot_g,
                        step_cost=tot_c,
                    )
                    return Proposal(tuple(selected_exp), pl.name, pl)
                if self.tail_guard_mode != "none":
                    return Proposal(reason="budget guard stop")

            return Proposal(
                reason="no positive gain",
                estimate=Plan("immediate_stop", 0.0, 0.0, step_gain=0.0, step_cost=0.0),
            )

        wave_pool.sort(reverse=True, key=lambda row: row[:5])
        eff_wave_cap = (
            self._choose_adaptive_wave_cap(
                wave_pool, bucket_states, state, catalog, contract, avail_guarded, mu_disc
            )
            if self.adaptive_wave_sizes
            else wave_cap
        )
        selected: list[ActionSpec] = []
        sel_gains: list[float] = []
        sel_costs: list[float] = []
        sel_commits: list[float] = []
        lead_label = ""
        touched_cids: set[str] = set()
        used_pair_spend: dict[tuple[str, str], float] = {}
        rem_avail = avail
        rem_plan_budget = avail
        n_groups_in_wave = 0

        for _prio, sg, neg_c, _nb, _na, act, label, plan_c_bud, min_req in wave_pool:
            if len(selected) >= eff_wave_cap:
                break
            if act.kind in ("S1", "S2") and n_groups_in_wave >= self.max_groups_per_wave:
                continue
            if touched_cids.intersection(act.members):
                continue
            if act.kind in ("S1", "S2"):
                # Require enough remaining balance for at least 1 follow-up S0 verification,
                # and throttle wave group count by expected group+fallback cost after first group.
                if rem_avail + 1e-12 < min_req:
                    continue
                if n_groups_in_wave > 0 and rem_plan_budget + 1e-12 < max(min_req, plan_c_bud):
                    continue
            res = feas.check(act, state, catalog, contract, available=rem_avail)
            if not res.feasible:
                continue
            if act.kind == "S0":
                cid = act.members[0]
                d_cur = state.decisions[cid]
                if (
                    self.enforce_upgrade_break_even
                    and d_cur.source == "S0"
                    and len(d_cur.dependencies) == 1
                ):
                    prev_t = catalog.actions[d_cur.dependencies[0]].tier
                    cap = pair_caps.get((prev_t, act.tier))
                    if (
                        cap is not None
                        and used_pair_spend.get((prev_t, act.tier), 0.0) + res.immediate_cost
                        >= cap - 1e-12
                    ):
                        continue
                    used_pair_spend[prev_t, act.tier] = (
                        used_pair_spend.get((prev_t, act.tier), 0.0) + res.immediate_cost
                    )
            if not selected:
                lead_label = label
            selected.append(act)
            touched_cids.update(act.members)
            sel_gains.append(sg)
            sel_costs.append(-neg_c)
            sel_commits.append(
                max(float(res.commit_cost), max(0.0, plan_c_bud - float(res.immediate_cost)))
                if (act.kind in ("S1", "S2") and self.tail_guard_mode != "none")
                else float(res.commit_cost)
            )
            rem_avail -= res.immediate_cost + res.commit_cost
            rem_plan_budget -= max(res.immediate_cost + res.commit_cost, plan_c_bud)
            if act.kind in ("S1", "S2"):
                n_groups_in_wave += 1

        had_candidates = bool(selected)
        selected, selected_gains, selected_costs = self._enforce_tail_guard(
            selected, sel_gains, sel_costs, sel_commits, state, catalog, avail_guarded
        )
        if not selected:
            return Proposal(
                reason="budget guard stop"
                if (had_candidates and self.tail_guard_mode != "none")
                else "budget exhausted"
            )

        reason_name = lead_label if len(selected) == 1 else f"batched/{lead_label}"
        plan = Plan(
            reason_name,
            selected_costs,
            step_gain=selected_gains,
            step_cost=selected_costs,
        )
        return Proposal(tuple(selected), reason_name, plan)


# ---------------------------------------------------------------------------
# Stage A3: Dual-Target Boundary-Binned Beta Calibration & Random 9B Pairing
# ---------------------------------------------------------------------------

DEFAULT_BETA_BIN_EDGES: tuple[float, ...] = (
    0.0,
    0.08,
    0.20,
    0.33,
    0.50,
    0.68,
    0.85,
    0.94,
    1.0,
)
DEFAULT_BOUNDARY_BIN_INDICES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7)


def _isotonic_pava(values: Iterable[float], weights: Iterable[float] | None = None) -> tuple[float, ...]:
    """Pool-Adjacent-Violators Algorithm enforcing `v_0 <= v_1 <= ... <= v_{B-1}` in `[0, 1]`."""
    vals = [min(1.0 - 1e-6, max(1e-6, float(v))) for v in values]
    if not vals:
        return ()
    ws = [max(1e-6, float(w)) for w in weights] if weights is not None else [1.0] * len(vals)
    # Blocks of [weighted_sum, total_weight, count]
    blocks: list[list[float]] = []
    for v, w in zip(vals, ws, strict=True):
        blocks.append([v * w, w, 1.0])
        while len(blocks) >= 2:
            m_prev = blocks[-2][0] / blocks[-2][1]
            m_cur = blocks[-1][0] / blocks[-1][1]
            if m_prev > m_cur + 1e-15:
                last = blocks.pop()
                blocks[-1][0] += last[0]
                blocks[-1][1] += last[1]
                blocks[-1][2] += last[2]
            else:
                break
    out: list[float] = []
    for w_sum, w_tot, cnt in blocks:
        mean_v = min(1.0 - 1e-6, max(1e-6, w_sum / w_tot))
        out.extend([mean_v] * int(round(cnt)))
    return tuple(out)


def _safe_logit(p: float) -> float:
    q = min(1.0 - 1e-5, max(1e-5, float(p)))
    return log(q / (1.0 - q))


def _solve_logit_intercept_shift(
    base_logits: list[float],
    counts: list[int],
    target_mean: float,
    *,
    lo_bound: float = -4.0,
    hi_bound: float = 4.0,
) -> float:
    """Solve `(1 / M) * sum_i counts[i] * expit(base_logits[i] + delta) = target_mean` by bisection."""
    tot = float(sum(counts))
    if tot <= 0.0:
        return 0.0
    tgt = min(1.0 - 1e-5, max(1e-5, float(target_mean)))
    lo = float(lo_bound)
    hi = float(hi_bound)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        pred = fsum(float(c) * float(expit(eta + mid)) for eta, c in zip(base_logits, counts, strict=True)) / tot
        if pred < tgt:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


@dataclass(frozen=True)
class BinnedBetaTierTable:
    """Dual-target raw-score binned Beta prior table for one S0 tier (§3.4).

    Maintains separate Beta priors for:
    - Human gold positive rate: `Beta(gold_alpha[j], gold_beta[j])`
    - Fixed-protocol 9B positive judgment rate: `Beta(ref9b_alpha[j], ref9b_beta[j])`
    """

    tier: str
    edges: tuple[float, ...] = DEFAULT_BETA_BIN_EDGES
    centroids: tuple[float, ...] = ()
    gold_alpha: tuple[float, ...] = ()
    gold_beta: tuple[float, ...] = ()
    ref9b_alpha: tuple[float, ...] = ()
    ref9b_beta: tuple[float, ...] = ()
    transferable: bool = True

    def __post_init__(self):
        n_bins = len(self.edges) - 1
        if n_bins < 2 or self.edges[0] != 0.0 or self.edges[-1] != 1.0:
            raise ValueError("edges must span [0.0, 1.0] with >= 2 bins")
        if any(self.edges[i] >= self.edges[i + 1] for i in range(n_bins)):
            raise ValueError("edges must be strictly increasing")
        cents = (
            tuple(map(float, self.centroids))
            if self.centroids
            else tuple(0.5 * (self.edges[i] + self.edges[i + 1]) for i in range(n_bins))
        )
        if len(cents) != n_bins:
            raise ValueError("centroids length mismatch")
        for arr_name, arr in (
            ("gold_alpha", self.gold_alpha),
            ("gold_beta", self.gold_beta),
            ("ref9b_alpha", self.ref9b_alpha),
            ("ref9b_beta", self.ref9b_beta),
        ):
            if len(arr) != n_bins or any(not isfinite(v) or v <= 0.0 for v in arr):
                raise ValueError(f"invalid {arr_name} parameters")
        object.__setattr__(self, "centroids", cents)
        g_raw = [self.gold_alpha[i] / (self.gold_alpha[i] + self.gold_beta[i]) for i in range(n_bins)]
        g_w = [self.gold_alpha[i] + self.gold_beta[i] for i in range(n_bins)]
        r_raw = [
            self.ref9b_alpha[i] / (self.ref9b_alpha[i] + self.ref9b_beta[i]) for i in range(n_bins)
        ]
        r_w = [self.ref9b_alpha[i] + self.ref9b_beta[i] for i in range(n_bins)]
        object.__setattr__(self, "_offline_gold_means", _isotonic_pava(g_raw, g_w))
        object.__setattr__(self, "_offline_ref9b_means", _isotonic_pava(r_raw, r_w))

    @property
    def num_bins(self) -> int:
        return len(self.edges) - 1

    def bin_index(self, p_raw: float) -> int:
        x = min(1.0, max(0.0, float(p_raw)))
        n_b = len(self.edges) - 1
        for i in range(n_b - 1):
            if x < self.edges[i + 1]:
                return i
        return n_b - 1

    def offline_gold_means(self) -> tuple[float, ...]:
        return self._offline_gold_means

    def offline_ref9b_means(self) -> tuple[float, ...]:
        return self._offline_ref9b_means

    def evaluate(self, p_raw: float, bin_means: tuple[float, ...] | None = None) -> float:
        """Strictly monotone piecewise-linear interpolation across PAVA-smoothed bin centroids."""
        means = self._offline_gold_means if bin_means is None else bin_means
        x = min(1.0, max(0.0, float(p_raw)))
        xs = self.centroids
        n_b = len(xs)
        if x <= xs[0]:
            lo_y = max(1e-6, means[0] * (x / max(xs[0], 1e-6)))
            val = lo_y
        elif x >= xs[-1]:
            span = max(1.0 - xs[-1], 1e-6)
            hi_y = means[-1] + (min(1.0 - 1e-6, max(means[-1], 0.995)) - means[-1]) * (
                (x - xs[-1]) / span
            )
            val = hi_y
        else:
            idx = 0
            while idx + 1 < n_b - 1 and x > xs[idx + 1]:
                idx += 1
            x0, x1 = xs[idx], xs[idx + 1]
            y0, y1 = means[idx], means[idx + 1]
            t = (x - x0) / max(x1 - x0, 1e-9)
            val = y0 + t * (y1 - y0)
        # Order-preserving micro-tilt so exact flat PAVA segments still rank higher `p_raw` first
        val = val + 1e-5 * (x - 0.5)
        return float(min(1.0 - 1e-6, max(1e-6, val)))


def fit_dual_target_binned_beta(
    tier: str,
    records: Iterable[tuple[float, float, float]] = (),
    *,
    edges: tuple[float, ...] = DEFAULT_BETA_BIN_EDGES,
    max_bin_strength: float = 32.0,
    prior_pseudocount: float = 2.0,
    cold_start_strength: float = 2.0,
    max_offline_logit_gap: float = 2.5,
) -> BinnedBetaTierTable:
    """Fit `BinnedBetaTierTable` from `(p_raw_tier, y_gold, y_ref9b_fixed)` tuples on `cal`.

    When `records` is empty (`cold_start` regime), initializes weak identity priors
    `Beta(strength * c_j, strength * (1 - c_j))` on both targets.
    """
    n_b = len(edges) - 1
    default_cents = tuple(0.5 * (edges[i] + edges[i + 1]) for i in range(n_b))
    rows = [
        (float(pr), float(yg), float(yr))
        for pr, yg, yr in records
        if isfinite(pr) and isfinite(yg) and isfinite(yr)
    ]
    if not rows:
        g_a = tuple(max(0.10, cold_start_strength * c) for c in default_cents)
        g_b = tuple(max(0.10, cold_start_strength * (1.0 - c)) for c in default_cents)
        return BinnedBetaTierTable(
            tier=tier,
            edges=edges,
            centroids=default_cents,
            gold_alpha=g_a,
            gold_beta=g_b,
            ref9b_alpha=g_a,
            ref9b_beta=g_b,
            transferable=True,
        )

    by_bin: list[list[tuple[float, float, float]]] = [[] for _ in range(n_b)]
    for pr, yg, yr in rows:
        x = min(1.0, max(0.0, pr))
        b_idx = n_b - 1
        for i in range(n_b - 1):
            if x < edges[i + 1]:
                b_idx = i
                break
        by_bin[b_idx].append((x, yg, yr))

    cents: list[float] = []
    g_alpha: list[float] = []
    g_beta: list[float] = []
    r_alpha: list[float] = []
    r_beta: list[float] = []
    populated_pairs: list[tuple[float, float]] = []

    for i in range(n_b):
        c_mid = default_cents[i]
        bucket = by_bin[i]
        if not bucket:
            cents.append(c_mid)
            a0 = max(0.15, prior_pseudocount * c_mid)
            b0 = max(0.15, prior_pseudocount * (1.0 - c_mid))
            g_alpha.append(a0)
            g_beta.append(b0)
            r_alpha.append(a0)
            r_beta.append(b0)
            continue
        n_i = float(len(bucket))
        c_emp = fsum(r[0] for r in bucket) / n_i
        # Keep centroids strictly ordered inside `(edges[i], edges[i+1])`
        c_clamped = min(edges[i + 1] - 1e-4, max(edges[i] + 1e-4, 0.5 * c_mid + 0.5 * c_emp))
        cents.append(c_clamped)

        sum_g = fsum(r[1] for r in bucket)
        sum_r = fsum(r[2] for r in bucket)
        raw_tot = n_i + prior_pseudocount
        g_mean = (sum_g + prior_pseudocount * c_mid) / raw_tot
        r_mean = (sum_r + prior_pseudocount * c_mid) / raw_tot
        eff_tot = min(raw_tot, max(prior_pseudocount, float(max_bin_strength)))
        g_alpha.append(max(0.10, eff_tot * g_mean))
        g_beta.append(max(0.10, eff_tot * (1.0 - g_mean)))
        r_alpha.append(max(0.10, eff_tot * r_mean))
        r_beta.append(max(0.10, eff_tot * (1.0 - r_mean)))
        if n_i >= 5.0:
            populated_pairs.append((g_mean, r_mean))

    transferable = True
    if len(populated_pairs) >= 2:
        gs = np.asarray([p[0] for p in populated_pairs], dtype=np.float64)
        rs = np.asarray([p[1] for p in populated_pairs], dtype=np.float64)
        cov = float(np.mean((gs - np.mean(gs)) * (rs - np.mean(rs))))
        mean_gap = float(
            np.mean([abs(_safe_logit(g_v) - _safe_logit(r_v)) for g_v, r_v in populated_pairs])
        )
        if cov < -1e-4 or mean_gap > max_offline_logit_gap:
            transferable = False

    return BinnedBetaTierTable(
        tier=tier,
        edges=edges,
        centroids=tuple(cents),
        gold_alpha=tuple(g_alpha),
        gold_beta=tuple(g_beta),
        ref9b_alpha=tuple(r_alpha),
        ref9b_beta=tuple(r_beta),
        transferable=transferable,
    )


@dataclass(frozen=True)
class BinnedBetaEstimator:
    """S0 posterior estimator using `BinnedBetaTierTable` (+ optional online drift adjustments)."""

    tables: Mapping[str, BinnedBetaTierTable] = field(default_factory=dict)
    allow_online_update: bool = True

    def __post_init__(self):
        norm: dict[str, BinnedBetaTierTable] = {}
        for k, v in self.tables.items():
            if isinstance(v, BinnedBetaTierTable):
                norm[str(k)] = v
            elif isinstance(v, Mapping):
                d = dict(v)
                for tf in (
                    "edges",
                    "centroids",
                    "gold_alpha",
                    "gold_beta",
                    "ref9b_alpha",
                    "ref9b_beta",
                ):
                    if tf in d:
                        d[tf] = tuple(map(float, d[tf]))
                norm[str(k)] = BinnedBetaTierTable(**d)
            else:
                raise TypeError(f"expected BinnedBetaTierTable or mapping, got {type(v)!r}")
        object.__setattr__(self, "tables", norm)

    def estimate(self, p, action, catalog) -> float:
        if action.kind == "S0" and action.tier in self.tables:
            tbl = self.tables[action.tier]
            override_means = None
            if self.allow_online_update:
                online_map = getattr(catalog, "_online_binned_beta", None)
                if online_map is not None:
                    override_means = online_map.get(action.tier)
            return tbl.evaluate(float(p), bin_means=override_means)
        return FrozenPlatt().estimate(p, action, catalog)


@dataclass(frozen=True)
class BinnedBetaCalibrationRecord:
    """Auditable per-tier diagnostic record for Stage A3 online binned Beta calibration (§3.4)."""

    target_tier: str
    reference_tier: str
    status: str  # not_started | probe_reuse_only | retained_offline | drift_adjusted
    planned_anchors: int
    paid_anchors: int
    directed_9b_reviews: int
    anchor_cost_sec: float
    observed_9b_positives: int
    expected_9b_positives: float
    z_drift: float
    max_bin_z: float
    transferable: bool
    offline_gold_means: tuple[float, ...]
    adjusted_gold_means: tuple[float, ...]
    anchor_ids_by_bin: tuple[tuple[int, tuple[str, ...]], ...]


@dataclass(frozen=True)
class OnlineBinnedBetaPolicy:
    """Arrival-stream boundary-binned random 9B pairing & drift-gated Gold calibration (§3.4).

    Invariants enforced:
    1. No upfront full-table `noul` pass: operates on S0 items as they arrive naturally from `inner`.
    2. Separates random boundary 9B anchors (`random_anchors`) from `inner`'s directed 9B reviews
       (`directed_9b`); ONLY random anchors update `Beta(ref9b_alpha, ref9b_beta)`.
    3. Reuses paid 9B anchor observations directly in `state.decisions` / `state.returned`, and
       NEVER counts 9B judgments as human-gold pseudocounts in `Beta(gold_alpha, gold_beta)`.
    4. Applies a single-shrinkage Bayesian PAVA-monotone log-odds shift to `Gold` bin probabilities
       ONLY when `apply_drift_update=True`, `transferable=True`, and compound Beta-Binomial
       `|z_drift| >= z_threshold` (or `max_bin_z >= bin_z_threshold`); otherwise retains the exact
       frozen offline Gold bin table.
    5. Dispatches each tier's VOI-admitted random anchor batch in one atomic wave (`>= min_anchors_for_drift`)
       so `apply_drift_update=False` (`A3.2_probe_reuse_only`) and `apply_drift_update=True`
       (`A3.3_online_beta`) share identical offline-prior VOI gating and random anchor pairing.
    """

    inner: object
    tables: Mapping[str, BinnedBetaTierTable]
    target_tiers: tuple[str, ...] = ("tdec_0p8b", "tdec_2b", "tdec_4b")
    reference_tier: str = "tdec_9b"
    boundary_bins: tuple[int, ...] = DEFAULT_BOUNDARY_BIN_INDICES
    ref_positive_threshold: float = 0.50
    apply_drift_update: bool = True
    max_anchors_per_tier: int = 12
    max_anchors_per_bin: int = 4
    min_visited_before_anchor: int = 12
    min_anchors_for_drift: int = 6
    max_anchor_budget_fraction: float = 0.12
    z_threshold: float = 1.96
    bin_z_threshold: float = 2.24
    max_logit_shift: float = 2.5
    transfer_gain_cap: float = 0.90
    transfer_prior_scale: float = 16.0
    seed: int = 20261211

    def __post_init__(self):
        norm: dict[str, BinnedBetaTierTable] = {}
        for k, v in self.tables.items():
            if isinstance(v, BinnedBetaTierTable):
                norm[str(k)] = v
            elif isinstance(v, Mapping):
                d = dict(v)
                for tf in (
                    "edges",
                    "centroids",
                    "gold_alpha",
                    "gold_beta",
                    "ref9b_alpha",
                    "ref9b_beta",
                ):
                    if tf in d:
                        d[tf] = tuple(map(float, d[tf]))
                norm[str(k)] = BinnedBetaTierTable(**d)
            else:
                raise TypeError(f"expected BinnedBetaTierTable or mapping, got {type(v)!r}")
        object.__setattr__(self, "tables", norm)
        if not (0.0 <= self.max_anchor_budget_fraction <= 0.5):
            raise ValueError("invalid max_anchor_budget_fraction")
        if self.max_anchors_per_tier < 0 or self.max_anchors_per_bin < 0:
            raise ValueError("invalid anchor caps")

    def _runtime_state(self, state) -> dict:
        key = ("_online_binned_beta_rt", id(self))
        rt = state.memory.get(key)
        if rt is not None:
            return rt
        rt = {
            "visited_by_tier_bin": {t: {b: [] for b in self.boundary_bins} for t in self.target_tiers},
            "visited_seen": {t: set() for t in self.target_tiers},
            "anchors_planned": {t: {b: [] for b in self.boundary_bins} for t in self.target_tiers},
            "anchor_set": {t: set() for t in self.target_tiers},
            "tier_anchored": {t: False for t in self.target_tiers},
            "last_checked_vis": {t: 0 for t in self.target_tiers},
            "all_anchor_action_keys": set(),
            "directed_9b_cids": {t: set() for t in self.target_tiers},
            "applied_means": {},
        }
        state.memory[key] = rt
        return rt

    def prepare(self, state, catalog, contract) -> None:
        self._runtime_state(state)
        if hasattr(self.inner, "prepare"):
            self.inner.prepare(state, catalog, contract)

    def _ingest_new_paid_actions(self, rt: dict, state, catalog) -> None:
        """Scan newly settled actions, separating visited boundary items, random anchors, and directed 9B."""
        seen_keys: set[str] = rt.setdefault("_seen_paid_keys", set())
        anchor_act_keys: set[str] = rt["all_anchor_action_keys"]
        for k_paid, obs in catalog.paid.items():
            if k_paid in seen_keys:
                continue
            seen_keys.add(k_paid)
            if obs.invalid:
                continue
            act = catalog.actions[k_paid]
            if act.kind != "S0":
                continue
            cid = act.members[0]
            if act.tier in self.target_tiers and act.tier in self.tables:
                if cid not in rt["visited_seen"][act.tier]:
                    rt["visited_seen"][act.tier].add(cid)
                    b_idx = self.tables[act.tier].bin_index(float(obs.probabilities[1]))
                    if b_idx in rt["visited_by_tier_bin"][act.tier]:
                        rt["visited_by_tier_bin"][act.tier][b_idx].append(cid)
            elif act.tier == self.reference_tier and k_paid not in anchor_act_keys:
                # Non-anchor 9B call: record as directed review for any target tier that visited `cid`
                for t in self.target_tiers:
                    if cid in rt["visited_seen"].get(t, ()):
                        rt["directed_9b_cids"][t].add(cid)

    def _restore_invalid_anchor_references(self, rt: dict, state, catalog) -> None:
        """Prevent an invalid 9B anchor observation from discarding a valid paid target-tier S0 decision."""
        est = getattr(state, "estimator", None)
        for t in self.target_tiers:
            for cids_b in rt["anchors_planned"][t].values():
                for cid in cids_b:
                    r_act = catalog.point.get((self.reference_tier, cid))
                    t_act = catalog.point.get((t, cid))
                    if r_act is None or t_act is None or cid not in state.decisions:
                        continue
                    d = state.decisions[cid]
                    if (
                        d.source == "invalid"
                        and d.dependencies == (r_act.key,)
                        and t_act.key in catalog.paid
                        and not catalog.paid[t_act.key].invalid
                    ):
                        p_raw = float(catalog.paid[t_act.key].probabilities[1])
                        p_rest = est.estimate(p_raw, t_act, catalog) if est is not None else p_raw
                        state.update(Decision(cid, p_rest, "S0", (t_act.key,), True, ()))
                        rt["applied_means"].pop(t, None)

    def _refresh_partition_posteriors(self, state) -> None:
        probe_ids = state.memory.get("probe_sample_ids")
        if not probe_ids:
            return
        p_obs = {
            c: float(state.decisions[c].probability)
            for c in probe_ids
            if c in state.decisions
            and state.decisions[c].source == "S0"
            and state.decisions[c].probability is not None
        }
        if not p_obs:
            return
        p_bar_new = max(1e-5, min(1.0 - 1e-5, fsum(p_obs.values()) / float(len(p_obs))))
        new_post: dict[str, float] = {}
        for b_name, b_cids in state.partitions.items():
            vals_b = [p_obs[c] for c in b_cids if c in p_obs]
            new_post[b_name] = max(
                1e-5,
                min(1.0 - 1e-5, (4.0 * p_bar_new + fsum(vals_b)) / (4.0 + len(vals_b))),
            )
        state.memory["partition_posteriors"] = new_post

    def _recompute_posteriors_and_drift(self, rt: dict, state, catalog, contract) -> None:
        online_store = getattr(catalog, "_online_binned_beta", None)
        if online_store is None:
            online_store = {}
            catalog._online_binned_beta = online_store

        any_swept = False
        records_out: list[BinnedBetaCalibrationRecord] = []
        for t in self.target_tiers:
            tbl = self.tables.get(t)
            if tbl is None:
                continue
            n_b = tbl.num_bins
            off_g = tbl.offline_gold_means()
            off_r = tbl.offline_ref9b_means()

            m_by_b = [0] * n_b
            k_by_b = [0] * n_b
            planned_cnt = 0
            paid_cnt = 0
            anchor_cost = 0.0
            anchors_by_b_rec: list[tuple[int, tuple[str, ...]]] = []

            for b_idx in sorted(rt["anchors_planned"][t]):
                cids_b = rt["anchors_planned"][t][b_idx]
                planned_cnt += len(cids_b)
                paid_cids_b: list[str] = []
                for cid in cids_b:
                    r_act = catalog.point.get((self.reference_tier, cid))
                    if r_act is None or r_act.key not in catalog.paid:
                        continue
                    r_obs = catalog.paid[r_act.key]
                    anchor_cost += float(
                        r_act.cost if r_obs.card_seconds is None else r_obs.card_seconds
                    )
                    if r_obs.invalid:
                        continue
                    paid_cnt += 1
                    paid_cids_b.append(cid)
                    y_9b = 1 if float(r_obs.probabilities[1]) >= self.ref_positive_threshold else 0
                    m_by_b[b_idx] += 1
                    k_by_b[b_idx] += y_9b
                if paid_cids_b:
                    anchors_by_b_rec.append((b_idx, tuple(paid_cids_b)))

            k_tot = sum(k_by_b)
            e_tot = 0.0
            v_tot = 0.0
            max_bin_z = 0.0
            for j in range(n_b):
                m_j = m_by_b[j]
                if m_j <= 0:
                    continue
                n0_r = tbl.ref9b_alpha[j] + tbl.ref9b_beta[j]
                mu0_r = off_r[j]
                e_j = m_j * mu0_r
                # Exact Binomial variance under H0 (`theta_j^9B == off_r[j]`), plus finite-cal variance
                # inflation only when `off_r` was estimated from trusted in-domain cal (`n0_r >= 8`).
                p_var = max(0.02, mu0_r * (1.0 - mu0_r))
                cal_infl = (1.0 + float(m_j) / (n0_r + 1.0)) if n0_r >= 8.0 else 1.0
                v_j = float(m_j) * p_var * cal_infl
                e_tot += e_j
                v_tot += v_j
                if m_j >= 3:
                    zb = abs(k_by_b[j] - e_j) / sqrt(max(v_j, 0.20))
                    if zb > max_bin_z:
                        max_bin_z = zb

            z_drift = ((k_tot - e_tot) / sqrt(max(v_tot, 0.25))) if paid_cnt > 0 else 0.0
            drift_sig = paid_cnt >= self.min_anchors_for_drift and (
                abs(z_drift) >= self.z_threshold or max_bin_z >= self.bin_z_threshold
            )

            adj_means = off_g
            if paid_cnt == 0 and planned_cnt == 0:
                status = "not_started"
            elif not self.apply_drift_update:
                status = "probe_reuse_only"
            elif not tbl.transferable or not drift_sig:
                status = "retained_offline"
            else:
                status = "drift_adjusted"
                # Single-shrinkage Bayesian 1D monotone log-odds shift + damped bin-level residual
                active_etas: list[float] = []
                active_cnts: list[int] = []
                e_pava_r = 0.0
                n0_g_weighted = 0.0
                for j in range(n_b):
                    m_j = m_by_b[j]
                    if m_j <= 0:
                        continue
                    active_etas.append(_safe_logit(off_r[j]))
                    active_cnts.append(m_j)
                    e_pava_r += float(m_j) * off_r[j]
                    n0_g_weighted += float(m_j) * (tbl.gold_alpha[j] + tbl.gold_beta[j])

                m_tot_f = float(paid_cnt)
                n_eff = max(1.5, n0_g_weighted / max(m_tot_f, 1.0))
                p_off_anchor = e_pava_r / max(m_tot_f, 1.0)
                p_post_anchor = (float(k_tot) + n_eff * p_off_anchor) / (m_tot_f + n_eff)
                d_tier = _solve_logit_intercept_shift(active_etas, active_cnts, p_post_anchor)

                raw_shifted: list[float] = []
                weights_g: list[float] = []
                for j in range(n_b):
                    m_j_f = float(m_by_b[j])
                    n0_g = tbl.gold_alpha[j] + tbl.gold_beta[j]
                    d_j = d_tier
                    if m_by_b[j] >= 3:
                        p_bin_post = (float(k_by_b[j]) + n_eff * off_r[j]) / (m_j_f + n_eff)
                        d_loc = _safe_logit(p_bin_post) - _safe_logit(off_r[j])
                        w_loc = m_j_f / (m_j_f + 6.0)
                        d_j = (1.0 - w_loc) * d_tier + w_loc * d_loc
                    delta_eta = max(
                        -self.max_logit_shift,
                        min(self.max_logit_shift, self.transfer_gain_cap * d_j),
                    )
                    raw_shifted.append(float(expit(_safe_logit(off_g[j]) + delta_eta)))
                    weights_g.append(n0_g + m_j_f)
                adj_means = _isotonic_pava(raw_shifted, weights_g)

            prev_means = rt["applied_means"].get(t)
            if self.apply_drift_update:
                if status == "drift_adjusted":
                    online_store[t] = adj_means
                else:
                    online_store.pop(t, None)
                if prev_means != adj_means and (prev_means is not None or status == "drift_adjusted"):
                    rt["applied_means"][t] = adj_means
                    any_swept = True
                    # Sweep active S0 decisions of tier `t` so `state.returned` updates consistently
                    for cid, d in list(state.decisions.items()):
                        if d.source == "S0" and len(d.dependencies) == 1 and d.probability is not None:
                            d_act = catalog.actions[d.dependencies[0]]
                            if d_act.kind == "S0" and d_act.tier == t:
                                d_obs = catalog.paid[d_act.key]
                                if not d_obs.invalid:
                                    new_p = tbl.evaluate(
                                        float(d_obs.probabilities[1]),
                                        bin_means=adj_means if status == "drift_adjusted" else None,
                                    )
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

            records_out.append(
                BinnedBetaCalibrationRecord(
                    target_tier=t,
                    reference_tier=self.reference_tier,
                    status=status,
                    planned_anchors=planned_cnt,
                    paid_anchors=paid_cnt,
                    directed_9b_reviews=len(rt["directed_9b_cids"][t]),
                    anchor_cost_sec=round(anchor_cost, 6),
                    observed_9b_positives=k_tot,
                    expected_9b_positives=round(e_tot, 4),
                    z_drift=round(float(z_drift), 4),
                    max_bin_z=round(float(max_bin_z), 4),
                    transferable=tbl.transferable,
                    offline_gold_means=tuple(round(v, 6) for v in off_g),
                    adjusted_gold_means=tuple(round(v, 6) for v in adj_means),
                    anchor_ids_by_bin=tuple(anchors_by_b_rec),
                )
            )
        if any_swept:
            self._refresh_partition_posteriors(state)
        state.memory["binned_beta_records"] = tuple(records_out)

    def after_wave(self, state, catalog, contract) -> None:
        rt = self._runtime_state(state)
        self._ingest_new_paid_actions(rt, state, catalog)
        self._restore_invalid_anchor_references(rt, state, catalog)
        self._recompute_posteriors_and_drift(rt, state, catalog, contract)
        if hasattr(self.inner, "after_wave"):
            self.inner.after_wave(state, catalog, contract)

    def _select_voi_anchor_wave(self, rt: dict, state, catalog, contract) -> Proposal | None:
        """Atomic per-tier VOI gate for random boundary 9B pairing (shared by A3.2 & A3.3)."""
        if self.max_anchors_per_tier <= 0 or self.max_anchor_budget_fraction <= 0.0:
            return None
        if contract.limit is not None and len(state.returned) >= contract.limit:
            if state.available < 0.25 * contract.budget:
                return None

        anchor_spent = fsum(
            float(
                catalog.actions[ak].cost
                if catalog.paid[ak].card_seconds is None
                else catalog.paid[ak].card_seconds
            )
            for ak in rt["all_anchor_action_keys"]
            if ak in catalog.paid
        )
        anchor_cap = (
            self.max_anchor_budget_fraction * contract.budget
            if isfinite(contract.budget)
            else float("inf")
        )
        rem_anchor_bud = min(state.available, anchor_cap - anchor_spent)
        if rem_anchor_bud <= 1e-9:
            return None

        r_tp, l_fp, l_fn = contract.weights
        a_plus_f = float(r_tp + l_fn + l_fp)
        tau0 = (float(l_fp) / a_plus_f) if a_plus_f > 0.0 else 0.5
        lam_shadow = max(float(state.memory.get("_vnext_last_lam", 0.0)), 0.15)
        n_unjudged = sum(1 for d in state.decisions.values() if d.source == "prior")
        feas = getattr(state, "feasibility", None) or ActionFeasibility()
        wave_lim = min(self.max_anchors_per_tier, int(contract.wave_size))

        for t in self.target_tiers:
            if rt["tier_anchored"].get(t, False):
                continue
            tbl = self.tables.get(t)
            if tbl is None:
                continue
            tot_vis_t = sum(len(v) for v in rt["visited_by_tier_bin"][t].values())
            if tot_vis_t < self.min_visited_before_anchor:
                continue
            last_chk = rt["last_checked_vis"].get(t, 0)
            if last_chk > 0 and tot_vis_t < last_chk + 8:
                continue
            rt["last_checked_vis"][t] = tot_vis_t

            sample_r_act = next(
                (
                    catalog.point[self.reference_tier, c]
                    for c in state.candidates
                    if (self.reference_tier, c) in catalog.point
                ),
                None,
            )
            if sample_r_act is None:
                rt["tier_anchored"][t] = True
                continue
            min_c9b = catalog.estimate(sample_r_act)
            if rem_anchor_bud + 1e-12 < float(self.min_anchors_for_drift) * min_c9b:
                rt["tier_anchored"][t] = True
                continue

            sample_t_act = next(
                (catalog.point[t, c] for c in state.candidates if (t, c) in catalog.point),
                None,
            )
            c_t_unit = catalog.estimate(sample_t_act) if sample_t_act is not None else 0.01
            aff_rem_t = min(float(n_unjudged), state.available / max(c_t_unit, 1e-6))
            n_benefit_scope = max(0.0, float(tot_vis_t) + 0.40 * aff_rem_t)
            if n_benefit_scope < 24.0:
                continue

            off_g = tbl.offline_gold_means()
            off_r = tbl.offline_ref9b_means()
            scored_slots: list[tuple[int, float, int, ActionSpec, str, float]] = []

            for b_idx in self.boundary_bins:
                if b_idx >= tbl.num_bins:
                    continue
                vis_b = rt["visited_by_tier_bin"][t][b_idx]
                if not vis_b:
                    continue
                eligible_cids = [
                    cid
                    for cid in vis_b
                    if cid not in rt["anchor_set"][t]
                    and (self.reference_tier, cid) in catalog.point
                    and catalog.point[self.reference_tier, cid].key not in state.requested
                    and catalog.point[self.reference_tier, cid].key not in catalog.paid
                ]
                if not eligible_cids:
                    continue
                eligible_cids.sort(
                    key=lambda cid: hashlib.sha256(
                        f"a3_anchor|{self.seed}|{t}|{b_idx}|{cid}".encode()
                    ).digest()
                )
                n0_r = tbl.ref9b_alpha[b_idx] + tbl.ref9b_beta[b_idx]
                n0_g = tbl.gold_alpha[b_idx] + tbl.gold_beta[b_idx]
                mu_r = off_r[b_idx]
                s_transfer = self.transfer_prior_scale / (self.transfer_prior_scale + n0_g)
                w_bnd = max(0.25, float(np.exp(-2.5 * abs(off_g[b_idx] - tau0))))
                vis_share = len(vis_b) / float(max(tot_vis_t, 1))
                bin_share = max(0.08, vis_share)
                bin_quota = min(
                    len(eligible_cids),
                    max(self.max_anchors_per_bin, int(round(self.max_anchors_per_tier * vis_share))),
                )

                for slot_k, pick_cid in enumerate(eligible_cids[:bin_quota]):
                    r_act = catalog.point[self.reference_tier, pick_cid]
                    c_9b = catalog.estimate(r_act)
                    sig_now = sqrt(max(0.02, mu_r * (1.0 - mu_r)) / (n0_r + float(slot_k) + 1.0))
                    sig_next = sqrt(max(0.02, mu_r * (1.0 - mu_r)) / (n0_r + float(slot_k) + 2.0))
                    d_sig = max(0.0, sig_now - sig_next)
                    voi_gain = n_benefit_scope * bin_share * a_plus_f * s_transfer * w_bnd * d_sig
                    opp_cost = lam_shadow * c_9b
                    if voi_gain > opp_cost:
                        # Prefer spreading 1st anchor across bins (`-slot_k`) before deeper slots
                        scored_slots.append(
                            (-slot_k, voi_gain / max(c_9b, 1e-12), b_idx, r_act, pick_cid, voi_gain)
                        )

            if len(scored_slots) < self.min_anchors_for_drift:
                continue

            scored_slots.sort(reverse=True, key=lambda row: (row[0], row[1], -row[2]))
            chosen_acts: list[ActionSpec] = []
            chosen_meta: list[tuple[int, str, ActionSpec]] = []
            chosen_gain = 0.0
            chosen_cost = 0.0
            used_cids: set[str] = set()
            bud_left = rem_anchor_bud
            lead_lbl = ""

            for _neg_slot, _roi, b_idx, r_act, pick_cid, v_gain in scored_slots:
                if len(chosen_acts) >= wave_lim:
                    break
                if pick_cid in used_cids:
                    continue
                c_9b = catalog.estimate(r_act)
                if c_9b > bud_left + 1e-12:
                    continue
                if not feas.check(r_act, state, catalog, contract, available=bud_left).feasible:
                    continue
                if not chosen_acts:
                    lead_lbl = f"cal_anchor_9b/{t}/bin{b_idx}"
                chosen_acts.append(r_act)
                chosen_meta.append((b_idx, pick_cid, r_act))
                used_cids.add(pick_cid)
                bud_left -= c_9b
                chosen_cost += c_9b
                chosen_gain += v_gain

            if len(chosen_acts) < self.min_anchors_for_drift:
                continue

            rt["tier_anchored"][t] = True
            for b_idx, pick_cid, r_act in chosen_meta:
                rt["anchors_planned"][t][b_idx].append(pick_cid)
                rt["anchor_set"][t].add(pick_cid)
                rt["all_anchor_action_keys"].add(r_act.key)
            reason_s = lead_lbl if len(chosen_acts) == 1 else f"batched/{lead_lbl}"
            return Proposal(
                tuple(chosen_acts),
                reason_s,
                Plan(reason_s, chosen_cost, step_gain=chosen_gain, step_cost=chosen_cost),
            )

        return None

    def propose_wave(self, state, catalog, contract) -> Proposal:
        rt = self._runtime_state(state)
        self._ingest_new_paid_actions(rt, state, catalog)
        anchor_prop = self._select_voi_anchor_wave(rt, state, catalog, contract)
        if anchor_prop is not None:
            return anchor_prop
        return self.inner.propose_wave(state, catalog, contract)


# ---------------------------------------------------------------------------
# Stage A2.4 / A2.5: S0-First Paired Structure Exploration & Gate Calibration
# ---------------------------------------------------------------------------

DEFAULT_S1_FIXED_GATE: tuple[float, ...] = (0.50,)
DEFAULT_S2_FIXED_GATE: tuple[float, ...] = (0.90, 0.95)

FROZEN_S1_GATE_GRID: tuple[tuple[float, ...], ...] = (
    (0.20,),
    (0.35,),
    (0.50,),
    (0.65,),
    (0.80,),
)
FROZEN_S2_GATE_GRID: tuple[tuple[float, ...], ...] = (
    (0.50, 0.60),
    (0.50, 0.75),
    (0.60, 0.70),
    (0.70, 0.80),
    (0.75, 0.90),
    (0.80, 0.90),
    (0.90, 0.95),
)


def _normalize_gate_tuple(kind: str, thr: Iterable[float]) -> tuple[float, ...]:
    vals = tuple(round(float(x), 6) for x in thr)
    if kind == "S1":
        if len(vals) != 1 or not (0.0 <= vals[0] <= 1.0):
            raise ValueError(f"invalid S1 gate tuple {vals!r}")
        return vals
    if kind == "S2":
        if len(vals) != 2 or not (0.0 <= vals[0] <= 1.0 and 0.0 <= vals[1] <= 1.0):
            raise ValueError(f"invalid S2 gate tuple {vals!r}")
        return vals
    raise ValueError(f"unsupported group kind {kind!r}")


def default_gate_risk_prior(
    kind: str,
    tier: str,
    gate_thr: tuple[float, ...],
    base_stats: GroupRiskStats,
    base_witness_hit: float = 0.80,
) -> tuple[GroupRiskStats, float]:
    """Smooth monotone analytical prior around fixed defaults `(0.50,)` and `(0.90, 0.95)`
    used whenever external-`cal` per-gate statistics are not explicitly supplied.
    """
    if kind == "S1":
        th = float(gate_thr[0])
        if abs(th - 0.50) <= 1e-9:
            return base_stats, 1.0
        # Higher S1 opening threshold closes more groups -> lower empty_open, higher nonempty_close
        d_logit = float(logit(min(0.98, max(0.02, th))))  # 0 at th=0.50
        eo0 = min(0.99, max(0.01, base_stats.empty_open_rate))
        nc0 = min(0.99, max(0.01, base_stats.nonempty_close_rate))
        eo = float(expit(float(logit(eo0)) - 0.95 * d_logit))
        nc = float(expit(float(logit(nc0)) + 0.95 * d_logit))
        return GroupRiskStats(eo, nc, 0.0, 0.0), 1.0

    t0, t1 = float(gate_thr[0]), float(gate_thr[1])
    if abs(t0 - 0.90) <= 1e-9 and abs(t1 - 0.95) <= 1e-9:
        return base_stats, float(base_witness_hit)
    # Lower theta0 closes more groups (`s_0 > theta0`); lower theta1 single-verifies more (`s_0 + s_best >= theta1`)
    d0 = float(logit(0.90)) - float(logit(min(0.99, max(0.01, t0))))  # > 0 when t0 < 0.90
    d1 = float(logit(0.95)) - float(logit(min(0.99, max(0.01, t1))))  # > 0 when t1 < 0.95
    eo0 = min(0.99, max(0.01, base_stats.empty_open_rate))
    nc0 = min(0.99, max(0.01, base_stats.nonempty_close_rate))
    eo = float(expit(float(logit(eo0)) - 0.85 * d0))
    nc = float(expit(float(logit(nc0)) + 0.70 * d0))
    rem_ne = max(1e-4, 1.0 - nc)
    ns_cond0 = min(
        0.99,
        max(0.01, base_stats.nonempty_single_rate / max(1e-4, 1.0 - base_stats.nonempty_close_rate)),
    )
    ns_cond = float(expit(float(logit(ns_cond0)) + 0.80 * d1))
    ns = min(rem_ne, max(0.0, rem_ne * ns_cond))
    es_cond0 = min(
        0.99,
        max(0.01, base_stats.empty_single_rate / max(1e-4, base_stats.empty_open_rate)),
    )
    es_cond = float(expit(float(logit(es_cond0)) + 0.75 * d1))
    es = min(eo, max(0.0, eo * es_cond))
    hit_l0 = float(logit(min(0.99, max(0.05, base_witness_hit))))
    hit_w = float(expit(hit_l0 - 0.25 * max(0.0, d1)))
    return GroupRiskStats(eo, nc, ns, es), hit_w


def _decide_group_gate(
    kind: str,
    gate_thr: tuple[float, ...],
    obs,
    m: int,
    estimator,
    g_act: ActionSpec,
    catalog,
) -> tuple[int, ...]:
    """Counterfactual verification index subset `D_G(theta)` from unpaid-S0 starting point."""
    if obs is None or obs.invalid or obs.overflow:
        return tuple(range(m))
    if kind == "S1":
        p_g = float(estimator.estimate(obs.probabilities[1], g_act, catalog))
        return tuple(ExistenceGate(float(gate_thr[0])).decide(p_g, m))
    probs = obs.probabilities
    p_none, p_only, p_multi = probs[0], probs[1:-1], probs[-1]
    return tuple(
        SelectiveVerifyGate(float(gate_thr[0]), float(gate_thr[1])).decide(p_none, p_only, p_multi)
    )


def _counterfactual_missed_utility(
    member_gains: list[float],
    verified_indices: tuple[int, ...],
    other_top_gains: list[float],
    limit_k: int | None,
) -> float:
    """Exact missed S0 utility on a paired group from unpaid-S0 start without quota double counting."""
    s0_pos = [g for g in member_gains if g >= -1e-15]
    if not s0_pos:
        return 0.0
    ver_set = set(verified_indices)
    grp_pos = [member_gains[j] for j in range(len(member_gains)) if j in ver_set and member_gains[j] >= -1e-15]
    if limit_k is None:
        return max(0.0, fsum(s0_pos) - fsum(grp_pos))
    k_int = int(limit_k)
    if k_int <= 0:
        return 0.0
    top_s0 = sorted(other_top_gains + s0_pos, reverse=True)[:k_int]
    top_grp = sorted(other_top_gains + grp_pos, reverse=True)[:k_int]
    return max(0.0, fsum(top_s0) - fsum(top_grp))


@dataclass(frozen=True)
class VNextExplorationGroupPolicy(VNextGroupPolicy):
    """Stage A2.4 / A2.5 controller: S0-first whole-group exploration under budget `alpha * B`,
    reusing paid same-tier S0 results and counterfactually calibrating S1/S2 risk & gates (§3.4, §4.2).

    - `A2.4`: `calibrate_risk_and_gates=False, allow_gate_tuning=False`
      Shares identical `alpha` exploration prefix, reuses paid S0 observations, updates bucket
      selectivity & fixed-gate branch frequencies, keeps fixed gates `(0.50)` / `(0.90, 0.95)`,
      and disables paired S0-disagreement risk updates.
    - `A2.4b` (ablation): `calibrate_risk_and_gates=True, allow_gate_tuning=False`
      Adds paired S0-disagreement shrinkage risk estimation & risk-based exit at fixed gates.
    - `A2.5`: `calibrate_risk_and_gates=True, allow_gate_tuning=True`
      Replays frozen S1/S2 gate grids counterfactually from unpaid-S0 start, estimates separate
      close-branch & single-verify residual missed-value risks shrunk toward offline priors, and
      dynamically selects per-slice gates or exits unprofitable structures.
    """

    explore_alpha: float = 0.05
    calibrate_risk_and_gates: bool = True
    allow_gate_tuning: bool = True
    s1_gate_grid: tuple[tuple[float, ...], ...] = FROZEN_S1_GATE_GRID
    s2_gate_grid: tuple[tuple[float, ...], ...] = FROZEN_S2_GATE_GRID
    gate_risk_priors: Mapping = field(default_factory=dict)
    branch_prior_strength: float = 2.0
    risk_prior_strength: float = 3.0
    min_groups_for_explore: int = 6
    max_explore_groups_per_slice: int = 4
    min_pairs_for_gate_switch: int = 2
    physical_rho_cap: float = 0.95
    gate_tune_max_pi_post: float | None = None
    gate_tune_max_p2plus: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if not (0.0 <= self.explore_alpha <= 1.0):
            raise ValueError("explore_alpha must lie in [0.0, 1.0]")
        if self.branch_prior_strength <= 0.0 or self.risk_prior_strength <= 0.0:
            raise ValueError("prior strengths must be > 0")
        if self.min_groups_for_explore < 1 or self.max_explore_groups_per_slice < 1:
            raise ValueError("invalid explore group count thresholds")
        s1_grid = tuple(_normalize_gate_tuple("S1", g) for g in self.s1_gate_grid)
        s2_grid = tuple(_normalize_gate_tuple("S2", g) for g in self.s2_gate_grid)
        if DEFAULT_S1_FIXED_GATE not in s1_grid:
            s1_grid = tuple(sorted((*s1_grid, DEFAULT_S1_FIXED_GATE)))
        if DEFAULT_S2_FIXED_GATE not in s2_grid:
            s2_grid = tuple(sorted((*s2_grid, DEFAULT_S2_FIXED_GATE)))
        object.__setattr__(self, "s1_gate_grid", s1_grid)
        object.__setattr__(self, "s2_gate_grid", s2_grid)

        norm_gp: dict[tuple[str, str, tuple[float, ...]], tuple[GroupRiskStats, float]] = {}
        ser_gp: dict[str, dict] = {}
        for k_raw, v_raw in self.gate_risk_priors.items():
            if isinstance(k_raw, tuple) and len(k_raw) == 3:
                kd, tr, th = str(k_raw[0]), str(k_raw[1]), _normalize_gate_tuple(str(k_raw[0]), k_raw[2])
            elif isinstance(k_raw, str):
                parts = k_raw.split(":")
                kd, tr = parts[0], parts[1]
                th = _normalize_gate_tuple(kd, [float(x) for x in parts[2].split(",")])
            else:
                raise TypeError(f"unexpected gate_risk_priors key {k_raw!r}")
            if isinstance(v_raw, tuple) and len(v_raw) == 2:
                st_v = _coerce_group_stats_val(v_raw[0])
                hw_v = max(0.05, min(1.0, float(v_raw[1])))
            elif isinstance(v_raw, Mapping):
                st_v = _coerce_group_stats_val(v_raw["stats"])
                hw_v = max(0.05, min(1.0, float(v_raw.get("witness_hit", 0.80))))
            else:
                st_v = _coerce_group_stats_val(v_raw)
                hw_v = self.witness_hit_rates.get(tr, 0.80)
            norm_gp[kd, tr, th] = (st_v, hw_v)
            th_s = ",".join(f"{x:.4f}" for x in th)
            ser_gp[f"{kd}:{tr}:{th_s}"] = {"stats": st_v, "witness_hit": hw_v}
        object.__setattr__(self, "gate_risk_priors", ser_gp)
        object.__setattr__(self, "_gate_priors_map", norm_gp)

    def _gate_prior_for(self, kind: str, tier: str, gate_thr: tuple[float, ...]) -> tuple[GroupRiskStats, float]:
        val = self._gate_priors_map.get((kind, tier, gate_thr))
        if val is not None:
            return val
        base_st = self._risk_map.get((kind, tier), COLD_START_GROUP_RISK_STATS[kind, tier])
        base_hit = self.witness_hit_rates.get(tier, 0.80)
        return default_gate_risk_prior(kind, tier, gate_thr, base_st, base_hit)

    def _explore_rt(self, state) -> dict:
        key = ("_vnext_explore_rt", id(self))
        rt = state.memory.get(key)
        if rt is not None:
            return rt
        rt = {
            "initialized": False,
            "prefix_done": False,
            "prefix_snapshot_taken": False,
            "prefix_end_wave": 0,
            "prefix_dispatched_keys": (),
            "prefix_returned": (),
            "prefix_total_cost_sec": 0.0,
            "explore_budget_cap": 0.0,
            "preplanned_s0_keys": frozenset(),
            "explore_action_keys_order": [],
            "explore_action_keys_set": set(),
            "explore_s0_keys": set(),
            "explore_s1_keys": set(),
            "explore_s2_keys": set(),
            "explore_random_cids": set(),
            "units": [],  # list of dicts for (b_name, tier, k)
            "aborted_slices": set(),  # (b_name, tier, kind, k)
            "slice_corr_empty": {},  # (b_name, tier, k) -> (n_sample, e_obs_hard, e_obs_soft, indep_approx)
            "selected_gates_history": {},  # (b_name, tier, kind, k) -> tuple[float, ...]
            "gate_switches": {},  # (b_name, tier, kind, k) -> (default_thr, chosen_thr)
            "legal_groups_total": 0,
            "phys_prescreen_groups": 0,
            "initial_stall_stage": "",
            "prod_s1_keys": set(),
            "prod_s2_keys": set(),
            "prod_actions_by_slice": {},
            "_wave_elig_gains": None,
        }
        state.memory[key] = rt
        return rt

    def _explore_spent_sec(self, rt: dict, catalog) -> float:
        return fsum(
            catalog.price(catalog.actions[ak])
            for ak in rt["explore_action_keys_order"]
            if ak in catalog.paid
        )

    def _record_explore_key(self, rt: dict, act: ActionSpec) -> None:
        if act.key not in rt["explore_action_keys_set"]:
            rt["explore_action_keys_set"].add(act.key)
            rt["explore_action_keys_order"].append(act.key)
            if act.kind == "S0":
                rt["explore_s0_keys"].add(act.key)
            elif act.kind == "S1":
                rt["explore_s1_keys"].add(act.key)
            elif act.kind == "S2":
                rt["explore_s2_keys"].add(act.key)

    def _bucket_posteriors(
        self,
        b_name: str,
        part: tuple[str, ...],
        cursor: int,
        state,
        catalog,
        tier_w: dict[str, float],
        high_tiers: set[str],
    ) -> tuple[float, float, float, int]:
        """Include SRSWOR exploration group members alongside Wave-0 uniform probes in unbiased tail prior."""
        if not self.enable_groups:
            return super()._bucket_posteriors(
                b_name, part, cursor, state, catalog, tier_w, high_tiers
            )
        rt = self._explore_rt(state)
        old_probes = state.memory.get("probe_sample_ids")
        exp_cids = rt["explore_random_cids"]
        if exp_cids:
            base_set = old_probes if isinstance(old_probes, (set, frozenset)) else frozenset(old_probes or ())
            state.memory["probe_sample_ids"] = base_set | frozenset(exp_cids)
        try:
            return super()._bucket_posteriors(
                b_name, part, cursor, state, catalog, tier_w, high_tiers
            )
        finally:
            if exp_cids:
                if old_probes is None:
                    state.memory.pop("probe_sample_ids", None)
                else:
                    state.memory["probe_sample_ids"] = old_probes

    def _init_exploration_plan(self, rt: dict, state, catalog, contract) -> None:
        """Build the deterministic, risk-update-independent SRSWOR whole-group exploration plan."""
        rt["initialized"] = True
        explore_cap = (
            self.explore_alpha * float(contract.budget)
            if isfinite(contract.budget) and contract.budget > 0.0
            else 0.0
        )
        rt["explore_budget_cap"] = explore_cap

        # Snapshot pre-determined independent S0 scan actions without mutating controller memory
        if self.explore_alpha > 0.0 and explore_cap > 1e-12:
            saved_mem_keys = (
                "_vnext_cursors",
                "_vnext_last_lam",
                "_vnext_paid_s0",
                "_vnext_inc_bstate",
                "_vnext_inc_up",
                "_vnext_inc_pair_spent",
                "_vnext_drift_tracker",
                "_a4_wave_log",
                "_a4_prev_mu",
            )
            saved_mem = {mk: state.memory[mk] for mk in saved_mem_keys if mk in state.memory}
            if "_vnext_cursors" in saved_mem:
                saved_mem["_vnext_cursors"] = (
                    saved_mem["_vnext_cursors"][0],
                    dict(saved_mem["_vnext_cursors"][1]),
                )
            try:
                indep_s0_prop = VNextS0Policy.propose_wave(self, state, catalog, contract)
            finally:
                for mk in saved_mem_keys:
                    if mk in saved_mem:
                        state.memory[mk] = saved_mem[mk]
                    else:
                        state.memory.pop(mk, None)
            preplanned_s0 = frozenset(a.key for a in indep_s0_prop.actions if a.kind == "S0")
        else:
            preplanned_s0 = frozenset()
        rt["preplanned_s0_keys"] = preplanned_s0

        grp_index = self._contained_groups_index(state, catalog)
        ref_tier = self.tiers[0]

        # Count legal contained whole groups & physically viable groups (`rho_phys < physical_rho_cap`)
        legal_total = 0
        phys_total = 0
        for b_name in state.partitions:
            seen_m_b: set[tuple[str, ...]] = set()
            for k in self.group_sizes:
                for kd in self.group_structures:
                    for g in grp_index.get((b_name, ref_tier, kd, k), ()):
                        if g.members not in seen_m_b:
                            seen_m_b.add(g.members)
                            legal_total += 1
                            c_0 = fsum(catalog.price(catalog.point[ref_tier, m]) for m in g.members)
                            if c_0 > 1e-12 and (catalog.price(g) / c_0) < self.physical_rho_cap:
                                phys_total += 1
        rt["legal_groups_total"] = legal_total
        rt["phys_prescreen_groups"] = phys_total

        if legal_total == 0:
            rt["initial_stall_stage"] = "no_unlocked_contained_groups"
            rt["prefix_done"] = True
            return
        if phys_total == 0:
            rt["initial_stall_stage"] = "physical_prescreen"
            rt["prefix_done"] = True
            return
        if self.explore_alpha <= 0.0 or explore_cap <= 1e-12:
            rt["initial_stall_stage"] = "alpha_zero"
            rt["prefix_done"] = True
            return

        # Estimate initial bucket priorities, active tiers, and initial shadow price `lam_0`
        tier_w, high_tiers = self._tier_weights()
        avail = state.available
        wave_cap = min(int(self.max_actions_per_wave), int(contract.wave_size))
        topk_info = (
            _wave_topk_cache(state, contract)
            if (contract.limit is not None and len(state.returned) >= contract.limit)
            else None
        )
        mu_disc = topk_info["kth_gain"] if topk_info is not None else 0.0

        bucket_meta: list[tuple[float, int, str, float, list[tuple[tuple, float, float, float, float]], dict[str, float], int]] = []
        knap_0: list[tuple[float, float]] = []
        for b_idx, (b_name, part) in enumerate(state.partitions.items()):
            rem_cids = [cid for cid in part if state.decisions[cid].source == "prior"]
            if not rem_cids:
                continue
            pi_f, pi_t, _pi_u, _nh = self._bucket_posteriors(
                b_name, part, 0, state, catalog, tier_w, high_tiers
            )
            t_costs: dict[str, float] = {}
            for t in self.tiers:
                cs = [
                    catalog.estimate(catalog.point[t, c])
                    for c in rem_cids[:wave_cap]
                    if (t, c) in catalog.point
                ]
                if cs:
                    t_costs[t] = fsum(cs) / len(cs)
            s0_pts: list[tuple[tuple, float, float, float, float]] = []
            for t, cd in t_costs.items():
                gd = self._single_discovery_gain(pi_f, t, mu_disc, contract)
                if gd > 1e-15:
                    s0_pts.append((("S0", t, 1, "direct"), cd, gd, cd, gd))
                    cp, gp = self._expected_cascade_plan(
                        t, pi_f, mu_disc, cd, gd, t_costs, state, catalog, contract
                    )
                    if cp > cd + 1e-12 and gp > gd + 1e-15:
                        s0_pts.append((("S0", t, 1, "cascade"), cp, gp, cd, gd))
            s0_hull = _pareto_plan_hull(s0_pts)
            if not s0_hull:
                continue
            best_roi = max(pt[2] / max(pt[1], 1e-12) for pt in s0_hull)
            bucket_meta.append((best_roi, -b_idx, b_name, pi_f, s0_hull, t_costs, len(rem_cids)))
            n_vol = (
                float(len(rem_cids))
                if contract.limit is None
                else min(float(len(rem_cids)), max(float(wave_cap), float(contract.limit)) / max(pi_t, 0.02))
            )
            pc, pg = 0.0, 0.0
            for _pid, cp, gp, _cs, _gs in s0_hull:
                if cp - pc > 1e-12 and gp - pg > 1e-15:
                    knap_0.append(((gp - pg) / (cp - pc), n_vol * (cp - pc)))
                pc, pg = cp, gp

        knap_0.sort(key=lambda x: -x[0])
        acc_c = 0.0
        lam_0 = 0.0
        for slp, sc in knap_0:
            if acc_c + sc > avail + 1e-12:
                lam_0 = slp
                break
            acc_c += sc
        eff_lam_0 = lam_0 * (1.0 - 1e-6)

        # Rank buckets in execution ROI order so active frontier buckets are explored before unvisited tail buckets
        bucket_meta.sort(reverse=True)
        probe_set = state.memory.get("probe_sample_ids") or frozenset()

        candidate_units: list[tuple[float, dict]] = []
        any_amortizable = False
        any_budget_blocked = False
        rem_exp_bud = explore_cap
        rem_tot_bud = avail

        for _b_roi, _nb_idx, b_name, pi_0, s0_hull, t_costs, n_rem_items in bucket_meta:
            best_s0_pt = max(s0_hull, key=lambda pt: (pt[2] - eff_lam_0 * pt[1], -pt[1], pt[2]))
            t_s0_opt = best_s0_pt[0][1]
            s0_surplus = best_s0_pt[2] - eff_lam_0 * best_s0_pt[1]

            # Uncertainty-aware lower selectivity bound for potential saving pre-screen
            n_probes_b = sum(1 for c in state.partitions[b_name] if c in probe_set)
            se_pi = sqrt(pi_0 * (1.0 - pi_0) / float(self.prior_strength + n_probes_b + 1.0))
            pi_opt = max(0.0, pi_0 - 0.5 * se_pi)

            # Evaluate candidate (tier, k) pairs in this bucket and pick the highest potential surplus unit
            best_unit_for_bucket: tuple[float, dict, float, float] | None = None
            cand_tiers = list(dict.fromkeys([t_s0_opt, *[t for t in self.tiers if t in t_costs]]))

            for t in cand_tiers:
                g_item_t = self._single_discovery_gain(pi_0, t, mu_disc, contract)
                if g_item_t <= 1e-15:
                    continue
                for k in sorted(self.group_sizes, reverse=True):
                    by_kind: dict[str, dict[tuple[str, ...], ActionSpec]] = {}
                    for kd in self.group_structures:
                        gs_kd = grp_index.get((b_name, t, kd, k), ())
                        if gs_kd:
                            by_kind[kd] = {
                                g.members: g
                                for g in gs_kd
                                if all(state.decisions[m].source != "rule" for m in g.members)
                            }
                    if not by_kind:
                        continue
                    common_members = sorted(
                        set.intersection(*(set(d.keys()) for d in by_kind.values()))
                        if len(by_kind) > 1
                        else set(next(iter(by_kind.values())).keys())
                    )
                    n_pop = len(common_members)
                    if n_pop < self.min_groups_for_explore:
                        continue

                    sample_slice = common_members[: min(n_pop, 48)]
                    c0_mean = fsum(
                        fsum(catalog.price(catalog.point[t, m]) for m in M) for M in sample_slice
                    ) / float(len(sample_slice))
                    if c0_mean <= 1e-12:
                        continue

                    q_emp_opt = (1.0 - pi_opt) ** k
                    q_sng_opt = float(k) * pi_opt * ((1.0 - pi_opt) ** max(1, k - 1))
                    viable_kinds: list[tuple[float, str, float]] = []
                    for kd, map_kd in by_kind.items():
                        cg_mean = fsum(catalog.price(map_kd[M]) for M in sample_slice) / float(
                            len(sample_slice)
                        )
                        rho_kd = cg_mean / c0_mean
                        if rho_kd >= self.physical_rho_cap:
                            continue
                        if kd == "S1":
                            c_opt = cg_mean + (1.0 - q_emp_opt) * c0_mean
                        else:
                            f_opt_s2 = q_sng_opt * (1.0 / float(k)) + max(
                                0.0, 1.0 - q_emp_opt - q_sng_opt
                            )
                            c_opt = cg_mean + f_opt_s2 * c0_mean
                        save_kd = c0_mean - c_opt
                        # Potential per-item surplus gain over best S0 plan on `s0_hull`
                        item_surp = g_item_t - eff_lam_0 * (c_opt / float(k))
                        net_adv_per_grp = float(k) * (item_surp - s0_surplus)
                        val_kd = max(
                            net_adv_per_grp,
                            max(eff_lam_0, 1e-3) * save_kd if t == t_s0_opt else -1.0,
                        )
                        if save_kd > 1e-9 and val_kd > 1e-9:
                            viable_kinds.append((val_kd, kd, save_kd))

                    if not viable_kinds:
                        continue
                    viable_kinds.sort(reverse=True)
                    both_kinds = tuple(kd for _v, kd, _sv in viable_kinds)
                    best_single_kind = (viable_kinds[0][1],)
                    save_per_grp = viable_kinds[0][2]
                    val_per_grp = viable_kinds[0][0]

                    # Seeded SRSWOR over `common_members` — strictly ZERO S0 score readings used
                    ranked_frame = sorted(
                        common_members,
                        key=lambda M: hashlib.sha256(
                            f"a24_srswor|{self.seed}|{b_name}|{t}|k{k}|{','.join(M)}".encode()
                        ).digest(),
                    )

                    max_n = min(self.max_explore_groups_per_slice, max(1, n_pop // 4))
                    cand_allocs: list[tuple[int, tuple[str, ...]]] = []
                    for ng in range(max_n, 0, -1):
                        if len(both_kinds) > 1:
                            cand_allocs.append((ng, both_kinds))
                        cand_allocs.append((ng, best_single_kind))

                    chosen_for_tk: tuple[float, dict, float, float] | None = None
                    for ng, kds in cand_allocs:
                        picked_M = tuple(ranked_frame[:ng])
                        unpaid_s0 = [
                            catalog.point[t, m]
                            for M in picked_M
                            for m in M
                            if state.decisions[m].source != "rule"
                            and catalog.point[t, m].key not in catalog.paid
                        ]
                        exp_s0 = [pt for pt in unpaid_s0 if pt.key not in preplanned_s0]
                        grp_acts = [by_kind[kd][M] for kd in kds for M in picked_M]
                        c_exp_need = fsum(catalog.estimate(a) for a in exp_s0) + fsum(
                            catalog.estimate(g) for g in grp_acts
                        )
                        c_tot_need = fsum(catalog.estimate(a) for a in unpaid_s0) + fsum(
                            catalog.estimate(g) for g in grp_acts
                        )
                        avail_after = max(0.0, rem_tot_bud - c_tot_need)
                        c_opt_est = max(1e-6, c0_mean - save_per_grp)
                        n_post = min(float(max(0, n_pop - ng)), avail_after / c_opt_est)
                        if n_post * save_per_grp <= c_exp_need + 1e-9:
                            continue
                        any_amortizable = True
                        if c_exp_need > rem_exp_bud + 1e-12 or c_tot_need > rem_tot_bud + 1e-12:
                            any_budget_blocked = True
                            continue
                        net_expected = n_post * val_per_grp - max(eff_lam_0, 1e-3) * c_exp_need
                        if net_expected <= 0.0:
                            continue
                        u_dict = {
                            "bucket": b_name,
                            "tier": t,
                            "k": k,
                            "population_size": n_pop,
                            "sample_size": ng,
                            "inclusion_prob": round(float(ng) / float(n_pop), 6),
                            "sampled_members": picked_M,
                            "planned_kinds": kds,
                            "active_kinds": kds,
                            "group_actions": {
                                kd: tuple(by_kind[kd][M] for M in picked_M) for kd in kds
                            },
                            "c0_mean": c0_mean,
                            "pi_0": pi_0,
                            "s0_done": False,
                            "s0_checked": False,
                            "kinds_done": set(),
                            "status": "planned",
                        }
                        chosen_for_tk = (net_expected, u_dict, c_exp_need, c_tot_need)
                        break

                    if chosen_for_tk is not None:
                        if best_unit_for_bucket is None or chosen_for_tk[0] > best_unit_for_bucket[0]:
                            best_unit_for_bucket = chosen_for_tk

            if best_unit_for_bucket is not None:
                net_ev, u_dict, c_exp_u, c_tot_u = best_unit_for_bucket
                candidate_units.append((net_ev, u_dict))
                rem_exp_bud = max(0.0, rem_exp_bud - c_exp_u)
                rem_tot_bud = max(0.0, rem_tot_bud - c_tot_u)
                if rem_exp_bud <= 1e-9:
                    break

        if not candidate_units:
            rt["initial_stall_stage"] = (
                "explore_budget_too_small" if any_budget_blocked else "no_amortizable_saving"
            )
            rt["prefix_done"] = True
            return

        rt["units"] = [u for _ev, u in candidate_units]
        rt["initial_stall_stage"] = "exploring"

    def _step_exploration_prefix(
        self,
        rt: dict,
        feas: ActionFeasibility,
        wave_cap: int,
        state,
        catalog,
        contract,
    ) -> Proposal | None:
        """Advance Phase-1 S0-first whole-group exploration waves until all allocated units finish."""
        if rt["prefix_done"]:
            return None

        exp_cap = rt["explore_budget_cap"]
        exp_spent = self._explore_spent_sec(rt, catalog)
        rem_exp = max(0.0, exp_cap - exp_spent)
        avail = state.available
        preplanned_s0: frozenset[str] = rt["preplanned_s0_keys"]

        for u in rt["units"]:
            if u["status"] in ("completed", "aborted_after_s0_dense", "aborted_budget_s0", "aborted_budget_group"):
                continue
            b_name = u["bucket"]
            tier = u["tier"]
            k = u["k"]
            sampled_M: tuple[tuple[str, ...], ...] = u["sampled_members"]

            # Step 2: Complete same-tier S0 across ALL members of `sampled_M` first
            if not u["s0_done"]:
                need_s0: list[ActionSpec] = []
                seen_need_s0: set[str] = set()
                for M in sampled_M:
                    for cid in M:
                        if state.decisions[cid].source == "rule":
                            continue
                        pt = catalog.point[tier, cid]
                        if pt.key not in catalog.paid and pt.key not in state.requested and pt.key not in seen_need_s0:
                            need_s0.append(pt)
                            seen_need_s0.add(pt.key)
                if need_s0:
                    # Verify full-pair reservation (remaining unpaid S0 + paired S1/S2 group calls)
                    # fits in both `state.available` (post-commitment) and `rem_exp` before dispatching!
                    c_s0_tot_rem = fsum(catalog.estimate(pt) for pt in need_s0)
                    c_s0_exp_rem = fsum(
                        catalog.estimate(pt) for pt in need_s0 if pt.key not in preplanned_s0
                    )
                    kds_plan: tuple[str, ...] = tuple(u["planned_kinds"])
                    c_grp_both = fsum(
                        catalog.estimate(g)
                        for kd in kds_plan
                        for g in u["group_actions"][kd]
                        if g.key not in catalog.paid and g.key not in state.requested
                    )
                    if (
                        c_s0_tot_rem + c_grp_both <= avail + 1e-12
                        and c_s0_exp_rem + c_grp_both <= rem_exp + 1e-12
                    ):
                        pass
                    elif len(kds_plan) > 1:
                        kd0 = kds_plan[0]
                        c_grp_one = fsum(
                            catalog.estimate(g)
                            for g in u["group_actions"][kd0]
                            if g.key not in catalog.paid and g.key not in state.requested
                        )
                        if (
                            c_s0_tot_rem + c_grp_one <= avail + 1e-12
                            and c_s0_exp_rem + c_grp_one <= rem_exp + 1e-12
                        ):
                            u["planned_kinds"] = (kd0,)
                            u["active_kinds"] = (kd0,)
                        else:
                            u["status"] = "aborted_budget_s0"
                            continue
                    else:
                        u["status"] = "aborted_budget_s0"
                        continue

                    target_batch_n = min(len(need_s0), wave_cap)
                    batch_s0: list[ActionSpec] = []
                    cur_tot = avail
                    cur_exp = rem_exp
                    for pt in need_s0[:target_batch_n]:
                        c_pt = catalog.estimate(pt)
                        is_exp_s0 = pt.key not in preplanned_s0
                        if is_exp_s0 and c_pt > cur_exp + 1e-12:
                            break
                        res = feas.check(pt, state, catalog, contract, available=cur_tot)
                        if not res.feasible:
                            break
                        batch_s0.append(pt)
                        cur_tot -= res.immediate_cost + res.commit_cost
                        if is_exp_s0:
                            cur_exp -= c_pt
                    if len(batch_s0) < target_batch_n:
                        u["status"] = "aborted_budget_s0"
                        continue
                    for pt in batch_s0:
                        rt["explore_random_cids"].add(pt.members[0])
                        if pt.key not in preplanned_s0:
                            self._record_explore_key(rt, pt)
                    c_w = fsum(catalog.estimate(a) for a in batch_s0)
                    r_name = f"structure_cal_s0/{b_name}/{tier}/k{k}"
                    lbl = r_name if len(batch_s0) == 1 else f"batched/{r_name}"
                    return Proposal(tuple(batch_s0), lbl, Plan(lbl, c_w, step_gain=0.0, step_cost=c_w))

                # Verify all non-rule members actually settled in `catalog.paid`
                all_paid = all(
                    state.decisions[cid].source == "rule" or catalog.point[tier, cid].key in catalog.paid
                    for M in sampled_M
                    for cid in M
                )
                if not all_paid:
                    u["status"] = "aborted_budget_s0"
                    continue
                for M in sampled_M:
                    for cid in M:
                        if state.decisions[cid].source != "rule":
                            rt["explore_random_cids"].add(cid)
                u["s0_done"] = True

            # Bucket-level empty-group correlation check & all-or-nothing dense-bucket abort
            if not u["s0_checked"]:
                u["s0_checked"] = True
                n_s = len(sampled_M)
                empty_hard_cnt = 0
                empty_soft_sum = 0.0
                le1_hard_cnt = 0
                pos_members = 0
                tot_members = 0
                for M in sampled_M:
                    pos_in_g = 0
                    p_emp_g = 1.0
                    for cid in M:
                        d_c = state.decisions[cid]
                        p_c = float(d_c.probability) if d_c.probability is not None else 0.0
                        tot_members += 1
                        if d_c.eligible and contract.gain(p_c) >= -1e-15:
                            pos_in_g += 1
                            pos_members += 1
                        p_emp_g *= max(0.0, min(1.0, 1.0 - p_c))
                    if pos_in_g == 0:
                        empty_hard_cnt += 1
                    if pos_in_g <= 1:
                        le1_hard_cnt += 1
                    empty_soft_sum += p_emp_g

                q_obs = (float(pos_members) / float(tot_members)) if tot_members > 0 else 0.0
                e_hard = float(empty_hard_cnt) / float(max(1, n_s))
                e_soft = empty_soft_sum / float(max(1, n_s))
                le1_hard = float(le1_hard_cnt) / float(max(1, n_s))
                p1_hard = max(0.0, le1_hard - e_hard)
                p2plus_hard = max(0.0, 1.0 - le1_hard)
                indep_approx = (1.0 - q_obs) ** k
                indep_p1 = float(k) * q_obs * ((1.0 - q_obs) ** max(1, k - 1))
                indep_p2plus = max(0.0, 1.0 - indep_approx - indep_p1)

                pi_0 = float(u["pi_0"])
                pi_post = (self.prior_strength * pi_0 + float(pos_members)) / (
                    self.prior_strength + float(max(1, tot_members))
                )
                rt["slice_corr_empty"][b_name, tier, k] = (
                    n_s,
                    round(e_hard, 6),
                    round(e_soft, 6),
                    round(indep_approx, 6),
                )
                rt.setdefault("slice_comp_stats", {})[b_name, tier, k] = {
                    "n_s": int(n_s),
                    "p0_emp": round(e_hard, 6),
                    "p1_emp": round(p1_hard, 6),
                    "p2plus_emp": round(p2plus_hard, 6),
                    "n_multi_groups": int(n_s - le1_hard_cnt),
                    "indep_p0": round(indep_approx, 6),
                    "indep_p1": round(indep_p1, 6),
                    "indep_p2plus": round(indep_p2plus, 6),
                    "q_obs": round(q_obs, 6),
                    "pi_post": round(pi_post, 6),
                }
                e_prior = (1.0 - pi_post) ** k
                le1_prior = min(
                    1.0, e_prior + float(k) * pi_post * ((1.0 - pi_post) ** max(1, k - 1))
                )
                e_post = (1.0 * e_prior + float(n_s) * max(e_hard, e_soft)) / (1.0 + float(n_s))
                le1_post = max(
                    e_post,
                    (1.0 * le1_prior + float(n_s) * le1_hard) / (1.0 + float(n_s)),
                )

                c0_m = float(u["c0_mean"])
                surviving_kinds: list[str] = []
                for kd in u["planned_kinds"]:
                    g_list = u["group_actions"][kd]
                    cg_m = fsum(catalog.estimate(g) for g in g_list) / float(len(g_list))
                    if kd == "S1":
                        c_ideal = cg_m + (1.0 - e_post) * c0_m
                    else:
                        f_ideal_s2 = (le1_post - e_post) * (1.0 / float(k)) + (1.0 - le1_post)
                        c_ideal = cg_m + f_ideal_s2 * c0_m
                    if c_ideal < 0.99 * c0_m:
                        surviving_kinds.append(kd)
                    else:
                        rt["aborted_slices"].add((b_name, tier, kd, k))

                u["active_kinds"] = tuple(surviving_kinds)
                if not surviving_kinds:
                    u["status"] = "aborted_after_s0_dense"
                    continue

            # Step 3: Dispatch paired S1 / S2 group calls across ALL `sampled_M` (no cherry-picking!)
            for kd in u["active_kinds"]:
                if kd in u["kinds_done"]:
                    continue
                g_acts = [
                    g
                    for g in u["group_actions"][kd]
                    if g.key not in catalog.paid and g.key not in state.requested
                ]
                if not g_acts:
                    u["kinds_done"].add(kd)
                    continue
                # Whole-batch all-or-nothing check so every structure in `u` has unbiased full coverage
                c_batch = fsum(catalog.estimate(g) for g in g_acts)
                if len(g_acts) <= wave_cap and c_batch <= rem_exp + 1e-12 and c_batch <= avail + 1e-12:
                    ok_all = all(
                        feas.check(
                            g,
                            state,
                            catalog,
                            contract,
                            available=avail,
                            allow_paired_calibration=True,
                        ).feasible
                        for g in g_acts
                    )
                    if ok_all:
                        for g in g_acts:
                            self._record_explore_key(rt, g)
                        r_name = f"structure_cal_group/{b_name}/{tier}/{kd}/k{k}"
                        lbl = r_name if len(g_acts) == 1 else f"batched/{r_name}"
                        return Proposal(
                            tuple(g_acts),
                            lbl,
                            Plan(lbl, c_batch, step_gain=0.0, step_cost=c_batch),
                        )
                u["status"] = "aborted_budget_group"
                break

            if u["status"] not in ("aborted_budget_group", "aborted_after_s0_dense", "aborted_budget_s0"):
                if set(u["active_kinds"]) <= u["kinds_done"]:
                    u["status"] = "completed"

        # All planned units have finished or terminated: lock the immutable shared prefix snapshot!
        rt["prefix_done"] = True
        self._capture_prefix_snapshot(rt, state, catalog)
        return None

    def _capture_prefix_snapshot(self, rt: dict, state, catalog) -> None:
        if rt["prefix_snapshot_taken"]:
            return
        rt["prefix_snapshot_taken"] = True
        rt["prefix_end_wave"] = int(state.wave)
        rt["prefix_dispatched_keys"] = tuple(catalog.paid.keys())
        rt["prefix_returned"] = tuple(state.returned)
        feat_spent = fsum(catalog.paid_feature_charges.values())
        act_spent = fsum(catalog.price(catalog.actions[k]) for k in catalog.paid)
        # Exact ledger spend up to prefix boundary
        rt["prefix_total_cost_sec"] = round(act_spent + feat_spent, 9)

    def _completed_pairs_for_slice(
        self,
        rt: dict,
        b_name: str,
        tier: str,
        kind: str,
        k: int,
        state,
        catalog,
    ) -> list[ActionSpec]:
        """Return completed full-paired exploration group specs `(all members S0 paid + group paid)`."""
        paired: list[ActionSpec] = []
        for u in rt["units"]:
            if u["bucket"] != b_name or u["tier"] != tier or u["k"] != k:
                continue
            if kind not in u["group_actions"]:
                continue
            for g in u["group_actions"][kind]:
                if g.key not in catalog.paid:
                    continue
                if all(
                    state.decisions[m].source == "rule"
                    or (
                        catalog.point[tier, m].key in catalog.paid
                        and not catalog.paid[catalog.point[tier, m].key].invalid
                    )
                    for m in g.members
                ):
                    paired.append(g)
        return paired

    def _production_fallback_for_slice(
        self,
        rt: dict,
        sk: tuple[str, str, str, int],
        active_gate: tuple[float, ...],
        state,
        catalog,
    ) -> tuple[int, float] | None:
        """Realized fallback cost ratio strictly over non-exploration production groups at `active_gate`."""
        dispatched_sk = rt["prod_actions_by_slice"].get(sk)
        if not dispatched_sk:
            return None
        exp_keys = rt["explore_action_keys_set"]
        act_thr_map = state.memory.get("action_thresholds") or {}
        prod_gs = [
            g
            for g in dispatched_sk
            if g.key in catalog.paid
            and g.key not in exp_keys
            and tuple(act_thr_map.get(g.key, active_gate)) == active_gate
        ]
        if not prod_gs:
            return None
        fb_c = 0.0
        base_c = 0.0
        for g in prod_gs:
            fb_keys = state.fallbacks.get(g.key, ())
            fb_c += fsum(catalog.price(catalog.actions[fk]) for fk in fb_keys if fk in catalog.actions)
            base_c += fsum(
                catalog.price(catalog.point[g.tier, m])
                for m in g.members
                if state.decisions[m].source != "rule"
            )
        return (len(prod_gs), min(1.0, max(0.0, fb_c / base_c))) if base_c > 1e-12 else None

    def _prior_gate_metrics(
        self,
        kind: str,
        tier: str,
        k: int,
        gate_thr: tuple[float, ...],
        pi_b: float,
        q_empty: float,
        mu_disc: float,
        contract,
    ) -> tuple[float, float, float, float, float, float, float, float, float]:
        """Return `(p_close_0, p_single_0, p_expand_0, f_prior, l_close_0, l_single_0, v_pos_0, f_neg_0, reach_neg_0)`."""
        st, hit_w = self._gate_prior_for(kind, tier, gate_thr)
        q_ne = max(0.0, 1.0 - q_empty)
        e_pos_cond = max(1.0, (float(k) * pi_b) / max(q_ne, 1e-6))
        nc_eff = min(1.0, max(0.0, st.nonempty_close_rate ** min(e_pos_cond, 4.0)))

        if kind == "S1":
            p_close_0 = q_empty * (1.0 - st.empty_open_rate) + q_ne * nc_eff
            p_single_0 = 0.0
            p_expand_0 = max(0.0, 1.0 - p_close_0)
            f_prior = p_expand_0
        else:
            ns_eff = min(max(0.0, 1.0 - nc_eff), st.nonempty_single_rate)
            p_close_0 = q_empty * (1.0 - st.empty_open_rate) + q_ne * nc_eff
            p_single_0 = q_empty * st.empty_single_rate + q_ne * ns_eff
            p_expand_0 = max(0.0, 1.0 - p_close_0 - p_single_0)
            f_prior = p_single_0 * (1.0 / float(k)) + p_expand_0

        # Prior expected positive value, FP penalty, and branch-decomposed missed value per group
        tpr, fpr = self.signal_rates.get(tier, (0.85, 0.15))
        r_tp, l_fp, l_fn = contract.weights
        a_m = max(0.0, float(r_tp + l_fn) - mu_disc)
        f_m = float(l_fp) + mu_disc
        p, q = pi_b, 1.0 - pi_b
        b0_s0 = p * (1.0 - tpr) * a_m - q * (1.0 - fpr) * f_m

        v_pos_0 = float(k) * (p * tpr * a_m + (p * (1.0 - tpr) * a_m if b0_s0 > 0.0 else 0.0))
        f_neg_0 = float(k) * (q * fpr * f_m + (q * (1.0 - fpr) * f_m if b0_s0 > 0.0 else 0.0))

        if kind == "S1":
            keep_tp = max(0.0, 1.0 - nc_eff)
            q_oth = (1.0 - p) ** max(1, k - 1)
            reach_neg_0 = q_oth * st.empty_open_rate + (1.0 - q_oth) * keep_tp
            l_close_0 = (v_pos_0 * nc_eff) / max(p_close_0, 1e-6) if p_close_0 > 1e-9 else 0.0
            l_single_0 = 0.0
        else:
            ns_eff = min(max(0.0, 1.0 - nc_eff), st.nonempty_single_rate)
            full_ne = max(0.0, 1.0 - nc_eff - ns_eff)
            hit_eff = min(1.0, hit_w / e_pos_cond)
            q_oth = (1.0 - p) ** max(1, k - 1)
            open_neg_emp = max(0.0, st.empty_open_rate - st.empty_single_rate) + (
                st.empty_single_rate / float(k)
            )
            open_neg_ne = full_ne + ns_eff * max(0.0, 1.0 - hit_w) / float(max(1, k - 1))
            reach_neg_0 = q_oth * open_neg_emp + (1.0 - q_oth) * open_neg_ne
            l_close_0 = (v_pos_0 * nc_eff) / max(p_close_0, 1e-6) if p_close_0 > 1e-9 else 0.0
            miss_single_frac = ns_eff * max(0.0, 1.0 - hit_eff)
            l_single_0 = (
                (v_pos_0 * miss_single_frac) / max(p_single_0, 1e-6) if p_single_0 > 1e-9 else 0.0
            )

        return (
            p_close_0,
            p_single_0,
            p_expand_0,
            f_prior,
            l_close_0,
            l_single_0,
            v_pos_0,
            f_neg_0,
            reach_neg_0,
        )

    def _calibrate_slice_gate(
        self,
        rt: dict,
        b_name: str,
        tier: str,
        kind: str,
        k: int,
        all_gs: tuple[ActionSpec, ...],
        mean_imm_g: float,
        mean_c_s0_full: float,
        pi_b: float,
        mu_disc: float,
        lam_hint: float,
        state,
        catalog,
        contract,
    ) -> dict:
        """Evaluate fixed gate (`A2.4`) or counterfactual gate grid (`A2.5`) on `(b_name, tier, kind, k)`."""
        default_thr = DEFAULT_S1_FIXED_GATE if kind == "S1" else DEFAULT_S2_FIXED_GATE
        paired_gs = self._completed_pairs_for_slice(rt, b_name, tier, kind, k, state, catalog)
        n_paired = len(paired_gs)

        # Bucket empty-group probability combining `pi_b` with empirical S0 empty correlation if measured
        indep_q_emp = (1.0 - pi_b) ** k
        corr_rec = rt["slice_corr_empty"].get((b_name, tier, k))
        if corr_rec is not None:
            n_sc, e_hard, e_soft, _ind = corr_rec
            q_empty = (2.0 * indep_q_emp + float(n_sc) * max(e_hard, e_soft)) / (2.0 + float(n_sc))
        else:
            q_empty = indep_q_emp
        q_empty = max(0.0, min(1.0, q_empty))

        tpr, fpr = self.signal_rates.get(tier, (0.85, 0.15))
        r_tp, l_fp, l_fn = contract.weights
        a_m = max(0.0, float(r_tp + l_fn) - mu_disc)
        f_m = float(l_fp) + mu_disc
        p, q = pi_b, 1.0 - pi_b
        u_s0_item = max(0.0, p * tpr * a_m - q * fpr * f_m) + max(
            0.0, p * (1.0 - tpr) * a_m - q * (1.0 - fpr) * f_m
        )

        # Precompute paired S0 member gains & fresh S0 costs from unpaid-S0 starting point
        est = getattr(state, "estimator", None) or FrozenPlatt()

        paired_data: list[tuple[ActionSpec, Any, list[float], list[float], float, list[float]]] = []
        if n_paired > 0:
            cap_k = None if contract.limit is None else int(contract.limit)
            all_elig_gains: list[tuple[str, float]] = []
            if cap_k is not None:
                eg_key = (state.wave, len(catalog.paid))
                eg_cache = rt.get("_wave_elig_gains")
                if eg_cache is not None and eg_cache[0] == eg_key:
                    all_elig_gains = eg_cache[1]
                else:
                    all_elig_gains = [
                        (cid, float(contract.gain(d.probability)))
                        for cid, d in state.decisions.items()
                        if d.eligible
                        and d.probability is not None
                        and (contract.allow_prior or d.source != "prior")
                        and contract.gain(d.probability) >= -1e-15
                    ]
                    all_elig_gains.sort(key=lambda x: -x[1])
                    rt["_wave_elig_gains"] = (eg_key, all_elig_gains)

            for g_p in paired_gs:
                g_obs = catalog.paid.get(g_p.key)
                m_costs: list[float] = []
                m_gains: list[float] = []
                g_mset = set(g_p.members)
                for cid in g_p.members:
                    pt = catalog.point[tier, cid]
                    # MUST use `catalog.price(pt)` (unpaid-S0 price), NEVER `catalog.estimate(pt)` (0 after payment)!
                    m_costs.append(catalog.price(pt))
                    if state.decisions[cid].source == "rule":
                        p_cal = float(state.decisions[cid].probability or 0.0)
                    else:
                        pt_obs = catalog.paid[pt.key]
                        p_cal = float(est.estimate(pt_obs.probabilities[1], pt, catalog))
                    m_gains.append(float(contract.gain(p_cal)))
                if cap_k is None:
                    oth_top: list[float] = []
                else:
                    oth_top = [gv for c_id, gv in all_elig_gains if c_id not in g_mset][:cap_k]
                paired_data.append((g_p, g_obs, m_costs, m_gains, fsum(m_costs), oth_top))

        comp_rec = rt.get("slice_comp_stats", {}).get((b_name, tier, k))
        gate_guard_ok = True
        if self.gate_tune_max_pi_post is not None and comp_rec is not None:
            if float(comp_rec["pi_post"]) > float(self.gate_tune_max_pi_post) + 1e-12:
                gate_guard_ok = False
        if self.gate_tune_max_p2plus is not None and comp_rec is not None:
            # Note: at small `n_s in [2, 4]`, `p2plus_emp <= 0.10` is mathematically equivalent to `n_multi_groups == 0`.
            if float(comp_rec["p2plus_emp"]) > float(self.gate_tune_max_p2plus) + 1e-12:
                gate_guard_ok = False

        cand_gates = (
            (self.s1_gate_grid if kind == "S1" else self.s2_gate_grid)
            if (
                self.calibrate_risk_and_gates
                and self.allow_gate_tuning
                and gate_guard_ok
                and n_paired >= self.min_pairs_for_gate_switch
            )
            else (default_thr,)
        )

        eff_lam = max(lam_hint, 1e-4)
        # Always evaluate `default_thr` first so alternative gates must show real empirical
        # counterfactual evidence distinguishing them from `default_thr` (§3.4: 证据不足时保留固定门控).
        ordered_gates = (default_thr, *(g for g in cand_gates if g != default_thr))
        def_sig: tuple | None = None
        best_eval: dict | None = None

        for thr in ordered_gates:
            (
                pc0,
                ps0,
                pe0,
                f_pri,
                lc0,
                ls0,
                v_pos_0,
                f_neg_0,
                reach_neg_0,
            ) = self._prior_gate_metrics(kind, tier, k, thr, pi_b, q_empty, mu_disc, contract)
            n_close = 0
            n_single = 0
            n_expand = 0
            k_fc = 0
            k_sm = 0
            l_close_sum = 0.0
            l_single_sum = 0.0
            cf_fb_cost_sum = 0.0
            cf_c0_sum = 0.0
            neg_tot_cnt = 0
            neg_ver_cnt = 0

            for g_p, g_obs, m_costs, m_gains, c0_g, oth_top in paired_data:
                m_g = len(g_p.members)
                ver_idx = _decide_group_gate(
                    kind, thr, g_obs, m_g, est, g_p, catalog
                )
                ver_set = set(ver_idx)
                cf_c0_sum += c0_g
                cf_fb_cost_sum += fsum(m_costs[j] for j in ver_idx)
                for j, gv in enumerate(m_gains):
                    if gv < -1e-15:
                        neg_tot_cnt += 1
                        if j in ver_set:
                            neg_ver_cnt += 1
                miss_u = _counterfactual_missed_utility(m_gains, ver_idx, oth_top, contract.limit)
                if len(ver_idx) == 0:
                    n_close += 1
                    if miss_u > 1e-12:
                        k_fc += 1
                    l_close_sum += miss_u
                elif len(ver_idx) == 1 and m_g > 1:
                    n_single += 1
                    if miss_u > 1e-12:
                        k_sm += 1
                    l_single_sum += miss_u
                else:
                    n_expand += 1

            prod_fb = self._production_fallback_for_slice(
                rt, (b_name, tier, kind, k), thr, state, catalog
            )
            n_prod = prod_fb[0] if prod_fb is not None else 0
            f_prod = prod_fb[1] if prod_fb is not None else 0.0
            f_pair = (cf_fb_cost_sum / cf_c0_sum) if (n_paired > 0 and cf_c0_sum > 1e-12) else f_pri

            f_hat = (
                self.branch_prior_strength * f_pri
                + float(n_paired) * f_pair
                + float(n_prod) * f_prod
            ) / (self.branch_prior_strength + float(n_paired + n_prod))
            f_hat = max(0.0, min(1.0, f_hat))

            p_close_hat = (self.branch_prior_strength * pc0 + float(n_close)) / (
                self.branch_prior_strength + float(n_paired)
            )
            p_single_hat = (
                0.0
                if kind == "S1"
                else (self.branch_prior_strength * ps0 + float(n_single))
                / (self.branch_prior_strength + float(n_paired))
            )

            if not self.calibrate_risk_and_gates or n_paired == 0:
                # A2.4 (or any uncalibrated/alpha=0 slice with `n_paired == 0`):
                # fixed gate, branch/fallback cost updated, NO paired disagreement risk update.
                l_close_hat = lc0
                l_single_hat = ls0
                loss_grp_hat = pc0 * lc0 + ps0 * ls0
                reach_neg_hat = (
                    min(1.0, max(0.0, reach_neg_0 * (f_hat / f_pri))) if f_pri > 1e-6 else f_hat
                )
            else:
                # A2.5 / A2.4b: branch-specific conservative shrinkage, strictly retaining prior when n_branch == 0.
                # Retain full `risk_prior_strength` when observed misses <= prior (anti-optimism guard),
                # and use lighter shrinkage `min(1.0, risk_prior_strength)` when observed misses exceed prior
                # so severe false-close / single-miss failures trigger timely exit.
                if n_close == 0:
                    l_close_hat = lc0
                else:
                    emp_lc = l_close_sum / float(n_close)
                    m_lc = min(1.0, self.risk_prior_strength) if emp_lc > lc0 else self.risk_prior_strength
                    l_close_hat = (m_lc * lc0 + l_close_sum) / (m_lc + float(n_close))
                if kind == "S1":
                    l_single_hat = 0.0
                elif n_single == 0:
                    l_single_hat = ls0
                else:
                    emp_ls = l_single_sum / float(n_single)
                    m_ls = min(1.0, self.risk_prior_strength) if emp_ls > ls0 else self.risk_prior_strength
                    l_single_hat = (m_ls * ls0 + l_single_sum) / (m_ls + float(n_single))
                loss_grp_hat = p_close_hat * l_close_hat + p_single_hat * l_single_hat
                if neg_tot_cnt > 0:
                    n_neg_eff = float(neg_tot_cnt) / float(max(1, k))
                    reach_neg_pair = float(neg_ver_cnt) / float(neg_tot_cnt)
                    reach_neg_hat = (
                        self.branch_prior_strength * reach_neg_0 + n_neg_eff * reach_neg_pair
                    ) / (self.branch_prior_strength + n_neg_eff)
                else:
                    reach_neg_hat = reach_neg_0
                reach_neg_hat = max(0.0, min(1.0, reach_neg_hat))

            c_grp_hat = mean_imm_g + f_hat * mean_c_s0_full
            u_s0_grp = float(k) * u_s0_item
            if u_s0_grp > 1e-12:
                # Same-tier S0 is viable (`u_s0_grp > 0`): under S0-referenced calibration (§3.4),
                # substituting S1/S2 for S0 cannot claim a free quality bonus above S0.
                u_grp_hat = max(0.0, u_s0_grp - loss_grp_hat)
            else:
                # Sparse regime where direct S0 is non-viable (`u_s0_grp == 0`): retain FP-filtering net value.
                u_grp_hat = max(0.0, v_pos_0 - loss_grp_hat - f_neg_0 * reach_neg_hat)
            delta_v = (u_grp_hat - u_s0_grp) + eff_lam * (mean_c_s0_full - c_grp_hat)
            # Slight tie-break preference for default fixed gate when values are indistinguishable
            score = delta_v + (1e-9 if thr == default_thr else 0.0)

            emp_sig = (
                n_close,
                n_single,
                n_expand,
                round(f_pair, 9),
                round(l_close_sum, 9),
                round(l_single_sum, 9),
            )
            if thr == default_thr:
                def_sig = emp_sig

            ev_rec = {
                "gate": thr,
                "default_gate": default_thr,
                "n_paired": n_paired,
                "n_close": n_close,
                "n_single": n_single,
                "n_expand": n_expand,
                "k_false_close": k_fc,
                "k_single_miss": k_sm,
                "l_close_0": lc0,
                "l_single_0": ls0,
                "l_close_hat": l_close_hat,
                "l_single_hat": l_single_hat,
                "f_pair": f_pair,
                "f_hat": f_hat,
                "reach_neg_hat": reach_neg_hat,
                "loss_grp_hat": loss_grp_hat,
                "c_grp_hat": c_grp_hat,
                "u_grp_hat": u_grp_hat,
                "delta_v": delta_v,
                "score": score,
            }
            if best_eval is None:
                best_eval = ev_rec
            elif emp_sig != def_sig and ev_rec["score"] > best_eval["score"] + 1e-6:
                best_eval = ev_rec

        assert best_eval is not None
        # Survival / exit check relative to same-tier S0
        saves_cost = best_eval["c_grp_hat"] < mean_c_s0_full - 1e-12
        gains_qual = best_eval["u_grp_hat"] > float(k) * u_s0_item + 1e-15
        if self.calibrate_risk_and_gates and n_paired > 0:
            exited = (not saves_cost and not gains_qual) or (best_eval["delta_v"] <= -1e-9)
        else:
            exited = not saves_cost and not gains_qual
        best_eval["exited"] = exited
        return best_eval

    def _sync_exploration_summary(self, rt: dict, state, catalog, contract) -> None:
        exp_spent = self._explore_spent_sec(rt, catalog)
        exp_cap = float(rt["explore_budget_cap"])
        exp_over = max(0.0, exp_spent - exp_cap)
        if exp_over <= 1e-9:
            exp_over = 0.0

        completed_pairs = 0
        unit_summaries = []
        for u in rt["units"]:
            n_comp_u = 0
            for M in u["sampled_members"]:
                s0_ok = all(
                    state.decisions[m].source == "rule"
                    or catalog.point[u["tier"], m].key in catalog.paid
                    for m in M
                )
                grp_ok = any(
                    any(g.members == M and g.key in catalog.paid for g in u["group_actions"][kd])
                    for kd in u["group_actions"]
                )
                if s0_ok and grp_ok:
                    n_comp_u += 1
            completed_pairs += n_comp_u
            corr_info = rt["slice_corr_empty"].get((u["bucket"], u["tier"], u["k"]))
            comp_info = rt.get("slice_comp_stats", {}).get((u["bucket"], u["tier"], u["k"]))
            unit_summaries.append(
                {
                    "bucket": u["bucket"],
                    "tier": u["tier"],
                    "k": u["k"],
                    "population_size": u["population_size"],
                    "sample_size": u["sample_size"],
                    "inclusion_prob": u["inclusion_prob"],
                    "planned_kinds": list(u["planned_kinds"]),
                    "active_kinds": list(u["active_kinds"]),
                    "completed_pairs": n_comp_u,
                    "status": u["status"],
                    "empty_rate_hard": corr_info[1] if corr_info else None,
                    "empty_rate_soft": corr_info[2] if corr_info else None,
                    "indep_empty_approx": corr_info[3] if corr_info else None,
                    "p0_emp": comp_info["p0_emp"] if comp_info else None,
                    "p1_emp": comp_info["p1_emp"] if comp_info else None,
                    "p2plus_emp": comp_info["p2plus_emp"] if comp_info else None,
                    "n_multi_groups": comp_info["n_multi_groups"] if comp_info else None,
                    "indep_p1": comp_info["indep_p1"] if comp_info else None,
                    "indep_p2plus": comp_info["indep_p2plus"] if comp_info else None,
                    "pi_post": comp_info["pi_post"] if comp_info else None,
                }
            )

        prod_s1 = len(rt["prod_s1_keys"] & set(catalog.paid.keys()))
        prod_s2 = len(rt["prod_s2_keys"] & set(catalog.paid.keys()))
        exp_s0 = len(rt["explore_s0_keys"] & set(catalog.paid.keys()))
        exp_s1 = len(rt["explore_s1_keys"] & set(catalog.paid.keys()))
        exp_s2 = len(rt["explore_s2_keys"] & set(catalog.paid.keys()))

        if completed_pairs > 0:
            exp_stall = "completed"
        elif any(u["status"] == "aborted_after_s0_dense" for u in rt["units"]):
            exp_stall = "aborted_after_s0_dense"
        elif any(u["status"].startswith("aborted_budget") for u in rt["units"]):
            exp_stall = "aborted_budget_mid_explore"
        else:
            exp_stall = rt["initial_stall_stage"] or "none"

        if prod_s1 + prod_s2 > 0:
            stall = "active_production"
        elif completed_pairs > 0:
            stall = "exited_post_pairing"
        else:
            stall = exp_stall

        paid_exp_keys = tuple(k for k in rt["explore_action_keys_order"] if k in catalog.paid)
        gate_changes = [
            f"{sk[0]}/{sk[1]}/{sk[2]}/k{sk[3]}:{v[0]}->{v[1]}"
            for sk, v in sorted(rt["gate_switches"].items())
        ]

        state.memory["structure_exploration"] = {
            "explore_alpha": self.explore_alpha,
            "calibrate_risk_and_gates": self.calibrate_risk_and_gates,
            "allow_gate_tuning": self.allow_gate_tuning,
            "explore_budget_cap_sec": round(exp_cap, 9),
            "explore_cost_sec": round(exp_spent, 9),
            "explore_overspend_sec": round(exp_over, 9),
            "legal_groups_total": int(rt["legal_groups_total"]),
            "phys_prescreen_groups": int(rt["phys_prescreen_groups"]),
            "completed_pairs": int(completed_pairs),
            "explore_s0_calls": int(exp_s0),
            "explore_s1_calls": int(exp_s1),
            "explore_s2_calls": int(exp_s2),
            "prod_s1_calls": int(prod_s1),
            "prod_s2_calls": int(prod_s2),
            "gate_changes_count": len(gate_changes),
            "gate_changes": gate_changes,
            "explore_stall_stage": exp_stall,
            "stall_stage": stall,
            "prefix_done": bool(rt["prefix_done"]),
            "prefix_end_wave": int(rt["prefix_end_wave"]),
            "prefix_total_cost_sec": float(rt["prefix_total_cost_sec"]),
            "explore_action_keys": list(paid_exp_keys),
            "prefix_dispatched_keys": list(rt["prefix_dispatched_keys"]),
            "prefix_returned": list(rt["prefix_returned"]),
            "units": unit_summaries,
        }

    def after_wave(self, state, catalog, contract) -> None:
        rt = self._explore_rt(state)
        self._sync_exploration_summary(rt, state, catalog, contract)

    def propose_wave(self, state, catalog, contract) -> Proposal:
        if not self.enable_groups:
            return VNextS0Policy.propose_wave(self, state, catalog, contract)
        if contract.limit == 0:
            return Proposal(reason="zero limit")

        wave_cap = min(int(self.max_actions_per_wave), int(contract.wave_size))
        feas = getattr(state, "feasibility", None) or ActionFeasibility()
        rt = self._explore_rt(state)

        if not rt["initialized"]:
            self._init_exploration_plan(rt, state, catalog, contract)

        exp_prop = self._step_exploration_prefix(rt, feas, wave_cap, state, catalog, contract)
        if exp_prop is not None:
            self._sync_exploration_summary(rt, state, catalog, contract)
            return exp_prop

        # Capture post-settlement prefix snapshot on the exact boundary wave entering Phase 2
        self._capture_prefix_snapshot(rt, state, catalog)

        avail = state.available
        avail_tol = avail + 1e-12
        tier_w, high_tiers = self._tier_weights()
        tier_ranks = {t: i for i, t in enumerate(self.tiers)}
        last_lam = float(state.memory.get("_vnext_last_lam", 0.0))

        topk_info = (
            _wave_topk_cache(state, contract)
            if (contract.limit is not None and len(state.returned) >= contract.limit)
            else None
        )
        mu_disc = topk_info["kth_gain"] if topk_info is not None else 0.0
        run_g = topk_info["runner_up"] if topk_info is not None else 0.0
        incumbents_set = topk_info["incumbents"] if topk_info is not None else frozenset()

        any_unjudged = False
        any_affordable_unjudged = False
        if self.incremental_index:
            old_probes = state.memory.get("probe_sample_ids") or frozenset()
            base_probes = (
                old_probes
                if isinstance(old_probes, (set, frozenset))
                else frozenset(old_probes)
            )
            eff_probes = base_probes | frozenset(rt["explore_random_cids"])
            cid_to_bucket, bucket_pi_map, bucket_states = self._collect_bucket_states_incremental(
                state,
                catalog,
                tier_w,
                high_tiers,
                wave_cap,
                include_closed_groups=True,
                unified_s0=bool(self.unified_s0_posteriors),
                probe_override=eff_probes,
            )
            upgrade_actions, knapsack_slices, pair_caps = (
                self._collect_upgrade_candidates_incremental(
                    state,
                    catalog,
                    contract,
                    tier_ranks,
                    cid_to_bucket,
                    bucket_pi_map,
                    incumbents_set,
                    mu_disc,
                    run_g,
                    avail_tol,
                    wave_cap,
                )
            )
        else:
            cursor_cache = state.memory.get("_vnext_cursors")
            if cursor_cache is None or cursor_cache[0] != id(state.partitions):
                cursor_cache = (id(state.partitions), {b: 0 for b in state.partitions})
                state.memory["_vnext_cursors"] = cursor_cache
            cursors: dict[str, int] = cursor_cache[1]

            cid_to_bucket = {}
            bucket_pi_map = {}
            bucket_states = []

            for b_idx, (b_name, part) in enumerate(state.partitions.items()):
                for c_id in part:
                    cid_to_bucket[c_id] = b_name
                cur = cursors.get(b_name, 0)
                n_part = len(part)
                while cur < n_part and state.decisions[part[cur]].source != "prior":
                    cur += 1
                cursors[b_name] = cur
                pi_front, pi_tail, pi_ucb, n_high_obs = self._bucket_posteriors(
                    b_name, part, cur, state, catalog, tier_w, high_tiers
                )
                bucket_pi_map[b_name] = pi_front
                rem_cids = (
                    [cid for cid in part[cur:] if state.decisions[cid].source == "prior"]
                    if cur < n_part
                    else []
                )
                bucket_states.append(
                    (b_idx, b_name, part, cur, rem_cids, pi_front, pi_tail, pi_ucb, n_high_obs)
                )

            # 1. Cross-tier S0 escalation candidates on already-paid S0 items
            upgrade_actions = []
            knapsack_slices = []
            pair_caps = {}

            if self.escalation_valuer is not None:
                casc_meta = self._cascade_bonus_cache(state, catalog, contract)
                pi_cal_by_low: dict[str, float] = {
                    low_k: rows_k[0][2] for low_k, rows_k in casc_meta.items() if rows_k
                }
                s0_cids = state.memory.get("_vnext_paid_s0")
                if s0_cids is None or s0_cids[0] != len(catalog.paid):
                    seen_s0: dict[str, str] = {}
                    for k_paid in catalog.paid:
                        act_p = catalog.actions[k_paid]
                        if act_p.kind == "S0":
                            cid_p = act_p.members[0]
                            d_p = state.decisions[cid_p]
                            if d_p.source == "S0" and d_p.dependencies:
                                seen_s0[cid_p] = catalog.actions[d_p.dependencies[0]].tier
                    s0_cids = (len(catalog.paid), seen_s0)
                    state.memory["_vnext_paid_s0"] = s0_cids
                seen_s0 = s0_cids[1]

                r_tp_w, l_fp_w, l_fn_w = contract.weights
                a_pos_w = float(r_tp_w + l_fn_w)
                f_neg_w = float(l_fp_w)
                grouped_ups: dict[tuple, list[tuple[float, str, ActionSpec]]] = {}
                grouped_gain: dict[tuple, float] = {}

                for cid, prev_t in seen_s0.items():
                    prev_r = tier_ranks.get(prev_t, -1)
                    if prev_r < 0 or prev_r >= len(self.tiers) - 1:
                        continue
                    d_cur = state.decisions[cid]
                    if d_cur.probability is None:
                        continue
                    p_low = float(d_cur.probability)
                    is_inc = cid in incumbents_set
                    mu_val = run_g if is_inc else mu_disc
                    adm_l = (p_low * a_pos_w - (1.0 - p_low) * f_neg_w - mu_val) >= -1e-15
                    b_for_cid = cid_to_bucket.get(cid, "")
                    pi_b_cid = bucket_pi_map.get(b_for_cid, self.default_prevalence)
                    pi_cal = pi_cal_by_low.get(prev_t, pi_b_cid)

                    for tgt_t in self.tiers[prev_r + 1 :]:
                        act_u = catalog.point.get((tgt_t, cid))
                        if act_u is None or act_u.key in state.requested or act_u.key in catalog.paid:
                            continue
                        c_u = catalog.estimate(act_u)
                        if c_u > avail_tol:
                            continue
                        if self.enforce_upgrade_break_even:
                            cap = pair_caps.get((prev_t, tgt_t))
                            if cap is None:
                                cap = self._pair_upgrade_allowance(prev_t, tgt_t, state, catalog)
                                pair_caps[prev_t, tgt_t] = cap
                            if c_u >= cap - 1e-12:
                                continue
                        b_obj = self.escalation_valuer._lookup_bin(prev_t, tgt_t, p_low)
                        if b_obj is None:
                            continue
                        gk = (prev_t, tgt_t, b_for_cid, id(b_obj), adm_l, is_inc)
                        sg = grouped_gain.get(gk)
                        if sg is None:
                            sg = _prevalence_adjusted_bin_delta(
                                b_obj, p_low, pi_b_cid, pi_cal, contract, mu_val
                            )
                            grouped_gain[gk] = sg
                        if sg > 1e-15:
                            grouped_ups.setdefault(gk, []).append((c_u, cid, act_u))

                for gk, items_u in grouped_ups.items():
                    sg = grouped_gain[gk]
                    mean_cu = fsum(x[0] for x in items_u) / len(items_u)
                    knapsack_slices.append((sg / max(mean_cu, 1e-12), fsum(x[0] for x in items_u)))
                    top_u = (
                        items_u
                        if len(items_u) <= wave_cap
                        else heapq.nsmallest(wave_cap, items_u, key=lambda x: (x[0], x[1]))
                    )
                    for rank_idx, (c_u, _cid, act_u) in enumerate(top_u):
                        upgrade_actions.append(
                            (
                                sg / max(c_u, 1e-12),
                                sg,
                                c_u,
                                rank_idx,
                                act_u,
                                f"upgrade/{gk[0]}->{gk[1]}",
                            )
                        )

        # 2a. Precompute per-bucket S0 plans & current-wave S0 shadow price `lam_s0_t`
        # so gate calibration prices cost savings accurately from the first Phase-2 wave onward.
        s0_knap: list[tuple[float, float]] = list(knapsack_slices)
        bucket_s0_pre: list[tuple] = []
        for (
            b_idx,
            b_name,
            _part,
            _cur,
            rem_cids,
            pi_front,
            pi_tail,
            pi_ucb,
            n_high_obs,
        ) in bucket_states:
            if not rem_cids:
                continue
            any_unjudged = True
            front_cids = rem_cids[:wave_cap]

            tier_unit_costs: dict[str, float] = {}
            for t in self.tiers:
                aff_costs = [
                    catalog.estimate(catalog.point[t, cid])
                    for cid in front_cids
                    if (t, cid) in catalog.point
                    and catalog.point[t, cid].key not in state.requested
                    and catalog.estimate(catalog.point[t, cid]) <= avail_tol
                ]
                if aff_costs:
                    any_affordable_unjudged = True
                    tier_unit_costs[t] = fsum(aff_costs) / len(aff_costs)

            s0_raw_plans: list[tuple[tuple, float, float, float, float]] = []
            for t in self.tiers:
                if t not in tier_unit_costs:
                    continue
                c_dir = tier_unit_costs[t]
                g_dir = self._single_discovery_gain(pi_front, t, mu_disc, contract)
                if g_dir <= 1e-15:
                    continue
                s0_raw_plans.append((("S0", t, 1, "direct"), c_dir, g_dir, c_dir, g_dir))
                c_plan, g_plan = self._expected_cascade_plan(
                    t, pi_front, mu_disc, c_dir, g_dir, tier_unit_costs, state, catalog, contract
                )
                if c_plan > c_dir + 1e-12 and g_plan > g_dir + 1e-15:
                    s0_raw_plans.append((("S0", t, 1, "cascade"), c_plan, g_plan, c_dir, g_dir))

            s0_hull_pre = _pareto_plan_hull(s0_raw_plans)
            if s0_hull_pre:
                if contract.limit is None:
                    n_vol_s0 = float(len(rem_cids))
                else:
                    k_need_s0 = max(
                        float(wave_cap), float(contract.limit - len(state.returned) + wave_cap)
                    )
                    n_vol_s0 = min(float(len(rem_cids)), k_need_s0 / max(pi_tail, 0.02))
                pc_s0, pg_s0 = 0.0, 0.0
                for _pid, c_p, g_p, _cs, _gs in s0_hull_pre:
                    if c_p - pc_s0 > 1e-12 and g_p - pg_s0 > 1e-15:
                        s0_knap.append(((g_p - pg_s0) / (c_p - pc_s0), n_vol_s0 * (c_p - pc_s0)))
                    pc_s0, pg_s0 = c_p, g_p
            bucket_s0_pre.append(
                (
                    b_idx,
                    b_name,
                    front_cids,
                    rem_cids,
                    pi_front,
                    pi_tail,
                    pi_ucb,
                    n_high_obs,
                    s0_raw_plans,
                )
            )

        s0_knap.sort(key=lambda x: -x[0])
        acc_s0 = 0.0
        lam_s0_t = 0.0
        for slp, sc in s0_knap:
            if acc_s0 + sc > avail + 1e-12:
                lam_s0_t = slp
                break
            acc_s0 += sc
        lam_for_cal = max(lam_s0_t, last_lam)

        # 2b. Per-bucket Pareto frontier construction with calibrated structure risk & gates
        grp_index = self._contained_groups_index(state, catalog)
        grp_cursors: dict[tuple[str, str, str, int], int] = state.memory.setdefault(
            "_vnext_grp_cursors", {}
        )
        bucket_plans = []

        for (
            b_idx,
            b_name,
            front_cids,
            rem_cids,
            pi_front,
            pi_tail,
            pi_ucb,
            n_high_obs,
            s0_raw_plans,
        ) in bucket_s0_pre:
            joint_raw_plans = list(s0_raw_plans)
            slice_group_evals: dict[
                tuple[str, str, int],
                tuple[list[tuple[ActionSpec, list[str], float, float, float]], int, tuple[float, ...]],
            ] = {}

            for t in self.tiers:
                for kind in self.group_structures:
                    for k in self.group_sizes:
                        sk = (b_name, t, kind, k)
                        if sk in rt["aborted_slices"]:
                            continue
                        all_gs = grp_index.get(sk)
                        if not all_gs:
                            continue
                        g_cur = grp_cursors.get(sk, 0)
                        n_all_gs = len(all_gs)
                        while g_cur < n_all_gs:
                            g_cand = all_gs[g_cur]
                            if g_cand.key in state.requested or g_cand.key in catalog.paid:
                                g_cur += 1
                                continue
                            f_chk = [
                                m
                                for m in g_cand.members
                                if state.decisions[m].source == "prior"
                                and catalog.point[t, m].key not in catalog.paid
                                and catalog.point[t, m].key not in state.pending
                            ]
                            if len(f_chk) < self.min_fresh:
                                g_cur += 1
                                continue
                            break
                        grp_cursors[sk] = g_cur
                        if g_cur >= n_all_gs:
                            continue

                        # Collect viable remaining groups (skipping any group already fully judged!)
                        cand_window: list[tuple[ActionSpec, list[str], float, float, float]] = []
                        n_viable_rem = 0
                        imm_sum_w = 0.0
                        full_s0_sum_w = 0.0

                        for g_cand in all_gs[g_cur:]:
                            if g_cand.key in state.requested or g_cand.key in catalog.paid:
                                continue
                            fresh_m = [
                                m
                                for m in g_cand.members
                                if state.decisions[m].source == "prior"
                                and catalog.point[t, m].key not in catalog.paid
                                and catalog.point[t, m].key not in state.pending
                            ]
                            if len(fresh_m) < self.min_fresh:
                                continue
                            if kind == "S1" and any(
                                catalog.point[t, m].key in catalog.paid
                                and (state.decisions[m].probability or 0.0) >= feas.positive
                                and contract.gain(state.decisions[m].probability or 0.0) >= 0.0
                                for m in g_cand.members
                            ):
                                continue
                            n_viable_rem += 1
                            if len(cand_window) < max(self.max_groups_per_wave, 8):
                                fresh_costs = [catalog.estimate(catalog.point[t, m]) for m in fresh_m]
                                c_s0_fresh = fsum(fresh_costs)
                                if c_s0_fresh <= 1e-12:
                                    continue
                                min_fs0 = min(fresh_costs)
                                c_imm_g = catalog.estimate(g_cand)
                                min_req = c_imm_g + min_fs0
                                if min_req <= avail_tol:
                                    any_affordable_unjudged = True
                                    c_full_0 = fsum(
                                        catalog.price(catalog.point[t, m])
                                        for m in g_cand.members
                                        if state.decisions[m].source != "rule"
                                    )
                                    cand_window.append((g_cand, fresh_m, c_imm_g, c_s0_fresh, min_req))
                                    imm_sum_w += c_imm_g
                                    full_s0_sum_w += max(c_s0_fresh, c_full_0)
                            if (
                                len(cand_window) >= max(self.max_groups_per_wave, 8)
                                and n_viable_rem >= self.min_groups_no_pilot
                            ):
                                break

                        if not cand_window:
                            continue

                        mean_imm_g = imm_sum_w / float(len(cand_window))
                        mean_c_s0_full = full_s0_sum_w / float(len(cand_window))
                        if self.enable_prescreen and (mean_imm_g / max(mean_c_s0_full, 1e-12)) >= self.physical_rho_cap:
                            continue

                        cal_ev = self._calibrate_slice_gate(
                            rt,
                            b_name,
                            t,
                            kind,
                            k,
                            all_gs,
                            mean_imm_g,
                            mean_c_s0_full,
                            pi_front,
                            mu_disc,
                            lam_for_cal,
                            state,
                            catalog,
                            contract,
                        )
                        if self.enable_prescreen:
                            if cal_ev["n_paired"] == 0 and n_viable_rem < self.min_groups_no_pilot:
                                continue
                            if cal_ev["exited"]:
                                continue

                        f_hat = float(cal_ev["f_hat"])
                        u_item_cal = float(cal_ev["u_grp_hat"]) / float(k)
                        chosen_gate = tuple(cal_ev["gate"])
                        if u_item_cal <= 1e-15:
                            continue

                        viable_evals: list[tuple[ActionSpec, list[str], float, float, float]] = []
                        grp_tot_sum = 0.0
                        u_grp_sum = 0.0
                        m_fresh_sum = 0
                        for g_cand, fresh_m, c_imm_g, c_s0_fresh, min_req in cand_window:
                            c_gt = c_imm_g + f_hat * c_s0_fresh
                            u_gt = float(len(fresh_m)) * u_item_cal
                            viable_evals.append((g_cand, fresh_m, c_gt, u_gt, min_req))
                            grp_tot_sum += c_gt
                            u_grp_sum += u_gt
                            m_fresh_sum += len(fresh_m)

                        if m_fresh_sum <= 0:
                            continue
                        c_per_item = grp_tot_sum / float(m_fresh_sum)
                        u_per_item = u_grp_sum / float(m_fresh_sum)
                        if u_per_item > 1e-15 and c_per_item > 1e-12:
                            joint_raw_plans.append(
                                ((kind, t, k, "group"), c_per_item, u_per_item, c_per_item, u_per_item)
                            )
                            slice_group_evals[t, kind, k] = (viable_evals, n_viable_rem, chosen_gate)

            if not joint_raw_plans:
                continue

            s0_hull = _pareto_plan_hull(s0_raw_plans)
            joint_hull = _pareto_plan_hull(joint_raw_plans)
            bucket_plans.append(
                (
                    b_idx,
                    b_name,
                    front_cids,
                    len(rem_cids),
                    pi_front,
                    pi_tail,
                    pi_ucb,
                    n_high_obs,
                    joint_hull,
                    s0_hull,
                    slice_group_evals,
                )
            )
            if joint_hull:
                if contract.limit is None:
                    n_vol = float(len(rem_cids))
                else:
                    k_need = max(
                        float(wave_cap), float(contract.limit - len(state.returned) + wave_cap)
                    )
                    n_vol = min(float(len(rem_cids)), k_need / max(pi_tail, 0.02))
                prev_c, prev_g = 0.0, 0.0
                for _pid, c_p, g_p, _cs, _gs in joint_hull:
                    dc = c_p - prev_c
                    dg = g_p - prev_g
                    if dc > 1e-12 and dg > 1e-15:
                        knapsack_slices.append((dg / dc, n_vol * dc))
                    prev_c, prev_g = c_p, g_p

        if not any_unjudged and not upgrade_actions:
            self._sync_exploration_summary(rt, state, catalog, contract)
            return Proposal(reason="complete")
        if not any_affordable_unjudged and not upgrade_actions:
            self._sync_exploration_summary(rt, state, catalog, contract)
            return Proposal(reason="budget exhausted" if any_unjudged else "complete")

        # 3. Endogenous budget shadow price `lambda_t`
        knapsack_slices.sort(key=lambda item: -item[0])
        acc_cost = 0.0
        lam_t = 0.0
        for slope, slice_cost in knapsack_slices:
            if acc_cost + slice_cost > avail + 1e-12:
                lam_t = slope
                break
            acc_cost += slice_cost
        state.memory["_vnext_last_lam"] = lam_t
        eff_lam = (
            lam_t * (1.0 + 1e-6)
            if self.knapsack_tie_mode == "prefer_lower"
            else lam_t * (1.0 - 1e-6)
        )

        # 4. Assemble wave pool without A2.2's legacy group_pilot waves
        wave_pool: list[
            tuple[float, float, float, int, int, ActionSpec, str, float, float, tuple[float, ...] | None, tuple | None]
        ] = []
        for sg_roi, sg, c_u, rank_idx, act_u, label_u in upgrade_actions:
            wave_pool.append((sg_roi, sg, -c_u, 0, -rank_idx, act_u, label_u, c_u, c_u, None, None))

        for (
            b_idx,
            b_name,
            front_cids,
            _n_rem,
            _pi_f,
            _pi_t,
            _pi_ucb,
            _n_hi,
            joint_hull,
            s0_hull,
            slice_group_evals,
        ) in bucket_plans:
            if not joint_hull:
                continue
            best_pt = max(
                joint_hull,
                key=lambda pt: (pt[2] - eff_lam * pt[1], -pt[1], pt[2]),
            )
            plan_id, c_plan, g_plan, c_step_u, g_step_u = best_pt
            p_kind, p_tier, p_k, _p_mode = plan_id

            if p_kind in ("S1", "S2") and (p_tier, p_kind, p_k) in slice_group_evals:
                viable_evals, _n_v_rem, chosen_gate = slice_group_evals[p_tier, p_kind, p_k]
                sk = (b_name, p_tier, p_kind, p_k)
                bucket_roi = g_plan / max(c_plan, 1e-12)
                front_uncovered = set(front_cids)
                covered_by_rem_groups: set[str] = set()
                for g_c in grp_index[sk][grp_cursors.get(sk, 0) :]:
                    if not front_uncovered:
                        break
                    if g_c.key in state.requested or g_c.key in catalog.paid:
                        continue
                    if not front_uncovered.intersection(g_c.members):
                        continue
                    if (
                        sum(
                            1
                            for x in g_c.members
                            if state.decisions[x].source == "prior"
                            and catalog.point[p_tier, x].key not in catalog.paid
                        )
                        >= self.min_fresh
                    ):
                        covered_by_rem_groups.update(g_c.members)
                        front_uncovered.difference_update(g_c.members)
                for a_idx, (g_act, _fm, c_gt, u_gt, min_req) in enumerate(
                    viable_evals[: self.max_groups_per_wave]
                ):
                    wave_pool.append(
                        (
                            bucket_roi,
                            u_gt,
                            -c_gt,
                            -b_idx,
                            -a_idx,
                            g_act,
                            f"{b_name}/{p_tier}/{p_kind}/k{p_k}",
                            c_gt,
                            min_req,
                            chosen_gate,
                            sk,
                        )
                    )
                if s0_hull:
                    best_s0_pt = max(
                        s0_hull,
                        key=lambda pt: (pt[2] - eff_lam * pt[1], -pt[1], pt[2]),
                    )
                    s0_t = best_s0_pt[0][1]
                    s0_cd, s0_gd = best_s0_pt[3], best_s0_pt[4]
                    s0_roi = max(
                        s0_gd / max(s0_cd, 1e-12),
                        best_s0_pt[2] / max(best_s0_pt[1], 1e-12),
                    )
                    for a_idx, cid in enumerate(front_cids):
                        if cid in covered_by_rem_groups:
                            continue
                        act_s0 = catalog.point.get((s0_t, cid))
                        if (
                            act_s0 is None
                            or act_s0.key in state.requested
                            or act_s0.key in catalog.paid
                        ):
                            continue
                        c_item = catalog.estimate(act_s0)
                        if c_item <= avail_tol:
                            wave_pool.append(
                                (
                                    s0_roi,
                                    s0_gd,
                                    -c_item,
                                    -b_idx,
                                    -(1000 + a_idx),
                                    act_s0,
                                    f"{b_name}/{s0_t}/S0_residual",
                                    c_item,
                                    c_item,
                                    None,
                                    None,
                                )
                            )
                continue

            # S0 plan selected
            bucket_roi = max(
                g_step_u / max(c_step_u, 1e-12),
                g_plan / max(c_plan, 1e-12),
            )
            for a_idx, cid in enumerate(front_cids):
                act_s0 = catalog.point.get((p_tier, cid))
                if act_s0 is None or act_s0.key in state.requested or act_s0.key in catalog.paid:
                    continue
                c_item = catalog.estimate(act_s0)
                if c_item <= avail_tol:
                    wave_pool.append(
                        (
                            bucket_roi,
                            g_step_u,
                            -c_item,
                            -b_idx,
                            -a_idx,
                            act_s0,
                            f"{b_name}/{p_tier}/S0",
                            c_item,
                            c_item,
                            None,
                            None,
                        )
                    )

        # 5. Bounded high-tier UCB exploration check before `no positive gain` stop
        if not wave_pool:
            best_ucb_choice: tuple[float, int, str, str, list[ActionSpec], float] | None = None
            for (
                b_idx,
                b_name,
                front_cids,
                _n_rem,
                _pi_f,
                _pi_t,
                pi_ucb,
                n_high_obs,
                _jh,
                _sh,
                _sge,
            ) in bucket_plans:
                if n_high_obs >= self.ucb_high_tier_quota:
                    continue
                quota_left = min(wave_cap, self.ucb_high_tier_quota - n_high_obs)
                cand_tiers = [t for t in self.tiers if t in high_tiers] or [self.tiers[-1]]
                for t_exp in cand_tiers:
                    g_ucb = self._single_discovery_gain(pi_ucb, t_exp, mu_disc, contract)
                    if g_ucb <= 1e-15:
                        continue
                    acts_exp = [
                        catalog.point[t_exp, cid]
                        for cid in front_cids[:quota_left]
                        if (t_exp, cid) in catalog.point
                        and catalog.point[t_exp, cid].key not in state.requested
                        and catalog.estimate(catalog.point[t_exp, cid]) <= avail_tol
                    ]
                    if not acts_exp:
                        continue
                    c_mean_exp = fsum(catalog.estimate(a) for a in acts_exp) / len(acts_exp)
                    roi_ucb = g_ucb / max(c_mean_exp, 1e-12)
                    if best_ucb_choice is None or (roi_ucb, -b_idx) > (
                        best_ucb_choice[0],
                        best_ucb_choice[1],
                    ):
                        best_ucb_choice = (roi_ucb, -b_idx, b_name, t_exp, acts_exp, g_ucb)

            if best_ucb_choice is not None:
                _roi, _nb, b_name, t_exp, acts_exp, g_ucb = best_ucb_choice
                selected_exp: list[ActionSpec] = []
                rem_b = avail
                for act in acts_exp:
                    res = feas.check(act, state, catalog, contract, available=rem_b)
                    if res.feasible:
                        selected_exp.append(act)
                        rem_b -= res.immediate_cost + res.commit_cost
                if selected_exp:
                    tot_c = fsum(catalog.estimate(a) for a in selected_exp)
                    pl = Plan(
                        f"ucb_explore/{b_name}/{t_exp}",
                        tot_c,
                        step_gain=g_ucb * len(selected_exp),
                        step_cost=tot_c,
                    )
                    self._sync_exploration_summary(rt, state, catalog, contract)
                    return Proposal(tuple(selected_exp), pl.name, pl)

            self._sync_exploration_summary(rt, state, catalog, contract)
            return Proposal(
                reason="no positive gain",
                estimate=Plan("immediate_stop", 0.0, 0.0, step_gain=0.0, step_cost=0.0),
            )

        wave_pool.sort(reverse=True, key=lambda row: row[:5])
        selected: list[ActionSpec] = []
        selected_gains = 0.0
        selected_costs = 0.0
        lead_label = ""
        touched_cids: set[str] = set()
        used_pair_spend: dict[tuple[str, str], float] = {}
        rem_avail = avail
        rem_plan_budget = avail
        n_groups_in_wave = 0
        act_thr_map: dict[str, tuple[float, ...]] = state.memory.setdefault("action_thresholds", {})
        wave_group_gates: set[tuple[float, ...]] = set()

        for _prio, sg, neg_c, _nb, _na, act, label, plan_c_bud, min_req, g_thr, g_sk in wave_pool:
            if len(selected) >= wave_cap:
                break
            if act.kind in ("S1", "S2") and n_groups_in_wave >= self.max_groups_per_wave:
                continue
            if touched_cids.intersection(act.members):
                continue
            if act.kind in ("S1", "S2"):
                if rem_avail + 1e-12 < min_req:
                    continue
                if n_groups_in_wave > 0 and rem_plan_budget + 1e-12 < max(min_req, plan_c_bud):
                    continue
            res = feas.check(act, state, catalog, contract, available=rem_avail)
            if not res.feasible:
                continue
            if act.kind == "S0":
                cid = act.members[0]
                d_cur = state.decisions[cid]
                if (
                    self.enforce_upgrade_break_even
                    and d_cur.source == "S0"
                    and len(d_cur.dependencies) == 1
                ):
                    prev_t = catalog.actions[d_cur.dependencies[0]].tier
                    cap = pair_caps.get((prev_t, act.tier))
                    if (
                        cap is not None
                        and used_pair_spend.get((prev_t, act.tier), 0.0) + res.immediate_cost
                        >= cap - 1e-12
                    ):
                        continue
                    used_pair_spend[prev_t, act.tier] = (
                        used_pair_spend.get((prev_t, act.tier), 0.0) + res.immediate_cost
                    )
            if not selected:
                lead_label = label
            selected.append(act)
            touched_cids.update(act.members)
            selected_gains += sg
            selected_costs += -neg_c
            rem_avail -= res.immediate_cost + res.commit_cost
            rem_plan_budget -= max(res.immediate_cost + res.commit_cost, plan_c_bud)
            if act.kind in ("S1", "S2"):
                n_groups_in_wave += 1
                if act.kind == "S1":
                    rt["prod_s1_keys"].add(act.key)
                    def_g = DEFAULT_S1_FIXED_GATE
                else:
                    rt["prod_s2_keys"].add(act.key)
                    def_g = DEFAULT_S2_FIXED_GATE
                eff_g = g_thr if g_thr is not None else def_g
                act_thr_map[act.key] = eff_g
                wave_group_gates.add(eff_g)
                if g_sk is not None:
                    rt["prod_actions_by_slice"].setdefault(g_sk, []).append(act)
                    rt["selected_gates_history"][g_sk] = eff_g
                    if eff_g != def_g:
                        rt["gate_switches"][g_sk] = (def_g, eff_g)

        if not selected:
            self._sync_exploration_summary(rt, state, catalog, contract)
            return Proposal(reason="budget exhausted")

        if len(wave_group_gates) == 1:
            state.memory["thresholds"] = next(iter(wave_group_gates))
        else:
            state.memory["thresholds"] = None

        self._sync_exploration_summary(rt, state, catalog, contract)
        reason_name = lead_label if len(selected) == 1 else f"batched/{lead_label}"
        plan = Plan(
            reason_name,
            selected_costs,
            step_gain=selected_gains,
            step_cost=selected_costs,
        )
        return Proposal(tuple(selected), reason_name, plan)
