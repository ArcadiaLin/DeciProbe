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
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import fsum, isfinite, log, prod, sqrt

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit

from ..contracts import ActionSpec, Decision, Plan, Proposal
from .calibration import FrozenPlatt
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

    def __post_init__(self):
        if not self.tiers or len(set(self.tiers)) != len(self.tiers):
            raise ValueError("tiers must be non-empty and unique")
        if not (0.0 < self.default_prevalence < 1.0) or self.prior_strength <= 0.0:
            raise ValueError("invalid prior settings")
        if self.frontier_window < 1 or self.max_actions_per_wave < 1:
            raise ValueError("invalid window or wave cap")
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

        wave_cap = min(int(self.max_actions_per_wave), int(contract.wave_size))
        feas = getattr(state, "feasibility", None) or ActionFeasibility()
        avail = state.available
        avail_tol = avail + 1e-12
        tier_w, high_tiers = self._tier_weights()
        tier_ranks = {t: i for i, t in enumerate(self.tiers)}

        # Maintain per-bucket scan cursors so finding the next unjudged prefix is O(1) amortized
        cursor_cache = state.memory.get("_vnext_cursors")
        if cursor_cache is None or cursor_cache[0] != id(state.partitions):
            cursor_cache = (id(state.partitions), {b: 0 for b in state.partitions})
            state.memory["_vnext_cursors"] = cursor_cache
        cursors: dict[str, int] = cursor_cache[1]

        topk_info = (
            _wave_topk_cache(state, contract)
            if (contract.limit is not None and len(state.returned) >= contract.limit)
            else None
        )
        mu_disc = topk_info["kth_gain"] if topk_info is not None else 0.0
        run_g = topk_info["runner_up"] if topk_info is not None else 0.0
        incumbents_set = topk_info["incumbents"] if topk_info is not None else frozenset()

        # Pre-compute bucket posteriors and per-candidate bucket mapping for prevalence-aware upgrades
        cid_to_bucket: dict[str, str] = {}
        bucket_pi_map: dict[str, float] = {}
        bucket_states: list[tuple[int, str, tuple[str, ...], int, list[str], float, float, float, int]] = []
        any_unjudged = False
        any_affordable_unjudged = False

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
        upgrade_actions: list[tuple[float, float, float, int, ActionSpec, str]] = []
        knapsack_slices: list[tuple[float, float]] = []
        pair_caps: dict[tuple[str, str], float] = {}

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
                    return Proposal(tuple(selected_exp), pl.name, pl)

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

        for _prio, sg, neg_c, _nb, _na, act, label in wave_pool:
            if len(selected) >= wave_cap:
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
            selected_gains += sg
            selected_costs += -neg_c
            rem_avail -= res.immediate_cost + res.commit_cost

        if not selected:
            return Proposal(reason="budget exhausted")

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

    def __post_init__(self):
        super().__post_init__()
        if self.min_fresh < 2:
            raise ValueError("min_fresh must be >= 2")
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
                else:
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

        win = max(self.frontier_window, 64)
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

        wave_cap = min(int(self.max_actions_per_wave), int(contract.wave_size))
        feas = getattr(state, "feasibility", None) or ActionFeasibility()
        avail = state.available
        avail_tol = avail + 1e-12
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
            return pilot_s0_prop

        cursor_cache = state.memory.get("_vnext_cursors")
        if cursor_cache is None or cursor_cache[0] != id(state.partitions):
            cursor_cache = (id(state.partitions), {b: 0 for b in state.partitions})
            state.memory["_vnext_cursors"] = cursor_cache
        cursors: dict[str, int] = cursor_cache[1]

        cid_to_bucket: dict[str, str] = {}
        bucket_pi_map: dict[str, float] = {}
        bucket_states: list[
            tuple[int, str, tuple[str, ...], int, list[str], float, float, float, int]
        ] = []
        any_unjudged = False
        any_affordable_unjudged = False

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
        upgrade_actions: list[tuple[float, float, float, int, ActionSpec, str]] = []
        knapsack_slices: list[tuple[float, float]] = []
        pair_caps: dict[tuple[str, str], float] = {}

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
        eff_lam = lam_t * (1.0 - 1e-6)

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
                    return Proposal(tuple(selected_exp), pl.name, pl)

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

        for _prio, sg, neg_c, _nb, _na, act, label, plan_c_bud, min_req in wave_pool:
            if len(selected) >= wave_cap:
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
            selected_gains += sg
            selected_costs += -neg_c
            rem_avail -= res.immediate_cost + res.commit_cost
            rem_plan_budget -= max(res.immediate_cost + res.commit_cost, plan_c_bud)
            if act.kind in ("S1", "S2"):
                n_groups_in_wave += 1

        if not selected:
            return Proposal(reason="budget exhausted")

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
