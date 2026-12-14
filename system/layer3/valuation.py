"""One-step values using only pre-dispatch information (paper §2.6, rule 2)."""

from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from math import fsum, isfinite

from .voi import DensityAwareGroupCost


def _wave_topk_cache(state, contract):
    """Per-wave exact cache of incumbents, kth_gain, and non-incumbent runner_up_gain."""
    key = (
        getattr(state, "_epoch", 0),
        contract.limit,
        contract.weights,
        contract.allow_prior,
        len(state.returned),
    )
    cached = state.memory.get("_voi_topk_cache")
    if cached is not None and cached[0] == key:
        return cached[1]
    chosen = state.returned
    incumbents = frozenset(chosen)
    if contract.limit is None or len(chosen) < contract.limit:
        kth_gain = 0.0
        runner_up = 0.0
    else:
        kth_gain = max(0.0, contract.gain(state.decisions[chosen[-1]].probability))
        runner_up = max(
            (
                max(0.0, contract.gain(d.probability))
                for key_cid, d in state.decisions.items()
                if key_cid not in incumbents
                and d.eligible
                and d.probability is not None
                and (contract.allow_prior or d.source != "prior")
            ),
            default=0.0,
        )
    data = {
        "incumbents": incumbents,
        "kth_gain": kth_gain,
        "runner_up": runner_up,
        "elig_top_k": None,
    }
    state.memory["_voi_topk_cache"] = (key, data)
    return data


def _replacement_gain(cid, state, contract):
    """Gain of the K-th eligible alternative when cid is excluded.

    The default admission rule keeps state.returned sorted by descending gain.
    Only an incumbent at a full LIMIT requires finding a new runner-up.
    """
    if contract.limit is None or len(state.returned) < contract.limit:
        return 0.0
    info = _wave_topk_cache(state, contract)
    return info["runner_up"] if cid in info["incumbents"] else info["kth_gain"]


@dataclass(frozen=True)
class PointwiseVOI:
    """Forecast an S0 readout as a binary signal, holding other posteriors fixed.

    Each tier needs a supplied (true positive rate, false positive rate) for the
    intended population. (1, 0) gives perfect information. The binary model is
    used only to rank actions. Actual admission uses the paid calibrated readout.
    """

    signal_rates: Mapping[str, tuple[float, float]]

    def __post_init__(self):
        for tpr, fpr in self.signal_rates.values():
            if not (0 <= tpr <= 1 and 0 <= fpr <= 1):
                raise ValueError("invalid conditional signal rates")

    def estimate_step(self, action, state, catalog, contract):
        if action.kind != "S0" or action.tier not in self.signal_rates:
            return None
        cid = action.members[0]
        d = state.decisions[cid]
        p = d.probability
        if p is None:
            return None
        cost = catalog.estimate(action)
        if contract.limit == 0:
            return 0.0, cost
        mu = _replacement_gain(cid, state, contract)
        eligible = d.eligible and (d.source != "prior" or contract.allow_prior)
        before = max(0.0, contract.gain(p) - mu) if eligible else 0.0
        tpr, fpr = self.signal_rates[action.tier]
        # Weight each branch by its probability before taking the positive part.
        # This also handles impossible signals without dividing by zero.
        r, f, n = contract.weights
        after = fsum(
            max(0.0, p * tp * (r + n - mu) - (1 - p) * fp * (f + mu))
            for tp, fp in ((tpr, fpr), (1 - tpr, 1 - fpr))
        )
        return max(0.0, after - before), cost


@dataclass(frozen=True)
class EscalationBin:
    """Conditional paired transition profile for p_low in [low, high].

    Captures asymmetric 4-way utility transitions under correlated errors (§5.1 / Main1 §1.3):
        FN -> TP: +(A - mu)
        FP -> TN: +(F + mu)
        TP -> FN: -(A - mu)
        TN -> FP: -(F + mu)
    where A = R_TP + L_FN and F = L_FP. When `samples` ((p_low, p_high, target), ...) are
    present, transitions adapt dynamically to the active contract weights and LIMIT runner-up mu.
    """

    low: float
    high: float
    p_fn_to_tp: float = 0.0
    p_fp_to_tn: float = 0.0
    p_tp_to_fn: float = 0.0
    p_tn_to_fp: float = 0.0
    samples: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self):
        if not (0.0 <= self.low <= self.high <= 1.0):
            raise ValueError("invalid EscalationBin probability interval")
        rates = (self.p_fn_to_tp, self.p_fp_to_tn, self.p_tp_to_fn, self.p_tn_to_fp)
        if any(not isfinite(v) or v < -1e-12 for v in rates) or fsum(rates) > 1.0 + 1e-9:
            raise ValueError("invalid 4-way transition probabilities")
        for row in self.samples:
            if len(row) != 3 or any(not isfinite(v) or not (0.0 <= v <= 1.0) for v in row):
                raise ValueError("invalid paired escalation sample")
        if self.samples:
            ordered = sorted(self.samples, key=lambda r: r[1])
            phs = tuple(r[1] for r in ordered)
            pref_t = [0.0]
            pref_f = [0.0]
            for _pl, _ph, tg in ordered:
                pref_t.append(pref_t[-1] + tg)
                pref_f.append(pref_f[-1] + (1.0 - tg))
            object.__setattr__(self, "_sorted_ph", phs)
            object.__setattr__(self, "_pref_t", tuple(pref_t))
            object.__setattr__(self, "_pref_f", tuple(pref_f))
        else:
            object.__setattr__(self, "_sorted_ph", ())
            object.__setattr__(self, "_pref_t", (0.0,))
            object.__setattr__(self, "_pref_f", (0.0,))

    def contains(self, p: float) -> bool:
        return self.low - 1e-12 <= p <= self.high + 1e-12

    def expected_delta(self, p_low: float, contract, mu: float = 0.0) -> float:
        r_tp, l_fp, l_fn = contract.weights
        a_pos = float(r_tp + l_fn)
        f_neg = float(l_fp)
        if self.samples:
            admit_low = (p_low * a_pos - (1.0 - p_low) * f_neg - mu) >= -1e-15
            phs = self._sorted_ph
            m = len(phs)
            denom = a_pos + f_neg
            if denom > 0.0:
                thresh = (f_neg + mu - 1e-15) / denom
                idx = bisect_left(phs, thresh)
                while (
                    idx > 0 and (phs[idx - 1] * a_pos - (1.0 - phs[idx - 1]) * f_neg - mu) >= -1e-15
                ):
                    idx -= 1
                while idx < m and (phs[idx] * a_pos - (1.0 - phs[idx]) * f_neg - mu) < -1e-15:
                    idx += 1
            else:
                idx = 0 if (-f_neg - mu) >= -1e-15 else m
            if not admit_low:
                t_hi = self._pref_t[m] - self._pref_t[idx]
                f_hi = self._pref_f[m] - self._pref_f[idx]
                return (t_hi * (a_pos - mu) - f_hi * (f_neg + mu)) / m
            t_lo = self._pref_t[idx]
            f_lo = self._pref_f[idx]
            return (f_lo * (f_neg + mu) - t_lo * (a_pos - mu)) / m
        return (a_pos - mu) * (self.p_fn_to_tp - self.p_tp_to_fn) + (f_neg + mu) * (
            self.p_fp_to_tn - self.p_tn_to_fp
        )


def fit_paired_escalation_profile(
    records: Iterable[tuple[float, float, float]],
    *,
    bins: int = 5,
    weights: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> tuple[EscalationBin, ...]:
    """Fit quantile-binned paired (p_low, p_high, target) escalation profiles."""
    if bins < 1:
        raise ValueError("bins must be >= 1")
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

    n = len(cleaned)
    n_bins = min(bins, n)
    a_pos = float(weights[0] + weights[2])
    f_neg = float(weights[1])

    chunks: list[list[tuple[float, float, float]]] = []
    for idx in range(n_bins):
        start = (idx * n) // n_bins
        end = ((idx + 1) * n) // n_bins
        if end > start:
            chunks.append(cleaned[start:end])

    out: list[EscalationBin] = []
    for idx, chunk in enumerate(chunks):
        lo = 0.0 if idx == 0 else 0.5 * (chunks[idx - 1][-1][0] + chunk[0][0])
        hi = 1.0 if idx == len(chunks) - 1 else 0.5 * (chunk[-1][0] + chunks[idx + 1][0][0])
        fn_tp = fp_tn = tp_fn = tn_fp = 0.0
        for pl, ph, tg in chunk:
            d_l = (pl * a_pos - (1.0 - pl) * f_neg) >= -1e-15
            d_h = (ph * a_pos - (1.0 - ph) * f_neg) >= -1e-15
            if not d_l and d_h:
                fn_tp += tg
                tn_fp += 1.0 - tg
            elif d_l and not d_h:
                fp_tn += 1.0 - tg
                tp_fn += tg
        m = float(len(chunk))
        out.append(
            EscalationBin(
                low=lo,
                high=hi,
                p_fn_to_tp=fn_tp / m,
                p_fp_to_tn=fp_tn / m,
                p_tp_to_fn=tp_fn / m,
                p_tn_to_fp=tn_fp / m,
                samples=tuple(chunk),
            )
        )
    return tuple(out)


def _normalize_profile_key(key) -> tuple[str, str]:
    if isinstance(key, tuple) and len(key) == 2:
        return str(key[0]), str(key[1])
    if isinstance(key, str) and "->" in key:
        left, right = key.split("->", 1)
        return left.strip(), right.strip()
    raise ValueError(f"invalid paired escalation key {key!r}; expected (low, high) or 'low->high'")


def _coerce_bin(entry) -> EscalationBin:
    if isinstance(entry, EscalationBin):
        return entry
    if isinstance(entry, Mapping):
        data = dict(entry)
        if "samples" in data:
            data["samples"] = tuple(tuple(map(float, r)) for r in data["samples"])
        return EscalationBin(**data)
    raise TypeError(f"expected EscalationBin or mapping, got {type(entry)!r}")


@dataclass(frozen=True)
class PairedEscalationVOI:
    """Value cross-tier S0 escalation (noul_L -> noul_H) using paired 4-way utility transitions.

    Accounts for correlated errors and asymmetric FN/FP transition weights so pairs with
    negative net utility (e.g. 4B -> 9B when TP->FN losses outweigh FP->TN gains) receive
    non-positive step_gain and are not dispatched. Delegates non-upgrade actions to
    `fallback_valuer` when provided.
    """

    profiles: Mapping
    fallback_valuer: object | None = None

    def __post_init__(self):
        norm: dict[tuple[str, str], tuple[EscalationBin, ...]] = {}
        serializable: dict[str, tuple[EscalationBin, ...]] = {}
        for raw_k, raw_bins in self.profiles.items():
            pair = _normalize_profile_key(raw_k)
            if pair[0] == pair[1] or not raw_bins:
                raise ValueError(f"invalid paired escalation profile for {pair!r}")
            bins_tuple = tuple(_coerce_bin(b) for b in raw_bins)
            norm[pair] = bins_tuple
            serializable[f"{pair[0]}->{pair[1]}"] = bins_tuple
        object.__setattr__(self, "profiles", serializable)
        object.__setattr__(self, "_profiles", norm)

    def _lookup_bin(self, low_tier: str, high_tier: str, p_low: float) -> EscalationBin | None:
        bins = self._profiles.get((low_tier, high_tier))
        if not bins:
            return None
        for b in bins:
            if b.contains(p_low):
                return b
        return min(bins, key=lambda b: min(abs(p_low - b.low), abs(p_low - b.high)))

    def _delegate(self, action, option, state, catalog, contract):
        if self.fallback_valuer is None:
            return None
        if option is not None and hasattr(self.fallback_valuer, "estimate_option"):
            return self.fallback_valuer.estimate_option(action, option, state, catalog, contract)
        return self.fallback_valuer.estimate_step(action, state, catalog, contract)

    def estimate_option(self, action, option, state, catalog, contract):
        if action.kind == "S0":
            cid = action.members[0]
            d = state.decisions[cid]
            if d.source == "S0" and d.probability is not None and len(d.dependencies) == 1:
                prev_tier = catalog.actions[d.dependencies[0]].tier
                p_low = float(d.probability)
                b = self._lookup_bin(prev_tier, action.tier, p_low)
                if b is not None:
                    cost = catalog.estimate(action)
                    if contract.limit == 0:
                        return 0.0, cost
                    mu = _replacement_gain(cid, state, contract)
                    r_tp, l_fp, l_fn = contract.weights
                    admit_low = (p_low * (r_tp + l_fn) - (1.0 - p_low) * l_fp - mu) >= -1e-15
                    delta_cache = state.memory.get("_pe_delta_cache")
                    epoch = getattr(state, "_epoch", 0)
                    if delta_cache is None or delta_cache[0] != (id(self), epoch, contract.weights):
                        delta_cache = ((id(self), epoch, contract.weights), {})
                        state.memory["_pe_delta_cache"] = delta_cache
                    d_key = (id(b), admit_low, mu)
                    val = delta_cache[1].get(d_key)
                    if val is None:
                        val = b.expected_delta(p_low, contract, mu)
                        delta_cache[1][d_key] = val
                    return val, cost
        return self._delegate(action, option, state, catalog, contract)

    def estimate_step(self, action, state, catalog, contract):
        return self.estimate_option(action, None, state, catalog, contract)


@dataclass(frozen=True)
class FirstTouchVOI:
    """First-touch one-step action valuer across S0, S1, S2, and S4 (§3.2, §3.3).

    Uses candidate prior or online bucket posterior p_hat_b when candidate.prior is None,
    jointly caps multi-item group/S4 discovery against available LIMIT K replacement slots,
    and prices S1/S2 expected follow-up confirmations via `cost_predictor`.
    """

    signal_rates: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    cost_predictor: DensityAwareGroupCost = field(default_factory=DensityAwareGroupCost)
    default_prior: float = 0.20
    prior_items: float = 2.0
    s4_fallback_rate: float = 0.15
    uncompleted_s4_amortization: float = 0.0

    def __post_init__(self):
        if not (0.0 < self.default_prior < 1.0) or self.prior_items <= 0.0:
            raise ValueError("invalid FirstTouchVOI prior settings")
        if not (0.0 <= self.s4_fallback_rate <= 1.0):
            raise ValueError("s4_fallback_rate must lie in [0, 1]")
        if not (0.0 <= self.uncompleted_s4_amortization <= 1.0):
            raise ValueError("uncompleted_s4_amortization must lie in [0, 1]")
        norm_sr: dict[str, tuple[float, float]] = {}
        for tier, (tpr, fpr) in self.signal_rates.items():
            t_v, f_v = float(tpr), float(fpr)
            if not (0.0 <= t_v <= 1.0 and 0.0 <= f_v <= 1.0):
                raise ValueError("invalid conditional signal rates")
            norm_sr[str(tier)] = (t_v, f_v)
        object.__setattr__(self, "signal_rates", norm_sr)

    def _item_prior(self, cid: str, state) -> float:
        d = state.decisions[cid]
        if d.probability is not None:
            return max(1e-6, min(1.0 - 1e-6, float(d.probability)))
        c_prior = state.candidates[cid].prior
        if c_prior is not None:
            return max(1e-6, min(1.0 - 1e-6, float(c_prior)))
        b_name, part_ids = self.cost_predictor._bucket_for_member(cid, state)
        return self.cost_predictor.bucket_prevalence(b_name, part_ids, state)

    def _single_discovery_gain(
        self, p: float, tier: str, mu: float, contract, *, eligible_before: bool = False
    ) -> float:
        tpr, fpr = self.signal_rates.get(tier, (1.0, 0.0))
        r_tp, l_fp, l_fn = contract.weights
        a_pos = float(r_tp + l_fn)
        f_neg = float(l_fp)
        before = max(0.0, contract.gain(p) - mu) if eligible_before else 0.0
        a_m = a_pos - mu
        f_m = f_neg + mu
        q = 1.0 - p
        b1 = p * tpr * a_m - q * fpr * f_m
        b0 = p * (1.0 - tpr) * a_m - q * (1.0 - fpr) * f_m
        after = max(0.0, b1) + max(0.0, b0)
        return max(0.0, after - before)

    def _branch_gains(self, p: float, tier: str, contract) -> tuple[float, float, float]:
        """Return `(q_hi, g_hi, g_lo)` with `g_hi >= g_lo >= 0` for the two signal branches."""
        tpr, fpr = self.signal_rates.get(tier, (1.0, 0.0))
        r_tp, l_fp, l_fn = contract.weights
        a_pos = float(r_tp + l_fn)
        f_neg = float(l_fp)
        q1 = p * tpr + (1.0 - p) * fpr
        g1 = max(0.0, (p * tpr * a_pos - (1.0 - p) * fpr * f_neg) / q1) if q1 > 1e-15 else 0.0
        q0 = 1.0 - q1
        g0 = (
            max(0.0, (p * (1.0 - tpr) * a_pos - (1.0 - p) * (1.0 - fpr) * f_neg) / q0)
            if q0 > 1e-15
            else 0.0
        )
        if g0 > g1:
            return q0, g0, g1
        return q1, g1, g0

    def _joint_discovery_gain(
        self, target_cids: list[str] | tuple[str, ...], tier: str, keep_pos: float, state, contract
    ) -> float:
        """Exact Poisson-binomial Top-K expected discovery gain across competing candidates."""
        if not target_cids or keep_pos <= 0.0 or contract.limit == 0:
            return 0.0
        if contract.limit is None:
            return keep_pos * fsum(
                self._single_discovery_gain(
                    self._item_prior(cid, state),
                    tier,
                    0.0,
                    contract,
                    eligible_before=(
                        state.decisions[cid].eligible
                        and (state.decisions[cid].source != "prior" or contract.allow_prior)
                    ),
                )
                for cid in target_cids
            )

        k_lim = int(contract.limit)
        excluded = set(target_cids)
        if not contract.allow_prior and all(
            state.decisions[cid].source == "prior" for cid in target_cids
        ):
            info = _wave_topk_cache(state, contract)
            other_elig = info["elig_top_k"]
            if other_elig is None:
                other_elig = sorted(
                    (
                        max(0.0, contract.gain(float(d.probability)))
                        for d in state.decisions.values()
                        if d.eligible
                        and d.probability is not None
                        and d.source != "prior"
                        and contract.gain(float(d.probability)) >= -1e-15
                    ),
                    reverse=True,
                )[:k_lim]
                info["elig_top_k"] = other_elig
        else:
            other_elig = sorted(
                (
                    max(0.0, contract.gain(float(d.probability)))
                    for cid, d in state.decisions.items()
                    if cid not in excluded
                    and d.eligible
                    and d.probability is not None
                    and (contract.allow_prior or d.source != "prior")
                    and contract.gain(float(d.probability)) >= -1e-15
                ),
                reverse=True,
            )[:k_lim]

        branches = [
            self._branch_gains(self._item_prior(cid, state), tier, contract) for cid in target_cids
        ]
        if not contract.allow_prior and all(g_lo == 0.0 for _q, _gh, g_lo in branches):
            pos_items = sorted(
                ((g_hi, q_hi) for q_hi, g_hi, _ in branches if g_hi > 0.0 and q_hi > 0.0),
                key=lambda pair: -pair[0],
            )
            if not pos_items:
                return 0.0
            m_pos = len(pos_items)
            cap = min(m_pos, k_lim)
            n_empty = max(0, k_lim - len(other_elig))
            if n_empty >= cap:
                slot_mu = [0.0] * cap
            else:
                need_from_elig = cap - n_empty
                # Smallest `need_from_elig` items of descending `other_elig`, in ascending order
                tail = other_elig[-need_from_elig:] if need_from_elig > 0 else []
                slot_mu = [0.0] * n_empty + list(reversed(tail))
            dist = [0.0] * (cap + 1)
            dist[0] = 1.0
            delta = 0.0
            for idx_j, (g_val, q_val) in enumerate(pos_items):
                max_s = min(idx_j, cap - 1)
                contrib = fsum(dist[s] * max(0.0, g_val - slot_mu[s]) for s in range(max_s + 1))
                if contrib <= 0.0 and g_val <= slot_mu[0] + 1e-15:
                    break
                delta += q_val * contrib
                if idx_j + 1 < m_pos:
                    dist[cap] += q_val * dist[cap - 1]
                    for s in range(min(idx_j + 1, cap - 1), 0, -1):
                        dist[s] = dist[s] * (1.0 - q_val) + dist[s - 1] * q_val
                    dist[0] *= 1.0 - q_val
            return keep_pos * max(0.0, delta)

        before_gains = list(other_elig)
        if contract.allow_prior:
            for cid in target_cids:
                d = state.decisions[cid]
                if d.eligible:
                    g_pre = contract.gain(self._item_prior(cid, state))
                    if g_pre >= -1e-15:
                        before_gains.append(max(0.0, g_pre))
            before_gains = sorted(before_gains, reverse=True)[:k_lim]
            eff_k = k_lim
            eff_other = other_elig
            u_before = fsum(before_gains)
        else:
            # Exact Top-K invariance: m new items can displace at most the bottom m slots,
            # so the top `locked = max(0, K - m)` items of `other_elig` are always retained.
            m_new = len(branches)
            locked = max(0, k_lim - m_new)
            eff_k = k_lim - locked
            eff_other = other_elig[locked:]
            u_before = fsum(eff_other)

        levels = sorted(
            {v for v in eff_other if v > 0.0}
            | {g_hi for _q, g_hi, _gl in branches if g_hi > 0.0}
            | {g_lo for _q, _gh, g_lo in branches if g_lo > 0.0}
        )
        if not levels:
            return 0.0
        e_after = 0.0
        prev_u = 0.0
        for u in levels:
            det_ones = sum(1 for v in eff_other if v >= u - 1e-15) + sum(
                1 for _q, _gh, g_lo in branches if g_lo >= u - 1e-15
            )
            k_rem = eff_k - det_ones
            if k_rem <= 0:
                exp_min = float(eff_k)
            else:
                active_qs = [
                    q_hi for q_hi, g_hi, g_lo in branches if g_lo < u - 1e-15 <= g_hi and q_hi > 0.0
                ]
                if len(active_qs) <= k_rem:
                    exp_min = float(det_ones) + fsum(active_qs)
                else:
                    dp = [0.0] * (k_rem + 1)
                    dp[0] = 1.0
                    for idx_a, q_a in enumerate(active_qs):
                        dp[k_rem] += q_a * dp[k_rem - 1]
                        for s in range(min(idx_a + 1, k_rem - 1), 0, -1):
                            dp[s] = dp[s] * (1.0 - q_a) + dp[s - 1] * q_a
                        dp[0] *= 1.0 - q_a
                    exp_min = float(det_ones) + fsum(s * dp[s] for s in range(1, k_rem + 1))
            e_after += (u - prev_u) * exp_min
            prev_u = u
        return keep_pos * max(0.0, e_after - u_before)

    def estimate_option(self, action, option, state, catalog, contract):
        if contract.limit == 0:
            return 0.0, catalog.estimate(action)

        if action.kind == "S0":
            cid = action.members[0]
            d = state.decisions[cid]
            p = self._item_prior(cid, state)
            mu = _replacement_gain(cid, state, contract)
            elig = d.eligible and (d.source != "prior" or contract.allow_prior)
            gain = self._single_discovery_gain(p, action.tier, mu, contract, eligible_before=elig)
            return gain, catalog.estimate(action)

        if action.kind in ("S1", "S2"):
            fresh = [
                cid
                for cid in action.members
                if state.decisions[cid].source == "prior"
                and catalog.point[action.tier, cid].key not in catalog.paid
                and catalog.point[action.tier, cid].key not in state.pending
            ]
            step_cost = self.cost_predictor.estimate_incremental(action, state, catalog)
            if not fresh:
                return 0.0, step_cost
            st = self.cost_predictor._stats_for(action.kind, action.tier)
            keep_pos = max(0.0, 1.0 - st.nonempty_close_rate)
            # Fast exact per-wave cache when all fresh members share one uniform-prior bucket.
            if not contract.allow_prior and all(
                state.decisions[cid].probability is None and state.candidates[cid].prior is None
                for cid in fresh
            ):
                b0, _ = self.cost_predictor._bucket_for_member(fresh[0], state)
                if all(
                    self.cost_predictor._bucket_for_member(c, state)[0] == b0 for c in fresh[1:]
                ):
                    gcache = state.memory.get("_ft_grp_gain_cache")
                    ep = (
                        id(self),
                        getattr(state, "_epoch", 0),
                        id(state.partitions),
                        contract.limit,
                        contract.weights,
                    )
                    if gcache is None or gcache[0] != ep:
                        gcache = (ep, {})
                        state.memory["_ft_grp_gain_cache"] = gcache
                    gkey = (b0, action.tier, action.kind, len(fresh))
                    cached_g = gcache[1].get(gkey)
                    if cached_g is not None:
                        return cached_g, step_cost
                    total_gain = self._joint_discovery_gain(
                        fresh, action.tier, keep_pos, state, contract
                    )
                    gcache[1][gkey] = total_gain
                    return total_gain, step_cost
            total_gain = self._joint_discovery_gain(fresh, action.tier, keep_pos, state, contract)
            return total_gain, step_cost

        if action.kind == "S4":
            unjudged = [cid for cid in action.members if state.decisions[cid].source == "prior"]
            imm_cost = catalog.estimate(action)
            if not unjudged:
                return 0.0, imm_cost
            completed = [
                cid
                for cid in unjudged
                if all(
                    e == action.entity_key or catalog.entities[action.tier, e].key in catalog.paid
                    for e in state.candidates[cid].entities
                )
            ]
            if not completed and self.uncompleted_s4_amortization <= 0.0:
                return 0.0, imm_cost
            target_cids = completed if completed else unjudged
            amort = 1.0 if completed else self.uncompleted_s4_amortization
            total_gain = self._joint_discovery_gain(
                target_cids, action.tier, amort, state, contract
            )
            fb_cost = self.s4_fallback_rate * fsum(
                catalog.estimate(catalog.point[action.tier, cid]) for cid in completed
            )
            return total_gain, imm_cost + fb_cost

        return None

    def estimate_step(self, action, state, catalog, contract):
        return self.estimate_option(action, None, state, catalog, contract)
