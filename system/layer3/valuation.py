"""One-step values using only pre-dispatch information (paper §2.6, rule 2)."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import fsum, isfinite


def _replacement_gain(cid, state, contract):
    """Gain of the K-th eligible alternative when cid is excluded.

    The default admission rule keeps state.returned sorted by descending gain.
    Only an incumbent at a full LIMIT requires finding a new runner-up.
    """
    chosen = state.returned
    if contract.limit is None or len(chosen) < contract.limit:
        return 0.0
    if cid not in chosen:
        return max(0.0, contract.gain(state.decisions[chosen[-1]].probability))
    incumbents = set(chosen)
    return max(
        (
            max(0.0, contract.gain(d.probability))
            for key, d in state.decisions.items()
            if key not in incumbents
            and d.eligible
            and d.probability is not None
            and (contract.allow_prior or d.source != "prior")
        ),
        default=0.0,
    )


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

    def contains(self, p: float) -> bool:
        return self.low - 1e-12 <= p <= self.high + 1e-12

    def expected_delta(self, p_low: float, contract, mu: float = 0.0) -> float:
        r_tp, l_fp, l_fn = contract.weights
        a_pos = float(r_tp + l_fn)
        f_neg = float(l_fp)
        if self.samples:
            admit_low = (p_low * a_pos - (1.0 - p_low) * f_neg - mu) >= -1e-15
            acc: list[float] = []
            for _pl, ph, target in self.samples:
                admit_high = (ph * a_pos - (1.0 - ph) * f_neg - mu) >= -1e-15
                if not admit_low and admit_high:
                    acc.append(target * (a_pos - mu) - (1.0 - target) * (f_neg + mu))
                elif admit_low and not admit_high:
                    acc.append((1.0 - target) * (f_neg + mu) - target * (a_pos - mu))
                else:
                    acc.append(0.0)
            return fsum(acc) / len(self.samples)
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
                b = self._lookup_bin(prev_tier, action.tier, float(d.probability))
                if b is not None:
                    cost = catalog.estimate(action)
                    if contract.limit == 0:
                        return 0.0, cost
                    mu = _replacement_gain(cid, state, contract)
                    return b.expected_delta(float(d.probability), contract, mu), cost
        return self._delegate(action, option, state, catalog, contract)

    def estimate_step(self, action, state, catalog, contract):
        return self.estimate_option(action, None, state, catalog, contract)
