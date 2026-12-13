from collections.abc import Mapping
from dataclasses import dataclass, field
from math import fsum, isfinite, prod
from typing import Protocol

from ..contracts import ActionSpec, ReservationMode


class CostPredictor(Protocol):
    def estimate_incremental(self, action, state, catalog) -> float: ...


class PlanForecaster(Protocol):
    def estimate(self, plan, option, state, catalog, contract): ...


@dataclass(frozen=True)
class FeasibilityResult:
    feasible: bool
    reason: str
    immediate_cost: float
    min_viable_cost: float
    commit_cost: float
    expected_cost: float
    fresh_followups: tuple[ActionSpec, ...] = ()


@dataclass(frozen=True)
class ActionFeasibility:
    """Shared pre-selection and pre-dispatch gate separating C_hat, C_min, and C_commit."""

    positive: float = 0.95
    reservation_mode: ReservationMode = "lock_min_followup"

    def __post_init__(self):
        if self.reservation_mode not in ("lock_min_followup", "cover_max_branch", "best_effort"):
            raise ValueError(f"unknown reservation mode {self.reservation_mode!r}")
        if not 0 <= self.positive <= 1:
            raise ValueError("invalid positive threshold")

    def check(
        self,
        action: ActionSpec,
        state,
        catalog,
        contract,
        *,
        available: float | None = None,
        prior_commitment: float = 0.0,
        predictor: CostPredictor | None = None,
    ) -> FeasibilityResult:
        avail = state.available if available is None else available
        eff_avail = avail + prior_commitment
        if action.key in state.requested or action.key in catalog.paid:
            return FeasibilityResult(False, "already requested", 0.0, 0.0, 0.0, 0.0)
        if action.kind == "S4" and not catalog.admissions.get("S4"):
            return FeasibilityResult(False, "S4 not admitted", 0.0, 0.0, 0.0, 0.0)
        imm = catalog.estimate(action)
        exp = predictor.estimate_incremental(action, state, catalog) if predictor else imm
        if action.kind not in ("S1", "S2"):
            ok = eff_avail + 1e-12 >= imm
            return FeasibilityResult(ok, "" if ok else "insufficient balance", imm, imm, 0.0, exp)
        points = [catalog.point[action.tier, x] for x in action.members]
        fresh = tuple(
            p
            for p in points
            if p.key not in catalog.paid
            and p.key not in state.pending
            and state.decisions[p.members[0]].source not in ("rule", "S0")
        )
        known = any(
            p.key in catalog.paid
            and (state.decisions[p.members[0]].probability or 0) >= self.positive
            and contract.gain(state.decisions[p.members[0]].probability or 0) >= 0
            for p in points
        )
        if not fresh:
            return FeasibilityResult(False, "no residual", 0.0, 0.0, 0.0, 0.0)
        if len(action.members) == 1 or (action.kind == "S1" and known):
            return FeasibilityResult(False, "singleton or already open", 0.0, 0.0, 0.0, 0.0, fresh)
        min_f = min(catalog.estimate(p) for p in fresh)
        max_f = fsum(catalog.estimate(p) for p in fresh)
        if action.kind == "S2" and not contract.allow_prior:
            c_min = imm + (max_f if self.reservation_mode == "cover_max_branch" else min_f)
            if self.reservation_mode == "lock_min_followup":
                c_commit = min_f
            elif self.reservation_mode == "cover_max_branch":
                c_commit = max_f
            else:
                c_commit = 0.0
        else:
            c_commit = max_f if self.reservation_mode == "cover_max_branch" else 0.0
            c_min = imm + c_commit
        ok = eff_avail + 1e-12 >= c_min
        return FeasibilityResult(
            ok, "" if ok else "insufficient balance", imm, c_min, c_commit, exp, fresh
        )


@dataclass(frozen=True)
class ConditionalCost:
    fallback_probability: float = 1.0

    def estimate_incremental(self, action, state, catalog):
        if action.key in catalog.paid:
            return 0.0
        cost = catalog.estimate(action)
        if action.kind not in ("S1", "S2"):
            return cost
        probs = state.memory.get("fallback_probabilities", {})
        for cid in action.members:
            p = probs.get((action.key, cid), self.fallback_probability)
            if len(action.members) == 1:
                p = 1.0
            if not 0 <= p <= 1:
                raise ValueError("invalid fallback probability")
            a = catalog.point[action.tier, cid]
            if a.key not in state.pending and state.decisions[cid].source != "rule":
                cost += p * catalog.estimate(a)
        return cost


@dataclass(frozen=True)
class GroupRiskStats:
    """Offline valid-slice S1/S2 fallback statistics from Main1 (§5.1 / 1.4-fallback)."""

    empty_open_rate: float
    nonempty_close_rate: float
    single_witness_rate: float = 0.0

    def __post_init__(self):
        vals = (self.empty_open_rate, self.nonempty_close_rate, self.single_witness_rate)
        if any(not isfinite(v) or not (0.0 <= v <= 1.0) for v in vals):
            raise ValueError("group risk rates must lie in [0, 1]")
        if self.nonempty_close_rate + self.single_witness_rate > 1.0 + 1e-9:
            raise ValueError("nonempty_close_rate + single_witness_rate cannot exceed 1")


DEFAULT_GROUP_RISK_STATS: dict[tuple[str, str], GroupRiskStats] = {
    ("S1", "tdec_0p8b"): GroupRiskStats(0.4485, 0.2174, 0.0),
    ("S1", "tdec_2b"): GroupRiskStats(0.4013, 0.2377, 0.0),
    ("S1", "tdec_4b"): GroupRiskStats(0.3516, 0.1708, 0.0),
    ("S1", "tdec_9b"): GroupRiskStats(0.3424, 0.1636, 0.0),
    ("S2", "tdec_0p8b"): GroupRiskStats(0.7347, 0.0265, 0.0093),
    ("S2", "tdec_2b"): GroupRiskStats(0.7175, 0.0301, 0.0228),
    ("S2", "tdec_4b"): GroupRiskStats(0.4926, 0.0521, 0.0792),
    ("S2", "tdec_9b"): GroupRiskStats(0.4514, 0.0609, 0.0779),
}


def _coerce_group_stats_key(key) -> tuple[str, str]:
    if isinstance(key, tuple) and len(key) == 2:
        return str(key[0]), str(key[1])
    if isinstance(key, str) and ":" in key:
        kind, tier = key.split(":", 1)
        return kind.strip(), tier.strip()
    raise ValueError(f"invalid group risk key {key!r}; expected (kind, tier) or 'kind:tier'")


def _coerce_group_stats_val(val) -> GroupRiskStats:
    if isinstance(val, GroupRiskStats):
        return val
    if isinstance(val, Mapping):
        return GroupRiskStats(**val)
    if isinstance(val, (tuple, list)) and 2 <= len(val) <= 3:
        return GroupRiskStats(*map(float, val))
    raise TypeError(f"expected GroupRiskStats, mapping, or tuple, got {type(val)!r}")


@dataclass(frozen=True)
class DensityAwareGroupCost:
    """Bucket-density-aware S1/S2 incremental cost predictor (§3.3, Main1 §1.4 & Main2 §2.1).

    Combines online per-bucket posterior prevalence p_hat_b (from Wave-1 S0 sampling and
    in-bucket paid decisions) with audited tier/structure fallback rates, and blends with
    realized group fallback fractions in the same bucket once groups execute.
    """

    risk_stats: Mapping = field(default_factory=lambda: dict(DEFAULT_GROUP_RISK_STATS))
    default_prevalence: float = 0.20
    prior_items: float = 2.0
    prior_groups: float = 4.0

    def __post_init__(self):
        if not (0.0 < self.default_prevalence < 1.0):
            raise ValueError("default_prevalence must lie in (0, 1)")
        if self.prior_items <= 0.0 or self.prior_groups < 0.0:
            raise ValueError("invalid shrinkage strengths")
        merged = dict(DEFAULT_GROUP_RISK_STATS)
        for k, v in self.risk_stats.items():
            merged[_coerce_group_stats_key(k)] = _coerce_group_stats_val(v)
        object.__setattr__(
            self, "risk_stats", {f"{k[0]}:{k[1]}": v for k, v in sorted(merged.items())}
        )
        object.__setattr__(self, "_stats", merged)

    def _stats_for(self, kind: str, tier: str) -> GroupRiskStats:
        if (kind, tier) in self._stats:
            return self._stats[kind, tier]
        if kind == "S1":
            return GroupRiskStats(0.35, 0.18, 0.0)
        return GroupRiskStats(0.50, 0.05, 0.08)

    def _bucket_for_member(self, cid: str, state) -> tuple[str, tuple[str, ...]]:
        for b_name, ids in state.partitions.items():
            if cid in ids:
                return b_name, ids
        return "all", tuple(state.candidates.keys())

    def bucket_prevalence(self, b_name: str, part_ids: tuple[str, ...], state) -> float:
        post_map = state.memory.get("partition_posteriors") or {}
        if b_name in post_map:
            base_p = float(post_map[b_name])
        else:
            priors = [
                float(state.candidates[x].prior)
                for x in part_ids
                if state.candidates[x].prior is not None
            ]
            if priors:
                base_p = fsum(priors) / len(priors)
            else:
                all_paid = [
                    float(d.probability)
                    for d in state.decisions.values()
                    if d.source in ("S0", "S4", "rule") and d.probability is not None
                ]
                base_p = (
                    (self.prior_items * self.default_prevalence + fsum(all_paid))
                    / (self.prior_items + len(all_paid))
                    if all_paid
                    else self.default_prevalence
                )

        paid_in_b = [
            float(state.decisions[x].probability)
            for x in part_ids
            if state.decisions[x].source in ("S0", "S4", "rule", "S1:closed", "S2:closed")
            and state.decisions[x].probability is not None
        ]
        if b_name in post_map and not any(
            state.decisions[x].source in ("S1:closed", "S2:closed") for x in part_ids
        ):
            # Avoid double-counting Wave-1 S0 items already absorbed into partition_posteriors
            # unless additional post-selection decisions have accumulated.
            sel_rec = state.memory.get("partition_selection")
            sampled = set(sel_rec.sample_ids) if sel_rec is not None else set()
            extra_paid = [
                float(state.decisions[x].probability)
                for x in part_ids
                if x not in sampled
                and state.decisions[x].source in ("S0", "S4", "rule", "S1:closed", "S2:closed")
                and state.decisions[x].probability is not None
            ]
            if not extra_paid:
                return max(1e-6, min(1.0 - 1e-6, base_p))
            p_est = (self.prior_items * base_p + fsum(extra_paid)) / (
                self.prior_items + len(extra_paid)
            )
            return max(1e-6, min(1.0 - 1e-6, p_est))

        if not paid_in_b:
            return max(1e-6, min(1.0 - 1e-6, base_p))
        p_est = (self.prior_items * base_p + fsum(paid_in_b)) / (self.prior_items + len(paid_in_b))
        return max(1e-6, min(1.0 - 1e-6, p_est))

    def fallback_rate_for(self, action: ActionSpec, state, catalog) -> float:
        m = len(action.members)
        if m <= 1:
            return 1.0
        b_name, part_ids = self._bucket_for_member(action.members[0], state)
        p_b = self.bucket_prevalence(b_name, part_ids, state)
        member_ps = [
            float(state.decisions[x].probability)
            if state.decisions[x].source in ("S0", "rule")
            and state.decisions[x].probability is not None
            else p_b
            for x in action.members
        ]
        q_empty = prod(max(0.0, min(1.0, 1.0 - px)) for px in member_ps)
        q_nonempty = 1.0 - q_empty
        st = self._stats_for(action.kind, action.tier)
        if action.kind == "S1":
            # Legitimate cost pruning comes strictly from empty groups staying closed;
            # never credit non-empty false-closes (FN errors) as a cost discount.
            f_prior = q_empty * st.empty_open_rate + q_nonempty
        else:
            nonempty_frac = st.single_witness_rate * (1.0 / m) + (1.0 - st.single_witness_rate)
            f_prior = q_empty * st.empty_open_rate + q_nonempty * nonempty_frac

        part_set = set(part_ids)
        paid_same = [
            g
            for g in catalog.groups.get((action.tier, action.kind, action.k), ())
            if g.key in catalog.paid and part_set.issuperset(g.members)
        ]
        if paid_same:
            fb_cost = 0.0
            base_cost = 0.0
            for g in paid_same:
                fb_keys = state.fallbacks.get(g.key, ())
                fb_cost += fsum(
                    catalog.price(catalog.actions[fk]) for fk in fb_keys if fk in catalog.actions
                )
                base_cost += fsum(
                    catalog.price(catalog.point[g.tier, x])
                    for x in g.members
                    if state.decisions[x].source != "rule"
                )
            if base_cost > 1e-12:
                f_obs = min(1.0, max(0.0, fb_cost / base_cost))
                n_g = float(len(paid_same))
                f_prior = (self.prior_groups * f_prior + n_g * f_obs) / (self.prior_groups + n_g)
        return min(1.0, max(0.0, f_prior))

    def estimate_incremental(self, action, state, catalog) -> float:
        if action.key in catalog.paid:
            return 0.0
        cost = catalog.estimate(action)
        if action.kind not in ("S1", "S2"):
            return cost
        probs = state.memory.get("fallback_probabilities", {})
        f_rate = self.fallback_rate_for(action, state, catalog)
        for cid in action.members:
            p = probs.get((action.key, cid), f_rate)
            if not 0.0 <= p <= 1.0:
                raise ValueError("invalid fallback probability")
            pt = catalog.point[action.tier, cid]
            if (
                pt.key not in catalog.paid
                and pt.key not in state.pending
                and state.decisions[cid].source not in ("rule", "S0")
            ):
                cost += p * catalog.estimate(pt)
        return cost
