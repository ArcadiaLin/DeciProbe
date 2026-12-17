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
        allow_paired_calibration: bool = False,
    ) -> FeasibilityResult:
        avail = state.available if available is None else available
        eff_avail = avail + prior_commitment
        if action.key in state.requested or action.key in catalog.paid:
            return FeasibilityResult(False, "already requested", 0.0, 0.0, 0.0, 0.0)
        if hasattr(catalog, "is_action_unlocked") and not catalog.is_action_unlocked(action):
            return FeasibilityResult(False, "unmaterialized group feature", 0.0, 0.0, 0.0, 0.0)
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
        if allow_paired_calibration and len(action.members) >= 2 and not fresh:
            all_same_tier_s0 = all(
                state.decisions[p.members[0]].source == "rule"
                or (p.key in catalog.paid and state.decisions[p.members[0]].source in ("S0", "invalid"))
                for p in points
            )
            if all_same_tier_s0:
                ok = eff_avail + 1e-12 >= imm
                return FeasibilityResult(
                    ok, "" if ok else "insufficient balance", imm, imm, 0.0, imm, ()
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
    """Conditional empty-group (Y=0) and non-empty-group (Y=1) fallback statistics for S1/S2.

    Every rate is strictly conditioned on its own non-zero denominator:
    - `empty_open_rate`: P(not closed | empty), equal to `empty_single_rate + empty_expand_rate`.
    - `empty_single_rate`: P(single-member verify | empty) for S2 (0.0 for S1).
    - `nonempty_close_rate`: P(false closed | nonempty) (tracked for utility loss, never credited as cost saving).
    - `nonempty_single_rate`: P(single-witness verify | nonempty) for S2 (0.0 for S1).
    """

    empty_open_rate: float
    nonempty_close_rate: float
    nonempty_single_rate: float = 0.0
    empty_single_rate: float = 0.0

    def __post_init__(self):
        vals = (
            self.empty_open_rate,
            self.nonempty_close_rate,
            self.nonempty_single_rate,
            self.empty_single_rate,
        )
        if any(not isfinite(v) or not (0.0 <= v <= 1.0) for v in vals):
            raise ValueError("group risk rates must lie in [0, 1]")
        if self.empty_single_rate > self.empty_open_rate + 1e-9:
            raise ValueError("empty_single_rate cannot exceed empty_open_rate")
        if self.nonempty_close_rate + self.nonempty_single_rate > 1.0 + 1e-9:
            raise ValueError("nonempty_close_rate + nonempty_single_rate cannot exceed 1")

    @property
    def single_witness_rate(self) -> float:
        return self.nonempty_single_rate


# Label-free conservative cold-start priors (default in `system/` — zero evaluation-task fit).
COLD_START_GROUP_RISK_STATS: dict[tuple[str, str], GroupRiskStats] = {
    ("S1", "tdec_0p8b"): GroupRiskStats(0.35, 0.15, 0.0, 0.0),
    ("S1", "tdec_2b"): GroupRiskStats(0.35, 0.15, 0.0, 0.0),
    ("S1", "tdec_4b"): GroupRiskStats(0.35, 0.15, 0.0, 0.0),
    ("S1", "tdec_9b"): GroupRiskStats(0.35, 0.15, 0.0, 0.0),
    ("S2", "tdec_0p8b"): GroupRiskStats(0.55, 0.05, 0.20, 0.03),
    ("S2", "tdec_2b"): GroupRiskStats(0.55, 0.05, 0.20, 0.03),
    ("S2", "tdec_4b"): GroupRiskStats(0.55, 0.05, 0.20, 0.03),
    ("S2", "tdec_9b"): GroupRiskStats(0.55, 0.05, 0.20, 0.03),
}

# Historical pooled development statistics from Main1/Main2 160 audited cells (valid-denominator
# equal-weighted means across non-zero empty / non-empty slices; contains development test-slice
# summaries and is retained strictly for explicitly disclosed `main1_pooled` comparisons, never default).
MAIN1_POOLED_GROUP_RISK_STATS: dict[tuple[str, str], GroupRiskStats] = {
    ("S1", "tdec_0p8b"): GroupRiskStats(0.448464, 0.217380, 0.0, 0.0),
    ("S1", "tdec_2b"): GroupRiskStats(0.401333, 0.237718, 0.0, 0.0),
    ("S1", "tdec_4b"): GroupRiskStats(0.351597, 0.170849, 0.0, 0.0),
    ("S1", "tdec_9b"): GroupRiskStats(0.342427, 0.163617, 0.0, 0.0),
    ("S2", "tdec_0p8b"): GroupRiskStats(0.734693, 0.026461, 0.028729, 0.005925),
    ("S2", "tdec_2b"): GroupRiskStats(0.717514, 0.030099, 0.069159, 0.017468),
    ("S2", "tdec_4b"): GroupRiskStats(0.492566, 0.052065, 0.304424, 0.050336),
    ("S2", "tdec_9b"): GroupRiskStats(0.451442, 0.060886, 0.345875, 0.042751),
}

DEFAULT_GROUP_RISK_STATS = COLD_START_GROUP_RISK_STATS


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
        data = dict(val)
        if "single_witness_rate" in data and "nonempty_single_rate" not in data:
            data["nonempty_single_rate"] = data.pop("single_witness_rate")
        return GroupRiskStats(**data)
    if isinstance(val, (tuple, list)) and 2 <= len(val) <= 4:
        return GroupRiskStats(*map(float, val))
    raise TypeError(f"expected GroupRiskStats, mapping, or tuple, got {type(val)!r}")


@dataclass(frozen=True)
class DensityAwareGroupCost:
    """Bucket-density-aware S1/S2 incremental cost predictor (§3.3).

    Defaults to label-free `COLD_START_GROUP_RISK_STATS`; experiments can supply `cal`-only /
    leave-one-task-out conditional `GroupRiskStats` via `risk_stats`, and online execution
    dynamically blends the prior with realized group fallback fractions in each bucket.
    """

    risk_stats: Mapping = field(default_factory=lambda: dict(COLD_START_GROUP_RISK_STATS))
    default_prevalence: float = 0.20
    prior_items: float = 2.0
    prior_groups: float = 4.0

    def __post_init__(self):
        if not (0.0 < self.default_prevalence < 1.0):
            raise ValueError("default_prevalence must lie in (0, 1)")
        if self.prior_items <= 0.0 or self.prior_groups < 0.0:
            raise ValueError("invalid shrinkage strengths")
        merged = dict(COLD_START_GROUP_RISK_STATS)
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
            return GroupRiskStats(0.35, 0.15, 0.0, 0.0)
        return GroupRiskStats(0.55, 0.05, 0.20, 0.03)

    def _wave_index(self, state) -> dict:
        post_raw = state.memory.get("partition_posteriors")
        epoch = getattr(state, "_epoch", 0)
        parts_id = id(state.partitions)
        fb_len = len(state.fallbacks)
        sel_id = id(state.memory.get("partition_selection"))
        cached = getattr(state, "_voi_cache", None)
        if cached is not None:
            c_self, c_epoch, c_parts, c_fb, c_sel, c_post, c_idx = cached
            if (
                c_self == id(self)
                and c_epoch == epoch
                and c_parts == parts_id
                and c_fb == fb_len
                and c_sel == sel_id
                and (c_post is post_raw or c_post == post_raw)
            ):
                return c_idx
        cid_map: dict[str, tuple[str, tuple[str, ...]]] = {}
        part_sets: dict[str, frozenset[str]] = {}
        for b_name, ids in state.partitions.items():
            tup = tuple(ids)
            part_sets[b_name] = frozenset(tup)
            entry = (b_name, tup)
            for x in tup:
                cid_map[x] = entry
        idx = {
            "cid_map": cid_map,
            "part_sets": part_sets,
            "prevalence": {},
            "group_obs": {},
        }
        post_snap = dict(post_raw) if post_raw else None
        state._voi_cache = (id(self), epoch, parts_id, fb_len, sel_id, post_snap, idx)
        return idx

    def _bucket_for_member(self, cid: str, state) -> tuple[str, tuple[str, ...]]:
        idx = self._wave_index(state)
        hit = idx["cid_map"].get(cid)
        if hit is not None:
            return hit
        return "all", tuple(state.candidates.keys())

    def bucket_prevalence(self, b_name: str, part_ids: tuple[str, ...], state) -> float:
        idx = self._wave_index(state)
        prev_cache = idx["prevalence"]
        if b_name in prev_cache:
            return prev_cache[b_name]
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
                res = max(1e-6, min(1.0 - 1e-6, base_p))
                prev_cache[b_name] = res
                return res
            p_est = (self.prior_items * base_p + fsum(extra_paid)) / (
                self.prior_items + len(extra_paid)
            )
            res = max(1e-6, min(1.0 - 1e-6, p_est))
            prev_cache[b_name] = res
            return res

        if not paid_in_b:
            res = max(1e-6, min(1.0 - 1e-6, base_p))
            prev_cache[b_name] = res
            return res
        p_est = (self.prior_items * base_p + fsum(paid_in_b)) / (self.prior_items + len(paid_in_b))
        res = max(1e-6, min(1.0 - 1e-6, p_est))
        prev_cache[b_name] = res
        return res

    def fallback_rate_for(self, action: ActionSpec, state, catalog) -> float:
        m = len(action.members)
        if m <= 1:
            return 1.0
        idx = self._wave_index(state)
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
            empty_expand = max(0.0, st.empty_open_rate - st.empty_single_rate)
            empty_frac = st.empty_single_rate * (1.0 / m) + empty_expand
            nonempty_frac = st.nonempty_single_rate * (1.0 / m) + (1.0 - st.nonempty_single_rate)
            f_prior = q_empty * empty_frac + q_nonempty * nonempty_frac

        g_key = (b_name, action.tier, action.kind, action.k, len(catalog.paid))
        obs_cache = idx["group_obs"]
        if g_key not in obs_cache:
            part_set = idx["part_sets"].get(b_name) or frozenset(part_ids)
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
                        catalog.price(catalog.actions[fk])
                        for fk in fb_keys
                        if fk in catalog.actions
                    )
                    base_cost += fsum(
                        catalog.price(catalog.point[g.tier, x])
                        for x in g.members
                        if state.decisions[x].source != "rule"
                    )
                obs_cache[g_key] = (
                    (float(len(paid_same)), min(1.0, max(0.0, fb_cost / base_cost)))
                    if base_cost > 1e-12
                    else None
                )
            else:
                obs_cache[g_key] = None
        obs_stat = obs_cache[g_key]
        if obs_stat is not None:
            n_g, f_obs = obs_stat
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
