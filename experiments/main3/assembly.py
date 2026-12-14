"""Arm assembly, controlled valuers/policies, group coverage funnel, and metric extraction.

Every arm is built strictly from `experiments/main3/development.yaml` and `system/` primitives.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from math import fsum
from typing import Any

from eval.metrics import utility as eval_utility
from system.contracts import Proposal, QueryContract, RunOutcome
from system.layer1.partitions import (
    QuantilePartition,
    ResidualFrozenGroups,
    SinglePartition,
)
from system.layer2.structures import UtilityBoundaryConvolution
from system.layer3.baselines import BandCascade, ProbeSelectFreeze, QuotaScan
from system.layer3.calibration import FrozenPlatt, RawProbability
from system.layer3.gates import ExistenceGate, SelectiveVerifyGate
from system.layer3.online import (
    CrossPartitionPolicy,
    IPWPlattEstimator,
    OnlineCalibrationPolicy,
    OnlinePartitionSelector,
)
from system.layer3.policies import GlobalWaveJoint, Option, StaticS0
from system.layer3.valuation import (
    FirstTouchVOI,
    PairedEscalationVOI,
    _replacement_gain,
)
from system.layer3.voi import DensityAwareGroupCost
from system.runner import registry

from .priors import CalLotoPriors, TaskMeta, group_risk_stats_for_mode

# ---------------------------------------------------------------------------
# Controlled Step Valuers & Specialized Baseline Wrappers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlobalRiskValuer:
    """UniBays-style global pointwise uncertainty min(A*p, F*(1-p)) ignoring LIMIT mu and noise."""

    fallback_valuer: object

    def estimate_option(self, action, option, state, catalog, contract):
        if action.kind == "S0":
            cid = action.members[0]
            d = state.decisions[cid]
            if d.source == "S0" and d.probability is not None and len(d.dependencies) == 1:
                cost = catalog.estimate(action)
                if contract.limit == 0:
                    return 0.0, cost
                p = float(d.probability)
                r_tp, l_fp, l_fn = contract.weights
                a_pos = float(r_tp + l_fn)
                f_neg = float(l_fp)
                return min(a_pos * p, f_neg * (1.0 - p)), cost
        if hasattr(self.fallback_valuer, "estimate_option"):
            return self.fallback_valuer.estimate_option(action, option, state, catalog, contract)
        return self.fallback_valuer.estimate_step(action, state, catalog, contract)

    def estimate_step(self, action, state, catalog, contract):
        return self.estimate_option(action, None, state, catalog, contract)


@dataclass(frozen=True)
class PerfectVOIKValuer:
    """LIMIT-K replacement-aware perfect-information VOI r_K(p; mu_{-i}) without correlated noise."""

    fallback_valuer: object

    def estimate_option(self, action, option, state, catalog, contract):
        if action.kind == "S0":
            cid = action.members[0]
            d = state.decisions[cid]
            if d.source == "S0" and d.probability is not None and len(d.dependencies) == 1:
                cost = catalog.estimate(action)
                if contract.limit == 0:
                    return 0.0, cost
                p = float(d.probability)
                mu = _replacement_gain(cid, state, contract)
                r_tp, l_fp, l_fn = contract.weights
                a_pos = float(r_tp + l_fn)
                f_neg = float(l_fp)
                gain = min(p * max(0.0, a_pos - mu), (1.0 - p) * (f_neg + mu))
                return max(0.0, gain), cost
        if hasattr(self.fallback_valuer, "estimate_option"):
            return self.fallback_valuer.estimate_option(action, option, state, catalog, contract)
        return self.fallback_valuer.estimate_step(action, state, catalog, contract)

    def estimate_step(self, action, state, catalog, contract):
        return self.estimate_option(action, None, state, catalog, contract)


@dataclass(frozen=True)
class NoReviewQuotaWrapper:
    """Stop immediately once confirmed qualifying items reach LIMIT K (3.2b no_review arm)."""

    inner: object

    def prepare(self, state, catalog, contract):
        if hasattr(self.inner, "prepare"):
            self.inner.prepare(state, catalog, contract)

    def after_wave(self, state, catalog, contract):
        if hasattr(self.inner, "after_wave"):
            self.inner.after_wave(state, catalog, contract)

    def propose_wave(self, state, catalog, contract) -> Proposal:
        if contract.limit is not None and len(state.returned) >= contract.limit:
            return Proposal(reason="quota met")
        return self.inner.propose_wave(state, catalog, contract)


@dataclass(frozen=True)
class UniBaysTwoStagePolicy:
    """Two-stage pointwise cascade: full Stage-1 S0 pass on low tier, then Stage-2 global risk upgrades."""

    stage1_tier: str = "tdec_0p8b"
    target_tiers: tuple[str, ...] = ("tdec_4b", "tdec_9b")
    max_actions_per_wave: int = 32

    def propose_wave(self, state, catalog, contract) -> Proposal:
        # Stage 1: complete full low-tier S0 scan first.
        s1_prop = StaticS0(self.stage1_tier).propose_wave(state, catalog, contract)
        if s1_prop.actions:
            return s1_prop
        if s1_prop.reason == "budget exhausted":
            return s1_prop

        # Stage 2: allocate remaining budget to highest global-risk-per-cost upgrades.
        r_tp, l_fp, l_fn = contract.weights
        a_pos = float(r_tp + l_fn)
        f_neg = float(l_fp)
        avail = state.available
        ranked: list[tuple[float, float, str, object]] = []
        target_ranks = {t: idx for idx, t in enumerate(self.target_tiers)}
        for cid, d in state.decisions.items():
            if d.source != "S0" or d.probability is None or not d.dependencies:
                continue
            cur_tier = catalog.actions[d.dependencies[0]].tier
            cur_rank = target_ranks.get(cur_tier, -1)
            p = float(d.probability)
            risk = min(a_pos * p, f_neg * (1.0 - p))
            if risk <= 1e-15:
                continue
            for tgt in self.target_tiers:
                if target_ranks[tgt] <= cur_rank:
                    continue
                act = catalog.point.get((tgt, cid))
                if act is None or act.key in state.requested or act.key in catalog.paid:
                    continue
                c_est = catalog.estimate(act)
                if c_est <= avail + 1e-12:
                    ranked.append((risk / max(c_est, 1e-12), risk, cid, act))
        if not ranked:
            return Proposal(reason="complete")
        ranked.sort(key=lambda item: (-item[0], -item[1], item[2]))
        chosen = []
        touched: set[str] = set()
        rem = avail
        cap = min(self.max_actions_per_wave, contract.wave_size)
        for _score, _risk, cid, act in ranked:
            if len(chosen) >= cap:
                break
            if cid in touched:
                continue
            c_est = catalog.estimate(act)
            if c_est <= rem + 1e-12:
                chosen.append(act)
                touched.add(cid)
                rem -= c_est
        if not chosen:
            return Proposal(reason="budget exhausted")
        return Proposal(tuple(chosen), "unibays stage2 review")


@dataclass(frozen=True)
class TierFirstJointPolicy:
    """Decoupled ablation: pick one S0 tier after partitioning, then optimize structures within that tier."""

    options: tuple[Option, ...]
    valuer: object
    predictor: object
    forecaster: object | None = None
    max_actions_per_wave: int = 32
    enable_s4_seed: bool = False

    def propose_wave(self, state, catalog, contract) -> Proposal:
        fixed = state.memory.get("_tier_first_selected")
        if fixed is None:
            s0_opts = [o for o in self.options if o.structure == "S0"]
            # Score each S0 tier by mean discovery value per cost across active buckets.
            best_tier = s0_opts[0].tier
            best_score = -float("inf")
            for opt in s0_opts:
                ratios: list[float] = []
                for ids in state.partitions.values():
                    sample_cid = next(
                        (
                            cid
                            for cid in ids
                            if state.decisions[cid].source == "prior"
                            and (opt.tier, cid) in catalog.point
                        ),
                        None,
                    )
                    if sample_cid is None:
                        continue
                    act = catalog.point[opt.tier, sample_cid]
                    if hasattr(self.valuer, "estimate_option"):
                        est = self.valuer.estimate_option(act, opt, state, catalog, contract)
                    else:
                        est = self.valuer.estimate_step(act, state, catalog, contract)
                    if est is not None and est[1] > 0:
                        ratios.append(est[0] / est[1])
                score = fsum(ratios) / len(ratios) if ratios else -1.0
                if score > best_score + 1e-15:
                    best_score = score
                    best_tier = opt.tier
            fixed = best_tier
            state.memory["_tier_first_selected"] = fixed
        tier_opts = tuple(o for o in self.options if o.tier == fixed)
        seed_tier = fixed if self.enable_s4_seed else None
        gwj = GlobalWaveJoint(
            options=tier_opts,
            valuer=self.valuer,
            predictor=self.predictor,
            upgrade_order=(),
            enforce_upgrade_break_even=False,
            max_actions_per_wave=self.max_actions_per_wave,
            score_seed_tier=seed_tier,
        )
        return gwj.propose_wave(state, catalog, contract)


# ---------------------------------------------------------------------------
# Shared Helpers & Arm Builders
# ---------------------------------------------------------------------------


def sample_size_m0(n_candidates: int, cfg: dict[str, Any]) -> int:
    fa = cfg["feature_access"]
    raw = int(float(fa["sample_fraction"]) * n_candidates)
    return min(int(fa["max_sample_size"]), max(int(fa["min_sample_size"]), raw))


def build_candidate_partitioners(
    cfg: dict[str, Any],
) -> tuple[tuple[str, object, tuple[str, ...]], ...]:
    return tuple(
        (str(name), registry.build(spec), tuple(str(f) for f in req_feats))
        for name, spec, req_feats in cfg["feature_access"]["candidate_partitioners"]
    )


def default_runtime_kwargs(
    cfg: dict[str, Any], task_id: str, *, include_s4_admission: bool = False
) -> dict[str, Any]:
    gr = cfg["group_routing"]
    s2_lo, s2_hi = (float(x) for x in gr["s2_gate_thresholds"])
    kw: dict[str, Any] = {
        "assembler": ResidualFrozenGroups(min_fresh=int(gr["min_fresh"])),
        "s1_gate": ExistenceGate(float(gr["s1_gate_threshold"])),
        "s2_gate": SelectiveVerifyGate(s2_lo, s2_hi),
        "combiner": UtilityBoundaryConvolution(width=float(gr["s4_combiner"]["width"])),
        "reservation_mode": str(cfg["runtime_defaults"]["reservation_mode"]),
        "verification_order": str(cfg["runtime_defaults"]["verification_order"]),
    }
    if include_s4_admission:
        adm = gr.get("task_admissions", {}).get(task_id)
        if adm:
            kw["admissions"] = dict(adm)
    return kw


@dataclass(frozen=True)
class FullFeatureInfoControlSelector:
    """Offline complete-feature-information control ONLY for 3.1 (`full_feature_info_control`).

    Sees the full-table partition structure of paid features (e.g. `bge_q4`) without paying the
    sample fee, estimates bucket densities strictly from the same finite Wave-1 `S0` probe sample,
    and irrevocably charges the full `c_full` feature fee via `_commit_paid_feature` only if selected.
    """

    inner: object
    probe_tier: str
    sample_size: int
    candidates: tuple
    full_feature_values: dict[str, dict[str, float]]
    min_net_gain: float = 0.05
    default_prior: float = 0.25
    prior_strength: float = 2.0
    seed: int = 20261213

    def prepare(self, state, catalog, contract):
        self._init_plan(state, catalog)
        if hasattr(self.inner, "prepare"):
            self.inner.prepare(state, catalog, contract)

    def after_wave(self, state, catalog, contract):
        if hasattr(self.inner, "after_wave"):
            self.inner.after_wave(state, catalog, contract)

    def _init_plan(self, state, catalog) -> dict:
        key = ("ffi_part_select", id(self))
        if key in state.memory:
            return state.memory[key]
        from system.layer3.online import _rank_bytes

        pool = [
            cid
            for cid, d in state.decisions.items()
            if d.source != "rule" and (self.probe_tier, cid) in catalog.point
        ]
        ranked = sorted(pool, key=lambda cid: _rank_bytes("part_select_probe", self.seed, cid))
        info = {
            "sample_ids": tuple(ranked[: min(self.sample_size, len(ranked))]),
            "selected": False,
        }
        state.memory[key] = info
        return info

    def _select(self, info: dict, state, catalog, contract) -> None:
        from system.layer3.online import PartitionSelectionRecord, _clip_prob

        info["selected"] = True
        tier = self.probe_tier
        paid_probs = {
            cid: float(state.decisions[cid].probability)
            for cid in info["sample_ids"]
            if state.decisions[cid].source in ("S0", "S4", "rule")
            and state.decisions[cid].probability is not None
        }
        n_obs = len(paid_probs)
        p_bar = _clip_prob(
            (self.prior_strength * self.default_prior + fsum(paid_probs.values()))
            / (self.prior_strength + n_obs),
            1e-6,
        )
        rem_all = [
            cid
            for cid, d in state.decisions.items()
            if d.source == "prior" and (tier, cid) in catalog.point
        ]
        c0_map = {cid: catalog.estimate(catalog.point[tier, cid]) for cid in rem_all}
        min_act_cost = min(c0_map.values(), default=0.0)
        rem_budget = max(0.0, float(state.available))
        rem_quota = (
            None
            if contract.limit is None
            else max(
                0,
                int(contract.limit)
                - sum(
                    1
                    for d in state.decisions.values()
                    if d.eligible
                    and d.probability is not None
                    and d.source not in ("prior",)
                    and not d.source.startswith(("S1", "S2"))
                    and contract.gain(d.probability) >= -1e-15
                ),
            )
        )
        r_tp, _l_fp, l_fn = contract.weights
        a_pos = float(r_tp + l_fn)
        items_list = list(state.candidates.values())

        # Merge visible features with offline full-table feature columns for candidate evaluation.
        full_fmap = {}
        for c in items_list:
            fm = dict(c.features)
            for feat, fdict in self.full_feature_values.items():
                if c.candidate_id in fdict:
                    fm[feat] = fdict[c.candidate_id]
            full_fmap[c.candidate_id] = fm

        evaluated = []
        for name, part_obj, req_feats in self.candidates:
            rem_fee = fsum(catalog.feature_fee(feat) for feat in dict.fromkeys(req_feats))
            if rem_fee > 0.0 and (not rem_all or rem_fee + min_act_cost > state.available + 1e-12):
                continue
            try:
                raw_parts = part_obj.partition(items_list, full_fmap, catalog)
            except (KeyError, ValueError):
                continue
            parts = {str(b): tuple(ids) for b, ids in raw_parts.items() if ids}
            if not parts:
                continue
            post_b: dict[str, float] = {}
            bucket_rows = []
            for b_name, b_ids in parts.items():
                j_b = [paid_probs[cid] for cid in b_ids if cid in paid_probs]
                p_b = _clip_prob(
                    (self.prior_strength * p_bar + fsum(j_b)) / (self.prior_strength + len(j_b)),
                    1e-6,
                )
                post_b[b_name] = p_b
                rem_b = [cid for cid in b_ids if cid in c0_map]
                if not rem_b:
                    continue
                unit_c = fsum(c0_map[cid] for cid in rem_b) / len(rem_b)
                unit_u = p_b * a_pos
                bucket_rows.append(
                    (unit_u / max(unit_c, 1e-12), float(len(rem_b)), p_b, unit_c, unit_u)
                )

            avail_exec = max(0.0, rem_budget - rem_fee)
            used_c = 0.0
            exp_u = 0.0
            q_left = float(rem_quota) if rem_quota is not None else float("inf")
            for _ratio, n_b, p_b, u_c, u_u in sorted(bucket_rows, key=lambda r: -r[0]):
                if avail_exec <= 1e-12 or q_left <= 1e-12:
                    break
                n_take = min(n_b, avail_exec / max(u_c, 1e-12))
                if rem_quota is not None and p_b > 1e-12:
                    n_take = min(n_take, q_left / p_b)
                if n_take <= 0.0:
                    continue
                used_c += n_take * u_c
                exp_u += n_take * u_u
                avail_exec -= n_take * u_c
                if rem_quota is not None:
                    q_left -= n_take * p_b
            evaluated.append(
                (name, parts, post_b, tuple(req_feats), rem_fee, used_c + rem_fee, exp_u)
            )

        single_e = next((e for e in evaluated if e[0] == "single"), evaluated[0])
        base_tot = single_e[5]
        base_u = single_e[6]
        base_rate = base_u / max(base_tot, 1e-12) if base_u > 1e-12 else 0.0

        def _score(e):
            u_gain = e[6] - base_u
            c_save = base_tot - e[5]
            return (u_gain / base_rate + c_save) if base_rate > 1e-12 else c_save

        chosen = single_e
        best_s = 0.0
        for e in evaluated:
            s = _score(e)
            if e[0] != "single" and s >= self.min_net_gain - 1e-12 and s > best_s + 1e-12:
                best_s = s
                chosen = e

        name, parts, post_b, req_feats, rem_fee, _tot_c, chosen_u = chosen
        commit_fn = state.memory.get("_commit_paid_feature")
        charged = 0.0
        if rem_fee > 0.0:
            for feat in dict.fromkeys(req_feats):
                if catalog.feature_fee(feat) > 0.0:
                    charged += float(commit_fn(feat))
        state.partitions = parts
        state.memory["partition_posteriors"] = dict(post_b)
        state.memory["partition_selection"] = PartitionSelectionRecord(
            probe_tier=tier,
            sample_ids=info["sample_ids"],
            observed_count=n_obs,
            global_posterior_rate=p_bar,
            chosen_name=name,
            feature_fee=charged,
            expected_baseline_cost=base_tot,
            expected_chosen_exec_cost=max(0.0, chosen[5] - rem_fee),
            expected_net_saving=best_s,
            candidates_evaluated=tuple((e[0], e[5], e[4], _score(e)) for e in evaluated),
            bucket_posteriors=tuple(
                (b_name, len(parts[b_name]), post_b[b_name]) for b_name in sorted(post_b)
            ),
            selection_objective="budgeted_utility",
            feature_access="full_feature_info",
            sample_feature_fee=0.0,
            expected_baseline_utility=base_u,
            expected_chosen_utility=chosen_u,
        )

    def propose_wave(self, state, catalog, contract) -> Proposal:
        info = self._init_plan(state, catalog)
        if not info["selected"]:
            if contract.limit is not None and len(state.returned) >= contract.limit:
                return Proposal(reason="quota met")
            todo = [
                catalog.point[self.probe_tier, cid]
                for cid in info["sample_ids"]
                if state.decisions[cid].source == "prior"
                and catalog.point[self.probe_tier, cid].key not in state.requested
                and catalog.estimate(catalog.point[self.probe_tier, cid]) <= state.available + 1e-12
            ]
            if todo:
                return Proposal(tuple(todo[: contract.wave_size]), "partition probe (ffi)")
            self._select(info, state, catalog, contract)
        return self.inner.propose_wave(state, catalog, contract)


def build_arm_31(
    arm_name: str,
    meta: TaskMeta,
    cfg: dict[str, Any],
    *,
    limit: int | None,
    seed: int,
    bundle=None,
) -> tuple[object, dict[str, Any]]:
    fa = cfg["feature_access"]
    part_specs = build_candidate_partitioners(cfg)
    m0 = sample_size_m0(meta.n_total, cfg)
    kw = default_runtime_kwargs(cfg, meta.task_id, include_s4_admission=False)

    if arm_name == "unpartitioned_random":
        pol = CrossPartitionPolicy(
            tier="tdec_0p8b",
            mode="independent",
            stop_when_quota_met=True,
            seed=seed,
        )
        kw["partitioner"] = SinglePartition()
        return pol, kw

    if arm_name == "static_bm25_desc":
        pol = QuotaScan(
            tier="tdec_0p8b",
            order="proxy",
            feature="bm25",
            stopping="heuristic" if limit is not None else "full",
            threshold=0.0,
            seed=seed,
        )
        kw["partitioner"] = SinglePartition()
        return pol, kw

    if arm_name == "always_bge_upfront":
        pol = CrossPartitionPolicy(
            tier="tdec_0p8b",
            mode=str(fa["propagation_mode"]),
            ucb_weight=float(fa["ucb_weight"]),
            stop_when_quota_met=True,
            seed=seed,
        )
        kw["partitioner"] = QuantilePartition(feature="bge_m3_cos", bins=4)
        return pol, kw

    if arm_name in ("online_cost_driven", "online_utility_driven"):
        inner = CrossPartitionPolicy(
            tier="tdec_0p8b",
            mode=str(fa["propagation_mode"]),
            ucb_weight=float(fa["ucb_weight"]),
            stop_when_quota_met=True,
            seed=seed,
        )
        sel_obj = "cost_saving" if arm_name == "online_cost_driven" else "budgeted_utility"
        pol = OnlinePartitionSelector(
            inner=inner,
            probe_tier=str(fa["probe_tier"]),
            sample_size=m0,
            candidates=part_specs,
            selection_objective=sel_obj,
            feature_access="sample_then_full",
            max_sample_feature_fraction=float(
                fa["modes"]["sample_then_full"]["max_sample_feature_fraction"]
            ),
            min_net_gain=float(fa["min_net_gain_cs"]),
            allow_group_pruning=False,
            seed=seed,
        )
        kw["partitioner"] = SinglePartition()
        return pol, kw

    if arm_name == "full_feature_info_control":
        inner = CrossPartitionPolicy(
            tier="tdec_0p8b",
            mode=str(fa["propagation_mode"]),
            ucb_weight=float(fa["ucb_weight"]),
            stop_when_quota_met=True,
            seed=seed,
        )
        full_vals: dict[str, dict[str, float]] = {}
        if bundle is not None:
            for c in bundle.candidates:
                fmap = dict(c.features)
                if "bge_m3_cos" in fmap:
                    full_vals.setdefault("bge_m3_cos", {})[c.candidate_id] = float(
                        fmap["bge_m3_cos"]
                    )
        pol = FullFeatureInfoControlSelector(
            inner=inner,
            probe_tier=str(fa["probe_tier"]),
            sample_size=m0,
            candidates=part_specs,
            full_feature_values=full_vals,
            min_net_gain=float(fa["min_net_gain_cs"]),
            seed=seed,
        )
        kw["partitioner"] = SinglePartition()
        return pol, kw

    raise ValueError(f"unknown 3.1 arm {arm_name!r}")


def build_arm_32b(
    arm_name: str,
    meta: TaskMeta,
    priors: CalLotoPriors,
    obj_name: str,
    cfg: dict[str, Any],
    *,
    seed: int,
) -> tuple[object, dict[str, Any]]:
    fa = cfg["feature_access"]
    ft_cfg = cfg["first_touch"]
    part_specs = build_candidate_partitioners(cfg)
    m0 = sample_size_m0(meta.n_total, cfg)
    kw = default_runtime_kwargs(cfg, meta.task_id, include_s4_admission=False)
    kw["partitioner"] = SinglePartition()

    cost_pred = DensityAwareGroupCost(
        risk_stats=group_risk_stats_for_mode("cal_loto", priors),
        default_prevalence=float(ft_cfg["default_prior"]),
        prior_items=float(ft_cfg["prior_items"]),
        prior_groups=float(cfg["group_routing"]["prior_groups"]),
    )
    ft_valuer = FirstTouchVOI(
        signal_rates=priors.signal_rates_by_obj[obj_name],
        cost_predictor=cost_pred,
        default_prior=float(ft_cfg["default_prior"]),
        prior_items=float(ft_cfg["prior_items"]),
        s4_fallback_rate=float(ft_cfg["s4_fallback_rate"]),
        uncompleted_s4_amortization=float(ft_cfg["uncompleted_s4_amortization"]),
    )
    all_s0_opts = tuple(Option(t, "S0") for t in cfg["dm_tiers"])
    tier_order = tuple(cfg["escalation"]["ordered_tiers"])
    max_w = int(cfg["escalation"]["max_actions_per_wave"])

    if arm_name == "no_review":
        gwj = GlobalWaveJoint(
            options=(Option("tdec_0p8b", "S0"),),
            valuer=ft_valuer,
            predictor=cost_pred,
            upgrade_order=(),
            enforce_upgrade_break_even=False,
            max_actions_per_wave=max_w,
        )
        sel = OnlinePartitionSelector(
            inner=gwj,
            probe_tier=str(fa["probe_tier"]),
            sample_size=m0,
            candidates=part_specs,
            selection_objective="budgeted_utility",
            feature_access="sample_then_full",
            max_sample_feature_fraction=float(
                fa["modes"]["sample_then_full"]["max_sample_feature_fraction"]
            ),
            min_net_gain=float(fa["min_net_gain_cs"]),
            allow_group_pruning=False,
            seed=seed,
        )
        return NoReviewQuotaWrapper(sel), kw

    if arm_name == "global_risk":
        valuer = GlobalRiskValuer(fallback_valuer=ft_valuer)
        guard = False
    elif arm_name == "perfect_voi_k":
        valuer = PerfectVOIKValuer(fallback_valuer=ft_valuer)
        guard = False
    elif arm_name == "paired_voi_no_guard":
        valuer = PairedEscalationVOI(profiles=priors.escalation_profiles, fallback_valuer=ft_valuer)
        guard = False
    elif arm_name == "paired_voi_guarded":
        valuer = PairedEscalationVOI(profiles=priors.escalation_profiles, fallback_valuer=ft_valuer)
        guard = True
    else:
        raise ValueError(f"unknown 3.2b arm {arm_name!r}")

    gwj = GlobalWaveJoint(
        options=all_s0_opts,
        valuer=valuer,
        predictor=cost_pred,
        upgrade_order=tier_order,
        enforce_upgrade_break_even=guard,
        max_actions_per_wave=max_w,
    )
    pol = OnlinePartitionSelector(
        inner=gwj,
        probe_tier=str(fa["probe_tier"]),
        sample_size=m0,
        candidates=part_specs,
        selection_objective="budgeted_utility",
        feature_access="sample_then_full",
        max_sample_feature_fraction=float(
            fa["modes"]["sample_then_full"]["max_sample_feature_fraction"]
        ),
        min_net_gain=float(fa["min_net_gain_cs"]),
        allow_group_pruning=False,
        seed=seed,
    )
    return pol, kw


def _options_for_structures(
    tiers: tuple[str, ...],
    structures: tuple[str, ...],
    meta: TaskMeta,
    cfg: dict[str, Any],
) -> tuple[Option, ...]:
    opts: list[Option] = []
    group_sizes = tuple(int(k) for k in cfg["group_routing"]["group_sizes"])
    avail = set(meta.available_structures)
    s4_admitted = meta.task_id in cfg["group_routing"].get("task_admissions", {})
    for t in tiers:
        if "S0" in structures:
            opts.append(Option(t, "S0"))
        for st in ("S1", "S2"):
            if st in structures and st in avail:
                for k in group_sizes:
                    opts.append(Option(t, st, k))
        if "S4" in structures and "S4" in avail and s4_admitted:
            opts.append(Option(t, "S4"))
    return tuple(opts)


def build_arm_33(
    arm_name: str,
    meta: TaskMeta,
    priors: CalLotoPriors,
    obj_name: str,
    cfg: dict[str, Any],
    *,
    seed: int,
    prior_mode: str = "cal_loto",
    active_tiers: tuple[str, ...] | None = None,
    max_actions_per_wave_override: int | None = None,
) -> tuple[object, dict[str, Any]]:
    fa = cfg["feature_access"]
    ft_cfg = cfg["first_touch"]
    part_specs = build_candidate_partitioners(cfg)
    m0 = sample_size_m0(meta.n_total, cfg)
    s4_admitted = meta.task_id in cfg["group_routing"].get("task_admissions", {})
    use_tiers = tuple(active_tiers) if active_tiers is not None else tuple(cfg["dm_tiers"])
    max_w = (
        int(max_actions_per_wave_override)
        if max_actions_per_wave_override is not None
        else int(cfg["escalation"]["max_actions_per_wave"])
    )

    if arm_name.startswith("static_s0_"):
        tier = str(cfg["arms"][arm_name]["tier"])
        kw = default_runtime_kwargs(cfg, meta.task_id, include_s4_admission=False)
        kw["partitioner"] = SinglePartition()
        return StaticS0(tier), kw

    if arm_name == "unibays_two_stage":
        tgts = tuple(t for t in cfg["arms"][arm_name]["stage2"]["target_tiers"] if t in use_tiers)
        kw = default_runtime_kwargs(cfg, meta.task_id, include_s4_admission=False)
        kw["partitioner"] = SinglePartition()
        return UniBaysTwoStagePolicy("tdec_0p8b", tgts, max_actions_per_wave=max_w), kw

    if arm_name == "interleaved_band_cascade":
        lo, hi = priors.band_cascade_by_obj[obj_name]
        ac = cfg["arms"][arm_name]
        kw = default_runtime_kwargs(cfg, meta.task_id, include_s4_admission=False)
        kw["partitioner"] = SinglePartition()
        return (
            BandCascade(
                tier=str(ac["tier"]),
                low=float(lo),
                high=float(hi),
                upgrade=str(ac["upgrade"]),
                enforce_cost_break_even=bool(ac["enforce_cost_break_even"]),
                order_by_risk_per_cost=True,
            ),
            kw,
        )

    if arm_name == "probe_select_freeze":
        ac = cfg["arms"][arm_name]
        raw_opts = ac["multi_structure_options"]
        opts = tuple(
            Option(str(t), str(st), int(k))
            for t, st, k in raw_opts
            if str(t) in use_tiers and (str(st) == "S0" or str(st) in meta.available_structures)
        )
        kw = default_runtime_kwargs(cfg, meta.task_id, include_s4_admission=s4_admitted)
        kw["partitioner"] = SinglePartition()
        return (
            ProbeSelectFreeze(
                options=opts,
                forecaster=priors.empirical_forecast,
                probe_tier=str(ac["probe_tier"]),
                sample_size=m0,
                seed=seed,
            ),
            kw,
        )

    # Same-framework joint optimization arms
    arm_cfg = cfg["arms"][arm_name]
    arm_tiers = tuple(t for t in arm_cfg["tiers"] if t in use_tiers)
    arm_structs = tuple(arm_cfg["structures"])
    allow_grp = bool(arm_cfg["allow_group_pruning"])
    probe_tier = str(arm_cfg["partition_probe_tier"])
    include_s4 = ("S4" in arm_structs) and s4_admitted
    kw = default_runtime_kwargs(cfg, meta.task_id, include_s4_admission=include_s4)
    kw["partitioner"] = SinglePartition()

    cost_pred = DensityAwareGroupCost(
        risk_stats=group_risk_stats_for_mode(prior_mode, priors),
        default_prevalence=float(ft_cfg["default_prior"]),
        prior_items=float(ft_cfg["prior_items"]),
        prior_groups=float(cfg["group_routing"]["prior_groups"]),
    )
    ft_valuer = FirstTouchVOI(
        signal_rates=priors.signal_rates_by_obj[obj_name],
        cost_predictor=cost_pred,
        default_prior=float(ft_cfg["default_prior"]),
        prior_items=float(ft_cfg["prior_items"]),
        s4_fallback_rate=float(ft_cfg["s4_fallback_rate"]),
        uncompleted_s4_amortization=float(ft_cfg["uncompleted_s4_amortization"]),
    )
    esc_valuer = PairedEscalationVOI(
        profiles=priors.escalation_profiles,
        fallback_valuer=ft_valuer,
    )
    opts = _options_for_structures(arm_tiers, arm_structs, meta, cfg)
    tier_order = tuple(t for t in cfg["escalation"]["ordered_tiers"] if t in arm_tiers)

    if arm_name == "joint_tier_first":
        inner = TierFirstJointPolicy(
            options=opts,
            valuer=ft_valuer,
            predictor=cost_pred,
            forecaster=priors.empirical_forecast,
            max_actions_per_wave=max_w,
            enable_s4_seed=include_s4,
        )
    else:
        raw_seed_tier = arm_cfg.get("score_seed_tier")
        seed_tier = (
            str(raw_seed_tier)
            if (include_s4 and raw_seed_tier and raw_seed_tier in arm_tiers)
            else None
        )
        inner = GlobalWaveJoint(
            options=opts,
            valuer=esc_valuer if len(tier_order) > 1 else ft_valuer,
            predictor=cost_pred,
            exit_ratio=float(cfg["group_routing"]["exit_ratio"]),
            upgrade_order=tier_order if len(tier_order) > 1 else (),
            enforce_upgrade_break_even=bool(
                arm_cfg.get("enforce_upgrade_break_even", len(tier_order) > 1)
            ),
            max_actions_per_wave=max_w,
            score_seed_tier=seed_tier,
        )

    pol = OnlinePartitionSelector(
        inner=inner,
        probe_tier=probe_tier,
        sample_size=m0,
        candidates=part_specs,
        selection_objective="budgeted_utility",
        feature_access="sample_then_full",
        max_sample_feature_fraction=float(
            fa["modes"]["sample_then_full"]["max_sample_feature_fraction"]
        ),
        min_net_gain=float(fa["min_net_gain_cs"]),
        allow_group_pruning=allow_grp,
        seed=seed,
    )
    return pol, kw


def build_arm_34a(
    arm_name: str,
    target_tier: str,
    meta: TaskMeta,
    cfg: dict[str, Any],
    *,
    seed: int,
) -> tuple[object, dict[str, Any]]:
    oc = cfg["online_calibration"]
    kw = default_runtime_kwargs(cfg, meta.task_id, include_s4_admission=False)
    kw["partitioner"] = registry.build(oc["stratification_partitioner"])
    inner = CrossPartitionPolicy(
        tier=target_tier,
        mode=str(oc["base_inner_policy"]["mode"]),
        stop_when_quota_met=True,
        seed=seed,
    )
    if arm_name == "raw_uncalibrated":
        kw["estimator"] = RawProbability()
        return inner, kw
    if arm_name == "frozen_transfer_platt":
        kw["estimator"] = FrozenPlatt()
        return inner, kw

    ac = cfg["arms"][arm_name]
    pol = OnlineCalibrationPolicy(
        inner=inner,
        target_tier=target_tier,
        reference_tier=str(oc["reference_tier"]),
        sample_size=int(ac["sample_size"]),
        scheme=str(oc["scheme"]),
        target_mode=str(oc["target_mode"]),
        l2=float(oc["l2"]),
        min_samples=int(oc["min_samples"]),
        max_budget_fraction=float(oc["max_budget_fraction"]),
        apply_calibration=bool(ac["apply_calibration"]),
        seed=seed,
    )
    kw["estimator"] = IPWPlattEstimator(use_frozen_prior=True)
    return pol, kw


# ---------------------------------------------------------------------------
# Group Coverage Funnel & Unified Evaluation Metric Extraction
# ---------------------------------------------------------------------------


def parse_partition_selection(outcome: RunOutcome) -> dict[str, Any] | None:
    raw = dict(outcome.components).get("partition_selection")
    return json.loads(raw) if raw else None


def parse_calibration_records(outcome: RunOutcome) -> list[dict[str, Any]]:
    raw = dict(outcome.components).get("calibration_records")
    return json.loads(raw) if raw else []


def compute_group_coverage_funnel(
    outcome: RunOutcome, bundle, cfg: dict[str, Any]
) -> dict[str, Any]:
    """Compute the mandatory 5-level frozen group coverage funnel for 3.3."""
    all_groups = [a for a in bundle.actions if a.kind in ("S1", "S2") and len(a.members) > 1]
    total_frozen = len(all_groups)

    # Reconstruct final partition from PartitionSelectionRecord if present, else SinglePartition
    sel = parse_partition_selection(outcome)
    part_specs = {
        str(nm): registry.build(sp)
        for nm, sp, _rf in cfg["feature_access"]["candidate_partitioners"]
    }
    if sel is not None and sel.get("chosen_name") in part_specs:
        part_obj = part_specs[sel["chosen_name"]]
        sample_ids = set(sel.get("sample_ids", ()))
    else:
        part_obj = SinglePartition()
        sample_ids = set()

    from system.catalog import Catalog

    cat = Catalog(bundle.actions, rates=bundle.rates, calibration=bundle.calibration)
    parts = part_obj.partition(
        bundle.candidates, {c.candidate_id: dict(c.features) for c in bundle.candidates}, cat
    )
    cid_to_bkt = {cid: b for b, ids in parts.items() for cid in ids}

    contained = 0
    post_sample_viable = 0
    min_fresh = int(cfg["group_routing"]["min_fresh"])
    for g in all_groups:
        bkts = {cid_to_bkt.get(cid) for cid in g.members}
        if len(bkts) == 1:
            contained += 1
            fresh_after_sample = sum(1 for cid in g.members if cid not in sample_ids)
            if fresh_after_sample >= min_fresh:
                post_sample_viable += 1

    dispatched_groups = 0
    s0_direct_only_cids: set[str] = set()
    grouped_cids: set[str] = set()
    for w in outcome.traces:
        for a in w.dispatched:
            if a.kind in ("S1", "S2"):
                dispatched_groups += 1
                grouped_cids.update(a.members)
            elif a.kind == "S0":
                s0_direct_only_cids.add(a.members[0])
    ungrouped_s0 = len(s0_direct_only_cids - grouped_cids)
    total_touched = len(s0_direct_only_cids | grouped_cids)
    ungrouped_share = (ungrouped_s0 / total_touched) if total_touched > 0 else 0.0
    return {
        "selected_partition": sel["chosen_name"] if sel is not None else "single",
        "total_frozen_groups": total_frozen,
        "partition_contained_groups": contained,
        "post_sample_viable_groups": post_sample_viable,
        "dispatched_groups": dispatched_groups,
        "ungrouped_s0_fallback_item_share": round(ungrouped_share, 6),
    }


def extract_run_row(
    outcome: RunOutcome,
    truth,
    meta: TaskMeta,
    contract: QueryContract,
    *,
    audit_ok: bool,
) -> dict[str, Any]:
    """Extract unified primary & secondary metrics for any Main 3 trajectory."""
    known = {cid: y for cid, y in truth.labels.items() if y is not None}
    m_star = meta.m_star
    m_target = m_star if contract.limit is None else min(int(contract.limit), m_star)
    ret = set(outcome.returned)
    ret_known = ret & known.keys()
    tp = sum(known[cid] for cid in ret_known)
    fp = len(ret_known) - tp
    fn = m_star - tp
    u = float(eval_utility(tp, fp, m_star, contract.limit, contract.weights))
    _r_tp, _l_fp, l_fn = contract.weights
    u_empty = float(-l_fn * m_target)
    u_gain = u - u_empty

    n_calls_by_kind = {"S0": 0, "S1": 0, "S2": 0, "S4": 0}
    n_calls_by_tier = {"tdec_0p8b": 0, "tdec_2b": 0, "tdec_4b": 0, "tdec_9b": 0}
    aux_cost = 0.0
    sample_feat_cost = 0.0
    full_feat_cost = 0.0
    has_sample_feat = False
    has_full_feat = False
    for w in outcome.traces:
        for a in w.dispatched:
            if a.kind in n_calls_by_kind:
                n_calls_by_kind[a.kind] += 1
            if a.tier in n_calls_by_tier:
                n_calls_by_tier[a.tier] += 1
        for k_aux, c_aux in w.auxiliary_charges:
            c_val = float(c_aux)
            aux_cost += c_val
            if str(k_aux).startswith("feature_sample:"):
                sample_feat_cost += c_val
                if c_val > 0.0:
                    has_sample_feat = True
            elif str(k_aux).startswith("feature:"):
                full_feat_cost += c_val
                if c_val > 0.0:
                    has_full_feat = True

    sel = parse_partition_selection(outcome)
    feat_state = (
        "full_materialized"
        if has_full_feat
        else ("sample_materialized" if has_sample_feat else "unmaterialized")
    )
    return {
        "n_total": meta.n_total,
        "n_known": meta.n_known,
        "true_gold_positives": m_star,
        "m_target": m_target,
        "admissible_0p8b_full": meta.m_hat_0p8b_full,
        "admissible_9b_full": meta.m_hat_9b_full,
        "admissible_0p8b_known": meta.m_hat_0p8b_known,
        "admissible_9b_known": meta.m_hat_9b_known,
        "optimizer_returned_count": len(outcome.returned),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": (tp / (tp + fp)) if (tp + fp) > 0 else float("nan"),
        "quota_recall": (tp / m_target) if m_target > 0 else float("nan"),
        "full_recall": (tp / m_star) if m_star > 0 else float("nan"),
        "utility": u,
        "utility_per_target_positive": (u / m_target) if m_target > 0 else float("nan"),
        "utility_gain_per_target_positive": (u_gain / m_target) if m_target > 0 else float("nan"),
        "utility_per_labeled_item": (u / meta.n_known) if meta.n_known > 0 else float("nan"),
        "cost": float(outcome.cost),
        "budget": float(contract.budget),
        "aux_feature_cost": float(aux_cost),
        "overspend": float(max(0.0, outcome.cost - contract.budget)),
        "predicted_feasible": bool(outcome.predicted_feasible),
        "audit_ok": bool(audit_ok),
        "stop_reason": str(outcome.stop_reason),
        "waves": len(outcome.traces),
        "unfulfilled_commitments": len(outcome.unfulfilled),
        "calls_s0": n_calls_by_kind["S0"],
        "calls_s1": n_calls_by_kind["S1"],
        "calls_s2": n_calls_by_kind["S2"],
        "calls_s4": n_calls_by_kind["S4"],
        "calls_0p8b": n_calls_by_tier["tdec_0p8b"],
        "calls_2b": n_calls_by_tier["tdec_2b"],
        "calls_4b": n_calls_by_tier["tdec_4b"],
        "calls_9b": n_calls_by_tier["tdec_9b"],
        "selected_partition": sel["chosen_name"] if sel is not None else "",
        "feature_state": feat_state,
        "sample_feature_fee": float(sample_feat_cost),
        "full_feature_fee": float(full_feat_cost),
    }
