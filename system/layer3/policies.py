"""Policies receive public specifications and paid history only. All mutable state is per run."""

import hashlib
import heapq
from dataclasses import dataclass, field
from math import ceil, fsum, isfinite
from typing import Protocol

from ..contracts import ActionSpec, Plan, Proposal
from .admission import ConstraintChecker, QueryConstraints
from .gates import ExistenceGate, SelectiveVerifyGate
from .voi import ActionFeasibility, ConditionalCost, CostPredictor, PlanForecaster


class WavePolicy(Protocol):
    def propose_wave(self, state, catalog, contract) -> Proposal: ...


class StepValuer(Protocol):
    def estimate_step(self, action, state, catalog, contract) -> tuple[float, float] | None: ...


def batch(state, contract, actions, reason, estimate=None):
    selected = []
    for action in actions:
        if action.key not in state.requested:
            selected.append(action)
            if len(selected) == contract.wave_size:
                break
    return Proposal(tuple(selected), reason if selected else "complete", estimate)


def ordered_ids(state):
    return (x for part in state.partitions.values() for x in part)


@dataclass(frozen=True)
class StaticS0:
    tier: str

    def propose_wave(self, state, catalog, contract):
        if any(
            (self.tier, x) not in catalog.point
            for x in state.candidates
            if state.decisions[x].source != "rule"
        ):
            return Proposal(reason="no coverage")
        return batch(
            state,
            contract,
            (
                catalog.point[self.tier, x]
                for x in ordered_ids(state)
                if state.decisions[x].source != "rule"
            ),
            "static S0",
        )


@dataclass(frozen=True)
class StaticGroups:
    tier: str
    structure: str = "S2"
    k: int = 4

    def groups(self, state, catalog):
        key = ("groups", self.tier, self.structure, self.k)
        if key not in state.memory:
            groups = catalog.groups.get(key[1:])
            if not groups:
                return None
            state.memory[key] = tuple(
                g
                for ids in state.partitions.values()
                for g in state.assembler.assemble(
                    ids, [grp for grp in groups if set(ids).issuperset(grp.members)]
                )
            )
        return state.memory[key]

    def propose_wave(self, state, catalog, contract):
        groups = self.groups(state, catalog)
        if groups is None:
            return Proposal(reason="no coverage")
        todo = batch(state, contract, groups, f"static {self.structure}")
        if todo.actions:
            return todo
        if any(
            (self.tier, x) not in catalog.point
            for x, d in state.decisions.items()
            if d.source == "prior"
        ):
            return Proposal(reason="no coverage")
        return batch(
            state,
            contract,
            (
                catalog.point[self.tier, x]
                for x in ordered_ids(state)
                if state.decisions[x].source == "prior"
            ),
            "uncovered S0",
        )


@dataclass(frozen=True)
class StaticScore:
    tier: str

    def propose_wave(self, state, catalog, contract):
        if not catalog.admissions.get("S4"):
            return Proposal(reason="S4 not admitted")
        if not any(t == self.tier for t, _ in catalog.entities) or any(
            (self.tier, x) not in catalog.point for x in state.candidates
        ):
            return Proposal(reason="no coverage")

        def atoms():
            for x in ordered_ids(state):
                c = state.candidates[x]
                if state.decisions[x].source != "prior":
                    continue
                if not c.entities or any(
                    (self.tier, e) not in catalog.entities for e in c.entities
                ):
                    yield catalog.point[self.tier, x]
                    continue
                yield from state.score_view.provide(c, self.tier, catalog)

        unique = {a.key: a for a in atoms()}
        return batch(state, contract, unique.values(), "S4 materialize")


@dataclass(frozen=True)
class ProbeThenFreeze(StaticGroups):
    seed: int = 20261211
    fraction: float = 0.1
    cap: int = 32
    max_ratio: float = 0.95

    def propose_wave(self, state, catalog, contract):
        if not 0 < self.fraction <= 1 or self.cap < 1:
            raise ValueError("bad pilot")
        if "keep" not in state.memory:
            groups = self.groups(state, catalog)
            if groups is None:
                return Proposal(reason="no coverage")
            if not groups:
                return StaticS0(self.tier).propose_wave(state, catalog, contract)

            def rank(g):
                return hashlib.sha256(f"cpu_pilot|{self.seed}|{g.group_key}".encode()).digest()

            sample = sorted(groups, key=rank)[: min(self.cap, ceil(len(groups) * self.fraction))]
            pilot = batch(state, contract, sample, "pilot")
            if pilot.actions:
                return pilot
            base = fsum(catalog.point[self.tier, i].cost for g in sample for i in g.members)
            actual = fsum(g.cost for g in sample if g.key in catalog.paid)
            actual += fsum(
                catalog.point[self.tier, i].cost
                for g in sample
                for i in g.members
                if catalog.point[self.tier, i].key in catalog.paid
            )
            state.memory["keep"] = base > 0 and actual < self.max_ratio * base
            state.memory["pilot_ratio"] = actual / base if base else None
        if state.memory["keep"]:
            return super().propose_wave(state, catalog, contract)
        # Reopen previously skipped candidates, preserving paid pointwise evidence.
        result = StaticS0(self.tier).propose_wave(state, catalog, contract)
        return Proposal(result.actions, "pilot exit to S0" if result.actions else "complete")


@dataclass(frozen=True)
class Option:
    tier: str
    structure: str = "S0"
    k: int = 0
    utility: float | None = None
    paired_delta: float | None = None
    fallback_probability: float = 0.25
    thresholds: float | tuple[float, ...] | None = None
    step_gain: float | None = None
    step_cost: float | None = None

    def __post_init__(self):
        if (
            self.structure not in ("S0", "S1", "S2", "S4")
            or not 0 <= self.fallback_probability <= 1
        ):
            raise ValueError("invalid option")
        thr = self.thresholds
        if isinstance(thr, (int, float)):
            thr = (float(thr),)
            object.__setattr__(self, "thresholds", thr)
        elif isinstance(thr, list):
            thr = tuple(map(float, thr))
            object.__setattr__(self, "thresholds", thr)
        if thr is not None:
            expected = 1 if self.structure == "S1" else (2 if self.structure == "S2" else -1)
            if len(thr) != expected or any(not 0 <= v <= 1 for v in thr):
                raise ValueError("invalid option thresholds")


def _paid_group_fallback_cost(opt, action, state, catalog):
    obs = catalog.paid[action.key]
    if obs.invalid:
        indices = range(len(action.members))
    elif opt.structure == "S1":
        gate = (
            ExistenceGate(opt.thresholds[0])
            if opt.thresholds is not None
            else (state.s1_gate or ExistenceGate())
        )
        raw = obs.probabilities[1]
        p = state.estimator.estimate(raw, action, catalog) if state.estimator else raw
        indices = gate.decide(p, len(action.members))
    else:
        gate = (
            SelectiveVerifyGate(*opt.thresholds)
            if opt.thresholds is not None
            else (state.s2_gate or SelectiveVerifyGate())
        )
        probs = obs.probabilities
        indices = gate.decide(probs[0], probs[1:-1], probs[-1])
    return fsum(
        catalog.point[action.tier, action.members[j]].cost
        for j in indices
        if state.decisions[action.members[j]].source != "rule"
    )


@dataclass(frozen=True)
class _BucketCandidate:
    bucket: str
    bucket_index: int
    option_index: int
    option: Option
    plan: Plan
    exec_actions: tuple


@dataclass(frozen=True)
class _ActionCandidate:
    bucket_index: int
    option_index: int
    action_index: int
    option: Option
    action: ActionSpec
    plan: Plan


def _resolve_options(raw_options, catalog) -> tuple[Option, ...]:
    options = tuple(Option(**o) if isinstance(o, dict) else o for o in raw_options)
    if not options:
        options = tuple(Option(t) for t in catalog.rates) + tuple(
            Option(*key) for key in catalog.groups
        )
        if catalog.admissions.get("S4"):
            options += tuple(Option(t, "S4") for t in catalog.rates)
    return options


def _build_bucket_candidates(
    bucket: str,
    bucket_index: int,
    part: tuple[str, ...],
    current: set[str],
    options: tuple[Option, ...],
    state,
    catalog,
    contract,
    *,
    gate_feas: ActionFeasibility,
    predictor_override: CostPredictor | None,
    forecaster: PlanForecaster | None,
    exit_ratio: float,
    compute_plan_cost: bool = True,
    fast_s0_cap: int | None = None,
    s0_order_map: dict | None = None,
    skip_redundant_s0: bool = False,
) -> tuple[list[_BucketCandidate], bool, bool]:
    scope = set(part)
    candidates: list[_BucketCandidate] = []
    had_covered = False
    had_missing_floor = False
    tier_cov = state.memory.setdefault("_tier_full_cov", {})
    s0_covered_keys = (
        {(o.tier, o.thresholds) for o in options if o.structure == "S0"}
        if skip_redundant_s0
        else set()
    )

    has_local_or_global_forecaster = forecaster is not None and (
        hasattr(forecaster, "estimate") or hasattr(forecaster, "estimate_global")
    )

    def note_floor_gap(opt: Option) -> None:
        nonlocal had_missing_floor
        if contract.has_floor:
            val = opt.paired_delta if contract.epsilon is not None else opt.utility
            if val is None and not has_local_or_global_forecaster:
                had_missing_floor = True

    avail_tol = state.available + 1e-12
    requested = state.requested
    paid = catalog.paid
    for j, opt in enumerate(options):
        full_ok = tier_cov.get(opt.tier)
        if full_ok is None:
            full_ok = all((opt.tier, cid) in catalog.point for cid in state.candidates)
            tier_cov[opt.tier] = full_ok
        if not full_ok and any((opt.tier, x) not in catalog.point for x in current):
            continue
        all_actions = []
        exec_actions = []
        used = set()
        groups = catalog.groups.get((opt.tier, opt.structure, opt.k), ())
        fraction = opt.fallback_probability
        if (
            opt.structure == "S0"
            and fast_s0_cap is not None
            and s0_order_map is not None
            and not compute_plan_cost
            and not (forecaster is not None and hasattr(forecaster, "estimate"))
        ):
            had_covered = True
            ok_key = (bucket, opt.tier)
            entry_pair = s0_order_map.get(ok_key)
            if entry_pair is None:
                pre_sorted = sorted(
                    (
                        (
                            catalog.estimate(catalog.point[opt.tier, cid]),
                            idx,
                            catalog.point[opt.tier, cid],
                        )
                        for idx, cid in enumerate(part)
                        if (opt.tier, cid) in catalog.point
                    ),
                    key=lambda item: (item[0], item[1]),
                )
                entry_pair = [pre_sorted, 0]
                s0_order_map[ok_key] = entry_pair
            pre_sorted, cursor = entry_pair
            n_pre = len(pre_sorted)
            exec_s0 = []
            while cursor < n_pre:
                est_c, _orig_idx, act = pre_sorted[cursor]
                if (
                    act.key in requested
                    or act.key in paid
                    or state.decisions[act.members[0]].source != "prior"
                ):
                    cursor += 1
                    continue
                break
            entry_pair[1] = cursor
            scan = cursor
            while scan < n_pre and len(exec_s0) < fast_s0_cap:
                est_c, _orig_idx, act = pre_sorted[scan]
                scan += 1
                if est_c > avail_tol:
                    break
                if (
                    act.key not in requested
                    and act.key not in paid
                    and state.decisions[act.members[0]].source == "prior"
                ):
                    exec_s0.append(act)
            if not exec_s0:
                note_floor_gap(opt)
                continue
            name = f"{bucket}/{j}/{opt.tier}/{opt.structure}/{opt.k}"
            plan = Plan(name, 0.0, opt.utility, opt.paired_delta, opt.step_gain, opt.step_cost)
            candidates.append(_BucketCandidate(bucket, bucket_index, j, opt, plan, tuple(exec_s0)))
            continue
        if opt.structure == "S4":
            if not catalog.admissions.get("S4"):
                continue
            atoms = {}
            for x in part:
                c = state.candidates[x]
                if (
                    x not in current
                    or not c.entities
                    or not all((opt.tier, e) in catalog.entities for e in c.entities)
                ):
                    continue
                used.add(x)
                for atom in state.score_view.provide(c, opt.tier, catalog):
                    atoms[atom.key] = atom
            if not atoms:
                continue
            had_covered = True
            all_actions.extend(atoms.values())
            exec_atoms = [
                a for a in atoms.values() if gate_feas.check(a, state, catalog, contract).feasible
            ]
            if not exec_atoms:
                note_floor_gap(opt)
                continue
            exec_actions.extend(exec_atoms)
        elif opt.structure != "S0":
            sg_cache = state.memory.get("_scoped_groups_cache")
            if sg_cache is None or sg_cache[0] != id(state.partitions):
                sg_cache = (id(state.partitions), {})
                state.memory["_scoped_groups_cache"] = sg_cache
            sg_key = (bucket, opt.tier, opt.structure, opt.k)
            scoped_groups = sg_cache[1].get(sg_key)
            if scoped_groups is None:
                scoped_groups = [g for g in groups if scope.issuperset(g.members)]
                sg_cache[1][sg_key] = scoped_groups
            sample = [g for g in scoped_groups if g.key in catalog.paid]
            if sample:
                baseline = fsum(catalog.point[opt.tier, c].cost for a in sample for c in a.members)
                fb = fsum(_paid_group_fallback_cost(opt, a, state, catalog) for a in sample)
                if baseline > 0:
                    if (fb + fsum(a.cost for a in sample)) / baseline >= exit_ratio:
                        continue
                    fraction = fb / baseline
            raw_groups = []
            exec_groups = []
            for a in state.assembler.assemble(current, scoped_groups):
                if a.key in state.requested:
                    continue
                res = gate_feas.check(a, state, catalog, contract)
                if res.reason in (
                    "already requested",
                    "no residual",
                    "singleton or already open",
                ):
                    continue
                raw_groups.append(a)
                used.update(a.members)
                if res.feasible:
                    exec_groups.append(a)
            if not raw_groups:
                continue
            had_covered = True
            if not exec_groups:
                note_floor_gap(opt)
                continue
            all_actions.extend(raw_groups)
            exec_actions.extend(exec_groups)
        else:
            had_covered = True
        if opt.structure != "S0" and (opt.tier, opt.thresholds) in s0_covered_keys:
            res_s0 = []
            exec_s0 = []
        else:
            res_s0 = [catalog.point[opt.tier, x] for x in part if x in current and x not in used]
            all_actions.extend(res_s0)
            avail_tol = state.available + 1e-12
            requested = state.requested
            paid = catalog.paid
            exec_s0 = [
                a
                for a in res_s0
                if a.key not in requested and a.key not in paid and catalog.estimate(a) <= avail_tol
            ]
        if opt.structure == "S0":
            if not exec_s0:
                note_floor_gap(opt)
                continue
            exec_actions.extend(exec_s0)
        else:
            exec_actions.extend(exec_s0)
        if compute_plan_cost or (forecaster is not None and hasattr(forecaster, "estimate")):
            predictor = predictor_override or ConditionalCost(fraction)
            cost = fsum(predictor.estimate_incremental(a, state, catalog) for a in all_actions)
            if opt.structure == "S4":
                cost += fraction * fsum(catalog.estimate(catalog.point[opt.tier, x]) for x in used)
        else:
            cost = 0.0
        name = f"{bucket}/{j}/{opt.tier}/{opt.structure}/{opt.k}"
        plan = Plan(name, cost, opt.utility, opt.paired_delta, opt.step_gain, opt.step_cost)
        if forecaster is not None and hasattr(forecaster, "estimate"):
            plan = forecaster.estimate(plan, opt, state, catalog, contract)
            if plan.name != name:
                raise ValueError("forecaster must preserve plan identity")
        candidates.append(_BucketCandidate(bucket, bucket_index, j, opt, plan, tuple(exec_actions)))

    return candidates, had_covered, had_missing_floor


def _extract_plan_gain_and_cost(plan: Plan, stop_u: float | None) -> tuple[float, float] | None:
    if plan.step_gain is not None:
        if not isfinite(plan.step_gain):
            return None
        s_cost = plan.cost if plan.step_cost is None else plan.step_cost
        if not isfinite(s_cost) or s_cost < 0:
            return None
        return float(plan.step_gain), float(s_cost)
    if plan.utility is not None:
        if not isfinite(plan.utility) or stop_u is None or not isfinite(stop_u):
            return None
        if not isfinite(plan.cost) or plan.cost < 0:
            return None
        return float(plan.utility - stop_u), float(plan.cost)
    return None


def _select_budget_candidate(
    entries: list[_BucketCandidate],
    stop_u: float | None,
    checker: ConstraintChecker,
    state,
    contract,
    *,
    valuation_required: bool,
    allow_full_fit: bool,
) -> tuple[str, _BucketCandidate | None, Plan | None]:
    valuation_active = valuation_required or any(
        e.plan.step_gain is not None or e.plan.utility is not None for e in entries
    )
    if not valuation_active:
        best = min(entries, key=lambda e: (e.plan.cost, e.bucket_index, e.option_index))
        return "selected", best, best.plan

    valued: list[tuple[_BucketCandidate, float, float]] = []
    for e in entries:
        gc = _extract_plan_gain_and_cost(e.plan, stop_u)
        if gc is None:
            return "unknown utility", None, None
        valued.append((e, gc[0], gc[1]))

    improving = [(e, g, c) for e, g, c in valued if g > 1e-15]
    if not improving:
        return (
            "no positive gain",
            None,
            Plan("immediate_stop", 0.0, stop_u, step_gain=0.0, step_cost=0.0),
        )

    if allow_full_fit and all(e.plan.step_gain is None for e, _, _ in improving):
        fitted = checker.select([e.plan for e, _, _ in improving], state, contract)
        if fitted is not None:
            by_name = {e.plan.name: e for e, _, _ in improving}
            chosen = by_name[fitted.name]
            return "selected", chosen, fitted

    best_entry, _, _ = max(
        improving,
        key=lambda item: (
            item[1] / max(item[2], 1e-12),
            item[1],
            -item[2],
            -item[0].bucket_index,
            -item[0].option_index,
        ),
    )
    return "selected", best_entry, best_entry.plan


def _select_floor_candidate(
    entries: list[_BucketCandidate],
    had_covered: bool,
    had_missing_floor: bool,
    checker: ConstraintChecker,
    state,
    contract,
) -> tuple[str, _BucketCandidate | None, Plan | None]:
    if not had_covered:
        return "no coverage", None, None
    plans = [e.plan for e in entries]
    selected = checker.select(plans, state, contract)
    if selected is None:
        unknown = (
            had_missing_floor
            or (
                bool(plans)
                and any(
                    (p.utility if contract.epsilon is None else p.paired_delta) is None
                    for p in plans
                )
            )
            or (not plans and not had_covered)
        )
        return ("unknown utility" if unknown else "infeasible"), None, None
    by_name = {e.plan.name: e for e in entries}
    return "selected", by_name[selected.name], selected


@dataclass(frozen=True)
class AdaptiveWaveJoint:
    """Reprice remaining bucket schedules using observed fallback cost, not hidden outcomes.

    Continuation utilities are evaluated relative to immediate-stop baseline `stop_utility`,
    preserving translation invariance under common utility shifts.
    """

    options: tuple[Option, ...] = ()
    checker: ConstraintChecker = field(default_factory=QueryConstraints)
    predictor: CostPredictor | None = None
    forecaster: PlanForecaster | None = None
    feasibility: ActionFeasibility | None = None
    exit_ratio: float = 1.0
    stop_utility: float | None = 0.0

    def _stop_baseline(self, state, catalog, contract):
        if self.forecaster is not None and hasattr(self.forecaster, "estimate_stop"):
            return self.forecaster.estimate_stop(state, catalog, contract)
        return self.stop_utility

    def propose_wave(self, state, catalog, contract):
        options = _resolve_options(self.options, catalog)
        remaining = {x for x, d in state.decisions.items() if d.source == "prior"}
        if not remaining:
            return Proposal(reason="complete")
        active = next(
            (
                (b_idx, b, ids)
                for b_idx, (b, ids) in enumerate(state.partitions.items())
                if remaining.intersection(ids)
            ),
            None,
        )
        if active is None:
            return Proposal(reason="no coverage")
        b_idx, bucket, part = active
        current = remaining.intersection(part)
        gate_feas = self.feasibility or getattr(state, "feasibility", None) or ActionFeasibility()
        entries, had_covered, had_missing_floor = _build_bucket_candidates(
            bucket,
            b_idx,
            part,
            current,
            options,
            state,
            catalog,
            contract,
            gate_feas=gate_feas,
            predictor_override=self.predictor,
            forecaster=self.forecaster,
            exit_ratio=self.exit_ratio,
        )
        state.memory["alternatives"] = tuple(e.plan for e in entries)
        stop_u = self._stop_baseline(state, catalog, contract)

        if contract.has_floor:
            status, chosen, plan = _select_floor_candidate(
                entries, had_covered, had_missing_floor, self.checker, state, contract
            )
            if status != "selected" or chosen is None:
                return Proposal(reason=status)
            state.memory["thresholds"] = chosen.option.thresholds
            return batch(state, contract, chosen.exec_actions, plan.name, plan)

        if not entries:
            return Proposal(reason="budget exhausted" if had_covered else "no coverage")

        status, chosen, plan = _select_budget_candidate(
            entries,
            stop_u,
            self.checker,
            state,
            contract,
            valuation_required=self.forecaster is not None and hasattr(self.forecaster, "estimate"),
            allow_full_fit=True,
        )
        if status != "selected" or chosen is None:
            return Proposal(reason=status, estimate=plan)
        state.memory["thresholds"] = chosen.option.thresholds
        return batch(state, contract, chosen.exec_actions, plan.name, plan)


@dataclass(frozen=True)
class GlobalWaveJoint:
    """Global multi-bucket wave controller with pluggable one-step action valuation."""

    options: tuple[Option, ...] = ()
    schedule: str = "gain_over_cost"
    valuer: StepValuer | None = None
    checker: ConstraintChecker = field(default_factory=QueryConstraints)
    predictor: CostPredictor | None = None
    forecaster: PlanForecaster | None = None
    feasibility: ActionFeasibility | None = None
    exit_ratio: float = 1.0
    stop_utility: float | None = 0.0

    # Paid direct S0s may compete for a strictly higher tier, never downgrade.
    upgrade_order: tuple[str, ...] = ()
    enforce_upgrade_break_even: bool = False
    shortlist: int | None = None
    max_actions_per_wave: int | None = 1
    score_seed_tier: str | None = None

    def __post_init__(self):
        if self.shortlist is not None and self.shortlist < 1:
            raise ValueError("invalid per-option shortlist")
        if self.max_actions_per_wave is not None and self.max_actions_per_wave < 1:
            raise ValueError("max_actions_per_wave must be >= 1 or None")
        if self.upgrade_order and (
            (self.valuer is None and self.forecaster is None)
            or len(set(self.upgrade_order)) != len(self.upgrade_order)
        ):
            raise ValueError("explicit tier order and action valuer required")
        if self.schedule not in ("gain_over_cost", "sequential", "round_robin"):
            raise ValueError(f"unknown schedule {self.schedule!r}")

    def _stop_baseline(self, state, catalog, contract):
        if self.forecaster is not None and hasattr(self.forecaster, "estimate_stop"):
            return self.forecaster.estimate_stop(state, catalog, contract)
        return self.stop_utility

    def _ordered_bucket_indices(self, state) -> list[int]:
        n_parts = len(state.partitions)
        if self.schedule == "round_robin" and n_parts > 0:
            cursor = int(state.memory.get("global_rr_cursor", -1))
            return [(cursor + 1 + offset) % n_parts for offset in range(n_parts)]
        return list(range(n_parts))

    def _pair_upgrade_allowance(self, low_tier: str, high_tier: str, state, catalog) -> float:
        base_cache = state.memory.setdefault("_pair_upgrade_base", {})
        pair = (low_tier, high_tier)
        if pair not in base_cache:
            domain = [
                cid
                for cid, d in state.decisions.items()
                if d.source != "rule"
                and (low_tier, cid) in catalog.point
                and (high_tier, cid) in catalog.point
            ]
            if not domain:
                base_cache[pair] = (0.0, frozenset())
            else:
                c_low = fsum(catalog.price(catalog.point[low_tier, cid]) for cid in domain)
                c_high = fsum(catalog.price(catalog.point[high_tier, cid]) for cid in domain)
                base_cache[pair] = (c_high - c_low, frozenset(domain))
        delta_cap, domain_set = base_cache[pair]
        if not domain_set:
            return 0.0
        requested = state.requested
        spent_up = 0.0
        for key in requested:
            act = catalog.actions.get(key)
            if act is None or act.kind != "S0" or act.tier != high_tier:
                continue
            cid = act.members[0]
            if cid in domain_set and catalog.point[low_tier, cid].key in requested:
                spent_up += catalog.price(act)
        return max(0.0, delta_cap - spent_up)

    def propose_wave(self, state, catalog, contract):
        options = _resolve_options(self.options, catalog)
        remaining = {x for x, d in state.decisions.items() if d.source == "prior"}
        upgrades_by_bucket: dict[tuple[str, int], list[tuple[int, ActionSpec]]] = {}
        any_upgrades = False
        pair_caps: dict[tuple[str, str], float] = {}
        if self.upgrade_order and (not contract.has_floor or self.forecaster is not None):
            part_pos_cache = state.memory.get("_gwj_part_pos")
            if part_pos_cache is None or part_pos_cache[0] != id(state.partitions):
                pos_map: dict[str, tuple[str, int]] = {}
                for b_name, p_ids in state.partitions.items():
                    for p_pos, p_cid in enumerate(p_ids):
                        pos_map[p_cid] = (b_name, p_pos)
                part_pos_cache = (id(state.partitions), pos_map)
                state.memory["_gwj_part_pos"] = part_pos_cache
            pos_map = part_pos_cache[1]
            ranks = {t: j for j, t in enumerate(self.upgrade_order)}
            opt_s0_by_rank = [
                (j, opt.tier, ranks.get(opt.tier, -1))
                for j, opt in enumerate(options)
                if opt.structure == "S0"
            ]
            requested = state.requested
            paid = catalog.paid
            # Scan only observed S0 candidates (from paid S0 actions) instead of all N decisions.
            s0_cids = state.memory.get("_gwj_s0_cids")
            if s0_cids is None or s0_cids[0] != len(paid):
                seen_s0: dict[str, str] = {}
                for k_paid in paid:
                    act_p = catalog.actions[k_paid]
                    if act_p.kind == "S0":
                        cid_p = act_p.members[0]
                        d_p = state.decisions[cid_p]
                        if d_p.source == "S0" and d_p.dependencies:
                            seen_s0[cid_p] = catalog.actions[d_p.dependencies[0]].tier
                s0_cids = (len(paid), seen_s0)
                state.memory["_gwj_s0_cids"] = s0_cids
            seen_s0 = s0_cids[1]
            for i, prev in seen_s0.items():
                prev_rank = ranks.get(prev)
                if prev_rank is None:
                    continue
                b_info = pos_map.get(i)
                if b_info is None:
                    continue
                b_name, p_pos = b_info
                for j, opt_tier, opt_rank in opt_s0_by_rank:
                    if opt_rank <= prev_rank:
                        continue
                    p = catalog.point.get((opt_tier, i))
                    if p and p.key not in requested:
                        if self.enforce_upgrade_break_even:
                            cap = pair_caps.get((prev, opt_tier))
                            if cap is None:
                                cap = self._pair_upgrade_allowance(prev, opt_tier, state, catalog)
                                pair_caps[prev, opt_tier] = cap
                            if catalog.estimate(p) >= cap - 1e-12:
                                continue
                        upgrades_by_bucket.setdefault((b_name, j), []).append((p_pos, p))
                        any_upgrades = True
        if not remaining and not any_upgrades:
            return Proposal(reason="complete")
        active_parts = [
            (b_idx, bucket, part, remaining.intersection(part))
            for b_idx, (bucket, part) in enumerate(state.partitions.items())
            if remaining.intersection(part) or any_upgrades
        ]
        if not active_parts:
            return Proposal(reason="no coverage")

        gate_feas = self.feasibility or getattr(state, "feasibility", None) or ActionFeasibility()
        by_bucket: dict[int, list[_BucketCandidate]] = {}
        all_entries: list[_BucketCandidate] = []
        any_covered = False
        any_missing_floor = False

        need_plan_cost = self.valuer is None or contract.has_floor
        wave_cap = (
            contract.wave_size
            if self.max_actions_per_wave is None
            else min(int(self.max_actions_per_wave), contract.wave_size)
        )
        base_val = getattr(self.valuer, "fallback_valuer", self.valuer) if self.valuer else None
        has_any_prior = state.memory.get("_gwj_has_prior")
        if has_any_prior is None:
            has_any_prior = any(c.prior is not None for c in state.candidates.values())
            state.memory["_gwj_has_prior"] = has_any_prior
        use_fast_s0 = (
            self.valuer is not None
            and not contract.has_floor
            and not contract.allow_prior
            and self.shortlist is None
            and not has_any_prior
            and type(base_val).__name__ == "FirstTouchVOI"
            and len(state.candidates) > 128
        )
        max_group_k = max(
            (o.k for o in options if o.structure in ("S1", "S2") and o.k > 1),
            default=1,
        )
        fast_s0_cap = (
            (max(wave_cap, 32) if max_group_k == 1 else max(64, wave_cap * (max_group_k + 1)))
            if use_fast_s0
            else None
        )
        s0_order_map = None
        if use_fast_s0:
            s0_order_cache = state.memory.get("_gwj_s0_sorted")
            cache_sig = (id(state.partitions), len(catalog.curves))
            if s0_order_cache is None or s0_order_cache[0] != cache_sig:
                s0_order_cache = (cache_sig, {})
                state.memory["_gwj_s0_sorted"] = s0_order_cache
            s0_order_map = s0_order_cache[1]
        for b_idx, bucket, part, current in active_parts:
            b_entries, b_cov, b_miss = _build_bucket_candidates(
                bucket,
                b_idx,
                part,
                current,
                options,
                state,
                catalog,
                contract,
                gate_feas=gate_feas,
                predictor_override=self.predictor,
                forecaster=self.forecaster,
                exit_ratio=self.exit_ratio,
                compute_plan_cost=need_plan_cost,
                fast_s0_cap=fast_s0_cap,
                s0_order_map=s0_order_map,
                skip_redundant_s0=(self.valuer is not None and not contract.has_floor),
            )
            avail_tol = state.available + 1e-12
            requested = state.requested
            paid = catalog.paid
            for j, opt in enumerate(options):
                raw_up = upgrades_by_bucket.get((bucket, j))
                if not raw_up:
                    continue
                raw_up.sort(key=lambda item: item[0])
                acts = tuple(p for _pos, p in raw_up)
                any_covered |= bool(acts)
                acts = tuple(
                    p
                    for p in acts
                    if p.key not in requested
                    and p.key not in paid
                    and catalog.estimate(p) <= avail_tol
                )
                if acts and self.enforce_upgrade_break_even and self.valuer is None:
                    trimmed = []
                    used_by_pair: dict[tuple[str, str], float] = {}
                    for p in acts:
                        cid = p.members[0]
                        prev = catalog.actions[state.decisions[cid].dependencies[0]].tier
                        cap = pair_caps.get((prev, p.tier), 0.0)
                        est = catalog.estimate(p)
                        if used_by_pair.get((prev, p.tier), 0.0) + est < cap - 1e-12:
                            trimmed.append(p)
                            used_by_pair[prev, p.tier] = used_by_pair.get((prev, p.tier), 0.0) + est
                    acts = tuple(trimmed)
                if acts:
                    plan = Plan(
                        f"{bucket}/{j}/{opt.tier}/upgrade",
                        fsum(catalog.estimate(p) for p in acts) if need_plan_cost else 0.0,
                    )
                    b_entries.append(_BucketCandidate(bucket, b_idx, j, opt, plan, acts))
            by_bucket[b_idx] = b_entries
            all_entries.extend(b_entries)
            any_covered = any_covered or b_cov
            any_missing_floor = any_missing_floor or b_miss

        stop_u = self._stop_baseline(state, catalog, contract)

        if contract.has_floor:
            if not any_covered:
                state.memory["alternatives"] = tuple(e.plan for e in all_entries)
                return Proposal(reason="no coverage")
            if self.valuer is not None and self.forecaster is None:
                state.memory["alternatives"] = tuple(e.plan for e in all_entries)
                return Proposal(reason="unknown utility")
            has_global_forecaster = self.forecaster is not None and hasattr(
                self.forecaster, "estimate_global"
            )
            if len(state.partitions) > 1 and not has_global_forecaster:
                state.memory["alternatives"] = tuple(e.plan for e in all_entries)
                return Proposal(reason="unknown utility")

            floor_entries = all_entries
            missing_global = False
            if has_global_forecaster:
                remapped: list[_BucketCandidate] = []
                alt_plans: list[Plan] = []
                for e in all_entries:
                    g_plan = self.forecaster.estimate_global(
                        e.plan, e.option, state, catalog, contract
                    )
                    if g_plan is None:
                        missing_global = True
                        alt_plans.append(
                            Plan(e.plan.name, e.plan.cost, utility=None, paired_delta=None)
                        )
                        continue
                    if g_plan.name != e.plan.name:
                        raise ValueError("estimate_global must preserve plan identity")
                    if not isfinite(g_plan.cost) or g_plan.cost < 0:
                        raise ValueError("global forecast cost must be finite and non-negative")
                    alt_plans.append(g_plan)
                    remapped.append(
                        _BucketCandidate(
                            e.bucket,
                            e.bucket_index,
                            e.option_index,
                            e.option,
                            g_plan,
                            e.exec_actions,
                        )
                    )
                state.memory["alternatives"] = tuple(alt_plans)
                floor_entries = remapped
            else:
                state.memory["alternatives"] = tuple(e.plan for e in all_entries)

            if self.schedule == "gain_over_cost":
                status, chosen, plan = _select_floor_candidate(
                    floor_entries,
                    any_covered,
                    missing_global or (not has_global_forecaster and any_missing_floor),
                    self.checker,
                    state,
                    contract,
                )
            else:
                status, chosen, plan = "infeasible", None, None
                for p_idx in self._ordered_bucket_indices(state):
                    b_floor = [e for e in floor_entries if e.bucket_index == p_idx]
                    if not b_floor:
                        continue
                    sel = self.checker.select([e.plan for e in b_floor], state, contract)
                    if sel is not None:
                        by_name = {e.plan.name: e for e in b_floor}
                        status, chosen, plan = "selected", by_name[sel.name], sel
                        break
                if status != "selected":
                    plans = [e.plan for e in floor_entries]
                    unknown = (
                        missing_global
                        or (not has_global_forecaster and any_missing_floor)
                        or (
                            bool(plans)
                            and any(
                                (p.utility if contract.epsilon is None else p.paired_delta) is None
                                for p in plans
                            )
                        )
                    )
                    status = "unknown utility" if unknown else "infeasible"

            if status != "selected" or chosen is None:
                return Proposal(reason=status)
            if self.schedule == "round_robin":
                state.memory["global_rr_cursor"] = chosen.bucket_index
            state.memory["thresholds"] = chosen.option.thresholds
            return batch(state, contract, chosen.exec_actions, plan.name, plan)

        if not all_entries:
            state.memory["alternatives"] = ()
            return Proposal(reason="budget exhausted" if any_covered else "no coverage")

        if self.valuer is not None:
            # Optional paid pilot. A shared two-entity comparison needs a first
            # atom before any one-step action can complete the pair.
            tier = self.score_seed_tier
            if tier and not state.memory.get("score_seed_done"):
                state.memory["score_seed_done"] = True
                if not any(
                    catalog.actions[k].kind == "S4" and catalog.actions[k].tier == tier
                    for k in catalog.paid
                ):
                    for entry in all_entries:
                        if entry.option.structure != "S4" or entry.option.tier != tier:
                            continue
                        for atom in entry.exec_actions:
                            if atom.kind != "S4":
                                continue
                            for i in atom.members:
                                c = state.candidates[i]
                                if (
                                    i in remaining
                                    and atom.entity_key in c.entities
                                    and len(set(c.entities)) == 2
                                    and all((tier, e) in catalog.entities for e in c.entities)
                                    and sum(
                                        catalog.estimate(catalog.entities[tier, e])
                                        for e in c.entities
                                    )
                                    <= state.available + 1e-12
                                ):
                                    return Proposal((atom,), "S4 seed pilot")
            action_cands: list[_ActionCandidate] = []
            action_plans: list[Plan] = []
            keep_all_plans = (not use_fast_s0) and sum(
                len(e.exec_actions) for e in all_entries
            ) <= 128
            missing_val = False
            has_est_opt = hasattr(self.valuer, "estimate_option")
            est_fn = self.valuer.estimate_option if has_est_opt else self.valuer.estimate_step
            is_paired_esc = type(self.valuer).__name__ == "PairedEscalationVOI"
            r_tp_w, l_fp_w, l_fn_w = contract.weights
            a_pos_w = float(r_tp_w + l_fn_w)
            f_neg_w = float(l_fp_w)
            incumbents_set = (
                frozenset(state.returned)
                if (contract.limit is not None and len(state.returned) >= contract.limit)
                else frozenset()
            )
            for e in all_entries:
                if (
                    not keep_all_plans
                    and is_paired_esc
                    and self.shortlist is None
                    and e.plan.name.endswith("/upgrade")
                    and len(e.exec_actions) > wave_cap * 2
                    and getattr(self.valuer, "mode", None) != "risk"
                ):
                    # Exact grouped pruning for PairedEscalationVOI: all candidates sharing
                    # (prev_tier, bin, admit_low, is_incumbent) have identical expected_delta,
                    # so only the `wave_cap` cheapest items per positive group can win.
                    from .valuation import _wave_topk_cache as _wtc

                    topk_info = (
                        _wtc(state, contract)
                        if (contract.limit is not None and len(state.returned) >= contract.limit)
                        else None
                    )
                    kth_g = topk_info["kth_gain"] if topk_info else 0.0
                    run_g = topk_info["runner_up"] if topk_info else 0.0
                    groups_up: dict[tuple, list[tuple[float, int, ActionSpec]]] = {}
                    group_gain: dict[tuple, float] = {}
                    for a_idx, act in enumerate(e.exec_actions):
                        cid = act.members[0]
                        d_cur = state.decisions[cid]
                        prev_t = catalog.actions[d_cur.dependencies[0]].tier
                        p_low = float(d_cur.probability)
                        b_obj = self.valuer._lookup_bin(prev_t, act.tier, p_low)
                        if b_obj is None:
                            est_fb = est_fn(act, e.option, state, catalog, contract)
                            if est_fb is None:
                                missing_val = True
                                continue
                            sg, sc = est_fb
                            if sg > 1e-15:
                                a_pl = Plan(
                                    f"{e.plan.name}/{act.key}",
                                    float(sc),
                                    step_gain=float(sg),
                                    step_cost=float(sc),
                                )
                                action_cands.append(
                                    _ActionCandidate(
                                        e.bucket_index, e.option_index, a_idx, e.option, act, a_pl
                                    )
                                )
                            continue
                        is_inc = cid in incumbents_set
                        mu_val = run_g if is_inc else kth_g
                        adm_l = (p_low * a_pos_w - (1.0 - p_low) * f_neg_w - mu_val) >= -1e-15
                        full_gk = (prev_t, id(b_obj), adm_l, is_inc)
                        sg = group_gain.get(full_gk)
                        if sg is None:
                            sg = (
                                0.0
                                if contract.limit == 0
                                else b_obj.expected_delta(p_low, contract, mu_val)
                            )
                            group_gain[full_gk] = sg
                        if sg > 1e-15:
                            groups_up.setdefault(full_gk, []).append(
                                (catalog.estimate(act), a_idx, act)
                            )
                    for full_gk, items_g in groups_up.items():
                        sg = group_gain[full_gk]
                        top_items = (
                            items_g
                            if len(items_g) <= wave_cap
                            else heapq.nsmallest(wave_cap, items_g, key=lambda x: (x[0], x[1]))
                        )
                        for est_c, a_idx, act in top_items:
                            a_pl = Plan(
                                f"{e.plan.name}/{act.key}",
                                float(est_c),
                                step_gain=float(sg),
                                step_cost=float(est_c),
                            )
                            action_cands.append(
                                _ActionCandidate(
                                    e.bucket_index, e.option_index, a_idx, e.option, act, a_pl
                                )
                            )
                    continue
                indexed_acts = list(enumerate(e.exec_actions[: self.shortlist]))
                for a_idx, act in indexed_acts:
                    est = (
                        est_fn(act, e.option, state, catalog, contract)
                        if has_est_opt
                        else est_fn(act, state, catalog, contract)
                    )
                    if est is None:
                        missing_val = True
                        if keep_all_plans:
                            est_c = catalog.estimate(act)
                            action_plans.append(
                                Plan(
                                    f"{e.plan.name}/{act.key}",
                                    est_c,
                                    step_gain=None,
                                    step_cost=est_c,
                                )
                            )
                        continue
                    s_gain, s_cost = est
                    if not isfinite(s_gain) or not isfinite(s_cost) or s_cost < 0:
                        missing_val = True
                        if keep_all_plans:
                            est_c = catalog.estimate(act)
                            action_plans.append(Plan(f"{e.plan.name}/{act.key}", est_c))
                        continue
                    if s_gain <= 1e-15 and not keep_all_plans:
                        continue
                    p_name = f"{e.plan.name}/{act.key}"
                    a_plan = Plan(
                        p_name, float(s_cost), step_gain=float(s_gain), step_cost=float(s_cost)
                    )
                    if keep_all_plans:
                        action_plans.append(a_plan)
                    if s_gain > 1e-15:
                        action_cands.append(
                            _ActionCandidate(
                                e.bucket_index, e.option_index, a_idx, e.option, act, a_plan
                            )
                        )
            if keep_all_plans:
                state.memory["alternatives"] = tuple(action_plans)
            else:
                state.memory["alternatives"] = tuple(
                    ac.plan for ac in action_cands[: max(64, wave_cap * 2)]
                )
            if missing_val:
                return Proposal(reason="unknown utility")
            improving_acts = action_cands
            if not improving_acts:
                return Proposal(
                    reason="no positive gain",
                    estimate=Plan("immediate_stop", 0.0, stop_u, step_gain=0.0, step_cost=0.0),
                )

            def priority(ac):
                if getattr(self.valuer, "mode", None) == "risk":
                    return ac.plan.step_gain
                return ac.plan.step_gain / max(ac.plan.step_cost, 1e-12)

            if wave_cap == 1:
                if self.schedule == "gain_over_cost":
                    chosen_act = max(
                        improving_acts,
                        key=lambda ac: (
                            priority(ac),
                            ac.plan.step_gain,
                            -ac.plan.step_cost,
                            -ac.bucket_index,
                            -ac.option_index,
                            -ac.action_index,
                        ),
                    )
                else:
                    chosen_act = None
                    for p_idx in self._ordered_bucket_indices(state):
                        b_acts = [ac for ac in improving_acts if ac.bucket_index == p_idx]
                        if b_acts:
                            chosen_act = max(
                                b_acts,
                                key=lambda ac: (
                                    priority(ac),
                                    ac.plan.step_gain,
                                    -ac.plan.step_cost,
                                    -ac.option_index,
                                    -ac.action_index,
                                ),
                            )
                            break
                assert chosen_act is not None
                if self.schedule == "round_robin":
                    state.memory["global_rr_cursor"] = chosen_act.bucket_index
                state.memory["thresholds"] = chosen_act.option.thresholds
                return Proposal((chosen_act.action,), chosen_act.plan.name, chosen_act.plan)

            if self.schedule == "gain_over_cost":
                ordered_cands = sorted(
                    improving_acts,
                    key=lambda ac: (
                        priority(ac),
                        ac.plan.step_gain,
                        -ac.plan.step_cost,
                        -ac.bucket_index,
                        -ac.option_index,
                        -ac.action_index,
                    ),
                    reverse=True,
                )
            else:
                ordered_cands = []
                for p_idx in self._ordered_bucket_indices(state):
                    b_acts = [ac for ac in improving_acts if ac.bucket_index == p_idx]
                    ordered_cands.extend(
                        sorted(
                            b_acts,
                            key=lambda ac: (
                                priority(ac),
                                ac.plan.step_gain,
                                -ac.plan.step_cost,
                                -ac.option_index,
                                -ac.action_index,
                            ),
                            reverse=True,
                        )
                    )
            selected_cands: list[_ActionCandidate] = []
            seen_keys: set[str] = set()
            touched_cids: set[str] = set()
            rem_avail = state.available
            used_pair_spend: dict[tuple[str, str], float] = {}
            lead_thresholds = None
            for ac in ordered_cands:
                if len(selected_cands) >= wave_cap:
                    break
                act = ac.action
                if act.key in seen_keys:
                    continue
                if act.kind != "S4" and touched_cids.intersection(act.members):
                    continue
                if selected_cands and ac.option.thresholds != lead_thresholds:
                    continue
                res = gate_feas.check(act, state, catalog, contract, available=rem_avail)
                if not res.feasible:
                    continue
                if self.enforce_upgrade_break_even and act.kind == "S0":
                    cid = act.members[0]
                    d_cur = state.decisions[cid]
                    if d_cur.source == "S0" and len(d_cur.dependencies) == 1:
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
                if not selected_cands:
                    lead_thresholds = ac.option.thresholds
                selected_cands.append(ac)
                seen_keys.add(act.key)
                if act.kind != "S4":
                    touched_cids.update(act.members)
                rem_avail -= res.immediate_cost + res.commit_cost
            assert selected_cands
            lead = selected_cands[0]
            if self.schedule == "round_robin":
                state.memory["global_rr_cursor"] = lead.bucket_index
            state.memory["thresholds"] = lead.option.thresholds
            agg_plan = Plan(
                lead.plan.name if len(selected_cands) == 1 else f"batched/{lead.plan.name}",
                fsum(ac.plan.cost for ac in selected_cands),
                step_gain=fsum(ac.plan.step_gain or 0.0 for ac in selected_cands),
                step_cost=fsum(ac.plan.step_cost or ac.plan.cost for ac in selected_cands),
            )
            return Proposal(
                tuple(ac.action for ac in selected_cands),
                agg_plan.name,
                agg_plan,
            )

        has_local_forecaster = self.forecaster is not None and hasattr(self.forecaster, "estimate")
        state.memory["alternatives"] = tuple(e.plan for e in all_entries)
        if self.schedule == "gain_over_cost":
            status, chosen, plan = _select_budget_candidate(
                all_entries,
                stop_u,
                self.checker,
                state,
                contract,
                valuation_required=has_local_forecaster,
                allow_full_fit=len(state.partitions) == 1,
            )
            if status != "selected" or chosen is None:
                return Proposal(reason=status, estimate=plan)
            state.memory["thresholds"] = chosen.option.thresholds
            return batch(state, contract, chosen.exec_actions, plan.name, plan)

        valuation_active = has_local_forecaster or any(
            e.plan.step_gain is not None or e.plan.utility is not None for e in all_entries
        )
        if valuation_active:
            for e in all_entries:
                if _extract_plan_gain_and_cost(e.plan, stop_u) is None:
                    return Proposal(reason="unknown utility")

        last_stop_plan = None
        for p_idx in self._ordered_bucket_indices(state):
            b_entries = by_bucket.get(p_idx)
            if not b_entries:
                continue
            status, chosen, plan = _select_budget_candidate(
                b_entries,
                stop_u,
                self.checker,
                state,
                contract,
                valuation_required=valuation_active,
                allow_full_fit=False,
            )
            if status == "selected" and chosen is not None:
                if self.schedule == "round_robin":
                    state.memory["global_rr_cursor"] = chosen.bucket_index
                state.memory["thresholds"] = chosen.option.thresholds
                return batch(state, contract, chosen.exec_actions, plan.name, plan)
            if status == "unknown utility":
                return Proposal(reason="unknown utility")
            if status == "no positive gain":
                last_stop_plan = plan
        return Proposal(
            reason="no positive gain",
            estimate=last_stop_plan
            or Plan("immediate_stop", 0.0, stop_u, step_gain=0.0, step_cost=0.0),
        )
