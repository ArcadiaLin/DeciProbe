"""Policies receive public specifications and paid history only. All mutable state is per run."""

import hashlib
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
) -> tuple[list[_BucketCandidate], bool, bool]:
    scope = set(part)
    candidates: list[_BucketCandidate] = []
    had_covered = False
    had_missing_floor = False

    has_local_or_global_forecaster = forecaster is not None and (
        hasattr(forecaster, "estimate") or hasattr(forecaster, "estimate_global")
    )

    def note_floor_gap(opt: Option) -> None:
        nonlocal had_missing_floor
        if contract.has_floor:
            val = opt.paired_delta if contract.epsilon is not None else opt.utility
            if val is None and not has_local_or_global_forecaster:
                had_missing_floor = True

    for j, opt in enumerate(options):
        if any((opt.tier, x) not in catalog.point for x in current):
            continue
        all_actions = []
        exec_actions = []
        used = set()
        groups = catalog.groups.get((opt.tier, opt.structure, opt.k), ())
        fraction = opt.fallback_probability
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
            scoped_groups = [g for g in groups if scope.issuperset(g.members)]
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
        res_s0 = [catalog.point[opt.tier, x] for x in part if x in current and x not in used]
        all_actions.extend(res_s0)
        exec_s0 = [a for a in res_s0 if gate_feas.check(a, state, catalog, contract).feasible]
        if opt.structure == "S0":
            if not exec_s0:
                note_floor_gap(opt)
                continue
            exec_actions.extend(exec_s0)
        else:
            exec_actions.extend(exec_s0)
        predictor = predictor_override or ConditionalCost(fraction)
        cost = fsum(predictor.estimate_incremental(a, state, catalog) for a in all_actions)
        if opt.structure == "S4":
            cost += fraction * fsum(catalog.estimate(catalog.point[opt.tier, x]) for x in used)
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
        domain = [
            cid
            for cid, d in state.decisions.items()
            if d.source != "rule"
            and (low_tier, cid) in catalog.point
            and (high_tier, cid) in catalog.point
        ]
        if not domain:
            return 0.0
        c_low = fsum(catalog.price(catalog.point[low_tier, cid]) for cid in domain)
        c_high = fsum(catalog.price(catalog.point[high_tier, cid]) for cid in domain)
        spent_up = fsum(
            catalog.price(catalog.point[high_tier, cid])
            for cid in domain
            if catalog.point[high_tier, cid].key in state.requested
            and catalog.point[low_tier, cid].key in state.requested
        )
        return max(0.0, (c_high - c_low) - spent_up)

    def propose_wave(self, state, catalog, contract):
        options = _resolve_options(self.options, catalog)
        remaining = {x for x, d in state.decisions.items() if d.source == "prior"}
        upgrades = {}
        pair_caps: dict[tuple[str, str], float] = {}
        if self.upgrade_order and (not contract.has_floor or self.forecaster is not None):
            ranks = {t: j for j, t in enumerate(self.upgrade_order)}
            for i, d in state.decisions.items():
                if d.source != "S0":
                    continue
                prev = catalog.actions[d.dependencies[0]].tier
                if prev not in ranks:
                    continue
                for j, opt in enumerate(options):
                    if opt.structure != "S0" or ranks.get(opt.tier, -1) <= ranks[prev]:
                        continue
                    p = catalog.point.get((opt.tier, i))
                    if p and p.key not in state.requested:
                        if self.enforce_upgrade_break_even:
                            cap = pair_caps.get((prev, opt.tier))
                            if cap is None:
                                cap = self._pair_upgrade_allowance(prev, opt.tier, state, catalog)
                                pair_caps[prev, opt.tier] = cap
                            if catalog.estimate(p) >= cap - 1e-12:
                                continue
                        upgrades.setdefault(j, {})[i] = p
        if not remaining and not upgrades:
            return Proposal(reason="complete")
        active_parts = [
            (b_idx, bucket, part, remaining.intersection(part))
            for b_idx, (bucket, part) in enumerate(state.partitions.items())
            if remaining.intersection(part) or upgrades
        ]
        if not active_parts:
            return Proposal(reason="no coverage")

        gate_feas = self.feasibility or getattr(state, "feasibility", None) or ActionFeasibility()
        by_bucket: dict[int, list[_BucketCandidate]] = {}
        all_entries: list[_BucketCandidate] = []
        any_covered = False
        any_missing_floor = False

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
            )
            for j, choices in upgrades.items():
                acts = tuple(choices[i] for i in part if i in choices)
                any_covered |= bool(acts)
                acts = tuple(
                    p for p in acts if gate_feas.check(p, state, catalog, contract).feasible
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
                    opt = options[j]
                    plan = Plan(
                        f"{bucket}/{j}/{opt.tier}/upgrade", fsum(catalog.estimate(p) for p in acts)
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
            missing_val = False
            for e in all_entries:
                for a_idx, act in enumerate(e.exec_actions[: self.shortlist]):
                    p_name = f"{e.plan.name}/{act.key}"
                    if hasattr(self.valuer, "estimate_option"):
                        est = self.valuer.estimate_option(act, e.option, state, catalog, contract)
                    else:
                        est = self.valuer.estimate_step(act, state, catalog, contract)
                    if est is None:
                        missing_val = True
                        est_c = catalog.estimate(act)
                        action_plans.append(Plan(p_name, est_c, step_gain=None, step_cost=est_c))
                        continue
                    s_gain, s_cost = est
                    if not isfinite(s_gain) or not isfinite(s_cost) or s_cost < 0:
                        missing_val = True
                        est_c = catalog.estimate(act)
                        action_plans.append(Plan(p_name, est_c))
                        continue
                    a_plan = Plan(
                        p_name, float(s_cost), step_gain=float(s_gain), step_cost=float(s_cost)
                    )
                    action_plans.append(a_plan)
                    action_cands.append(
                        _ActionCandidate(
                            e.bucket_index, e.option_index, a_idx, e.option, act, a_plan
                        )
                    )
            state.memory["alternatives"] = tuple(action_plans)
            if missing_val:
                return Proposal(reason="unknown utility")
            improving_acts = [ac for ac in action_cands if ac.plan.step_gain > 1e-15]
            if not improving_acts:
                return Proposal(
                    reason="no positive gain",
                    estimate=Plan("immediate_stop", 0.0, stop_u, step_gain=0.0, step_cost=0.0),
                )

            def priority(ac):
                if getattr(self.valuer, "mode", None) == "risk":
                    return ac.plan.step_gain
                return ac.plan.step_gain / max(ac.plan.step_cost, 1e-12)

            wave_cap = (
                contract.wave_size
                if self.max_actions_per_wave is None
                else min(int(self.max_actions_per_wave), contract.wave_size)
            )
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
