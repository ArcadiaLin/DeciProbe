"""Policies receive public specifications and paid history only. All mutable state is per run."""

import hashlib
from dataclasses import dataclass, field
from math import ceil, fsum, isfinite
from typing import Protocol

from ..contracts import Plan, Proposal
from .admission import ConstraintChecker, QueryConstraints
from .gates import ExistenceGate, SelectiveVerifyGate
from .voi import ActionFeasibility, ConditionalCost, CostPredictor, PlanForecaster


class WavePolicy(Protocol):
    def propose_wave(self, state, catalog, contract) -> Proposal: ...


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
                for g in state.assembler.assemble(ids, groups)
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
        options = tuple(Option(**o) if isinstance(o, dict) else o for o in self.options)
        if not options:
            options = tuple(Option(t) for t in catalog.rates) + tuple(
                Option(*key) for key in catalog.groups
            )
            if catalog.admissions.get("S4"):
                options += tuple(Option(t, "S4") for t in catalog.rates)
        remaining = {x for x, d in state.decisions.items() if d.source == "prior"}
        if not remaining:
            return Proposal(reason="complete")
        bucket, part = next(
            (b, ids) for b, ids in state.partitions.items() if remaining.intersection(ids)
        )
        scope = set(part)
        current = remaining.intersection(scope)
        gate_feas = self.feasibility or getattr(state, "feasibility", None) or ActionFeasibility()
        schedules = {}
        plans = []
        had_covered = False
        had_missing_floor = False

        def note_floor_gap(opt):
            nonlocal had_missing_floor
            if contract.has_floor:
                val = opt.paired_delta if contract.epsilon is not None else opt.utility
                if val is None and self.forecaster is None:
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
                    a
                    for a in atoms.values()
                    if gate_feas.check(a, state, catalog, contract).feasible
                ]
                if not exec_atoms:
                    note_floor_gap(opt)
                    continue
                exec_actions.extend(exec_atoms)
            elif opt.structure != "S0":
                sample = [
                    g for g in groups if g.key in catalog.paid and scope.issuperset(g.members)
                ]
                if sample:
                    baseline = fsum(
                        catalog.point[opt.tier, c].cost for a in sample for c in a.members
                    )
                    fb = fsum(_paid_group_fallback_cost(opt, a, state, catalog) for a in sample)
                    if baseline > 0:
                        if (fb + fsum(a.cost for a in sample)) / baseline >= self.exit_ratio:
                            continue
                        fraction = fb / baseline
                raw_groups = []
                exec_groups = []
                for a in state.assembler.assemble(current, groups):
                    if a.key in state.requested:
                        continue
                    res = gate_feas.check(a, state, catalog, contract)
                    if res.reason in ("already requested", "no residual"):
                        continue
                    if res.reason == "singleton or already open":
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
            predictor = self.predictor or ConditionalCost(fraction)
            cost = fsum(predictor.estimate_incremental(a, state, catalog) for a in all_actions)
            if opt.structure == "S4":
                cost += fraction * fsum(catalog.estimate(catalog.point[opt.tier, x]) for x in used)
            name = f"{bucket}/{j}/{opt.tier}/{opt.structure}/{opt.k}"
            plan = Plan(name, cost, opt.utility, opt.paired_delta, opt.step_gain, opt.step_cost)
            if self.forecaster is not None:
                plan = self.forecaster.estimate(plan, opt, state, catalog, contract)
                if plan.name != name:
                    raise ValueError("forecaster must preserve plan identity")
            plans.append(plan)
            schedules[name] = (opt, exec_actions)

        state.memory["alternatives"] = tuple(plans)
        stop_u = self._stop_baseline(state, catalog, contract)

        if contract.has_floor:
            selected = self.checker.select(plans, state, contract)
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
                if not had_covered:
                    return Proposal(reason="no coverage")
                return Proposal(reason="unknown utility" if unknown else "infeasible")
            opt, actions = schedules[selected.name]
            state.memory["thresholds"] = opt.thresholds
            return batch(state, contract, actions, selected.name, selected)

        if not plans:
            return Proposal(reason="budget exhausted" if had_covered else "no coverage")

        step_scored = [p for p in plans if p.step_gain is not None and isfinite(p.step_gain)]
        if step_scored:
            improving = [p for p in step_scored if p.step_gain > 1e-15]
            if not improving:
                return Proposal(
                    reason="no positive gain",
                    estimate=Plan("immediate_stop", 0.0, stop_u, step_gain=0.0, step_cost=0.0),
                )
            selected = max(
                improving,
                key=lambda p: (
                    p.step_gain / max(p.step_cost if p.step_cost is not None else p.cost, 1e-12),
                    p.step_gain,
                    -p.cost,
                ),
            )
            opt, actions = schedules[selected.name]
            state.memory["thresholds"] = opt.thresholds
            return batch(state, contract, actions, selected.name, selected)

        selected = self.checker.select(plans, state, contract)
        if selected is not None:
            if stop_u is not None and isfinite(stop_u) and selected.utility <= stop_u + 1e-15:
                return Proposal(
                    reason="no positive gain",
                    estimate=Plan("immediate_stop", 0.0, utility=stop_u),
                )
            opt, actions = schedules[selected.name]
            state.memory["thresholds"] = opt.thresholds
            return batch(state, contract, actions, selected.name, selected)

        scored = [p for p in plans if p.utility is not None and isfinite(p.utility)]
        if scored:
            if stop_u is None or not isfinite(stop_u):
                raise ValueError("tight-budget continuation valuation requires stop_utility")
            improving = [p for p in scored if p.utility > stop_u + 1e-15]
            if not improving:
                return Proposal(
                    reason="no positive gain",
                    estimate=Plan("immediate_stop", 0.0, utility=stop_u),
                )
            selected = max(
                improving,
                key=lambda p: (
                    (p.utility - stop_u) / max(p.cost, 1e-12),
                    p.utility - stop_u,
                    -p.cost,
                ),
            )
        else:
            selected = min(plans, key=lambda p: p.cost)
        opt, actions = schedules[selected.name]
        state.memory["thresholds"] = opt.thresholds
        return batch(state, contract, actions, selected.name, selected)
