"""Single query entry point for mixed, quota, information and baseline plans.

Programs are compared as complete policies. A calibrated program name cannot
manufacture an unavailable tier, a future observation, or permission to spend.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np

from system.contract.compiler import Contract, UnsupportedContract
from system.execution import pointwise
from system.execution.adaptive import Mode, Router, probe_freeze
from system.execution.learning import World
from system.execution.queues import Alternating, Lane
from system.execution.session import Session
from system.physical.menu import Mapping, Menu, compile_query, ns
from system.statistics.estimation import Model

from .blocks import Blocks
from .roster import execute_schedule, pack, uniform
from .selection import Decision, choose


@dataclass(frozen=True)
class Knowledge:
    mapping: Mapping
    settings: pointwise.Settings = field(default_factory=pointwise.Settings)
    model: Model | None = None
    laws: dict = field(default_factory=dict)
    worlds: tuple[World, ...] = ()
    source: str = "unspecified"


@dataclass(frozen=True)
class Program:
    name: str
    family: str
    tiers: tuple[int, ...]
    baseline: bool
    kind: str
    spec: object = None


class Optimizer:
    """Compile and compare complete programs. Never accepts labels or raw panels."""

    def __init__(
        self, contract: Contract, menu: Menu, knowledge: Knowledge, *, layout=None, score_options=()
    ):
        self.problem = p = compile_query(contract)
        self.menu = menu
        self.knowledge = knowledge
        knowledge.mapping.validate(p, menu)
        self.cap = ns(p.cap)
        self.layout = layout
        self._rosters = {}
        self._skeletons = {}
        self._held = {}
        self._lanes = {}
        self._scores = {}
        self._granted = None
        self.limits = {}
        self.programs = {}
        self._generate(score_options)

    def _add(self, name, family, tiers, baseline, kind, arg=None):
        dependencies = tuple(tiers)
        if name in self.programs or not set(dependencies) <= set(self.menu.tiers):
            raise ValueError("duplicate policy or disabled request")
        self.programs[name] = Program(name, family, dependencies, baseline, kind, arg)

    def _generate(self, score_options):
        p, m, k = self.problem, self.menu, self.knowledge
        ref = k.mapping.ref
        if not p.full:
            self._add("Stop", "Stop", (), True, "stop")
        if p.full and p.query.limit is not None:
            self.limits["queue"] = "full plus finite K requires a complete schedule"
        else:
            for b in pointwise.specs(p, m):
                if (b.adaptive and k.settings.prior is None) or (
                    b.cascade and b.tiers[0] not in k.settings.bands
                ):
                    self.limits[b.name] = "missing calibration"
                    continue
                self._add(b.name, b.family, b.tiers, True, "queue", b)
        if not p.full:
            for t in m.tiers:
                if p.contract.evidence == "any_direct" or t == ref:
                    self._add(f"ProbeFreeze/{t}", "ProbeFreeze", (t,), True, "probe", t)
        # Menu membership depends on availability, not on which tiers were
        # reached on a particular calibration trajectory.
        if p.contract.coverage != "reference_full":
            for t in m.tiers:
                for u in m.tiers:
                    if u != t and p.contract.evidence == "any_direct":
                        for order in ("lexical", "random"):
                            self._add(
                                f"Stripe/{order}/{t}{u}", "Stripe", (t, u), False, "stripe", order
                            )
        fitted = k.model is not None and (p.contract.coverage != "reference_full" or ref in m.tiers)
        grouping = fitted and bool(m.groups and m.groups.members and k.model.groups) and p.may_close
        effects = bool(
            fitted
            and m.entities
            and k.model.entities is not None
            and k.model.entities.entity_variance > 0
        )
        learning = bool(k.worlds) and not p.full and p.contract.risk == "expected"
        anchors = learning and ref in m.tiers and ns(p.query.budgets.tune) > 0
        if not grouping:
            self.limits["reductions"] = "coverage, native group or calibrated shape unavailable"
        if not effects:
            self.limits["feedback"] = "no compatible entity law with positive estimated covariance"
        if not anchors:
            self.limits["anchors"] = "no reference, tune permission, or supported information model"
        if fitted:
            for c in k.model.chains:
                if (
                    c.high is None
                    or not set(c.tiers) <= set(m.tiers)
                    or not p.can_finish_block("S0", m.tier_names[c.low])
                ):
                    continue
                if p.minimize and c.band.name not in ("fitted", "risk0.5"):
                    continue
                if not p.minimize and c.band.name not in ("risk0.5", "risk0.75"):
                    continue
                self._add("Capped/" + c.name, "Capped", c.tiers, True, "conditional", c)
            for groups in [False, True] if grouping else [False]:
                for ratio in (1.0, 0.5) if p.minimize and p.full else (1.0,):
                    self._add(
                        f"Mixed/{'group' if groups else 'direct'}/{ratio:g}",
                        "Mixed",
                        m.tiers,
                        False,
                        "mix",
                        (groups, ratio),
                    )
        if not p.full and (fitted or learning):
            modes = []
            if fitted:
                modes.append(("slots", Mode()))
                if effects:
                    modes.append(("entity", Mode(entity=True)))
                if grouping:
                    modes.append(("hybrid", Mode(entity=effects, reductions=True)))
            if learning:
                modes.append(("reuse", Mode(entity=effects, reductions=grouping, learn=True)))
                if anchors:
                    modes.append(
                        (
                            "value",
                            Mode(entity=effects, reductions=grouping, learn=True, anchors=True),
                        )
                    )
            for name, mode in modes:
                self._add("Adaptive/" + name, "Adaptive", m.tiers, False, "adaptive", mode)
        if not score_options:
            self.limits["S4"] = "no authorized, registered score menu"
        for option in score_options:
            if not set(option.tiers) <= set(m.tiers):
                self.limits[option.name] = "disabled scoring or repair tier"
                continue
            option.validate(p, m)
            self._add(option.name, "S4", option.tiers, False, "score", option)
            self._scores[option.name] = option

    @cached_property
    def blocks(self):
        if self.knowledge.model is None:
            return None
        return Blocks(self.problem, self.menu, self.knowledge.model, self.layout)

    def _order_lane(self, seed, order, tier, start=None):
        key = seed, order, tier, start
        if key not in self._lanes:
            ids = self.menu.order(seed, order)
            if start is not None:
                ids = ids[start::2]
            self._lanes[key] = Lane.build(self.menu, tier, ids)
        return self._lanes[key]

    def _stripe(self, arm, seed):
        a, b = arm.tiers
        return Alternating.build(
            self._order_lane(seed, arm.spec, a, 0), self._order_lane(seed, arm.spec, b, 1)
        ).fit(self.cap)

    def _schedule(self, arm, seed):
        if arm.kind == "conditional":
            c = arm.spec
            lane = self._order_lane(seed, "lexical", c.low)
            if self.problem.full:
                ids = lane.ids
            else:
                # A fixed, capped second stage. Prices select the affordable
                # low prefix. No trigger may preempt the first stage.
                ids = lane.fit(self.cap // 2).ids
            key = seed, c.low, len(ids)
            if key not in self._skeletons:
                self._skeletons[key] = uniform(self.menu, c, ids)
            from dataclasses import replace

            return replace(self._skeletons[key], reviews=(c,))
        groups, ratio = arm.spec
        if arm.name not in self._rosters:
            target = self.problem.query.epsilon_ref
            if self.problem.full:
                target = (target or 0) * ratio
            else:
                target = self.cap
            self._rosters[arm.name] = self.blocks.solve(
                allow_group=groups, target=target, full=self.problem.full
            )
        key = seed, arm.name
        if key not in self._skeletons:
            self._skeletons[key] = pack(self.blocks, self._rosters[arm.name], self.menu.ranks[seed])
        return self._skeletons[key]

    def reserve(self, name, seed):
        arm = self.programs[name]
        if seed not in self.menu.ranks:
            raise ValueError("missing public tie order")
        key = name, seed
        if key not in self._held:
            hold = 0
            if arm.kind == "score":
                hold = arm.spec.reserve(self.problem, self.menu)
            elif self.problem.full:
                if arm.kind == "queue":
                    hold = pointwise.reserve_pointwise(self.menu, seed, arm.spec)
                elif arm.kind in ("conditional", "mix"):
                    hold = self._schedule(arm, seed).hold
                elif arm.kind == "stripe":
                    a, b = arm.tiers
                    hold = sum(
                        int(self._order_lane(seed, arm.spec, t, i).table.costs[-1])
                        for i, t in enumerate((a, b))
                    )
                else:
                    raise ValueError("missing completion reserve")
            self._held[key] = hold
        return self._held[key]

    def select(self, estimates=None, *, seeds, score_keys=None):
        """Bind the selected arm to this query, declared seed set and licensed forecast.

        Absence of a learned estimate invokes the caller-supplied worlds, only
        in the supported prior-only domain. Pass an empty mapping to request
        a physical feasibility check with no statistical assumptions.
        """
        self._granted = None
        seeds = tuple(seeds)
        if not seeds or len(set(seeds)) != len(seeds) or not set(seeds) <= self.menu.ranks.keys():
            raise ValueError("empty or duplicate seed list")
        if estimates is None:
            from .prior import prior_estimates

            estimates = prior_estimates(self, seeds) if self.knowledge.worlds else {}
        excluded = {}
        for name in self.programs:
            if (
                name in self._scores
                and (score_keys or {}).get(name) != self._scores[name].policy_key
            ):
                excluded[name] = "missing or mismatched S4 calibration registration"
                continue
            if name in estimates and any(self.reserve(name, s) > self.cap for s in seeds):
                excluded[name] = "insufficient completion reserve"
        d = choose(self.problem, self.menu.n, self.programs.values(), estimates, excluded)
        if d.selected:
            self._granted = (deepcopy(d), seeds)
            return d
        # Physical lower bound uses each row's cheapest simultaneous tariff.
        # Logical coverage can close members, so this test is only for direct obligations.
        if self.problem.contract.coverage in ("direct_full", "reference_full"):
            costs = [
                v.min(axis=1)
                for t, v in self.menu.costs.items()
                if self.problem.can_finish_block("S0", self.menu.tier_names[t])
            ]
            if not costs or sum(map(int, np.minimum.reduce(costs))) > self.cap:
                return Decision(
                    d.baseline,
                    d.selected,
                    d.families,
                    d.blocked,
                    d.forecasts,
                    "infeasible_direct_cost",
                )
        return d

    def execute(self, decision: Decision, seed, backend, *, score_readers=None):
        if not decision.selected:
            raise UnsupportedContract("no qualified strategy for this query")
        if not self._granted or self._granted[0] != decision or seed not in self._granted[1]:
            raise ValueError("stale decision or unregistered execution seed")
        name = decision.selected
        if name in decision.blocked:
            raise ValueError("blocked program")
        return self.run(
            name, seed, backend, forecast=decision.forecasts.get(name), score_readers=score_readers
        )

    def optimize(
        self, seed, backend, *, estimates=None, seeds=None, score_keys=None, score_readers=None
    ):
        """One online entry. Unresolved queries return a decision and no dispatch."""
        decision = self.select(
            estimates, seeds=(seed,) if seeds is None else seeds, score_keys=score_keys
        )
        if not decision.selected:
            return decision, None
        return decision, self.execute(decision, seed, backend, score_readers=score_readers)

    def run(self, name, seed, backend, *, calibration=False, forecast=None, score_readers=None):
        """One complete execution. The comparison host can also run an individual arm."""
        arm = self.programs[name]
        p = self.problem
        if p.query.has_floor and not calibration and (forecast is None or p.margin(forecast) < 0):
            raise ValueError("missing ex ante quality clearance")
        if self.reserve(name, seed) > self.cap:
            raise ValueError("insufficient completion reserve")
        if arm.kind == "score":
            return arm.spec.execute(
                p,
                self.menu,
                read=(score_readers or {})[name],
                forecast=forecast,
                calibration=calibration,
            )
        session = Session(p, self.menu, self.knowledge.mapping, seed, backend)
        if arm.kind == "queue":
            stop = pointwise.run_pointwise(session, arm.spec, self.knowledge.settings)
        elif arm.kind == "stop":
            stop = "authorized_empty"
        elif arm.kind == "probe":
            stop = probe_freeze(session, arm.spec)
        elif arm.kind == "stripe":
            schedule = self._stripe(arm, seed)
            schedule.verify(self.menu, self.cap)
            for part in schedule.parts:
                for ids in part.batches():
                    session.dispatch(part.tier, ids)
            stop = "ordered_prefix"
        elif arm.kind in ("conditional", "mix"):
            stop = execute_schedule(session, self._schedule(arm, seed))
        elif arm.kind == "adaptive":
            stop = Router(
                session, arm.spec, self.blocks, self.knowledge.laws, self.knowledge.worlds
            ).run()
        else:
            raise ValueError("unknown program")
        return session.finish(stop, forecast, calibration=calibration)
