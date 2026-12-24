"""Bind pure V3 plans to the V2 engine. Only revealed queues may be batched."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict

from system.v2.controller import Proposal
from system.v2.layer2 import Request
from system.v2.policies import BandCascadePolicy, FixedTierPolicy
from system.v3.batching import ordered_batches
from system.v3.contract import Problem
from system.v3.physical import FullQueue
from system.v3.waves import Prices, WaveProgram


class OrderedPolicy:
    """Optimal cuts for a fixed S0 order or each *revealed* stage of a fixed band.

    The second stage has no queue until the entire first stage has been paid.
    Neither DP is an optimal stopping or cascade theorem.
    """

    def __init__(self, base: FixedTierPolicy | BandCascadePolicy, prices: Prices):
        if isinstance(base, BandCascadePolicy) and base.interleave:
            raise ValueError("interleaved queues depend on future evidence")
        self.name = "B_opt_batch_" + base.name
        self.base = base
        self.prices = prices
        self.stages = []
        self.queue = deque()
        self.exhausted = False

    def _stage(self, engine):
        if not self.stages:
            scan = self.base if isinstance(self.base, FixedTierPolicy) else self.base.scan
            ids = scan._next(engine, len(engine.cands))
            tier, purpose = scan.tier, "scan"
        elif isinstance(self.base, BandCascadePolicy) and len(self.stages) == 1:
            ids = self.base._band_items(engine)
            tier, purpose = self.base.high, "upgrade"
        else:
            return
        room = engine.ledger.available("exec")
        actions = [engine.point[tier, c] for c in ids]
        plan = ordered_batches(actions, self.prices, room)
        self.stages.append(asdict(plan) | {"length": len(ids), "purpose": purpose})
        self.exhausted = plan.count < len(ids)
        at = 0
        for w in plan.widths:
            self.queue.append((actions[at : at + w], purpose))
            at += w

    def propose(self, engine, rec):
        if engine.contract.limit is not None:
            raise ValueError("this fixed queue requires unbounded cardinality")
        if not self.queue and not self.exhausted:
            self._stage(engine)
        if not self.queue:
            return Proposal(stop="prefix_cap" if self.exhausted else "domain_exhausted")
        actions, purpose = self.queue.popleft()
        rec["phase"] = purpose
        return Proposal(
            [
                Request(a, purpose, predicted=self.prices(a, len(actions)), reason=self.name)
                for a in actions
            ],
            len(actions),
        )


class ContractPolicy:
    """Do not admit new work until all same-tier checks have settled."""

    def __init__(self, name: str, problem: Problem, prices: Prices, *, offers=(), plan=None):
        problem.require_additive()
        if problem.minimize != (plan is not None) or (plan is not None and offers):
            raise ValueError("need either a complete plan or a marginal menu")
        self.name = name
        self.problem = problem
        self.prices = prices
        self.plan = plan
        self.offers = offers
        self.router = None
        self.diagnostics = {}

    def propose(self, engine, rec):
        if engine.contract != self.problem.query:
            raise ValueError("execution contract differs from the optimization problem")
        if engine.obligations:
            rec["phase"] = "verification"
            return Proposal()
        rec["phase"] = self.name
        room = engine.ledger.available("exec")
        if self.router is None:
            if self.plan is not None:
                self.router = FullQueue(self.problem, self.plan, self.prices, engine.perm_pos)
                self.diagnostics["schedule_hold"] = self.router.suffix[-1]
            else:
                self.router = WaveProgram(
                    self.offers, self.prices, engine.perm_pos, room, problem=self.problem
                )
                self.diagnostics["price"] = self.router.initial.price
                if self.router.replacement is not None:
                    self.diagnostics["replacement"] = asdict(self.router.replacement)
        if self.plan is not None:
            wave, held = self.router.take(room)
        else:
            wave = self.router.next(room)
            held = wave.reserve if wave else 0.0
        if not wave:
            return Proposal(stop="coverage_plan_exhausted" if self.plan else "no_positive_wave")
        reqs = []
        for offer in wave.offers:
            a = offer.action
            if a.key not in engine.actions or not all(engine.scan_available(c) for c in a.members):
                raise ValueError("stale or unavailable action")
            reqs.append(
                Request(
                    a,
                    "group" if offer.verify else "scan",
                    fresh=tuple(range(len(offer.verify))),
                    gain=offer.gain,
                    predicted=self.prices(a, len(wave.offers)),
                    reason=self.name,
                )
            )
        return Proposal(
            reqs,
            len(reqs),
            diag={"reserve": wave.reserve, "completion_hold": held, "predicted": wave.predicted},
        )
