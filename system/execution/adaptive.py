"""Reprice competing programs after paid observations, without a workload switch."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from system.statistics.response import Effects, tier_rates

from .competition import Round
from .learning import Learner
from .queues import Lane
from .session import Session


@dataclass(frozen=True)
class Mode:
    entity: bool = False
    reductions: bool = False
    learn: bool = False
    anchors: bool = False


def _confirmed(s):
    k = s.problem.query.limit
    return k is not None and np.count_nonzero((s.tiers == s.mapping.ref) & (s.scores == 1)) >= k


def probe_freeze(s: Session, tier: int):
    """A separate, deployable sample-then-freeze comparator.

    Use one paid, stratified production wave, then commit to a scan direction.
    All its results remain eligible. It has no held-out label access.
    """
    if s.problem.full or tier not in s.menu.tiers:
        raise ValueError("not a best-effort probe")
    if _confirmed(s):
        return "reference_saturated"
    m = s.menu
    halves = m.lexical > np.median(m.lexical)
    rows = m.order(s.seed, "random")
    # Preserve uniform within-half order. Equal scores never cross halves.
    lo, hi = rows[~halves[rows]], rows[halves[rows]]
    pairs = min(len(lo), len(hi), 32)
    prefix = np.concatenate(
        (
            np.column_stack((lo[:pairs], hi[:pairs])).ravel(),
            lo[pairs : pairs + 64],
            hi[pairs : pairs + 64],
        )
    )[:64]
    first = Lane.build(m, tier, prefix).fit(s.available)
    if not len(first.ids):
        return "probe_unfunded"
    for ids in first.batches():
        s.dispatch(tier, ids, "probe")
    values = []
    for half in (False, True):
        ids = first.ids[halves[first.ids] == half]
        q = s.problem.query
        p = s.scores[ids]
        values.append(float(np.maximum(q.A * p - q.F * (1 - p), 0).mean()) if len(ids) else None)
    direction = "random"
    if None not in values and values[0] != values[1]:
        direction = "lexical" if values[1] > values[0] else "reverse"
    s.log("freeze_order", direction=direction, means=values)
    queue = m.order(s.seed, direction)
    plan = Lane.build(m, tier, queue[s.fresh[queue]]).fit(s.available)
    for ids in plan.batches():
        if _confirmed(s):
            return "reference_saturated"
        s.dispatch(tier, ids)
    return "frozen_prefix_exhausted"


def _group_lists(blocks, rank):
    # Keep the best plain group route per original block under its public
    # density. Optional upgrades compete again after same-tier verification.
    plans = []
    for parts in blocks.groups.values():
        for opt in parts:
            plain = np.array([i for i, c in enumerate(opt.chains) if c.high is None], int)
            if not len(plain):
                continue
            best = plain[np.argmax((opt.gain[plain] / opt.price[plain]), axis=0)]
            for i in np.unique(best):
                t, kind = opt.chains[i].low, opt.kinds[i]
                which = np.flatnonzero((best == i) & (opt.gain[i] > 0))
                if not len(which):
                    continue
                ids = opt.ids[which]
                members = opt.members[which]
                col = 64 // members.shape[1] - 1
                future = opt.price[i, which] - blocks.menu.groups.costs[t, kind][ids, col]
                plans.append(
                    (
                        t,
                        kind,
                        ids,
                        members,
                        opt.accepts[i, which],
                        opt.gain[i, which],
                        future,
                        rank[members].min(axis=1),
                    )
                )
    return plans


class Router:
    """All proposals share one balance, one membership state and one quota."""

    def __init__(self, s, mode, blocks, laws, worlds):
        self.s = s
        self.mode = mode
        self.laws = laws
        self.model = blocks.model if blocks else None
        self.predictor = None
        self.ranks = s.menu.ranks[s.seed]
        self.group_plans = _group_lists(blocks, self.ranks) if mode.reductions else ()
        self.static = {}
        self.effects = None
        if blocks:
            for i, c in enumerate(blocks.direct.chains):
                if c.high is None:
                    self.static[c.low] = (blocks.direct.accepts[i], blocks.direct.gain[i])
        if mode.entity:
            self.effects = Effects(s.menu, self.model.entities)
            self.base, self.rates = tier_rates(s.menu, self.model.entities)
        if mode.learn:
            self.predictor = Learner(s, worlds, allow_policy_floor=True)
        self.posterior = None
        self.steps = 0
        self.previous = None

    def settle(self, ids):
        s = self.s
        if self.predictor:
            self.predictor.observe()
            if self.posterior is not None and not self.predictor.supported():
                self.posterior = None
                s.log("support_lost", fallback="static" if self.static else "stop")
        if self.effects is not None and len(ids):
            self.effects.update(int(s.tiers[ids[0]]), ids, s.scores[ids])

    def information(self):
        s = self.s
        # Allow posterior revisions early, then amortize planning. The ledger
        # and score evidence continue to update on every wave.
        scheduled = self.steps <= 2 or self.steps % 8 == 0
        # Retain a newly supported MAP fit even on the final paid review.
        # Unscheduled refreshes cannot bring forward another purchase.
        paired = bool(
            s.waves and s.waves[-1].purpose == "upgrade" and s.waves[-1].tier == s.mapping.ref
        )
        if not self.predictor or not (scheduled or paired):
            return
        while True:
            p = self.predictor.propose(
                allow_anchor=scheduled and self.mode.anchors and self.steps > 0
            )
            d = p.decision
            s.log(
                "information",
                tier=p.tier,
                direction=p.direction,
                reason=d.reason,
                expected=float(d.action_value) if d.action_value is not None else None,
                gain=float(d.gain) if d.gain is not None else None,
                information_gain=p.information_gain,
                map_ready=bool(p.map_ready),
                stop_suggested=bool(p.stop),
                weights=p.weights,
                anchor=p.anchor,
                probes=[
                    (a.name, float(a.value) if a.value is not None else None, a.cost, a.reason)
                    for a in d.probes
                ],
            )
            if not p.supported:
                self.posterior = None
                return
            if p.mapping != s.mapping:
                s.recalibrate(p.mapping)
                if self.effects is not None:
                    for t in s.menu.tiers:
                        ids = np.flatnonzero(s.tiers == t)
                        if len(ids):
                            self.effects.update(t, ids, s.scores[ids])
            self.posterior = p
            if p.anchor is None:
                return
            ids = np.array([p.anchor])
            s.dispatch(s.mapping.ref, ids, "anchor")
            self.settle(ids)
            if _confirmed(s):
                return

    def proposals(self):
        s = self.s
        live = Round(s)
        m = s.menu
        rank = self.ranks
        fresh = s.fresh
        ids = np.flatnonzero(fresh)
        correction = self.effects.correction() if self.effects is not None else None
        if self.posterior is not None:
            orientation = self.posterior.direction or "random"
            rank = self.predictor.orders[orientation].argsort()
        elif self.predictor and not self.static:
            return live
        for t in m.tiers:
            if s.problem.contract.evidence == "reference_only" and t != s.mapping.ref:
                continue
            if self.posterior is not None:
                rate, gain = self.posterior.accept[t], self.posterior.gain[t]
                if correction is not None:
                    r0, r1, g0, g1 = self.rates[t]
                    rate = np.clip(rate + correction * (r1 - r0), 0.0, 1.0)
                    gain = np.minimum(rate * live.q.A, gain + correction * (g1 - g0))
            elif correction is not None:
                prior = np.clip(self.base + correction, 0.0, 1.0)
                r0, r1, g0, g1 = self.rates[t]
                rate = (1 - prior) * r0 + prior * r1
                gain = (1 - prior) * g0 + prior * g1
            else:
                rate, gain = self.static[t]
            merit = (gain[ids] - rate[ids] * live.mu) / m.costs[t][ids, 63]
            live.direct(t, ids, rate[ids], gain[ids], merit, rank)
        for t, kind, groups, members, rate, gain, price, ties in self.group_plans:
            ready = fresh[members].all(axis=1)
            live.group(
                t,
                kind,
                groups[ready],
                members[ready],
                rate[ready],
                gain[ready],
                price[ready],
                ties[ready],
            )
        if self.steps:
            live.reviews(self.laws, correction)
        return live

    def run(self):
        s = self.s
        if s.problem.full:
            raise ValueError("no full reserve in a rolling market")
        displaced = 0
        last = set()
        switches = 0
        while True:
            if _confirmed(s):
                reason = "reference_saturated"
                break
            self.information()
            if _confirmed(s):
                reason = "reference_saturated"
                break
            live = self.proposals()
            bid = live.best
            if bid is None:
                reason = "no_positive_funded_bid" if live.funded else "no_offered_prefix"
                if self.predictor and self.posterior is None and not self.static:
                    reason = "missing_policy_support"
                break
            s.log(
                "decision",
                bids=live.bids,
                mu=float(live.mu),
                expected_gain=bid.gross,
                estimated_ns=bid.price,
                reserve=bid.hold,
                source=bid.purpose,
                tier=int(bid.tier),
            )
            if self.previous is not None and self.previous != bid.tier:
                switches += 1
            self.previous = bid.tier
            if bid.kind == "S0":
                s.dispatch(bid.tier, bid.ids, bid.purpose)
                ids = bid.ids
            else:
                ids = s.check_groups(bid.kind, bid.tier, bid.ids)
            self.settle(ids)
            self.steps += 1
            if s.problem.query.limit is not None:
                current = set(s.admitted().tolist())
                displaced += len(last - current)
                last = current
        s.log("routing", steps=self.steps, tier_changes=switches, removals=displaced)
        return reason
