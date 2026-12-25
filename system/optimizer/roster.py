"""Schedules a mixed complete cover or a budgeted primal proposal.

First-stage groups keep all native members and settle verification before any
other action. Triggered reviews are optional, ranked and capped by the realized
balance after mandatory work. The quality estimate is for this whole policy.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from system.execution.queues import Lane
from system.execution.session import Session, cover_bound
from system.physical.menu import Menu
from system.statistics.estimation import Chain

from .blocks import Blocks, Roster


@dataclass(frozen=True)
class Primary:
    kind: str
    tier: int
    ids: np.ndarray
    reserve: int


@dataclass(frozen=True)
class Schedule:
    calls: tuple[Primary, ...]
    reviews: tuple[Chain, ...]
    route: np.ndarray
    hold: int


def _primary(menu, direct, groups):
    tasks = []
    for t, ids in sorted(direct.items()):
        if not len(ids):
            continue
        lane = Lane.build(menu, t, ids)
        for calls in lane.take(len(ids)).batches():
            tasks.append(Primary("S0", t, calls, int(menu.costs[t][calls, len(calls) - 1].sum())))
    for (kind, t), indices in sorted(groups.items()):
        members = menu.groups.members
        start = 0
        for j in range(len(indices)):
            end = j + 1
            if end < len(indices) and sum(len(members[g]) for g in indices[start : end + 1]) <= 64:
                continue
            ids = np.asarray(indices[start:end])
            checks = np.asarray([i for g in ids for i in members[g]])
            fee = int(menu.groups.costs[t, kind][ids, len(ids) - 1].sum())
            tasks.append(Primary(kind, t, ids, fee + cover_bound(menu.costs[t], checks)))
            start = end
    return tuple(tasks)


def pack(blocks: Blocks, roster: Roster, rank: np.ndarray) -> Schedule:
    menu = blocks.menu
    chains = blocks.direct.chains
    index = {chain: i for i, chain in enumerate(chains)}
    routing = roster.direct.copy()
    t0 = np.array([c.low for c in chains])
    direct = {}
    for t in menu.tiers:
        ids = np.flatnonzero((routing >= 0) & (t0[routing] == t))
        direct[t] = ids[np.argsort(rank[ids])]
    groups = defaultdict(list)
    for opts, selection in roster.groups:
        for j in np.flatnonzero(selection >= 0):
            c = opts.chains[selection[j]]
            g = int(opts.ids[j])
            groups[opts.kinds[selection[j]], c.low].append(g)
            routing[opts.members[j]] = index[c]
    for seq in groups.values():
        seq.sort(key=lambda g: min(rank[i] for i in menu.groups.members[g]))
    calls = _primary(menu, direct, groups)
    return Schedule(calls, chains, routing, sum(x.reserve for x in calls))


def uniform(menu: Menu, chain: Chain, ids: np.ndarray) -> Schedule:
    if not set(chain.tiers) <= set(menu.tiers):
        raise ValueError("unsupported review path")
    calls = _primary(menu, {chain.low: ids}, {})
    route = np.full(menu.n, -1, dtype=int)
    route[ids] = 0
    return Schedule(calls, (chain,), route, sum(x.reserve for x in calls))


def _reviews(s: Session, plan: Schedule, eligible):
    q = s.problem.query
    work = {}
    count = 0
    for j, c in enumerate(plan.reviews):
        if c.high is None:
            continue
        ids = np.flatnonzero((plan.route == j) & eligible)
        ids = ids[c.triggered(s.scores[ids])]
        if not len(ids):
            continue
        work.setdefault(c.high, []).append(ids)
        count += len(ids)

    # Sequence derived only from first-stage payments. Pareto estimates for
    # non-reference upgrades can be negative, so they still need cal selection.
    def order(t):
        ids = np.concatenate(work[t])
        p = s.scores[ids]
        merit = (
            q.A * p
            if s.problem.contract.evidence == "reference_only"
            else np.minimum(q.A * p, q.F * (1 - p))
        )
        merit /= s.menu.costs[t][ids, 63]
        ids = ids[np.lexsort((ids, -merit))]
        return -float(merit.max()), t, ids

    paid = 0
    for _, t, ids in sorted(order(k) for k in work):
        if not s.available:
            break
        for block in Lane.build(s.menu, t, ids).fit(s.available).batches():
            s.dispatch(t, block, "upgrade")
            paid += len(block)
    s.log("reviews", triggered=count, performed=paid, clipped=count - paid)


def execute_schedule(s: Session, plan: Schedule):
    if plan.hold > s.available and s.problem.full:
        raise ValueError("insufficient first-stage reserve")
    pending = plan.hold if s.problem.full else 0
    counts = Counter()
    for step in plan.calls:
        if s.problem.full:
            pending -= step.reserve
        ids = step.ids
        if step.reserve > s.available:
            if step.kind == "S0":
                for part in Lane.build(s.menu, step.tier, ids).fit(s.available).batches():
                    s.dispatch(step.tier, part)
                    counts[f"S0/{step.tier}"] += len(part)
                continue
            # A smaller last group wave may have a greater per-call price.
            for w in range(len(ids) - 1, 0, -1):
                part = ids[:w]
                members = np.array([i for g in part for i in s.menu.groups.members[g]])
                held = s.bill(step.tier, part, step.kind) + cover_bound(
                    s.menu.costs[step.tier], members
                )
                if held <= s.available:
                    ids = part
                    break
            else:
                continue
        if step.kind == "S0":
            s.dispatch(step.tier, ids, hold=pending)
        else:
            s.check_groups(step.kind, step.tier, ids, hold=pending)
        counts[f"{step.kind}/{step.tier}"] += len(ids)
    s.log("primary", hold=plan.hold, counts=dict(counts))
    _reviews(s, plan, s.tiers >= 0)
    return "complete_cover" if s.problem.full else "roster_complete"
