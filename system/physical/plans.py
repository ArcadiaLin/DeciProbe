"""Complete queues and final result projection, independent of the execution host."""

from __future__ import annotations

from collections import defaultdict, deque

from system.contract.compiler import Problem

from .batching import ordered_batches
from .quality import Plan
from .waves import Prices, quote_wave


def _batches(plan: Plan, prices: Prices, rank):
    """DP for each known S0 queue. Group waves leave at most 64 checks outstanding."""
    queues = defaultdict(list)
    seen = set()
    for offer in plan.offers:
        a = offer.action
        if seen.intersection(a.members):
            raise ValueError("overlapping full plan")
        seen.update(a.members)
        queues[a.kind, a.tier].append(offer)
    if seen != set(rank):
        raise ValueError("incomplete full plan")
    for (kind, _), offers in sorted(queues.items()):
        offers.sort(key=lambda o: min(rank[c] for c in o.action.members))
        if kind == "S0":
            batch = ordered_batches((a.action for a in offers), prices, plan.reserve)
            if batch.count != len(offers):
                raise ValueError("unfunded scan")
            start = 0
            for w in batch.widths:
                yield quote_wave(tuple(offers[start : start + w]), prices)
                start += w
        else:
            current = []
            n = 0
            for a in offers:
                if n + len(a.verify) > 64:
                    yield quote_wave(tuple(current), prices)
                    current, n = [], 0
                current.append(a)
                n += len(a.verify)
            if current:
                yield quote_wave(tuple(current), prices)


class FullQueue:
    def __init__(self, problem: Problem, plan: Plan, prices: Prices, rank):
        problem.require_additive()
        if (
            not problem.minimize
            or plan.reserve > problem.cap
            or problem.margin(plan.loss) < 0
            or any(not problem.can_finish_block(o.action.kind, o.action.tier) for o in plan.offers)
        ):
            raise ValueError("unapproved full plan")
        self.queue = deque(_batches(plan, prices, rank))
        self.suffix = [0.0]
        for wave in reversed(self.queue):
            self.suffix.append(wave.reserve + self.suffix[-1])
        if self.suffix[-1] > problem.cap:
            raise ValueError("unfunded full schedule")

    def take(self, room):
        held = self.suffix.pop()
        # The execution host independently checks the actual new wave before dispatch.
        if held > room + 1e-9:
            raise ValueError("lost completion reserve")
        return (self.queue.popleft() if self.queue else None), held


def freeze(problem: Problem, decisions, *, pending=False, failed=False, expected_loss=None):
    """Project the host's paid evidence into a result before any offline evaluation."""
    evidence = {cid: (d["best"], d["p"]) for cid, d in decisions.items() if d["status"] == "judged"}
    closed = [c for c, d in decisions.items() if d["status"] == "closed"]
    if not problem.may_finish(
        decisions,
        {c: t for c, (t, _) in evidence.items()},
        closed,
        pending=pending,
        failed=failed,
        expected_loss=expected_loss,
    ):
        raise ValueError("cannot finish under the compiled obligations")
    return problem.admit(evidence)
