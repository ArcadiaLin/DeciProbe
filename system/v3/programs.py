"""Finite programs over the public menu. Each wave contains one replay request."""

from __future__ import annotations

from dataclasses import dataclass

from .model import History, Task, charge


@dataclass(frozen=True)
class Program:
    """Follow the ordered keys, optionally followed by a fixed reference upgrade band."""

    name: str
    keys: tuple[str, ...]
    stop_when_full: bool = False
    band: tuple[float, float] | None = None

    def validate(self, task: Task, h: History) -> None:
        if not self.name or len(set(self.keys)) != len(self.keys) or set(self.keys) & set(h.used):
            raise ValueError("require a named program over distinct unspent requests")
        if self.band is not None:
            lo, hi = self.band
            if not 0 <= lo <= hi <= 1 or self.stop_when_full or h.receipts:
                raise ValueError("a two-stage band cascade must start at the root")
        seen = set()
        grouped = set()
        for key in self.keys:
            a = task.action(key)
            if task.full and a.tier != task.query.reference.tier:
                raise ValueError("full coverage programs must use the reference tier")
            if self.band is not None and (a.kind != "S0" or a.tier == task.query.reference.tier):
                raise ValueError("the first stage requires low-tier direct requests")
            if a.kind != "S0":
                if h.receipts or seen.intersection(a.members):
                    raise ValueError("groups require fresh, disjoint members")
                grouped.update(a.members)
            elif grouped.intersection(a.members):
                raise ValueError("group verification is automatic")
            seen.update(a.members)
        if task.full and (h.receipts or seen != set(task.domain) or self.stop_when_full):
            raise ValueError("full coverage requires a complete program at the root")


def fixed(task: Task, tier: str | None = None) -> Program:
    return Program("fixed", tuple(task.direct(c, tier) for c in task.domain), not task.full)


def cascade(task: Task, low: str, band: tuple[float, float]) -> Program:
    return Program("band", fixed(task, low).keys, band=band)


def propose(task: Task, h: History):
    """Generate complete replacements. A best-effort edit buys at most one more key."""
    if h.stop or h.pending or h.unfulfilled:
        return
    if task.full:
        if h.receipts:
            return
        yield fixed(task)
        for a in task.actions:
            if a.kind != "S0" and a.tier == task.query.reference.tier:
                rest = tuple(task.direct(c) for c in task.domain if c not in a.members)
                yield Program(a.key, (a.key, *rest))
        return
    yield Program("stop", ())
    evidence = h.evidence(task)
    for a in task.actions:
        if a.kind != "S0" or a.key in h.used:
            continue
        old = evidence.get(a.members[0])
        if old and old[0] == task.query.reference.tier:
            continue
        yield Program(a.key, (a.key,))


def _next_key(task: Task, h: History, program: Program) -> str | None:
    if h.pending:
        return h.pending[0]
    for key in program.keys:
        if key not in h.used:
            return key
    if program.band is not None:
        lo, hi = program.band
        q = task.query
        tau = q.F / (q.A + q.F)
        band = [
            (abs(float(p) - tau), cid)
            for cid, (tier, p) in h.evidence(task).items()
            if tier != q.reference.tier and lo <= float(p) < hi and task.direct(cid) not in h.used
        ]
        if band:
            return task.direct(min(band)[1])
    return None


def _worst(task: Task, key: str) -> int:
    a = task.action(key)
    followup = 0
    if a.kind != "S0":
        followup = sum(charge(task.action(task.direct(c, a.tier)).cost) for c in a.members)
    return charge(a.cost) + followup


@dataclass(frozen=True)
class Order:
    key: str = ""
    reserve_ns: int = 0
    stop: str = ""


def quote(task: Task, h: History, program: Program) -> Order:
    """Reserve all mandatory completion costs independently of the probability model."""
    if h.stop:
        return Order(stop=h.stop)
    if not h.pending and not task.full:
        if task.query.limit == 0:
            return Order(stop="limit_zero")
        if program.stop_when_full and len(h.returned(task)) >= task.query.K:
            return Order(stop="quota_filled")
    key = _next_key(task, h, program)
    if key is None:
        if h.unfulfilled:
            return Order(stop="unfulfilled")
        return Order(stop="domain_exhausted" if program.keys else "stop")
    if task.full:
        remaining = tuple(k for k in program.keys if k not in h.used)
        hold = sum(_worst(task, k) for k in h.pending + remaining)
    elif h.pending:
        hold = sum(_worst(task, k) for k in h.pending)
    else:
        hold = _worst(task, key)
    reason = "no_affordable_action" if h.spent + hold > task.cap else ""
    return Order(key, hold, reason)
