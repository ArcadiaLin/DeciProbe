"""Release checks before high-tier work. No model-score lookahead or evaluation data."""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from math import fsum

from system.contract.compiler import Problem
from system.dm.records import ActionSpec

from .allocation import allocate, price_replacements
from .batching import ordered_batches
from .cascade import Choice, Funding, head_prices, rank_reviews, reserve_reviews, review_triggers
from .plans import _batches
from .quality import Plan
from .waves import WIDTHS, Prices, quote_wave

TOL = 1e-9


@dataclass(frozen=True)
class Dispatch:
    calls: tuple[ActionSpec, ...]
    purpose: str
    choices: tuple[Choice, ...]
    reserve: float  # primary plus immediate possible low checks, or actual high bill
    hold: float  # including unpaid mandatory work


@dataclass(frozen=True)
class Complete:
    """A static first roster. Only the paid first-stage results define the second."""

    choices: tuple[Choice, ...]
    funding: Funding
    capped: bool
    order: str = "random"
    by_distance: bool = False

    def __post_init__(self):
        if self.order not in ("random", "lexical"):
            raise ValueError("unknown order")
        if self.funding.limit < self.funding.candidates and not self.capped:
            raise ValueError("cannot silently cap upgrades")


def complete(problem, roster, prices, *, capped, maximum=None, order="random", by_distance=False):
    """Conservative all-width first hold used for mandatory coverage."""
    roster = tuple(roster)
    if not problem.full or not roster or any(not x.legal(problem) for x in roster):
        raise ValueError("need a full roster of legal blocks")
    pool = reserve_reviews(
        problem.cap,
        head_prices(roster, prices),
        (h for x in roster for h in x.high),
        prices,
        maximum=maximum,
    )
    if pool is None or (not capped and pool.limit < pool.candidates):
        return None
    return Complete(roster, pool, capped, order, by_distance)


@dataclass(frozen=True)
class Prefix:
    """A deployable, capped comparator for a partial query. The order is public."""

    choices: tuple[Choice, ...]
    share: float

    def bind(self, problem, prices, lexical_rank):
        if problem.full or not 0 < self.share <= 1:
            raise ValueError("invalid prefix rule")
        seq = sorted(self.choices, key=lambda x: lexical_rank[x.first.action.members[0]])
        plan = ordered_batches((x.first.action for x in seq), prices, self.share * problem.cap)
        roster = tuple(seq[: plan.count])
        # Use the same optimal cuts both here and when staging this known prefix.
        at, fees = 0, []
        for w in plan.widths:
            fees.extend(prices(x.first.action, w) for x in roster[at : at + w])
            at += w
        pool = reserve_reviews(problem.cap, fees, (h for x in roster for h in x.high), prices)
        if pool is None:
            raise ValueError("unfunded prefix")
        return Complete(roster, pool, True, "lexical")


@dataclass(frozen=True)
class Rolling:
    initial: tuple[Choice, ...]
    direct: tuple[Choice, ...]
    price: float
    relaxed_gain: float
    replacement: object


def rolling(problem, options):
    """Price a conditional block against every direct and cascade alternative."""
    problem.require_additive()
    if problem.minimize or any(not x.legal(problem) for x in options):
        raise ValueError("invalid best-effort menu")
    filtered, replacement = price_replacements(problem, options)
    result = allocate(filtered, problem.cap)
    return Rolling(
        result.plan.offers,
        tuple(x for x in options if not x.first.verify),
        result.price,
        result.relaxed_gain,
        replacement,
    )


def _primary(items, wave, hold):
    return Dispatch(
        tuple(x.first.action for x in items),
        "group" if items[0].first.verify else "scan",
        tuple(items),
        wave.reserve,
        hold,
    )


def _reviews(ranked, prices, room):
    if not ranked:
        return
    plan = ordered_batches(ranked, prices, room)
    if plan.count != len(ranked):
        raise ValueError("lost reserved reference capacity")
    at, pending = 0, []
    for w in plan.widths:
        calls = ranked[at : at + w]
        pending.append((calls, fsum(prices(a, w) for a in calls)))
        at += w
    suffix = 0.0
    result = []
    for calls, fee in reversed(pending):
        suffix += fee
        result.append(Dispatch(calls, "upgrade", (), fee, suffix))
    yield from reversed(result)


class Stages:
    """Complete stage one, collect paid triggers, then apply the shared cap once."""

    def __init__(self, problem: Problem, program: Complete, prices: Prices, rank):
        self.problem, self.program, self.prices = problem, program, prices
        by_key = {x.first.action.key: x for x in program.choices}
        members = {c for x in program.choices for c in x.first.action.members}
        if (
            len(by_key) != len(program.choices)
            or not members <= set(rank)
            or (problem.full and members != set(rank))
            or any(not x.legal(problem) for x in program.choices)
            or program.funding.total > problem.cap
        ):
            raise ValueError("unapproved or incomplete roster")
        primary = Plan(tuple(x.first for x in program.choices), 0, 0, problem.cap)
        waves = list(_batches(primary, prices, {c: rank[c] for c in members}))
        fees = [w.reserve for w in waves]
        refs = [h for x in program.choices for h in x.high]
        if (
            len(refs) != program.funding.candidates
            or fsum(fees) > program.funding.head + TOL
            or not 0 <= program.funding.limit <= len(refs)
            or fsum(sorted((prices.upper(h) for h in refs), reverse=True)[: program.funding.limit])
            > program.funding.high + TOL
            or program.funding.head + program.funding.high > program.funding.total + TOL
        ):
            raise ValueError("invalid review funding")
        self.queue = deque()
        suffix = program.funding.high
        for wave in reversed(waves):
            suffix += wave.reserve
            items = tuple(by_key[x.action.key] for x in wave.offers)
            self.queue.appendleft(_primary(items, wave, suffix))
        self.waiting = ()
        self.ready = {}
        self.reviewing = False
        self.triggers = self.dropped = 0

    def next(self, room, paid):
        # Called only after all outstanding same-tier verifications are complete.
        for x in self.waiting:
            self.ready.update(review_triggers(x, paid))
        self.waiting = ()
        if not self.queue and not self.reviewing:
            self.reviewing = True
            ranked = rank_reviews(self.problem, self.ready, by_distance=self.program.by_distance)
            keep = ranked[: self.program.funding.limit]
            self.triggers, self.dropped = len(ranked), len(ranked) - len(keep)
            self.queue.extend(_reviews(keep, self.prices, room))
        if not self.queue:
            return None
        work = self.queue.popleft()
        if work.hold > room + TOL:
            raise ValueError("insufficient suffix reserve")
        self.waiting = work.choices
        return work


class RollingStages:
    """Best effort with mandatory upgrades on every admitted in-band judgment.

    Accumulate reference calls across primary waves. Release only impossible
    branches. Flush before the next wave would jeopardize the pending work.
    """

    def __init__(self, problem: Problem, program: Rolling, prices: Prices, rank):
        if problem.full or problem.minimize:
            raise ValueError("rolling stages permit unresolved candidates")
        self.problem, self.program, self.prices, self.rank = problem, program, prices, rank
        self.ready = {}
        self.waiting = ()
        self.queue = deque()
        self.triggers = self.dropped = 0
        self.used = set()
        self.repacked = False
        self._pack(program.initial)

    def _pack(self, items):
        def priority(x):
            a = x.first.action
            return (-x.gain / x.cost, min(self.rank[c] for c in a.members), a.key)

        groups = defaultdict(list)
        for x in items:
            a = x.first.action
            groups[a.tier, a.kind].append(x)
        self.primary = {k: deque(sorted(v, key=priority)) for k, v in sorted(groups.items())}

    def _pop(self, room, debt):
        best = selected = None
        for key, q in self.primary.items():
            prefix, count = [], 0
            for x in q:
                count += len(x.first.action.members)
                if count > 64:
                    break
                prefix.append(x)
            if not prefix:
                continue
            # Inspect every prefix when needed for affordability. Width knots
            # and the longest affordable prefix compete on predicted density.
            found = False
            for w in range(len(prefix), 0, -1):
                if found and w not in WIDTHS:
                    continue
                items = prefix[:w]
                wave = quote_wave(tuple(x.first for x in items), self.prices)
                future = fsum(self.prices.upper(a) for x in items for a in x.high)
                hold = fsum((debt, wave.reserve, future))
                if hold > room:
                    continue
                found = True
                expected = wave.predicted + fsum(x.upgrade_cost for x in items)
                score = wave.gain / expected, wave.gain, -hold
                if best is None or score > best:
                    best = score
                    selected = key, _primary(items, wave, hold)
        if selected is None:
            return None
        key, work = selected
        for x in work.choices:
            self.primary[key].popleft()
            if self.used.intersection(x.first.action.members):
                raise ValueError("reused candidate")
            self.used.update(x.first.action.members)
        self.waiting = work.choices
        return work

    def next(self, room, paid):
        for x in self.waiting:
            fired = review_triggers(x, paid)
            self.ready.update(fired)
            self.triggers += len(fired)
        self.waiting = ()
        while not self.queue:
            debt = fsum(self.prices.upper(a) for a, _ in self.ready.values())
            if debt > room + TOL:
                raise ValueError("lost outstanding upgrade reserve")
            if len(self.ready) < 64:
                work = self._pop(room, debt)
                if work:
                    return work
            if self.ready:
                self.queue.extend(
                    _reviews(rank_reviews(self.problem, self.ready), self.prices, room)
                )
                self.ready.clear()
            elif not self.repacked and room > 0:
                self.repacked = True
                fresh = (
                    x for x in self.program.direct if x.first.action.members[0] not in self.used
                )
                self._pack(allocate(fresh, room).plan.offers)
            else:
                return None
        work = self.queue.popleft()
        if work.hold > room + TOL:
            raise ValueError("unfunded reference suffix")
        return work
