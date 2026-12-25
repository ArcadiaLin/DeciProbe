"""Compare priced production waves using public queues and settled direct evidence."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from heapq import nsmallest
from math import fsum

from system.contract.compiler import Problem, UnsupportedContract
from system.dm.records import ActionSpec
from system.physical.quota import Slots, Trial
from system.physical.waves import WIDTHS, Prices
from system.statistics.entities import Feedback, Target


@dataclass(frozen=True)
class Inventory:
    """An observation-free, aligned S0 menu. An entity has one fitted table."""

    targets: dict[str, Target]
    calls: dict[str, dict[str, ActionSpec]]
    adjacent: dict[str, tuple[str, ...]]
    rates: dict[str, dict[str, float]]

    @classmethod
    def build(cls, targets, actions, prices):
        calls, adjacent, rates = defaultdict(dict), defaultdict(list), defaultdict(dict)
        keys = set()
        for cid, t in targets.items():
            if cid != t.public.cid:
                raise ValueError("misaligned target")
            for e in t.public.entities:
                adjacent[e].append(cid)
        for a in actions:
            if a.kind != "S0":
                continue
            if len(a.members) != 1 or a.members[0] not in targets:
                raise ValueError("invalid point")
            c = a.members[0]
            if (
                a.key in keys
                or c in calls[a.tier]
                or a.tier not in targets[c].cell.response
                or a.tier not in targets[c].noise
            ):
                raise ValueError("ambiguous point or untrained tier")
            keys.add(a.key)
            calls[a.tier][c] = a
            rates[a.tier][c] = 1.0 / min(prices(a, w) for w in WIDTHS)
        if not calls or any(q.keys() != targets.keys() for q in calls.values()):
            raise ValueError("unaligned inventory")
        return cls(
            targets, dict(calls), {e: tuple(ids) for e, ids in adjacent.items()}, dict(rates)
        )


@dataclass(frozen=True)
class Stage:
    """One public choice, no hidden information or future obligations."""

    source: str
    tier: str
    calls: tuple[ActionSpec, ...]
    charge: float
    delta: float
    summed: float

    @property
    def purpose(self):
        return "upgrade" if self.source in ("seat", "bench") else "scan"


@dataclass(frozen=True)
class Mode:
    feedback: bool = False
    stop_on_fill: bool = False
    reference_lexical: bool = False


def widths(calls: list[ActionSpec], prices: Prices, room: float):
    """The width knots, 2 and the actual longest affordable prefix including tails."""
    found = False
    for w in range(min(64, len(calls)), 0, -1):
        if found and w != 2 and w not in WIDTHS:
            continue
        fee = fsum(prices(a, w) for a in calls[:w])
        if fee <= room:
            found = True
            yield w, fee


class Router:
    """A deterministic proposal policy. Seat values always use the paid readout.

    Entity effects can reorder unseen rows and propose different review prefixes.
    They cannot admit a member, change a payment or certify a stop.
    """

    def __init__(self, problem: Problem, inventory: Inventory, prices: Prices, rank, mode: Mode):
        if (
            problem.full
            or problem.minimize
            or problem.query.has_floor
            or problem.contract.risk != "expected"
        ):
            raise UnsupportedContract("wave quota solver handles best-effort utility only")
        if (
            inventory.targets.keys() != rank.keys()
            or problem.query.reference.tier not in inventory.calls
        ):
            raise ValueError("unknown public ordering or reference")
        self.p, self.menu, self.prices, self.rank, self.mode = (
            problem,
            inventory,
            prices,
            rank,
            mode,
        )
        self.slots = Slots(problem)
        self.ref = self.slots.ref
        self.feedback = Feedback(inventory.targets, self.ref) if mode.feedback else None
        self.waiting = None
        self.low = {}
        self.fresh = {
            tier: {} for tier in inventory.calls if not mode.reference_lexical or tier == self.ref
        }
        self.revised = 0
        self._refresh(inventory.targets)

    def _refresh(self, cids):
        for cid in cids:
            if cid in self.slots.paid:
                continue
            t = self.menu.targets[cid]
            prior = self.feedback.prior(cid) if self.feedback else t.cell.prior
            self.revised += int(prior != t.cell.prior)
            for tier, q in self.fresh.items():
                offer = t.cell.response[tier].trial(cid, prior, self.p.query.A)
                rate = self.menu.rates[tier][cid]
                merit = 0 if self.mode.reference_lexical else offer.probability * offer.gain * rate
                q[cid] = (-merit, -t.public.lexical, self.rank[cid], cid, offer, rate)

    def settle(self, receipts):
        """Match a whole paid wave, then and only then release feedback to the next wave.

        Each row is (original request key, frozen admission score, calibrated
        entity signal). The replay boundary validates the paid raw receipt.
        """
        job = self.waiting
        rows = tuple(receipts)
        if job is None or tuple(r[0] for r in rows) != tuple(a.key for a in job.calls):
            raise ValueError("expected the complete outstanding production wave")
        if any(
            not 0 <= p <= 1
            or not 0 <= signal <= 1
            or (job.tier == self.ref and (p not in (0, 1) or p != signal))
            for _, p, signal in rows
        ):
            raise ValueError("invalid paid signal")
        endpoints = set()
        for a, (_, p, signal) in zip(job.calls, rows, strict=True):
            c = a.members[0]
            self.slots.record(c, a.tier, p)
            if job.purpose == "scan":
                for q in self.fresh.values():
                    del q[c]
            if a.tier == self.ref:
                self.low.pop(c, None)
            else:
                self.low[c] = p
            if self.feedback:
                self.feedback.observe(c, a.tier, signal)
                endpoints.update(self.menu.targets[c].public.entities)
        self.waiting = None
        self.revised = 0
        if endpoints:
            affected = {c for e in endpoints for c in self.menu.adjacent[e]}
            self._refresh(affected)

    def _scans(self, tier):
        q = self.fresh[tier]
        mu = self.slots.mu
        if self.mode.reference_lexical or not mu:
            ordered = nsmallest(64, q.values())
        else:

            def rank(a):
                offer = a[4]
                return (-offer.probability * max(0, offer.gain - mu) * a[5], a[1], a[2])

            ordered = nsmallest(64, q.values(), key=rank)
        return [r[4] for r in ordered]

    def _reviews(self):
        seat, bench = [], []
        for cid, p in self.low.items():
            selected = self.slots.selected(cid)
            cutoff = self.slots.price_without(cid)
            rate = self.menu.rates[self.ref][cid]
            proposal = p
            if self.feedback:
                # A ranking feature only. Remove the item's own contribution.
                t = self.menu.targets[cid]
                proposal = min(1.0, max(0.0, p + self.feedback.prior(cid) - t.cell.prior))
            proxy = (
                (1 - proposal) * (self.p.query.F + cutoff)
                if selected
                else proposal * (self.p.query.A - cutoff)
            )
            (seat if selected else bench).append((-proxy * rate, self.rank[cid], cid))
        for kind, queue in (("seat", seat), ("bench", bench)):
            yield kind, [Trial(c, self.low[c], self.p.query.A) for _, _, c in nsmallest(64, queue)]

    def propose(self, room):
        if self.waiting:
            raise ValueError("cannot replan before payment")
        if not 0 <= room <= self.p.cap + 1e-9:
            raise ValueError("invalid execution balance")
        s = self.slots
        if s.safe_to_stop():
            return None, "reference_saturated"
        if s.full and self.mode.stop_on_fill:
            return None, "quota_filled"
        options = [("scan", t, self._scans(t)) for t in self.fresh]
        if self.low:
            options.extend((kind, self.ref, q) for kind, q in self._reviews())
        best = choice = None
        affordable = False
        for kind, tier, candidates in options:
            moves = [self.menu.calls[tier][x.cid] for x in candidates]
            for w, bill in widths(moves, self.prices, room):
                affordable = True
                offers = candidates[:w]
                gain = s.delta(offers)
                score = gain / bill, gain, -bill
                if gain <= 0 or (best is not None and score <= best):
                    continue
                if kind == "scan":
                    gross = fsum(x.probability * max(0, x.gain - s.mu) for x in offers)
                else:
                    gross = fsum(s.review(x.cid) for x in offers)
                choice = Stage(kind, tier, tuple(moves[:w]), bill, gain, gross)
                best = score
        if choice is None:
            return None, "no_positive_quote" if affordable else "no_funded_prefix"
        self.waiting = choice
        return choice, None
