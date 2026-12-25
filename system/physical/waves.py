"""Single-tier waves for fixed-price plans. Never inspect undispatched model scores."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from math import ceil, fsum, isfinite

from system.contract.compiler import Problem
from system.dm.records import ActionSpec

from .allocation import Offer, allocate, price_replacements

WIDTHS = (1, 4, 8, 16, 32, 64)


class Prices:
    """Per-call interpolation keyed by physical shape on one fixed replay surface."""

    def __init__(self, call_cost: Callable[[str, str, int, int], float]):
        self._price = lru_cache(maxsize=200_000)(call_cost)
        self._rows = lru_cache(maxsize=32768)(self._row)
        self._upper = lru_cache(maxsize=32768)(self._max_price)

    def _max_price(self, tier, kind, tokens):
        highest = 0.0
        for w in range(1, 65):
            price = self._price(tier, kind, tokens, w)
            if price <= 0 or not isfinite(price):
                raise ValueError("unpriced request")
            highest = max(highest, price)
        return highest

    def upper(self, a: ActionSpec):
        return self._upper(a.tier, a.kind, a.tokens)

    def hold(self, offer: Offer):
        return self.upper(offer.action) + fsum(self.upper(v) for v, _ in offer.verify)

    def _row(self, tier, kind, tokens, scale, width):
        costs = []
        for w in range(1, width + 1):
            price = self._price(tier, kind, tokens, w)
            if price <= 0 or not isfinite(price):
                raise ValueError("unpriced request")
            num, den = price.as_integer_ratio()
            if scale % den:
                raise ValueError("tariff needs finer units")
            costs.append(num * (scale // den))
        return tuple(costs)

    def integer_row(self, action, scale, width=64):
        return self._rows(action.tier, action.kind, action.tokens, scale, width)

    def __call__(self, action: ActionSpec, width: int) -> float:
        if not 1 <= width <= WIDTHS[-1]:
            raise ValueError("outside replay batch range")
        price = self._price(action.tier, action.kind, action.tokens, width)
        if price <= 0 or not isfinite(price):
            raise ValueError("unpriced request")
        return price

    def offer(self, a: ActionSpec, gain: float, verify=(), *, loss=None) -> Offer:
        """Optimistic additive surrogate. Widths are coupled at dispatch."""
        widths = WIDTHS if not verify else [w for w in WIDTHS if w * len(verify) <= WIDTHS[-1]]
        cost = min(self(a, w) for w in widths) + fsum(
            probability * min(self(v, w) for w in WIDTHS) for v, probability in verify
        )
        return Offer(a, gain, cost, verify, loss)


@dataclass(frozen=True)
class Wave:
    offers: tuple[Offer, ...]
    gain: float
    predicted: float
    reserve: float


def quote_wave(batch: tuple[Offer, ...], prices: Prices) -> Wave:
    """Price the opening wave and hold enough for every possible verification subset.

    Check all possible widths, including non-knot tails. This envelope also
    covers the host's intermediate width-32 commitment. Verification runs in
    a dedicated wave, before any new work.
    """
    if not batch or len({(a.action.tier, a.action.kind) for a in batch}) != 1:
        raise ValueError("need a nonempty single-tier, single-kind wave")
    members = [c for a in batch for c in a.action.members]
    if len(members) > WIDTHS[-1] or len(set(members)) != len(members):
        raise ValueError("overlap or excessive verification width")
    charge = fsum(prices(a.action, len(batch)) for a in batch)
    checks = [pair for a in batch for pair in a.verify]
    expected_width = max(1, ceil(fsum(p for _, p in checks)))
    predicted = charge + fsum(p * prices(v, expected_width) for v, p in checks)
    reserve = charge + fsum(prices.upper(v) for v, _ in checks)
    return Wave(batch, fsum(a.gain for a in batch), predicted, reserve)


class WaveQueue:
    """Pack compatible requests from a disjoint roster under the actual remaining cap."""

    def __init__(self, offers: Iterable[Offer], prices: Prices, rank: dict[str, int]):
        self.prices = prices
        queues = defaultdict(list)
        seen = set()
        for a in offers:
            if seen.intersection(a.action.members):
                raise ValueError("overlapping roster")
            seen.update(a.action.members)
            queues[a.action.tier, a.action.kind].append(a)

        def priority(a):
            return -a.gain / a.cost, min(rank[c] for c in a.action.members), a.action.key

        self.queues = {k: deque(sorted(q, key=priority)) for k, q in sorted(queues.items())}

    def pop(self, remaining: float) -> Wave | None:
        """Examine knot widths, the last partial batch and non-knot tail fits."""
        best = None
        winner = None
        for key, queue in self.queues.items():
            if not queue:
                continue
            prefix = []
            n = 0
            for a in queue:
                n += len(a.action.members)
                if n > WIDTHS[-1]:
                    break
                prefix.append(a)
            sizes = {w for w in WIDTHS if w <= len(prefix)} | {len(prefix)}
            feasible = []
            for width in sorted(sizes, reverse=True):
                wave = quote_wave(tuple(prefix[:width]), self.prices)
                if wave.reserve <= remaining:
                    feasible.append(wave)
            if not feasible or len(feasible[0].offers) < len(prefix):
                # A suffix can be cheaper at a larger width. Do not assume
                # monotonicity of total cost when searching the remaining tail.
                for width in range(len(prefix) - 1, 0, -1):
                    if width in sizes:
                        continue
                    wave = quote_wave(tuple(prefix[:width]), self.prices)
                    if wave.reserve <= remaining:
                        feasible.append(wave)
                        break
            for wave in feasible:
                score = (wave.gain / wave.predicted, wave.gain, -wave.reserve)
                if best is None or score > best:
                    best, winner = score, (key, wave)
        if winner is None:
            return None
        key, wave = winner
        for _ in wave.offers:
            self.queues[key].popleft()
        return wave


class WaveProgram:
    """Allocate once, then reprice waves and repack untouched singles once at the tail.

    The caller has to process every open verification before requesting
    another wave. Declining or trimming a proposal invalidates this program.
    """

    def __init__(
        self,
        offers: tuple[Offer, ...],
        prices: Prices,
        rank: dict[str, int],
        cap: float,
        *,
        problem: Problem | None = None,
    ):
        self.replacement = None
        if problem:
            problem.require_additive()
            if problem.minimize or problem.cap != cap:
                raise ValueError("expected a fresh budget program at the compiled cap")
            if any(
                problem.contract.evidence == "reference_only"
                and o.action.tier != problem.query.reference.tier
                for o in offers
            ):
                raise ValueError("ineligible single-pass evidence")
            if any(a.verify for a in offers):
                offers, self.replacement = price_replacements(problem, offers)
        self._direct = tuple(a for a in offers if a.action.kind == "S0")
        self._prices = prices
        self._rank = rank
        self._used = set()
        self.tail = None
        # Seed order decides marginal ties. Do not rely on observation order.
        ordered = sorted(offers, key=lambda a: min(rank[c] for c in a.action.members))
        self.initial = allocate(ordered, cap)
        self._queue = WaveQueue(self.initial.plan.offers, prices, rank)

    def next(self, remaining: float) -> Wave | None:
        wave = self._queue.pop(remaining)
        if wave is None and self.tail is None and remaining > 0:
            fresh = [a for a in self._direct if a.action.members[0] not in self._used]
            fresh.sort(key=lambda a: self._rank[a.action.members[0]])
            self.tail = allocate(fresh, remaining)
            self._queue = WaveQueue(self.tail.plan.offers, self._prices, self._rank)
            wave = self._queue.pop(remaining)
        if wave is not None:
            self._used.update(c for a in wave.offers for c in a.action.members)
        return wave
