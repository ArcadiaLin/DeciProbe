"""Legal, pre-priced S0 programs and exact cuts for a fixed candidate order."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from system.physical.menu import Menu
from system.physical.prefix_cost import PrefixTable, prefix_table


@dataclass(frozen=True)
class Part:
    tier: int
    ids: np.ndarray
    widths: tuple[int, ...]
    cost: int

    def batches(self) -> Iterator[np.ndarray]:
        start = 0
        for w in self.widths:
            yield self.ids[start : start + w]
            start += w


@dataclass(frozen=True)
class Packed:
    parts: tuple[Part, ...]

    @property
    def cost(self):
        return sum(x.cost for x in self.parts)

    @property
    def count(self):
        return sum(len(x.ids) for x in self.parts)

    def verify(self, menu: Menu, budget: int):
        if self.cost > budget:
            raise ValueError("unfunded queue")
        seen = np.zeros(menu.n, bool)
        for part in self.parts:
            if part.tier not in menu.costs or any(not 1 <= w <= 64 for w in part.widths):
                raise ValueError("unavailable wave")
            ids = part.ids
            if (
                ids.dtype.kind not in "iu"
                or ids.ndim != 1
                or len(ids) != sum(part.widths)
                or np.any(ids < 0)
                or np.any(ids >= menu.n)
                or seen[ids].any()
                or len(np.unique(ids)) != len(ids)
            ):
                raise ValueError("invalid prefix")
            seen[ids] = True
            cols = np.repeat(part.widths, part.widths).astype(np.int64) - 1
            if int(menu.costs[part.tier][ids, cols].sum()) != part.cost:
                raise ValueError("incorrect width-dependent reserve")


@dataclass(frozen=True)
class Lane:
    tier: int
    ids: np.ndarray
    table: PrefixTable

    @classmethod
    def build(cls, menu: Menu, tier: int, ids: np.ndarray):
        return cls(tier, ids, prefix_table(menu.costs[tier][ids]))

    def take(self, count: int) -> Part:
        return Part(
            self.tier, self.ids[:count], self.table.widths(count), int(self.table.costs[count])
        )

    def fit(self, cap: int) -> Part:
        return self.take(self.table.affordable(cap))


@dataclass(frozen=True)
class Alternating:
    """Tier assignment alternates along ONE common queue. No prefix splicing."""

    even: Lane
    odd: Lane
    costs: np.ndarray

    @classmethod
    def build(cls, even: Lane, odd: Lane):
        a, b = even.table.costs, odd.table.costs
        if len(a) - len(b) not in (0, 1) or even.tier == odd.tier:
            raise ValueError("invalid pair of lanes")
        if int(a.max()) + int(b.max()) > np.iinfo(np.int64).max:
            raise OverflowError("paired queue cost exceeds int64")
        cost = np.empty(len(a) + len(b) - 1, np.int64)
        cost[::2] = a[: len(b)] + b
        cost[1::2] = a[1:] + b[: len(a) - 1]
        return cls(even, odd, cost)

    def fit(self, cap: int) -> Packed:
        n = int(np.flatnonzero(self.costs <= cap)[-1])
        return Packed((self.even.take((n + 1) // 2), self.odd.take(n // 2)))


def ordered_menu(menu: Menu, seed: int, order: str):
    """All single tiers and both assignments of each two-tier striped order."""
    ids = menu.order(seed, order)
    evens = {}
    odds = {}
    for t in menu.tiers:
        yield (t,), Lane.build(menu, t, ids)
        evens[t] = Lane.build(menu, t, ids[::2])
        odds[t] = Lane.build(menu, t, ids[1::2])
    for t in menu.tiers:
        for u in menu.tiers:
            if t != u:
                yield (t, u), Alternating.build(evens[t], odds[u])
