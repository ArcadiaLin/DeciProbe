"""Price-guided block menus. Prices rank candidates; dispatch uses actual holds.

A fixed layout is a partition of fresh rows into original groups and residual
singletons. At a price, the best cover for that layout factors into one decision
per block. We compare whole layouts, never concatenate independently funded
partitions. LIMIT and retained membership are handled by the online router.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from system.contract.compiler import Problem
from system.physical.menu import Menu
from system.statistics.estimation import ACCEPT, CONFIRM, GAIN, LOSS, TRIGGER, Chain, Model


@dataclass(frozen=True)
class Options:
    ids: np.ndarray
    members: np.ndarray
    kinds: tuple[str, ...]
    chains: tuple[Chain, ...]
    gain: np.ndarray
    loss: np.ndarray
    price: np.ndarray
    accepts: np.ndarray

    def best(self, multiplier, full):
        axis = self.price + multiplier * self.loss if full else multiplier * self.price - self.gain
        # One implicit skip per row in best-effort mode.
        best = axis.argmin(axis=0)
        cols = np.arange(len(self.ids))
        y = axis[best, cols]
        if not full:
            best = np.where(y < 0, best, -1)
            y = np.minimum(0, y)
        return best, y


@dataclass(frozen=True)
class Roster:
    direct: np.ndarray
    groups: tuple[tuple[Options, np.ndarray], ...]
    cost: float
    loss: float
    gain: float


def _summarize(options, which):
    ids = np.flatnonzero(which >= 0)
    idx = which[ids], ids
    return np.array([x[idx].sum() for x in (options.price, options.loss, options.gain)])


class Blocks:
    def __init__(self, problem: Problem, menu: Menu, model: Model, layout=None):
        self.problem, self.menu, self.model = problem, menu, model
        self.layout = layout
        if menu.groups and (layout is None or len(layout) != len(menu.groups.members)):
            raise ValueError("explicit original group layout required")
        self.legal = {
            i: c
            for i, c in enumerate(model.chains)
            if set(c.tiers) <= set(menu.tiers)
            and problem.can_finish_block("S0", menu.tier_names[c.low])
        }
        if not self.legal:
            raise ValueError("no legal fitted direct chain")

    @cached_property
    def direct(self):
        m = self.menu
        cols = self.model.cells(m.lexical)
        chains = tuple(self.legal.values())
        moments = self.model.direct[list(self.legal)][:, cols, :]
        prices = np.array([m.costs[c.low][:, 63] for c in chains], float)
        for i, c in enumerate(chains):
            if c.high is not None:
                prices[i] += moments[i, :, TRIGGER] * m.costs[c.high][:, 63]
        ids = np.arange(m.n)
        return Options(
            ids,
            ids[:, None],
            ("S0",) * len(chains),
            chains,
            moments[:, :, GAIN],
            moments[:, :, LOSS],
            prices,
            moments[:, :, ACCEPT],
        )

    @cached_property
    def groups(self):
        m = self.menu
        groups = m.groups
        if not groups or not self.problem.may_close:
            return {}
        result = {}
        sizes = np.array([len(g) for g in groups.members])
        for k in sorted(set(self.layout)):
            covered = set()
            parts = []
            for size in sorted(set(sizes[self.layout == k])):
                ids = np.flatnonzero((self.layout == k) & (sizes == size))
                members = np.asarray([groups.members[i] for i in ids])
                if (
                    size > k
                    or len(set(members.flat)) != members.size
                    or covered.intersection(members.flat)
                ):
                    raise ValueError("non-disjoint native partition")
                covered.update(members.flat)
                pooled = self.model.cells(m.lexical[members].mean(axis=1))
                kinds, chains, price, moments = [], [], [], []
                for kind in ("S1", "S2"):
                    table = self.model.groups.get((size, kind))
                    if table is None:
                        continue
                    for i, c in self.legal.items():
                        if (c.low, kind) not in groups.costs:
                            continue
                        rates = table[i, pooled]
                        expected = groups.costs[c.low, kind][ids, 64 // size - 1].astype(float)
                        # Price the conditional batch at its modelled average
                        # width. This is not the reservation or a lower bound.
                        widths = np.maximum(
                            1, np.rint(rates[:, CONFIRM] * (64 // size) * size).astype(int)
                        )
                        expected += rates[:, CONFIRM] * m.costs[c.low][
                            members, widths[:, None] - 1
                        ].sum(axis=1)
                        if c.high is not None:
                            expected += rates[:, TRIGGER] * m.costs[c.high][members, 63].sum(axis=1)
                        moments.append(rates * size)
                        kinds.append(kind)
                        chains.append(c)
                        price.append(expected)
                if kinds:
                    a = np.asarray(moments)
                    parts.append(
                        Options(
                            ids,
                            members,
                            tuple(kinds),
                            tuple(chains),
                            a[:, :, GAIN],
                            a[:, :, LOSS],
                            np.asarray(price),
                            a[:, :, ACCEPT],
                        )
                    )
            if parts:
                result[int(k)] = parts
        return result

    def at(self, multiplier: float, *, allow_group: bool, full: bool):
        chosen, values = self.direct.best(multiplier, full)
        best = 0.0
        replace = []
        for layout in self.groups.values() if allow_group else ():
            rows = []
            delta = 0.0
            for block in layout:
                route, cost = block.best(multiplier, full)
                difference = cost - values[block.members].sum(axis=1)
                use = difference < 0
                if use.any():
                    delta += difference[use].sum()
                    rows.append((block, np.where(use, route, -1)))
            if delta < best:
                best, replace = delta, rows
        sums = np.zeros(3)
        for block, indices in replace:
            chosen[block.members[indices >= 0]] = -1
            sums += _summarize(block, indices)
        sums += _summarize(self.direct, chosen)
        return Roster(chosen, tuple(replace), *map(float, sums))

    def solve(self, *, allow_group: bool, target: float, full: bool):
        """Return a primal proposal, not the value of a discrete dual relaxation."""
        if target < 0:
            raise ValueError("negative budget or tolerance")
        prices = self.direct.price
        hi = float(prices.max()) * 1e6 if full else 1.0 / prices.min() * (self.problem.query.A + 1)
        # Search the derivative of a minimum of affine functions. Re-bracket
        # logarithmically to cover long and short prompts with the same effort.
        low = 0.0
        candidates = []

        def visit(x):
            r = self.at(x, allow_group=allow_group, full=full)
            candidates.append(r)
            return (r.loss if full else r.cost) <= target

        if visit(low):
            return candidates[0]
        if visit(hi):
            for _ in range(17):
                mid = (low * hi) ** 0.5 if low else hi / 16
                if visit(mid):
                    hi = mid
                else:
                    low = mid
        if full:
            return min(candidates, key=lambda r: (max(0, r.loss - target), r.cost, r.loss))
        return min(candidates, key=lambda r: (max(0, r.cost - target), -r.gain, r.cost))
