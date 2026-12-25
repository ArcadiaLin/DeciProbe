"""Offline conditional laws, projected to public, legal actions.

A row can get different value from the same receipt under different Q. Train
on whole original groups, including closed positives. A non-reference review
can harm as well as repair. No perfect-high approximation is made for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from system.contract.compiler import Problem
from system.dm.gates import existence, witness_gate
from system.physical.cascade import Band, risk_band
from system.physical.menu import Mapping, Menu
from system.statistics.conditional_estimates import fitted_band
from system.statistics.entities import Example, Features, fit


@dataclass(frozen=True)
class Training:
    split: str
    menu: Menu
    mapping: Mapping
    raw: dict[int, np.ndarray]
    groups: dict

    def __post_init__(self):
        if self.split != "cal" or self.mapping.ref not in self.raw:
            raise ValueError("a paired calibration split is required")

    @cached_property
    def scores(self):
        return {t: self.mapping.apply(t, q) for t, q in self.raw.items()}

    @cached_property
    def blocks(self):
        """By shape only for exchangeability. Each sample still has its own key."""
        groups = self.menu.groups
        if not groups:
            return {}
        result = {}
        for size in sorted(set(map(len, groups.members))):
            which = [i for i, g in enumerate(groups.members) if len(g) == size]
            members = np.asarray([groups.members[i] for i in which], dtype=int)
            gates = {}
            positions = tuple(range(size))
            for (tier, kind), vals in self.groups.items():
                keep = np.zeros(members.shape, bool)
                for j, i in enumerate(which):
                    gate = (
                        existence(vals[i], positions, 0.5)
                        if kind == "S1"
                        else witness_gate(vals[i], positions, 0.90, 0.95)
                    )
                    keep[j, list(gate.verify)] = True
                gates[tier, kind] = keep
            result[size] = members, gates
        return result

    def entity_fit(self, problem: Problem):
        """The Slice 3 random-effect estimator, trained on authorized calibration."""
        if not self.menu.entities:
            return None
        examples = [
            Example(
                Features(k, e, float(self.menu.lexical[i])),
                0,
                {self.menu.tier_names[t]: float(v[i]) for t, v in self.scores.items()},
            )
            for i, (k, e) in enumerate(zip(self.menu.keys, self.menu.entities, strict=True))
        ]
        return fit(problem, examples, split=self.split, excluded=None)


@dataclass(frozen=True)
class Chain:
    low: int
    high: int | None = None
    band: Band | None = None

    @property
    def name(self):
        return str(self.low) if self.high is None else f"{self.low}>{self.high}/{self.band.name}"

    @property
    def tiers(self):
        return (self.low,) if self.high is None else (self.low, self.high)

    def triggered(self, scores):
        if self.high is None:
            return np.zeros(scores.shape, bool)
        return (scores >= self.band.low) & (scores < self.band.high)


# All moments are per candidate, conditional on the same stratum and shape.
GAIN, LOSS, CONFIRM, TRIGGER, ACCEPT, PRIOR = range(6)


@dataclass(frozen=True)
class Model:
    cuts: np.ndarray
    chains: tuple[Chain, ...]
    direct: np.ndarray
    groups: dict[tuple[int, str], np.ndarray]
    entities: object | None

    def cells(self, lexical):
        return np.where(lexical > 0, 1 + np.searchsorted(self.cuts, lexical), 0)


def _pool(cells, n, b, mass):
    counts = np.bincount(cells, minlength=n)
    sums = np.bincount(cells, weights=b, minlength=n)
    return (sums + mass * b.mean()) / (counts + mass)


def _moments(problem, chain, y, scores, ref, verified):
    low = scores[chain.low]
    trigger = chain.triggered(low) & verified
    terminal = low if chain.high is None else np.where(trigger, scores[chain.high], low)
    accept = verified & (problem.query.A * terminal - problem.query.F * (1 - terminal) >= 0)
    if problem.contract.evidence == "reference_only" and chain.low != ref:
        accept &= trigger & (chain.high == ref)
    reward = np.where(y, problem.query.A, -problem.query.F)
    loss = np.where(accept != y, np.abs(reward), 0.0)
    return np.column_stack([reward * accept, loss, verified, trigger, accept, y])


def train(problem: Problem, source: Training, *, bins=16, mass=8.0, entities=True) -> Model:
    """One finite action law per contract payoff, not per task name."""
    if not mass > 0 or bins < 1:
        raise ValueError("positive smoothing mass and bins required")
    s = source.scores
    ref = source.mapping.ref
    y = s[ref].astype(bool)
    pos = source.menu.lexical[source.menu.lexical > 0]
    cuts = (
        np.unique(np.quantile(pos, np.arange(1, bins) / bins, method="inverted_cdf"))
        if len(pos)
        else np.empty(0)
    )
    count = len(cuts) + 2
    chains = []
    for t in sorted(s):
        if t not in source.menu.tiers:
            continue
        chains.append(Chain(t))
        for high in sorted(s):
            if t == ref or high <= t or high not in source.menu.tiers:
                continue
            bands = [risk_band(problem, z) for z in (0.25, 0.5, 0.75)]
            if problem.minimize and high == ref:
                bands.append(
                    fitted_band(problem, zip(s[t], y, strict=True), problem.query.epsilon_ref)
                )
            chains.extend(Chain(t, high, b) for b in bands if b.low < b.high)
    model = Model(
        cuts,
        tuple(chains),
        np.empty((len(chains), count, 6)),
        {},
        source.entity_fit(problem) if entities else None,
    )
    cells = model.cells(source.menu.lexical)
    for i, chain in enumerate(chains):
        a = _moments(problem, chain, y, s, ref, np.ones(len(y), bool))
        model.direct[i] = np.column_stack([_pool(cells, count, b, mass) for b in a.T])
    if problem.may_close:
        for size, (members, masks) in source.blocks.items():
            ids = members.ravel()
            for kind in ("S1", "S2"):
                if not all((c.low, kind) in masks for c in chains):
                    continue
                # Condition on the public average group lexical score. Estimate
                # whole-path means, not a product of marginal gate error rates.
                cell = np.repeat(model.cells(source.menu.lexical[members].mean(axis=1)), size)
                subset = {t: q[ids] for t, q in s.items()}
                values = []
                for chain in chains:
                    a = _moments(
                        problem, chain, y[ids], subset, ref, masks[chain.low, kind].ravel()
                    )
                    values.append(
                        np.column_stack([_pool(cell, count, b, mass * size) for b in a.T])
                    )
                model.groups[size, kind] = np.asarray(values)
    return model
