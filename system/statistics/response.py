"""Public predictions for moves on a shared result set.

Neither entity residuals nor marginal estimates confer evidence. Updating a
row replaces its previous signal. This extends the Slice 3 leave-one-edge-out
rule to arbitrary upward transitions, not just transitions to the reference.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from system.contract.compiler import Problem

from .estimation import Training


@dataclass(frozen=True)
class PairLaw:
    acceptance: np.ndarray
    gain: np.ndarray

    def forecast(self, p):
        b = np.minimum((p * len(self.gain)).astype(int), len(self.gain) - 1)
        return self.acceptance[b], self.gain[b]


def pairs(training: Training, problem: Problem, width=32):
    """P(admission), E[realized incremental utility] after a *noisy* replacement.

    Both are relative to an empty slot. Subtract the old admission premium
    separately. Missing score bins are unavailable, not a free perfect review.
    """
    ref = training.mapping.ref
    y = training.scores[ref]
    q = problem.query
    realized = np.where(y, q.A, -q.F)
    result = {}
    for low, p in training.scores.items():
        b = np.minimum((p * width).astype(int), width - 1)
        n = np.bincount(b, minlength=width)
        for high, h in training.scores.items():
            if high <= low or high == ref or problem.contract.evidence == "reference_only":
                continue
            admit = q.A * h - q.F * (1 - h) >= 0

            def means(values, b=b, n=n):
                return np.bincount(b, weights=values, minlength=width) / np.where(n > 0, n, np.nan)

            result[low, high] = PairLaw(means(admit), means(realized * admit))
    return result


class Effects:
    """Vectorized version of the centered, conditional entity random effect."""

    def __init__(self, menu, model):
        if not menu.entities or model is None:
            raise ValueError("missing entity law")
        lookup = {}
        self.entities = np.asarray(
            [[lookup.setdefault(e, len(lookup)) for e in row] for row in menu.entities]
        )
        cells = np.where(menu.lexical > 0, 1 + np.searchsorted(model.cuts, menu.lexical), 0)
        strata = [model.strata.get(i, model.root) for i in range(len(model.cuts) + 2)]
        self.center = {
            i: np.array([cell.center[menu.tier_names[i]] for cell in strata])[cells]
            for i in menu.tiers
        }
        self.noise = {i: model.noise[menu.tier_names[i]] for i in menu.tiers}
        self.sum = np.zeros(len(lookup))
        self.weight = np.zeros(len(lookup))
        self.mine = np.zeros(menu.n)
        self.conf = np.zeros(menu.n)

    def update(self, tier, indices, paid):
        noise = self.noise[tier]
        wt = noise.weight
        z = wt * (paid - self.center[tier][indices]) / noise.slope if wt else np.zeros(len(indices))
        for endpoint in self.entities.T:
            np.add.at(self.sum, endpoint[indices], z - self.mine[indices])
            np.add.at(self.weight, endpoint[indices], wt - self.conf[indices])
        self.mine[indices] = z
        self.conf[indices] = wt

    def correction(self):
        offsets = np.zeros(len(self.mine))
        for e in self.entities.T:
            others = np.maximum(0.0, self.weight[e] - self.conf)
            offsets += np.where(others > 0, (self.sum[e] - self.mine) / (1 + others), 0.0)
        return offsets


def tier_rates(menu, estimate):
    """Single-position conditional rates of Slice 3 for all deployed tiers."""
    cells = np.where(menu.lexical > 0, 1 + np.searchsorted(estimate.cuts, menu.lexical), 0)
    strata = [estimate.strata.get(i, estimate.root) for i in range(len(estimate.cuts) + 2)]
    prior = np.array([s.prior for s in strata])[cells]
    result = {}
    for t in menu.tiers:
        responses = [s.response[menu.tier_names[t]] for s in strata]
        result[t] = tuple(
            np.array([getattr(x, k) for x in responses])[cells]
            for k in ("rate0", "rate1", "gain0", "gain1")
        )
    return prior, result
