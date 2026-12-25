"""Shared result slots for direct evidence. See SLICE3.md for the model boundary."""

from __future__ import annotations

import itertools
from bisect import bisect_left, insort
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import isfinite

from system.contract.compiler import Problem


@dataclass(frozen=True, slots=True)
class Trial:
    """Independently present a nonnegative admission gain, or present nothing."""

    cid: str
    probability: float
    gain: float

    def __post_init__(self):
        if not 0 <= self.probability <= 1 or not isfinite(self.gain) or self.gain < 0:
            raise ValueError("invalid conditional offer")


def wave_gain(old: Sequence[float], k: int | None, trials: Sequence[Trial]):
    """Expected increase from fresh offers against sorted unaffected slots.

    Sort by the gain upon success. The j-th success displaces the j-th weakest
    incumbent (including empty slots). Stop the count distribution at k.
    Input numbers may also be exact Fractions.
    """
    if k is not None and (type(k) is not int or k < 0):
        raise ValueError("invalid cardinality")
    if k is None:
        return sum(x.probability * x.gain for x in trials)
    if k == 0 or not trials:
        return 0
    if len(old) > k or any(a < b for a, b in itertools.pairwise(old)) or (old and old[-1] < 0):
        raise ValueError("expected at most K descending nonnegative gains")
    if k >= len(old) + len(trials):
        return sum(x.probability * x.gain for x in trials)
    counts = [1] + [0] * (min(k, len(trials)) - 1)
    total = 0
    for i, x in enumerate(sorted(trials, key=lambda t: -t.gain)):
        p = x.probability
        for j in range(min(i, len(counts) - 1), -1, -1):
            hit = counts[j] * p
            rank = k - 1 - j
            displaced = old[rank] if rank < len(old) else 0
            total += hit * max(0, x.gain - displaced)
            counts[j] -= hit
            if j + 1 < len(counts):
                counts[j + 1] += hit
    return total


class Slots:
    """Query-local ordered index. Upgrades replace, never duplicate, old evidence."""

    def __init__(self, problem: Problem):
        self.problem = problem
        self.k = problem.cardinality.k
        self.ref = problem.query.reference.tier
        self.paid = {}
        self._order = []  # (-gain, candidate id), with the same ties as Problem.admit
        self._indexed = {}
        self.confirmed = 0

    def record(self, cid: str, tier: str, p: float):
        old = self.paid.get(cid)
        if old and (old[0] == self.ref or tier != self.ref):
            raise ValueError("duplicate or non-reference replacement")
        if not 0 <= p <= 1 or (tier == self.ref and p not in (0, 1)):
            raise ValueError("invalid direct evidence")
        if cid in self._indexed:
            self._order.pop(bisect_left(self._order, self._indexed.pop(cid)))
        self.paid[cid] = tier, p
        self.confirmed += int(tier == self.ref and p == 1)
        gain = self.problem.gain(p)
        if gain >= 0 and self.problem.eligible(tier, p):
            self._indexed[cid] = -gain, cid
            insort(self._order, (-gain, cid))

    @property
    def eligible(self):
        return len(self._order)

    @property
    def full(self):
        return self.k is not None and self.eligible >= self.k

    @property
    def mu(self):
        return -self._order[self.k - 1][0] if self.full and self.k else 0

    def leaders(self):
        return tuple(cid for _, cid in self._order[: self.k])

    def selected(self, cid):
        if cid not in self._indexed or self.k == 0:
            return False
        return not self.full or self._indexed[cid] <= self._order[self.k - 1]

    def price_without(self, cid):
        if self.k is None or self.k == 0:
            return 0
        j = self.k if self.selected(cid) else self.k - 1
        return -self._order[j][0] if len(self._order) > j else 0

    def review(self, cid):
        """Conditional reference-review value at the current calibrated posterior."""
        tier, p = self.paid[cid]
        if tier == self.ref:
            raise ValueError("reference is final")
        if self.k == 0:
            return 0
        cutoff = self.price_without(cid)
        if self.selected(cid):
            return (1 - p) * (self.problem.query.F + cutoff)
        return p * (self.problem.query.A - cutoff)

    def window(self, touched: Iterable[str]):
        """Delete touched evidence from K+b, returning retained values and old premium."""
        ids = set(touched)
        if self.k is None:
            return (), sum(-self._indexed[c][0] for c in ids if c in self._indexed)
        before = self._order[: self.k + len(ids)]
        kept = [-neg for neg, c in before if c not in ids][: self.k]
        return tuple(kept), sum(-neg for neg, _ in before[: self.k]) - sum(kept)

    def delta(self, trials: Sequence[Trial]):
        """Joint gain for one wave of fresh S0 and/or direct reference upgrades."""
        ids = {x.cid for x in trials}
        if len(ids) != len(trials):
            raise ValueError("concurrent offers must touch distinct candidates")
        if any(
            x.gain > self.problem.query.A
            or (
                x.cid in self.paid
                and (
                    self.paid[x.cid][0] == self.ref
                    or x.gain != self.problem.query.A
                    or x.probability != self.paid[x.cid][1]
                )
            )
            for x in trials
        ):
            raise ValueError("only a matching paid low item can be reviewed")
        retained, premium = self.window(ids)
        return wave_gain(retained, self.k, trials) - premium

    def safe_to_stop(self, *, pending=False):
        """Structural certificate only. No extrapolation from estimated prevalence."""
        if (
            pending
            or self.problem.full
            or self.problem.query.has_floor
            or self.problem.minimize
            or not self.full
            or self.confirmed < self.k
        ):
            return False
        return all(self.paid[c] == (self.ref, 1) for c in self.leaders())
