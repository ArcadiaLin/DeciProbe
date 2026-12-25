"""One wave market for fresh, grouped, seated and reserve-list alternatives.

Only ranked prefixes enter the final comparison. The finite-K convolution is
exact for the supplied independent two-point offers, not for the unknown joint
law of real group members. A nonpositive estimate is not a dominance proof.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from system.physical.quota import Trial, wave_gain

from .session import Session, cover_bound


def top(order, ids, value, n):
    if len(ids) > n:
        margin = -np.partition(-value, n - 1)[n - 1]
        ix = np.flatnonzero(value > margin)
        eq = np.flatnonzero(value == margin)
        if n - len(ix) < len(eq):
            eq = eq[np.argpartition(order[ids[eq]], n - len(ix) - 1)[: n - len(ix)]]
        keep = np.concatenate((ix, eq))
        ids, value = ids[keep], value[keep]
    return ids[np.lexsort((order[ids], -value))]


@dataclass(frozen=True)
class Bid:
    tier: int
    kind: str
    purpose: str
    ids: np.ndarray
    gross: float
    price: float
    hold: int

    @property
    def priority(self):
        return self.gross / self.price, self.gross, -self.price


def _fees(prices):
    # Diagonal j is the price of all j+1 rows at width j+1.
    n = len(prices)
    return prices[:, :n].cumsum(axis=0).diagonal()


class Round:
    def __init__(self, s: Session):
        self.s = s
        self.q = q = s.problem.query
        self.k = q.limit
        self.best = None
        self.funded = False
        self.current = np.where(
            s.tiers >= 0, np.maximum(0.0, q.A * s.scores - q.F * (1 - s.scores)), 0.0
        )
        if s.problem.contract.evidence == "reference_only":
            self.current[s.tiers != s.mapping.ref] = 0.0
        self.mu = self.next = 0.0
        if self.k:
            # Replacing b direct receipts needs at most K+b incumbents.
            ids = np.flatnonzero(self.current > 0)
            self.leading = ids[np.argsort(-self.current[ids], kind="stable")[: self.k + 64]]
            self.values = self.current[self.leading]
            if len(self.values) >= self.k:
                self.mu = self.values[self.k - 1]
            if len(self.values) > self.k:
                self.next = self.values[self.k]
        self.bids = 0

    def _gain(self, ids, rate, gain, upgrade):
        if self.k is None:
            return float(gain.sum() - (self.current[ids].sum() if upgrade else 0.0))
        if self.k == 0:
            return 0.0
        current = self.values[: self.k]
        premium = 0.0
        if upgrade:
            kept = self.values[~np.isin(self.leading, ids)][: self.k]
            premium = float(current.sum() - kept.sum())
            current = kept
        if len(current) + len(ids) <= self.k:
            return float(gain.sum() - premium)
        offers = [
            Trial(str(i), float(np.clip(p, 0, 1)), max(0.0, min(self.q.A, float(g / p))))
            for i, p, g in zip(ids, rate, gain, strict=True)
            if p > 0
        ]
        return wave_gain(current.tolist(), self.k, offers) - premium

    def _submit(self, bid: Bid):
        self.bids += 1
        if bid.gross > 1e-12 and (self.best is None or bid.priority > self.best.priority):
            self.best = bid

    def direct(self, tier, ids, rate, gain, priority, rank, *, upgrade=False):
        # All arrays except rank are aligned to the proposed ids.
        if not len(ids):
            return
        prices = self.s.menu.costs[tier]
        good = np.isfinite(priority) & (priority > 0)
        if not good.any():
            return
        valid = np.flatnonzero(good)
        pos = top(rank[ids], valid, priority[valid], 64)
        calls = ids[pos]
        fees = _fees(prices[calls])
        fits = np.flatnonzero(fees <= self.s.available)
        if not len(fits):
            return
        self.funded = True
        # First rank widths by their individual opportunity scores. Compare
        # the best such prefix to a singleton and a quota-sized prefix.
        approx = priority[pos] * prices[calls, 63]
        slope = approx.cumsum()[fits] / fees[fits]
        best = int(fits[slope.argmax()]) + 1
        widths = {best}
        if self.k is not None:
            widths.add(int(fits[0]) + 1)
            target = max(1, self.k - len(self.leading))
            if target <= len(calls) and fees[target - 1] <= self.s.available:
                widths.add(target)
        for w in sorted(widths):
            chosen = pos[:w]
            delta = self._gain(calls[:w], rate[chosen], gain[chosen], upgrade)
            self._submit(
                Bid(
                    tier,
                    "S0",
                    "upgrade" if upgrade else "scan",
                    calls[:w],
                    delta,
                    int(fees[w - 1]),
                    int(fees[w - 1]),
                )
            )

    def group(self, tier, kind, ids, members, activation, gain, continuation, rank):
        """Propose disjoint, same-size, complete native requests from one layout."""
        if not len(ids):
            return
        size = members.shape[1]
        g = self.s.menu.groups.costs[tier, kind]
        n = 64 // size
        score = (gain - self.mu * activation) / (continuation + g[ids, n - 1])
        valid = np.flatnonzero(score > 0)
        if not len(valid):
            return
        pos = top(rank, valid, score[valid], n)
        calls = ids[pos]
        fees = _fees(g[calls])
        # A group with a low mean bill may still be unfundable.
        for w in range(len(calls), 0, -1):
            chosen = pos[:w]
            check = members[chosen].ravel()
            bill = int(fees[w - 1])
            if bill > self.s.available:
                continue
            escrow = cover_bound(self.s.menu.costs[tier], check)
            if bill + escrow > self.s.available:
                continue
            self.funded = True
            delta = self._gain(
                check,
                np.repeat(activation[chosen] / size, size),
                np.repeat(gain[chosen] / size, size),
                False,
            )
            self._submit(
                Bid(
                    tier,
                    kind,
                    "reduce",
                    calls[:w],
                    delta,
                    float(bill + continuation[chosen].sum()),
                    bill + escrow,
                )
            )
            break

    def reviews(self, laws, discount=None):
        """Value both eviction and promotion on the *shared* top-K."""
        s = self.s
        ref = s.mapping.ref
        for high in s.menu.tiers:
            if high == s.menu.tiers[0]:
                continue
            ids = np.flatnonzero((s.tiers >= 0) & (s.tiers < high) & (s.tiers != ref))
            if not len(ids):
                continue
            old = self.current[ids]
            cutoff = np.where(old > self.mu, self.next, self.mu)
            if high == ref:
                rate = s.scores[ids]
                gain = rate * self.q.A
            else:
                rate = np.zeros(len(ids))
                gain = np.full(len(ids), -np.inf)
                for low in s.menu.tiers:
                    law = laws.get((low, high))
                    if law:
                        idx = np.flatnonzero(s.tiers[ids] == low)
                        rate[idx], gain[idx] = law.forecast(s.scores[ids[idx]])
            merit = gain - rate * cutoff - np.maximum(0.0, old - cutoff)
            if discount is not None and high == ref:
                # A proposal-only perturbation. The bid is valued against
                # the paid low score, without assigning admission to neighbors.
                adjusted = np.clip(rate + discount[ids], 0.0, 1.0)
                merit = np.where(
                    old > cutoff,
                    (1 - adjusted) * (self.q.F + cutoff),
                    adjusted * (self.q.A - cutoff),
                )
            priority = merit / s.menu.costs[high][ids, 63]
            if self.k:
                for mask in (old >= self.mu, old < self.mu):
                    self.direct(
                        high,
                        ids[mask],
                        rate[mask],
                        gain[mask],
                        priority[mask],
                        s.menu.ranks[s.seed],
                        upgrade=True,
                    )
            else:
                self.direct(high, ids, rate, gain, priority, s.menu.ranks[s.seed], upgrade=True)
