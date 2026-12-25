"""T125. Shared slots for an entire wave, including removal and backfill on upgrades."""

from dataclasses import dataclass
from math import fsum, inf, isfinite


@dataclass(frozen=True, slots=True)
class Hit:
    cid: str
    probability: float
    rank: float
    payoff: float  # conditional expected A*Y-F*(1-Y) given this hit

    def __post_init__(self):
        if not 0 <= self.probability <= 1 or not isfinite(self.payoff) or not isfinite(self.rank):
            raise ValueError("invalid admission")


def top_value(hits, k):
    """Exact for independent one-hit distributions, including signed payoffs and ties."""
    rows = sorted(
        (h for h in hits if h.rank >= 0 and h.probability), key=lambda h: (-h.rank, h.cid)
    )
    if len({h.cid for h in rows}) != len(rows):
        raise ValueError("one distribution per item")
    if k >= len(rows):
        return fsum(h.probability * h.payoff for h in rows)
    slots = int(k)
    if slots < 1:
        return 0.0
    # P(j surviving earlier rows), dropping mass at/above the slot count.
    dp = [1.0]
    values = []
    for row in rows:
        p = row.probability
        values.append(row.payoff * p * fsum(dp))
        if p == 1:
            slots -= 1
            if slots == 0:
                break
            del dp[slots:]
        else:
            if len(dp) < slots:
                dp.append(0.0)
            for j in range(len(dp) - 1, 0, -1):
                dp[j] += p * (dp[j - 1] - dp[j])
            dp[0] *= 1 - p
    return fsum(values)


class Boundary:
    """One current result index shared by all actions in this proposal."""

    def __init__(self, store, k, touched):
        self.k = k
        self.old = 0.0
        self.fixed = ()
        self.cut = None
        if k == inf:
            self.old = fsum(max(0.0, store.index.gain(i) or 0.0) for i in touched)
            return
        if k == 0:
            return
        # At most b upgrades remove incumbents and at most b additions can enter.
        # An earlier unaffected prefix cancels on both sides. V2 sorted by (-gain, id).
        k = int(k)
        b = len(touched)
        original = store.index._pos[: k + b]
        self.old = fsum(-v for v, i in original[:k] if i in touched)
        kept = [(v, i) for v, i in original if i not in touched]
        if len(kept) >= k:
            self.cut = kept[k - 1]
        start = min(max(0, k - b), len(kept))
        self.k = k - start
        prefix_left = k - sum(i in touched for _, i in original[:k])
        self.old += fsum(-v for v, i in kept[start:prefix_left])
        self.fixed = tuple(Hit(i, 1.0, -v, -v) for v, i in kept[start:k])

    def threshold(self, cid):
        if self.cut is None:
            return 0.0, True
        return -self.cut[0], cid < self.cut[1]

    def delta(self, hits):
        return top_value((*self.fixed, *hits), self.k) - self.old


def collapse(cid, estimate, A, F, mu):
    """Compress surviving outcomes after the fixed cutoff, preserving mean signed payoff."""
    value = A * estimate.admit_p - F * (1.0 - estimate.admit_p)
    # A survivor always ranks above the cutoff, even if the score is poorly calibrated.
    from math import nextafter

    return Hit(cid, estimate.accept_mass, max(nextafter(mu, inf), value), value)
