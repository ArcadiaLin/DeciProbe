"""Exact contiguous batching for a known, fixed, single-tier queue of S0 calls."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from system.dm.records import ActionSpec

from .waves import Prices

# All binary64 call prices on the public surface are exactly representable here.
# Reject a different tariff if the unit is too coarse, never round an edge down.
_SCALE = 1 << 96


@dataclass(frozen=True)
class BatchPlan:
    count: int
    widths: tuple[int, ...]
    cost: float


def ordered_batches(
    queue: Iterable[ActionSpec], prices: Prices, budget: float, width: int = 64
) -> BatchPlan:
    """Maximize affordable prefix length, then minimize its actual bill in O(n W).

    Each DP edge prices its own final width. Per-width sliding sums avoid
    O(W²) work at a prefix. Positive row minima allow a safe early cut even
    with nonmonotone *total* prices. The longer last batch wins exact ties.
    """
    if not isfinite(budget) or budget < 0 or type(width) is not int or not 1 <= width <= 64:
        raise ValueError("invalid budget or width")
    num, den = budget.as_integer_ratio()
    cap = (num * _SCALE) // den
    best, lower = 0, 0
    dp, last = [0], [0]
    window = [0] * width
    tail = deque(maxlen=width)
    tier = None
    seen = set()
    for j, a in enumerate(queue, 1):
        if a.kind != "S0" or (tier is not None and a.tier != tier) or a.key in seen:
            raise ValueError("require a fixed queue of distinct single-tier direct calls")
        tier = a.tier
        seen.add(a.key)
        row = prices.integer_row(a, _SCALE, width)
        lower += min(row)
        if lower > cap:
            break
        bill = None
        cut = 0
        for idx, fee in enumerate(row):
            w = idx + 1
            window[idx] += fee
            if j < w:
                continue
            if j > w:
                window[idx] -= tail[-w][idx]
            new = dp[j - w] + window[idx]
            if bill is None or new <= bill:
                bill, cut = new, w
        tail.append(row)
        dp.append(bill)
        last.append(cut)
        if bill <= cap:
            best = j
    j, cuts = best, []
    while j:
        cuts.append(last[j])
        j -= last[j]
    return BatchPlan(best, tuple(reversed(cuts)), dp[best] / _SCALE)
