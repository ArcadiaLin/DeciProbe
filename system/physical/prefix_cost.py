"""Optimal contiguous cuts for every prefix of a fixed single-tier S0 queue.

The caller supplies distinct, authorized requests in execution order. Costs
are simulated GPU nanoseconds, rounded up per call. This differs from the
binary64 tariff in batching.ordered_batches. A fitted surface alone provides
no guarantee about live hardware charges.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from math import log

import numpy as np
from numpy.typing import NDArray

from system.physical.hardware_cost import HardwareCostSurface, TierCostTable, _interp_1d

_MAX_NS = np.iinfo(np.int64).max
_MAX_WIDTH = 64


def _integer(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError("expected an integer")
    return int(value)


@lru_cache(maxsize=32_768)
def _knots(table: TierCostTable, tokens: int) -> tuple[float, ...]:
    """Share the surface's exact length interpolation across widths and queues."""
    if not 0 < tokens < table.context_limit:
        raise ValueError("unpriced request")
    grid = tuple(float(x) for x in table.lengths)
    return tuple(
        _interp_1d(grid, row, float(tokens), extrapolate_high=True) for row in table.per_call_sec
    )


def prices_ns(
    surface: HardwareCostSurface,
    tier: str,
    kind: str,
    tokens: NDArray[np.integer],
    max_width: int = _MAX_WIDTH,
) -> NDArray[np.int64]:
    """Return ceil(call_cost * 1e9) in input order, column w-1 for actual width w.

    Mirror TierCostTable.estimate_call in binary64. Compute the same scalar
    log weights, then apply each multiply and add separately across lengths.
    Rounding the knots or moving the S2 multiplier changes nanosecond ties.
    """
    max_width = _integer(max_width)
    if not 1 <= max_width <= _MAX_WIDTH:
        raise ValueError("invalid maximum width")
    tokens = np.asarray(tokens)
    if tokens.ndim != 1 or tokens.dtype.kind not in "iu":
        raise ValueError("expected a vector of integer token counts")
    table = surface.tables[tier]
    if not len(tokens):
        return np.empty((0, max_width), dtype=np.int64)
    lengths, inverse = np.unique(tokens, return_inverse=True)
    knots = np.asarray([_knots(table, int(t)) for t in lengths], dtype=np.float64).T
    grid = tuple(log(float(w)) for w in table.waves)
    prices = np.empty((max_width, len(lengths)), dtype=np.float64)
    for width, dest in enumerate(prices, 1):
        x = log(float(width))
        if x <= grid[0]:
            dest[:] = knots[0]
        elif x >= grid[-1]:
            dest[:] = knots[-1]
        else:
            j = bisect_right(grid, x) - 1
            t = (x - grid[j]) / max(grid[j + 1] - grid[j], 1e-12)
            dest[:] = knots[j] * (1.0 - t) + knots[j + 1] * t
    if kind == "S2":
        prices *= table.choice_multiplier
    if not np.isfinite(prices).all() or prices.min() <= 0:
        raise ValueError("unpriced request")
    prices *= 1e9
    np.ceil(prices, out=prices)
    if prices.max() >= 2**63:
        raise OverflowError("per-call nanoseconds exceed int64")
    return prices.T.astype(np.int64)[inverse]


@dataclass(frozen=True, slots=True, eq=False)
class PrefixTable:
    """Minimum bill at each exact count, including the empty prefix."""

    costs: NDArray[np.int64]
    _last: NDArray[np.uint8]
    _suffix: NDArray[np.int64]

    def affordable(self, budget_ns: int) -> int:
        """Longest affordable prefix in O(log n), even if bills decrease."""
        budget_ns = _integer(budget_ns)
        if budget_ns < 0:
            raise ValueError("negative budget")
        # At least one prefix of length >= i fits iff suffix[i] fits.
        return int(self._suffix.searchsorted(min(budget_ns, _MAX_NS), side="right")) - 1

    def widths(self, count: int) -> tuple[int, ...]:
        """Recover a minimum-cost schedule in execution order for this count."""
        count = _integer(count)
        if not 0 <= count < len(self.costs):
            raise ValueError("count outside queue")
        cuts = []
        while count:
            width = int(self._last[count])
            cuts.append(width)
            count -= width
        return tuple(reversed(cuts))


def prefix_table(costs: NDArray[np.int64]) -> PrefixTable:
    """Minimize bills over cuts in O(n W) work and temporary space, O(n) output.

    Each row is one request. For each allowed width w, column w-1 holds its
    price in that batch. A last batch of w calls ending at j adds its exact
    column sum over [j-w, j) to the optimum at j-w. All prefixes are solved
    once, independent of the budgets to be queried.
    """
    costs = np.asarray(costs)
    if costs.ndim != 2 or not 1 <= costs.shape[1] <= _MAX_WIDTH:
        raise ValueError("expected a matrix with 1..64 width columns")
    if costs.dtype != np.int64 or np.any(costs < 0):
        raise ValueError("expected nonnegative int64 prices")
    n, width = costs.shape
    width = min(width, n)
    # A column sum or a trial cut can overflow even when every optimum fits.
    # Use Python integers in that case, and check the optimum on conversion.
    dtype = object if n * int(costs.max(initial=0)) > _MAX_NS else np.int64
    edges = np.empty((width, n + 1), dtype=dtype)
    edges[:, 0] = 0
    np.cumsum(costs[:, :width].T, axis=1, dtype=dtype, out=edges[:, 1:])
    for w, row in enumerate(edges, 1):
        row[w:] -= row[:-w]

    best = np.zeros(n + 1, dtype=dtype)
    last = np.zeros(n + 1, dtype=np.uint8)
    for end, fees in enumerate(edges.T[1:], 1):
        size = min(end, width)
        # Earliest starting point first, so argmin prefers the longest tail.
        candidates = best[end - size : end] + fees[size - 1 :: -1]
        index = int(candidates.argmin())
        best[end] = candidates[index]
        last[end] = size - index

    best = best.astype(np.int64, copy=False)
    suffix = np.empty_like(best)
    np.minimum.accumulate(best[::-1], out=suffix[::-1])
    for array in (best, last, suffix):
        array.flags.writeable = False
    return PrefixTable(best, last, suffix)
