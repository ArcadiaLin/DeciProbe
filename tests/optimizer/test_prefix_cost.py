"""Independent checks of integer tariffs and optimal cuts for all budgets."""

from itertools import product
from math import ceil, nextafter
from pathlib import Path

import numpy as np
import pytest

from system.physical.hardware_cost import HardwareCostSurface, TierCostTable
from system.physical.prefix_cost import prefix_table, prices_ns


def all_cuts(rows, width):
    """Enumerate cut sets directly, with no prefix recurrence or NumPy sums."""
    if not rows:
        return 0, ()
    best = None
    for mask in product((False, True), repeat=len(rows) - 1):
        start = cost = 0
        widths = []
        for end, cut in enumerate((*mask, True), 1):
            if cut:
                w = end - start
                if w > width:
                    break
                widths.append(w)
                cost += sum(row[w - 1] for row in rows[start:end])
                start = end
        else:
            candidate = cost, tuple(-w for w in reversed(widths)), tuple(widths)
            if best is None or candidate < best:
                best = candidate
    return best[0], best[2]


def test_every_prefix_and_budget_matches_exhaustive_cuts():
    rng = np.random.default_rng(7170)
    for n in range(10):
        for width in (1, 2, 3, 6, 64):
            for _ in range(3):
                fees = rng.integers(0, 11, size=(n, width), dtype=np.int64)
                # Exercise strided views as well as repeated and zero fees.
                fees = fees[::-1]
                table = prefix_table(fees)
                oracle = [all_cuts(fees[:j].tolist(), width) for j in range(n + 1)]
                assert table.costs.dtype == np.int64
                assert table.costs.tolist() == [row[0] for row in oracle]
                for j, (_, cuts) in enumerate(oracle):
                    assert table.widths(j) == cuts
                for budget in range(max(table.costs.tolist()) + 2):
                    assert table.affordable(budget) == max(
                        j for j, (fee, _) in enumerate(oracle) if fee <= budget
                    )


def test_affordability_can_skip_expensive_prefixes_and_ties_use_longest_tail():
    fees = np.array([[10, 1], [10, 1], [10, 1], [10, 1]], dtype=np.int64)
    table = prefix_table(fees)
    fees.fill(0)
    assert table.costs.tolist() == [0, 10, 2, 12, 4]
    assert [table.affordable(b) for b in (0, 1, 2, 3, 4, 10, 11)] == [0, 0, 2, 2, 4, 4, 4]
    assert table.widths(3) == (1, 2)
    tied = prefix_table(np.ones((129, 64), dtype=np.int64))
    assert tied.widths(np.int64(129)) == (1, 64, 64)
    assert tied.affordable(np.int64(128)) == 128
    assert tied.affordable(10**30) == 129
    with pytest.raises(ValueError):
        table.costs[2] = 0


def test_overflow_in_losing_cut_does_not_change_winner():
    top = np.iinfo(np.int64).max
    fees = np.array([[top, 1], [top, 2], [0, top]], dtype=np.int64)
    table = prefix_table(fees)
    assert table.costs.tolist() == [0, top, 3, 3]
    assert table.affordable(2) == 0
    assert table.affordable(3) == 3
    assert table.widths(3) == (2, 1)
    exact = prefix_table(np.array([[top], [0]], dtype=np.int64))
    assert exact.affordable(top - 1) == 0
    assert exact.affordable(top) == 2
    with pytest.raises(OverflowError):
        prefix_table(np.array([[top], [1]], dtype=np.int64))


def test_invalid_inputs():
    for fees in (
        np.zeros(2, dtype=np.int64),
        np.zeros((2, 0), dtype=np.int64),
        np.zeros((2, 65), dtype=np.int64),
        np.ones((1, 1)),
        np.array([[-1]], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            prefix_table(fees)
    table = prefix_table(np.zeros((0, 1), dtype=np.int64))
    for count in (-1, 1):
        with pytest.raises(ValueError):
            table.widths(count)
    with pytest.raises(ValueError):
        table.affordable(-1)
    for invalid in (True, 0.5, np.bool_(False)):
        with pytest.raises(TypeError):
            table.affordable(invalid)
        with pytest.raises(TypeError):
            table.widths(invalid)


def synthetic_surface(price):
    tariff = TierCostTable((10,), (1,), ((price,),), choice_multiplier=1.5, context_limit=20)
    return HardwareCostSurface("same-version", {"tier": tariff})


def test_price_per_call_rounding_context_and_cache_separation():
    surface = synthetic_surface(nextafter(1e-9, 1.0))
    tokens = np.array([10, 10, 3], dtype=np.int32)
    fees = prices_ns(surface, "tier", "S0", tokens, 3)
    assert fees.dtype == np.int64
    assert fees.tolist() == [[2, 2, 2]] * 3
    assert prefix_table(fees).costs[-1] == 6
    fees.fill(0)
    assert prices_ns(surface, "tier", "S0", tokens, 3)[0, 0] == 2
    other = synthetic_surface(4e-9)
    assert prices_ns(other, "tier", "S0", tokens, 3)[0, 0] == 4
    assert prices_ns(other, "tier", "S2", tokens, 3)[0, 0] == ceil(4e-9 * 1.5 * 1e9)
    assert prices_ns(surface, "tier", "S0", tokens[:0]).shape == (0, 64)
    with pytest.raises(OverflowError):
        prices_ns(synthetic_surface(1e10), "tier", "S0", tokens)
    for bad in (np.array([0]), np.array([20]), np.array([10.1]), tokens[:, None]):
        with pytest.raises(ValueError):
            prices_ns(surface, "tier", "S0", bad)
    for width in (0, 65):
        with pytest.raises(ValueError):
            prices_ns(surface, "tier", "S0", tokens, width)


def compare_with_scalar(surface):
    for tier, table in surface.tables.items():
        tokens = np.array([1, 95, 96, 129, 320, 321, 320, 4096, table.context_limit - 1])
        for kind in ("S0", "S2"):
            fees = prices_ns(surface, tier, kind, tokens)
            assert fees.tolist() == [
                [ceil(surface.call_cost(tier, kind, int(t), w) * 1e9) for w in range(1, 65)]
                for t in tokens
            ]


def test_binary64_interpolation_preserves_ties_and_extrapolation():
    # Non-power-of-two knots, fractional ns, prices straddling integers,
    # and widths above the last knot exercise all interpolation branches.
    tariff = TierCostTable(
        lengths=(96, 129, 321),
        waves=(2, 7, 48),
        per_call_sec=(
            (2e-9, 3e-9, 4.5e-9),
            (1.5e-9, 2e-9, nextafter(3e-9, 0.0)),
            (1.5e-9, 2e-9, nextafter(3e-9, 1.0)),
        ),
        choice_multiplier=4 / 3,
    )
    compare_with_scalar(HardwareCostSurface("synthetic", {"tier": tariff}))


def test_v2_surface_all_widths_match_scalar_call_cost():
    directory = Path("runs/calibration/hardware-cost-surface-v2")
    if not (directory / "manifest.json").exists():
        pytest.skip("local v2 hardware calibration is unavailable")
    compare_with_scalar(HardwareCostSurface.load(directory))
