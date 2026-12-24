"""Independent prefix and group accounting checks with no local data."""

from itertools import pairwise, product
from random import Random

import pytest

from experiments.v3_pilot_audit import group_contribution, ordered_capacity, units


def test_all_contiguous_partitions():
    rng = Random(20261224)
    for n in range(1, 9):
        for _ in range(12):
            prices = [tuple(rng.randrange(1, 10) for _ in range(4)) for _ in range(n)]
            best = [0]
            for j in range(1, n + 1):
                bills = []
                for mask in product((0, 1), repeat=j - 1):
                    ends = [0] + [i for i, b in enumerate(mask, 1) if b] + [j]
                    if any(b - a > 4 for a, b in pairwise(ends)):
                        continue
                    bills.append(
                        sum(prices[k][b - a - 1] for a, b in pairwise(ends) for k in range(a, b))
                    )
                best.append(min(bills))
            for budget in (0, 4, 9, 18, 90):
                size, widths, costs = ordered_capacity(prices, budget)
                assert size == max(i for i, c in enumerate(best) if c <= budget)
                assert costs == best[: len(costs)]
                assert sum(widths) == size
                paid = cursor = 0
                for w in widths:
                    paid += sum(row[w - 1] for row in prices[cursor : cursor + w])
                    cursor += w
                assert paid == best[size]


def test_nonmonotone_total_price_and_rounding_bound():
    assert ordered_capacity([(8, 1), (9, 2)], 3) == (2, (2,), [0, 8, 3])
    assert ordered_capacity([], 3) == (0, (), [0])
    with pytest.raises(ValueError, match="rounding"):
        ordered_capacity([(units(0.1),), (units(0.2),)], units(0.3), units(1e-8))
    with pytest.raises(ValueError, match="positive"):
        ordered_capacity([(0, 1)], 2)


def test_group_accounting_includes_closed_members_and_lost_outside_returns():
    wave = {
        "requests": [{"kind": "S1", "members": ["a", "b"]}, {"kind": "S2", "members": ["c", "d"]}],
        "results": [{"gate": {"verify": []}}, {"gate": {"verify": [1]}}],
    }
    target = {"a": 1, "b": 0, "c": 0, "d": 1, "e": 1}
    direct = {"returned": ["b", "e"]}
    grouped = {"waves": [wave], "returned": ["d"]}
    assert group_contribution(grouped, direct, target) == {
        "inside": 3,
        "outside": -2,
        "closed_positives": 1,
    }
    with pytest.raises(ValueError, match="unconfirmed"):
        group_contribution(grouped | {"returned": ["a"]}, direct, target)
