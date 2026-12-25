"""Independent prefix and group accounting checks with no local data."""

from itertools import pairwise, product
from random import Random
from types import SimpleNamespace

import pytest

from experiments.mechanisms.capacity import (
    group_contribution,
    ordered_capacity,
    units,
    width_comparison,
)
from system.physical.adaptive_batch import BatchParams, choose_wave_size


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


@pytest.mark.parametrize(("discount", "expected"), [(0.07, 32), (0.13, 64)])
def test_leading_discount_against_adaptive_scores(discount, expected):
    def price(w):
        return {32: 1, 64: 1 - discount}.get(w, 2)

    params = BatchParams()
    width, batch = choose_wave_size(params, price, float("inf"), 0, 0.5, params.beta0, 64)
    assert width == expected
    batch["available"] = 64
    batch["scores"] = {str(w): score for w, score in batch["scores"].items()}
    wave = {
        "requests": [{"kind": "S0", "members": ["c"], "tier": "low"}],
        "policy": {"batch": batch},
    }
    doc = {"config": {"contract": {"limit": None}}, "waves": [wave, {}]}
    surface = SimpleNamespace(call_cost=lambda _tier, _kind, _tokens, w: price(w))
    tokens = {("c", "low"): 10}
    report = width_comparison(doc, tokens, surface)
    assert report["targets"] == {expected: 1}
    assert report["by_beta"]["0.005"] == pytest.approx(
        {
            "count": 1,
            "minimum_discount": discount,
            "maximum_discount": discount,
            "required_discount": 32 / 263,
        }
    )
    batch["scores"]["64"] *= 2
    with pytest.raises(ValueError, match="batch scores"):
        width_comparison(doc, tokens, surface)
    doc["config"]["contract"]["limit"] = 1
    with pytest.raises(ValueError, match="finite quotas"):
        width_comparison(doc, tokens, surface)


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
