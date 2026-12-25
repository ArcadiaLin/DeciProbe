"""Exhaustive small-block oracle independent of the production hull construction."""

import random
from fractions import Fraction
from itertools import product

import pytest

from system.dm.records import ActionSpec
from system.physical.allocation import Offer, allocate
from system.physical.waves import Prices, WaveQueue, quote_wave
from system.reference.planner import select_programs
from system.statistics.estimates import Bins, Estimates, Inputs, Sample


def point(cid, tier="lo"):
    return ActionSpec(f"{tier}-{cid}", "S0", tier, (cid,), 10, 1)


def group(ids=("x", "y")):
    return ActionSpec("group-" + "".join(ids), "S1", "lo", ids, 10, 1, k=len(ids))


def fractional_oracle(options, budget):
    """Enumerate supported lines and all pairwise intersections of block alternatives."""
    prices = {Fraction()}
    for block in options:
        for (x, y), (a, b) in product(block, repeat=2):
            if x != a and (y - b) * (x - a) > 0:
                prices.add(Fraction(y - b, x - a))
    return min(
        price * budget + sum(max(y - price * x for x, y in opt) for opt in options)
        for price in prices
    )


def test_relaxation_matches_exact_multi_block_dual_and_bounds_integer_optimum():
    rng = random.Random(20261211)
    for _ in range(40):
        offers, alternatives = [], []
        for pair in (("x", "y"), ("a", "b")):
            items = []
            for c in pair:
                menu = [(0, 0)]
                for tier in ("lo", "hi"):
                    fee, gain = rng.randint(1, 8), rng.randint(-2, 10)
                    offers.append(Offer(point(c, tier), gain, fee))
                    menu.append((fee, gain))
                items.append(menu)
            g = group(pair)
            fee, gain = rng.randint(1, 12), rng.randint(-2, 19)
            offers.append(Offer(g, gain, fee, tuple((point(c), 0.25) for c in pair)))
            alternatives.append(
                [(fee, gain)] + [(p + q, u + v) for (p, u), (q, v) in product(*items)]
            )
        for budget in (0, 2, 6, 13, 40):
            result = allocate(offers, budget)
            optimum = max(u + v for (p, u), (q, v) in product(*alternatives) if p + q <= budget)
            assert result.relaxed_gain == pytest.approx(
                float(fractional_oracle(alternatives, budget))
            )
            assert result.plan.gain <= optimum <= result.relaxed_gain + 1e-8
            assert result.plan.cost <= budget
            bought = [c for a in result.plan.offers for c in a.action.members]
            assert len(bought) == len(set(bought))


def test_price_envelope_blocks_even_a_model_that_never_opens():
    prices = Prices(lambda tier, kind, tokens, w: 7 if w == 4 else 1)
    verify = tuple((point(c), 0) for c in ("x", "y"))
    g = prices.offer(group(), 1.5, verify)
    wave = quote_wave((g,), prices)
    assert wave.predicted == 1 and wave.reserve == 15
    queue = WaveQueue((g,), prices, {"x": 0, "y": 1})
    assert queue.pop(14) is None
    assert queue.pop(15) == wave
    assert queue.pop(16) is None


def test_tail_repricing_and_conflicts():
    # Width 3 fits while 4 does not. Singleton has worse throughput.
    prices = Prices(lambda tier, kind, tokens, w: 4 if w == 1 else 1)
    points = [prices.offer(point(c), 1) for c in "xyab"]
    rank = {c: i for i, c in enumerate("xyab")}
    assert len(WaveQueue(points, prices, rank).pop(3).offers) == 3
    pairs = [
        prices.offer(group(ids), 1, tuple((point(c), 0.25) for c in ids))
        for ids in (("x", "y"), ("y", "a"))
    ]
    with pytest.raises(ValueError, match="disjoint"):
        allocate(points + pairs, 10)
    with pytest.raises(ValueError, match="overlap"):
        WaveQueue(points + pairs, prices, rank)
    with pytest.raises(ValueError, match="same-tier"):
        prices.offer(group(), 1, ((point("y"), 1), (point("x"), 0)))


def test_excluded_folds_missing_shapes_and_preference_rule():
    x, y = Inputs(point("x"), 0, 10), Inputs(point("y"), 1, 20)
    bins = Bins.fit((x, y))
    data = [Sample(x, 2, (), 0), Sample(y, -1, (), 1)]
    model = Estimates(bins, (s for s in data if s.fold != 0))
    assert model.predict(x) == (-1,)
    assert model.predict(Inputs(point("z", "hi"), 0, 10)) is None
    assert select_programs([(7, True), (8, False), (7, True)]) == (1, 0)
    assert select_programs([(7, True), (10, False), (9, True)]) == (1, 2)
    assert select_programs([(None, True), (10, True)]) == (0, 0)
