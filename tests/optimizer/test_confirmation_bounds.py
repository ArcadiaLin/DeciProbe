"""Compare the multi-unit envelope to an independent exact two-branch recursion."""

from dataclasses import replace
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod
from random import Random

import pytest

from system.contract.compiler import UnsupportedContract
from system.optimizer.confirmation_bounds import (
    Assumptions,
    Confirmation,
    hit_bound,
    truncated_hits,
)

SCOPE = Assumptions(True, True, True, True)


def optimal(menu, capacity, quota):
    @cache
    def visit(remaining, b, k):
        if not k:
            return F()
        best = F()
        for i in remaining:
            x = menu[i]
            other = tuple(j for j in remaining if j != i)
            for cost in x.alternatives:
                left = tuple(v - c for v, c in zip(b, cost, strict=True))
                if min(left) < 0:
                    continue
                best = max(
                    best,
                    x.probability * (1 + visit(other, left, k - 1))
                    + (1 - x.probability) * visit(other, left, k),
                )
        return best

    return visit(tuple(range(len(menu))), capacity, quota)


def test_every_outcome_of_exact_quota_convolution():
    p = (F(0), F(1, 13), F(3, 4), F(4, 7), F(1))
    for k in range(len(p) + 2):
        exact = sum(
            min(k, sum(xs)) * prod(q if bit else 1 - q for bit, q in zip(xs, p, strict=True))
            for xs in product((0, 1), repeat=len(p))
        )
        assert truncated_hits(p, k) == exact


def test_two_resource_two_branch_exact_tree_and_rounding_slack():
    rng = Random(1694)
    tight = 0
    for _ in range(48):
        mask = tuple(
            Confirmation(
                str(i),
                F(rng.randrange(12), 11),
                (
                    (rng.randrange(1, 6), 0),
                    (0, rng.randrange(1, 6)),
                    (rng.randrange(1, 4), rng.randrange(1, 4)),
                ),
            )
            for i in range(4)
        )
        budget = (rng.randrange(5), rng.randrange(5))
        prices = tuple(product((F(), F(1, 4), F(1)), repeat=2))
        for k in (1, 2, 3, 4):
            oracle = optimal(mask, budget, k)
            bound = hit_bound(mask, budget, prices, k, assumptions=SCOPE)
            assert oracle <= bound.upper <= min(k, bound.prefix[-1])
            tight += int(oracle == bound.upper)
            for d in (1, 3, 32):
                grid = hit_bound(mask, budget, prices, k, bins=d, assumptions=SCOPE)
                gaps = [a - b for a, b in zip(grid.prefix, bound.prefix, strict=True)]
                assert all(0 <= x <= F(i, d) for i, x in enumerate(gaps))
                assert 0 <= grid.upper - bound.upper <= max(gaps) <= grid.rounding_slack
    assert 0 < tight < 48 * 4


def test_one_identity_many_confirmations_is_one_supply():
    m = [Confirmation("x", F(3, 5), ((1, 0), (0, 1), (1, 1)))]
    assert hit_bound(m, (2, 2), [(1, 1)], 2, assumptions=SCOPE).upper == F(3, 5)
    with pytest.raises(ValueError, match="duplicate"):
        hit_bound(m + m, (1, 2), [], 2, assumptions=SCOPE)
    with pytest.raises(UnsupportedContract):
        hit_bound(["order"], (1, 1), [], 1, assumptions=SCOPE)
    for field in vars(SCOPE):
        with pytest.raises(UnsupportedContract):
            hit_bound(m, (1, 1), [], 1, assumptions=replace(SCOPE, **{field: False}))
    with pytest.raises(ValueError):
        hit_bound(m, (1, 1), [(0, -1)], 1, assumptions=SCOPE)
    with pytest.raises(ValueError):
        hit_bound(m, (1, 1), [(1,)], 1, assumptions=SCOPE)
    with pytest.raises(ValueError):
        hit_bound(m, (1, 1), [], 1, assumptions=SCOPE, bins=0)


def test_t169_tight_adaptive_example_and_a_strict_relaxation_gap():
    for probs, costs, real, upper in (
        ((F(4, 5), 1, F(3, 5), F(3, 5)), (1, 2, 1, 1), F(46, 25), F(46, 25)),
        ((F(3, 4), F(1, 2), F(1, 2), F(1, 2)), (2, 1, 1, 1), F(44, 32), F(45, 32)),
    ):
        menu = [Confirmation(str(i), p, ((costs[i], 0),)) for i, p in enumerate(probs)]
        assert optimal(menu, (3, 0), 2) == real
        assert hit_bound(menu, (3, 0), [(F(1, 2), 0)], 2, assumptions=SCOPE).upper == upper
