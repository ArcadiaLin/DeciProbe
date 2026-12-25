from itertools import combinations, product

import numpy as np
import pytest

from eval.scoring import paired_difference, score, utility
from eval.stats import Interval, bh_with_ci, paired_cluster_bootstrap, paired_dyadic_bootstrap

OBJECTIVES = {"U_bal": (1, 1, 1), "U_hp": (1, 5, 1), "U_hr": (1, 1, 5), "U_htp": (3, 1, 1)}


@pytest.mark.parametrize("limit", [0, 1, 2, 3, None])
def test_paired_difference_matches_totals(limit):
    ids = set(range(3))
    sets = [
        set(s)
        for k in range(4)
        if limit is None or k <= limit
        for s in combinations(sorted(ids), k)
    ]
    for w, y in product(OBJECTIVES.values(), product([0, 1], repeat=3)):
        k = float("inf") if limit is None else limit
        known = dict(enumerate(y))
        positives = {x for x in ids if known[x]}

        def total(s, positives=positives, y=y, w=w, k=k):
            return (
                w[0] * len(positives & s)
                - w[1] * len(s - positives)
                - w[2] * (min(k, sum(y)) - len(positives & s))
            )

        for left, right in product(sets, repeat=2):
            expected = total(left) - total(right)
            assert paired_difference(left, right, known, w[0] + w[2], w[1]) == expected
            assert utility(left, known, k, *w) == total(left)
            assert score(left, known, k, *w)["utility"] == total(left)


def test_paired_bootstrap_and_multiple_tests():
    a = [1, 3, 1, 2, 1, 1]
    b = np.zeros(6)
    left = list("aabbcc")
    right = list("bcacba")
    ci = paired_cluster_bootstrap(left, a, b)
    assert ci.low > 0 and ci.p == 0
    assert ci == paired_cluster_bootstrap(left, a, b)
    dyadic = paired_dyadic_bootstrap(left, right, a, b)
    assert dyadic.clusters == 3 and dyadic.low > 0 and dyadic.difference == 1.5
    assert dyadic == paired_dyadic_bootstrap(right, left, a, b)
    assert bh_with_ci(
        [ci, dyadic, Interval(0.1, -0.1, 0.2, 0.001, 3), Interval(-1, -2, -0.5, 0.3, 10)]
    ) == [True, True, False, False]
    assert not bh_with_ci([paired_cluster_bootstrap([1, 1], [2, 3], [0, 1])])[0]
    with pytest.raises(ValueError):
        paired_dyadic_bootstrap(left, right, a, b[:-1])
