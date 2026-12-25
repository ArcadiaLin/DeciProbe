"""Independent small checks of grade-pair screening and its scope."""

from itertools import permutations, product

import numpy as np
import pytest

from experiments.v3_unified.model_choice import Queue, best_cut, choose, prefix_values
from system.v3.unified.domain import Menu


def test_every_prefix_with_one_shared_quota_against_complete_sort():
    rng = np.random.default_rng(11)
    for n in range(1, 16):
        keys = rng.permutation(n)
        ids = rng.permutation(n)
        y = rng.integers(2, size=n)
        p = rng.choice([0.0, 0.25, 1 / 3, 0.5, 5 / 7, 0.9, 1.0], size=n)
        for fp, k in product((1, 5), (1, 2, 6, None)):
            v = prefix_values(ids, p, y, fp, k, keys)

            def merit(i, p=p, fp=fp):
                return 2 * p[i] - fp * (1 - p[i])

            for end in range(n + 1):
                order = sorted(
                    (i for i in range(end) if merit(i) >= 0),
                    key=lambda i: (-merit(i), keys[ids[i]]),
                )
                expected = sum(2 if y[ids[i]] else -fp for i in order[:k]) - min(
                    int(y.sum()), k or n
                )
                assert v[end] == expected


def test_one_precommitted_cut_all_seeds_against_scalar_loop():
    rng = np.random.default_rng(19)
    for n in range(1, 13):
        fees = np.column_stack((np.zeros(5, dtype=int), rng.integers(1, 13, size=(5, n))))
        values = rng.integers(-8, 6, size=fees.shape)
        positives = np.maximum.accumulate(rng.integers(0, 6, size=fees.shape), axis=1)
        for every, eps, cap in product((False, True), (None, 2, 8), (1, 4, 10, 12)):
            minimum = rng.integers(1, n + 2, size=5) if every else np.zeros(5, dtype=int)
            opt = best_cut(fees, values, positives, minimum, cap, 5, eps)
            points = []
            for cut in range(n + 1):
                js = [max(i for i in range(cut + 1) if fee[i] <= cap) for fee in fees]
                if any(i < j for i, j in zip(js, minimum, strict=True)):
                    continue
                u = sum(values[i, j] for i, j in enumerate(js))
                bill = sum(fees[i, j] for i, j in enumerate(js))
                if eps is not None and (min(js) != n or 5 * 5 - u > 5 * eps):
                    continue
                points.append(
                    (-u, bill, cut, sum(js), sum(positives[i, j] for i, j in enumerate(js)))
                )
            if points:
                assert opt is not None
                assert (
                    -opt["utility"],
                    opt["bill"],
                    opt["cut"],
                    opt["read"],
                    opt["supply"],
                ) == min(points)
            else:
                assert opt is None


def test_width_split_and_cut_price_every_legal_partition():
    n = 6
    rng = np.random.default_rng(54)
    m = Menu(
        tuple(map(str, range(n))),
        np.array([4, 1, 0, 2, 1, 1]),
        {4: rng.permutation(n)},
        ("A", "B"),
        {t: rng.integers(3, 21, (n, 64)) for t in range(2)},
    )

    def tariff(t, ids):
        if not ids:
            return 0
        return min(
            sum(m.costs[t][i, w - 1] for i in ids[:w]) + tariff(t, ids[w:])
            for w in range(1, len(ids) + 1)
        )

    for a, b in permutations(range(2)):
        for rule in ("price", "lex", "parity"):
            q = Queue.build(m, 4, "lexical", rule, ((a,), (b,)))
            order = m.order(4, "lexical")
            if rule == "parity":
                sides = np.arange(n) % 2
            else:
                signal = m.lexical if rule == "lex" else m.costs[0][:, 31]
                sides = (signal[order] > np.median(signal)).astype(int)
            for j in range(n + 1):
                price = sum(
                    tariff(t, [order[i] for i in range(j) if sides[i] == k])
                    for k, t in enumerate((a, b))
                )
                assert price == q.prices((a, b))[j]
                packed = q.plan((a, b), j, price)
                packed.verify(m, price)
                assert packed.count == j and packed.cost == price


def test_pair_must_beat_the_best_of_all_grades_and_preserve_unresolved():
    def row(grades, u, c):
        return {
            "grades": grades,
            "utility": u,
            "bill": c,
            "order": "lexical",
            "cut": 3,
            "rule": "parity" if len(grades) > 1 else "single",
        }

    rs = [row("0", 1, 7), row("3", 4, 6), row("01", 4, 3)]
    base, mix, picked, key = choose(rs, False)
    assert key == "tie" and base == picked == rs[1] and mix == rs[2]
    assert choose(rs, False, "01")[-1] == "win"
    assert choose(rs, True)[2] == rs[2]
    assert choose([], False) == (None, None, None, "neither")
    with pytest.raises(ValueError, match="positive K"):
        prefix_values(np.array([0]), np.array([1]), np.array([1]), 1, 0, np.array([0]))
