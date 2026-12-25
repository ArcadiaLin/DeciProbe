"""Independent finite counterchecks. No policy or model dispatch."""

from fractions import Fraction as F
from itertools import combinations, product
from math import comb
from random import Random

import numpy as np
from certificates import analyze, bound_bill, resolution, ticket_design
from common_law import envelope, maximum, minimax
from library import threshold
from resources import floor_cost, need_unobserved
from sampling import exact, least


def test_statistics():
    # Different optimization: maximize Bayes error over every breakpoint
    # of the prior, never using monotone likelihood or a hypergeometric CDF.
    size = 0
    for n in range(1, 11):
        for l, h in combinations(range(n + 1), 2):
            errors = []
            for k in range(n + 1):

                def mass(t, x, n=n, k=k):
                    return F(comb(t, x) * comb(n - t, k - x), comb(n, k))

                pairs = [(mass(h, x), mass(l, x)) for x in range(k + 1)]
                priors = {F(0), F(1), *(b / (a + b) for a, b in pairs if a + b)}
                optimum = max(sum(min(p * a, (1 - p) * b) for a, b in pairs) for p in priors)
                law = exact(n, h, l, k)
                assert optimum == law.error
                rule = [
                    0 if x < law.cut else 1 if x > law.cut else law.high_at_cut
                    for x in range(k + 1)
                ]
                for t in range(n + 1):
                    rate = sum(mass(t, x) * r for x, r in enumerate(rule))
                    assert not (t <= l and rate > optimum)
                    assert not (t >= h and 1 - rate > optimum)
                assert not errors or optimum <= errors[-1]
                errors.append(optimum)
                size += 1
            for alpha in (F(1, 20), F(1, 5), F(0)):
                assert least(n, h, l, alpha) == next(i for i, v in enumerate(errors) if v <= alpha)
    print("two-world exact tests vs all prior breakpoints", size)


def test_assignment():
    rng = Random(43217)
    for _ in range(450):
        n = rng.randint(1, 7)
        signs = np.asarray(rng.choices([-3, -2, -1, 1, 2, 3], k=n))
        y = np.asarray(rng.choices([0, 1], k=n))
        mask = np.asarray(rng.choices([False, True], k=n))
        x = rng.randint(-4, 4)
        margin = int(x + y @ signs)
        vals = []
        ids = set(np.flatnonzero(~mask))
        for bits in product([0, 1], repeat=len(ids)):
            test = y.copy()
            test[list(ids)] = bits
            vals.append((int(x + signs @ test), set(np.flatnonzero(test != y))))
        prices = np.ones((n, 4), dtype=np.int64)
        obs, _ = analyze(margin, signs, y, mask, prices, 1)
        assert (obs["low_raw"], obs["high_raw"]) == (
            min(a for a, _ in vals),
            max(a for a, _ in vals),
        )
        if margin:
            weak = [s for d, s in vals if d * margin <= 0]
            rev = [s for d, s in vals if d * margin < 0]
            assert min(map(len, weak), default=None) == obs["flips_to_weak"]
            assert min(map(len, rev), default=None) == obs["flips_to_reverse"]
            m = next(
                i
                for i in range(n + 1)
                if any(all(set(g) & w for w in weak) for g in combinations(ids, i))
            )
            assert obs["reveal_for_strict"] == m
        weights = np.abs(signs[~mask])
        bottom = obs["low_raw"]
        assert ticket_design(bottom, weights)["k"] == obs["strict_upper_k"]
        m_max = min(-bottom, obs["high_raw"])
        assert resolution(bottom, weights) == next(
            (m for m in range(1, m_max + 1) if ticket_design(bottom, weights, m)["k"] <= 4), None
        )
    print("all bit completions, minimal flips, revealing sets and resolution", 450)


def test_separation():
    cases = 0
    for a, b, c, x, y, z in product(range(4), repeat=6):
        v = dict(enumerate((a, b, c)))
        p = dict(enumerate((x, y, z)))
        for tau in range(1, 4):
            good = {i for i in v if v[i] >= tau}
            if len(good) in (0, 3):
                continue
            width, t = threshold(p, v, good)
            # Enumerate all critical crossing times, then inspect every
            # intervening interval. No algebraic ratio-of-maxes formula.
            changes = {F(0), F(1)}
            for i, j in combinations(range(3), 2):
                den = p[i] - p[j] + v[j] - v[i]
                if den and 0 < F(p[i] - p[j], den) < 1:
                    changes.add(F(p[i] - p[j], den))
            previous = None
            for left, right in zip(sorted(changes), sorted(changes)[1:], strict=False):
                s = (left + right) / 2
                score = [s * v[i] + (1 - s) * p[i] for i in v]
                every = all(i in good for i, x0 in enumerate(score) if x0 == max(score))
                assert every == (float(s) > t)
                if previous is False and every:
                    assert abs(float(left) - t) < 1e-10
                previous = every
            # At the critical radius an adversarial exact solver can tie.
            assert max(2 * v[i] - width for i in good) == max(
                2 * v[j] + width for j in set(v) - good
            )
            cases += 1
    print("all three-arm forecast interpolation tests", cases)


def test_lp():
    rng = Random(618)
    n_tests = 0
    for _ in range(110):
        rows = rng.randint(2, 6)
        a = np.array([rng.randrange(-12, 13) for _ in range(rows)], dtype=np.int64)
        g = np.array(
            [[rng.randrange(-13, 14), rng.randrange(-13, 14)] for _ in range(rows)], dtype=np.int64
        )
        # The arrangement of affine value lines and the boundary of the
        # square contains an optimum. Enumerate intersections in rationals.
        edges = [(1, 0, b) for b in (0, 1)] + [(0, 1, b) for b in (0, 1)]
        for i, j in combinations(range(rows), 2):
            edges.append((*map(int, g[i] - g[j]), int(a[j] - a[i])))
        exact_max = []
        gaps = []
        new = np.arange(1, rows, 2)
        base = np.arange(0, rows, 2)
        for (u, v, b), (w, z, c) in combinations(edges, 2):
            det = u * z - v * w
            if not det:
                continue
            x, y = F(z * b - v * c, det), F(u * c - w * b, det)
            if not (0 <= x <= 1 and 0 <= y <= 1):
                continue
            f = [int(s) + int(m) * x + int(n) * y for s, (m, n) in zip(a, g, strict=True)]
            exact_max.append(max(f))
            gaps.append(max(f) - max(f[j] for j in base))
        for result, oracle in [
            (minimax(a, g), min(exact_max)),
            (envelope(a, g, new, base), min(gaps)),
            (maximum(a, g, new, base), max(gaps)),
        ]:
            lo, hi = result
            assert lo <= oracle <= hi and hi - lo < F(1, 100)
            n_tests += 1
    print("primal and dual LP bounds vs exact arrangements", n_tests)


def test_physical():
    rng = Random(222)
    total = 0
    for _ in range(90):
        n = rng.randint(1, 8)
        price = np.array([rng.randrange(1, 30) for _ in range(n)])
        low = np.array([rng.randrange(s + 1) for s in price])
        bills = np.array(
            [[rng.randrange(1, 200) for i in range(6)] for j in range(n)], dtype=np.int64
        )
        for k in range(n + 1):
            lo, hi = bound_bill(bills, k)
            direct = []
            for ids in combinations(range(n), k):
                chosen = list(ids)
                direct.append(int(price.sum() - (price - low)[chosen].sum()))
                best = [0]
                for r in range(1, k + 1):
                    best.append(
                        min(
                            best[r - w] + int(bills[chosen[r - w : r], w - 1].sum())
                            for w in range(1, min(r, 6) + 1)
                        )
                    )
                assert lo <= best[-1] <= hi
                total += 1
            val = floor_cost(price, low, F(k))
            assert val == min(direct)
            q = need_unobserved(price, low, int(val))
            assert q <= k and floor_cost(price, low, q) == val
            if k < n:
                half = floor_cost(price, low, F(k) + F(1, 2))
                assert 2 * half == val + floor_cost(price, low, F(k + 1))
    print("price bounds vs subset enumeration and scalar DP", total)


def selftest():
    for test in (test_statistics, test_assignment, test_separation, test_lp, test_physical):
        test()


if __name__ == "__main__":
    selftest()
