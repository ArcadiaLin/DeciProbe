"""Independent fixed-grid powers, tail sums and adaptive-law checks for T113."""

from fractions import Fraction as F
from itertools import combinations, product
from math import ceil, comb
from random import Random

if __package__:
    from .sample_bounds import upper, zero_minimum
else:
    from sample_bounds import upper, zero_minimum


def passes(n, k, j, d, alpha):
    """Direct integer cross multiplication, including the zero-count endpoint."""
    return k * d <= j * n and n**n * j**k * (d - j) ** (
        n - k
    ) * alpha.denominator <= alpha.numerator * d**n * k**k * (n - k) ** (n - k)


def grid():
    count = 0
    for n, alpha, bits in product(range(17), (F(1, 20), F(1, 2), F(2, 3)), (1, 2, 4, 7)):
        last = F()
        d = 1 << bits
        for part in range(3 * n + 1):
            total = F(part, 3)
            k = ceil(total)
            j = next((x for x in range(d + 1) if passes(n, k, x, d, alpha)), d)
            bound = upper(n, total, alpha, bits)
            assert type(bound) is F and bound == F(j, d) and bound >= last
            last = bound
            count += 1
    rng = Random(113)
    for _ in range(100):
        n = rng.randint(1, 500)
        total = F(rng.randint(0, 7 * n), 7)
        alpha = F(rng.randint(1, 100), 101)
        bits = rng.randint(1, 70)
        d = 1 << bits
        j = upper(n, total, alpha, bits) * d
        k = ceil(total)
        assert j.denominator == 1
        if k < n:
            assert passes(n, k, int(j), d, alpha)
            assert not passes(n, k, int(j) - 1, d, alpha)
        else:
            assert j == d
    print("grid", count, "adjacent checks", 100)


def probability():
    trials = 0
    for n, alpha in product(range(1, 20), (F(1, 20), F(1, 8), F(1, 2))):
        bounds = [upper(n, k, alpha, 10) for k in range(n + 1)]
        for j in range(21):
            miss = sum(
                comb(n, k) * j**k * (20 - j) ** (n - k) for k, u in enumerate(bounds) if u * 20 < j
            )
            assert F(miss, 20**n) <= alpha
            trials += 1
    print("binary tails", trials)

    # The adversary may select a different distribution after every outcome.
    # Values 0, 1/3, 1 have conditional mean at least 2/5 under every row.
    laws = ((F(3, 5), 0, F(2, 5)), (0, F(9, 10), F(1, 10)), (F(1, 4), F(1, 4), F(1, 2)))
    n = 17
    alpha = F(1, 20)
    v = [F(int(upper(n, F(i, 3), alpha, 12) < F(2, 5))) for i in range(3 * n + 1)]
    for t in reversed(range(n)):
        v = [
            max(a * v[i] + b * v[i + 1] + c * v[i + 3] for a, b, c in laws)
            for i in range(3 * t + 1)
        ]
    assert 0 < v[0] <= alpha
    print("adaptive fixed horizon", n, "maximum miss", v[0])

    # Uniform sampling of distinct indices, including repeated numeric values.
    population = (0, 0, 0, F(1, 3), F(2, 3), 1, 1, 1)
    size = len(population)
    risk = F(1, 8)
    paths = 0
    for n in range(size + 1):
        invalid = 0
        for sample in combinations(population, n):
            paths += 1
            total = sum(sample)
            u = upper(n, total, risk, 8)
            failed = size * u < sum(population)
            if n < size:
                held = min(1, (size * u - total) / (size - n))
                assert failed == (held < (sum(population) - total) / (size - n))
            invalid += failed
        assert F(invalid, comb(size, n)) <= risk
    print("uniform subsets", paths)

    # Exact missed-coverage probability when picking between two looks.
    risk = F(1, 8)
    mass = F()
    for path in product((0, 1), repeat=5):
        if any(upper(t, sum(path[:t]), risk, 8) < F(2, 3) for t in (2, 5)):
            mass += F(2 ** sum(path), 3**5)
    assert mass == F(31, 243) > risk
    print("unadjusted looks 2 and 5", mass, ">", risk)


def thresholds():
    alpha = F(1, 20)
    for p, a in product((F(1, 100), F(1, 9), F(1, 2), F(7, 8), F(1)), (alpha, F(1, 8), F(2, 3))):
        n = zero_minimum(p, a)
        assert (n == 0 and p == 1) or (1 - p) ** n <= a < (1 - p) ** (n - 1)
    n = zero_minimum(F(1, 100), alpha)
    coarse = zero_minimum(F(2, 256), alpha)
    assert (n, coarse) == (299, 382)
    assert upper(coarse, 0, alpha, 8) <= F(1, 100) < upper(coarse - 1, 0, alpha, 8)
    assert upper(3, 0, F(1, 8), 1) == F(1, 2)
    print("zero events for 1/100 exact", n, "8-bit", coarse)
    # Integer prices shifted by an enormous base, no conversion to binary64.
    for shift in (0, 10**50):
        low, high = 20 + shift, 120 + shift
        paid = 2151 + 100 * shift
        total = F(paid - 100 * low, high - low)
        u = upper(100, total, F(1, 40), 12)
        transferred = low + (high - low) * min(1, u + F(1, 100))
        assert transferred - shift == F(15027, 512)
    print("normalized", total, "bound", u, "transferred cost without shift", transferred - shift)


def large():
    # Choose a dyadic solution q=1-k/n. The powered ratio cancels to (k/(n-k))**2.
    n = 1 << 70
    k = n // 2 - 1
    q = F(n - k, n)
    alpha = F(k, n - k) ** 2
    assert upper(n, k, alpha, 70) == q
    assert upper(n, k, alpha - F(1, n**3), 70) == q + F(1, n)
    # The first positive grid point suffices by (1-1/d)**n < 1/(1+n/d).
    u = upper(10**18, 0, F(1, 2), 59)
    assert u == F(1, 1 << 59)
    print("large tie n=2^70", q, "zero n=10^18", u)


def invalid():
    a = F(1, 10)
    cases = (
        (True, 0, a, 1),
        (-1, 0, a, 1),
        (0, 1, a, 1),
        (4, -1, a, 1),
        (4, 5, a, 1),
        (1, 0, 0, 1),
        (1, 0, 1, 1),
        (1, 0, a, 0),
        (1, 0, a, True),
        (3, 0.0, a, 3),
        (1, 0, 0.01, 4),
        (1, True, a, 4),
        (0, a),
        (F(1, 2), 0),
    )
    for case in cases:
        try:
            (upper if len(case) == 4 else zero_minimum)(*case)
        except (TypeError, ValueError):
            continue
        raise AssertionError(case)
    print("rejected inputs", len(cases))


if __name__ == "__main__":
    grid()
    probability()
    thresholds()
    large()
    invalid()
