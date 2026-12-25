"""Minimax binary selection without replacement. Float proposals, integer certificates."""

import math
from fractions import Fraction
from functools import lru_cache
from typing import NamedTuple

from scipy.stats import hypergeom


class Test(NamedTuple):
    error: Fraction
    cut: int
    high_at_cut: Fraction


def _guess(n, h, l, k):
    # F_h(x) >= 1 - F_l(x), first crossing on the common support.
    left = max(0, h + k - n)
    right = min(k, l)
    while left < right:
        x = (left + right) // 2
        if hypergeom.cdf(x, n, h, k) >= hypergeom.sf(x, n, l, k):
            right = x
        else:
            left = x + 1
    return left


def _rough(n, h, l, k):
    if k > n - h + l:
        return 0.0
    if k == 0:
        return 0.5
    x = _guess(n, h, l, k)
    a = hypergeom.cdf(x, n, h, k)
    b = hypergeom.sf(x, n, l, k)
    g = hypergeom.pmf(x, n, h, k)
    d = hypergeom.pmf(x, n, l, k)
    if g + d == 0:
        return 0.0
    return (a * d + b * g) / (g + d)


@lru_cache(maxsize=8192)
def exact(n, h, l, k):
    """Optimal worst error for two possible counts h>l in n, with k draws."""
    assert 0 <= l < h <= n and 0 <= k <= n
    if k > n - h + l:
        return Test(Fraction(0), min(k, l), Fraction(0))
    if k == 0:
        return Test(Fraction(1, 2), 0, Fraction(1, 2))
    low, high = max(0, h + k - n), min(k, l)
    x = _guess(n, h, l, k)
    while True:
        assert low <= x <= high
        mh = math.comb(h, x) * math.comb(n - h, k - x)
        ml = math.comb(l, x) * math.comb(n - l, k - x)
        # Numerators of P_h(X<=x) and P_l(X>x), common denominator C(n,k).
        a = m = mh
        for i in range(x, low, -1):
            m = m * i * (n - h - k + i) // ((h - i + 1) * (k - i + 1))
            a += m
        b = 0
        m = ml
        for i in range(x, high):
            m = m * (l - i) * (k - i) // ((i + 1) * (n - l - k + i + 1))
            b += m
        if a < b:
            x += 1
        elif a - b > mh + ml:
            x -= 1
        else:
            den = math.comb(n, k)
            r = Fraction(a - b, mh + ml)
            risk = Fraction(a * ml + b * mh, (mh + ml) * den)
            assert risk == (a - r * mh) / den == (b + r * ml) / den
            assert 0 <= r <= 1 and risk <= Fraction(1, 2)
            return Test(risk, x, r)


@lru_cache(maxsize=4096)
def least(n, h, l, alpha=Fraction(1, 20)):
    """Certify the first integer sample size. More samples can always be ignored."""
    assert 0 <= l < h <= n and 0 <= alpha < Fraction(1, 2)
    left = 0
    right = n - h + l + 1
    while right - left > 1:
        k = (left + right) // 2
        if _rough(n, h, l, k) <= float(alpha):
            right = k
        else:
            left = k
    k = right
    while exact(n, h, l, k).error > alpha:
        k += 1
    while k > 0 and exact(n, h, l, k - 1).error <= alpha:
        k -= 1
    assert exact(n, h, l, k).error <= alpha < exact(n, h, l, k - 1).error
    return k


def cert(prefix, n, h, l):
    k = least(n, h, l)
    test = exact(n, h, l, k)
    return {
        prefix + "n": n,
        prefix + "h": h,
        prefix + "l": l,
        prefix + "k": k,
        prefix + "cut": test.cut,
        prefix + "random": float(test.high_at_cut),
        prefix + "risk": float(test.error),
        prefix + "prev": float(exact(n, h, l, k - 1).error),
        prefix + "risk4": float(exact(n, h, l, min(n, 4)).error),
    }
