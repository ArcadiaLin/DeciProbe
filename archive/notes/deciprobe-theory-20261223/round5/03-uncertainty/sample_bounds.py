"""T113. Fixed-sample one-sided KL bounds with certified dyadic rounding."""

from fractions import Fraction
from math import gcd


def _rational(x):
    if type(x) not in (int, Fraction):
        raise TypeError("use exact integers or fractions")
    return Fraction(x)


def _risk(alpha):
    a = _rational(alpha)
    if not 0 < a < 1:
        raise ValueError("risk must be strictly between zero and one")
    return a


def _cancel(left, right):
    """Cancel common factors between positive products, without expanding powers."""
    pending, remain, done = list(left), list(right), []
    while pending:
        a, i = pending.pop()
        for pos, (b, j) in enumerate(remain):
            g = gcd(a, b)
            if g == 1:
                continue
            remain.pop(pos)
            if a > g:
                pending.append((a // g, i))
            if b > g:
                remain.append((b // g, j))
            if i > j:
                pending.append((g, i - j))
            if j > i:
                remain.append((g, j - i))
            break
        else:
            done.append((a, i))
    return done, remain


def _times(x, y, precision):
    """Multiply [lo,hi]*2**e intervals, rounding the endpoints outwards."""
    a, b, e = x
    c, d, f = y
    low, high = a * c, b * d
    shift = max(0, high.bit_length() - precision)
    return low >> shift, ((high - 1) >> shift) + 1, e + f + shift


def _bounds(terms, precision):
    value = (1, 1, 0)
    for base, exponent in terms:
        power = (base, base, 0)
        while exponent:
            if exponent & 1:
                value = _times(value, power, precision)
            exponent >>= 1
            if exponent:
                power = _times(power, power, precision)
    return value


def _le(a, e, b, f):
    """Compare a*2**e and b*2**f without shifting by a huge exponent."""
    if not a or not b:
        return not a
    x, y = a.bit_length() + e, b.bit_length() + f
    if x != y:
        return x < y
    return (a << max(0, e - f)) <= (b << max(0, f - e))


def _test(ratios, alpha):
    """Exact product of positive rational powers <= alpha, with early separation."""
    left, right = [(alpha.denominator, 1)], [(alpha.numerator, 1)]
    for ratio, exponent in ratios:
        left.append((ratio.numerator, exponent))
        right.append((ratio.denominator, exponent))
    left = [(a, b) for a, b in left if a > 1 and b]
    right = [(a, b) for a, b in right if a > 1 and b]
    precision = max(v.bit_length() for pair in left + right for v in pair)
    reduced = False
    while left and right:
        lo, hi, e = _bounds(left, precision)
        u, v, f = _bounds(right, precision)
        if _le(hi, e, u, f):
            return True
        if not _le(lo, e, v, f):
            return False
        if not reduced:
            left, right = _cancel(left, right)
            reduced = True
        precision *= 2
    return not left


def upper(n: int, total: Fraction, alpha: Fraction, bits: int) -> Fraction:
    """Smallest 2**(-bits) grid point at or above the ceil(total) KL root."""
    if type(n) is not int or type(bits) is not int or n < 0 or bits <= 0:
        raise ValueError("nonnegative integer sample size and positive integer bits required")
    total, alpha = _rational(total), _risk(alpha)
    if not 0 <= total <= n:
        raise ValueError("total must be in [0,n]")
    k = -(-total.numerator // total.denominator)
    if k == n:
        return Fraction(1)
    scale = 1 << bits
    lo, hi = k * scale // n, scale
    while hi - lo > 1:
        mid = (lo + hi) // 2
        ratios = [(Fraction(n * (scale - mid), (n - k) * scale), n - k)]
        if k:
            ratios.append((Fraction(n * mid, k * scale), k))
        if _test(ratios, alpha):
            hi = mid
        else:
            lo = mid
    return Fraction(hi, scale)


def zero_minimum(limit: Fraction, alpha: Fraction) -> int:
    """First n where the unrounded zero-event upper bound is at most limit."""
    limit, alpha = _rational(limit), _risk(alpha)
    if not 0 < limit <= 1:
        raise ValueError("a positive limit at most one is required")
    if limit == 1:
        return 0
    lo, hi = 0, 1
    while not _test(((1 - limit, hi),), alpha):
        lo, hi = hi, hi * 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if _test(((1 - limit, mid),), alpha):
            hi = mid
        else:
            lo = mid
    return hi
