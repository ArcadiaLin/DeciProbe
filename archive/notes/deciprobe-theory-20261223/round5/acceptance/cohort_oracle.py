"""Independent T118 small-domain LP and exact multinomial coverage checks."""

from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import comb, lcm

from engine.sample_bounds import upper


def _fraction(x):
    if type(x) not in (int, F):
        raise TypeError("integer or Fraction required")
    return F(x)


def _masks(r):
    if not 1 <= r <= 3:
        raise ValueError("the small-domain oracle supports one to three fallback classes")
    return range(1, 1 << r)


def _sum(values, mask):
    return sum(x for i, x in enumerate(values) if mask & (1 << i))


def _det(a):
    if len(a) == 1:
        return a[0][0]
    return sum(
        (-1) ** j * x * _det(tuple(row[:j] + row[j + 1 :] for row in a[1:]))
        for j, x in enumerate(a[0])
    )


@cache
def _bases(r):
    # Every vertex has r independent tight rows among the subset bounds and
    # the coordinate planes. Encode a coordinate plane with right side zero.
    planes = [(m, m) for m in _masks(r)] + [(1 << i, 0) for i in range(r)]
    bases = []
    for active in combinations(planes, r):
        a = tuple(tuple((m >> j) & 1 for j in range(r)) for m, _ in active)
        det = _det(a)
        if not det:
            continue
        # Cramer's rule, once for each unit RHS. Store integer coefficients.
        columns = []
        for i in range(r):
            column = []
            for j in range(r):
                b = tuple(row[:j] + (int(k == i),) + row[j + 1 :] for k, row in enumerate(a))
                column.append(_det(b) * (1 if det > 0 else -1))
            columns.append(column)
        bases.append((tuple(k for _, k in active), tuple(zip(*columns)), abs(det)))
    return tuple(bases)


def _integral(values):
    d = lcm(*(x.denominator for x in values))
    return tuple(x.numerator * (d // x.denominator) for x in values), d


def _dot(u, v):
    return sum(a * b for a, b in zip(u, v, strict=True))


def lp(values, caps) -> F:
    """Maximize values @ p with nonnegative p, sum <= 1 and p(S) <= caps[S].

    Bit i denotes values[i]. Supply all nonempty masks as a mapping or index
    a sequence with an unused slot zero. Caps need not be monotone.
    """
    values = tuple(map(_fraction, values))
    r = len(values)
    masks = _masks(r)
    bounds = [F(0)] + [_fraction(caps[m]) for m in masks]
    if min(bounds) < 0:
        raise ValueError("negative subset cap")
    bounds[-1] = min(F(1), bounds[-1])
    b, scale = _integral(bounds)
    c, units = _integral(values)
    best = F(0)
    for keys, matrix, det in _bases(r):
        rhs = tuple(b[k] for k in keys)
        x = tuple(_dot(row, rhs) for row in matrix)
        if min(x) < 0 or any(_sum(x, m) > det * b[m] for m in masks):
            continue
        best = max(best, F(_dot(c, x), det * scale * units))
    return best


def _histograms(n, r):
    """All weak compositions into r fallback cells plus a residual cell."""
    for cuts in combinations(range(n + r), r):
        yield tuple(b - a - 1 for a, b in zip((-1,) + cuts, cuts + (n + r,), strict=True))


def _miss(probabilities, n, alpha, bits):
    if type(n) is not int or n < 0:
        raise ValueError("fixed nonnegative sample size required")
    r = len(probabilities)
    masks = _masks(r)
    p = tuple(map(_fraction, probabilities))
    if min(p) < 0 or sum(p) > 1:
        raise ValueError("invalid categorical law")
    weights, d = _integral(p + (F(1) - sum(p),))
    bounds = tuple(upper(n, F(k), alpha, bits) for k in range(n + 1))
    # A joint failure is a union of events in ONE shared multinomial draw.
    # Test membership by exact integer cross multiplication, including ties.
    bad = {
        m: tuple(_sum(weights, m) * v.denominator > d * v.numerator for v in bounds) for m in masks
    }
    total = errors = 0
    for counts in _histograms(n, r):
        mass, left = 1, n
        for c, w in zip(counts, weights, strict=True):
            mass *= comb(left, c) * w**c
            left -= c
        total += mass
        if any(bad[m][_sum(counts, m)] for m in masks):
            errors += mass
    assert total == d**n
    return F(errors, total)


def miss(probabilities, n, delta, bits) -> F:
    """Exact probability of at least one missed upper bound, with equal risk split.

    probabilities lists only fallback cells. The residual probability is implicit.
    """
    probabilities = tuple(probabilities)
    delta = _fraction(delta)
    if not 0 < delta < 1:
        raise ValueError("total risk must be in (0, 1)")
    return _miss(probabilities, n, delta / len(_masks(len(probabilities))), bits)


def _layers(values, caps):
    # Threshold form, independent of the choice of tie order in a sorted sweep.
    last = result = F(0)
    for level in sorted({v for v in values if v > 0}):
        mask = sum(1 << i for i, v in enumerate(values) if v >= level)
        result += (level - last) * min(1, caps[mask])
        last = level
    return result


def vertices():
    tests = strict = 0
    for r in (1, 2, 3):
        masks = _masks(r)
        prices = (2, 5, 3)[:r]
        # For r <= 3 every nonsingular binary basis has determinant 1 or 2
        # in absolute value. Half-integral caps imply a quarter-grid optimum.
        grid = [
            (F(_dot(prices, p[:r]), 4), tuple(_sum(p, m) for m in masks)) for p in _histograms(4, r)
        ]
        for bounds in product((0, 2, 4), repeat=len(masks)):
            caps = (None,) + tuple(F(v, 4) for v in bounds)
            exact = max(
                score
                for score, row in grid
                if all(a <= b for a, b in zip(row, bounds, strict=True))
            )
            assert lp(prices, caps) == exact
            bound = _layers(prices, caps)
            assert exact <= bound
            strict += exact < bound
            tests += 1
    # Even monotone caps and tied prices can leave a gap. Pair bounds bind
    # simultaneously at p=(1/4,1/4,1/4); the one price layer sees only total.
    caps = {m: F(1, 2) if m != 7 else F(1) for m in _masks(3)}
    assert lp((1, 1, 1), caps) == F(3, 4) < _layers((1, 1, 1), caps) == 1
    assert lp((F(-1, 3), F(5, 7)), {1: 1, 2: 2, 3: 2}) == F(5, 7)
    print("cap tables", tests, "strict layer gaps", strict, "tied witness 3/4 < 1")

    # Real dyadic KL outputs, even with equal risk and no transfer bias. Each
    # pair cap is 3/4. Their weighted sum 2*p(01) + p(02) certifies 9/4,
    # attained at p=(3/4,0,0). The prefix increments (3/4,0,1/4) violate p(02).
    sample = (1, 1, 1, 5)
    caps = {m: upper(8, _sum(sample, m), F(1, 70), 2) for m in _masks(3)}
    assert all(caps[m] == F(3, 4) for m in range(1, 7)) and caps[7] == 1
    v = (3, 2, 1)
    assert lp(v, caps) == F(9, 4) < _layers(v, caps) == F(5, 2)
    print("dyadic KL witness", sample, "LP 9/4, layers 5/2")


def coverage():
    checks = histograms = 0
    delta = F(1, 10)
    worst = F(0)
    for r in (1, 2, 3):
        for q in _histograms(6, r):
            p = tuple(F(x, 6) for x in q[:-1])
            for n in (0, 3, 9):
                error = miss(p, n, delta, 8)
                assert 0 <= error <= delta
                worst = max(worst, error)
                checks += 1
                histograms += comb(n + r, r)
    print("laws and horizons", checks, "histograms", histograms, "max joint miss", worst)
    p = (F(1, 4), F(1, 4))
    adjusted = miss(p, 9, delta, 8)
    raw = _miss(p, 9, delta, 8)
    assert adjusted == F(1, 512) < delta < raw == F(19427, 131072)
    print("risk 1/10, split", adjusted, "unsplit", raw)


if __name__ == "__main__":
    vertices()
    coverage()
