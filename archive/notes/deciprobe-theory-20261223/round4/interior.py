"""T83. Exact regret against a model-specific quality-constrained comparator.

The endpoints encode two joint laws on a common physical policy space. Environment t
uses (1-t)*P0 + t*P1 for a full query. The caller supplies an exhaustive policy table
for global claims, or a declared finite comparator family for restricted claims.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import total_ordering
from itertools import product
from math import isqrt
from typing import NamedTuple


def _exact(x):
    if type(x) not in (int, F):
        raise TypeError("exact integer or Fraction required")
    return F(x)


def _sgn(x):
    return (x > 0) - (x < 0)


def _sign(a, b, d):
    # Sign of a + b sqrt(d), d >= 0.
    if not b or not d:
        return _sgn(a)
    if not a or _sgn(a) == _sgn(b):
        return _sgn(b)
    return _sgn(a) * _sgn(a * a - b * b * d)


@total_ordering
@dataclass(frozen=True, eq=False)
class Quad:
    """a + b sqrt(d). Compare across fields. Arithmetic only within one field."""

    a: F
    b: F = F(0)
    d: int = 0

    def __post_init__(self):
        a, b, d = _exact(self.a), _exact(self.b), self.d
        if type(d) is not int or d < 0:
            raise ValueError("nonnegative integer radicand required")
        r = isqrt(d)
        if r * r == d:
            a, b = a + b * r, F(0)
        object.__setattr__(self, "a", a)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "d", d if b else 0)

    def bounds(self, bits=64):
        """Enclose in rationals of width at most 2**(-bits)."""
        if type(bits) is not int or bits < 0:
            raise ValueError("nonnegative precision required")
        if not self.b:
            return self.a, self.a
        scale = 1 << bits
        n = isqrt((scale * self.b.numerator) ** 2 * self.d) // self.b.denominator
        if self.b < 0:
            n = -n - 1
        return self.a + F(n, scale), self.a + F(n + 1, scale)

    def _compare(self, other):
        # Compare x = a + b sqrt(d) with y = c sqrt(e).
        o = _quad(other)
        a, b, d = self.a - o.a, self.b, self.d
        x, y = _sign(a, b, d), _sgn(o.b)
        if x != y:
            return _sgn(x - y)
        return x * _sign(a * a + b * b * d - o.b * o.b * o.d, 2 * a * b, d)

    def __eq__(self, other):
        if type(other) not in (int, F, Quad):
            return NotImplemented
        return self._compare(other) == 0

    def __lt__(self, other):
        return self._compare(other) < 0

    def _field(self, o):
        if self.d and o.d and self.d != o.d:
            raise ValueError("arithmetic with two different radicals")
        return self.d or o.d

    def __add__(self, other):
        o = _quad(other)
        return Quad(self.a + o.a, self.b + o.b, self._field(o))

    __radd__ = __add__

    def __neg__(self):
        return Quad(-self.a, -self.b, self.d)

    def __sub__(self, other):
        return self + (-_quad(other))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        o = _quad(other)
        d = self._field(o)
        return Quad(self.a * o.a + self.b * o.b * d, self.b * o.a + self.a * o.b, d)

    __rmul__ = __mul__

    def __truediv__(self, other):
        o = _quad(other)
        den = o.a * o.a - o.b * o.b * o.d
        return self * Quad(o.a / den, -o.b / den, o.d)


def _quad(x):
    return x if type(x) is Quad else Quad(x)


def _roots(a, b, c):
    """Isolated real roots of a t^2 + b t + c, all arguments Fraction."""
    if not a:
        if b:
            yield Quad(-c / b)
        return
    disc = b * b - 4 * a * c
    if disc < 0:
        return
    d = disc.numerator * disc.denominator
    for sign in (1, -1) if disc else (1,):
        yield Quad(-b / (2 * a), F(sign, disc.denominator) / (2 * a), d)


class Row(NamedTuple):
    value: tuple
    cost: tuple


class Witness(NamedTuple):
    regret: Quad
    t: Quad
    mix: tuple[tuple[int, Quad], ...]  # Comparator row index, probability.


def _pair(x):
    a, b = x
    return _exact(a), _exact(b)


def _line(y):
    return y[0], y[1] - y[0]


def _at(line, t):
    return line[0] + line[1] * t


def _difference(a, b):
    return a[0] - b[0], a[1] - b[1]


def _data(rows, floor, subject, randomize):
    if type(randomize) is not bool:
        raise TypeError("declare whether randomized policies are allowed")
    table = tuple(Row(_pair(x.value), _pair(x.cost)) for x in rows)
    n = len(table)
    if not n or any(min(x.cost) < 0 for x in table):
        raise ValueError("need at least one strategy and nonnegative charges")
    f = (_exact(floor),) * 2 if type(floor) in (int, F) else _pair(floor)
    if type(subject) is int:
        if not 0 <= subject < n:
            raise ValueError("invalid subject row")
        w = tuple(F(int(i == subject)) for i in range(n))
    else:
        w = tuple(map(_exact, subject))
    if len(w) != n or min(w) < 0 or sum(w) != 1 or (not randomize and max(w) < 1):
        raise ValueError("illegal subject distribution")
    base = []
    for h in (0, 1):
        if sum(p * x.value[h] for p, x in zip(w, table, strict=True)) < f[h]:
            raise ValueError("subject violates the floor at an endpoint")
        base.append(sum(p * x.cost[h] for p, x in zip(w, table, strict=True)))
    return tuple((_line(_difference(x.value, f)), _line(_difference(base, x.cost))) for x in table)


def _candidates(data, randomize):
    for i, (q, r) in enumerate(data):
        for t in (Quad(0), Quad(1), *_roots(F(0), q[1], q[0])):
            if 0 <= t <= 1 and _at(q, t) >= 0:
                yield Witness(_at(r, t), t, ((i, Quad(1)),))
    if not randomize:
        return
    for i, (q, r) in enumerate(data):
        if max(q[0], sum(q)) <= 0:
            continue
        for j, (p, s) in enumerate(data):
            if i == j or min(p[0], sum(p)) >= 0:
                continue
            # Opposite signs q > 0 > p. Gain N/D = (q*s - p*r)/(q-p).
            d, e = _difference(q, p)
            a = q[1] * s[1] - p[1] * r[1]
            b = q[1] * s[0] + q[0] * s[1] - p[1] * r[0] - p[0] * r[1]
            c = q[0] * s[0] - p[0] * r[0]
            for t in (Quad(0), Quad(1), *_roots(a * e, 2 * a * d, b * d - c * e)):
                if not 0 <= t <= 1:
                    continue
                x, y = _at(q, t), _at(p, t)
                if x > 0 > y:
                    u, v = -y / (x - y), x / (x - y)
                    yield Witness(u * _at(r, t) + v * _at(s, t), t, ((i, u), (j, v)))


def worst(rows, floor, subject=0, *, randomize=True):
    """Exact worst additive cost regret against comparators feasible at their t.

    rows: iterable of two-endpoint .value and .cost records, e.g. search.Point.
    floor: scalar or two endpoints. subject: row index or fixed distribution.
    randomize: if True, the floor applies in expectation over internal randomization.
    """
    data = _data(rows, floor, subject, randomize)
    return max(_candidates(data, randomize), key=lambda w: w.regret)


def side(rows, floor, t, direction, subject=0, *, randomize=True):
    """One-sided limit at a rational t. direction=1 approaches from the right."""
    t = _exact(t)
    if (
        type(direction) is not int
        or direction not in (-1, 1)
        or not 0 <= t <= 1
        or t == 0
        and direction < 0
        or t == 1
        and direction > 0
    ):
        raise ValueError("need an inward direction at a point of [0,1]")
    evaluated = [
        (_at(q, t), direction * q[1], _at(r, t)) for q, r in _data(rows, floor, subject, randomize)
    ]
    if not randomize:
        return max(r for q, d, r in evaluated if q > 0 or q == 0 and d >= 0)
    if max(q for q, _, _ in evaluated) > 0:
        scores = [(q, r) for q, _, r in evaluated]
    else:
        scores = [(d, r) for q, d, r in evaluated if not q]
    best = max(r for q, r in scores if q >= 0)
    for q, r in scores:
        for p, s in scores:
            if q > 0 > p:
                best = max(best, (q * s - p * r) / (q - p))
    return best


# Independent upper certificate. No optimizer calls or stationary-point solve.
def _check(rows, floor, subject, randomize, answer):
    data = _data(rows, floor, subject, randomize)
    t, z, mix = answer.t, answer.regret, answer.mix
    assert 0 <= t <= 1 and z >= 0
    assert 0 < len(mix) <= 1 + randomize and all(w > 0 for _, w in mix)
    assert sum(w for _, w in mix) == 1
    assert sum(w * _at(data[i][0], t) for i, w in mix) >= 0
    assert sum(w * _at(data[i][1], t) for i, w in mix) == z

    def feasible(q):
        a, b = q
        if b == 0:
            return (F(0), F(1)) if a >= 0 else (F(1), F(0))
        if b > 0:
            return max(-a / b, F(0)), F(1)
        return F(0), min(-a / b, F(1))

    # At every t, a dual price lambda >= 0 must put every r + lambda*q <= z.
    # Each q > 0 supplies an upper price, each q < 0 a lower price.
    for q, r in data:
        lo, hi = feasible(q)
        if lo > hi:
            continue
        assert max(_at(r, lo), _at(r, hi)) <= z
        if not randomize:
            continue
        for p, s in data:
            l2, h2 = feasible((-p[0], -p[1]))
            l, h = max(l2, lo), min(h2, hi)
            if l > h:
                continue
            values = []
            for x in (l, (l + h) / 2, h):
                values.append((z - _at(r, x)) * -_at(p, x) - (_at(s, x) - z) * _at(q, x))
            c, mid, end = values
            assert min(c, end) >= 0
            if l == h:
                continue
            # Interpolate on [0,1]. If the minimum is interior, test the discriminant.
            a = 2 * (c + end - 2 * mid)
            b = end - c - a
            if b < 0 < 2 * a + b:
                assert b * b <= 4 * a * c


def _examples():
    anchor = Row((0, 0), (4, 4))
    strict = (Row((1, 2), (4, 4)), Row((-1, -1), (1, 2)))
    mixed = worst(strict, 0)
    assert worst(strict, 0, randomize=False).regret == 0
    assert mixed.t == Quad(-2, 1, 5) and mixed.regret == Quad(6, -2, 5)
    assert mixed.mix[0] == (0, Quad(0, F(1, 5), 5))
    assert mixed.regret > F(3, 2) > F(4, 3)
    _check(strict, 0, 0, True, mixed)
    print("strict interior", *mixed.regret.bounds(12))
    outer = (strict[0], Row((-1, -1), (1, 3)))
    fair = (F(1, 2), F(1, 2))
    h = worst(outer, 0, fair)
    assert h.t == Quad(-2, 1, 7) and h.regret == Quad(F(11, 2), -2, 7)
    _check(outer, 0, fair, True, h)
    print("mixed minimax", *h.regret.bounds(12))

    kink = (anchor, Row((1, -1), (3, 1)))
    isolated = (anchor, Row((0, -1), (1, 1)))
    for rows, t, regret in [(kink, F(1, 2), 2), (isolated, 0, 3)]:
        for allow in (False, True):
            hit = worst(rows, 0, randomize=allow)
            assert hit.regret == regret and hit.t == t
            assert side(rows, 0, t, 1, randomize=allow) == 0
            _check(rows, 0, 0, allow, hit)
        print("closed boundary", t, regret)

    with_slack = (Row((1, 1), (4, 4)), kink[1])
    assert side(with_slack, 0, F(1, 2), 1, randomize=False) == 0
    assert side(with_slack, 0, F(1, 2), 1) == worst(with_slack, 0).regret == 2

    # Opposite slacks vanish simultaneously. The pair formula has a zero denominator.
    shared = (Row((1, -1), (3, 1)), Row((-1, 1), (4, 4)))
    hit = worst(shared, 0, fair)
    assert hit.t == F(1, 2) and hit.regret == 1
    assert side(shared, 0, hit.t.a, 1, fair) == 0
    assert side(shared, 0, hit.t.a, -1, fair) == 1
    _check(shared, 0, fair, True, hit)
    for subject, mix in [(0, True), (1, False), (fair, False)]:
        try:
            worst(shared, 0, subject, randomize=mix)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid fixed policy accepted")


def _sweep():
    n = irrational = 0
    for a, b, c, d in product((-1, 0, 1), repeat=4):
        rows = (
            Row((1, 2), (5, 5)),
            Row((a, b), (3, 4)),
            Row((c, d), (4, 3)),
            Row((b - 1, d - 1), (2, 3)),
        )
        for allow in (True, False):
            w = worst(rows, 0, randomize=allow)
            _check(rows, 0, 0, allow, w)
            n += 1
            irrational += w.regret.b != 0
            lo, hi = w.regret.bounds(32)
            assert lo <= w.regret <= hi and hi - lo <= F(1, 2**32)
        # Add the floor to every strategy and check the alternate input format.
        shifted = [Row((x.value[0] + 3, x.value[1] - 4), x.cost) for x in rows]
        assert worst(shifted, (3, -4)) == worst(rows, 0)
    assert irrational > 0
    print("dual certificates", n, "irrational", irrational)

    values = [Quad(a, b, d) for a, b, d in product((-1, 0, 1), (-1, 0, 1), (2, 3, 8))]
    values.extend([Quad(0, 2, 2), Quad(1, -2, 2)])
    intervals = [v.bounds(20) for v in values]
    for i, x in enumerate(values):
        for j, y in enumerate(values):
            a, b = intervals[i]
            c, d = intervals[j]
            if b < c:
                assert x < y
            elif d < a:
                assert x > y
            else:
                assert x == y
    print("radical comparisons", len(values) ** 2)


def instance(second=2):
    """Optional T65 adapter. The cheap tier costs (1, second) across the laws."""
    from physical import Bill, Budget, Count, Device, Query, Request, Space, World

    q = Query(Budget(Bill(exec=4)), coverage=(Count("direct", 1),), min_score=1, tp=2)
    req = (Request("lo", "S0", (0,)), Request("hi", "S0", (0,), tier=1))
    worlds = [
        World((F(2, 3), 0), (1,), {"lo": (0,), "hi": (1,)}, "a"),
        World((F(1, 3), 0), (1,), {"lo": (0,), "hi": (0,)}, "a"),
        World((0, 1), (1,), {"lo": (0,), "hi": (1,)}, "b"),
    ]

    def price(batch, raw, mode):
        (request,) = batch
        return Bill(exec=4 if request.tier else (second if mode == "b" else 1))

    return Space(q, Device(ref=2, complete=True, price=price), req, worlds)


def cross_check():
    """Both paid S0 routes and all legal terminal subsets."""
    from enumerate_exact import all_points

    rows = all_points(instance())
    assert len(rows) == 3
    subject = next(i for i, p in enumerate(rows) if p.value == (1, 2))
    hit = worst(rows, 0, subject)
    assert hit.regret == Quad(6, -2, 5)
    assert worst(rows, 0, subject, randomize=False).regret == 0
    _check(rows, 0, subject, True, hit)
    print("T65 rows", len(rows), "strict interior", *hit.regret.bounds(12))

    rows = all_points(instance(3))
    weights = tuple(F(int(p.cost == (1, 3) or p.value == (1, 2)), 2) for p in rows)
    hit = worst(rows, 0, weights)
    assert hit.regret == Quad(F(11, 2), -2, 7)
    _check(rows, 0, weights, True, hit)
    print("T65 rows", len(rows), "mixed minimax", *hit.regret.bounds(12))


if __name__ == "__main__":
    _examples()
    _sweep()
