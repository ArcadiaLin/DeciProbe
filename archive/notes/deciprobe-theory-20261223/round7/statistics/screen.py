"""T149. Exact risk frontier for predeclared screening followed by optional confirmation."""

from dataclasses import dataclass
from fractions import Fraction as F
from math import comb

from receipts import integer, probability


@dataclass(frozen=True)
class Caps:
    """m/l are hard counts. Fees and total are in one common unit."""

    m: int
    l: int
    screen: int
    reveal: int
    total: int

    def __post_init__(self):
        integer(self.m)
        integer(self.l)
        integer(self.screen, 1)
        integer(self.reveal, 1)
        integer(self.total)


def mass(n, s, p):
    return comb(n, s) * p**s * (1 - p) ** (n - s)


def distribution(caps, p):
    """Distribution of the number of informative receipts under maximal acquisition."""
    p = probability(p)
    limit = min(caps.l, caps.m, caps.total // (caps.screen + caps.reveal))
    tails = [F(1)]
    for r in range(1, limit + 1):
        attempts = min(caps.m, (caps.total - r * caps.reveal) // caps.screen)
        tails.append(sum(mass(attempts, j, p) for j in range(r, attempts + 1)))
    return tuple(x - y for x, y in zip(tails, tails[1:] + [F(0)], strict=True))


@dataclass(frozen=True)
class Test:
    caps: Caps
    p: F
    lower: F
    upper: F
    risk: F
    prior_minus: F
    cutoff: tuple
    tie: F

    def choose_plus(self, r, s):
        """Probability of the upper action; auxiliary randomization must be permitted."""
        if integer(s) > integer(r):
            raise ValueError("binary counts")
        x, y = mass(r, s, self.lower), mass(r, s, self.upper)
        if not (x or y):
            raise ValueError("observation outside both supported hypothesis families")
        a, b = self.cutoff
        if y * a == x * b:
            return self.tie
        return F(int(y * a > x * b))

    def run(self, screen, reveal, randbelow):
        """Screen/reveal buy a unique row/read in that order. No speculative lookahead."""
        c = self.caps
        n = r = s = spent = 0
        while n < c.m and r < c.l and spent + c.screen + c.reveal <= c.total:
            index = n
            n += 1
            spent += c.screen
            marked = integer(screen(index))
            if marked > 1 or (not self.p and marked) or (self.p == 1 and not marked):
                raise ValueError("invalid or unsupported screening receipt")
            if marked:
                spent += c.reveal
                outcome = integer(reveal(index))
                if outcome > 1:
                    raise ValueError("invalid reference receipt")
                r += 1
                s += outcome
        q = self.choose_plus(r, s)
        if q in (0, 1):
            decision = bool(q)
        else:
            u = integer(randbelow(q.denominator))
            if u >= q.denominator:
                raise ValueError("invalid private draw")
            decision = u < q.numerator
        return decision, n, r, spent


def design(caps, p, lower, upper):
    """Minimax error for Bernoulli means <= lower or >= upper; p known and common."""
    p, lower, upper = map(probability, (p, lower, upper))
    if lower >= upper:
        raise ValueError("disjoint and ordered hypotheses needed")
    atoms = {}
    for r, pr in enumerate(distribution(caps, p)):
        if not pr:
            continue
        for s in range(r + 1):
            x, y = pr * mass(r, s, lower), pr * mass(r, s, upper)
            if x or y:
                key = y / (x + y)
                a, b = atoms.get(key, (F(0), F(0)))
                atoms[key] = a + x, b + y
    # Initially always choose the lower hypothesis. Move in decreasing LR order.
    err0, err1 = F(0), F(1)
    for key in sorted(atoms, reverse=True):
        a, b = atoms[key]
        if err0 + a >= err1 - b:
            q = (err1 - err0) / (a + b)
            risk = err0 + a * q
            return Test(caps, p, lower, upper, risk, key, (a, b), q)
        err0 += a
        err1 -= b
    raise ArithmeticError("empty distribution")


def minimum(m, l, screen, reveal, p, lower, upper, tolerance):
    """Minimum pooled hard fee under the count constraints, or None if unattainable."""
    tolerance = probability(tolerance)
    ceiling = integer(m) * integer(screen, 1) + integer(l) * integer(reveal, 1)

    def fit(amount):
        return design(Caps(m, l, screen, reveal, amount), p, lower, upper)

    if fit(ceiling).risk > tolerance:
        return None
    lo, hi = -1, ceiling
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if fit(mid).risk <= tolerance:
            hi = mid
        else:
            lo = mid
    return fit(hi)
