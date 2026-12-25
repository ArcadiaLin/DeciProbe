"""T124. Sharp completion bounds under the fixed binary reference, including LIMIT."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb, inf, nextafter


@dataclass(frozen=True)
class Counts:
    n: int
    returned: int
    tp: int
    fp: int
    missed: int
    rejected: int

    def __post_init__(self):
        if any(type(v) is not int or v < 0 for v in vars(self).values()):
            raise ValueError("bad known counts")
        if min(self.inside, self.outside) < 0:
            raise ValueError("inconsistent known counts")

    @property
    def inside(self):
        return self.returned - self.tp - self.fp

    @property
    def outside(self):
        return self.n - self.returned - self.missed - self.rejected


def counts(ids, returned, truth):
    domain, r = set(ids), set(returned)
    if (
        len(domain) != len(ids)
        or len(r) != len(returned)
        or not domain.issuperset(r | truth.keys())
    ):
        raise ValueError("domain mismatch")
    if not set(truth.values()) <= {0, 1}:
        raise ValueError("need binary reference decisions")
    inside = r.intersection(truth)
    tp = sum(truth[i] for i in inside)
    missed = sum(truth.values()) - tp
    return Counts(
        len(domain), len(r), tp, len(inside) - tp, missed, len(truth) - len(inside) - missed
    )


@lru_cache(maxsize=256)
def weights(r, fp, fn):
    return tuple(Fraction(str(x)) for x in (r, fp, fn))


def beyond_ceiling(q, n):
    return q.utility_floor is not None and Fraction(str(q.utility_floor)) > (
        Fraction(str(q.r_tp)) * int(min(q.K, n))
    )


def _endpoint(x, lower):
    """Round outwards under the decimal wire semantics used for weights."""
    if x.denominator == 1:
        return x.numerator
    v = float(x)
    y = Fraction(str(v))
    if (lower and y > x) or (not lower and y < x):
        return nextafter(v, -inf if lower else inf)
    return v


def values(q, returned, tp, missed, *, lower=True):
    if not 0 <= tp <= returned <= q.K or missed < 0:
        raise ValueError("inconsistent outcome")
    m = int(min(q.K, tp + missed))
    r, f, h = weights(q.r_tp, q.l_fp, q.l_fn)
    u = r * int(tp) - f * int(returned - tp) - h * int(m - tp)
    return _endpoint(u, lower), _endpoint(u - r * m, lower)


def bounds(q, c):
    lo = values(q, c.returned, c.tp, c.missed + c.outside)
    hi = values(q, c.returned, c.tp + c.inside, c.missed, lower=False)
    return {"utility": (lo[0], hi[0]), "paired": (lo[1], hi[1])}


def meets(q, certificate):
    if q.epsilon_ref is not None:
        return certificate["paired"][0] >= -q.epsilon_ref
    if q.utility_floor is not None:
        return certificate["utility"][0] >= q.utility_floor
    return True


def hyper_upper(n, draws, hits, delta):
    """Invert the finite-population lower tail exactly, retaining equality."""
    if not 0 <= hits <= draws <= n or not 0 < delta < 1:
        raise ValueError("invalid sampling design")
    if hits == draws or draws == n:
        return n - draws + hits
    threshold = Fraction(str(delta)) * comb(n, draws)
    lo, hi = hits, n - draws + hits
    while lo < hi:
        k = (lo + hi + 1) // 2
        ways = sum(
            comb(k, j) * comb(n - k, draws - j)
            for j in range(max(0, draws + k - n), min(k, hits) + 1)
        )
        if ways < threshold:
            hi = k - 1
        else:
            lo = k
    return lo


def audit_bound(q, before, sample_inside, sample_outside, delta):
    """Uniform draws among previously unknown references, conditioned on stratum sizes."""
    if not set(sample_inside + sample_outside) <= {0, 1}:
        raise ValueError("invalid reference decisions")
    d = Fraction(str(delta)) / 2
    fp = before.fp + hyper_upper(before.inside, len(sample_inside), sample_inside.count(0), d)
    missed = before.missed + hyper_upper(
        before.outside, len(sample_outside), sum(sample_outside), d
    )
    utility, paired = values(q, before.returned, before.returned - fp, missed)
    return {
        "utility_lower": utility,
        "paired_lower": paired,
        "delta": delta,
        "reference_fp_upper": fp,
        "missed_upper": missed,
    }
