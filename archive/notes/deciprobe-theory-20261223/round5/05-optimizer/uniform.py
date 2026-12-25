"""T98.6. Exact same-direction reduction for scaling.Job, with bounded valuation work."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import cache
from math import comb, isqrt

if __package__:
    from . import exchange, scaling
else:
    import exchange
    import scaling

from physical import count

# A limit on binomial construction. This never shortens the selected physical plan.
_COMB_BITS = 10_000


def _shortfall(m, k, a, b):
    """E[(k-X)+], for 0 < k < m. Use the cheaper of two binomial identities."""
    n = m + a + b - 1
    d, p = a + b - 1, a + k - 1
    if min(d, m) <= min(p, n - p):
        x, y, v = a + k, b + m - k, b
        scale = F(1, comb(n, d))
    else:
        x, y, v = a + b, m, k
        scale = F(p + 1, (d + 1) * comb(n, p))
    h = min(k, b)
    term = comb(x, a + 1) * comb(y, v - 1)
    total = term
    for j in range(1, h):
        term = term * (x - a - j) * (v - j) // ((a + j + 1) * (y - v + j + 1))
        total += (j + 1) * term
    return scale * total


def _exact(m, k, a, b):
    """Beta-binomial truncated mean. The caller must bound combination sizes first."""
    if not k:
        return F(0)
    mean = F(m * a, a + b)
    if m <= k:
        return mean
    if min(k, b) <= min(m - k, a):
        return k - _shortfall(m, k, a, b)
    return mean - _shortfall(m, m - k, b, a)


def _through(size, k, a, b, bits):
    """Largest guaranteed exact prefix, monotone over the counts of a single job."""
    if not k or size <= k:
        return size
    room = max(0, bits // (size + a + b + 1).bit_length() - 2)
    if min(a + b - 1, a + k - 1) <= room:
        return size
    return min(size, max(k, room, k - b + room))


def _bounds(m, k, a, b, through, exact):
    if m <= through:
        value = exact(m)
        return value, value
    # Here m > through >= k >= 1. Keep all bounds monotone in m.
    anchor = exact(through)
    mean = F(m * a, a + b)
    chord = F(k * a, a + b)
    second = k * mean / (k + F((m - 1) * (a + 1), a + b + 1))
    # Cap the sample size so its mean stays below k. The ceiling is monotone in t.
    t = min(m, k * (a + b) // a)
    sigma = 1 + isqrt((a * b * (t + a + b) - 1) // (t * (a + b + 1)))
    spread = F(t * (2 * a - sigma), 2 * (a + b))
    lower = max(anchor, chord, second, spread)
    if a > 1:
        lower = max(lower, k - F(((k + 1) ** 2 // 4) * (a + b - 1), (m + 1) * (a - 1)))
    upper = min(F(k), mean, anchor * m / through)
    assert lower <= upper
    return lower, upper


@dataclass(frozen=True)
class Result:
    job: scaling.Job
    packing: exchange.Result
    lower: F
    upper: F
    chosen_upper: F
    baseline: F
    baseline_plan: exchange.Result
    fixed_interval: tuple[F, F]  # strongest one-shape comparator, without numerical truncation
    exact_through: int

    @property
    def complete(self):
        """The optimal expected value is identified exactly."""
        return self.lower == self.upper

    @property
    def optimal(self):
        """The plan can be optimal even when representing its exact value is too costly."""
        return self.packing.complete or not self.job.k

    @property
    def expanded(self):
        return self.packing.expanded

    def next(self, history=()):
        return self.packing.next(history)

    def freeze(self, history=()):
        return self.packing.freeze(history)

    def execute(self, observe):
        return self.packing.execute(observe)

    def bridge(self, *, scope, protocol="T98.6-binary-v1", version="beta-pack-v1", max_items=None):
        return self.packing.bridge(
            scope=scope, protocol=protocol, version=version, max_items=max_items
        )


def _fixed(packing, through):
    """Strongest one-shape comparator whose value fits the proven exact range."""
    if packing.baseline <= through:
        return packing.fixed()
    job = packing.job
    best, runs = 0, ()
    for x in job.batches:
        w = sum(x.counts)
        n = min(through // w, exchange._fits(job.sizes, job.budget, x))
        if n * w > best:
            best, runs = n * w, ((x, n),)
    return replace(packing, lower=best, runs=runs)


def solve(job, *, limit=None, bits=_COMB_BITS):
    """Bounded integer splits. bits controls combination work, never dispatch or payments."""
    if type(job) is not scaling.Job:
        raise TypeError("use a scaling.Job")
    if len(set(job.signs)) != 1:
        raise scaling.Missing("opposite directions require general T98 or a different model")
    count(bits)
    a, b = (job.alpha, job.beta) if job.signs[0] == 1 else (job.beta, job.alpha)
    k = job.k
    packing = exchange.solve(
        exchange.Job(job.sizes, job.batches, job.budget, k, job.probes, job.complete, True),
        limit=limit,
    )
    through = _through(sum(job.sizes), k, a, b, bits)

    @cache
    def exact(m):
        assert m <= through
        return _exact(m, k, a, b)

    def bounds(m):
        return _bounds(m, k, a, b, through, exact)

    lower, paid_hi = bounds(packing.lower)
    upper = bounds(packing.upper)[1]
    fixed = _fixed(packing, through)
    baseline = exact(fixed.lower)
    fixed_interval = bounds(packing.baseline)
    assert baseline <= fixed_interval[0] <= lower <= paid_hi <= upper
    return Result(job, packing, lower, upper, paid_hi, baseline, fixed, fixed_interval, through)
