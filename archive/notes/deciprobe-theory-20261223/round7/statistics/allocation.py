"""T148. Construct a frozen comparison from paid, bounded calibration tickets."""

from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt

from receipts import Channel, analyze, dot, integer, number, probability, validated, width


def sqrt_up(x, bits=32):
    x = number(x)
    if x < 0:
        raise ValueError("negative radicand")
    scale = 1 << integer(bits)
    top = x.numerator * scale**2
    v = isqrt(top // x.denominator)
    return F(v + int(v * v * x.denominator < top), scale)


def log_budget(alpha):
    """Certified rational upper bound for log(2/alpha) with natural logarithm."""
    a = probability(alpha)
    if not 0 < a < 1:
        raise ValueError("strictly positive failure budget below one needed")
    v = 2 / a
    n = v.numerator.bit_length() - v.denominator.bit_length()
    if (1 << n) * v.denominator < v.numerator:
        n += 1
    return F(7 * n, 10)


def allocation(spans, costs, budget, *, exact=False):
    """For fixed spans minimize the sum of squared spans/counts by DP or round."""
    w = tuple(map(number, spans))
    c = tuple(integer(x, 1) for x in costs)
    budget = integer(budget)
    if len(w) != len(c) or any(x < 0 for x in w):
        raise ValueError("invalid costs or score spans")
    need = sum(y for x, y in zip(w, c, strict=True) if x)
    if need > budget:
        return None
    if not need:
        return (0,) * len(c)
    if not exact:
        ratios = [x / sqrt_up(y) for x, y in zip(w, c, strict=True)]
        total = dot(ratios, c)
        return tuple(1 + int((budget - need) * r / total) if r else 0 for r in ratios)
    reachable = {0: (F(0), ())}
    for span, cost in zip(w, c, strict=True):
        following = {}
        for spent, (variance, counts) in reachable.items():
            choices = range(1, (budget - spent) // cost + 1) if span else (0,)
            for n in choices:
                key = spent + n * cost
                new = (variance + (span**2 / n if n else 0), counts + (n,))
                if key not in following or new < following[key]:
                    following[key] = new
        reachable = following
    return min(reachable.values())[1]


@dataclass(frozen=True)
class Design:
    """One registered comparison at a single look, before observing samples."""

    scores: tuple
    residual: tuple
    counts: tuple
    fee: int
    bias: F
    noise: F

    @property
    def error(self):
        return self.bias + self.noise

    def read(self, histograms):
        center = (max(self.residual) + min(self.residual)) / 2
        for f, n, hist in zip(self.scores, self.counts, histograms, strict=True):
            hist = tuple(map(integer, hist))
            if len(hist) != len(f) or sum(hist) != n:
                raise ValueError("missing or inconsistent receipts")
            if not n and width(f):
                raise ValueError("unmeasured score")
            center += dot(f, hist) / n if n else f[0]
        return center - self.error, center + self.error


def plan(d, channels, costs, budget, alpha, *, exact=False):
    """Fit on public models. Channel radius here is a transfer bound, not sampling error."""
    d, channels = validated(d, channels)
    costs = tuple(integer(x, 1) for x in costs)
    budget = integer(budget)
    L = log_budget(alpha)
    measured = tuple(
        Channel(c.rows, min(F(1), c.radius + sqrt_up(L * fee / (2 * budget))) if budget else 1)
        for c, fee in zip(channels, costs, strict=True)
    )
    dual = analyze(d, measured)
    spans = tuple(map(width, dual.scores))
    counts = allocation(spans, costs, budget, exact=exact)
    fallback = Design(
        tuple((F(0),) * c.size for c in channels), d, (0,) * len(channels), 0, width(d) / 2, F(0)
    )
    if counts is None:
        return fallback
    bias = width(dual.residual) / 2 + sum(
        w * c.radius for w, c in zip(spans, channels, strict=True)
    )
    var = sum((w**2 / n for w, n in zip(spans, counts, strict=True) if n), F(0))
    noise = sqrt_up(L * var / 2)
    if bias + noise >= fallback.error:
        return fallback
    fee = sum(n * c for n, c in zip(counts, costs, strict=True))
    return Design(dual.scores, dual.residual, counts, fee, bias, noise)


@dataclass(frozen=True)
class Label:
    """The sole extra S0 reference request required by an unbiased contrast."""

    key: int | None
    center: F
    multiplier: F

    def score(self, y=None):
        if self.key is None:
            if y is not None:
                raise ValueError("no request issued")
            return self.center
        if integer(y) > 1:
            raise ValueError("binary reference needed")
        return self.center + self.multiplier * (y - F(1, 2))


def request(new, base, confirmed, A, fp, randbelow):
    """Both frozen output sets and any known reference bits must already be paid."""
    new, base = tuple(map(integer, new)), tuple(map(integer, base))
    if len(set(new)) != len(new) or len(set(base)) != len(base):
        raise ValueError("duplicate returned ID")
    if any(integer(y) > 1 for y in confirmed.values()):
        raise ValueError("invalid reference value")
    for key in confirmed:
        integer(key)
    A, fp = number(A), number(fp)
    if A <= 0 or fp < 0:
        raise ValueError("invalid gain or false-positive loss")
    added = set(new)
    changed = sorted(added ^ set(base))
    sign = {i: (1 if i in added else -1) for i in changed}
    center = (A - fp) * (len(new) - len(base)) / 2
    hidden = []
    for i in changed:
        if i in confirmed:
            center += (A + fp) * sign[i] * (confirmed[i] - F(1, 2))
        else:
            hidden.append(i)
    if not hidden:
        return Label(None, center, F(0))
    index = integer(randbelow(len(hidden)))
    if index >= len(hidden):
        raise ValueError("draw outside the sample frame")
    i = hidden[index]
    return Label(i, center, (A + fp) * len(hidden) * sign[i])
