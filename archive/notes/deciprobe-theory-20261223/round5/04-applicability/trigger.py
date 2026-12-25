"""T116. Support functions for an adjacent gate conditional on another gate's actual fee."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import pairwise

from physical import count, exact, ordered


@dataclass(frozen=True)
class Threshold:
    cutoff: int
    hold: int
    cost: F
    lower_probability: F
    maximizing_probability: F


def thresholds(gate, fees, upper, other, direct, maximum, bound):
    """Only upper means of the two counterfactual fallback fees are assumed.

    Include zero even if no legal gate outcome actually achieves it. This
    enlarges the moment class, never excludes a possible physical response.
    """
    outcomes = sorted({count(v) for v in ordered(fees)})
    if len(outcomes) < 2 or outcomes[0] != 0 or not count(direct):
        raise ValueError("need zero and a positive fallback, and a positive direct fee")
    top = outcomes[-1]
    u, v = exact(upper), exact(bound)
    if not (0 <= u <= top and 0 <= v <= count(maximum) and count(other) < direct <= maximum):
        raise ValueError("invalid reserve or marginal bounds")
    count(gate)
    for x, y in pairwise(outcomes):
        lo = max(F(), 1 - u / y)
        candidates = (lo, F(1), v / maximum, (top - u) / (top - x))

        def objective(p, x=x):
            first = min(u, top - (top - x) * p)
            second = direct + (other - direct) * p + min(v, maximum * p)
            return gate + first + second

        score, p = max((objective(p), p) for p in candidates if lo <= p <= 1)
        yield Threshold(x, gate + max(top + direct, x + other + maximum), score, lo, p)
