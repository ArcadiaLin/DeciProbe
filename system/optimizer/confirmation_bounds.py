"""T169.4 for independent, one-shot, equivalent confirmations only.

A cost vector here is a pathwise additive *lower* price in every named
coordinate. Raw MultiQ orders, upgrades, shared latent states, non-equivalent
tests, unaccounted discounts or side observations invalidate the bound.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import ceil

from system.contract.compiler import UnsupportedContract
from system.physical.tuning import nonnegative


@dataclass(frozen=True)
class Confirmation:
    identity: str
    probability: Fraction
    alternatives: tuple[tuple[Fraction, ...], ...]

    def __post_init__(self):
        p = nonnegative(self.probability)
        costs = tuple(tuple(map(nonnegative, a)) for a in self.alternatives)
        if (
            not self.identity
            or p > 1
            or not costs
            or not costs[0]
            or any(len(a) != len(costs[0]) for a in costs)
        ):
            raise ValueError("invalid probability or confirmation cost vectors")
        object.__setattr__(self, "probability", p)
        object.__setattr__(self, "alternatives", costs)


@dataclass(frozen=True)
class Assumptions:
    independent_bits: bool
    equivalent_confirmations: bool
    once_without_side_information: bool
    additive_lower_prices: bool

    def require(self):
        if not all(
            v is True
            for v in (
                self.independent_bits,
                self.equivalent_confirmations,
                self.once_without_side_information,
                self.additive_lower_prices,
            )
        ):
            raise UnsupportedContract("no independent-confirmation bound in this domain")


@dataclass(frozen=True)
class HitBound:
    prefix: tuple[Fraction, ...]
    upper: Fraction
    rounding_slack: Fraction


def dot(x, y):
    return sum((a * b for a, b in zip(x, y, strict=True)), Fraction())


def _net(identity, price):
    cheapest = min(dot(price, c) for c in identity.alternatives)
    return max(Fraction(), identity.probability - cheapest)


def _descending(identities, price, bins):
    values = (_net(i, price) for i in identities)
    if bins is None:
        yield from sorted(values, reverse=True)
        return
    histogram = [0] * (bins + 1)
    for b in values:
        histogram[ceil(b * bins)] += 1
    for j in range(bins, -1, -1):
        if histogram[j]:
            value = Fraction(j, bins)
            for _ in range(histogram[j]):
                yield value


def truncated_hits(probabilities, k):
    """H_K by propagating only the states with fewer than K hits."""
    p = tuple(map(nonnegative, probabilities))
    if type(k) is not int or k < 0 or any(x > 1 for x in p):
        raise ValueError("invalid quota or probabilities")
    if k == 0:
        return Fraction()
    if k >= len(p):
        return sum(p, Fraction())
    pmf = [Fraction(1)] + [Fraction()] * (k - 1)
    total = Fraction()
    for x in p:
        total += x * sum(pmf)
        for j in range(k - 1, 0, -1):
            pmf[j] = (1 - x) * pmf[j] + x * pmf[j - 1]
        pmf[0] *= 1 - x
    return total


def hit_bound(
    identities, capacity, prices, k, *, assumptions: Assumptions, bins: int | None = None
):
    """Append the zero price. No floating-point rounding or product of MQ slots."""
    assumptions.require()
    if bins is not None and (type(bins) is not int or bins <= 0):
        raise ValueError("positive integer bucket denominator required")
    identities = tuple(identities)
    if any(not isinstance(i, Confirmation) for i in identities):
        raise UnsupportedContract("only typed one-shot confirmations are admitted")
    capacity = tuple(map(nonnegative, capacity))
    d = len(capacity)
    if (
        not d
        or len({i.identity for i in identities}) != len(identities)
        or any(len(i.alternatives[0]) != d for i in identities)
    ):
        raise ValueError("dimension mismatch or duplicate identity")
    zero = (Fraction(),) * d
    prefix = None
    for price in (zero, *prices):
        price = tuple(map(nonnegative, price))
        if len(price) != d:
            raise ValueError("price dimension mismatch")
        curve = [dot(price, capacity)]
        for b in _descending(identities, price, bins):
            curve.append(curve[-1] + b)
        prefix = curve if prefix is None else list(map(min, prefix, curve))
    slopes = [b - a for a, b in pairwise(prefix)]
    if prefix[0] != 0 or any(x < y for x, y in pairwise(slopes)):
        raise ArithmeticError("invalid prefix envelope")
    return HitBound(
        tuple(prefix),
        truncated_hits(slopes, k),
        Fraction(len(identities), bins) if bins else Fraction(),
    )
