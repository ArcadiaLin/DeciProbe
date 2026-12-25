"""Anytime bounded means and a separate expected-value protection test.

Ordinary channels require a declared bound on conditional bias. A finite
channel requires a fixed population in uniformly random order. Check at any
prefix, including after a variable-sized, price-dependent wave. No skipping.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

from system.physical.tuning import exact, nonnegative


def _log_penalty(delta: Fraction) -> Fraction:
    # Round the argument above 2/delta, then the correctly rounded log upward.
    with localcontext() as ctx:
        ctx.prec = 40
        argument = (Decimal(2 * delta.denominator) / delta.numerator).next_plus()
        return Fraction(argument.ln().next_plus())


class AnytimeMean:
    """One channel, one preallocated risk. No independence across channels required."""

    def __init__(self, delta, *, population: int | None = None, lower=0, upper=1):
        self.lower, self.upper = exact(lower), exact(upper)
        self.delta = exact(delta)
        if self.lower >= self.upper or not 0 < self.delta < 1:
            raise ValueError("invalid range or risk")
        if population is not None and (type(population) is not int or population <= 0):
            raise ValueError("positive population required")
        self.population = population
        self.n = 0
        self.total = self.weight = self.center = Fraction()
        self.penalty = _log_penalty(self.delta)

    def observe(self, value, *, prediction, weight, bias=None) -> None:
        """Prediction, weight, inclusion and bias must be predictable."""
        x, m, w = exact(value), exact(prediction), exact(weight)
        if not (self.lower <= x <= self.upper and self.lower <= m <= self.upper):
            raise ValueError("score or prediction outside the declared range")
        if not 0 <= w <= 1 / (2 * (self.upper - self.lower)):
            raise ValueError("weight exceeds the supermartingale range")
        size = self.population
        if size is None:
            if bias is None:
                raise ValueError("declare a conditional bias bound")
            self.penalty += w * nonnegative(bias)
            self.center += w * x
            self.weight += w
        else:
            if self.n == size or bias is not None:
                raise ValueError("finite population exhausted or mixed sampling models")
            self.center += w * (x + self.total / (size - self.n))
            self.weight += w * size / (size - self.n)
        self.penalty += (w * (x - m)) ** 2
        self.total += x
        self.n += 1

    def bit(self, value: int, weight=Fraction(1, 2)):
        if self.population is None or self.lower != 0 or self.upper != 1 or value not in (0, 1):
            raise ValueError("need a finite binary channel")
        # Predict from earlier observations only. Quantization bounds denominator growth.
        m = Fraction(round(16 * (self.total + 1) / (self.n + 2)), 16)
        self.observe(int(value), weight=weight, prediction=m)

    def interval(self, *, remaining=False) -> tuple[Fraction, Fraction]:
        n = self.population
        if remaining and (n is None or self.n == n):
            raise ValueError("no finite remainder")
        if n == self.n:
            return (self.total / self.n,) * 2
        if not self.weight:
            return self.lower, self.upper
        lo = (self.center - self.penalty) / self.weight
        hi = (self.center + self.penalty) / self.weight
        if remaining:
            lo = (n * lo - self.total) / (n - self.n)
            hi = (n * hi - self.total) / (n - self.n)
        lo, hi = max(self.lower, lo), min(self.upper, hi)
        # Inconsistent data/coverage failure must never authorize a switch.
        return (lo, hi) if lo <= hi else (self.lower, self.upper)


@dataclass(frozen=True)
class Protection:
    """A declared root loss allowance and joint failure budget for a complete policy.

    For continuation checks, use the worst feasible expected child allowance.
    Cost feasibility, coupling, and simultaneous coverage must be established
    separately. A point forecast cannot supply a certified loss.
    """

    allowance: Fraction
    delta: Fraction
    span: Fraction
    root: Fraction = Fraction()

    def __post_init__(self):
        for field in ("allowance", "delta", "span", "root"):
            object.__setattr__(self, field, nonnegative(getattr(self, field)))
        if self.delta >= 1:
            raise ValueError("invalid joint failure probability")

    @property
    def required(self):
        return self.root + self.delta * self.span

    def permits(self, loss_upper, *, future=0) -> bool:
        return (
            loss_upper is not None
            and self.required <= self.allowance
            and exact(loss_upper) + nonnegative(future) <= self.root
        )
