"""Host-independent scalar readouts. Fitting algorithms are supplied by the host."""

from __future__ import annotations

from math import exp, log
from typing import Protocol


class ReferenceProtocol(Protocol):
    tier: str

    def decide(self, q: float) -> int: ...


def logit(p):
    q = max(1e-6, min(p, 1 - 1e-6))
    return log(q / (1 - q))


def platt(p, a, b):
    z = a * logit(p) + b
    if z >= 0:
        return 1 / (1 + exp(-z))
    x = exp(z)
    return x / (1 + x)
