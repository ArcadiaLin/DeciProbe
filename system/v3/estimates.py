"""Cal-only expected admission gain and verification frequencies for fresh requests."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from system.contracts import ActionSpec

from .waves import Prices


@dataclass(frozen=True)
class Inputs:
    """Public inputs for one request. The group order is part of its identity."""

    action: ActionSpec
    lexical: float
    length: int
    direct: tuple[ActionSpec, ...] = ()

    @property
    def shape(self):
        return self.action.tier, self.action.kind, len(self.action.members)


@dataclass(frozen=True)
class Sample:
    inputs: Inputs
    gain: float
    verified: tuple[int, ...]  # one bit per group member, empty for S0
    fold: int


@dataclass(frozen=True)
class Bins:
    positive: tuple[float, ...]
    length: tuple[int, ...]

    @classmethod
    def fit(cls, points: Iterable[Inputs]) -> Bins:
        """Freeze bins using only the free single-item features on calibration."""
        rows = tuple(points)
        if not rows or any(p.action.kind != "S0" for p in rows):
            raise ValueError("need direct calibration features")

        def cuts(values, n):
            xs = sorted(values)
            if not xs:
                return ()
            return tuple(sorted({xs[(len(xs) * i - 1) // n] for i in range(1, n)}))

        return cls(
            cuts((p.lexical for p in rows if p.lexical > 0), 8),
            cuts((p.length for p in rows), 4),
        )

    def keys(self, request: Inputs):
        bucket = 0 if request.lexical <= 0 else 1 + bisect_left(self.positive, request.lexical)
        length = bisect_left(self.length, request.length)
        yield request.shape
        yield (*request.shape, bucket)
        yield (*request.shape, bucket, length)


class Estimates:
    """Nested empirical means with a declared shrinkage mass and shape-specific fallback."""

    def __init__(self, bins: Bins, samples: Iterable[Sample], mass: float = 8.0):
        if not isfinite(mass) or mass < 0:
            raise ValueError("invalid shrinkage mass")
        self.bins, self.mass = bins, mass
        counts = defaultdict(int)
        totals = {}
        for sample in samples:
            if not isfinite(sample.gain) or not set(sample.verified) <= {0, 1}:
                raise ValueError("invalid training outcome")
            if len(sample.verified) != len(sample.inputs.direct):
                raise ValueError("incomplete verification outcomes")
            values = (sample.gain, *sample.verified)
            for key in bins.keys(sample.inputs):
                if key not in totals:
                    totals[key] = [0.0] * len(values)
                counts[key] += 1
                for i, x in enumerate(values):
                    totals[key][i] += x
        self._values = {}
        for key in sorted(totals, key=len):
            parent = self._values.get(key[:-1])
            if parent is None:
                self._values[key] = tuple(x / counts[key] for x in totals[key])
            else:
                self._values[key] = tuple(
                    (x + mass * y) / (counts[key] + mass)
                    for x, y in zip(totals[key], parent, strict=True)
                )

    def predict(self, request: Inputs) -> tuple[float, ...] | None:
        result = None
        for key in self.bins.keys(request):
            if key not in self._values:
                break
            result = self._values[key]
        return result

    def offer(self, request: Inputs, prices: Prices):
        prediction = self.predict(request)
        if prediction is None:
            return None
        gain, *probabilities = prediction
        return prices.offer(
            request.action, gain, tuple(zip(request.direct, probabilities, strict=True))
        )
