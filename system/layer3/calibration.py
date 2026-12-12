from math import log
from typing import Protocol

from scipy.special import expit


class PosteriorEstimator(Protocol):
    def estimate(self, p, action, catalog) -> float: ...


class RawProbability:
    def estimate(self, p, action, catalog):
        return p


class FrozenPlatt:
    """Use the registered prior if present, never fit against query outcomes."""

    def estimate(self, p, action, catalog):
        coeff = catalog.calibration.get(
            (action.kind, action.tier, action.bucket),
            catalog.calibration.get((action.kind, action.tier, "")),
        )
        if action.kind == "S1":
            coeff = catalog.calibration.get(
                ("S1", action.tier, f"{action.k}:{action.bucket}"), coeff
            )
        if coeff is None:
            return p
        a, b = coeff
        p = max(1e-6, min(1 - 1e-6, p))
        return float(expit(a * log(p / (1 - p)) + b))
