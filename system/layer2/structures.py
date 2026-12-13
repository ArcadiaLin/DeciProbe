"""Stateless codecs. They never decide whether to dispatch another action."""

from dataclasses import dataclass, field, replace
from math import isfinite
from typing import Protocol


class StructureCodec(Protocol):
    def decode(self, observations): ...


class S0_Pointwise:
    def decode(self, observations):
        return observations[0].probabilities[1]


class S1_Existence(S0_Pointwise):
    pass


class S2_Witness:
    def decode(self, observations):
        p = observations[0].probabilities
        return p[0], p[1:-1], p[-1]


class ScorePairCombiner(Protocol):
    def combine(self, vec_l, vec_r) -> tuple[float, bool]: ...


class StrictOrderConvolution:
    def combine(self, vec_l, vec_r):
        if len(vec_l) != len(vec_r):
            raise ValueError("incompatible rubrics")
        p = sum(x * sum(vec_r[:i]) for i, x in enumerate(vec_l))
        tie = vec_l.index(max(vec_l)) == vec_r.index(max(vec_r))
        return p, tie


@dataclass(frozen=True)
class UtilityBoundaryConvolution:
    """Center S4 near-boundary fallback on the query Bayes utility cutoff tau* = F / (A + F).

    Reduces identically to StrictOrderConvolution when `width == 0.0`. When `threshold` is
    left None, `system.runner.run` binds it automatically from `contract.weights`.
    """

    width: float = 0.0
    threshold: float | None = None

    def __post_init__(self):
        if not isfinite(self.width) or self.width < 0.0:
            raise ValueError("UtilityBoundaryConvolution width must be finite and >= 0")
        if self.threshold is not None and (
            not isfinite(self.threshold) or not (0.0 <= self.threshold <= 1.0)
        ):
            raise ValueError("UtilityBoundaryConvolution threshold must lie in [0, 1]")

    def with_threshold(self, threshold: float) -> "UtilityBoundaryConvolution":
        return replace(self, threshold=float(threshold))

    def needs_fallback(self, p: float, tie: bool) -> bool:
        if tie or self.width <= 0.0:
            return tie
        tau = 0.5 if self.threshold is None else self.threshold
        return abs(float(p) - tau) <= self.width + 1e-15

    def combine(self, vec_l, vec_r):
        p, tie = StrictOrderConvolution().combine(vec_l, vec_r)
        return p, self.needs_fallback(p, tie)


@dataclass(frozen=True)
class S4_Score1D:
    combiner: ScorePairCombiner = field(default_factory=StrictOrderConvolution)

    def decode(self, observations):
        vectors = [o.probabilities for o in observations]
        if len(vectors) == 1:
            v = vectors[0]
            p = sum(v[3:])
            tie = v.index(max(v)) == 0
            if hasattr(self.combiner, "needs_fallback"):
                return p, self.combiner.needs_fallback(p, tie)
            return p, tie
        return self.combiner.combine(*vectors)
