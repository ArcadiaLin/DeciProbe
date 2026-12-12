"""Stateless codecs. They never decide whether to dispatch another action."""

from dataclasses import dataclass, field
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
class S4_Score1D:
    combiner: ScorePairCombiner = field(default_factory=StrictOrderConvolution)

    def decode(self, observations):
        vectors = [o.probabilities for o in observations]
        if len(vectors) == 1:
            v = vectors[0]
            return sum(v[3:]), v.index(max(v)) == 0
        return self.combiner.combine(*vectors)
