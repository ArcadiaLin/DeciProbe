from dataclasses import dataclass
from typing import Protocol


class GroupFallbackGate(Protocol):
    def decide(self, *scores) -> tuple[int, ...]: ...


class S2FallbackGate(Protocol):
    def decide(self, s_0, s_only, s_multi) -> tuple[int, ...]: ...


@dataclass(frozen=True)
class ExistenceGate:
    threshold: float = 0.5

    def __post_init__(self):
        if not 0 <= self.threshold <= 1:
            raise ValueError("invalid opening probability")

    def decide(self, p, n):
        return tuple(range(n)) if p >= self.threshold else ()


@dataclass(frozen=True)
class SelectiveVerifyGate:
    theta0: float = 0.90
    theta1: float = 0.95

    def __post_init__(self):
        if not (0 <= self.theta0 <= 1 and 0 <= self.theta1 <= 1):
            raise ValueError("invalid routing threshold")

    def decide(self, s_0, s_only, s_multi):
        probs = (s_0, *s_only, s_multi)
        best = probs.index(max(probs))
        if best == 0 and s_0 > self.theta0:
            return ()
        if 1 <= best <= len(s_only) and s_0 + probs[best] >= self.theta1:
            return (best - 1,)
        return tuple(range(len(s_only)))
