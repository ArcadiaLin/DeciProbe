from dataclasses import dataclass
from typing import Protocol


class CostPredictor(Protocol):
    def estimate_incremental(self, action, state, catalog) -> float: ...


class PlanForecaster(Protocol):
    def estimate(self, plan, option, state, catalog, contract): ...


@dataclass(frozen=True)
class ConditionalCost:
    fallback_probability: float = 1.0

    def estimate_incremental(self, action, state, catalog):
        if action.key in catalog.paid:
            return 0.0
        cost = catalog.estimate(action)
        if action.kind not in ("S1", "S2"):
            return cost
        probs = state.memory.get("fallback_probabilities", {})
        for cid in action.members:
            p = probs.get((action.key, cid), self.fallback_probability)
            if len(action.members) == 1:
                p = 1.0
            if not 0 <= p <= 1:
                raise ValueError("invalid fallback probability")
            a = catalog.point[action.tier, cid]
            if a.key not in state.pending:
                cost += p * catalog.estimate(a)
        return cost
