from dataclasses import dataclass
from math import fsum, isfinite
from typing import Protocol

from ..contracts import Plan


def estimate_plan(
    name, cost, contract, returned, posterior, *, reference=None, expected_target=None
):
    """Fixed sets conditional on the same history. None means insufficient information.

    For uncertain future sets pair within each scenario before averaging estimates.
    expected_target is E[min(K,M*)], not min(K,E[M*]).
    """
    result = set(returned)
    ref = None if reference is None else set(reference)
    if contract.limit is not None and max(len(result), len(ref or ())) > contract.limit:
        raise ValueError("forecast exceeds LIMIT")
    utility = delta = None
    if ref is not None and (result ^ ref) <= posterior.keys():
        delta = fsum(
            (1 if x in result else -1) * contract.gain(posterior[x]) for x in sorted(result ^ ref)
        )
    if expected_target is not None and result <= posterior.keys():
        utility = (
            fsum(contract.gain(posterior[x]) for x in sorted(result))
            - contract.weights[2] * expected_target
        )
    return Plan(name, cost, utility, delta)


class AdmissionRule(Protocol):
    def admit(self, state, contract) -> tuple[str, ...]: ...


class MarginalAdmission:
    def admit(self, state, contract):
        order = []
        for cid, d in state.decisions.items():
            if (
                not d.eligible
                or d.probability is None
                or (d.source == "prior" and not contract.allow_prior)
            ):
                continue
            if contract.gain(d.probability) >= -1e-15:
                order.append((-d.probability, cid))
        return tuple(x for _, x in sorted(order)[: contract.limit])


@dataclass(frozen=True)
class FixedCutoffAdmission(MarginalAdmission):
    threshold: float

    def __post_init__(self):
        if not 0 <= self.threshold <= 1:
            raise ValueError("invalid fixed threshold")

    def admit(self, state, contract):
        return tuple(
            i
            for i in super().admit(state, contract)
            if state.decisions[i].probability >= self.threshold
        )


class ConstraintChecker(Protocol):
    def select(self, plans, state, contract) -> Plan | None: ...


class QueryConstraints:
    def select(self, plans, state, contract):
        choices = []
        for plan in plans:
            if (
                not isfinite(plan.cost)
                or not 0 <= plan.cost <= min(state.available, contract.budget) + 1e-12
            ):
                continue
            value = plan.paired_delta if contract.epsilon is not None else plan.utility
            floor = -contract.epsilon if contract.epsilon is not None else contract.utility_floor
            if value is None or not isfinite(value) or (floor is not None and value < floor):
                continue
            priority = (plan.cost, -value) if contract.mode == "utility" else (-value, plan.cost)
            choices.append((priority, plan))
        return min(choices, key=lambda item: item[0])[1] if choices else None
