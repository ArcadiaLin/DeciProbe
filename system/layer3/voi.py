from dataclasses import dataclass
from math import fsum
from typing import Protocol

from ..contracts import ActionSpec, ReservationMode


class CostPredictor(Protocol):
    def estimate_incremental(self, action, state, catalog) -> float: ...


class PlanForecaster(Protocol):
    def estimate(self, plan, option, state, catalog, contract): ...


@dataclass(frozen=True)
class FeasibilityResult:
    feasible: bool
    reason: str
    immediate_cost: float
    min_viable_cost: float
    commit_cost: float
    expected_cost: float
    fresh_followups: tuple[ActionSpec, ...] = ()


@dataclass(frozen=True)
class ActionFeasibility:
    """Shared pre-selection and pre-dispatch gate separating C_hat, C_min, and C_commit."""

    positive: float = 0.95
    reservation_mode: ReservationMode = "lock_min_followup"

    def __post_init__(self):
        if self.reservation_mode not in ("lock_min_followup", "cover_max_branch", "best_effort"):
            raise ValueError(f"unknown reservation mode {self.reservation_mode!r}")
        if not 0 <= self.positive <= 1:
            raise ValueError("invalid positive threshold")

    def check(
        self,
        action: ActionSpec,
        state,
        catalog,
        contract,
        *,
        available: float | None = None,
        prior_commitment: float = 0.0,
        predictor: CostPredictor | None = None,
    ) -> FeasibilityResult:
        avail = state.available if available is None else available
        eff_avail = avail + prior_commitment
        if action.key in state.requested or action.key in catalog.paid:
            return FeasibilityResult(False, "already requested", 0.0, 0.0, 0.0, 0.0)
        if action.kind == "S4" and not catalog.admissions.get("S4"):
            return FeasibilityResult(False, "S4 not admitted", 0.0, 0.0, 0.0, 0.0)
        imm = catalog.estimate(action)
        exp = predictor.estimate_incremental(action, state, catalog) if predictor else imm
        if action.kind not in ("S1", "S2"):
            ok = eff_avail + 1e-12 >= imm
            return FeasibilityResult(ok, "" if ok else "insufficient balance", imm, imm, 0.0, exp)
        points = [catalog.point[action.tier, x] for x in action.members]
        fresh = tuple(
            p
            for p in points
            if p.key not in catalog.paid
            and p.key not in state.pending
            and state.decisions[p.members[0]].source not in ("rule", "S0")
        )
        known = any(
            p.key in catalog.paid
            and (state.decisions[p.members[0]].probability or 0) >= self.positive
            and contract.gain(state.decisions[p.members[0]].probability or 0) >= 0
            for p in points
        )
        if not fresh:
            return FeasibilityResult(False, "no residual", 0.0, 0.0, 0.0, 0.0)
        if len(action.members) == 1 or (action.kind == "S1" and known):
            return FeasibilityResult(False, "singleton or already open", 0.0, 0.0, 0.0, 0.0, fresh)
        min_f = min(catalog.estimate(p) for p in fresh)
        max_f = fsum(catalog.estimate(p) for p in fresh)
        if action.kind == "S2" and not contract.allow_prior:
            c_min = imm + (max_f if self.reservation_mode == "cover_max_branch" else min_f)
            if self.reservation_mode == "lock_min_followup":
                c_commit = min_f
            elif self.reservation_mode == "cover_max_branch":
                c_commit = max_f
            else:
                c_commit = 0.0
        else:
            c_commit = max_f if self.reservation_mode == "cover_max_branch" else 0.0
            c_min = imm + c_commit
        ok = eff_avail + 1e-12 >= c_min
        return FeasibilityResult(
            ok, "" if ok else "insufficient balance", imm, c_min, c_commit, exp, fresh
        )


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
            if a.key not in state.pending and state.decisions[cid].source != "rule":
                cost += p * catalog.estimate(a)
        return cost
