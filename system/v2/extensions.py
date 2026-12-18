"""Extension interfaces kept outside the formal default path (§2.2, §5.2, §6).

* Entity score reduction (S4, §6.2): pair score p̃(e1 ≻ e2) = Σ_{a≻b} P(a|e1) P(b|e2), distinct
  entity materialization charged once, uncertain pairs returned to pointwise verification.
* Registration contract for new reductions (§6.1).
* Externally priced calibration service adapter (§5.2 外部扩展): its own unit/account, never a
  substitute for Y_i unless an independently validated mapping is installed.
BGE-M3 paid views are implemented in the engine (sample-then-full payment from B_part) and are
enabled with ``Mechanisms.paid_view``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


# ----------------------------------------------------------------------------- registration
@dataclass(frozen=True)
class ReductionRegistration:
    """Four items every reduction plan must declare against d_{P,t} (§6.1)."""

    name: str
    scope: str  # predicate condition, evidence view, covered atomic candidates
    incremental_cost: str  # primitives, input lengths, batching, reusable evidence
    recovery: str  # how decisions on original candidates are recovered and aligned with d_{P,t}
    residual: str  # fallback condition, candidates returned to d_{P,t}, expected cost
    declared_semantics: tuple[str, ...] = ()


REGISTRY: dict[str, ReductionRegistration] = {
    "S1": ReductionRegistration(
        "existence",
        "any predicate; frozen complete group inside one bucket; members share instruction",
        "one noul over the group; members re-judged pointwise only if opened",
        "open -> pointwise noul on F_G; closed members keep group-level evidence only",
        "q_G >= theta_open -> D_G = F_G; invalid readout -> D_G = F_G",
    ),
    "S2": ReductionRegistration(
        "unique_witness",
        "any predicate; frozen complete group inside one bucket",
        "one choice over (empty, only_i, multi)",
        "witness confirmed by same-tier pointwise noul before admission",
        "close / verify {i_j} ∩ F_G / expand F_G per the witness gate",
    ),
    "S4": ReductionRegistration(
        "entity_score",
        "join with declared entity keys, a shared ordinal scale and a comparison sign",
        "one score per distinct entity (reused across pairs)",
        "p̃ mapped to the pointwise reference via a fitted same-tier map",
        "ambiguous / overlapping pairs go back to pointwise noul",
        ("entity_keys", "ordinal_scale", "comparison"),
    ),
}


# ----------------------------------------------------------------------------- S4
def pair_score(dist_left: Iterable[float], dist_right: Iterable[float]) -> float:
    """p̃(e1 ≻ e2) = Σ_{a ≻ b} P(a|e1) P(b|e2) under conditional independence of the two levels."""
    l = np.asarray(list(dist_left), float)
    r = np.asarray(list(dist_right), float)
    cdf_r = np.concatenate([[0.0], np.cumsum(r)[:-1]])  # P(level_r < a)
    return float(np.sum(l * cdf_r))


def distinct_entity_actions(pairs: Iterable[tuple[str, str]], tier: str, score_actions: Mapping[tuple[str, str], object], paid: set[str]):
    """Distinct S4 actions needed for `pairs` that are not paid yet (each entity once)."""
    need = []
    seen = set()
    for e1, e2 in pairs:
        for e in (e1, e2):
            a = score_actions.get((tier, e))
            if a is None or a.key in paid or a.key in seen:
                continue
            seen.add(a.key)
            need.append(a)
    return need


def materialization_cost(actions, price: Callable[[object], float]) -> float:
    """m distinct score calls: Σ c(a) over distinct actions (r residual pairs are priced separately)."""
    return float(sum(price(a) for a in {a.key: a for a in actions}.values()))


# ----------------------------------------------------------------------------- external oracle
class CalibrationService(Protocol):
    unit: str  # e.g. "usd"

    def judge(self, cids: list[str]) -> tuple[dict[str, float], float]: ...


@dataclass
class PricedExternalOracle:
    """Adapter for a money-priced closed calibration model (never in the local tier pool).

    Its judgments can update a local probability map only after ``validated_mapping`` holds an
    independently estimated map from its signal to the reference event; otherwise they are
    refused for admission, ranking and certification.
    """

    service: CalibrationService
    budget: float
    validated_mapping: Callable[[float], float] | None = None
    spent: float = 0.0
    log: list = field(default_factory=list)

    @property
    def unit(self) -> str:
        return self.service.unit

    def query(self, cids: list[str]) -> dict[str, float]:
        scores, cost = self.service.judge(cids)
        if self.spent + cost > self.budget + 1e-12:
            raise RuntimeError("external calibration budget exceeded (charged at actual cost)")
        self.spent += cost
        self.log.append({"cids": list(cids), "cost": cost, "unit": self.unit})
        return scores

    def as_reference_probability(self, score: float) -> float:
        if self.validated_mapping is None:
            raise PermissionError("unvalidated external judgments cannot stand in for Y_i")
        return float(self.validated_mapping(score))
