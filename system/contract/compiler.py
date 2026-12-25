"""Compile query clauses independently of the workload, policy and future observations.

The query declaration owns the reference protocol, payoff weights, numeric LIMIT,
quality tolerance (in total utility units) and resource accounts. The additional
clauses below have no implicit dependency on the operator or on one another.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from math import isfinite
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from system.contract.query import QueryContract

Coverage = Literal["best_effort", "logical_full", "direct_full", "reference_full"]
Evidence = Literal["any_direct", "reference_only"]
Objective = Literal["max_utility_under_budget", "min_cost_under_quality"]
Risk = Literal["expected", "protected"]


class UnsupportedContract(NotImplementedError):
    """Valid clauses outside the selected solver's domain. No infeasibility claim."""


@dataclass(frozen=True)
class Cardinality:
    kind: Literal["unbounded", "at_most", "exact", "at_least"] = "unbounded"
    k: int | None = None

    def __post_init__(self):
        if self.kind == "unbounded":
            if self.k is not None:
                raise ValueError("unbounded has no count")
        elif self.kind not in ("at_most", "exact", "at_least"):
            raise ValueError("unknown count clause")
        elif type(self.k) is not int or self.k < 0:
            raise ValueError("need a nonnegative integer count")


@dataclass(frozen=True)
class Contract:
    query: QueryContract
    coverage: Coverage = "best_effort"
    evidence: Evidence = "any_direct"
    objective: Objective = "max_utility_under_budget"
    risk: Risk = "expected"
    cardinality: Cardinality | None = None


@dataclass(frozen=True)
class Problem:
    contract: Contract
    cardinality: Cardinality
    cap: float

    @property
    def query(self):
        return self.contract.query

    @property
    def full(self):
        return self.contract.coverage != "best_effort"

    @property
    def minimize(self):
        return self.contract.objective == "min_cost_under_quality"

    @property
    def threshold(self):
        q = self.query
        return q.F / (q.A + q.F)

    @property
    def may_close(self):
        return self.contract.coverage in ("best_effort", "logical_full")

    def can_finish_block(self, kind: str, tier: str) -> bool:
        """Fresh terminal blocks only. Information-only probes need a continuation."""
        if kind in ("S1", "S2"):
            return self.may_close
        return kind == "S0" and (
            self.contract.coverage != "reference_full" or tier == self.query.reference.tier
        )

    def eligible(self, tier: str, p: float | Fraction) -> bool:
        """Called only on valid direct judgments. Reference readouts are binary here."""
        return self.contract.evidence == "any_direct" or (
            tier == self.query.reference.tier and p == 1
        )

    def gain(self, p):
        if not 0 <= p <= 1:
            raise ValueError("invalid direct probability")
        q = self.query
        if isinstance(p, Fraction):
            return (Fraction(str(q.r_tp)) + Fraction(str(q.l_fn))) * p - Fraction(str(q.F)) * (
                1 - p
            )
        return q.A * p - q.F * (1 - p)

    def admit(self, evidence: Mapping[str, tuple[str, float | Fraction]]) -> tuple[str, ...]:
        ranked = []
        for cid, (tier, p) in evidence.items():
            if self.eligible(tier, p) and (gain := self.gain(p)) >= 0:
                ranked.append((-gain, cid))
        return tuple(cid for _, cid in sorted(ranked)[: self.cardinality.k])

    def margin(self, expected_loss):
        eps = self.query.epsilon_ref
        if eps is None or expected_loss is None:
            return None
        if not isfinite(expected_loss) or expected_loss < 0:
            raise ValueError("expected reference loss must be finite and nonnegative")
        return eps - expected_loss

    def covered(
        self, domain: Iterable[str], direct: Mapping[str, str], closed: Iterable[str]
    ) -> bool:
        if not self.full:
            return True
        covered = {c for c, t in direct.items() if self.can_finish_block("S0", t)}
        if self.may_close:
            covered.update(closed)
        return covered.issuperset(domain)

    def may_finish(
        self, domain, direct, closed=(), *, pending=False, failed=False, expected_loss=None
    ) -> bool:
        """Quality is assessed on the promised policy, not on hidden realized labels."""
        if pending or failed or not self.covered(domain, direct, closed):
            return False
        margin = self.margin(expected_loss)
        return self.query.epsilon_ref is None or (margin is not None and margin >= 0)

    def score(self, gain, cost):
        """Higher is better. Call only on admissible programs at fixed Q and environment."""
        return -cost if self.minimize else gain

    def require_additive(self) -> None:
        if self.cardinality.k is not None:
            raise UnsupportedContract("shared slots need joint valuation, use the finite solver")
        if self.minimize and not self.full:
            raise UnsupportedContract("partial minimum-cost plans need explicit skip losses")
        if not self.minimize and (self.full or self.query.has_floor):
            raise UnsupportedContract("the additive budget solver needs unrestricted partial scan")


def compile_contract(contract: Contract) -> Problem:
    q = contract.query
    if contract.coverage not in ("best_effort", "logical_full", "direct_full", "reference_full"):
        raise ValueError("unknown coverage")
    if contract.evidence not in ("any_direct", "reference_only"):
        raise ValueError("unknown evidence rule")
    if contract.objective not in ("min_cost_under_quality", "max_utility_under_budget"):
        raise ValueError("unknown objective")
    if contract.risk not in ("expected", "protected"):
        raise ValueError("unknown risk rule")
    if q.utility_floor is not None:
        raise UnsupportedContract("absolute quality needs a positive-count model")
    if contract.objective == "min_cost_under_quality" and q.epsilon_ref is None:
        raise ValueError("min_cost_under_quality needs epsilon_ref")
    ref = q.reference
    if not (ref.protocol and ref.tier and 0 <= ref.threshold <= 1 and ref.tie_rule in ("ge", "gt")):
        raise ValueError("invalid reference protocol")
    card = contract.cardinality or (
        Cardinality() if q.limit is None else Cardinality("at_most", q.limit)
    )
    if card.kind in ("exact", "at_least"):
        raise UnsupportedContract("minimum result counts need a supply guarantee")
    if q.limit is None and card.k is not None:
        q = replace(q, limit=card.k)
        contract = replace(contract, query=q)
    if card.k != q.limit:
        raise ValueError("conflicting LIMIT and cardinality")
    b = q.budgets
    if b.part or b.audit or b.tune or b.release_unused_tune or b.unit("exec") != "gpu_s":
        raise UnsupportedContract("this solver supports only a fixed B_exec in gpu_s")
    cap = min([b.exec] + [pool.cap for pool in b.pools if "exec" in pool.accounts])
    if not isfinite(cap):
        raise ValueError("set a finite execution cap")
    return Problem(contract, card, cap)
