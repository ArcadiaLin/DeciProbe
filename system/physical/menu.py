"""Public menu, contract adapter and eligibility for the unified optimizer.

Tier numbers are increasing positions in a declared model pool. No labels or
unpaid observations belong in Menu. Integer prices use columns 0..63 for
actual widths 1..64. A group index denotes a complete ordered request.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from math import floor, isfinite
from typing import Protocol

import numpy as np
from scipy.special import expit, logit

from system.contract.compiler import Contract, Problem, UnsupportedContract, compile_contract


def ns(seconds: float) -> int:
    if not isfinite(seconds) or seconds < 0:
        raise ValueError("finite nonnegative cap required")
    return floor(Fraction(str(seconds)) * 10**9)


def compile_query(contract: Contract) -> Problem:
    """Support a tune ceiling inside a fixed, fully shared local account.

    No implicit reserve. The original contract and its caps are retained in
    the compiled problem and independently enforced during execution.
    """
    q = contract.query
    b = q.budgets
    if not b.tune:
        return compile_contract(contract)
    if (
        b.unit("tune") != "gpu_s"
        or b.release_unused_tune
        or not isfinite(b.tune)
        or len(b.pools) != 1
        or set(b.pools[0].accounts) != {"exec", "tune"}
        or b.pools[0].cap > b.exec
    ):
        raise UnsupportedContract("need a shared exec/tune pool with an explicit tune ceiling")
    simple = replace(q, budgets=replace(b, tune=0))
    problem = compile_contract(replace(contract, query=simple))
    return replace(
        problem, contract=replace(problem.contract, query=replace(problem.query, budgets=b))
    )


@dataclass(frozen=True)
class Groups:
    members: tuple[tuple[int, ...], ...]
    ids: tuple[int, ...]
    costs: dict[tuple[int, str], np.ndarray]

    def __post_init__(self):
        n = len(self.members)
        if len(self.ids) != n or len(set(self.ids)) != n:
            raise ValueError("missing or duplicate group keys")
        if any(len(m) < 2 or len(m) > 64 or len(set(m)) != len(m) for m in self.members):
            raise ValueError("invalid ordered members")
        for (_, kind), c in self.costs.items():
            if (
                kind not in ("S1", "S2")
                or c.shape != (n, 64)
                or c.dtype != np.int64
                or (c <= 0).any()
            ):
                raise ValueError("invalid group tariff")


@dataclass(frozen=True)
class Menu:
    keys: tuple[str, ...]
    lexical: np.ndarray
    ranks: dict[int, np.ndarray]
    tier_names: tuple[str, ...]
    costs: dict[int, np.ndarray]
    groups: Groups | None = None
    entities: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self):
        n = len(self.keys)
        if (
            not n
            or len(set(self.keys)) != n
            or len(self.lexical) != n
            or not np.isfinite(self.lexical).all()
        ):
            raise ValueError("invalid candidate inventory")
        if (
            not self.costs
            or not set(self.costs) <= set(range(len(self.tier_names)))
            or len(set(self.tier_names)) != len(self.tier_names)
        ):
            raise ValueError("invalid tiers")
        for c in self.costs.values():
            if c.shape != (n, 64) or c.dtype != np.int64 or (c <= 0).any():
                raise ValueError("invalid S0 prices")
            c.flags.writeable = False
        if self.entities and len(self.entities) != n:
            raise ValueError("missing join endpoints")
        if self.groups:
            if any(i < 0 or i >= n for m in self.groups.members for i in m):
                raise ValueError("group outside candidate domain")
            if any(t not in self.costs for t, _ in self.groups.costs):
                raise ValueError("unfundable verification tier")
        for order in self.ranks.values():
            if not np.array_equal(np.sort(order), np.arange(n)):
                raise ValueError("invalid tie order")
            order.flags.writeable = False

    @property
    def n(self):
        return len(self.keys)

    @property
    def tiers(self):
        return tuple(sorted(self.costs))

    def restrict(self, tiers) -> Menu:
        tiers = tuple(tiers)
        if len(set(tiers)) != len(tiers) or not set(tiers) <= set(self.tiers) or not tiers:
            raise ValueError("invalid deployment mask")
        groups = self.groups
        if groups:
            groups = replace(groups, costs={k: c for k, c in groups.costs.items() if k[0] in tiers})
        return replace(self, costs={i: self.costs[i] for i in tiers}, groups=groups)

    @cached_property
    def sorted_keys(self):
        return self.keys == tuple(sorted(self.keys))

    def order(self, seed: int, rule: str) -> np.ndarray:
        ranks = self.ranks[seed]
        if rule == "random":
            return ranks.argsort()
        if rule in ("lexical", "reverse"):
            return np.lexsort((ranks, -self.lexical if rule == "lexical" else self.lexical))
        raise ValueError("unknown queue order")


class Backend(Protocol):
    """Executing a request reveals only those specific row/group readouts."""

    def __call__(self, tier: int, kind: str, indices: np.ndarray) -> np.ndarray | tuple: ...


@dataclass(frozen=True)
class Mapping:
    ref: int
    coefficients: dict[int, tuple[float, float]]
    threshold: float = 0.5
    ge: bool = True

    def apply(self, tier: int, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=float)
        if raw.ndim != 1 or not (np.isfinite(raw) & (raw >= 0) & (raw <= 1)).all():
            raise ValueError("invalid or unresolved response")
        if tier == self.ref:
            return (raw >= self.threshold if self.ge else raw > self.threshold).astype(float)
        a, b = self.coefficients[tier]
        return expit(a * logit(np.clip(raw, 1e-6, 1 - 1e-6)) + b)

    def validate(self, problem: Problem, menu: Menu):
        r = problem.query.reference
        if not 0 <= self.ref < len(menu.tier_names) or (
            menu.tier_names[self.ref],
            self.threshold,
            self.ge,
        ) != (r.tier, r.threshold, r.tie_rule == "ge"):
            raise ValueError("inconsistent reference")
        if not set(menu.tiers) - {self.ref} <= self.coefficients.keys():
            raise ValueError("missing deployment mapping")
        if any(len(ab) != 2 or not np.isfinite(ab).all() for ab in self.coefficients.values()):
            raise ValueError("invalid calibration")


def admission(problem: Problem, menu: Menu, tiers: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """Vector equivalent of Problem.admit, with exact original-key tie order."""
    q = problem.query
    eligible = tiers >= 0
    gain = q.A * prob - q.F * (1 - prob)
    if problem.contract.evidence == "reference_only":
        eligible &= (tiers == menu.tier_names.index(q.reference.tier)) & (prob == 1)
    ids = np.flatnonzero(eligible & (gain >= 0))
    # portable rows are sorted by candidate_id, synthetic menus need not be
    if not len(ids):
        return ids
    if not menu.sorted_keys:
        return np.array(
            sorted(ids, key=lambda i: (-gain[i], menu.keys[i]))[: q.limit], dtype=np.int64
        )
    return ids[np.argsort(-gain[ids], kind="stable")[: q.limit]]
