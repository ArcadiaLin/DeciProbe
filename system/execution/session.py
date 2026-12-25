"""One cold execution, one ledger and one shared result set.

Only the host owns a Backend. Policies get price and paid-evidence operations,
never the backend itself or a projected vector of undispatched outcomes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from system.contract.compiler import Problem
from system.dm.gates import existence, witness_gate
from system.physical.menu import Backend, Mapping, Menu, admission, ns


class Wave(NamedTuple):
    kind: str
    tier: int
    purpose: str
    ids: tuple[int, ...]
    fee: int
    hold: int


@dataclass(frozen=True)
class Frozen:
    result: tuple[int, ...]
    stop: str
    spent: int
    tune: int
    judged: int
    closed: int
    forecast: float | None
    waves: tuple[Wave, ...]
    events: tuple[dict, ...]


def _indices(ids, n):
    arr = np.asarray(ids)
    if (
        arr.dtype.kind not in "iu"
        or arr.ndim != 1
        or not 1 <= len(arr) <= 64
        or (arr < 0).any()
        or (arr >= n).any()
        or len(set(arr.tolist())) != len(arr)
    ):
        raise ValueError("invalid wave indexes")
    return arr


def cover_bound(prices: np.ndarray, ids: np.ndarray):
    """Every subset can be checked in one wave. Bound all subset sizes."""
    n = len(ids)
    if not 1 <= n <= 64:
        raise ValueError("bad verification width")
    # For each w, the w most expensive of the n possible members.
    subset = prices[ids, :n]
    dtype = object if int(subset.max()) * n > np.iinfo(np.int64).max else np.int64
    top = np.sort(subset, axis=0)[::-1].cumsum(axis=0, dtype=dtype)
    return int(top.diagonal().max())


class Session:
    def __init__(self, problem: Problem, menu: Menu, mapping: Mapping, seed: int, backend: Backend):
        mapping.validate(problem, menu)
        if seed not in menu.ranks:
            raise ValueError("unregistered tie order")
        self.problem = problem
        self.menu = menu
        self.seed = seed
        self.mapping = mapping
        self.__read = backend
        self.cap = ns(problem.cap)
        self.tune_limit = ns(problem.query.budgets.tune)
        self.waves: list[Wave] = []
        self.events: list[dict] = []
        self.tiers = np.full(menu.n, -1, dtype=np.int16)
        self.scores = np.zeros(menu.n)
        self.raw = np.full(menu.n, np.nan)
        self.closed = np.zeros(menu.n, bool)
        self.spent = self.tune = 0
        self._finished = self._failed = False
        self._pending = None

    @property
    def available(self):
        return self.cap - self.spent

    @property
    def tune_available(self):
        return min(self.available, self.tune_limit - self.tune)

    @property
    def fresh(self):
        return (self.tiers < 0) & ~self.closed

    def admitted(self):
        return admission(self.problem, self.menu, self.tiers, self.scores)

    def bill(self, tier, ids, kind="S0"):
        if tier not in self.menu.costs:
            raise ValueError("disabled tier")
        if kind == "S0":
            prices = self.menu.costs[tier]
        elif self.menu.groups and (tier, kind) in self.menu.groups.costs:
            prices = self.menu.groups.costs[tier, kind]
        else:
            raise ValueError("unavailable primitive")
        return sum(map(int, prices[ids, len(ids) - 1]))

    def _buy(self, kind, tier, purpose, ids, hold):
        if self._finished or self._failed:
            raise ValueError("closed session")
        fee = self.bill(tier, ids, kind)
        if type(hold) is not int or hold < 0 or fee + hold > self.available:
            raise ValueError("unfunded wave or continuation")
        if purpose == "anchor":
            if fee > self.tune_available:
                raise ValueError("insufficient tune budget")
            self.tune += fee
        self.spent += fee
        self.waves.append(Wave(kind, int(tier), purpose, tuple(ids.tolist()), fee, hold))
        # A failing backend still consumes its simulated charge.
        self._failed = True
        values = self.__read(tier, kind, ids)
        if len(values) != len(ids):
            raise ValueError("incomplete replay")
        return values

    def dispatch(self, tier, ids, purpose="scan", *, hold=0):
        if tier not in self.menu.costs:
            raise ValueError("disabled tier")
        ids = _indices(ids, self.menu.n)
        old = self.tiers[ids]
        if self.closed[ids].any():
            raise ValueError("closed rows cannot be reopened in this protocol")
        if purpose == "verify":
            if self._pending != (tier, tuple(ids.tolist())) or (old >= 0).any():
                raise ValueError("wrong same-tier verification")
        elif self._pending is not None:
            raise ValueError("verification must be settled first")
        elif purpose in ("upgrade", "anchor"):
            if (old < 0).any() or (old >= tier).any() or (old == self.mapping.ref).any():
                raise ValueError("not a forward upgrade")
            if purpose == "anchor" and tier != self.mapping.ref:
                raise ValueError("tune is only for paired reference anchors")
        elif purpose not in ("scan", "probe") or (old >= 0).any():
            raise ValueError("not a fresh candidate")
        if not self.problem.can_finish_block("S0", self.menu.tier_names[tier]):
            raise ValueError("insufficient coverage tier")
        raw = self._buy("S0", tier, purpose, ids, hold)
        mapped = self.mapping.apply(tier, raw)
        self.tiers[ids] = tier
        self.raw[ids] = raw
        self.scores[ids] = mapped
        self._pending = None
        self._failed = False
        return raw

    def check_groups(self, kind, tier, ids, *, hold=0):
        groups = self.menu.groups
        if (
            not self.problem.may_close
            or groups is None
            or kind not in ("S1", "S2")
            or (tier, kind) not in groups.costs
            or self._pending is not None
        ):
            raise ValueError("unavailable reduction")
        ids = _indices(ids, len(groups.members))
        members = [groups.members[g] for g in ids]
        all_ids = _indices([c for group in members for c in group], self.menu.n)
        if (self.tiers[all_ids] >= 0).any() or self.closed[all_ids].any():
            raise ValueError("only fresh disjoint groups are offered")
        escrow = cover_bound(self.menu.costs[tier], all_ids)
        values = self._buy(kind, tier, "reduce", ids, hold + escrow)
        checks = []
        for group, value in zip(members, values, strict=True):
            fresh = tuple(range(len(group)))
            if kind == "S1":
                if value is not None and not 0 <= value <= 1:
                    raise ValueError("invalid existence receipt")
                gate = existence(value, fresh, 0.5)
            else:
                if value is not None:
                    value = tuple(value)
                    if len(value) != len(group) + 2 or not all(0 <= p <= 1 for p in value):
                        raise ValueError("invalid choice receipt")
                gate = witness_gate(value, fresh, 0.90, 0.95)
            checks.extend(group[j] for j in gate.verify)
        self.closed[all_ids] = True
        self._failed = False
        if checks:
            self.closed[checks] = False
            self._pending = (tier, tuple(checks))
            self.dispatch(tier, checks, "verify", hold=hold)
        return np.asarray(checks, dtype=int)

    def recalibrate(self, mapping: Mapping):
        """A query-local mapping based on settled history. No new evidence."""
        mapping.validate(self.problem, self.menu)
        if self._finished or self._failed or self._pending is not None:
            raise ValueError("mapping update outside a settlement")
        self.mapping = mapping
        for t in self.menu.tiers:
            where = self.tiers == t
            if where.any() and t != mapping.ref:
                self.scores[where] = mapping.apply(t, self.raw[where])
        self.log(
            "mapping",
            coefficients={
                str(t): list(v) for t, v in mapping.coefficients.items() if t in self.menu.tiers
            },
        )

    def log(self, kind, **details):
        if self._finished:
            raise ValueError("closed session")
        self.events.append({"kind": kind, "after": len(self.waves), **details})

    def finish(self, stop, forecast=None, *, calibration=False):
        """Calibration can measure an unqualified policy without declaring it feasible."""
        if self._finished or self._failed or self._pending is not None or self.available < 0:
            raise ValueError("unfinished, failed, or duplicate freeze")
        if self.problem.full and (
            self.fresh.any() or (not self.problem.may_close and self.closed.any())
        ):
            raise ValueError("missing mandatory coverage")
        if self.problem.query.has_floor and not calibration:
            margin = self.problem.margin(forecast)
            if margin is None or margin < 0:
                raise ValueError("missing ex ante qualification")
        result = tuple(self.admitted().tolist())
        self._finished = True
        return Frozen(
            result,
            stop,
            self.spent,
            self.tune,
            int(np.sum(self.tiers >= 0)),
            int(self.closed.sum()),
            forecast,
            tuple(self.waves),
            tuple(self.events),
        )
