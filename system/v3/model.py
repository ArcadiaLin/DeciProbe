"""Public input and immutable paid evidence for the finite V3 replay model."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from math import ceil, floor, isclose, isfinite
from typing import Literal

from system.contracts import ActionSpec, Observation
from system.v2.contract import QueryContract
from system.v2.gates import existence, witness_gate

from .contract import Contract, Problem, compile_contract

NS = 10**9


def charge(seconds: float) -> int:
    if not isfinite(seconds) or seconds < 0:
        raise ValueError("a replay price must be finite and nonnegative")
    return ceil(Fraction(str(seconds)) * NS)


@dataclass(frozen=True)
class Task:
    """A fixed, already visible request menu. Only exec can be charged here."""

    query: QueryContract
    domain: tuple[str, ...]
    actions: tuple[ActionSpec, ...]
    coverage: Literal["best_effort", "logical", "direct"] = "best_effort"
    reference_only: bool = False
    risk: Literal["expected", "protected"] = "expected"

    def __post_init__(self):
        q = self.query
        b = q.budgets
        if b.part or b.tune or b.audit or b.release_unused_tune or b.unit("exec") != "gpu_s":
            raise ValueError("this replay only supports a fixed B_exec in gpu_s")
        if not isfinite(b.exec):
            raise ValueError("set a finite B_exec")
        if self.risk not in ("expected", "protected"):
            raise ValueError("unknown risk rule")
        if self.coverage == "best_effort":
            if q.has_floor:
                raise ValueError("best-effort replay maximizes gain without a quality floor")
        elif self.coverage in ("logical", "direct"):
            if not self.reference_only or q.limit is not None or q.epsilon_ref != 0:
                raise ValueError(
                    "coverage demo requires reference eligibility, no LIMIT and ε_ref=0"
                )
        else:
            raise ValueError("unknown coverage")
        ref = q.reference
        if not 0 <= ref.threshold <= 1 or ref.tie_rule not in ("ge", "gt") or not ref.protocol:
            raise ValueError("invalid reference protocol")
        if not self.domain or len(set(self.domain)) != len(self.domain) or not all(self.domain):
            raise ValueError("provide distinct candidate IDs")
        if len({a.key for a in self.actions}) != len(self.actions) or len(
            {a.fingerprint for a in self.actions}
        ) != len(self.actions):
            raise ValueError("duplicate request key or fingerprint")
        points = set()
        for a in self.actions:
            if not (a.key and a.fingerprint and a.tier and 0 < a.tokens < 32768) or a.bucket:
                raise ValueError(
                    "require identified, in-context requests without partition features"
                )
            if not set(a.members) <= set(self.domain) or len(set(a.members)) != len(a.members):
                raise ValueError("invalid members")
            charge(a.cost)
            if a.kind == "S0" and len(a.members) == 1:
                pair = (a.tier, a.members[0])
                if pair in points:
                    raise ValueError("duplicate direct request for the same tier and ID")
                points.add(pair)
            elif a.kind not in ("S1", "S2") or len(a.members) < 2 or a.k != len(a.members):
                raise ValueError("invalid request shape")
        if len({a.tier for a in self.actions} - {ref.tier}) > 1:
            raise ValueError("use at most one non-reference tier with identity calibration")
        if any((a.tier, c) not in points for a in self.actions for c in a.members):
            raise ValueError("missing same-tier direct verification")
        if any((ref.tier, c) not in points for c in self.domain):
            raise ValueError("missing reference request")
        _ = self.problem  # also validate the common query clauses

    @cached_property
    def problem(self) -> Problem:
        return compile_contract(
            Contract(
                self.query,
                coverage={"logical": "logical_full", "direct": "direct_full"}.get(
                    self.coverage, "best_effort"
                ),
                evidence="reference_only" if self.reference_only else "any_direct",
                objective="min_cost_under_quality" if self.full else "max_utility_under_budget",
                risk=self.risk,
            )
        )

    @property
    def cap(self) -> int:
        return floor(Fraction(str(self.problem.cap)) * NS)

    @property
    def full(self) -> bool:
        return self.coverage != "best_effort"

    def action(self, key: str) -> ActionSpec:
        for a in self.actions:
            if a.key == key:
                return a
        raise ValueError(f"unknown request {key!r}")

    def direct(self, cid: str, tier: str | None = None) -> str:
        tier = tier or self.query.reference.tier
        for a in self.actions:
            if a.kind == "S0" and a.tier == tier and a.members == (cid,):
                return a.key
        raise ValueError(f"missing direct request for {tier!r}, {cid!r}")


def readout(a: ActionSpec, o: Observation) -> tuple[float, ...] | None:
    p = o.probabilities
    size = len(a.members) + 2 if a.kind == "S2" else 2
    if o.invalid or o.overflow or o.error or len(p) != size:
        return None
    if not all(0 <= x <= 1 for x in p) or not isclose(sum(p), 1, abs_tol=1e-8):
        return None
    return p


@dataclass(frozen=True)
class Receipt:
    observation: Observation
    reserved_ns: int
    charged_ns: int
    branch: str


@dataclass(frozen=True)
class History:
    receipts: tuple[Receipt, ...] = ()
    pending: tuple[str, ...] = ()
    closed: frozenset[str] = frozenset()
    unfulfilled: tuple[str, ...] = ()
    stop: str = ""

    @property
    def spent(self) -> int:
        return sum(r.charged_ns for r in self.receipts)

    @property
    def used(self) -> tuple[str, ...]:
        return tuple(r.observation.key for r in self.receipts)

    def evidence(self, task: Task) -> dict[str, tuple[str, Fraction]]:
        """First valid direct result per tier, with reference precedence."""
        ref = task.query.reference
        out = {}
        for r in self.receipts:
            o = r.observation
            a = task.action(o.key)
            p = readout(a, o)
            if a.kind != "S0" or p is None:
                continue
            cid = a.members[0]
            if a.tier == ref.tier:
                out[cid] = (a.tier, Fraction(ref.decide(p[1])))
            elif cid not in out:
                out[cid] = (a.tier, Fraction(str(p[1])))
        return out

    def returned(self, task: Task) -> tuple[str, ...]:
        return task.problem.admit(self.evidence(task))


def group_gate(kind, probabilities, fresh, theta_open, theta0, theta1):
    """Use the same pure readout rules for finite settlement and calibration."""
    if kind == "S1":
        q = None if probabilities is None else probabilities[1]
        return existence(q, fresh, theta_open)
    if kind == "S2":
        return witness_gate(probabilities, fresh, theta0, theta1)
    raise ValueError("unsupported group")


def settle(task: Task, h: History, obs: Observation, reserved_ns: int) -> History:
    """Apply one paid response. Invalid group observations require full verification."""
    if h.stop or obs.key in h.used or (h.pending and obs.key != h.pending[0]):
        raise ValueError("frozen, repeated or out-of-order request")
    a = task.action(obs.key)
    p = readout(a, obs)
    fee = charge(a.cost if obs.card_seconds is None else obs.card_seconds)
    failed = h.unfulfilled
    closed = h.closed
    if a.kind == "S0":
        pending = h.pending[1:]
        branch = "direct" if p is not None else "invalid"
        if p is None and (h.pending or task.full):
            failed += (a.key,)
    else:
        fresh = tuple(range(len(a.members)))
        gate = group_gate(a.kind, p, fresh, 0.5, 0.9, 0.95)
        branch = gate.branch if p is not None else "invalid_expand"
        verify = gate.verify if task.problem.may_close else fresh
        pending = tuple(task.direct(a.members[i], a.tier) for i in verify)
        closed = closed.union(a.members[i] for i in fresh if i not in verify)
    receipt = Receipt(obs, reserved_ns, fee, branch)
    stop = "tariff_breach" if fee > charge(a.cost) else ""
    return History(h.receipts + (receipt,), pending, closed, failed, stop)
