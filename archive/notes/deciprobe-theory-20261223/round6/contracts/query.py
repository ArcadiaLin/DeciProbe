"""The query defines success. Resource promises and search controls are separate inputs."""

from dataclasses import dataclass, field
from math import isfinite

from system.v2.contract import QueryContract


def count(n, name):
    if type(n) is not int or n < 0:
        raise ValueError(f"{name} needs a nonnegative integer")


@dataclass(frozen=True)
class Requirements:
    query: QueryContract
    coverage: str = "best"  # logical / direct / reference default to the entire domain
    minimum: int | None = None  # absolute count
    eligibility: str = "direct"  # or reference
    goal: str = "utility"  # or cost after meeting all explicit requirements
    audit_n: int = 0
    audit_seed: int | None = None
    audit_delta: float | None = None
    require_audit: bool = False

    def __post_init__(self):
        q = self.query
        if q.limit is not None:
            count(q.limit, "limit")
        if (
            any(
                type(x) is bool
                for x in (
                    q.r_tp,
                    q.l_fp,
                    q.l_fn,
                    q.utility_floor,
                    q.epsilon_ref,
                    q.reference.threshold,
                    *(getattr(q.budgets, a) for a in ("part", "exec", "tune", "audit")),
                    *(p.cap for p in q.budgets.pools),
                )
            )
            or type(q.budgets.release_unused_tune) is not bool
        ):
            raise ValueError("invalid contract scalar")
        if not isfinite(q.A + q.F):
            raise ValueError("utility overflow")
        if self.coverage not in {"best", "logical", "direct", "reference"}:
            raise ValueError("coverage")
        if self.minimum is not None:
            count(self.minimum, "minimum")
            if self.coverage == "best":
                raise ValueError("specify which evidence counts toward the minimum")
        if self.eligibility not in {"direct", "reference"}:
            raise ValueError("eligibility")
        if self.goal not in {"utility", "cost"}:
            raise ValueError("goal")
        if q.reference.tie_rule not in ("ge", "gt") or not 0 <= q.reference.threshold <= 1:
            raise ValueError("reference rule")
        if not q.reference.protocol:
            raise ValueError("need a frozen reference protocol")
        count(self.audit_n, "audit_n")
        if type(self.require_audit) is not bool or (self.require_audit and not self.audit_n):
            raise ValueError("mandatory issuance needs a positive audit sample size")
        if self.audit_n:
            count(self.audit_seed, "independent audit seed")
            if self.audit_delta is None or not 0 < self.audit_delta < 1:
                raise ValueError("supply audit risk explicitly")
        elif self.audit_delta is not None or self.audit_seed is not None:
            raise ValueError("unused audit settings")

    def need(self, n):
        if self.coverage == "best":
            return 0
        return n if self.minimum is None else self.minimum


@dataclass(frozen=True)
class Controls:
    """All optional optimization shares one planning allowance."""

    widths: tuple[int, ...] = (1, 4, 8, 16, 32, 64)
    tiers: tuple[str, ...] = ()  # empty means all catalog tiers
    groups: tuple[str, ...] = ("S1", "S2")
    upgrades: bool = True
    access: str = "single"  # single / bm25 / keyword_overlap / paid / auto
    probe: int = 0  # uniform prefix charged to exec
    probe_tier: str | None = None
    route_tiers: tuple[str, ...] = ()  # optional menu after the pilot
    reactions: tuple[tuple[tuple[int, ...], tuple[str, ...]], ...] = ()
    seed: int = 20261211
    prior_weight: float | None = None  # None uses catalog sample size
    local_map: bool = False
    reuse_min_pairs: int = 4
    anchors: int = 0
    max_quotes: int | None = None
    cpu_ms: int | None = None
    price: float | None = None  # exogenous utility per GPU second, optional
    detail: bool = False
    gate_weight: float | None = None  # reference group pseudo-count, opt-in
    ranked: bool = True
    rank_work: int | None = 100_000
    terminal: bool = True  # remove the endogenous price on a provably last wave
    completion_only: bool = False  # Execute an explicit witness, no estimator consulted

    def __post_init__(self):
        if (
            not self.widths
            or tuple(sorted(set(self.widths))) != self.widths
            or 1 not in self.widths
        ):
            raise ValueError("supply ascending unique widths including singleton")
        for w in self.widths:
            count(w, "width")
            if not 1 <= w <= 64:
                raise ValueError("unsupported wave width")
        if any(
            type(getattr(self, key)) is not bool
            for key in ("ranked", "terminal", "detail", "local_map", "upgrades", "completion_only")
        ):
            raise ValueError("invalid control switch")
        if self.probe_tier is not None and (
            type(self.probe_tier) is not str or not self.probe_tier
        ):
            raise ValueError("invalid probe tier")
        if type(self.reactions) is not tuple or any(
            type(entry) is not tuple or len(entry) != 2 for entry in self.reactions
        ):
            raise ValueError("need an immutable reaction table")
        if self.reactions and (not self.probe or len(dict(self.reactions)) != len(self.reactions)):
            raise ValueError("a conditioning signal needs a unique paid pilot")
        for signal, _ in self.reactions:
            if type(signal) is not tuple or any(
                type(x) is not int or x not in (-1, 0, 1) for x in signal
            ):
                raise ValueError("invalid paid signal")
        for seq in (
            self.tiers,
            self.groups,
            self.route_tiers,
            *(tiers for _, tiers in self.reactions),
        ):
            if (
                type(seq) is not tuple
                or any(type(t) is not str or not t for t in seq)
                or len(set(seq)) != len(seq)
            ):
                raise ValueError("expected distinct menu entries")
        if not set(self.groups) <= {"S1", "S2"}:
            raise ValueError("unknown group family")
        if self.access not in {"single", "bm25", "keyword_overlap", "paid", "auto"}:
            raise ValueError("unknown access path")
        for name in ("probe", "seed", "anchors", "reuse_min_pairs"):
            count(getattr(self, name), name)
        if not self.reuse_min_pairs:
            raise ValueError("positive reuse threshold required")
        if self.completion_only and (
            self.anchors or self.local_map or self.probe or self.access != "single"
        ):
            raise ValueError("no exploration on a completion-only route")
        if self.anchors and not self.local_map:
            raise ValueError("anchors require local MAP")
        if self.gate_weight is not None and (
            type(self.gate_weight) not in (int, float)
            or not isfinite(self.gate_weight)
            or self.gate_weight <= 0
        ):
            raise ValueError("gate_weight must be a positive finite pseudo-count")
        for name in ("cpu_ms", "max_quotes", "rank_work"):
            x = getattr(self, name)
            if x is not None:
                count(x, name)
        for name in ("prior_weight", "price"):
            x = getattr(self, name)
            if x is not None and (type(x) not in (int, float) or not isfinite(x) or x < 0):
                raise ValueError(name)


@dataclass(frozen=True)
class Guarantees:
    """External promises for the modeled execution. No live tariff inferred."""

    success: tuple[str, ...] = ()  # tiers with S0 success guarantees
    max_charge_ratio: float = 1.0
    scope: str = "tariff-replay"

    def __post_init__(self):
        if (
            type(self.success) is not tuple
            or any(type(t) is not str or not t for t in self.success)
            or len(set(self.success)) != len(self.success)
        ):
            raise ValueError("declare distinct guaranteed tiers")
        if (
            type(self.scope) is not str
            or not self.scope
            or type(self.max_charge_ratio) not in (float, int)
            or not isfinite(self.max_charge_ratio)
            or self.max_charge_ratio < 1
        ):
            raise ValueError("invalid price guarantee")
        if self.scope == "tariff-replay" and self.max_charge_ratio != 1:
            raise ValueError("name the alternative settlement model")


@dataclass(frozen=True)
class Job:
    contract: Requirements
    controls: Controls = field(default_factory=Controls)
    guarantees: Guarantees = field(default_factory=Guarantees)

    @property
    def q(self):
        return self.contract.query
