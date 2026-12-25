"""Fixed-domain query contract, payoffs and resource accounts.

The contract fixes the predicate scope (filter / two-table join), the candidate domain, the
utility weights (R_TP, L_FP, L_FN), the LIMIT K regime, the four-account resource budget and
optional utility floors. Nothing in this module reads data or labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import inf, isfinite
from typing import Literal

Account = Literal["part", "exec", "tune", "audit"]
ACCOUNTS: tuple[str, ...] = ("part", "exec", "tune", "audit")
DEFAULT_TUNE_SHARE = 0.05  # development setting for a single local total


@dataclass(frozen=True)
class Pool:
    """Shared same-unit cap over a subset of accounts (系统描述 §1.2 同单位共享)."""

    name: str
    accounts: tuple[str, ...]
    cap: float

    def __post_init__(self):
        if not self.accounts or not set(self.accounts) <= set(ACCOUNTS):
            raise ValueError(f"invalid pool accounts {self.accounts}")
        if not self.cap >= 0:
            raise ValueError("pool cap must be non-negative")


@dataclass(frozen=True)
class Budgets:
    """Four independent accounts B_part, B_exec, B_tune, B_audit with explicit units.

    ``units`` maps each account to a unit label. Accounts with different units are never summed.
    Explicit caps are independent. Only from_total reserves a releasable share for
    additional calibration requests. The original contract stays frozen on release.
    """

    part: float = 0.0
    exec: float = inf
    tune: float = 0.0
    audit: float = 0.0
    units: tuple[tuple[str, str], ...] = (
        ("part", "gpu_s"),
        ("exec", "gpu_s"),
        ("tune", "gpu_s"),
        ("audit", "gpu_s"),
    )
    pools: tuple[Pool, ...] = ()
    release_unused_tune: bool = False

    def __post_init__(self):
        for acc in ACCOUNTS:
            v = getattr(self, acc)
            if not (v >= 0):
                raise ValueError(f"budget {acc} must be >= 0")
        u = dict(self.units)
        if set(u) != set(ACCOUNTS):
            raise ValueError("units must name all four accounts")
        for p in self.pools:
            if len({u[a] for a in p.accounts}) != 1:
                raise ValueError(f"pool {p.name} mixes units; convert explicitly before pooling")
        if self.release_unused_tune and not any(
            {"exec", "tune"} <= set(p.accounts) and isfinite(p.cap) for p in self.pools
        ):
            raise ValueError("releasing tune requires a shared finite exec/tune pool")

    def cap(self, account: str) -> float:
        return float(getattr(self, account))

    def unit(self, account: str) -> str:
        return dict(self.units)[account]

    @classmethod
    def from_total(
        cls,
        total: float,
        *,
        tune_share: float = DEFAULT_TUNE_SHARE,
        audit_share: float = 0.0,
        part_share: float = 0.0,
        unit: str = "gpu_s",
    ) -> Budgets:
        """Only a same-unit total is given: pre-declared shares are reserved for tune/audit/part.

        exec receives the remainder; the pool enforces the shared total.
        """
        if not isfinite(total) or total < 0:
            raise ValueError("total must be finite and non-negative")
        shares = tune_share + audit_share + part_share
        if not 0 <= shares <= 1 or min(tune_share, audit_share, part_share) < 0:
            raise ValueError("shares must sum to [0, 1]")
        return cls(
            part=total * part_share,
            exec=total * (1.0 - shares),
            tune=total * tune_share,
            audit=total * audit_share,
            units=tuple((a, unit) for a in ACCOUNTS),
            pools=(Pool("total", ACCOUNTS, total),),
            release_unused_tune=tune_share > 0,
        )


@dataclass(frozen=True)
class ReferenceProtocol:
    """Unified target reference (系统描述 §1.1 统一目标参照).

    Y_i := 1[q_{ref,i} >= threshold] for the fixed-protocol pointwise judgment of ``tier``.
    ``protocol`` identifies template/readout/inference configuration for cache isolation.
    """

    tier: str = "tdec_9b"
    threshold: float = 0.5
    protocol: str = "D2_famB_g5"
    tie_rule: str = "ge"  # q == threshold counts as positive

    def decide(self, q: float) -> int:
        return int(q >= self.threshold) if self.tie_rule == "ge" else int(q > self.threshold)

    @property
    def key(self) -> str:
        return f"{self.tier}|{self.protocol}|thr={self.threshold:.6g}|{self.tie_rule}"


@dataclass(frozen=True)
class QueryContract:
    """Query requirements shared by the compiler and offline evaluation.

    limit: None for exhaustive (K = +inf), else non-negative integer K.
    utility_floor: absolute U_min on E[U(R, Y; K)].
    epsilon_ref: relative tolerance against the reference protocol plan, i.e.
        E[U(R_pi) - U(R_ref)] >= -epsilon_ref. Mutually exclusive with utility_floor.
    """

    op: Literal["filter", "join"] = "filter"
    limit: int | None = None
    r_tp: float = 1.0
    l_fp: float = 1.0
    l_fn: float = 1.0
    budgets: Budgets = field(default_factory=Budgets)
    utility_floor: float | None = None
    epsilon_ref: float | None = None
    reference: ReferenceProtocol = field(default_factory=ReferenceProtocol)
    allow_prior_admission: bool = False
    # Join metadata (declared by the contract, never inferred from data).
    join_left: str = ""
    join_right: str = ""
    self_join: bool = False

    def __post_init__(self):
        if self.op not in ("filter", "join"):
            raise ValueError("op must be filter or join")
        if self.limit is not None and (not isinstance(self.limit, int) or self.limit < 0):
            raise ValueError("LIMIT K must be a non-negative integer or None")
        if not (isfinite(self.r_tp) and self.r_tp > 0):
            raise ValueError("R_TP must be > 0")
        if not (isfinite(self.l_fp) and self.l_fp >= 0 and isfinite(self.l_fn) and self.l_fn >= 0):
            raise ValueError("losses must be finite and >= 0")
        if self.utility_floor is not None and self.epsilon_ref is not None:
            raise ValueError("choose one of utility_floor / epsilon_ref")
        if self.utility_floor is not None and not isfinite(self.utility_floor):
            raise ValueError("invalid utility floor")
        if self.epsilon_ref is not None and not (
            isfinite(self.epsilon_ref) and self.epsilon_ref >= 0
        ):
            raise ValueError("invalid epsilon_ref")
        if self.allow_prior_admission:
            raise ValueError("prior-only admission is not part of the formal version")

    # -- derived constants (系统描述 §1.1) ---------------------------------------------------
    @property
    def A(self) -> float:
        return self.r_tp + self.l_fn

    @property
    def F(self) -> float:
        return self.l_fp

    @property
    def K(self) -> float:
        return inf if self.limit is None else float(self.limit)

    @property
    def has_floor(self) -> bool:
        return self.utility_floor is not None or self.epsilon_ref is not None

    @property
    def mode(self) -> str:
        """budget | utility | dual (系统描述 §1.2 比较口径)."""
        if not self.has_floor:
            return "budget"
        return "dual" if isfinite(self.budgets.exec) else "utility"
