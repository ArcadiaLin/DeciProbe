"""Opt-in Gemini Decision / MultiQ boundary. No network or default cloud model.

A grant covers specific immutable layouts and a single purpose. Admission,
accounting and post-freeze audit are separate from reading a raw probability.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
from math import fsum, isclose, isfinite
from typing import Literal

from system.contract.compiler import Problem, UnsupportedContract
from system.physical.tuning import exact, nonnegative

from .calibration import ReferenceProtocol, platt

LOCAL_REFERENCE_TIERS = frozenset(("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"))


@dataclass(frozen=True)
class Resources:
    gpu_s: Fraction = Fraction()
    usd: Fraction = Fraction()

    def __post_init__(self):
        for name in ("gpu_s", "usd"):
            object.__setattr__(self, name, nonnegative(getattr(self, name)))

    def __add__(self, other):
        return Resources(self.gpu_s + other.gpu_s, self.usd + other.usd)

    def within(self, cap):
        return self.gpu_s <= cap.gpu_s and self.usd <= cap.usd


@dataclass(frozen=True)
class Caps:
    hard: Resources
    usd_per_gpu_hour: Fraction | None = None
    total_usd: Fraction | None = None

    def __post_init__(self):
        if self.usd_per_gpu_hour is not None:
            price = nonnegative(self.usd_per_gpu_hour)
            object.__setattr__(self, "usd_per_gpu_hour", price)
        if self.total_usd is not None:
            if self.usd_per_gpu_hour is None:
                raise ValueError("no implicit exchange rate")
            object.__setattr__(self, "total_usd", nonnegative(self.total_usd))

    def dollars(self, cost):
        if self.usd_per_gpu_hour is None:
            raise ValueError("need a declared exchange rate")
        return cost.usd + cost.gpu_s * self.usd_per_gpu_hour / 3600

    def permits(self, cost):
        return cost.within(self.hard) and (
            self.total_usd is None or self.dollars(cost) <= self.total_usd
        )


class MixedLedger:
    """Accounting by initiating purpose, with a query-wide pair of hard caps."""

    def __init__(self, caps: Caps, accounts: dict[str, Resources] | None = None):
        self.caps = caps
        self.accounts = {"exec": caps.hard} if accounts is None else dict(accounts)
        if not self.accounts or not self.accounts.keys() <= {"exec", "tune", "part", "audit"}:
            raise ValueError("invalid accounts")
        self.settled = dict.fromkeys(self.accounts, Resources())
        self.pending: dict[str, tuple[str, Resources]] = {}
        self.paid: dict[str, tuple[str, Resources]] = {}
        self.overrun = False

    def used(self, account=None):
        if account is None:
            return sum((self.used(a) for a in self.accounts), Resources())
        return self.settled[account] + sum(
            (v for a, v in self.pending.values() if a == account), Resources()
        )

    def reserve(self, key: str, maximum: Resources, *, account="exec"):
        if self.overrun or not key or key in self.pending or key in self.paid:
            raise ValueError("closed ledger or reused ticket")
        if (
            account not in self.accounts
            or not (self.used(account) + maximum).within(self.accounts[account])
            or not self.caps.permits(self.used() + maximum)
        ):
            raise ValueError("mixed resource or purpose cap")
        self.pending[key] = (account, maximum)

    def settle(self, key: str, actual: Resources):
        if key not in self.pending:
            raise ValueError("no outstanding reservation")
        account, maximum = self.pending.pop(key)
        self.paid[key] = (account, actual)
        self.settled[account] += actual
        if not actual.within(maximum):
            self.overrun = True
            raise RuntimeError("charge exceeds upper quote, actuals preserved")


@dataclass(frozen=True)
class Slot:
    key: str
    candidate: str
    question: str
    private_tokens: int
    options: tuple[str, str] = ("false", "true")
    positive_index: int = 1
    allow_direct: bool = False

    def __post_init__(self):
        if (
            not all(isinstance(s, str) and s for s in (self.key, self.candidate, self.question))
            or type(self.private_tokens) is not int
            or self.private_tokens < 1
            or type(self.options) is not tuple
            or len(self.options) != 2
            or not all(isinstance(s, str) and s for s in self.options)
            or len(set(self.options)) != 2
            or type(self.positive_index) is not int
            or self.positive_index not in (0, 1)
            or type(self.allow_direct) is not bool
        ):
            raise ValueError("invalid binary question or slot binding")


@dataclass(frozen=True)
class DecisionOrder:
    model: str
    revision: str
    protocol: str
    template: str
    shared_input: str
    shared_tokens: int
    slots: tuple[Slot, ...]
    reuse_scope: str
    threshold: Fraction = Fraction(1, 2)
    tie: Literal["ge", "gt"] = "ge"

    def __post_init__(self):
        if (
            self.model not in ("gemini-decision-1", "gemini-decision-2")
            or not all(
                isinstance(s, str) and s
                for s in (self.revision, self.protocol, self.template, self.reuse_scope)
            )
            or not isinstance(self.shared_input, str)
            or type(self.shared_tokens) is not int
            or self.shared_tokens < 0
            or bool(self.shared_input) != bool(self.shared_tokens)
            or type(self.slots) is not tuple
            or not self.slots
            or not all(isinstance(s, Slot) for s in self.slots)
            or len({s.key for s in self.slots}) != len(self.slots)
            or len({s.candidate for s in self.slots}) != len(self.slots)
            or not 0 <= exact(self.threshold) <= 1
            or self.tie not in ("ge", "gt")
        ):
            raise ValueError("invalid layout, scope or ambiguous slot map")
        object.__setattr__(self, "threshold", exact(self.threshold))

    @property
    def kind(self):
        return "MultiQ" if len(self.slots) > 1 else "Decision"

    @property
    def fingerprint(self):
        layout = [
            "Gemini",
            self.model,
            self.revision,
            self.protocol,
            self.template,
            self.shared_input,
            self.shared_tokens,
            self.reuse_scope,
            str(self.threshold),
            self.tie,
            [
                [
                    s.key,
                    s.candidate,
                    s.question,
                    s.options,
                    s.positive_index,
                    s.private_tokens,
                    s.allow_direct,
                ]
                for s in self.slots
            ],
        ]
        return sha256(
            json.dumps(layout, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()

    @property
    def tokens(self):
        return self.shared_tokens + sum(s.private_tokens for s in self.slots)

    @property
    def separate_tokens(self):
        return self.tokens + (len(self.slots) - 1) * self.shared_tokens


@dataclass(frozen=True)
class Tariff:
    """Supplied input-token tariff. Private counts include question/option framing."""

    usd_per_million: Fraction
    max_questions: int = 1000
    max_tokens: int = 262144

    def __post_init__(self):
        object.__setattr__(self, "usd_per_million", nonnegative(self.usd_per_million))
        if any(type(x) is not int or x < 1 for x in (self.max_questions, self.max_tokens)):
            raise ValueError("invalid order limits")

    def quote(self, order: DecisionOrder):
        if len(order.slots) > self.max_questions or order.tokens > self.max_tokens:
            raise ValueError("order exceeds declared context or question limit")
        return Resources(usd=order.tokens * self.usd_per_million / 1_000_000)


@dataclass(frozen=True)
class Grant:
    scope: Literal["local_only", "hybrid", "calibration", "post_freeze_audit"] = "local_only"
    layouts: frozenset[str] = field(default_factory=frozenset)

    def __post_init__(self):
        object.__setattr__(self, "layouts", frozenset(self.layouts))

    def account(self, order, *, frozen):
        if self.scope == "local_only" or order.fingerprint not in self.layouts:
            raise PermissionError("no authorization for this ordered external layout")
        if frozen != (self.scope == "post_freeze_audit"):
            raise PermissionError("incompatible freeze state")
        if self.scope not in ("hybrid", "calibration", "post_freeze_audit"):
            raise PermissionError("unknown external permission")
        return {"hybrid": "exec", "calibration": "tune", "post_freeze_audit": "audit"}[self.scope]


@dataclass(frozen=True)
class SlotReading:
    key: str
    distribution: tuple[float, ...] = ()
    error: str = ""


@dataclass(frozen=True)
class OrderReceipt:
    fingerprint: str
    usd: Fraction
    readings: tuple[SlotReading, ...] = ()
    failure: str = ""
    elapsed_s: Fraction = Fraction()

    def __post_init__(self):
        object.__setattr__(self, "usd", nonnegative(self.usd))
        object.__setattr__(self, "elapsed_s", nonnegative(self.elapsed_s))


@dataclass(frozen=True)
class Aligned:
    """Caller-supplied independent paired validation for this exact layout only."""

    fingerprint: str
    reference: ReferenceProtocol
    validation_id: str
    coefficients: tuple[float, float]

    def __post_init__(self):
        if (
            not self.fingerprint
            or not self.validation_id
            or not isinstance(self.coefficients, tuple)
            or len(self.coefficients) != 2
            or not all(map(isfinite, self.coefficients))
        ):
            raise ValueError("unvalidated mapping")


@dataclass(frozen=True)
class SlotResult:
    candidate: str
    status: str
    raw: float | None = None
    positive: bool | None = None
    p_reference: float | None = None

    @property
    def eligible(self):
        return self.p_reference is not None


def _recover(order, receipt, problem, mapping):
    by_key, duplicate = {}, set()
    allowed = {s.key for s in order.slots}
    error = receipt.failure
    if receipt.fingerprint != order.fingerprint:
        error = "layout_mismatch"
    readings = receipt.readings
    if not isinstance(readings, tuple):
        error = "malformed_receipt"
        readings = ()
    for r in readings:
        if not isinstance(r, SlotReading) or not isinstance(r.key, str):
            error = "malformed_receipt"
            break
        if r.key not in allowed:
            error = "unexpected_key"
        if r.key in by_key:
            duplicate.add(r.key)
        by_key[r.key] = r
    aligned = (
        mapping is not None
        and mapping.fingerprint == order.fingerprint
        and mapping.reference == problem.query.reference
    )
    for s in order.slots:
        r = by_key.get(s.key)
        if error or r is None or s.key in duplicate or r.error:
            reason = error or (
                "missing" if r is None else ("duplicate" if s.key in duplicate else r.error)
            )
            yield SlotResult(s.candidate, reason)
            continue
        d = r.distribution
        if (
            not isinstance(d, tuple)
            or len(d) != 2
            or not all(type(v) in (int, float, Fraction) and 0 <= v <= 1 for v in d)
            or not isclose(fsum(d), 1, abs_tol=1e-8)
        ):
            yield SlotResult(s.candidate, "invalid")
            continue
        raw = d[s.positive_index]
        positive = raw >= order.threshold if order.tie == "ge" else raw > order.threshold
        if aligned and s.allow_direct and problem.contract.evidence == "any_direct":
            yield SlotResult(
                s.candidate, "aligned_direct", raw, positive, platt(raw, *mapping.coefficients)
            )
        else:
            yield SlotResult(s.candidate, "information_only", raw, positive)


class DecisionSession:
    """Two-phase offline adapter. There is deliberately no transport or API client.

    A failed or informational slot can remain unresolved in best-effort mode.
    A subsequent paid local reference result takes precedence. A query that
    must repair every failure needs an additional continuation reservation.
    """

    def __init__(
        self,
        problem: Problem,
        ledger: MixedLedger,
        tariff: Tariff,
        *,
        domain: frozenset[str],
        grant: Grant = Grant(),
    ):
        if (
            problem.full
            or problem.query.has_floor
            or problem.minimize
            or problem.contract.risk != "expected"
        ):
            raise UnsupportedContract("this extension only supports best-effort expected utility")
        if ledger.caps.hard.gpu_s > problem.cap:
            raise ValueError("mixed ledger exceeds query GPU cap")
        if problem.query.reference.tier not in LOCAL_REFERENCE_TIERS:
            raise UnsupportedContract("mixed execution needs a local reference tier")
        self.domain = frozenset(domain)
        if not self.domain or not all(isinstance(c, str) and c for c in self.domain):
            raise ValueError("require a fixed candidate domain")
        self.problem, self.ledger, self.tariff, self.grant = problem, ledger, tariff, grant
        self.pending = {}
        self.receipts = {}
        self.results = {}
        self.direct = {}
        self.local = {}
        self._local_keys = set()
        self._local_fingerprints = set()
        self.frozen = None

    def reserve(self, order: DecisionOrder, *, mapping: Aligned | None = None) -> str:
        account = self.grant.account(order, frozen=self.frozen is not None)
        if any(s.candidate not in self.domain for s in order.slots):
            raise ValueError("slot outside contracted domain")
        if mapping is not None and account != "exec":
            raise PermissionError("calibration and audit cannot insert result evidence")
        ticket = order.fingerprint
        self.ledger.reserve(ticket, self.tariff.quote(order), account=account)
        self.pending[ticket] = (order, mapping)
        return ticket

    def settle(self, ticket: str, receipt: OrderReceipt):
        if ticket not in self.pending:
            raise ValueError("unknown or already settled order")
        order, mapping = self.pending.pop(ticket)
        self.receipts[ticket] = receipt
        self.ledger.settle(ticket, Resources(usd=receipt.usd))
        result = tuple(_recover(order, receipt, self.problem, mapping))
        self.results[ticket] = result
        for r in result:
            if r.eligible:
                # First valid aligned result. Failures never erase prior evidence.
                self.direct.setdefault(r.candidate, r.p_reference)
        return result

    def reference_wave(self, batch, prices, read):
        """Optional explicit local S0 repair, using the same two-cap ledger."""
        from system.dm.gates import readout

        ref = self.problem.query.reference
        if self.frozen is not None or not batch or len(batch) > 64:
            raise ValueError("closed query or invalid wave")
        ids = set()
        for a in batch:
            if (
                a.kind != "S0"
                or a.tier != ref.tier
                or len(a.members) != 1
                or not a.key
                or not a.fingerprint
                or a.key in self._local_keys
                or a.fingerprint in self._local_fingerprints
                or a.members[0] not in self.domain
                or not 0 < a.tokens < 32768
                or a.bucket
                or a.members[0] in self.local
                or a.members[0] in ids
            ):
                raise ValueError("require fresh local reference direct calls")
            ids.add(a.members[0])
        if len({a.key for a in batch}) != len(batch) or len({a.fingerprint for a in batch}) != len(
            batch
        ):
            raise ValueError("duplicate physical action")
        key = "local/" + sha256(json.dumps([a.fingerprint for a in batch]).encode()).hexdigest()
        fee = Resources(gpu_s=sum(exact(prices(a, len(batch))) for a in batch))
        self.ledger.reserve(key, fee)
        self._local_keys.update(a.key for a in batch)
        self._local_fingerprints.update(a.fingerprint for a in batch)
        try:
            observations = tuple(read(batch))
        finally:
            self.ledger.settle(key, fee)
        if len(observations) != len(batch) or any(
            a.key != o.key or o.card_seconds is not None
            for a, o in zip(batch, observations, strict=True)
        ):
            raise ValueError("replay response identity or charge mismatch")
        self.receipts[key] = observations
        for a, o in zip(batch, observations, strict=True):
            d = readout(a, o)
            if d is not None:
                self.local[a.members[0]] = ref.decide(d[1])

    def freeze(self):
        if self.frozen is not None or self.ledger.overrun or self.ledger.pending:
            raise RuntimeError("closed query, overrun or outstanding obligations")
        evidence = {c: ("external_aligned", p) for c, p in self.direct.items()}
        evidence.update({c: (self.problem.query.reference.tier, y) for c, y in self.local.items()})
        self.frozen = self.problem.admit(evidence)
        return self.frozen


def require_item_audit(
    *, unit: str, uniform_without_replacement: bool, complete_reference: bool, frozen: bool
):
    """Check the sampling design before an item-hypergeometric inversion.

    Sampling entire MultiQ orders clusters the items. Sampling items first
    and then batching them preserves the design only with complete reference
    outcomes for exactly those items.
    """
    if (
        unit != "item"
        or uniform_without_replacement is not True
        or complete_reference is not True
        or frozen is not True
    ):
        raise UnsupportedContract("require frozen item SRSWOR and complete reference labels")
