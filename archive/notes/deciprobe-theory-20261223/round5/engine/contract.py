"""01. Physical contract and visible state. No hidden responses or guessed prior."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction as F
from types import MappingProxyType

from generate import Domain
from physical import (
    LEVELS,
    Bill,
    Evidence,
    Feedback,
    Gate,
    Query,
    Request,
    Wave,
    count,
    exact,
    ordered,
    simplify,
)


class Denied(Exception):
    """A failed sufficient test need not mean infeasibility."""

    def __init__(self, code, detail=""):
        self.code, self.detail = code, detail
        super().__init__(f"{code} {detail}".strip())


def rate(tier, i, score):
    return score


@dataclass(frozen=True)
class Contract:
    """Physical clauses. Expected quality and risk are checked by the selector."""

    domain: Domain
    query: Query
    ref: int
    protocol: str
    threshold: F = F(1, 2)
    tie_positive: bool = True
    tie_ids: tuple[str, ...] = ()
    calibrate: Callable = rate
    mapping_id: str = "identity"
    needs: tuple = field(init=False)

    def __post_init__(self):
        if type(self.domain) is not Domain or type(self.query) is not Query:
            raise TypeError("use a fixed domain and query")
        count(self.ref)
        if not self.protocol or type(self.protocol) is not str or not self.mapping_id:
            raise ValueError("name the reference protocol and score mapping")
        if type(self.tie_positive) is not bool or not 0 <= exact(self.threshold) <= 1:
            raise ValueError("invalid reference rule")
        ids = ordered(self.tie_ids) or tuple(repr(key) for key in self.domain.items)
        if len(set(ids)) != self.n or len(ids) != self.n or any(type(i) is not str for i in ids):
            raise ValueError("need one unique tie ID per item")
        object.__setattr__(self, "tie_ids", ids)
        object.__setattr__(self, "needs", simplify(self.query.coverage, self.n))

    @property
    def n(self):
        return len(self.domain.items)

    @property
    def k(self):
        return self.n if self.query.k is None else min(self.query.k, self.n)

    @property
    def tau(self):
        q = self.query
        return exact(q.fp) / (q.tp + q.fn + q.fp)

    def mapped(self, tier, i, raw):
        if tier == self.ref:
            return F(int(raw > self.threshold or (raw == self.threshold and self.tie_positive)))
        p = exact(self.calibrate(tier, i, raw))
        if not 0 <= p <= 1:
            raise ValueError("mapping outside [0,1]")
        return p


def levels(valid, closed, ref):
    direct = frozenset(i for _, i in valid)
    return (direct.union(closed), direct, frozenset(i for t, i in valid if t == ref))


def deficits(contract, coverage):
    return tuple(
        (c, need)
        for c in contract.needs
        if (need := c.need - len(coverage[LEVELS.index(c.kind)].intersection(c.scope))) > 0
    )


def check_request(c, r):
    if type(r) is not Request or type(r.key) is not str or not r.key:
        raise ValueError("expected a named request")
    if r.kind not in ("view", "S0", "S1", "S2", "S4") or count(r.tier) > c.ref:
        raise ValueError("unknown primitive or tier")
    if not r.ids or len(set(r.ids)) != len(r.ids) or any(count(i) >= c.n for i in r.ids):
        raise ValueError("invalid ordered members")
    if r.kind == "S0" and len(r.ids) != 1:
        raise ValueError("S0 is a single candidate")
    if r.grouped:
        if len(r.ids) < 2 or not r.gates or any(type(g) is not Gate for g in r.gates):
            raise ValueError("group needs two members and a declared gate")
        if c.domain.op != "filter" and all(
            len({c.domain.items[i][side] for i in r.ids}) > 1 for side in (0, 1)
        ):
            raise ValueError("group has no common join side")
    if r.anchor_for is not None and (r.kind != "S0" or r.tier != c.ref):
        raise ValueError("a tuning anchor requires a same-item reference")


def typed_bill(bill):
    return type(bill) is Bill and all(type(x) is int and x >= 0 for x in bill)


@dataclass(frozen=True)
class State:
    """Only 06 appends to the canonical history."""

    log: Evidence = field(default_factory=Evidence)
    history: tuple[tuple[Wave, Feedback], ...] = ()
    probe_spent: int = 0

    @property
    def paid(self):
        return MappingProxyType(dict(self.log.paid))


@dataclass(frozen=True)
class Frame:
    contract: Contract
    state: State
    width: int
    spec: Mapping[str, Request]  # public requests only
    declined: tuple[tuple[str, str], ...]
    good: frozenset[str]  # backend guarantees a valid response
    singles: Mapping[tuple[int, int], str]
    valid: frozenset[tuple[int, int]]
    top: Mapping[int, tuple[int, F]]
    eligible: frozenset[int]
    coverage: tuple
    missing: tuple
    missing_kinds: tuple = ()

    @property
    def log(self):
        return self.state.log

    @property
    def ready(self):
        paid = self.state.paid
        return tuple(
            k
            for k, r in self.spec.items()
            if k not in paid
            and r.ready(paid)
            and not (self.log.released and r.anchor_for is not None)
            and not (r.anchor_for is not None and (r.tier, r.ids[0]) in self.log.owed)
        )

    @property
    def can_stop(self):
        return not self.log.owed and not self.missing

    def admission(self):
        c = self.contract
        ranked = sorted(
            (i for i in self.eligible if self.top[i][1] >= c.tau),
            key=lambda i: (-self.top[i][1], c.tie_ids[i]),
        )
        return tuple(ranked[: c.k])

    def finish(self, answer):
        if self.log.owed:
            raise Denied("UNPAID_OBLIGATION")
        if self.missing:
            raise Denied("INSUFFICIENT_COVERAGE")
        if (
            type(answer) is not tuple
            or len(answer) > self.contract.k
            or any(type(i) is not int for i in answer)
            or len(set(answer)) != len(answer)
            or not self.eligible.issuperset(answer)
        ):
            raise Denied("BAD_RETURN")
        return answer


def describe(contract, state, width, requests, declined, good, missing_kinds=()):
    """Build the public observation used by selectors and policy callbacks."""
    spec, singles = {}, {}
    for r in requests:
        check_request(contract, r)
        if r.key in spec:
            raise ValueError("duplicate key")
        spec[r.key] = r
        if r.kind == "S0":
            slot = r.tier, r.ids[0]
            if slot in singles:
                raise ValueError("one direct key per tier and member")
            singles[slot] = r.key
    for r in spec.values():
        if r.anchor_for is not None:
            low = spec.get(r.anchor_for)
            if low is None or low.kind != "S0" or low.ids != r.ids or low.tier >= r.tier:
                raise ValueError("anchor missing a same-candidate low tier")
    paid, q = state.paid, contract.query
    if not paid.keys() <= spec.keys():
        raise Denied("CHANGED_REGISTRY")
    top, valid, eligible = {}, set(), set()
    for (t, i), k in singles.items():
        if paid.get(k):
            valid.add((t, i))
            if i not in top or t > top[i][0]:
                top[i] = (t, contract.mapped(t, i, paid[k][0]))
    for i, (t, _) in top.items():
        if t >= q.min_tier and paid[singles[t, i]][0] >= q.min_score:
            eligible.add(i)
    coverage = levels(valid, state.log.closed, contract.ref)
    return Frame(
        contract,
        state,
        width,
        MappingProxyType(spec),
        tuple(declined),
        frozenset(k for k in good if k in spec),
        MappingProxyType(singles),
        frozenset(valid),
        MappingProxyType(top),
        frozenset(eligible),
        coverage,
        deficits(contract, coverage),
        tuple(missing_kinds),
    )
