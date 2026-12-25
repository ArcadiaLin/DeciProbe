"""Conditional blocks on a public, disjoint S0/S1/S2 inventory.

The optimization identity distinguishes continuations of the same first call.
Only original ActionSpecs (with their original keys) may reach the execution host.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from math import fsum, inf, isfinite, nextafter
from typing import NamedTuple

from system.contract.compiler import Problem
from system.dm.records import ActionSpec

from .allocation import Offer, blocks
from .quality import Plan, _dual, _round
from .waves import Prices


@dataclass(frozen=True, slots=True)
class Band:
    name: str
    low: float
    high: float

    def __post_init__(self):
        if not self.name or not 0 <= self.low <= self.high <= nextafter(1.0, inf):
            raise ValueError("invalid half-open review interval")

    def accepts(self, p: float):
        if not 0 <= p <= 1:
            raise ValueError("invalid paid score")
        return self.low <= p < self.high


def benefit(problem: Problem, p: float) -> float:
    """Modelled gain from perfect reference review of a paid non-reference S0."""
    if not 0 <= p <= 1:
        raise ValueError("invalid paid score")
    if problem.contract.evidence == "reference_only":
        return problem.query.A * p
    return min(problem.query.A * p, problem.query.F * (1 - p))


def risk_band(problem: Problem, fraction: float) -> Band:
    """Trigger at a specified fraction of the peak possible review gain."""
    if not 0 < fraction <= 1:
        raise ValueError("invalid review fraction")
    name = f"risk{fraction:g}"
    if problem.contract.evidence == "reference_only":
        return Band(name, fraction, nextafter(1.0, inf))
    if not problem.query.F:
        return Band(name, 0, 0)
    tau = problem.threshold
    lo = tau * fraction
    hi = max(lo, 1 - (1 - tau) * fraction)
    return Band(name, lo, nextafter(hi, inf))


class OptionId(NamedTuple):
    """Public interface used by the original disjoint block algebra only."""

    key: tuple[str, str]
    kind: str
    tier: str
    members: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Choice:
    first: Offer
    band: Band | None = None
    high: tuple[ActionSpec, ...] = ()
    trigger: tuple[float, ...] = ()  # joint P(verified at low tier AND selected)
    upgrade_cost: float = 0.0

    def __post_init__(self):
        a = self.first.action
        if self.first.loss is None or not isfinite(self.upgrade_cost) or self.upgrade_cost < 0:
            raise ValueError("missing paired loss or invalid upgrade price")
        if self.band is None:
            if self.high or self.trigger or self.upgrade_cost:
                raise ValueError("unexpected continuation")
            return
        if not len(self.high) == len(self.trigger) == len(a.members):
            raise ValueError("need one conditional route per member")
        for i, (c, hi, p) in enumerate(zip(a.members, self.high, self.trigger, strict=True)):
            verify = self.first.verify[i][1] if self.first.verify else 1
            if hi.kind != "S0" or hi.tier == a.tier or hi.members != (c,) or not 0 <= p <= verify:
                raise ValueError("upgrade requires a matching paid low-tier judgment")

    @property
    def action(self):
        a = self.first.action
        return OptionId((a.key, self.band.name if self.band else ""), a.kind, a.tier, a.members)

    @property
    def cost(self):
        return self.first.cost + self.upgrade_cost

    @property
    def gain(self):
        return self.first.gain

    @property
    def loss(self):
        return self.first.loss

    def legal(self, problem: Problem):
        a = self.first.action
        return problem.can_finish_block(a.kind, a.tier) and all(
            v.tier == problem.query.reference.tier for v in self.high
        )


def exact_sum(values):
    return sum(map(Fraction, values), Fraction())


def upper_float(value: Fraction) -> float:
    x = float(value)
    return nextafter(x, inf) if Fraction(x) < value else x


def head_prices(choices: Iterable[Choice], prices: Prices):
    for item in choices:
        yield prices.upper(item.first.action)
        for check, _ in item.first.verify:
            yield prices.upper(check)


@dataclass(frozen=True)
class QualityPoint:
    """Uncapped additive program and a zero-reservation-price certificate.

    Keep the rounded recommendation even when unfunded, so a different,
    explicitly capped *program* can be priced and assessed separately.
    """

    roster: tuple[Choice, ...]
    min_loss: float
    bound: float | None
    price: float
    estimate: float
    loss: float
    guard: float
    hold: float
    loss_impossible: bool
    loss_fits: bool

    def status(self, cap: float) -> str:
        if not isfinite(cap) or cap < 0:
            raise ValueError("finite nonnegative cap required")
        if self.loss_impossible:
            return "loss_infeasible_in_menu"
        if self.bound is not None and self.bound > cap:
            return "budget_infeasible_in_menu"
        if self.loss_fits and self.hold <= cap:
            return "estimated_feasible"
        return "reserve_unresolved"


class Frontier:
    """Compile the mandatory alternatives once for any number of budget cuts.

    Reuse the Slice 1 lower hull and exact rational dual. No capped route
    enters the separable proof. Here the reservation price is explicitly zero.
    """

    def __init__(self, problem: Problem, domain, choices: Iterable[Choice], prices: Prices):
        problem.require_additive()
        if not problem.minimize:
            raise ValueError("mandatory cost frontier needs a full quality problem")
        self.epsilon = Fraction(problem.query.epsilon_ref)
        self.prices = prices
        direct, partition = blocks(x for x in choices if x.legal(problem))
        ids = tuple(domain)
        if not ids or len(set(ids)) != len(ids) or set(direct) != set(ids):
            raise ValueError("need direct options for exactly the candidate domain")

        def option(x):
            hold = prices.hold(x.first) + fsum(prices.upper(h) for h in x.high)
            if not isfinite(hold) or hold < x.cost:
                raise ValueError("reservation below the quoted fee")
            return Plan((x,), x.cost, x.loss, hold)

        self.menu = [
            ([[option(x) for x in direct[c]] for c in ids], [option(x) for x in groups])
            for ids, groups in partition
        ]
        self.min_loss = sum(
            min(
                exact_sum(min(a.loss for a in s) for s in singles),
                min((Fraction(a.loss) for a in groups), default=inf),
            )
            for singles, groups in self.menu
        )

    def quote(self, guard: float = 0.0) -> QualityPoint:
        if not isfinite(guard) or guard < 0:
            raise ValueError("nonnegative calibration loss allowance required")
        eps = self.epsilon - Fraction(guard)
        if self.min_loss > eps:
            return QualityPoint((), float(self.min_loss), None, 0, 0, 0, guard, 0, True, False)
        plan, price = _round(self.menu, float(eps), 0)
        bound = _dual(self.menu, eps, 0, price, 0)
        loss = exact_sum(x.loss for x in plan.offers)
        hold = exact_sum(head_prices(plan.offers, self.prices))
        hold += exact_sum(self.prices.upper(h) for x in plan.offers for h in x.high)
        return QualityPoint(
            plan.offers,
            float(self.min_loss),
            bound,
            price,
            plan.cost,
            upper_float(loss),
            guard,
            upper_float(hold),
            False,
            loss <= eps,
        )


@dataclass(frozen=True)
class Funding:
    head: float
    high: float
    total: float
    limit: int
    candidates: int


def reserve_reviews(
    cap: float,
    first_charges: Iterable[float],
    refs: Iterable[ActionSpec],
    prices: Prices,
    *,
    maximum: int | None = None,
) -> Funding | None:
    """Largest affordable cap on an arbitrary review subset, in exact binary quotes."""
    if (
        not isfinite(cap)
        or cap < 0
        or (maximum is not None and (type(maximum) is not int or maximum < 0))
    ):
        raise ValueError("invalid review budget")
    fees = tuple(first_charges)
    if any(not isfinite(x) or x < 0 for x in fees):
        raise ValueError("invalid first-stage reservation")
    head = exact_sum(fees)
    if head > cap:
        return None
    candidates = tuple(refs)
    if any(a.kind != "S0" or len(a.members) != 1 for a in candidates) or len(
        {a.members for a in candidates}
    ) != len(candidates):
        raise ValueError("require distinct reference candidates")
    amounts = sorted((prices.upper(a) for a in candidates), reverse=True)
    used, total = 0, Fraction()
    for fee in amounts[:maximum]:
        more = total + Fraction(fee)
        if head + more > cap:
            break
        used += 1
        total = more
    return Funding(
        upper_float(head), upper_float(total), upper_float(head + total), used, len(amounts)
    )


def rank_reviews(
    problem: Problem, eligible: Mapping[str, tuple[ActionSpec, float]], *, by_distance=False
):
    """Input contains only verified, already paid low-tier decisions inside their bands."""

    def priority(cid):
        a, p = eligible[cid]
        if a.tier != problem.query.reference.tier or a.kind != "S0" or a.members != (cid,):
            raise ValueError("invalid reference review")
        score = abs(p - problem.threshold) if by_distance else -benefit(problem, p)
        return score, cid

    return tuple(eligible[c][0] for c in sorted(eligible, key=priority))


def review_triggers(
    item: Choice,
    paid: Callable[[str, str], float | None],
) -> dict[str, tuple[ActionSpec, float]]:
    """Never inspect a score for an unverified/closed member."""
    if not item.band:
        return {}
    selected = {}
    a = item.first.action
    for c, h in zip(a.members, item.high, strict=True):
        p = paid(c, a.tier)
        if p is not None and item.band.accepts(p):
            selected[c] = h, p
    return selected
