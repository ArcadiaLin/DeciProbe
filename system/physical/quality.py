"""Complete disjoint plans under a paired loss limit. See SLICE1.md for the dual."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import pairwise
from math import fsum, inf, isfinite, nextafter

from system.contract.compiler import Problem

from .allocation import Offer, blocks


@dataclass(frozen=True)
class Plan:
    offers: tuple[Offer, ...]
    cost: float
    loss: float
    reserve: float

    @classmethod
    def combine(cls, parts):
        items = tuple(parts)
        return cls(
            tuple(a for p in items for a in p.offers),
            fsum(p.cost for p in items),
            fsum(p.loss for p in items),
            fsum(p.reserve for p in items),
        )

    def expense(self, nu):
        return self.cost + nu * self.reserve


@dataclass(frozen=True)
class QualityResult:
    plan: Plan | None
    status: str
    lower_bound: float | None
    loss_price: float
    reserve_price: float
    min_loss: float


def _hull(options, nu):
    """Supported choices in increasing expense, strictly decreasing loss. No skip."""
    hull = []
    for p in sorted(options, key=lambda p: (p.expense(nu), p.loss, p.reserve)):
        if hull and hull[-1].loss <= p.loss:
            continue
        while len(hull) > 1:
            a, b = hull[-2:]
            if (b.expense(nu) - a.expense(nu)) * (b.loss - p.loss) < (
                p.expense(nu) - b.expense(nu)
            ) * (a.loss - b.loss):
                break
            hull.pop()
        hull.append(p)
    return hull


def _steps(hulls, nu):
    steps = []
    for i, hull in enumerate(hulls):
        for a, b in pairwise(hull):
            price = (b.expense(nu) - a.expense(nu)) / (a.loss - b.loss)
            steps.append((price, i, b))
    return sorted(steps, key=lambda s: s[0])


def _block(singles, groups, nu):
    if len(singles) == 1:
        return _hull(singles[0], nu)
    # At each price the direct alternative separates over members. Visit
    # supported combinations by merging their switches, then add whole groups.
    hulls = [_hull(s, nu) for s in singles]
    at = [h[0] for h in hulls]
    choices = [*groups, Plan.combine(at)]
    for _, i, p in _steps(hulls, nu):
        at[i] = p
        choices.append(Plan.combine(at))
    return _hull(choices, nu)


def _round(menu, eps, nu):
    hulls = [_block(singles, groups, nu) for singles, groups in menu]
    at = [h[0] for h in hulls]
    loss = fsum(p.loss for p in at)
    price = 0.0
    if loss > eps:
        for price, i, choice in _steps(hulls, nu):
            loss -= at[i].loss - choice.loss
            at[i] = choice
            if loss <= eps:
                loss = fsum(p.loss for p in at)
                if loss <= eps:
                    break
    return Plan.combine(at), price


def _dual(menu, eps, budget, price, nu):
    """Certify the supplied binary64 estimates independently of hull rounding."""
    price, nu = Fraction(price), Fraction(nu)

    def value(p):
        cost = Fraction(p.cost)
        if nu:
            cost += nu * Fraction(p.reserve)
        return cost + price * Fraction(p.loss)

    def minimum(singles, groups):
        direct = sum(min(map(value, s)) for s in singles)
        return min(direct, min(map(value, groups), default=direct))

    exact = sum(minimum(*b) for b in menu) - price * eps - nu * Fraction(budget)
    bound = float(exact)
    return nextafter(bound, -inf) if Fraction(bound) > exact else bound


def minimize_cost(
    problem: Problem,
    domain: Iterable[str],
    offers: Iterable[Offer],
    reserve: Callable[[Offer], float],
    *,
    reserve_prices=(0.0, 1.0, 16.0),
    loss_guard: float = 0.0,
) -> QualityResult:
    """Solve the loss relaxation, round towards quality and check the hard hold.

    Additional nonnegative reserve prices are tried only if needed. Failure to
    recover an integer plan is unresolved, not a certificate against other plans.
    """
    problem.require_additive()
    if not problem.minimize:
        raise ValueError("expected a minimum-cost objective")
    if not isfinite(loss_guard) or loss_guard < 0:
        raise ValueError("invalid additive loss guard")
    exact_eps = Fraction(problem.query.epsilon_ref) - Fraction(loss_guard)
    eps = float(exact_eps)
    direct, partition = blocks(
        a for a in offers if problem.can_finish_block(a.action.kind, a.action.tier)
    )
    ids = tuple(domain)
    if not ids or len(set(ids)) != len(ids) or set(direct) != set(ids):
        raise ValueError("need complete direct alternatives for the exact domain")

    holds = {}

    def option(a):
        hold = reserve(a)
        if a.loss is None or not isfinite(hold) or hold < a.cost:
            raise ValueError("need paired loss and a conservative reservation")
        holds[a.action.key] = hold
        return Plan((a,), a.cost, a.loss, hold)

    menu = [
        ([[option(a) for a in direct[c]] for c in members], [option(a) for a in groups])
        for members, groups in partition
    ]
    # Even at a one-ulp boundary do not claim infeasibility or issue a plan
    # on the strength of a rounded partial sum. Hull search can stay in floats.
    exact_min = sum(
        min(
            sum(Fraction(min(a.loss for a in s)) for s in singles),
            min((Fraction(p.loss) for p in groups), default=inf),
        )
        for singles, groups in menu
    )
    min_loss = float(exact_min)
    if exact_min > exact_eps:
        return QualityResult(None, "loss_infeasible_in_menu", None, 0, 0, min_loss)
    if (
        not reserve_prices
        or reserve_prices[0] != 0
        or any(not isfinite(nu) or nu < 0 for nu in reserve_prices)
    ):
        raise ValueError("start at zero and use nonnegative finite reserve prices")
    best = None
    certificate = (float("-inf"), 0, 0)
    for nu in reserve_prices:
        plan, price = _round(menu, eps, nu)
        bound = _dual(menu, exact_eps, problem.cap, price, nu)
        certificate = max(certificate, (bound, price, nu))
        if (
            plan.loss <= eps
            and plan.reserve <= problem.cap
            and sum(Fraction(o.loss) for o in plan.offers) <= exact_eps
            and sum(Fraction(holds[o.action.key]) for o in plan.offers) <= problem.cap
        ):
            if best is None or plan.cost < best.cost:
                best = plan
            if nu == 0:
                break
    status = "estimated_feasible" if best else "reserve_unresolved"
    return QualityResult(best, status, *certificate, min_loss)
