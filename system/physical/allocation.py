"""Budget allocation over disjoint groups and mutually exclusive model tiers.

The relaxation uses additive *estimates*. Its upper bound concerns that surrogate
only. A separate scheduler checks actual batch prices and verification liabilities.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from math import fsum, isfinite

from system.contract.compiler import Problem
from system.dm.records import ActionSpec


@dataclass(frozen=True)
class Offer:
    action: ActionSpec
    gain: float
    cost: float
    verify: tuple[tuple[ActionSpec, float], ...] = ()
    loss: float | None = None

    def __post_init__(self):
        a = self.action
        if not isfinite(self.gain) or not isfinite(self.cost) or self.cost <= 0:
            raise ValueError("invalid estimate")
        if self.loss is not None and (not isfinite(self.loss) or self.loss < 0):
            raise ValueError("invalid estimated paired loss")
        if not a.members or len(set(a.members)) != len(a.members):
            raise ValueError("invalid member list")
        if a.kind == "S0":
            if len(a.members) != 1 or self.verify:
                raise ValueError("invalid point request")
            return
        if a.kind not in ("S1", "S2") or len(a.members) < 2 or len(self.verify) != len(a.members):
            raise ValueError("groups need a complete verification menu")
        for cid, (direct, probability) in zip(a.members, self.verify, strict=True):
            if (
                direct.kind != "S0"
                or direct.members != (cid,)
                or direct.tier != a.tier
                or not 0 <= probability <= 1
            ):
                raise ValueError("invalid same-tier verification")


@dataclass(frozen=True)
class Point:
    offers: tuple[Offer, ...] = ()
    cost: float = 0
    gain: float = 0

    @classmethod
    def of(cls, offers: Iterable[Offer]) -> Point:
        items = tuple(offers)
        return cls(items, fsum(a.cost for a in items), fsum(a.gain for a in items))


def _hull(points: Iterable[Point]) -> list[Point]:
    """Pareto upper concave envelope in increasing price order, including stop."""
    out = [Point()]
    for p in sorted(points, key=lambda p: (p.cost, -p.gain)):
        if p.gain <= out[-1].gain:
            continue
        while len(out) > 1:
            a, b = out[-2:]
            if (b.gain - a.gain) * (p.cost - b.cost) > (p.gain - b.gain) * (b.cost - a.cost):
                break
            out.pop()
        out.append(p)
    return out


def _segments(hulls: list[list[Point]]):
    segments = []
    for i, hull in enumerate(hulls):
        for j, (a, b) in enumerate(pairwise(hull)):
            segments.append(((b.gain - a.gain) / (b.cost - a.cost), i, j))
    # Stable ties keep the earlier segment of each item first.
    return sorted(segments, key=lambda s: -s[0])


def _block(members, direct, groups) -> list[Point]:
    """For each price λ, a direct solution separates into independent members.

    Merging member slopes visits every supported sum, without enumerating tier
    combinations. A group competes with the entire sum for these same members.
    """
    singles = [_hull(Point.of((a,)) for a in direct[c]) for c in members]
    at = [Point()] * len(members)
    options = [Point.of((a,)) for a in groups]
    for _, i, j in _segments(singles):
        at[i] = singles[i][j + 1]
        options.append(Point.of(a for part in at for a in part.offers))
    return _hull(options)


@dataclass(frozen=True)
class Allocation:
    plan: Point
    relaxed_gain: float
    price: float


def blocks(offers: Iterable[Offer]):
    """Share the same disjoint alternatives across the two objectives."""
    direct, groups = defaultdict(list), defaultdict(list)
    seen = set()
    for a in offers:
        if a.action.key in seen:
            raise ValueError("duplicate request")
        seen.add(a.action.key)
        if a.action.kind == "S0":
            direct[a.action.members[0]].append(a)
        else:
            groups[a.action.members].append(a)
    grouped = set()
    partition = []
    for members, alternatives in groups.items():
        if grouped.intersection(members) or any(c not in direct for c in members):
            raise ValueError("require disjoint original groups with direct alternatives")
        grouped.update(members)
        partition.append((members, alternatives))
    partition.extend(((c,), ()) for c in direct if c not in grouped)
    return direct, partition


def allocate(offers: Iterable[Offer], budget: float) -> Allocation:
    """Round a fractional allocation down and try smaller remaining increments."""
    if not isfinite(budget) or budget < 0:
        raise ValueError("need a finite nonnegative budget")
    direct, partition = blocks(offers)
    hulls = [_block(members, direct, alternatives) for members, alternatives in partition]
    at = [0] * len(hulls)
    remaining = budget
    price = 0.0
    for slope, i, j in _segments(hulls):
        if at[i] != j:
            continue
        extra = hulls[i][j + 1].cost - hulls[i][j].cost
        if extra <= remaining:
            at[i] += 1
            remaining -= extra
        elif not price:
            price = slope
    selected = Point.of(a for i, j in enumerate(at) for a in hulls[i][j].offers)
    # The first non-fitting slope prices the fractional optimum. This form
    # also handles unused budget when every positive increment fits.
    relaxed = price * budget + fsum(max(p.gain - price * p.cost for p in hull) for hull in hulls)
    return Allocation(selected, max(relaxed, selected.gain), price)


@dataclass(frozen=True)
class Replacement:
    price: float
    considered: int
    retained: int
    best_margin: float | None


def price_replacements(
    problem: Problem, offers: tuple[Offer, ...]
) -> tuple[tuple[Offer, ...], Replacement]:
    """Price displaced work at the direct-only fractional optimum.

    This screen generates a challenger, not a proof of integer dominance.
    A whole direct program stays in competition even if a group passes.
    """
    problem.require_additive()
    if problem.minimize:
        raise ValueError("use the mandatory-coverage solver")
    direct, partition = blocks(offers)
    singles = [a for menu in direct.values() for a in menu]
    price = allocate(singles, problem.cap).price
    retained, margins = [], []
    for members, alternatives in partition:
        if not alternatives:
            continue
        displaced = fsum(max(0, max(a.gain - price * a.cost for a in direct[c])) for c in members)
        for group in alternatives:
            margin = group.gain - price * group.cost - displaced
            margins.append(margin)
            if margin > 0:
                retained.append(group)
    return tuple(singles + retained), Replacement(
        price, len(margins), len(retained), max(margins, default=None)
    )
