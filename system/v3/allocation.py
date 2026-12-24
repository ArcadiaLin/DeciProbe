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

from system.contracts import ActionSpec


@dataclass(frozen=True)
class Offer:
    action: ActionSpec
    gain: float
    cost: float
    verify: tuple[tuple[ActionSpec, float], ...] = ()

    def __post_init__(self):
        a = self.action
        if not isfinite(self.gain) or not isfinite(self.cost) or self.cost <= 0:
            raise ValueError("invalid estimate")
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


def allocate(offers: Iterable[Offer], budget: float) -> Allocation:
    """Round a fractional allocation down and try smaller remaining increments."""
    if not isfinite(budget) or budget < 0:
        raise ValueError("need a finite nonnegative budget")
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
    hulls = []
    for members, alternatives in groups.items():
        if grouped.intersection(members) or any(c not in direct for c in members):
            raise ValueError("require disjoint original groups with direct alternatives")
        grouped.update(members)
        hulls.append(_block(members, direct, alternatives))
    hulls.extend(
        _hull(Point.of((a,)) for a in options) for c, options in direct.items() if c not in grouped
    )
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
