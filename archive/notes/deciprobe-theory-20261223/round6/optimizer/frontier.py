"""One executable batch versus the marginal value of preserving execution funds."""

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from math import isfinite

from system.v2.frontier import PlanPoint, allocate, upper_hull

from ..operators.board import Packet
from ..runtime.ledger import NS


@dataclass(frozen=True)
class Offer:
    packet: Packet
    unit: str
    gain: float
    cost: float  # expected whole cost of this action, including group fallback
    reserve: int
    residual: int
    capacity: int
    facts: dict = field(default_factory=dict)
    joint: Callable[[float], float] | None = field(default=None, repr=False, compare=False)

    @property
    def size(self):
        return sum(len(a.members) for a in self.packet.actions)

    @property
    def name(self):
        a = self.packet.actions[0]
        return f"{self.unit}/{a.kind}/{a.tier}/{self.size}/{a.key}"

    def net(self, price):
        if self.joint is not None:
            return self.joint(price)
        return self.gain - price * self.cost

    def savings(self):
        return self.facts["nominal_release_s"] - self.cost

    def priced(self, price):
        """Charge the change in nominal tariff relative to a committed suffix."""
        if "nominal_release_s" not in self.facts:
            return self.net(price)
        if self.joint is not None:
            return self.net(price) + price * self.facts["nominal_release_s"]
        return self.gain + price * self.savings()

    def describe(self, price, *, saving_from=None):
        relative = "nominal_release_s" in self.facts
        objective = "priced_completion" if relative else "priced_gain"
        return {
            "name": self.name,
            "capacity": self.capacity,
            "value": self.gain,
            "expected_s": self.cost,
            "reserve_ns": self.reserve,
            "remaining_witness_ns": self.residual,
            "net": self.net(price),
            "objective": objective if saving_from is None else "completion_savings",
            "objective_value": (self.priced(price) if saving_from is None else self.savings()),
            "reserve_change_ns": (saving_from - self.residual - self.reserve)
            if saving_from is not None
            else None,
            "joint_lower": self.joint is not None,
            "per_second": self.gain / self.cost,
            "facts": self.facts,
        }


def shadow(offers, room):
    """Divisible extrapolation for pricing only. All execution uses the original batches."""
    if not isfinite(room):
        return 0.0
    regions = defaultdict(list)
    for x in offers:
        # Common population within one scan/upgrade region. No extra copies
        # across competing access paths, group sizes, widths or tiers.
        scale = max(x.size, x.capacity) / x.size
        regions[x.unit].append(PlanPoint(x.unit, x.name, x.gain * scale, x.cost * scale))
    curves = {u: upper_hull(pts, u) for u, pts in regions.items()}
    if not curves:
        return 0.0
    return allocate(curves, max(0.0, room / NS)).lam


def choose(offers, job, room, backup, *, explore=False, terminal=False):
    fixed = job.controls.price
    price = fixed if fixed is not None else (0.0 if terminal else shadow(offers, room))
    if not isfinite(price):
        price = max((x.gain / x.cost for x in offers), default=0.0)
    choices = []
    for offer in offers:
        if job.contract.goal == "cost" and not explore:
            score = offer.savings()
            if score <= 0:
                continue
        else:
            score = offer.priced(price)
            if not explore:
                if fixed is not None and score <= 0:
                    continue
                if offer.gain <= 0 and not (backup and score > 0):
                    continue
        choices.append((score, offer))

    if not choices:
        return None, price, None
    best = max(score for score, _ in choices)
    ties = [o for s, o in choices if s == best]
    # At a fractional cutoff choose the larger executable gain on the tied segment.
    winner = min(ties, key=lambda o: (-o.gain, o.cost, o.name))
    other = max(
        ((score, x) for score, x in choices if x is not winner),
        key=lambda pair: (pair[0], pair[1].gain, -pair[1].cost),
        default=None,
    )
    return winner, price, other[1] if other else None
