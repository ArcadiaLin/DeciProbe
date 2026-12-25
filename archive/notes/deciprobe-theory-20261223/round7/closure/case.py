"""T167. Contract-to-execution closed form for a restricted 2 x 2 Join.

No hidden data enter these functions. The caller supplies any independent random
draws and a one-key-at-a-time paid response callback.
"""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import combinations

Z = Q(3, 16)
PRICES = (2, 2, 2, 2, 1)
# 0 -> (0,0) | 1 -> (0,1) | 2 -> (1,0) | 3 -> (1,1) | 4 -> low-tier S0 signal
SENSOR = 4


@dataclass(frozen=True)
class Rule:
    first: bool
    after_miss: bool
    after_hit: str

    def __post_init__(self):
        if type(self.first) is not bool or type(self.after_miss) is not bool:
            raise ValueError("branch switches must be bool")
        if type(self.after_hit) is not str or self.after_hit not in ("done", "blind", "pilot"):
            raise ValueError("unknown hit branch")
        if not self.first and (self.after_miss or self.after_hit != "done"):
            raise ValueError("inactive rule cannot have successors")

    @property
    def cap(self):
        if not self.first:
            return 0
        return 2 + max(
            2 * int(self.after_miss), {"done": 0, "blind": 2, "pilot": 3}[self.after_hit]
        )


@dataclass(frozen=True)
class Node:
    cost: Q
    value: Q
    rule: Rule


@dataclass(frozen=True)
class Policy:
    mix: tuple[tuple[Q, Rule], ...]
    value: Q
    cost: Q


def legal(budget, k, r):
    if type(budget) is not int or budget not in (4, 5) or type(k) is not int or k not in (1, 2):
        raise ValueError("the proof covers B in {4,5}, K in {1,2}")
    if type(r) not in (Q, int) or not Q(1, 2) <= r <= 1:
        raise ValueError("provide a lower bound or known accuracy in [1/2,1]")


def offers(budget, k, r):
    legal(budget, k, r)
    out = [Node(Q(0), Q(0), Rule(False, False, "done"))]
    for extra in (False, True):
        for hit, price, p in (
            ("done", 0, 0),
            ("blind", 2, Q(1, 2)),
            ("pilot", 3, Q(1, 4) + r * Q(1, 2)),
        ):
            rule = Rule(True, extra, hit)
            if rule.cap > budget or (k == 1 and hit != "done"):
                continue
            miss = (1 - Z) * extra
            out.append(Node(2 + 2 * miss + Z * price, Z * (1 + miss + p), rule))
    return tuple(out)


def compile_query(budget, k, r, *, floor=None):
    """Maximize guaranteed hits or minimize expected fee subject to the floor.

    Independent private randomization is allowed, including symmetric blind routing.
    A missing feasible floor returns None, only for the proved physical menu.
    """
    menu = offers(budget, k, r)
    if floor is not None and type(floor) not in (Q, int):
        raise ValueError("expected a rational floor")
    points = [
        Policy(((Q(1), p.rule),), p.value, p.cost)
        for p in menu
        if floor is None or p.value >= floor
    ]
    if floor is None:
        return max(points, key=lambda x: (x.value, -x.cost))
    for a, b in combinations(sorted(menu, key=lambda p: p.value), 2):
        if a.value < floor < b.value:
            t = Q(floor - a.value, b.value - a.value)
            points.append(
                Policy(((1 - t, a.rule), (t, b.rule)), floor, a.cost + t * (b.cost - a.cost))
            )
    return min(points, key=lambda x: (x.cost, -x.value), default=None)


def run(rule, budget, k, blind, buy):
    """Execute a previously selected pure component. No access to the world identifier."""
    legal(budget, k, 1)
    if type(rule) is not Rule or rule not in {x.rule for x in offers(budget, k, 1)}:
        raise ValueError("unsupported or over-budget rule")
    log = {}
    spend = 0
    result = []

    def read(key):
        nonlocal spend
        if key in log or spend + PRICES[key] > budget:
            raise ValueError("repeated key or insufficient funds")
        spend += PRICES[key]
        value = buy(key)
        log[key] = value
        if type(value) is not int or value not in (0, 1):
            return None
        if key != SENSOR and value:
            result.append(key)
        return value

    def follow():
        if not rule.first:
            return True
        y = read(0)
        if y is None:
            return False
        if not y:
            return not rule.after_miss or read(3) is not None
        if rule.after_hit == "done":
            return True
        if rule.after_hit == "pilot":
            direction = read(SENSOR)
            if direction is None:
                return False
        else:
            direction = blind()
            if type(direction) is not int or direction not in (0, 1):
                raise ValueError("supply an independent fair bit")
        return read(1 if direction else 2) is not None

    ok = follow()
    return ("DONE" if ok else "UNSUPPORTED"), tuple(result), spend, tuple(log)


def execute(policy, budget, k, draw, buy):
    """Call draw(n) for an independent uniform integer in range(n), then buy(key)."""

    def rand(n):
        x = draw(n)
        if type(x) is not int or not 0 <= x < n:
            raise ValueError("uniform draw out of range")
        return x

    menu = {x.rule for x in offers(budget, k, 1)}
    if type(policy) is not Policy:
        raise ValueError("missing compiled policy")
    mix = tuple(policy.mix)
    if (
        len(mix) not in (1, 2)
        or any(
            type(p) is not Q or p <= 0 or type(rule) is not Rule or rule not in menu
            for p, rule in mix
        )
        or sum(p for p, _ in mix) != 1
    ):
        raise ValueError("invalid mixture")
    p, rule = mix[0]
    if len(mix) == 2 and rand(p.denominator) >= p.numerator:
        rule = mix[1][1]
    return run(rule, budget, k, lambda: rand(2), buy)
