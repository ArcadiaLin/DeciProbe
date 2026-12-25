"""T146. Exact precompiled adaptive strategy on a witnessed complete block."""

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType

if __package__:
    from .join import limit, probability
else:
    from join import limit, probability


@dataclass(frozen=True)
class Run:
    calls: tuple[tuple[int, int], ...]
    returned: tuple[tuple[int, int], ...]
    status: str


def star_value(budget, k, p_center, p_leaf):
    """Value of scanning fresh stars until a hit, then using that center."""
    if type(budget) is not int or budget < 0:
        raise ValueError("nonnegative integer budget required")
    cap = limit(k, budget)
    p, q = probability(p_center), probability(p_leaf)
    if not cap:
        return Fraction(0)
    hit = p * q
    fresh = Fraction(0)
    known = [Fraction(0)] * cap
    for _ in range(budget):
        fresh = (1 - hit) * fresh + hit * (1 + known[-1])
        for s in range(cap - 1, 0, -1):
            known[s] = (1 - q) * known[s] + q * (1 + known[s - 1])
    return fresh


def run_stars(budget, k, edges, observe):
    """On a public graph use b centers with at least b distinct paid-eligible edges each."""
    if type(budget) is not int or budget < 0:
        raise ValueError("nonnegative integer budget required")
    cap = limit(k, budget)
    if not cap:
        return Run((), (), "STOP")
    adj = {}
    for i, j in edges:
        adj.setdefault(i, {})[j] = None
    centers = [i for i, row in adj.items() if len(row) >= budget]
    if len(centers) < budget:
        raise ValueError("insufficient eligible centers")
    used, calls, won = set(), [], []
    for t in range(budget):
        if not won:
            center = centers[t]
            candidates = iter(adj[center])
        leaf = next(j for j in candidates if j not in used)
        used.add(leaf)
        calls.append((center, leaf))
        y = observe(center, leaf)
        if type(y) is not int or y not in (0, 1):
            return Run(tuple(calls), tuple(won), "UNSUPPORTED")
        if y:
            won.append((center, leaf))
            if len(won) == cap:
                break
    return Run(tuple(calls), tuple(won), "STOP")


@dataclass(frozen=True)
class BlockPolicy:
    budget: int
    quota: int
    expected_hits: Fraction
    action: Mapping[tuple[int, int, int], str]

    def run(self, left, right, edges, observe: Callable[[int, int], int]) -> Run:
        """Require a public block witness. Only observe(i,j) can open a reply.

        Unit fees, binary direct confirmation, same fixed query. In the event
        of invalid feedback, report what was paid, stop and suspend the model.
        """
        left, right = tuple(left), tuple(right)
        if self.quota == 0:
            return Run((), (), "STOP")
        b = self.budget
        if len(left) != b or len(set(left)) != b or len(right) != b or len(set(right)) != b:
            raise ValueError("need exactly b distinct identities on each side")
        graph = set(edges)
        if any((x, y) not in graph for x in left for y in right):
            raise ValueError("missing direct reference key for the block")
        fresh_l, fresh_r = iter(left), iter(right)
        active_l, active_r, calls, won = [], [], [], []
        pending = deque()
        while len(calls) < b and len(won) < self.quota:
            if pending:
                tag = "confirm"
                i, j = pending.popleft()
            else:
                tag = self.action[b - len(calls), len(active_l), len(active_r)]
                i = active_l[0] if tag == "right" else next(fresh_l)
                j = active_r[0] if tag == "left" else next(fresh_r)
            calls.append((i, j))  # reserve and charge the full unit before observation
            y = observe(i, j)
            if type(y) is not int or y not in (0, 1) or (tag == "confirm" and not y):
                return Run(tuple(calls), tuple(won), "UNSUPPORTED")
            if y == 0:
                continue
            won.append((i, j))
            if tag == "both":
                active_l.append(i)
                active_r.append(j)
            elif tag == "left":
                active_l.append(i)
                pending.extend((i, v) for v in active_r[1:])
            elif tag == "right":
                active_r.append(j)
                pending.extend((u, j) for u in active_l[1:])
        return Run(tuple(calls), tuple(won), "STOP")


def plan(budget, k, p_left, p_right, *, state_limit=None) -> BlockPolicy:
    """Solve on a b-by-b block. The value upper-bounds any subgraph.

    In a heterogeneous product model choose side maxima for an upper bound,
    or block minima for a lower bound obtained by executing this policy.
    """
    if type(budget) is not int or budget < 0:
        raise ValueError("nonnegative integer budget required")
    p, q = probability(p_left), probability(p_right)
    cap = limit(k, budget)
    if state_limit is not None and (type(state_limit) is not int or state_limit < 0):
        raise ValueError("invalid planning allowance")
    if cap == 0:
        return BlockPolicy(budget, 0, Fraction(0), MappingProxyType({}))
    if state_limit is not None and budget * cap > state_limit:
        raise OverflowError("policy exceeds state budget")
    width = 1 + sum((cap - 1) // i for i in range(1, cap))
    if state_limit is not None and budget * width > state_limit:
        raise OverflowError("policy exceeds state budget")
    states = [(0, 0)] + [(a, c) for a in range(1, cap) for c in range(1, 1 + (cap - 1) // a)]
    den = p.denominator * q.denominator
    start = (("both", 1, 1, p.numerator * q.numerator),)
    extend = (
        ("left", 1, 0, p.numerator * q.denominator),
        ("right", 0, 1, p.denominator * q.numerator),
    )
    power = [1]
    val = {(0, a, c): a * c for a, c in states}
    actions = {}
    for t in range(1, budget + 1):
        for a, c in states:
            ceiling = min(cap, a * c + t)
            best = -1
            failed = val[t - 1, a, c]
            for tag, i, j, weight in start if a == 0 else extend:
                new = (a + i) * (c + j)
                jump = new - a * c
                if new >= ceiling:
                    passed = ceiling * power[t - 1]
                else:
                    passed = val[t - jump, a + i, c + j] * power[jump - 1]
                score = (den - weight) * failed + weight * passed
                if score > best:
                    best = score
                    actions[t, a, c] = tag
            val[t, a, c] = best
        power.append(power[-1] * den)
    opt = Fraction(val[budget, 0, 0], power[-1])
    return BlockPolicy(budget, cap, opt, MappingProxyType(actions))
