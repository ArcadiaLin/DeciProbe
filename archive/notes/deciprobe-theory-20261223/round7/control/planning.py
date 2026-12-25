"""Hard planning credits on an acyclic event graph. No implicit CPU/GPU exchange rate."""

from dataclasses import dataclass
from fractions import Fraction as Q


@dataclass(frozen=True)
class Option:
    ticks: int
    shortfall: Q
    successors: tuple[tuple[int, Q | None], ...] = ()
    # When absent, deduct the reservation. Otherwise charge by observed outcome.
    spent: tuple[int, ...] = ()


@dataclass(frozen=True)
class Allocation:
    bound: Q | None
    decision: dict[tuple[int, int], int]


def allocate(rows, cap, *, worst=True):
    """Rows are in children-first order. None means no certified completion in this menu.

    A successor of probability zero is still hard-supported. For worst=True
    all probabilities may be omitted by supplying None in each pair.
    """
    if type(cap) is not int or cap < 0 or not rows or type(worst) is not bool:
        raise ValueError("bad planning request")
    decision, dp = {}, []
    for i, choices in enumerate(rows):
        best = [None] * (cap + 1)
        for j, action in enumerate(choices):
            c, gap, children = action.ticks, action.shortfall, action.successors
            if type(c) is not int or c < 0 or type(gap) not in (Q, int) or gap < 0:
                raise ValueError("invalid planning price or loss")
            if not all(type(k) is int and 0 <= k < i for k, _ in children):
                raise ValueError("children must precede parent")
            if (
                children
                and not (worst and all(p is None for _, p in children))
                and (
                    not all(type(p) in (Q, int) and p >= 0 for _, p in children)
                    or sum(p for _, p in children) != 1
                )
            ):
                raise ValueError("need a complete backward-indexed probability row")
            debit = action.spent if action.spent else (c,) * len(children)
            if len(debit) != len(children) or not all(
                type(x) is int and 0 <= x <= c for x in debit
            ):
                raise ValueError("settlement must be covered by the reservation")
            edges = [(k, p, x) for (k, p), x in zip(children, debit, strict=True)]
            for b in range(c, cap + 1):
                if any(dp[k][b - x] is None for k, _, x in edges):
                    continue
                if worst:
                    future = max((dp[k][b - x] for k, _, x in edges), default=Q(0))
                else:
                    future = sum(p * dp[k][b - x] for k, p, x in edges)
                score = gap + future
                if best[b] is None or score < best[b]:
                    best[b], decision[i, b] = score, j
        dp.append(best)
    return Allocation(dp[-1][cap], decision)


def trigger(incumbent, challengers, tolerance=0, *, witnesses=(), omitted_upper=None):
    """Use paired continuation differences after all explicit costs and obligations.

    The input list and omitted_upper must cover all non-incumbent alternatives.
    The host supplies verified executable identifiers via witnesses.
    This gate cannot infer which solver will find an omitted plan.
    """
    if (
        type(tolerance) not in (Q, int)
        or tolerance < 0
        or incumbent in challengers
        or any(
            type(lo) not in (Q, int) or type(hi) not in (Q, int) or lo > hi
            for lo, hi in challengers.values()
        )
    ):
        raise ValueError("invalid tolerance or interval")
    if omitted_upper is not None and type(omitted_upper) not in (Q, int):
        raise ValueError("invalid upper bound")
    available = frozenset(witnesses)
    upper = max(
        [0 if omitted_upper is None else max(0, omitted_upper)]
        + [hi for _, hi in challengers.values()]
    )
    winners = [a for a, (lo, _) in challengers.items() if lo > 0 and a in available]
    if upper <= tolerance:
        return "retain", incumbent, upper
    if winners:
        best = max(winners, key=lambda a: challengers[a][0])
        return "improve", best, upper - challengers[best][0]
    return "unresolved", incumbent, upper
