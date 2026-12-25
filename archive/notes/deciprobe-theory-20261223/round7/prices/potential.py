"""T166. Separable upper potentials with slot and resource prices.

This module prices already validated local relaxations. It cannot infer whether a
real joint wave obeys the domain, fee lower bounds or conditional kernels.
"""

from dataclasses import dataclass
from fractions import Fraction as Q

from round7.statistics.receipts import _simplex, dot, number


def debit(x):
    v = number(x)
    if v < 0:
        raise ValueError("negative credit")
    return v


@dataclass(frozen=True)
class Edge:
    # Lower charge per account (excluding slots) and local stochastic kernel.
    cost: tuple[Q, ...]
    outcomes: tuple[tuple[Q, int], ...]

    def __post_init__(self):
        object.__setattr__(self, "cost", tuple(map(debit, self.cost)))
        object.__setattr__(self, "outcomes", tuple((debit(p), k) for p, k in self.outcomes))


@dataclass(frozen=True)
class Local:
    # Conditional signed gains of return-eligible identities. Ignore coupling here.
    candidates: tuple[Q, ...] = ()
    edges: tuple[Edge, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "candidates", tuple(map(number, self.candidates)))
        object.__setattr__(self, "edges", tuple(self.edges))
        if any(type(e) is not Edge for e in self.edges):
            raise ValueError("invalid local edge")


@dataclass(frozen=True)
class Demand:
    gross: Q
    amounts: tuple[Q, ...]  # final entry is expected slots

    def net(self, prices):
        return self.gross - dot(self.amounts, prices)


def _table(block, prices):
    if not block:
        raise ValueError("empty block graph")
    table = []
    for i, s in enumerate(block):
        if type(s) is not Local:
            raise ValueError("invalid local state")
        picked = [v for v in s.candidates if v > prices[-1]]
        winner = Demand(sum(picked, Q(0)), (*(Q(0) for _ in prices[:-1]), Q(len(picked))))
        for e in s.edges:
            if len(e.cost) + 1 != len(prices):
                raise ValueError("charge dimensions")
            p, children = [], []
            for prob, k in e.outcomes:
                if type(k) is not int or not 0 <= k < i:
                    raise ValueError("nonlocal or cyclic successor")
                p.append(debit(prob))
                children.append(table[k])
            if sum(p) != 1:
                raise ValueError("not a law")
            result = Demand(
                dot(p, (v.gross for v in children)),
                tuple(
                    debit(x) + dot(p, (v.amounts[a] for v in children))
                    for a, x in enumerate((*e.cost, 0))
                ),
            )
            if result.net(prices) > winner.net(prices):
                winner = result
        table.append(winner)
    return table


def evaluate(blocks, amounts, prices):
    """Bounds the current state. Supply each current block state as its final row."""
    prices = tuple(map(debit, prices))
    amounts = tuple(map(debit, amounts))
    if len(prices) != len(amounts) or not prices:
        raise ValueError("include the slot coordinate")
    best = [_table(tuple(block), prices)[-1] for block in blocks]
    demand = Demand(
        sum((v.gross for v in best), Q(0)),
        tuple(sum((v.amounts[j] for v in best), Q(0)) for j in range(len(prices))),
    )
    return dot(prices, amounts) + demand.net(prices), demand


@dataclass(frozen=True)
class PriceReport:
    upper: Q
    # Lower bound on the minimized relaxation only. Not a deployable value.
    relaxation_floor: Q
    prices: tuple[Q, ...]
    trace: tuple[tuple[Q, ...], ...]
    closed: bool


def optimize(blocks, amounts, *, max_calls):
    """Accumulate supporting affine functions. Always return an evaluated upper bound."""
    if type(max_calls) is not int or max_calls < 1:
        raise ValueError("need a positive oracle allowance")
    # Every price must see exactly the same graph, even for one-shot inputs.
    blocks = tuple(tuple(b) for b in blocks)
    amounts = tuple(map(debit, amounts))
    zero = tuple(Q(0) for _ in amounts)
    history = [zero]
    best, d = evaluate(blocks, amounts, zero)
    ceiling = best
    price = zero
    lower = Q(0)
    cuts = [Demand(Q(0), zero), d]
    if ceiling == 0:
        return PriceReport(Q(0), Q(0), price, tuple(history), True)
    while len(history) < max_calls:
        # maximize t = ceiling - z. Each plane must be <= z.
        constraints = [
            ((1, *(x - y for x, y in zip(amounts, row.amounts, strict=True))), ceiling - row.gross)
            for row in cuts
        ]
        t, solution, _ = _simplex((1, *zero), constraints)
        trial = tuple(solution[1:])
        assert lower <= ceiling - t <= best
        lower = ceiling - t
        if lower == best:
            break
        value, d = evaluate(blocks, amounts, trial)
        history.append(trial)
        assert value >= lower
        if value < best:
            best, price = value, trial
        if lower == best:
            break
        assert d not in cuts
        cuts.append(d)
    return PriceReport(best, lower, price, tuple(history), lower == best)
