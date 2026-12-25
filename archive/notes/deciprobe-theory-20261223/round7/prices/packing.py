"""One-dimensional pricing and integer-safe routing for noninteracting full waves."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import pairwise


class NoCompletion(ValueError):
    """The sum of cheapest allowed invoices exceeds the hard cap."""


@dataclass(frozen=True)
class Point:
    cost: Q
    gain: Q

    def __post_init__(self):
        if type(self.cost) not in (int, Q) or type(self.gain) not in (int, Q) or self.cost < 0:
            raise ValueError("points must have nonnegative cost and rational coordinates")


@dataclass(frozen=True)
class Witness:
    actions: tuple[int, ...]
    cost: Q
    value: Q


@dataclass(frozen=True)
class Quote:
    witness: Witness
    anchor: Witness
    price: Q
    upper: Q
    eligible: tuple[tuple[int, ...], ...]
    survivors: tuple[tuple[int, ...], ...]
    scale_upper: Q | None
    work: int


def evaluate(rows, route):
    route = tuple(route)
    points = []
    for row, i in zip(rows, route, strict=True):
        row = tuple(row)
        if type(i) is not int or not 0 <= i < len(row):
            raise ValueError("invalid route index")
        points.append(row[i])
    return Witness(route, sum(p.cost for p in points), sum(p.gain for p in points))


def slope(x, y):
    return Q(y.gain - x.gain, y.cost - x.cost)


def hull(row, ids):
    """Strictly increasing concave chain. Endpoints suffice for the dual."""
    frontier = []
    for j in sorted(ids, key=lambda i: (row[i].cost, -row[i].gain, i)):
        x = row[j]
        if frontier and (x.cost == row[frontier[-1]].cost or x.gain <= row[frontier[-1]].gain):
            continue
        while len(frontier) > 1 and slope(row[frontier[-2]], row[frontier[-1]]) <= slope(
            row[frontier[-1]], x
        ):
            frontier.pop()
        frontier.append(j)
    return frontier


def exact(rows, cap):
    """Small reference DP. Pareto pruning, potentially exponential frontier."""
    rows = validate(rows, cap)
    # Cost -> best gain and witness.
    reachable = {0: (0, ())}
    for row in rows:
        new = {}
        for cost, (value, path) in reachable.items():
            for j, p in enumerate(row):
                c, g = cost + p.cost, value + p.gain
                if c <= cap and (c not in new or g > new[c][0]):
                    new[c] = g, (*path, j)
        if not new:
            raise NoCompletion("a mandatory wave is unaffordable")
        reachable = {}
        best = None
        for c in sorted(new):
            g, _ = new[c]
            if best is None or best < g:
                reachable[c] = new[c]
                best = g
    _, path = reachable[max(reachable)]
    return evaluate(rows, path)


def validate(rows, cap):
    rows = tuple(tuple(row) for row in rows)
    if type(cap) not in (int, Q) or cap < 0 or not rows or any(not row for row in rows):
        raise ValueError("declare the cap and a nonempty menu for every wave")
    if any(type(x) is not Point for row in rows for x in row):
        raise ValueError("expected rational quote points")
    return rows


def scaled(rows, cap, ids, base, step):
    # Return high true gain if the scaled objective ties at the same cost.
    last = {0: (0, 0)}
    history = []
    work = 0
    for row, choices, b in zip(rows, ids, base.actions, strict=True):
        nxt = {}
        back = {}
        for j in choices:
            p = row[j]
            inc = (p.gain - row[b].gain) // step
            if inc < 0:
                continue
            for key, (cost, gain) in last.items():
                work += 1
                q = key + inc
                c, g = cost + p.cost, gain + p.gain
                if c <= cap and (q not in nxt or (c, -g) < (nxt[q][0], -nxt[q][1])):
                    nxt[q] = c, g
                    back[q] = key, j
        assert nxt
        history.append(back)
        last = nxt
    top = max(last)
    upper = base.value + (top + len(rows)) * step
    route = []
    for back in reversed(history):
        top, j = back[top]
        route.append(j)
    return evaluate(rows, route[::-1]), upper, work


def quote(rows, cap, *, levels=0):
    """Compute endogenous dual price, safe pruning, and optional scaled integer DP.

    levels=0 runs only the fast price bound and its two feasible roundings.
    """
    rows = validate(rows, cap)
    if type(levels) is not int or levels < 0:
        raise ValueError("bad discretization")
    zero = tuple(min(range(len(r)), key=lambda j, r=r: (r[j].cost, -r[j].gain, j)) for r in rows)
    base = evaluate(rows, zero)
    left = cap - base.cost
    if left < 0:
        raise NoCompletion("sum of minimum charges exceeds cap")
    edges = []
    eligible = []
    best = Q(0)
    single = None
    for i, (row, b) in enumerate(zip(rows, zero, strict=True)):
        ids = tuple(j for j, p in enumerate(row) if p.cost - row[b].cost <= left)
        eligible.append(ids)
        for j in ids:
            if row[j].gain - row[b].gain > best:
                best = row[j].gain - row[b].gain
                single = i, j
        for a, j in pairwise(hull(row, ids)):
            edges.append((-slope(row[a], row[j]), i, a, j))
    price = Q(0)
    route = list(zero)
    for neg, i, a, j in sorted(edges):
        assert route[i] == a
        delta = rows[i][j].cost - rows[i][a].cost
        if left < delta:
            price = -neg
            break
        route[i] = j
        left -= delta
    rounded = evaluate(rows, route)
    witness = rounded
    if single is not None and base.value + best > rounded.value:
        i, j = single
        alone = list(zero)
        alone[i] = j
        witness = evaluate(rows, alone)
    margins = [
        max(r[j].gain - price * r[j].cost for j in ids)
        for r, ids in zip(rows, eligible, strict=True)
    ]
    upper = price * cap + sum(margins)
    assert upper == rounded.value + price * left
    assert 0 <= upper - witness.value <= best
    assert 2 * (witness.value - base.value) >= upper - base.value
    survivors = tuple(
        tuple(j for j in ids if peak - row[j].gain + price * row[j].cost <= upper - witness.value)
        for row, ids, peak in zip(rows, eligible, margins, strict=True)
    )
    spent = 0
    extra = None
    if levels and best > 0 and witness.value < upper:
        step = Q(best, levels)
        candidate, extra, spent = scaled(rows, cap, survivors, base, step)
        witness = max([candidate, witness], key=lambda w: (w.value, -w.cost))
        assert extra >= witness.value
    assert witness.cost <= cap
    return Quote(witness, base, price, upper, tuple(eligible), survivors, extra, spent)
