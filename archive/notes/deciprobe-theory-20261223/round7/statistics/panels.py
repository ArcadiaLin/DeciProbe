"""T150. Calibration tickets for LIMIT and upgrades. No target observation is loaded."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import product

if __package__:
    from .receipts import Channel, integer
else:
    from receipts import Channel, integer

KEYS = ("A", "B", "C", "D1", "D2", "D3", "D4", "Z")
FEES = (2, 2, 2, 2, 2, 2, 2, 1)


def upgrade_delta(buy):
    """One authorized calibration example. Require a reservation of 16 before starting."""
    paid = 0
    for key, fee, target in (("X1", 1, 1), ("X2", 2, 1), ("X3", 4, 0), ("Y", 9, None)):
        paid += fee
        bit = integer(buy(key))
        if bit > 1:
            raise ValueError("unsupported calibration receipt")
        if target is None:
            return 1 - 2 * bit, paid
        if bit != target:
            return 0, paid
    raise ArithmeticError("missing reference step")


def population(odd):
    rows = []
    for j in range(4):
        backups = tuple(int(i == j) for i in range(4))
        rows.append((0, 0, 0) + backups + (0,))
        for abc in product((0, 1), repeat=3):
            if sum(abc) % 2 == int(odd):
                rows.append(abc + backups + (1,))
    rows.extend([(1, 1, 1, 0, 0, 0, 0, 1)] * 2)
    return tuple(rows)


def ticket(rows, encode):
    """Build a hypothetical calibration channel, with receipts in sorted order."""
    counts = [Counter(map(encode, sample)) for sample in rows]
    outcomes = tuple(sorted(set().union(*counts)))
    return Channel(tuple(tuple(F(row[z], sum(row.values())) for z in outcomes) for row in counts))


def detection(budget):
    """Minimize expected cost of some distinguishing deterministic ticket.

    Before the first separating purchase both laws agree on every receipt;
    their expected fees under this pruned policy are equal. A step gives a key
    and the receipt value needed to continue, with None at the end.
    """
    budget = integer(budget)
    samples = population(True), population(False)
    initial = tuple(tuple(range(len(x))) for x in samples)

    @cache
    def visit(possible, remaining, room):
        best = None
        for i in remaining:
            if FEES[i] > room:
                continue
            yes, no = [
                tuple(
                    tuple(j for j in w if law[j][i] == z)
                    for w, law in zip(possible, samples, strict=True)
                )
                for z in (1, 0)
            ]
            if len(yes[0]) != len(yes[1]):
                candidate = F(FEES[i]), ((KEYS[i], None),)
                if best is None or candidate[0] < best[0]:
                    best = candidate
                continue
            for bit, child in enumerate((no, yes)):
                if not child[0]:
                    continue
                continuation = visit(child, tuple(a for a in remaining if a != i), room - FEES[i])
                if continuation is not None:
                    p = F(len(child[0]), len(possible[0]))
                    candidate = FEES[i] + p * continuation[0], ((KEYS[i], bit),) + continuation[1]
                    if best is None or candidate[0] < best[0]:
                        best = candidate
        return best

    out = visit(initial, tuple(range(len(KEYS))), budget)
    visit.cache_clear()
    return out


def dispatch(path, room, buy):
    """Run a path returned by detection() against paid binary receipts only."""
    tree = None
    for key, bit in reversed(path):
        tree = (key, tree if bit == 0 else None, tree if bit == 1 else None)
    return execute(tree, room, buy)


def frontier(budget):
    """All nondominated (TV, mean fee, tree) tickets for one record, without private draws."""
    budget = integer(budget)
    laws = population(True), population(False)
    initial = tuple(tuple(range(len(x))) for x in laws)

    @cache
    def visit(possible, remaining, room):
        # Unnormalized TV and cost, in units of 1/22. Each unresolved prefix
        # has the same number of rows on each side.
        costs = {0: (0, None)}
        for i in remaining:
            fee = FEES[i]
            if fee > room:
                continue
            child = tuple(
                tuple(
                    tuple(j for j in w if law[j][i] == z)
                    for w, law in zip(possible, laws, strict=True)
                )
                for z in (0, 1)
            )
            signed = len(child[0][0]) - len(child[0][1])
            if signed:
                # The last ordinary bit makes all remaining signed rows
                # in each child carry the same sign.
                options = [(abs(signed), 0, None, None)]
            elif not all(w[0] for w in child):
                continue
            else:
                rest = tuple(a for a in remaining if a != i)
                pairs = product(*(visit(w, rest, room - fee).items() for w in child))
                options = ((u + v, c + d, l, r) for (u, (c, l)), (v, (d, r)) in pairs)
            for gain, extra, left, right in options:
                price = len(possible[0]) * fee + extra
                if gain not in costs or costs[gain][0] > price:
                    costs[gain] = (price, (KEYS[i], left, right))
        kept = {}
        best = None
        for gain in sorted(costs, reverse=True):
            val = costs[gain]
            if best is None or val[0] < best:
                best = val[0]
                kept[gain] = val
        return kept

    out = visit(initial, tuple(range(len(KEYS))), budget)
    visit.cache_clear()
    n = len(initial[0])
    return tuple((F(g, n), F(c, n), tree) for g, (c, tree) in sorted(out.items()))


def execute(tree, room, buy):
    """A frontier tree uses branches indexed by the paid bit, never the latent model."""
    room = integer(room)
    spent = 0
    trace = []
    seen = set()
    while tree is not None:
        key, zero, one = tree
        if key in seen or key not in KEYS:
            raise ValueError("duplicate or unrecognized key")
        seen.add(key)
        price = FEES[KEYS.index(key)]
        if spent + price > room:
            raise ValueError("insufficient calibration budget")
        spent += price
        got = integer(buy(key))
        if got > 1:
            raise ValueError("unsupported receipt")
        trace.append((key, got))
        tree = one if got else zero
    return tuple(trace), spent
