"""Independent finite-history checks. Only synthetic latent inputs are used."""

from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import prod
from typing import NamedTuple


class Row(NamedTuple):
    weight: F
    truth: int
    screen: int


def make_worlds(p, false_negative=F(0), false_positive=F(0)):
    """Independent items, paired determinate latent reference / low-bit responses."""
    columns = []
    for i, chance in enumerate(p):
        flag = 1 << i
        atoms = (
            Row(chance * (1 - false_negative), flag, flag),
            Row(chance * false_negative, flag, 0),
            Row((1 - chance) * false_positive, 0, flag),
            Row((1 - chance) * (1 - false_positive), 0, 0),
        )
        columns.append([x for x in atoms if x.weight])
    return [
        Row(prod(x.weight for x in xs), sum(x.truth for x in xs), sum(x.screen for x in xs))
        for xs in product(*columns)
    ]


def solve(worlds, k, budget, low, high, *, multiplier=1, penalize=False, required=()):
    """Enumerate all paid histories, either single direct tier, then stop. No ordering hints.

    Memoization merges identical residual states, not just histories with the
    same number of hits. All fees are per single call.
    """
    n = len(high)
    assert n == len(low)
    required = frozenset(required)
    bills = {(s, i): (high if s else low)[i] for s, i in product((False, True), range(n))}

    @cache
    def best(live, paid, left, confirmed):
        mass = sum(worlds[w].weight for w in live)
        covered = not required or required.issubset(i for _, i in paid)
        value = multiplier * min(k, confirmed) * mass if covered else None
        if confirmed >= k and covered:
            return value
        for action, fee in bills.items():
            if action in paid or fee > left:
                continue
            direct, i = action
            yes, no = [], []
            for w in live:
                answer = worlds[w].truth if direct else worlds[w].screen
                (yes if (answer >> i) & 1 else no).append(w)
            bought = paid | {action}
            after = -mass * fee if penalize else F(0)
            if yes:
                branch = best(tuple(yes), bought, left - fee, confirmed + int(direct))
                if branch is None:
                    continue
                after += branch
            if no:
                branch = best(tuple(no), bought, left - fee, confirmed)
                if branch is None:
                    continue
                after += branch
            if value is None or after > value:
                value = after
        return value

    result = best(tuple(range(len(worlds))), frozenset(), budget, 0)
    best.cache_clear()
    return result


def replay(worlds, k, order, low, high, route, *, budget=None, required=()):
    """Run a public order using only responses of purchased calls."""
    cost = reward = peak = F(0)
    for w in worlds:
        hits = used = 0
        owe = set(required)
        for i in order:
            if hits >= k:
                break
            if budget is not None and used + high[i] > budget:
                break
            owe.discard(i)
            if route[i] and (budget is None or used + low[i] + high[i] <= budget):
                used += low[i]
                if not (w.screen >> i) & 1:
                    continue
            used += high[i]
            hits += (w.truth >> i) & 1
        used += sum(min(low[i], high[i]) for i in owe)
        assert budget is None or used <= budget
        peak = max(peak, used)
        reward += hits * w.weight
        cost += used * w.weight
    return reward, cost, peak


def solve_blocks(blocks, budgets, k, *, batch=2):
    """Explicit adaptive block reads. A singleton pays one extra in account zero."""
    ids = tuple(range(len(blocks)))
    fees = {
        sub: tuple(
            sum(row.charges[i] for i in sub) + int(len(sub) == 1 and j == 0)
            for j, row in enumerate(budgets)
        )
        for width in range(1, batch + 1)
        for sub in combinations(ids, width)
    }

    @cache
    def visit(remaining, cash, scored):
        value = sum(scored, F(0))
        for sub, prices in fees.items():
            if not remaining.issuperset(sub):
                continue
            after = tuple(b - p for b, p in zip(cash, prices, strict=True))
            if min(after) < 0:
                continue
            total = F(0)
            for shown in product(*(blocks[i] for i in sub)):
                visible = (*scored, *(v for _, values in shown for v in values))
                kept = tuple(sorted(visible, reverse=True)[:k])
                total += prod(wei for wei, _ in shown) * visit(
                    remaining.difference(sub), after, kept
                )
            value = max(value, total)
        return value

    result = visit(frozenset(ids), tuple(r.cap for r in budgets), ())
    visit.cache_clear()
    return result


def fixed_blocks(blocks, k, chosen):
    return sum(
        prod(w for w, _ in shown)
        * sum(sorted((v for _, values in shown for v in values), reverse=True)[:k])
        for shown in product(*(blocks[i] for i in chosen))
    )
