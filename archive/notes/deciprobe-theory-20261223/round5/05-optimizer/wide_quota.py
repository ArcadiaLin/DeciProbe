"""T110. Private or pure direct-query regret bounds with arbitrary width tariffs."""

from dataclasses import dataclass
from fractions import Fraction as F

from physical import Missing, count

from .reference import Tariff


@dataclass(frozen=True)
class Decision:
    status: str
    lower: F
    upper: F
    reachable: tuple[int, ...]
    sizes: tuple[int, ...]
    m: int  # any m distinct reachable IDs fit these widths in any order
    n: int  # upper bound on the number of attempts, even for informed decisions
    singles_dominate: bool
    fee: int  # certified upper bound for one complete m-item route
    randomize: bool


def _screen(p, budget):
    """One-wave inclusion costs and the exact universal singleton substitution test."""
    visible = [False] * len(p)
    dom = True
    for j in range(len(p[0])):
        column = sorted(r[j] for r in p)
        cheapest = sum(column[: j + 1])
        if cheapest <= budget:
            threshold = column[j] + budget - cheapest
            for i, row in enumerate(p):
                if row[j] <= threshold:
                    visible[i] = True
        if j and dom and sum(sorted(r[j] - r[0] for r in p)[: j + 1]) < 0:
            dom = False
    return tuple(i for i, ok in enumerate(visible) if ok), dom


def _envelope(p, base, floor, budget):
    """Prefix of distinct bases plus a shortest walk in residual batch costs."""
    w = min(len(p[0]), len(p))
    little, big = [], []
    for j in range(w):
        column = sorted(r[j] - a for r, a in zip(p, base, strict=True))
        little.append(sum(column[: j + 1]))
        big.append(sum(column[-j - 1 :]))

    order = sorted(base)
    lo = [0]
    hi = [0]
    last = [0]
    prefix = suffix = 0
    size = fee = 0
    # Negative gaps are allowed. Affordability can change nonmonotonically.
    for t, a in enumerate(order, 1):
        prefix += a
        suffix += order[-t]
        best_lo = lo[-1] + little[0]
        best_hi = hi[-1] + big[0]
        step = 1
        for u in range(2, min(w, t) + 1):
            val = lo[t - u] + little[u - 1]
            best_lo = min(best_lo, val)
            val = hi[t - u] + big[u - 1]
            if val <= best_hi:
                best_hi, step = val, u
        lo.append(best_lo)
        hi.append(best_hi)
        last.append(step)
        floor[t] = max(floor[t], prefix + best_lo)
        if suffix + best_hi <= budget:
            size, fee = t, suffix + best_hi
    return size, fee, last


def _widths(size, last):
    while size:
        yield last[size]
        size -= last[size]


def solve(tariff: Tariff, budget: int, k: int | None, *, randomize: bool) -> Decision:
    """No coverage or auxiliary offers. Fixed failure layouts, every all-valid bit vector.

    Only the width table and budget are consumed here. The scheduler must check the
    stated outcome and query scope and dispatch the returned route at certified prices.
    """
    if type(tariff) is not Tariff or tariff.uniform is not True:
        raise Missing("need a stable price table and all within-width direct subsets")
    if type(randomize) is not bool:
        raise ValueError("explicit randomization permission required")
    count(budget)
    if k is not None:
        count(k)
    p = tariff.prices
    if len(p[0]) > len(p):
        raise ValueError("only materializable widths are permitted")
    ids, dom = _screen(p, budget)
    total = len(ids)
    if not total:
        return Decision("OPTIMAL", F(0), F(0), ids, (), 0, 0, dom, 0, randomize)

    rows = tuple(p[i] for i in ids)
    floor = [0] * (total + 1)
    sizes = ()
    fee = m = 0

    # Any base gives a valid proof. Keep distinct candidates to avoid repeating work.
    bases = dict.fromkeys(
        (
            (0,) * total,
            tuple(r[0] for r in rows),
            tuple(map(min, rows)),
            tuple(map(max, rows)),
        )
    )
    for base in bases:
        size, bound, last = _envelope(rows, base, floor, budget)
        if size > m or size == m and bound < fee:
            m, fee = size, bound
            sizes = tuple(_widths(size, last))
    # A repeated width uses different identities. Its exact worst bill is a sorted
    # prefix, often much smaller than repeatedly paying for the same costly items.
    repeated = 0
    for w in range(1, min(total, len(p[0])) + 1):
        bill = 0
        for t, price in enumerate(sorted((r[w - 1] for r in rows), reverse=True), 1):
            bill += price
            if bill > budget:
                break
            if not t % w and (t > m or t == m and bill < fee):
                m, fee = t, bill
                repeated = w
    if repeated:
        sizes = (repeated,) * (m // repeated)
    n = max(i for i, value in enumerate(floor) if value <= budget)
    h, cap = (m, n) if k is None else (min(m, k), min(n, k))
    if randomize:
        lower, upper = F(h * (total - n), total), F(cap * (total - m), total)
    else:
        lower, upper = F(min(h, total - n)), F(min(cap, total - m))
    status = "OPTIMAL" if lower == upper else "FEASIBLE"
    return Decision(status, lower, upper, ids, sizes, m, n, dom, fee, randomize)


def bands(direct: int, split_lower: int, singles: int, minimum: int):
    """Four items, T108 aggregates. Return (m, inclusive budget, exclusive budget)."""
    d, l, s, a = (count(x) for x in (direct, split_lower, singles, minimum))
    if not a or d < 4 or max(d, l, 4 * a) > s:
        raise ValueError("inconsistent price summaries")
    out = []
    for m in (1, 2, 3):
        start = s - (4 - m) * a
        end = d if m == 3 else min(d, l - s + (m + 1) * a)
        if start < end:
            out.append((m, start, end))
    return tuple(out)
