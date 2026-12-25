"""One paid signal and LIMIT 1. Synthetic integer masses, no access to any DM.

Run with python3 -B probe_choice.py. The only imports outside the standard
library are the independent T66/T73 reference implementation in ../round4.
"""

import sys
from fractions import Fraction
from functools import cache, reduce
from itertools import combinations
from operator import or_
from pathlib import Path


def construct(m, sets, k):
    """Each row is a (signal, reference-positive bitmask) pair of unit mass."""
    assert 1 <= k <= len(sets) and all(0 <= s < (1 << m) - 1 for s in sets)
    rows = []
    for j in range(k + 1):
        backup = 1 << (len(sets) + j)
        rows.append((0, backup))
        for u in range(m):
            hits = sum(1 << i for i, s in enumerate(sets) if (s >> u) & 1)
            rows.append((1, backup | hits))
    rows.extend([(1, (1 << len(sets)) - 1)] * 2)
    return rows


def mask_table(rows, n):
    # These masks encode the public hypothetical distribution, never a realized row.
    cells = [sum(1 << j for j, (s, _) in enumerate(rows) if s == z) for z in (0, 1)]
    hits = [sum(1 << j for j, (_, y) in enumerate(rows) if (y >> a) & 1) for a in range(n)]
    return cells, hits


def exact(rows, n, k):
    """Maximize covered mass. Allow buying the signal at ANY remaining history."""
    cells, hits = mask_table(rows, n)

    @cache
    def visit(worlds, left, balance, available):
        if balance < 2 or not worlds or not left:
            return 0
        best = 0
        if available and balance >= 3:
            best = sum(visit(worlds & cell, left, balance - 1, False) for cell in cells)
        for a in left:
            won = worlds & hits[a]
            value = won.bit_count() + visit(worlds ^ won, left - {a}, balance - 2, available)
            best = max(best, value)
        return best

    all_rows, menu, budget = (1 << len(rows)) - 1, frozenset(range(n)), 2 * (k + 1)
    static = visit(all_rows, menu, budget, False)
    probe = sum(visit(cell, menu, budget - 1, False) for cell in cells)
    scan_first = max(
        won.bit_count() + visit(all_rows ^ won, menu - {a}, budget - 2, True)
        for a, won in enumerate(hits)
    )
    assert max(static, probe) == max(scan_first, probe)
    visit.cache_clear()
    return static, probe, scan_first


def greedy_bounds(rows, n, k):
    """Lower and upper masses for no purchase and for buying before the first scan."""
    cells, hits = mask_table(rows, n)

    def solve(worlds, capacity):
        left = set(range(n))
        lower, upper = 0, worlds.bit_count()
        for step in range(capacity + 1):
            gains = sorted((((worlds & hits[i]).bit_count(), i) for i in left), reverse=True)
            # The comparator need not contain any of the greedy prefix.
            upper = min(upper, lower + sum(v for v, _ in gains[:capacity]))
            if not gains or not gains[0][0] or step == capacity:
                break
            v, a = gains[0]
            worlds &= ~hits[a]
            lower += v
            left.remove(a)
        return lower, upper

    fixed = solve(cells[0] | cells[1], k + 1)
    paid = tuple(map(sum, zip(*(solve(cell, k) for cell in cells), strict=True)))
    return fixed, paid


def controller(rows, n, k):
    """Compile to the existing T73 solver, including an exactly calibrated probe."""
    from physical import Bill, Budget, Device, Query, Request, Space, Wave, World
    from search import Price, search

    def price(batch, reads, mode):
        return Bill(exec=sum(a.tier + 1 for a in batch))

    # The low tier scores original column 0. Its two scores identify the signal.
    p = Fraction(sum(y & 1 for z, y in rows if z), sum(z for z, _ in rows))
    assert 0 < p < 1 and not any(y & 1 for z, y in rows if not z)
    acts = [Request(f"r{i}", "S0", (i,), 1) for i in range(n)]
    acts.append(Request("probe", "S0", (0,), 0))
    worlds = []
    for z, mask in rows:
        truth = tuple((mask >> i) & 1 for i in range(n))
        raw = {f"r{i}": (x,) for i, x in enumerate(truth)}
        raw["probe"] = (p * z,)
        worlds.append(World((Fraction(1, len(rows)),), truth, raw))
    q = Query(Budget(Bill(exec=2 * (k + 1))), k=1, min_tier=1, min_score=1, fn=0)
    space = Space(q, Device(1, price=price, complete=True), acts, worlds)
    key = Wave(("probe",))
    results = (
        search(space, Price((1,)), restrict=lambda evidence, wave: wave != key),
        search(space, Price((1,)), first=key),
        search(space, Price((1,))),
    )
    assert all(x.status == "OPTIMAL" for x in results)
    return tuple(x.lower * len(rows) for x in results)


def verify(m, sets, k, *, cross=False):
    covered = (1 << m) - 1
    yes = any(reduce(or_, subset) == covered for subset in combinations(sets, k))
    rows = construct(m, sets, k)
    n, total = len(sets) + k + 1, len(rows)
    fixed, paid, scan_first = exact(rows, n, k)
    assert fixed == total - 2
    if yes:
        assert paid == total - 1
    else:
        assert paid <= total - 3
    # A scan can be optimal in a yes-instance precisely when a smaller cover fits.
    smaller = any(reduce(or_, sub, 0) == covered for sub in combinations(sets, k - 1))
    assert (paid > scan_first) == (yes and not smaller)
    if cross:
        assert controller(rows, n, k) == (fixed, paid, max(fixed, paid))
    bounds = greedy_bounds(rows, n, k)
    for (lo, hi), opt, r in zip(bounds, (fixed, paid), (k + 1, k), strict=True):
        assert lo <= opt <= hi <= total
        assert lo * r**r >= opt * (r**r - (r - 1) ** r)
    return yes, (fixed, paid, scan_first, total), bounds


def paired_example():
    """Same paid signal and every conditional pair table, opposite first decisions."""
    signatures = []
    models = []
    for sets in ((3, 5, 9), (3, 5, 6)):
        rows = construct(4, sets, 3)
        models.append(rows)
        # The two signal scores given by controller() must agree across the two laws.
        assert Fraction(sum(y & 1 for z, y in rows if z), sum(z for z, _ in rows)) == Fraction(5, 9)
        signatures.append(
            [
                sorted((z, (y >> a) & 1, (y >> b) & 1) for z, y in rows)
                for a, b in combinations(range(7), 2)
            ]
        )
        _, scores, bounds = verify(4, sets, 3, cross=True)
        print("sets", sets, "fixed, probe, scan-first, mass", scores, "intervals", bounds)
    assert signatures[0] == signatures[1]

    # Apply the SAME compiled plans to both models, before choosing any risk rule.
    scans = [sum(1 << a for a in ids) for ids in combinations(range(7), 4)]
    paths = [sum(1 << a for a in ids) for ids in combinations(range(7), 3)]
    plans = [(s, s) for s in scans] + [(lo, hi) for lo in paths for hi in paths]
    values = {tuple(sum(bool(plan[z] & y) for z, y in rows) for rows in models) for plan in plans}
    frontier = {
        (a, b)
        for a, b in values
        if not any(x >= a and y >= b and (x, y) != (a, b) for x, y in values)
    }
    assert frontier == {(20, 20), (21, 17)}
    # Mix equal-unit rows, with no oracle to identify the active model.
    for numerator in range(9):
        mixed = models[0] * numerator + models[1] * (8 - numerator)
        fixed, paid, scan_first = exact(mixed, 7, 3)
        assert fixed == scan_first == 160
        assert max(fixed, paid) == max(160, 136 + 4 * numerator)
    print("common plans", len(plans), "frontier", sorted(frontier), "mixture checks", 9)


def main():
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round4"))
    counts, checks = [0, 0], [0, 0]
    for m in range(1, 5):
        for d in range(1, 5):
            for sets in combinations(range((1 << m) - 1), d):
                for k in range(1, d + 1):
                    cross = (
                        m <= 3
                        and d <= 3
                        and k <= 2
                        and (m < 3 or d < 3 or sets in ((1, 2, 4), (1, 2, 6), (3, 5, 6)))
                    )
                    yes, _, _ = verify(m, sets, k, cross=cross)
                    counts[yes] += 1
                    checks[yes] += cross
    print("DP and bounds (no, yes)", counts, sum(counts))
    print("T73 (no, yes)", checks, sum(checks))
    paired_example()


if __name__ == "__main__":
    main()
