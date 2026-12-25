"""Exact T55/T56 checks with no production imports or external inputs."""

import sys
from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod


def knapsack(p, groups, budget, c=1):
    """T55. Group tuple (member indices, gate fee, gate close probability)."""
    left = set(range(len(p)))
    rows = []
    for members, fee, closed in sorted(groups, key=lambda row: -len(row[0])):
        assert set(members) <= left
        left.difference_update(members)
        rows.append((members, fee, closed))
    rows.append((left, None, None))
    fail = {(0, 0): F(1)}
    for members, fee, closed in rows:
        options = [(0, 0, F(1))]
        mass = F(1)
        for j, q in enumerate(sorted(1 - p[i] for i in members), 1):
            mass *= q
            options.append((j * c, 0, mass))
        if fee is not None:
            assert mass <= closed < 1
            options.append((fee, len(members) * c, closed))
        nxt = {}
        for (spent, gate_spend), w in fail.items():
            for price, reserve, loss in options:
                total = spent + price
                gates = gate_spend + (price if reserve else 0)
                if total <= budget and gates + reserve <= budget:
                    state = (total, gates)
                    nxt[state] = min(nxt.get(state, F(1)), w * loss)
        fail = nxt
    return 1 - min(fail.values())


def exact(p, groups, c=1):
    """Independent subset recursion. Last group field gives P(open | count=j), j>0."""
    groups = tuple((frozenset(items), fee, rates) for items, fee, rates in groups)
    full = frozenset(range(len(p)))
    assert all(0 < x < 1 for x in p)
    assert sum(len(g) for g, _, _ in groups) == len(set().union(*(g for g, _, _ in groups)))
    branches = []
    for members, fee, rates in groups:
        assert members <= full and fee > 0 and any(rates) and len(rates) == len(members)
        row = []
        for bits in product((0, 1), repeat=len(members)):
            w = prod(p[i] if bit else 1 - p[i] for i, bit in zip(sorted(members), bits))
            j = sum(bits)
            rate = rates[j - 1] if j else 0
            if rate:
                row.append((w * rate, j, fee + len(members) * c))
            if rate < 1:
                row.append((w * (1 - rate), 0, fee))
        branches.append(row)

    @cache
    def values(b, k, rest=full):
        options = {"stop": F(0)}
        if not k:
            return options
        if b >= c:
            for i in rest:
                options[i] = sum(
                    w * (bit + max(values(b - c, k - bit, rest - {i}).values()))
                    for bit, w in enumerate((1 - p[i], p[i]))
                )
        for idx, (members, _, _) in enumerate(groups):
            if not members <= rest or any(b < bill for _, _, bill in branches[idx]):
                continue
            options[chr(65 + idx)] = sum(
                w
                * (min(k, hits) + max(values(b - bill, max(0, k - hits), rest - members).values()))
                for w, hits, bill in branches[idx]
            )
        return options

    return values


def check_dp():
    count = 0
    for p in [
        (F(1, 4),) * 6,
        tuple(F(j, 8) for j in (1, 5, 6, 2, 7, 3)),
        tuple(F(j, 8) for j in (5, 1, 2, 3, 4, 7)),
    ]:
        for c, f1, f2 in [(1, 1, 1), (2, 3, 1), (1, 3, 2)]:
            for r, s in [(1, 1), (F(3, 4), F(1, 2)), (F(1, 2), 1)]:
                rows = [((0, 1), f1, r), ((2, 3, 4), f2, s)]
                flat = [(g, f, 1 - rate * (1 - prod(1 - p[i] for i in g))) for g, f, rate in rows]
                solver = exact(p, [(g, f, (rate,) * len(g)) for g, f, rate in rows], c)
                for b in range(13):
                    assert knapsack(p, flat, b, c) == max(solver(b, 1).values())
                    count += 1
    p = (F(1, 4),) * 5
    rows = [((0, 1, 2), 1, F(27, 64)), ((3, 4), 1, F(9, 16))]
    assert knapsack(p, rows, 3) == F(175, 256)
    assert max(exact(p, [(x, fee, (1,) * len(x)) for x, fee, _ in rows])(3, 1).values()) == F(
        175, 256
    )
    print("T55 budget states", count)


def check_pair():
    gates = [((0, 1), 1, (1, 1)), ((2, 3), 1, (1, 1))]
    grid = sorted({F(j, 16) for j in range(1, 16)} | {F(1, 3), F(2, 3)})
    for p in grid:
        q = 1 - p
        pool = (p,) * 7
        zero = 2 - 2 * q**6 - 6 * p * q**5
        one = zero + p * q**4 * (max(0, 1 - 3 * p) + 3 * p * q)
        now = zero + p * q**4 * (1 - 3 * p * p)
        both = zero + p * q**5 * (1 + 3 * p)
        assert both - one == p * q**4 * min(2 * p, q) > 0
        assert max(exact(pool, [])(6, 2).values()) == zero
        single = exact(pool, gates[:1])(6, 2)
        assert max(single.values()) == one and single["A"] == now
        solver = exact(pool, gates)
        root = solver(6, 2)
        assert all(root[i] == one for i in range(7))
        assert root["A"] == root["B"] == both
        rest = frozenset(range(2, 7))
        empty = solver(5, 2, rest)
        hit = solver(3, 1, rest)
        assert empty["B"] < empty[2] == 2 - 2 * q**5 - 5 * p * q**4
        assert hit["B"] == 1 - q**4 > hit[2] == 1 - q**3
        if p == F(1, 4):
            print("T56 p=1/4 pure, one, both", zero, one, both)
            print("after close S0/S1", empty[2], empty["B"], "after one hit", hit[2], hit["B"])
    print("T56 pair rates", len(grid))


def check_order():
    gates = [((0, 1), 1, (F(7, 8), F(7, 8))), ((2, 3), 1, (1, F(1, 2)))]
    p = (F(1, 4),) * 5 + (F(3, 4),)
    solve = exact(p, gates)
    for k, nums in [(1, (1184, 1337, 1364)), (2, (1504, 1528, 1504))]:
        v = solve(3, k, frozenset(range(5)))
        assert (v[0], v["A"], v["B"]) == tuple(F(x, 2048) for x in nums)
    root = solve(4, 2)
    assert [root[i] * 8192 for i in (*range(6), "A", "B")] == [
        11260,
        11260,
        11251,
        11251,
        11260,
        11764,
        11683,
        11740,
    ]
    assert max(exact(p, [])(4, 2).values()) == F(175, 128)
    print("T56 switching", root[5], "forced A", root["A"], "forced B", root["B"])

    for x, nums in [(F(1, 12), (574, 651, 652)), (F(1, 6), (716, 772, 762))]:
        p = (F(1, 12),) * 3 + (F(1, 6), x)
        v = exact(p, [(g, 1, (1, 1)) for g, _, _ in gates])(3, 2)
        assert (max(v[i] for i in range(5)), v["A"], v["B"]) == tuple(F(a, 1728) for a in nums)
    print("T56 context reversals OK")


if __name__ == "__main__":
    print("Python", sys.version.split()[0])
    check_dp()
    check_pair()
    check_order()
