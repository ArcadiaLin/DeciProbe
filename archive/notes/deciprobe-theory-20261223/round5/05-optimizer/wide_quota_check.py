"""T110. Independent permutations, adaptive adversary and finite-law Bayesian checks."""

import sys
from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import permutations, product
from pathlib import Path
from random import Random
from time import process_time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.quoted import STATIC, WAVE, singleton
from engine.reference import Tariff
from engine.wide_quota import bands, solve
from physical import Missing


def masks(source):
    mask = source
    while mask:
        yield mask
        mask = (mask - 1) & source
    yield 0


def cuts(n, w):
    if n == 0:
        yield ()
    for step in range(1, min(n, w) + 1):
        for tail in cuts(n - step, w):
            yield (step, *tail)


def enumerate_all(p, b):
    """Every prefix permutation and every ordered set of cuts, with no price pruning."""
    n, w = len(p), len(p[0])
    routes = []
    possible = set()
    dom = True
    for t in range(n + 1):
        for sizes in cuts(t, w):
            for perm in permutations(range(n), t):
                start = cost = 0
                for size in sizes:
                    batch = perm[start : start + size]
                    cost += sum(p[i][size - 1] for i in batch)
                    start += size
                mask = sum(1 << i for i in perm)
                if len(sizes) == 1 and cost < sum(p[i][0] for i in perm):
                    dom = False
                if cost <= b:
                    possible.add(mask)
                routes.append((mask, tuple(sorted(sizes)), cost))
    return routes, possible, dom


def pure_and_bayes(p, b, k, possible, reachable, h):
    """Independent games. Unreachable positives do not change oracle or available waves."""
    oracle = {y: max(min(k, (y & v).bit_count()) for v in possible) for y in masks(reachable)}
    law = tuple(y for y in oracle if y.bit_count() == h)
    assert all(oracle[y] == h for y in law)
    waves = [
        (a, sum(p[i][a.bit_count() - 1] for i in range(len(p)) if a >> i & 1))
        for a in masks(reachable)
        if 0 < a.bit_count() <= len(p[0])
    ]

    @cache
    def game(used, hits, cash):
        tp = min(k, hits.bit_count())
        worst = oracle[hits | (reachable ^ used)] - tp
        total = tp * sum((y & used) == hits for y in law)
        for a, price in waves:
            if a & used or price > cash:
                continue
            children = [game(used | a, hits | yes, cash - price) for yes in masks(a)]
            worst = min(worst, max(x for x, _ in children))
            total = max(total, sum(y for _, y in children))
        return worst, total

    opt, mean = game(0, 0, b)
    game.cache_clear()
    return opt, h - F(mean, len(law)), oracle


def check(p, b, limit):
    k = len(p) if limit is None else limit
    routes, possible, dom = enumerate_all(p, b)
    union = 0
    for v in possible:
        union |= v
    ids = tuple(i for i in range(len(p)) if union >> i & 1)
    peak = max(v.bit_count() for v in possible)
    tariff = Tariff(p, True)
    pure = solve(tariff, b, limit, randomize=False)
    mixed = solve(tariff, b, limit, randomize=True)
    opt, avg, oracle = pure_and_bayes(p, b, k, possible, union, min(mixed.m, k))
    assert pure.lower <= opt <= pure.upper
    assert mixed.lower <= avg <= mixed.upper
    for result in (pure, mixed):
        assert result.reachable == ids and result.singles_dominate == dom
        assert sum(result.sizes) == result.m <= peak <= result.n <= len(ids)
        sizes = tuple(sorted(result.sizes))
        worst = max(c for mask, plan, c in routes if not mask & ~union and plan == sizes)
        assert worst <= result.fee <= b
        starts = range(len(ids)) if result.randomize and ids else (0,)
        worst_loss = F(0)
        # For each fixed bit or failure at each item, simulate all private starts.
        for state in product((0, 1, None), repeat=len(ids)):
            y = sum(1 << i for i, bit in zip(ids, state, strict=True) if bit == 1)
            total = 0
            for start in starts:
                line = ids[start:] + ids[:start]
                t = paid = hits = 0
                for w in result.sizes:
                    if hits >= k:
                        break
                    paid += sum(p[i][w - 1] for i in line[t : t + w])
                    hits += sum((y >> i) & 1 for i in line[t : t + w])
                    t += w
                assert paid <= result.fee
                total += min(k, hits)
            worst_loss = max(worst_loss, oracle[y] - F(total, len(starts)))
        assert result.lower <= worst_loss <= result.upper
        assert (result.status == "OPTIMAL") == (result.lower == result.upper)
        if result.m == result.n:
            assert result.status == "OPTIMAL"
    return len(routes), mixed.m == mixed.n, not dom


def small():
    rng = Random(110)
    total = Counter()
    tasks = [
        (((9, 1), (9, 2), (9, 2)), 3, 2),  # affordable pairs need the first item
        (((9, 1), (9, 1), (9, 9)), 2, 2),  # no singletons, exactly one legal pair
        (((1, 1), (1, 1), (1, 1), (2, 2)), 3, 2),
        (((2, 20, 1),) * 4, 3, None),  # payable count 3, not count 2
        (((9, 9, 1),) * 4, 3, 2),
        (((10**30, 10**29),) * 5, 4 * 10**29, 5),
    ]
    for n in range(1, 6):
        for _ in range(24):
            w = rng.randrange(1, n + 1)
            p = tuple(tuple(rng.randrange(1, 10) for _ in range(w)) for _ in range(n))
            tasks.append((p, rng.randrange(0, n * 6 + 1), rng.choice([0, 1, 2, 3, None])))
    for args in tasks:
        c, exact, discount = check(*args)
        total.update(cases=1, orders=c, sandwiched=int(exact), discount=int(discount))
    print(
        "tiny cases",
        total["cases"],
        "ordered schedules",
        total["orders"],
        "m=n",
        total["sandwiched"],
        "discount",
        total["discount"],
    )
    # Universal splitting can hold even when one occupant enjoys a width discount.
    p = ((1, 4), (1, 4), (1, 4), (2, 1))
    d = solve(Tariff(p, True), 3, 2, randomize=True)
    assert d.singles_dominate and d.lower == F(1, 2) and d.upper == 1
    for tariff, cash, k, rand in (
        (Tariff(((1,),)), 1, 1, True),
        (Tariff(((1, 2),), True), 1, 1, True),
        (Tariff(((1,),), True), True, 1, True),
        (Tariff(((1,),), True), 1, False, True),
        (Tariff(((1,),), True), 1, 1, 0),
    ):
        try:
            solve(tariff, cash, k, randomize=rand)
        except (ValueError, Missing):
            pass
        else:
            raise AssertionError


def summary():
    rng = Random(110)
    count = 0
    for j in range(64):
        baseline = 0 if j < 32 else 100
        p = tuple(tuple(baseline + rng.randint(1, 10) for _ in range(4)) for _ in range(4))
        routes, _, _ = enumerate_all(p, 0)
        d = min(c for mask, _, c in routes if mask == 15)
        l = min(c for mask, steps, c in routes if mask == 15 and len(steps) >= 2)
        s = sum(r[0] for r in p)
        for m, start, end in bands(d, l, s, min(r[0] for r in p)):
            assert min(c for mask, _, c in routes if mask.bit_count() > m) >= end
            assert max(c for mask, z, c in routes if z == (1,) * m) <= start
            count += 1
    print("synthetic price-summary intervals", count)
    for q, x in ((STATIC, 162738200), (WAVE, 170136000)):
        a, b = singleton(q, curve_error=1)
        cases = bands(q.direct, q.split_lower, q.singles, min(a, q.singles - 3 * b))
        assert len(cases) == 3
        print("conditional intervals", cases)
        # T108 synthetic completions, not individual quotations from a real table.
        c = (x, x, x, q.singles - 3 * x)
        d = (q.direct // 4,) * 3 + (q.direct - 3 * (q.direct // 4),)
        gap = (q.split_lower - q.direct) // 4
        p = (
            tuple((v, u + gap, u + gap, u) for v, u in zip(c, d, strict=True))
            if q == WAVE
            else tuple((v,) * 4 for v in c)
        )
        for m, start, end in cases:
            for budget in {start, end - 1}:
                for k in (2, None):
                    result = solve(Tariff(p, True), budget, k, randomize=True)
                    assert result.m == result.n == m
                    check(p, budget, k)


def big():
    scale = 10**9
    p = tuple(
        tuple(scale + i % 100 + gap for gap in (10000, 5000, 1000, 5000, 5000, 5000, 5000, 0))
        for i in range(100000)
    )
    target = 60003
    cash = target * scale + 1000 * sum(range(40, 100)) + 3 * 39 + 3000
    start = process_time()
    d = solve(Tariff(p, True), cash, 17, randomize=True)
    elapsed = process_time() - start
    assert d.m == d.n == target and d.fee == cash
    assert Counter(d.sizes) == {8: 7500, 3: 1} and d.upper == F(679949, 100000)
    print("large", len(p), len(p[0]), "m=n", d.m, "cap", d.fee, "private", d.upper)
    if "--time" in sys.argv:
        print("large CPU seconds", f"{elapsed:.3f}", file=sys.stderr)


if __name__ == "__main__":
    small()
    summary()
    big()
