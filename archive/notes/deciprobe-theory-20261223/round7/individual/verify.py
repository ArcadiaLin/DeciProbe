"""Disjoint reference implementations for T168–T169. Integers and Fractions only."""

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import prod
from random import Random

from .direct import Item, after, compile_table, gamma, prefix_bound, shortlist


def truth(rows, cap, k):
    n = len(rows)

    @lru_cache(None)
    def brute(mask, left, d):
        values = [F(-1)] * n
        if d:
            for i, r in enumerate(rows):
                if mask & (1 << i):
                    continue
                pay = tuple(b - c for b, c in zip(left, r.price, strict=True))
                if min(pay) < 0:
                    continue
                p = r.low
                pos = brute(mask | 1 << i, pay, d - 1)[0]
                neg = brute(mask | 1 << i, pay, d)[0]
                values[i] = p * (1 + pos) + (1 - p) * neg
        return max([F(0), *values]), tuple(values)

    return brute(0, cap, k)


def subsets(n):
    for m in range(n + 1):
        yield from combinations(range(n), m)


def mass(bits, p):
    return prod(a if v else 1 - a for a, v in zip(p, bits, strict=True))


def scan(probs, k):
    return sum((mass(x, probs) * min(sum(x), k) for x in product((0, 1), repeat=len(probs))), F(0))


def static(rows, cap, k):
    values = []
    for ids in subsets(len(rows)):
        if all(sum(rows[i].price[j] for i in ids) <= b for j, b in enumerate(cap)):
            p = [rows[i].low for i in ids]
            values.append((sum(p, F(0)), scan(p, k), ids))
    return values


def execute(table, true):
    p = [x.low for x in true]
    total = F(0)
    for world in product((0, 1), repeat=len(p)):
        calls = []

        def buy(i, calls=calls, world=world):
            assert i not in calls
            calls.append(i)
            return world[i]

        status, paid, hits, left = table.run(buy)
        assert status == "DONE" and tuple(calls) == paid
        assert tuple(i for i in calls if world[i]) == hits and len(hits) <= table.k
        assert min(left) >= 0 and all(
            sum(true[i].price[j] for i in calls) + a == table.cap[j] for j, a in enumerate(left)
        )
        total += mass(world, p) * len(hits)
    return total


def special():
    cross = (Item((1,), F(1, 2)), Item((1,), F(1, 4), 1))
    ids, post = after(cross, (2,), 1, [(0, 0)], cells=10)
    assert ids == (1,) and (post.lower, post.upper) == (F(1, 4), 1)
    ids, other = after(cross, (2,), 1, [(1, 0)], cells=10)
    assert ids == (0,) and other.upper == F(1, 2)
    assert compile_table(cross, (2,), 1, cells=10).run(lambda i: 0)[1] == (0, 1)
    for history in ([(0, 0), (0, 1)], [(0, 1), (1, 0)], [(2, 0)], [(0, None)]):
        try:
            after(cross, (2,), 1, history, cells=10)
        except ValueError:
            continue
        raise AssertionError("unsupported history")
    risky = shortlist((Item((1,), F(1, 100)), Item((1,), 0, 1)), (1,), 1, levels=100)
    assert risky.factor == F(49, 50) and risky.value == F(1, 100) and risky.upper == 1
    p, q, a = F(9, 10), F(4, 5), F(11, 20)
    for k in range(2, 7):
        rows = tuple(
            Item((c,), v) for c, v in [(2, p), (2, q), (1, a), (1, a)] + [(1, 1)] * (k - 2)
        )
        optimum, opening = truth(rows, (k + 2,), k)
        assert optimum == k - 2 + F(87, 50)
        assert opening[:4] == tuple(
            k - 2 + x for x in (F(173, 100), F(87, 50), F(6911, 4000), F(6911, 4000))
        )
        rule = compile_table(rows, (k + 2,), k, cells=3000)
        assert rule.lower == rule.upper == optimum
        if k == 2:
            assert rule.run(lambda i: 1)[1] == (1, 0)
            assert rule.run(lambda i: 0)[1] == (1, 2, 3)
            assert rule.run(lambda i: None) == ("UNSUPPORTED", (1,), (), (2,))
            assert max(v for _, v, _ in static(rows, (4,), k)) == F(6911, 4000)
            try:
                compile_table(rows, (4,), k, cells=2)
            except OverflowError:
                pass
            else:
                raise AssertionError("cell cap ignored")
        if k > 2:
            perturbed = (*rows[:4], *(Item((1,), 1 - F(1, 500 * k * k)) for _ in range(k - 2)))
            test = truth(perturbed, (k + 2,), k)[1]
            assert test[1] > test[0]
    hit = tuple(Item((c,), v) for c, v in [(1, q), (2, 1), (1, F(3, 5)), (1, F(3, 5))])
    lose = tuple(Item((c,), v) for c, v in [(2, F(3, 4))] + [(1, F(1, 2))] * 3)
    for rows, expected, closed in ((hit, F(46, 25), F(46, 25)), (lose, F(45, 32), F(44, 32))):
        cap = (3,)
        v, acts = truth(rows, cap, 2)
        assert v == closed and acts[0 if rows == hit else 1] == v
        slopes, bound = prefix_bound(rows, cap, 2, [(F(1, 2),)])
        assert bound == expected
        plans = static(rows, cap, 2)
        if rows == hit:
            assert max(x[1] for x in plans) == F(9, 5)
            assert max(plans)[1] == F(214, 125)
        replica = tuple(Item((1,), t) for t in slopes)
        assert truth(replica, cap, 2)[0] == expected
        for i in range(4):

            def top(pool, i=i, cap=cap):
                return max(x[0] for x in static(pool, cap, 2) if len(x[2]) <= i)

            assert top(rows) == top(replica)
    print("strict sequencing K=2..6, prefix closure 46/25, nonidentification 44/32 vs 45/32")


def regression():
    rng = Random(7168)
    strict = tight = orders = routes = total = 0
    for mode in (1, 2):
        for j in range(126):
            n = 1 + j % 6
            cap = tuple(rng.randrange(1, 10) for _ in range(mode))
            rows = []
            for i in range(n):
                price = (1,) * mode if i < 2 and j % 3 else tuple(rng.randint(1, 3) for _ in cap)
                x = rng.randint(0, 4)
                y = rng.randint(x, 4)
                rows.append(Item(price, F(x, 4), F(y, 4)))
            lo = tuple(Item(r.price, r.low) for r in rows)
            hi = tuple(Item(r.price, r.high) for r in rows)
            mid = tuple(Item(r.price, (r.low + r.high) / 2) for r in rows)
            for k in {1, 2, n, j % (n + 1)}:
                total += 1
                table = compile_table(iter(rows), cap, k, cells=2000)
                v, a = truth(lo, cap, k)
                w = truth(hi, cap, k)[0]
                assert (v, w) == (table.lower, table.upper)
                assert v <= execute(table, mid) <= truth(mid, cap, k)[0] <= w
                assert execute(table, lo) == v <= execute(table, hi) <= w
                for i, h in product(range(n), repeat=2):
                    if (
                        i != h
                        and lo[i].price == lo[h].price
                        and lo[i].low > lo[h].low
                        and all(
                            all(x <= y for x, y in zip(lo[i].price, r.price, strict=True))
                            for r in rows
                        )
                    ):
                        assert a[i] >= a[h]
                        orders += 1
                menu = static(lo, cap, k)
                d = max(len(ids) for _, _, ids in menu)
                best = max(x for x, _, _ in menu)
                assert best <= d and v <= min(k, best)
                if k == 1 or k >= d:
                    assert max(y for _, y, _ in menu) == v
                assert all(y >= gamma(d, k) * min(x, k) for x, y, _ in menu)
                assert w - v <= max(
                    sum(rows[i].high - rows[i].low for i in ids) for _, _, ids in menu
                )
                grid = product((0, F(1, 8), F(1, 4), F(1, 2)), repeat=mode)
                slopes, up = prefix_bound(lo, cap, k, grid)
                assert v <= up <= min(k, sum(slopes))
                strict += up < min(k, sum(slopes))
                tight += up == v
                if mode == 1:
                    for instance, comparator in ((lo, v), (rows, w)):
                        ans = shortlist(instance, cap, k, levels=2 * n + 3)
                        routes += 1
                        route = {s: (u, y) for u, y, s in menu}[tuple(sorted(ans.path))]
                        assert ans.value == route[1] and ans.value <= v <= comparator <= ans.upper
                        assert ans.factor * v <= ans.value
                        assert ans.cost == sum(rows[i].price[0] for i in ans.path) <= cap[0]
    print(
        "caps and intervals",
        total,
        "cheapest swaps",
        orders,
        "strict truncations",
        strict,
        "closed",
        tight,
        "shortlists",
        routes,
    )


def reductions():
    targets = double = sharp = 0
    for n in range(1, 5):
        for weights in combinations_with_replacement((1, 2, 4, 7), n):
            sums = {sum(weights[i] for i in ids) for ids in subsets(n)}
            scale = sum(weights) ** 2 + 1
            rows = tuple(Item((x,), F(x, scale)) for x in weights)
            big = max(weights) + 2
            twins = tuple(Item((1 + x, big - 1 - x), F(1, 2 * n)) for x in (*weights, *([0] * n)))
            for t in range(1, sum(weights) + 1):
                cutoff = F(2 * t - 1, 2 * scale)
                for k in {1, 2, n}:
                    assert (truth(rows, (t,), k)[0] >= cutoff) == (t in sums)
                    targets += 1
                room = (n + t, n * (big - 1) - t)
                q = F(1, 2 * n)
                value = truth(twins, room, 1)[0]
                assert (value == 1 - (1 - q) ** n) == (t in sums)
                if t not in sums:
                    assert 1 - (1 - q) ** n - value > F(1, 4 * n)
                double += 1
    for n in range(1, 12):
        for k in range(1, n + 1):
            weak = scan([F(k, n)] * n, k)
            assert weak == k * gamma(n, k)
            if n <= 5:
                rows = (Item((k,), F(k, n)),) * n + (Item((n,), 1),) * k
                assert truth(rows, (n * k,), k)[0] == k
                assert max(x[0] for x in static(rows, (n * k,), k)) == k
            sharp += 1
    print("subset thresholds", targets, "two-cap gaps", double, "sharp ratios", sharp)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    special()
    regression()
    reductions()
