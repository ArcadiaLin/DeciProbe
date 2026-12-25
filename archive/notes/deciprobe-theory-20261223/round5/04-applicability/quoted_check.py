"""T108 independent small partition, truth-mask and probability-vertex checks."""

import sys
from fractions import Fraction as F
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.quoted import STATIC, WAVE, Cell, Quote, assess, direct, padding_excluded, singleton


def partitions():
    rng = Random(108)
    count = improved = 0
    for n in range(1, 6):
        for _ in range(6):
            w = rng.randint(1, n)
            prices = tuple(tuple(rng.randint(1, 11) for _ in range(w)) for _ in range(n))
            # Independent oracle: all ordered prefixes with all possible cuts.
            costs = {0: 0}
            for k in range(1, n + 1):
                for perm in permutations(range(n), k):
                    mask = sum(1 << i for i in perm)
                    for cuts in product((0, 1), repeat=k - 1):
                        total = start = 0
                        for end, cut in enumerate((*cuts, 1), 1):
                            if cut:
                                if end - start > w:
                                    break
                                total += sum(prices[i][end - start - 1] for i in perm[start:end])
                                start = end
                        else:
                            costs[mask] = min(costs.get(mask, total), total)
            for m, unpadded in costs.items():
                for pad in (False, True):
                    result = direct(prices, m, pad=pad)
                    paid = used = 0
                    for b in result.batches:
                        assert b and not used & b
                        used |= b
                        paid += sum(prices[i][b.bit_count() - 1] for i in range(n) if b >> i & 1)
                    assert used & m == m and (pad or used == m)
                    expected = min(v for b, v in costs.items() if b & m == m) if pad else unpadded
                    assert paid == result.cost == expected
                    improved += int(paid < unpadded)
                    count += 1
    assert direct(((6, 1), (6, 1)), 1, pad=True).cost == 2
    print("direct schedules", count, "strict padding gains", improved)


def vertices(bounds, loss=None, eps=None):
    # Independent vertex enumeration. No greedy fill or dual search.
    m = len(bounds)
    for free in combinations(range(m), 1 if loss is None else 2):
        fixed = [i for i in range(m) if i not in free]
        for assignment in product(*(bounds[i] for i in fixed)):
            x = [F(0)] * m
            for i, v in zip(fixed, assignment, strict=True):
                x[i] = v
            need = 1 - sum(x)
            if loss is None:
                x[free[0]] = need
            else:
                i, j = free
                if loss[i] == loss[j]:
                    continue
                x[i] = (eps - dot(x, loss) - need * loss[j]) / (loss[i] - loss[j])
                x[j] = need - x[i]
            if all(bounds[i][0] <= x[i] <= bounds[i][1] for i in free):
                yield tuple(x)


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def boxes():
    rng = Random(108)
    q = Quote(8, 8, 19, 2, 3)
    count = 0
    for _ in range(32):
        k = rng.randrange(5)
        gain = F(rng.randint(1, 6), 3)
        eps = F(rng.randrange(11), 12)
        budget = rng.randrange(8, 21)
        rows, low, high = [], [], []
        for event, mask in zip(
            ("closed", "all", "w1", "w2", "w3", "w4"), (0, 15, 1, 2, 4, 8), strict=True
        ):
            t = rng.choice([None, 0, 1, 2, 3, 4])
            a, b = F(rng.randint(0, 2), 12), F(rng.randint(2, 8), 12)
            rows.append(Cell(event, a, b, t))
            losses = [
                gain * (min(k, y.bit_count()) - min(k, (y & mask).bit_count()))
                for y in range(16)
                if t is None or y.bit_count() == t
            ]
            low.append(min(losses))
            high.append(max(losses))
        report = assess(
            q, "S2", tuple(rows), budget=budget, k=k, gain=gain, tolerance=eps, s0_guaranteed=True
        )
        bounds = [(r.low, r.high) for r in rows]
        v = set(vertices(bounds))
        feasible = {p for p in v if dot(p, low) <= eps} | set(vertices(bounds, low, eps))
        count += len(v) + len(feasible)
        costs, hard, options = [], [], []
        for x in range(1, 7):
            fees = (3, 11, 3 + x, 3 + x, 3 + x, 3 + 19 - 3 * x)
            costs.extend(dot(p, fees) for p in v)
            hard.append(max(fees))
            if max(fees) <= budget:
                options.extend(dot(p, fees) for p in feasible)
        assert report.cost == (min(costs), max(costs))
        assert report.reserve == (min(hard), max(hard))
        assert report.loss == (min(dot(p, low) for p in v), max(dot(p, high) for p in v))
        assert report.optimistic == min(options, default=None)
    print("prior boxes 32 vertex checks", count)


def s1(p):
    return (Cell("all", p, p), Cell("closed", 1 - p, 1 - p, 0))


def s2(p, pos=None):
    rows = [Cell("all", p, p), Cell("closed", F(3, 4) - p, F(3, 4) - p, 0)]
    for i in range(1, 5):
        mass = F(1, 16) if pos is None else F(int(pos == i), 4)
        rows.append(Cell(f"w{i}", mass, mass, 1, 1))
    return tuple(rows)


def screen(q, rows, **params):
    kwargs = {"budget": 900000000, "k": 1, "tolerance": 0, "s0_guaranteed": True}
    kwargs.update(params)
    return assess(q, "S1" if len(rows) == 2 else "S2", rows, **kwargs)


def examples():
    for q in (STATIC, WAVE):
        d, s, g, h = q.direct, q.singles, q.s1, q.s2
        a, b = singleton(q, curve_error=1)
        assert padding_excluded(q, curve_error=1)
        assert not padding_excluded(WAVE)
        print("conditional x", a, b, "y", s - 3 * b, s - 3 * a, "reserve", g + d, h + d)
        print(
            "break-even",
            f"{1 - g / d:.8f}",
            f"{1 - (h + s / 16) / d:.8f}",
            f"{(h - g + s / 16) / d:.8f}",
        )
        t1 = screen(q, s1(F(734, 1000)))
        t2 = screen(q, s2(F(655, 1000)))
        assert t1.status == t2.status == ("GROUP" if q == STATIC else "DIRECT")
        assert t1.cost == (g + F(734, 1000) * d,) * 2
        assert t2.cost == (h + F(655, 1000) * d + F(s, 16),) * 2
        interval = (Cell("all", F(733, 1000), F(736, 1000)), Cell("closed", 0, 1, 0))
        assert screen(q, interval).status == t1.status
        assert screen(q, (Cell("all", 0, 1), Cell("closed", 0, 1))).status == "NEED_INFO"
        assert screen(q, s2(0), budget=q.direct + q.s2, curve_error=1).status == "GROUP"
        v1 = screen(q, s1(F(7146, 10000)))
        v2 = screen(q, s2(F(635, 1000)))
        assert v1.status == v2.status == "GROUP"
        diff = v1.cost[0] - v2.cost[0]
        assert (diff > 0) == (q == STATIC)
        print("gate vs direct", t1.status, t2.status, "other prior S1-S2", f"{float(diff):.6f}")
        assert screen(q, s1(0), budget=d + g - 1).status == "DIRECT"
        assert screen(q, s1(0), budget=d + g).status == "GROUP"
        assert screen(q, s1(0), coverage="reference").cost == (d + g,) * 2
        assert screen(q, s2(0), coverage="direct").cost == (d + h,) * 2
        assert screen(q, s2(0), s0_guaranteed=False).status == "NEED_SUPPORT"
        assert screen(q, s2(0), budget=d - 1).status == "NO_BUDGET"
    p = F(65165, 100000)
    first, last = (screen(WAVE, s2(p, i), curve_error=1) for i in (1, 4))
    assert first.status == "GROUP" and last.status == "DIRECT"
    assert screen(WAVE, s2(p, 1)).status == "NEED_INFO"
    print("same all and single mass w1/w4", first.status, last.status)
    gate = (Cell("closed", 0, 1, 1), Cell("all", 0, 1))
    t = screen(WAVE, gate, tolerance=F(1, 4))
    assert t.cost[0] < WAVE.direct and t.loss[0] == 0
    assert t.optimistic == WAVE.s1 + F(3, 4) * WAVE.direct and t.status == "DIRECT"
    print("joint constraint", t.status, "optimistic", t.optimistic)
    # The same event and truth marginals with two opposite couplings.
    for hit in (0, 1):
        rows = s2(0, 1)
        rows = (
            rows[0],
            Cell("closed", F(3, 4), F(3, 4), 1),
            Cell("w1", F(1, 4), F(1, 4), 1, hit),
            *rows[3:],
        )
        t = screen(WAVE, rows, tolerance=F(3, 4))
        assert t.loss == (1 - F(hit, 4),) * 2
        assert t.status == ("GROUP" if hit else "DIRECT")
    for bad in (s1(F(6, 5)), s2(0)[:-1], (Cell("closed", 0, 1, 3, 1), Cell("all", 0, 1))):
        try:
            screen(WAVE, bad)
        except ValueError:
            pass
        else:
            raise AssertionError(bad)


def synthetic_prices():
    # Two *synthetic* tariffs agree on all five wave aggregates and lengths.
    q = WAVE
    p = F(651608, 10**6)
    assert screen(q, s2(p, 4), curve_error=1).status == "NEED_INFO"
    for x in (170136000, 170137200):
        y = q.singles - 3 * x
        c = (F(q.s1 - x, 106) - F(y - x, 4)) / 102
        b = F(y - x, 4) - 4426 * c
        a = x - 2211 * b - 2211**2 * c
        assert min(a, b, c) > 0 and a + 2317 * b + 2317**2 * c == q.s1
        assert a + 2215 * b + 2215**2 * c == y
        m = (q.direct // 4,) * 3 + (q.direct - 3 * (q.direct // 4),)
        gap = (q.split_lower - q.direct) // 4
        prices = tuple(
            (fee, base + gap, base + gap, base) for fee, base in zip((x, x, x, y), m, strict=True)
        )
        assert direct(prices, 15).cost == q.direct
        assert direct(tuple(r[:3] for r in prices), 15).cost == q.split_lower
        assert min(r[0] - r[3] for r in prices) >= gap
        assert direct(prices, 8, pad=True).cost == y
        t = screen(q, s2(p, 4), short_fee=x, curve_error=1)
        assert t.status == ("DIRECT" if x == 170136000 else "GROUP")
        print("synthetic width-1 tariff", t.status, "S2-D", t.cost[0] - q.direct)


if __name__ == "__main__":
    partitions()
    boxes()
    examples()
    synthetic_prices()
