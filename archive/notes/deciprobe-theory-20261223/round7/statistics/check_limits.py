"""Independent low-dimensional vertex, allocation, and paid-label checks."""

from fractions import Fraction as F
from itertools import combinations, product
from math import comb

from allocation import allocation, plan, request
from receipts import Channel, analyze, dot, interval, minimum_fee, tv, width


def rejects(fn, *args):
    try:
        fn(*args)
    except (ValueError, TypeError):
        return
    raise AssertionError("invalid input accepted")


def solve_tight(rows):
    # Independent small-polytope oracle using equality bases, no simplex pivots.
    a = [list(map(F, co)) + [F(rhs)] for co, rhs in rows]
    n = len(a)
    for k in range(n):
        pick = next((i for i in range(k, n) if a[i][k]), None)
        if pick is None:
            return None
        a[k], a[pick] = a[pick], a[k]
        a[k] = [value / a[k][k] for value in a[k]]
        for j in range(n):
            if j != k and a[j][k]:
                a[j] = [x - a[j][k] * y for x, y in zip(a[j], a[k], strict=True)]
    return tuple(row[-1] for row in a)


def vertex_values(d, channels, reports=None):
    h = len(d) - 1
    one = [([-int(i == j) for i in range(h)], 0) for j in range(h)] + [([1] * h, 1)]
    if reports is None:
        n = h * 2 + 1
        rows = [(row + [0] * (h + 1), b) for row, b in one] + [
            ([0] * h + row + [0], b) for row, b in one
        ]
        gain = [x - d[-1] for x in d[:-1]]
        rows.extend([([-x for x in gain] + [0] * h + [1], d[-1]), ([0] * h + gain + [1], -d[-1])])
    else:
        n = h
        rows = one[:]
    for j, c in enumerate(channels):
        for event in product((0, 1), repeat=c.size):
            if min(event) == max(event):
                continue
            law = [sum(x for x, active in zip(row, event, strict=True) if active) for row in c.rows]
            a = [x - law[-1] for x in law[:-1]]
            if reports is None:
                rows.append((a + [-x for x in a] + [0], 2 * c.radius))
            else:
                rows.append((a, c.radius + dot(event, reports[j]) - law[-1]))

    def mean(y):
        return dot(y, d[:-1]) + (1 - sum(y)) * d[-1]

    wins = []
    for subset in combinations(rows, n):
        x = solve_tight(subset)
        if x is not None and all(dot(co, x) <= b for co, b in rows):
            if reports is None:
                wins.append((mean(x[:h]) - mean(x[h : 2 * h]), x[-1]))
            else:
                wins.append(mean(x))
    if reports is None:
        return max(s[0] for s in wins), max(F(0), max(s[1] for s in wins))
    return min(wins), max(wins)


def binary(q, radius=0):
    return Channel(tuple((x, 1 - x) for x in q), radius)


def scopes():
    cases = 0
    values = (F(0), F(1, 4), F(1, 2), F(1))
    for a, b, e in product(values, repeat=3):
        c = binary((a, b), e)
        for d in ((1, -3), (1, -1), (4, 0), (-3, -1), (4, 4)):
            sol = analyze(d, [c])
            span = F(1) if a == b else min(1, 2 * e / abs(a - b))
            assert sol.diameter == width(d) * span
            assert sol.regret == max(0, min(sol.diameter / 2, max(d), -min(d)))
            for u, v in (sol.witness, sol.opposing):
                center = tuple((x + y) / 2 for x, y in zip(c.law(u), c.law(v), strict=True))
                lo, hi = interval(d, [c], [center])
                assert lo <= dot(d, v) and dot(d, u) <= hi
                assert hi - lo <= sol.diameter
                assert max(0, min(hi, -lo)) <= sol.regret
            cases += 1
    checks = 0
    d = (1, -1, 0)
    for p in ((0, 1, 0), (1, F(1, 2), F(1, 3))):
        for e in (0, F(1, 10), F(1, 2)):
            channels = (binary(p, e), binary((1, 0, 0), e))
            sol = analyze(d, channels)
            assert (sol.diameter, sol.regret) == vertex_values(d, channels)
            for u, v in (sol.witness, sol.opposing):
                assert all(tv(c.law(u), c.law(v)) <= 2 * e for c in channels)
            for mix in ((F(1, 3),) * 3, (1, 0, 0), (0, F(1, 2), F(1, 2))):
                q = tuple(c.law(mix) for c in channels)
                assert interval(d, channels, q) == vertex_values(d, channels, q)
                checks += 1
    for e in (0, F(1, 13), 1):
        channels = (Channel(((1, 0, 0), (0, 1, 0), (0, 0, 1)), e),)
        sol = analyze(d, channels)
        assert (sol.diameter, sol.regret) == vertex_values(d, channels)
        checks += 1
    x, y = binary((1, 0, 0)), binary((0, 1, 0))
    levels = (((1, x),), ((4, y),))
    assert analyze(d, [x]).regret == analyze(d, [y]).regret == F(1, 3)
    prices = [minimum_fee(d, levels, r)[0] for r in (F(1), F(1, 3), F(0))]
    assert prices == [0, 1, 5] and minimum_fee(d, levels[:1]) is None
    rejects(interval, d, [x, y], [(1, 0), (1, 0)])
    rejects(Channel, ((F(1, 3),),))
    rejects(Channel, ((1.0,),))
    rejects(analyze, d, [binary((0, 1))])
    print("T147 binary", cases, "independent vertex checks", checks, "minimum fees", prices)


def witnesses():
    count = 0
    domain = range(3)
    options = [tuple(i for i in domain if mask >> i & 1) for mask in range(8)]
    for a, b, paid, truth in product(options, options, options, product((0, 1), repeat=3)):
        confirmed = {i: truth[i] for i in paid}

        def gain(ids, truth=truth):
            return sum(2 if truth[i] else -3 for i in ids)

        d = gain(a) - gain(b)
        need = sorted((set(a) ^ set(b)) - set(paid))
        scores = []
        for ix in range(max(1, len(need))):

            def draw(n, index=ix, need=need):
                assert n == len(need) > 0
                return index

            ask = request(a, b, confirmed, 2, 3, draw)
            if not need:
                assert ask.key is None
                scores.append(ask.score())
            else:
                assert ask.key == need[ix]
                scores.append(ask.score(truth[ask.key]))
        assert sum(scores) == d * len(scores)
        count += 1
    rejects(request, [0], [1], {}, 1, 1, lambda n: n)
    print("T148 paid one-label comparisons", count)


def costs():
    count = 0
    for spans in ((0, 0, 0), (1, 0, F(1, 2)), (F(1, 4), 3, 4), (2, 2, 2)):
        for fees in ((1, 1, 1), (1, 2, 4), (5, 2, 3)):
            for b in range(13):
                exact = allocation(spans, fees, b, exact=True)
                rounded = allocation(spans, fees, b)
                points = product(
                    *(
                        range(1, b // cost + 1) if w else (0,)
                        for w, cost in zip(spans, fees, strict=True)
                    )
                )

                def loss(x, spans=spans):
                    return sum(F(w) ** 2 / n for w, n in zip(spans, x, strict=True) if n)

                oracle = min(((loss(x), x) for x in points if dot(fees, x) <= b), default=None)
                if oracle is None:
                    assert exact is rounded is None
                else:
                    assert dot(fees, rounded) <= b and oracle == (loss(exact), exact)
                    assert loss(exact) <= loss(rounded)
                count += 1
    d = (1, -1, 0)
    c = (binary((1, 0, 0)), binary((0, 1, 0)))
    spec = plan(d, c, (1, 4), 20, F(1, 8))
    fuller = plan(d, c, (1, 4), 40, F(1, 8), exact=True)
    assert spec.counts == (20, 0) and spec.bias == F(1, 2)
    assert spec.read(((19, 1), (0, 0)))[0] < 0
    # The simplex relation can tighten this particular one-channel binary report.
    local = interval(d, [binary((1, 0, 0), spec.noise)], [(F(19, 20), F(1, 20))])
    assert local[0] > 0
    rejects(spec.read, ((19, 0), (0, 0)))
    print(
        "T148 allocations", count, "two prices", spec.counts, fuller.counts, "first bias", spec.bias
    )


def tails():
    # Two registered looks; independently sampled cheap and expensive sources.
    d = (1, -1, 0)
    x = binary((1, 0, 0), F(1, 20))
    y = binary((0, 1, 0), F(1, 20))
    looks = [plan(d, (x, y), (1, 1), b, F(1, 8)) for b in (10, 20)]
    assert [s.counts for s in looks] == [(5, 5), (10, 10)]
    assert looks[0].bias == F(1, 10)

    def probs(p):
        return [comb(5, i) * p**i * (1 - p) ** (5 - i) for i in range(6)]

    count = 0
    worst = F(0)
    for a in range(5):
        for b in range(5 - a):
            pa, pb = F(a, 4), F(b, 4)
            target = pa - pb
            for drift in (F(1, 20), F(-1, 20)):
                law_a = probs(max(F(0), min(F(1), pa + drift)))
                law_b = probs(max(F(0), min(F(1), pb - drift)))
                states = {(0, 0): F(1)}
                miss = F(0)
                for look in looks:
                    active = {}
                    n = look.counts[0]
                    for (i, j), p in states.items():
                        for u, v in product(range(6), repeat=2):
                            ij = (i + u, j + v)
                            active[ij] = active.get(ij, F(0)) + p * law_a[u] * law_b[v]
                    states = {}
                    for (i, j), p in active.items():
                        lo, hi = look.read(((i, n - i), (j, n - j)))
                        if not lo <= target <= hi:
                            miss += p
                        elif lo <= 0 <= hi:
                            states[(i, j)] = p
                worst = max(miss, worst)
                count += 1
    assert worst <= F(1, 4)
    print("T148 two-look laws", count, "worst miss", worst)


def check():
    scopes()
    witnesses()
    costs()
    tails()
