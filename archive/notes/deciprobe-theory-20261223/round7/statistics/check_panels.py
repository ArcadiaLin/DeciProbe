"""Independent checks of the LIMIT-1 calibration channels and closed-gate caveat."""

from collections import Counter
from fractions import Fraction as F
from functools import cache
from itertools import combinations, permutations, product

from panels import (
    FEES,
    KEYS,
    detection,
    dispatch,
    execute,
    frontier,
    population,
    ticket,
    upgrade_delta,
)
from receipts import analyze, tv, width


def oracle_paths():
    """Enumerate ordered prefixes through every discriminating row, no memoized planning."""

    # Rebuild the law from the four elements and three candidate sets.
    def positives(j):
        return 1 << (3 + j)

    universe = [positives(j) for j in range(4)]
    bits = (3, 5, 9)
    middle = [
        (1 << 7) + positives(j) + sum((1 << i) for i, v in enumerate(bits) if (v >> u) & 1)
        for j, u in product(range(4), repeat=2)
    ]
    all_rows = universe + middle + [(1 << 7) + 7] * 2
    assert Counter(all_rows) == Counter(
        sum(v << i for i, v in enumerate(row)) for row in population(True)
    )
    best = {}
    examined = 0
    # Last payment must be the third ordinary column. Earlier observations follow a
    # possible middle row; every such prefix remains possible under both laws.
    for n in range(3, 9):
        for extra in combinations(range(3, 8), n - 3):
            fee = 6 + sum(FEES[i] for i in extra)
            for last in range(3):
                other = tuple(i for i in range(3) if i != last) + extra
                for prefix in permutations(other):
                    keys = prefix + (last,)
                    mask = 0
                    counts = [0] * 16
                    for idx in keys:
                        sizes = Counter(row & mask for row in all_rows)
                        for j, row in enumerate(middle):
                            counts[j] += sizes[row & mask] * FEES[idx]
                        mask |= 1 << idx
                    examined += len(middle)
                    best[fee] = min(min(counts), best.get(fee, 1000))
    return examined, best


def panel():
    rows = population(True), population(False)
    d = F(1, 22), -F(3, 22)
    # Check both utility contrasts directly, including the lost fallback scan.
    for dist, val in zip(rows, d, strict=True):
        fixed = sum(any(row[3:7]) for row in dist)
        probed = sum(any(row[:3] if row[7] else row[3:6]) for row in dist)
        assert fixed == 20 and F(probed - fixed, 22) == val
        # Direct observation of the high-score all-zero event. Stop at first success.
        raw = (("Z", 1), ("A", 0), ("B", 0), ("C", None))
        paid = [dispatch(raw, 7, lambda k, s=r: s[KEYS.index(k)]) for r in dist]
        assert sum(cost for _, cost in paid) == 82
        q = F(sum(len(t) == 4 and not t[-1][1] for t, _ in paid), sum(t[0][1] for t, _ in paid))
        s = F(sum(sum(r[:3]) % 2 for r in dist), 22)
        assert q == (9 - 11 * s) / 36 and val == s / 4 - F(7, 44)
        assert val == F(5, 22) - F(sum(not any(r[:3]) for r in dist), 22)
        assert sum(4 + 2 * (r[0] != r[1]) for r in dist) == 104
    count = 0
    for mask in range(256):
        c = ticket(rows, lambda x, m=mask: tuple(v for i, v in enumerate(x) if m >> i & 1))
        assert tv(*c.rows) == (F(8, 11) if mask & 7 == 7 else 0)
        count += 1
    # The same exact law for the screening marker, opposite informative receipts.
    disc = ticket(rows, lambda x: 2 if x[0] == x[1] else 1 - x[2])
    assert tv(*disc.rows) == F(4, 11)
    assert disc.rows[0][1] == disc.rows[1][0] == F(4, 11)
    odd = ticket(rows, lambda x: sum(x[:3]) % 2)
    assert odd.rows[0][1] == F(18, 22) and odd.rows[1][1] == F(2, 22)
    score = analyze(d, [odd])
    assert score.regret == score.diameter == 0
    assert score.residual == (-F(7, 44),) * 2 and width(score.scores[0]) == F(1, 4)
    print("T150 subsets", count, "parity score", score.scores[0], "intercept", score.residual[0])


def tickets():
    rows = population(True), population(False)
    count, optimal = oracle_paths()
    checked = 0
    for b in range(16):
        sol = detection(b)
        if b < 6:
            assert sol is None
            continue
        price, path = sol
        assert price == F(min(fee for k, fee in optimal.items() if k <= b), 22)
        assert price == (F(36, 11) if b <= 7 else F(30, 11))

        def one(row, path=path, b=b):
            return dispatch(path, b, lambda key: row[KEYS.index(key)])

        for dist in rows:
            assert sum(one(row)[1] for row in dist) == 22 * price
        ch = ticket(rows, lambda row: one(row)[0])
        assert tv(*ch.rows) == (F(2, 11) if b <= 7 else F(1, 22))
        checked += 1
    print("T150 ordered path witnesses", count, "caps", checked, "fees", F(36, 11), F(30, 11))


def coverage(cap):
    """Independent quota DP: reveal A,B,C on at least t of the 16 positive signed rows.

    Work only with one law, set partitions and row masks, without computing any TV.
    """
    mid = tuple(128 + (8 << j) + u for j, u in product(range(4), (1, 2, 4, 7)))
    rows = mid + tuple(8 << j for j in range(4)) + (135, 135)
    has = tuple(sum(1 << i for i, row in enumerate(rows) if row >> j & 1) for j in range(8))
    target = (1 << 16) - 1
    bad = 10_000

    @cache
    def solve(mask, known, t):
        if not t:
            return 0
        if (mask & target).bit_count() < t:
            return bad
        if known & 7 == 7:
            return 0
        spent = sum(fee for i, fee in enumerate(FEES) if known >> i & 1)
        best = bad
        for i, fee in enumerate(FEES):
            if known >> i & 1 or spent + fee > cap:
                continue
            yes, no = mask & has[i], mask & ~has[i]
            add = known | 1 << i
            low = max(0, t - (no & target).bit_count())
            high = min(t, (yes & target).bit_count())
            for k in range(low, high + 1):
                cost = fee * mask.bit_count() + solve(yes, add, k) + solve(no, add, t - k)
                best = min(best, cost)
        return best

    out = tuple(solve((1 << 22) - 1, 0, t) for t in range(17))
    solve.cache_clear()
    return out


def curves():
    cases = 0
    rows = population(True), population(False)
    for b in (5, 6, 7, 8, 15):
        answers = frontier(b)
        for t, cost in enumerate(coverage(b)):
            assert (
                min((22 * price for gain, price, _ in answers if 22 * gain >= t), default=10000)
                == cost
            )
            cases += 1
        for tv_opt, price, tree in answers:

            def one(row, policy=tree, cap=b):
                return execute(policy, cap, lambda key: row[KEYS.index(key)])

            ch = ticket(rows, lambda row: one(row)[0])
            assert tv(*ch.rows) == tv_opt
            for dist in rows:
                assert sum(one(row)[1] for row in dist) == 22 * price
        if b >= 6:
            gain, cost, _ = answers[-1]
            assert gain == F(8, 11) and cost == (6 if b == 6 else F(64, 11))
    curve = tuple((int(22 * g), int(22 * c)) for g, c, _ in answers)
    print("T150 TV quotas", cases, "full curve x22", curve)


def s1():
    # One S1 closes; only the S0 policy reads both labels before freezing.
    rows = (((0, 0), (1, 1)), ((0, 1), (1, 0)))
    gate = ticket(rows, lambda y: 0)
    first = ticket(rows, lambda y: y[0])
    last = ticket(rows, lambda y: y[1])
    pair = ticket(rows, lambda y: y)
    values = tuple(F(sum(any(y) for y in dist), 2) - F(3, 4) for dist in rows)
    assert values == (-F(1, 4), F(1, 4))
    assert analyze(values, [gate, first, last]).regret == F(1, 4)
    assert analyze(values, [pair]).regret == 0
    print("T150 closed S1 versus direct", *values)


def upgrades():
    """All proper marginals versus a single paid contrast in T127.4."""
    keys = ("X1", "X2", "X3", "Y")
    prices = (1, 2, 4, 9)
    rows = tuple(product((0, 1), repeat=4))

    def law(row, s):
        y = row[-1]
        k = sum(row[:3])
        q = F(2 + y, 5)
        return (q**k * (1 - q) ** (3 - k) + F((-1) ** (k + y) * s, 20)) / 2

    probs = tuple(tuple(law(row, s) for row in rows) for s in (1, -1))
    assert all(min(p) > 0 and sum(p) == 1 for p in probs)
    for mask in range(16):

        def encode(p, m=mask):
            counts = Counter()
            for r, prob in zip(rows, p, strict=True):
                counts[tuple(r[i] for i in range(4) if m >> i & 1)] += prob
            return counts

        assert (encode(probs[0]) == encode(probs[1])) == (mask != 15)

    def diff(r):
        a, b, c, y = r
        chosen = c if a and b else b
        return (chosen - b) * (2 * y - 1)

    # Independent exact-cost oracle. It may read Y at any step and reorder branches.
    def optimal(p):
        @cache
        def price(ids, remaining):
            if len({diff(rows[i]) for i in ids}) == 1:
                return 0
            return min(
                prices[k] * sum(p[i] for i in ids)
                + sum(
                    price(
                        tuple(i for i in ids if rows[i][k] == z),
                        tuple(j for j in remaining if j != k),
                    )
                    for z in (0, 1)
                )
                for k in remaining
            )

        value = price(tuple(range(16)), tuple(range(4)))
        price.cache_clear()
        return value

    forecasts = []
    for p in probs:
        observations = [upgrade_delta(lambda k, v=r: v[keys.index(k)]) for r in rows]
        assert all(x == diff(r) for (x, _), r in zip(observations, rows, strict=True))
        assert max(fee for _, fee in observations) == 16
        fee = sum(w * c for w, (_, c) in zip(p, observations, strict=True))
        assert optimal(p) == fee == F(103, 25)
        assert sum(w for w, (x, _) in zip(p, observations, strict=True) if x) == F(3, 25)
        forecasts.append(sum(w * x for w, (x, _) in zip(p, observations, strict=True)))
    assert forecasts == [F(13, 500), -F(37, 500)]
    print("T150 upgrade contrasts", *forecasts, "least mean", fee)


def check():
    panel()
    tickets()
    curves()
    s1()
    upgrades()
