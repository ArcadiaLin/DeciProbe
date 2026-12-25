"""Independent Bellman dual and complete adaptive purchase transcript checks."""

from fractions import Fraction as F
from functools import cache
from itertools import product
from math import prod

from screen import Caps, design, distribution, minimum


def bayes(caps, p, lo, hi, weight):
    """Full adaptive control at a dual prior. Permit deferring a marked label indefinitely."""

    @cache
    def visit(n, marked, r, s):
        balance = caps.total - n * caps.screen - r * caps.reveal
        v = min(weight * lo**s * (1 - lo) ** (r - s), (1 - weight) * hi**s * (1 - hi) ** (r - s))
        if n < caps.m and balance >= caps.screen:
            a = (1 - p) * visit(n + 1, marked, r, s) + p * visit(n + 1, marked + 1, r, s)
            v = min(v, a)
        if marked > r and r < caps.l and balance >= caps.reveal:
            v = min(v, visit(n, marked, r + 1, s) + visit(n, marked, r + 1, s + 1))
        return v

    value = visit(0, 0, 0, 0)
    visit.cache_clear()
    return value


def dual():
    count = 0
    for m, l in ((0, 0), (1, 1), (3, 2), (4, 4)):
        for p in (F(0), F(1, 4), F(2, 3), F(1)):
            for sc, rv in ((1, 2), (4, 2)):
                for lo, hi in (
                    (F(0), F(1)),
                    (F(1, 4), F(3, 4)),
                    (F(5, 8), F(7, 8)),
                    (F(2, 5), F(1)),
                ):
                    for b in range(m * sc + l * rv + 1):
                        c = Caps(m, l, sc, rv, b)
                        opt = design(c, p, lo, hi)
                        assert opt.risk == bayes(c, p, lo, hi, opt.prior_minus)
                        if lo + hi == 1:
                            rho2 = 4 * lo * (1 - lo)
                            bound = sum(x * rho2**r for r, x in enumerate(distribution(c, p)))
                            assert bound / 4 <= opt.risk and 4 * opt.risk**2 <= bound
                        count += 1
    print("T149 independent Bayes optima", count)


def one(opt, flags, labels, accept):
    c = opt.caps
    seen, asked = [], []
    q = [None]

    def screen(i):
        assert i == len(seen)
        seen.append(i)
        return flags[i]

    def reveal(i):
        assert i in seen and flags[i] and i not in asked
        asked.append(i)
        return labels[len(asked) - 1]

    def draw(limit):
        assert q[0] is None
        q[0] = limit
        return 0 if accept else limit - 1

    yes, n, r, cost = opt.run(screen, reveal, draw)
    assert (n, r) == (len(seen), len(asked))
    assert cost == c.screen * n + c.reveal * r <= c.total
    return yes, q[0]


def transcripts():
    # Simulate the public callback interface, including both sides of a randomized tie.
    cases = 0
    for b in range(16):
        c = Caps(4, 3, 2, 1, b)
        p = F(1, 3)
        opt = design(c, p, F(1, 3), F(7, 8))
        failure = [F(0), F(0)]
        for flags in product((0, 1), repeat=c.m):
            pflag = p ** sum(flags) * (1 - p) ** (c.m - sum(flags))
            for labels in product((0, 1), repeat=c.l):
                favored, limit = one(opt, flags, labels, True)
                opposed, _ = one(opt, flags, labels, False)
                if limit is not None:
                    assert favored and not opposed and limit == opt.tie.denominator
                    prob = opt.tie
                else:
                    assert favored == opposed
                    prob = F(favored)
                for i, mu in enumerate((opt.lower, opt.upper)):
                    weight = pflag * mu ** sum(labels) * (1 - mu) ** (c.l - sum(labels))
                    failure[i] += weight * ((1 - prob) if i else prob)
                cases += 1
        assert failure == [opt.risk, opt.risk]
    print("T149 complete public histories", cases)


def thresholds():
    p, lo, hi = F(4, 11), F(5, 8), F(7, 8)
    best = minimum(16, 8, 4, 2, p, lo, hi, F(1, 4))
    assert best and best.caps.total == 70
    assert minimum(16, 8, 4, 2, p, lo, hi, F(1, 5)) is None
    for b in (69, 70, 80):
        c = Caps(16, 8, 4, 2, b)
        x = design(c, p, lo, hi)
        assert x.risk == bayes(c, p, lo, hi, x.prior_minus)
        assert (x.risk <= F(1, 4)) == (b >= 70)
        assert x.risk > F(1, 5)
        print("T149 budget", b, "exact error", x.risk)


def query_local():
    """One shared execution budget. A prefix reference positive also enters the result."""
    opt = minimum(4, 1, 2, 3, F(1, 2), F(1, 4), F(3, 4), F(3, 10))
    assert opt.caps.total == 9 and opt.risk == F(9, 32)
    worlds = 0
    for theta in (F(1, 4), F(3, 4)):
        # (mass, first raw bit, second raw bit, reference)
        states = [(F(1, 2), 0, 0, 0)]
        for a in (0, 1):
            states.extend([(theta / 4, a, 1 - a, a), ((1 - theta) / 4, a, 1 - a, 1 - a)])
        total = fee = utility = last = reference = F(0)
        for rows in product(states, repeat=5):
            worlds += 1
            mass = prod(row[0] for row in rows)
            total += mass
            reference += mass * sum(row[3] for row in rows[:3])
            for coin in (0, 1):
                confirmed = []

                def screen(i, rows=rows):
                    return int(rows[i][1] != rows[i][2])

                def reveal(i, rows=rows, confirmed=confirmed):
                    confirmed.append(rows[i][3])
                    return int(rows[i][3] == rows[i][1])

                def draw(den, c=coin):
                    assert den == 2
                    return c

                choose_a, _, _, spent = opt.run(screen, reveal, draw)
                assert spent + 1 <= 10
                # The controller reads one low-tier bit. The verifier alone scores the target.
                answered = rows[4][1 if choose_a else 2]
                score = answered * (2 * rows[4][3] - 1)
                utility += mass * (sum(confirmed) + score) / 2
                last += mass * score / 2
                fee += mass * (spent + 1) / 2
        assert (total, fee, utility, last, reference) == (
            1,
            F(57, 8),
            F(63, 128),
            F(7, 128),
            F(3, 4),
        )
    print(
        "T149 shared-budget worlds", worlds, "suffix", last, "total", utility, "direct", reference
    )


def check():
    dual()
    transcripts()
    thresholds()
    query_local()
