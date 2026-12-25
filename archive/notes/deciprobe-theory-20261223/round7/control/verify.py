"""Independent decision-tree, subset and full policy checks for T155--T158."""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
from random import Random

from feedback import compare, simulate, unlimited, upper
from planning import Option, allocate, trigger
from portfolio import affine, greedy


def exhaustive(depth, direct):
    # Rebuild binary queries from integer digits, never call the constructor.
    n = 1 << depth
    signals = []
    for bits in range(1, depth + 1):
        for code in range(1, 1 << bits, 2):
            signals.append(frozenset(k for k in range(n) if k >> (depth - bits) == code))
    assert len(set(signals)) == n - 1

    @lru_cache(None)
    def solve(pool, credit, rounds):
        if not pool or credit < direct:
            return 0
        # A reference scan can appear before, between or after any purchases.
        value = max(1 + solve(pool - {j}, credit - direct, rounds) for j in pool)
        if value == len(pool) or not rounds:
            return value
        # Already bought queries are now constant and never buyable in this loop.
        menu = sorted({pool & s for s in signals if pool & s and pool - s}, key=sorted)
        for size in range(1, min(len(menu), credit - direct) + 1):
            for batch in combinations(menu, size):
                groups = {}
                for j in pool:
                    groups.setdefault(tuple(j in s for s in batch), set()).add(j)
                total = sum(solve(frozenset(g), credit - size, rounds - 1) for g in groups.values())
                value = max(value, total)
        return value

    return lambda b, r: solve(frozenset(range(n)), b, r)


def check_feedback():
    n, strict = 0, []
    for depth in range(4):
        for direct in range(1, 6):
            exact = exhaustive(depth, direct)
            for b, r in product(range(direct + 6), range(depth + 1)):
                got = exact(b, r)
                ub = upper(depth, b, direct, r)
                assert got <= ub <= unlimited(depth, b, direct)
                if r >= depth or not r:
                    assert got == ub
                if r >= depth:
                    assert got == unlimited(depth, b, direct)
                if got < ub:
                    strict.append((depth, direct, b, r, got, ub))
                n += 1
    for depth in range(1, 8):
        for a in range(depth + 1):
            for r in range(1, 1 + depth // max(1, a)):
                for k in (1, 2, 3):
                    hit, fee = simulate(depth, [a] * r, k)
                    assert fee == r * (2**a - 1)
                    assert hit == min(1 << depth, (1 << (a * r)) * k)
                    c = fee + 1
                    ub = upper(depth, k * c + fee, c, r)
                    assert hit <= ub and (k != 1 or ub == hit)
    exact = exhaustive(3, 4)
    assert tuple(exact(7, r) for r in range(4)) == (1, 4, 6, 8)
    # More than one query in a batch: counting distinct responses can be loose.
    signals = [
        tuple((j >> s) == x for j in range(16)) for s in range(4) for x in range(1, 16 >> s, 2)
    ]
    hit = 0
    for t in range(1, 9):
        for wave in combinations(signals, t):
            cells = {}
            for z in zip(*wave, strict=True):
                cells[z] = cells.get(z, 0) + 1
            hit = max(hit, sum(min(n, (10 - t) // 2) for n in cells.values()))
    assert hit == 14 < upper(4, 10, 2, 1) == 15
    # A free response can be ignored. A paid one may forgo a stronger alternative.
    d = compare(Q(2, 3), [Q(1, 2)] * 2, [[Q(3, 5), Q(2, 5)], [Q(2, 5), Q(3, 5)]])
    assert d.react == Q(1, 10) and d.acquire == -Q(1, 15)
    d = compare(Q(1, 2), [Q(1, 2)] * 2, [[1, 0], [0, 1]])
    assert d.acquire == d.react == Q(1, 2)
    print(
        "feedback trees",
        n,
        "loose at depth <=3",
        len(strict),
        "depth 4 exact/bound",
        (hit, 15),
        "round hits",
        (1, 4, 6, 8),
    )


def optimum(w, rows, k):
    n = len(rows)
    return max(
        sum(p * max(rows[j][i] for j in (0, *chosen)) for i, p in enumerate(w))
        for size in range(min(k, n - 1) + 1)
        for chosen in combinations(range(1, n), size)
    )


def verify_answer(w, rows, k, result, expected):
    got = result.value
    base = sum(p * x for p, x in zip(w, rows[0], strict=True))
    assert 0 <= len(result.installed) <= k
    assert not set(result.dispatch) - {0, *result.installed}
    assert got == sum(
        p * rows[j][i] for i, (p, j) in enumerate(zip(w, result.dispatch, strict=True))
    )
    assert base <= got <= expected <= result.upper
    if k:
        assert (expected - got) <= (1 - Q(1, k)) ** k * (expected - base)
    else:
        assert got == base == expected


def check_portfolio():
    rng = Random(7157)
    trials = 0
    for _ in range(280):
        n, m = rng.randrange(1, 10), rng.randrange(1, 8)
        weights = [rng.randrange(0, 5) for i in range(n)]
        weights[0] += 1
        w = tuple(Q(x, sum(weights)) for x in weights)
        beliefs = tuple(Q(rng.randrange(7), 6) for i in range(n))
        lines = [(rng.randrange(-6, 7), rng.randrange(-6, 7)) for _ in range(m)]
        rows = [[a + (b - a) * z for z in beliefs] for a, b in lines]
        proxy = tuple(Q(int(2 * z), 2) for z in beliefs)
        slopes = [b - a for a, b in lines]
        radius = (max(slopes) - min(slopes)) * sum(
            p * abs(x - z) for p, x, z in zip(w, beliefs, proxy, strict=True)
        )
        arbitrary = [[rng.randrange(-8, 9) for i in range(n)] for j in range(m)]
        for k in sorted({0, 1, 2, 3, m + 1}):
            result = affine(w, beliefs, lines, k)
            want = optimum(w, rows, k)
            verify_answer(w, rows, k, result, want)
            assert result.value == want == result.upper
            plan = affine(w, proxy, lines, k)
            actual = sum(w[i] * rows[j][i] for i, j in enumerate(plan.dispatch))
            assert 0 <= want - actual <= radius
            result = greedy(w, arbitrary, k)
            verify_answer(w, arbitrary, k, result, optimum(w, arbitrary, k))
            trials += 1
    w = [Q(1, 6)] * 6
    rows = [[0] * 6, [1, 1, 0, 1, 1, 0], [1, 1, 1, 0, 0, 0], [0, 0, 0, 1, 1, 1]]
    g = greedy(w, rows, 2)
    assert g.value == Q(5, 6) < optimum(w, rows, 2) == 1
    # The winner alternates A B A. Two fixed intervals cannot achieve a gain of 1.
    rows = [[0] * 3, [1, 0, 1], [0, 1, 0]]
    assert optimum([Q(1, 3)] * 3, rows, 2) == 1
    assert (
        max(
            sum(rows[j][i] for i, j in enumerate(seq))
            for seq in product(range(3), repeat=3)
            if len(set(seq)) <= 2 and (seq[0] == seq[1] or seq[1] == seq[2])
        )
        == 2
    )
    print("feedback portfolios", trials, "affine and arbitrary each, greedy gap", 1 - g.value)


def whole_plans(rows, node):
    # Intentionally no budget or local pruning. List complete contingent policies.
    for a in rows[node]:
        if not a.successors:
            yield a.ticks, a.shortfall, a.shortfall
            continue
        for rest in product(*(whole_plans(rows, j) for j, _ in a.successors)):
            charge = max(
                [a.ticks]
                + [r[0] + (a.spent[i] if a.spent else a.ticks) for i, r in enumerate(rest)]
            )
            adversarial = a.shortfall + max(r[1] for r in rest)
            expected = a.shortfall + sum(
                r[2] * item[1] for item, r in zip(a.successors, rest, strict=True)
            )
            yield charge, adversarial, expected


def check_allocation():
    rng = Random(7158)
    cases = 0
    for _ in range(160):

        def choices(children=()):
            options = []
            for t in range(3):
                c = rng.randrange(4)
                paid = tuple(rng.randrange(c + 1) for _ in children) if t else ()
                options.append(Option(c, rng.randrange(8), children, paid))
            return tuple(options)

        p, q = Q(rng.randrange(5), 4), Q(rng.randrange(5), 4)
        rows = [
            choices(),
            choices(),
            choices(((0, p), (1, 1 - p))),
            (Option(0, 3, ((0, q), (2, 1 - q))), Option(2, 1, ((2, q), (1, 1 - q))), Option(6, 0)),
        ]
        brute = list(whole_plans(rows, 3))
        for b, worst in product(range(10), (False, True)):
            want = min((r[1 if worst else 2] for r in brute if r[0] <= b), default=None)
            opt = allocate(rows, b, worst=worst)
            assert want == opt.bound
            if want is not None:

                def walk(i, remaining, rows=rows, opt=opt, worst=worst):
                    a = rows[i][opt.decision[i, remaining]]
                    assert remaining >= a.ticks
                    result = [
                        (p, walk(j, remaining - (a.spent[t] if a.spent else a.ticks)))
                        for t, (j, p) in enumerate(a.successors)
                    ]
                    return a.shortfall + (
                        max((x for p, x in result), default=0)
                        if worst
                        else sum(p * x for p, x in result)
                    )

                assert walk(3, b) == want
            cases += 1
    # Root fast loss 4; rare second event loss 12. Pay one credit at one event only.
    children = ((0, Q(1, 10)), (1, Q(9, 10)))
    rows = [
        (Option(0, 12), Option(1, 0)),
        (Option(0, 0),),
        (Option(0, 4, children), Option(1, 0, children)),
    ]
    assert allocate(rows, 1).bound == 4
    assert allocate(rows, 1, worst=False).bound == Q(6, 5)
    assert allocate(rows, 1).decision[2, 1] == 0 != allocate(rows, 1, worst=False).decision[2, 1]
    hard = [(Option(1, 0),), (Option(0, 0),), (Option(0, 0, ((0, 0), (1, 1))),)]
    assert allocate(hard, 0, worst=False).bound is None
    assert trigger("x", {"y": (-1, 1)}, 1) == ("retain", "x", 1)
    assert trigger("x", {"y": (-1, 1)}) == ("unresolved", "x", 1)
    assert trigger("x", {"y": (3, 4), "z": (1, 5)}, witnesses=["y"]) == ("improve", "y", 2)
    assert trigger("x", {"unbuilt": (3, 4)}) == ("unresolved", "x", 4)
    assert trigger("x", {}, omitted_upper=7) == ("unresolved", "x", 7)
    branches = ((0, Q(1, 2)), (0, Q(1, 2)))
    later = (Option(0, 1), Option(1, 0))
    assert allocate([later, (Option(1, 0, branches),)], 1, worst=False).bound == 1
    assert allocate([later, (Option(1, 0, branches, (0, 1)),)], 1, worst=False).bound == Q(1, 2)
    assert allocate([later, (Option(1, 0, ((0, None), (0, None)), (0, 1)),)], 1).bound == 1
    for invalid in (
        lambda: compare(float("nan"), [1], [[0]]),
        lambda: allocate([later, (Option(1, 0, branches, (2, 1)),)], 1),
        lambda: allocate([later, (Option(1, 0, ((0, None),)),)], 1, worst=False),
    ):
        try:
            invalid()
        except (TypeError, ValueError):
            continue
        raise AssertionError("invalid input was accepted")
    print("planning policies", cases, "hard support and paired triggers checked")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_feedback()
    check_portfolio()
    check_allocation()
