"""Synthetic exact checks for T59 and T60. Run with python3 -B resources.py."""

from bisect import bisect_right
from fractions import Fraction
from functools import cache
from itertools import combinations, product
from math import floor


def minus(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def fits(x, y):
    return all(a <= b for a, b in zip(x, y, strict=True))


def capacity(costs):
    """Last coordinate counts waves. Each width uses one wave."""

    @cache
    def solve(balance):
        best = (0, ())
        for width, cost in enumerate(costs, 1):
            if fits(cost, balance):
                count, plan = solve(minus(balance, cost))
                best = max(best, (width + count, (width, *plan)))
        return best

    return solve


def admit(solve, balance, outcomes):
    """Each visible outcome supplies (charge, protected suffix, due count)."""
    if not outcomes:
        raise ValueError("Missing support")
    for charge, suffix, due in outcomes:
        left = minus(minus(balance, charge), suffix)
        if min(left) < 0 or solve(left)[0] < due:
            return False
    return True


def exact_plans(n, costs):
    """Independent exhaustive search over ordered batches of named requests."""
    spent = (0,) * len(costs[0])

    def generate(remaining, spent):
        if not remaining:
            yield spent
        for width, cost in enumerate(costs, 1):
            for batch in combinations(sorted(remaining), width):
                new = tuple(a + b for a, b in zip(spent, cost, strict=True))
                yield from generate(remaining.difference(batch), new)

    return set(generate(set(range(n)), spent))


def check_capacity():
    checked = 0
    for costs in [
        ((2, 1), (5, 1)),
        ((2, 1), (7, 1), (11, 1)),
        ((2, 1, 1), (3, 1, 1), (6, 4, 1)),
    ]:
        solve = capacity(costs)
        plans = [exact_plans(n, costs) for n in range(7)]
        ranges = (range(15),) + (range(7),) * (len(costs[0]) - 1)
        for b in product(*ranges):
            cap, witness = solve(b)
            assert cap == sum(witness)
            assert fits(
                tuple(map(sum, zip(*(costs[w - 1] for w in witness))))
                if witness
                else (0,) * len(b),
                b,
            )
            for due, ways in enumerate(plans):
                assert (due <= cap) == any(fits(cost, b) for cost in ways)
                checked += 1
    print("capacity checks", checked)


def retry_capacity(costs):
    @cache
    def solve(balance, failures):
        best = 0
        for width, cost in enumerate(costs, 1):
            if fits(cost, balance):
                room = min(
                    solve(minus(balance, cost), failures - x) - x
                    for x in range(min(width, failures) + 1)
                )
                if room >= 0:
                    best = max(best, width + room)
        return best

    return solve


def check_retries():
    costs = ((2, 1), (5, 1))
    solve = retry_capacity(costs)

    @cache
    def exact(items, b, f):
        if not items:
            return True
        for w, c in enumerate(costs, 1):
            if not fits(c, b):
                continue
            for batch in combinations(sorted(items), w):
                if all(
                    exact(items.difference(batch).union(failed), minus(b, c), f - x)
                    for x in range(min(f, w) + 1)
                    for failed in combinations(batch, x)
                ):
                    return True
        return False

    checks = 0
    for gpu, waves, f, n in product(range(11), range(4), range(3), range(6)):
        b = (gpu, waves)
        assert exact(frozenset(range(n)), b, f) == (n <= solve(b, f))
        checks += 1
    assert solve((10, 2), 0) == 4 and solve((10, 2), 1) == 2
    print("retry checks", checks, "single failure capacity", solve((10, 2), 1))


def check_admission():
    solve = capacity(((2, 1), (5, 1)))
    one = [((1, 1), (0, 0), n) for n in (2, 2)]
    both = [((1, 1), (0, 0), n) for n in (0, 4)]
    assert admit(solve, (6, 2), one)
    assert not admit(solve, (6, 2), both)
    assert not admit(solve, (5, 2), one)
    assert admit(solve, (5, 3), one)
    assert admit(solve, (6, 2), [((5, 1), (0, 0), 0), ((1, 1), (0, 0), 2)])
    assert not admit(solve, (6, 2), [((5, 1), (0, 0), 2)])
    protected = [((1, 1), (2, 1), 2)]
    assert not admit(solve, (6, 2), protected)
    assert admit(solve, (8, 3), protected)
    print("parallel gates", admit(solve, (6, 2), one), admit(solve, (6, 2), both))
    points = sorted(exact_plans(3, ((2, 1), (7, 1), (11, 1))))
    assert points == [(6, 3), (9, 2), (11, 1)]
    assert [p for p in points if fits(p, (9, 2))] == [(9, 2)]
    assert points[1][0] * 2 > points[0][0] + points[2][0]
    print("unsupported middle", points)


def interval_max(rows):
    """rows are (start, end, debt), with half-open intervals."""
    rows = sorted(rows, key=lambda row: row[1])
    ends = [e for _, e, _ in rows]
    value = [0]
    for i, (start, _, weight) in enumerate(rows):
        j = bisect_right(ends, start, hi=i)
        value.append(max(value[-1], value[j] + weight))
    return value[-1]


def check_support():
    checked = 0
    pool = [(0, 1), (0, 2), (1, 3), (2, 3), (2, 4), (3, 5), (4, 5)]
    for weights in product((0, 2, 3), repeat=len(pool)):
        rows = [(*edge, w) for edge, w in zip(pool, weights, strict=True) if w]
        exact = max(
            sum(w for _, _, w in selected)
            for n in range(len(rows) + 1)
            for selected in combinations(rows, n)
            if all(i[1] <= j[0] or j[1] <= i[0] for i, j in combinations(selected, 2))
        )
        assert interval_max(rows) == exact
        checked += 1
    print("interval checks", checked)
    half = Fraction(1, 2)
    # Probabilities of 00, 01, 10, 11. Marginals do not exclude simultaneous opening.
    for t in (0, Fraction(1, 4), half):
        p = (t, half - t, half - t, t)
        assert sum(p) == 1 and p[1] + p[3] == p[2] + p[3] == half
        assert (p[0] + p[3] == 0) == (p[3] == 0)
    # Nonnegative integer support and minimum positive atom mass.
    mu, rho = Fraction(11, 4), Fraction(1, 4)
    worst = floor(mu / rho)
    assert worst == 11 and rho * worst <= mu < rho * (worst + 1)
    # Without the atom floor, the same mean permits overspending at 12.
    prob = mu / (worst + 1)
    assert 0 < prob < rho and prob * (worst + 1) == mu
    print("atom floor", worst, "overrun without floor", prob)


if __name__ == "__main__":
    check_capacity()
    check_retries()
    check_admission()
    check_support()
