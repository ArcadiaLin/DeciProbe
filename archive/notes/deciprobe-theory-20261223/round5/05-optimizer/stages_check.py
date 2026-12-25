"""T107 independent tiny fee-history enumeration, policy audit and synthetic scale check."""

import sys
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from random import Random
from time import process_time

if __package__:
    from .stages import Event, Option, solve
else:
    from stages import Event, Option, solve


def fixed(name, c, l):
    return Option(name, (Event(c, 1, l),))


def mixed(name, c1, c2, p, l1=0, l2=0):
    return Option(name, (Event(c1, p, l1), Event(c2, 1 - p, l2)))


def _all(stages, cap):
    """Uncompressed pure trees; different fee histories with equal totals stay separate."""

    @cache
    def plans(i, b):
        if i == len(stages):
            return {(0, 0)}
        points = set()
        for op in stages[i]:
            outcomes = sorted({e.fee for e in op.events})
            if max(outcomes) > b:
                continue
            for branches in product(*(plans(i + 1, b - f) for f in outcomes)):
                suffix = dict(zip(outcomes, branches, strict=True))
                cost = loss = 0
                for e in op.events:
                    c, l = suffix[e.fee]
                    cost += e.mass * (e.fee + c)
                    loss += e.mass * (e.loss + l)
                points.add((cost, loss))
        return points

    return plans(0, cap)


def _optimum(points, eps):
    pure = min((c for c, l in points if l <= eps), default=None)
    if pure is None:
        return None, None
    best = pure
    for (c, l), (d, m) in combinations(points, 2):
        if min(l, m) < eps < max(l, m):
            v = F(eps - l, m - l)
            best = min(best, (1 - v) * c + v * d)
    return pure, best


def _audit(stages, cap, policy):
    @cache
    def follow(i, b):
        if i == len(stages):
            assert policy.reserve(i, b) == 0
            return 0, 0, 0
        name = policy.pick(i, b)
        (op,) = tuple(o for o in stages[i] if o.name == name)
        cost = loss = reserve = 0
        for e in op.events:
            assert e.fee <= b
            c, l, r = follow(i + 1, b - e.fee)
            cost += e.mass * (c + e.fee)
            loss += e.mass * (l + e.loss)
            reserve = max(reserve, r + e.fee)
        assert reserve == policy.reserve(i, b) <= b
        return cost, loss, reserve

    c, l, r = follow(0, cap)
    assert c == policy.cost and l == policy.loss
    return c, l, r


def _small():
    rng = Random(107)
    tested = gaps = 0
    for _ in range(58):
        menu = []
        for i in range(3):

            def item(label):
                c = rng.randrange(4)
                d = rng.randrange(4)
                return mixed(
                    label,
                    c,
                    d,
                    F(rng.randrange(4), 3),
                    F(rng.randrange(5), 3),
                    F(rng.randrange(5), 2),
                )

            menu.append((item("one"), item("two")))
        stages = tuple(menu)
        for cap in (4, 7, 12):
            points = _all(stages, cap)
            thresholds = {F(0), F(2), F(7)}
            if points:
                thresholds.add(min(l for c, l in points))
                thresholds.add(sum(l for c, l in points) / len(points))
            for eps in thresholds:
                pure, mix = _optimum(points, eps)
                for rand, limit in product((False, True), (0, 1, None)):
                    tested += 1
                    d = solve(stages, cap, eps, randomize=rand, limit=limit)
                    if limit is not None:
                        assert d.calls <= limit + 2
                    if not points:
                        assert not d.parts and d.status == "HARD_INFEASIBLE"
                        continue
                    assert d.minimum_loss == min(l for c, l in points)
                    if mix is None:
                        assert not d.parts and d.status == "PROMISE_CONFLICT"
                        continue
                    assert 1 <= len(d.parts) <= 1 + int(rand)
                    assert all(p > 0 for p, _ in d.parts) and sum(p for p, _ in d.parts) == 1
                    cost = loss = 0
                    for p, policy in d.parts:
                        c, l, _ = _audit(stages, cap, policy)
                        assert (c, l) in points
                        cost += p * c
                        loss += p * l
                    assert cost == d.upper and loss == d.loss <= eps
                    assert d.lower <= mix <= (mix if rand else pure) <= d.upper
                    assert d.status == ("OPTIMAL" if d.lower == d.upper else "FEASIBLE")
                    if limit is None and rand:
                        assert d.lower == d.upper == mix
                        gaps += int(mix < pure)
    print("fee-history comparisons", tested, "strict lottery gains", gaps)


def _frontier():
    stages = ((fixed("cheap", 1, 6), fixed("middle", 3, 2), fixed("accurate", 6, 0)),)
    for n in (0, 1, None):
        d = solve(stages, 6, 3, randomize=True, limit=n)
        print("extra", n, d.status, d.lower, d.upper, "calls", d.calls)
    line = (fixed("cheap", 2, 4), fixed("unsupported", 7, 1), fixed("accurate", 8, 0))
    stages = (line, line)
    pure, mix = _optimum(_all(stages, 16), 2)
    d = solve(stages, 16, 2, randomize=False)
    assert (mix, pure, d.lower, d.upper) == (13, 14, 13, 15)
    print("pure", d.status, "relaxation", mix, "true", pure, "incumbent", d.upper)
    single = solve((line,), 8, 1, randomize=False)
    assert single.parts[0][1].pick(0, 8) == "unsupported" and single.upper == 7

    # The histories (1,2) and (2,1) leave the same balance but have different masses.
    stages = (
        (mixed("a", 1, 2, F(1, 3)),),
        (mixed("b", 1, 2, F(1, 2)),),
        (fixed("low", 1, 1), fixed("high", 2, 0), fixed("extra", 3, 0)),
    )
    eps = F(2, 3)
    pure, mix = _optimum(_all(stages, 5), eps)
    d = solve(stages, 5, eps, randomize=False)
    assert pure == mix == d.lower == F(9, 2) and d.upper == F(14, 3)
    print("pure fee history", pure, "state policy", d.upper)


def _joint():
    direct = fixed("direct", 2, 1)
    high = fixed("full", 4, 0)
    first = (direct, mixed("S1", 1, 3, F(1, 2)), high)
    second = (direct, mixed("S2", 1, 3, F(1, 2)), high)
    last = (fixed("base", 1, 1), fixed("upgrade", 3, 0))
    stages = (first, second, last)
    d = solve(stages, 7, F(1, 4), randomize=False)
    (part,) = d.parts
    policy = part[1]
    assert _audit(stages, 7, policy) == (F(13, 2), F(1, 4), 7)
    assert policy.pick(0, 7) == "S1" and policy.pick(1, 4) == policy.pick(1, 6) == "S2"
    assert policy.pick(2, 1) == "base" and policy.pick(2, 3) == policy.pick(2, 5) == "upgrade"
    print("joint", d.status, "cost", d.upper, "loss", d.loss, "reserve", policy.reserve(0, 7))
    for banned in ("S1", "S2", "upgrade"):
        cut = tuple(tuple(o for o in opts if o.name != banned) for opts in stages)
        d = solve(cut, 7, F(1, 4), randomize=True)
        assert d.status == "PROMISE_CONFLICT" and _optimum(_all(cut, 7), F(1, 4)) == (None, None)
        print("without", banned, "minimum loss", d.minimum_loss)
    early = solve((last, first, second), 7, F(1, 4), randomize=True)
    assert early.minimum_loss == 1
    print("upgrade first", early.status, "minimum loss", early.minimum_loss)


def _boundaries():
    first = (mixed("first", 1, 3, F(1, 2)),)
    second = (fixed("base", 1, 1), fixed("upgrade", 3, 0))
    good = solve((first, second), 4, F(1, 2), randomize=False)
    other = (Option("first", (Event(1, F(1, 4), 0), Event(2, F(1, 2), 0), Event(3, F(1, 4), 0))),)
    bad = solve((other, second), 4, F(1, 2), randomize=False)
    assert good.minimum_loss == F(1, 2) and bad.minimum_loss == F(3, 4)
    print("equal mean and worst fee", good.status, bad.status)

    ghost = (mixed("charged", 1, 3, 1),)
    last = (fixed("need", 1, 0),)
    reject = solve((ghost, last), 3, 0, randomize=True)
    allow = solve((ghost, last), 4, 0, randomize=True)
    assert reject.status == "HARD_INFEASIBLE"
    assert _audit((ghost, last), 4, allow.parts[0][1]) == (2, 0, 4)
    print("zero mass", reject.status, "at 3, reserve", allow.minimum_reserve, "mean", allow.upper)

    # Two failure modes outside the certified hypotheses.
    anti = solve((first, first), 4, 0, randomize=True)
    assert anti.minimum_reserve == 6 and max(a + b for a, b in ((1, 3), (3, 1))) == 4
    s = ((mixed("meter", 1, 2, F(1, 2)),), (mixed("low", 1, 1, F(1, 2), 0, 1), fixed("high", 2, 0)))
    d = solve(s, 3, F(1, 4), randomize=True)
    policy = d.parts[0][1]
    actual = sum(F(1, 2) * int(policy.pick(1, 3 - x) == "low" and x == 2) for x in (1, 2))
    assert d.loss == F(1, 4) and actual == F(1, 2)
    print("dependent cost cap", anti.minimum_reserve, "vs 4, loss", d.loss, "vs", actual)


def _rejects():
    x = fixed("one", 0, 0)
    checks = (
        lambda: Event(True, 1, 0),
        lambda: Event(0, 0.5, 0),
        lambda: Event(1, 1, -1),
        lambda: Option("x", (Event(0, 0, 0),)),
        lambda: solve(((x, x),), 1, 0, randomize=True),
        lambda: solve((), 0, 0, randomize=1),
        lambda: solve((), 0, 0, randomize=False, limit=-1),
    )
    for fn in checks:
        try:
            fn()
        except (TypeError, ValueError):
            continue
        raise AssertionError("missing rejection")
    d = solve((), 0, 0, randomize=True)
    assert d.status == "OPTIMAL" and d.upper == 0 and d.parts[0][1].reserve(0, 0) == 0
    assert solve(((),), 1, 0, randomize=True).status == "HARD_INFEASIBLE"
    print("invalid inputs", len(checks), "empty boundaries 2")


def _scale():
    n = 3000
    u = 1_000_003
    line = (
        fixed("base", 2 * u, 1),
        mixed("gate", 2 * u, 4 * u, F(1, 2)),
        fixed("upgrade", 3 * u, F(1, 4)),
        fixed("direct", 4 * u, 0),
    )
    cap = (2 * n + 8) * u
    start = process_time()
    d = solve((line,) * n, cap, n - 6, randomize=True)
    cpu = process_time() - start
    assert d.status == "OPTIMAL" and d.upper == (2 * n + 6) * u and d.loss == n - 6
    assert all(z.reserve(0, cap) <= cap for p, z in d.parts)
    print(
        "scale",
        n,
        "cap",
        cap,
        "cost",
        d.upper,
        "states",
        d.states,
        "edges",
        d.transitions,
        "calls",
        d.calls,
        "parts",
        len(d.parts),
    )
    if "--time" in sys.argv:
        print(f"scale CPU seconds {cpu:.4f}")


if __name__ == "__main__":
    _small()
    _frontier()
    _joint()
    _boundaries()
    _rejects()
    _scale()
