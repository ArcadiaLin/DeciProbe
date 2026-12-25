"""T114. Synthetic independent cut-set enumeration and arithmetic witnesses."""

from fractions import Fraction as F
from itertools import combinations, pairwise, product
from random import Random

from .tiling import Edge, solve


def _all(n, edges, budget):
    """Choose all internal cuts, then one physical tag per resulting interval."""
    if not n:
        return {(F(0), F(0))}
    points = set()
    for flags in product((0, 1), repeat=n - 1):
        cuts = [0] + [i for i, b in enumerate(flags, 1) if b] + [n]
        menus = [[e for e in edges if e.start == i and e.end == j] for i, j in pairwise(cuts)]
        for path in product(*menus):
            if sum(e.hold for e in path) <= budget:
                points.add((sum(e.loss for e in path), sum(e.cost for e in path)))
    return points


def _best(points, eps, coin):
    costs = [c for x, c in points if x <= eps]
    if coin:
        for a, b in combinations(points, 2):
            (x, c), (y, d) = sorted((a, b))
            if x < eps < y:
                costs.append(((eps - x) * d + (y - eps) * c) / (y - x))
    return min(costs, default=None)


def _audit(n, edges, budget, eps, coin, limit, points, ideal):
    a = solve(n, iter(edges), budget, eps, randomize=coin, limit=limit)
    assert type(a.generated) is int and a.generated >= 0
    assert limit is None or a.generated <= limit
    if not points:
        assert a.status == "HARD_INFEASIBLE"
    elif ideal is None:
        assert a.status in ("PROMISE_CONFLICT", "UNRESOLVED")
    else:
        assert a.status in ("OPTIMAL", "FEASIBLE", "UNRESOLVED")
        assert type(a.lower) is F and 0 <= a.lower <= ideal
    if limit is None or a.generated < limit:
        assert a.status not in ("FEASIBLE", "UNRESOLVED")
    if not a.parts:
        assert a.upper is a.loss is None
        assert a.status in ("HARD_INFEASIBLE", "PROMISE_CONFLICT", "UNRESOLVED")
        if a.status == "UNRESOLVED":
            assert type(a.lower) is F and a.lower >= 0
        else:
            assert a.lower is None
        return
    assert ideal is not None
    assert a.status in ("OPTIMAL", "FEASIBLE")
    assert a.upper >= ideal and type(a.upper) is type(a.loss) is F
    assert (a.lower == a.upper) == (a.status == "OPTIMAL")
    assert 1 <= len(a.parts) <= 1 + int(coin)
    assert sum(w for w, _ in a.parts) == 1
    cost = loss = 0
    for w, path in a.parts:
        assert type(w) is F and w > 0 and type(path) is tuple
        j = h = 0
        for e in path:
            assert e in edges and e.start == j
            j = e.end
            h += e.hold
            cost += w * e.cost
            loss += w * e.loss
        assert j == n and h <= budget
    assert cost == a.upper and loss == a.loss <= eps


def parity():
    rng = Random(114)
    checks = 0
    for t in range(360):
        n = t % 7
        edges = []
        for i in range(n):
            for j in range(i + 1, n + 1):
                for _ in range(rng.choice((0, 0, 1, 1, 2, 3))):
                    h = rng.randrange(6)
                    c = h * F(rng.randrange(8), 7)
                    l = F(rng.randrange(7), rng.randrange(1, 6))
                    edges.append(Edge(i, j, str(len(edges)), h, c, l))
        rng.shuffle(edges)
        budget, eps = rng.randrange(11), F(rng.randrange(11), 3)
        points = _all(n, edges, budget)
        for coin in (False, True):
            ideal = _best(points, eps, coin)
            for limit in (None, 0, 1, 4, 9):
                _audit(n, edges, budget, eps, coin, limit, points, ideal)
                checks += 1
    # Force a dense set of cost/quality exchanges, including interval shortcuts.
    for _ in range(120):
        edges = []
        n = 3
        for i in range(n):
            h = rng.randrange(2, 5)
            edges.extend(
                (
                    Edge(i, i + 1, f"a{i}", h, F(9 * h, 10), 0),
                    Edge(
                        i,
                        i + 1,
                        f"b{i}",
                        rng.randrange(1, 4),
                        F(rng.randrange(1, 8), 8),
                        F(rng.randrange(1, 7), 3),
                    ),
                    Edge(i, i + 1, f"c{i}", rng.randrange(1, 4), 0, rng.randrange(3, 7)),
                )
            )
            if i < n - 1:
                edges.append(
                    Edge(
                        i,
                        i + 2,
                        f"d{i}",
                        rng.randrange(2, 7),
                        F(rng.randrange(1, 8), 4),
                        rng.randrange(6),
                    )
                )
        budget, eps = rng.randrange(4, 12), F(rng.randrange(1, 25), 4)
        points = _all(n, edges, budget)
        for coin in (False, True):
            ideal = _best(points, eps, coin)
            for limit in (None, 0, 3, 11, 19):
                _audit(n, edges, budget, eps, coin, limit, points, ideal)
                checks += 1
    print("seed 114, cut-set and pair comparisons", checks)


def unsupported(start):
    return tuple(
        Edge(start, start + 1, k, 8, c, l) for k, c, l in (("a", 8, 0), ("b", 5, 1), ("c", 0, 2))
    )


def cases():
    e = unsupported(0)
    d = solve(1, e, 8, 1, randomize=False)
    z = solve(1, e, 8, 1, randomize=True)
    a = solve(1, e, 8, 1, randomize=False, limit=0)
    assert (a.status, a.generated, a.lower, a.upper, a.loss) == ("FEASIBLE", 0, 4, 8, 0)
    assert (d.upper, z.upper, z.loss, d.generated) == (5, 4, 1, 3)
    assert d.parts == ((1, (e[1],)),)
    print("unsupported pure", d.upper, "lottery", z.upper, "zero-limit pure", a.lower, a.upper)

    # A zero-loss path may differ from the minimum-hold path.
    h = (Edge(0, 1, "a", 2, 2, 0), Edge(0, 1, "b", 4, 0, 2))
    ok = solve(1, h, 3, 1, randomize=True)
    assert ok.upper == 2 and len(ok.parts) == 1
    revised = (h[0], Edge(0, 1, "b", 1, 0, 2))
    assert solve(1, revised, 2, 0, randomize=True, limit=0).upper == 2
    assert solve(1, h, 1, 1, randomize=True, limit=0).status == "HARD_INFEASIBLE"
    print("mean reserve admits cost 1, pathwise cost", ok.upper)

    h = tuple(
        Edge(i, i + 1, f"{i}/{h}", h, c, l) for i in range(2) for h, c, l in ((1, 1, 2), (3, 0, 0))
    )
    for coin in (False, True):
        for eps in (1, 2):
            a = solve(2, h, 4, eps, randomize=coin, limit=0)
            assert a.status == "UNRESOLVED" and a.lower == 1
            b = solve(2, h, 4, eps, randomize=coin)
            assert b.status == ("OPTIMAL" if eps == 2 else "PROMISE_CONFLICT")
            if eps == 2:
                assert b.upper == 1
    print("zero-limit lower 1, unresolved, complete eps=1 conflict, eps=2 optimum 1")

    # Reserve must remain a prefix coordinate even when cost and loss look worse.
    overlap = (
        Edge(0, 1, "a", 3, 0, 0),
        Edge(0, 1, "b", 1, 1, 1),
        Edge(1, 2, "c", 3, 0, 0),
        Edge(1, 2, "d", 1, 1, 5),
    )
    b = solve(2, overlap, 4, 1, randomize=False)
    assert b.parts == ((1, (overlap[1], overlap[2])),)
    assert b.upper == 1 and b.loss == 1

    den = (1 << 521) - 1
    x = F(1, den)
    tiny = (Edge(0, 1, "a", 1, 1, 0), Edge(0, 1, "b", 1, 0, x + x * x))
    z = solve(1, tiny, 1, x, randomize=True)
    assert z.upper == F(1, den + 1) and z.loss == x
    assert solve(1, tiny, 1, x, randomize=False).upper == 1
    print("reserve-sensitive prefix and 521-bit denominator verified")


def reject():
    a = Edge(0, 1, "a", 1, 1, 0)
    bad = (
        lambda: Edge(1, 1, "a", 0, 0, 0),
        lambda: Edge(0, 1, "", 1, 0, 0),
        lambda: Edge(0, 1, "a", 1, 2, 0),
        lambda: Edge(0, 1, "a", 1, 0.5, 0),
        lambda: Edge(0, 1, "a", 1, 1, -1),
        lambda: solve(1, (a, a), 0, 0, randomize=False),
        lambda: solve(0, (a,), 1, 0, randomize=False),
        lambda: solve(1, (a,), True, 0, randomize=False),
        lambda: solve(1, (a,), 1, 0, randomize=1),
        lambda: solve(1, (a,), 1, 0, randomize=False, limit=-1),
    )
    for f in bad:
        try:
            f()
        except ValueError:
            continue
        raise AssertionError("bad input accepted")


def chain():
    n = 20000
    edges = tuple(Edge(i, i + 1, str(i), 1, 1, 0) for i in range(n - 1)) + unsupported(n - 1)
    a = solve(n, edges, n + 7, 1, randomize=False)
    assert a.status == "OPTIMAL" and a.generated == n + 2 and a.upper == n + 4
    assert len(a.parts[0][1]) == n
    print("chain", n, "attempts", a.generated, "cost", a.upper)


if __name__ == "__main__":
    parity()
    cases()
    reject()
    chain()
