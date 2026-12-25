"""T82–T83. Independent exhaustive strategy tables vs finite and continuum certificates."""

from collections import Counter
from fractions import Fraction as F
from random import Random

import interior as it
from decide import Row, each
from enumerate_exact import all_points
from mesh import mesh, pure_cuts
from physical import Bill, Budget, Count, Device, Query, Request, Space, World
from search import Price


def stress(idx, rng, count):
    n = 3
    levels = 4
    probs = [(levels, levels)] + [
        tuple(rng.randint(0, levels) for _ in range(2)) for _ in range(n - 1)
    ]
    costs = [tuple(rng.randint(0, 6) for _ in range(2)) for _ in range(n)]
    floors = tuple(F(rng.randint(1, 4), 4) for i in range(2))

    def price(batch, raw, mode):
        return Bill(exec=costs[batch[0].ids[0]][int(mode)])

    actions = [
        Request(str(i), "S0", (i,), exclude=tuple(str(j) for j in range(n) if i != j))
        for i in range(n)
    ]
    worlds = []
    for j in range(2):
        for k in range(levels):
            bits = tuple(int(k < h[j]) for h in probs)
            worlds.append(
                World(
                    (F(1 - j, levels), F(j, levels)),
                    bits,
                    {str(i): (h,) for i, h in enumerate(bits)},
                    str(j),
                )
            )
    p = Space(
        Query(Budget(Bill(exec=6)), 1, (Count("direct", 1),), min_score=1, fn=0, fp=0),
        Device(0, price=price, complete=True),
        actions,
        worlds,
    )
    savings = tuple(Row(Price((0, 0), x)) for x in ((1, 0), (0, 1)))
    req = (each(p, floors),)
    points = all_points(p)
    ids = [i for i, x in enumerate(points) if all(a >= b for a, b in zip(x.value, floors))]
    exact = min(it.worst(points, floors, i, randomize=False).regret for i in ids)
    r, _, _ = pure_cuts(p, savings, req)
    assert r == exact, (idx, r, exact)
    count["pure"] += 1

    def index(x):
        return next(i for i, z in enumerate(points) if z.cost == x.cost and z.value == x.value)

    for rand in (False, True):
        L = F(0)
        U = F(6)
        for out in mesh(p, savings, req, randomize=rand, splits=2):
            assert L <= out.lower <= out.upper <= U
            L, U = out.lower, out.upper
            dist = [F(0)] * len(points)
            for coef, x in out.plan.parts:
                dist[index(x)] += coef
            w = it.worst(points, floors, dist, randomize=rand)
            assert L <= w.regret <= U, (idx, rand, L, U, w)
            it._check(points, floors, dist, rand, w)
            count["mixed certs" if rand else "pure certs"] += 1
            if not rand:
                assert L <= exact <= U


if __name__ == "__main__":
    rng = Random(20261223)
    count = Counter()
    for idx in range(60):
        stress(idx, rng, count)
    print(
        "exact pure optima",
        count["pure"],
        "pure certificates",
        count["pure certs"],
        "lottery certificates",
        count["mixed certs"],
    )
