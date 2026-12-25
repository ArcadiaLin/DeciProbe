"""T64: turn bounded linear summaries into compatible models (tiny exact problems)."""

from dataclasses import replace
from itertools import combinations, product

from control import Controller, F, choose, dot, exact


def unique(matrix):
    """Gauss-Jordan on a square augmented system; skip singular bases."""
    n = len(matrix)
    for j in range(n):
        pivot = next((i for i in range(j, n) if matrix[i][j]), None)
        if pivot is None:
            return None
        matrix[j], matrix[pivot] = matrix[pivot], matrix[j]
        x = matrix[j][j]
        matrix[j] = [a / x for a in matrix[j]]
        for i in range(n):
            if i != j:
                x = matrix[i][j]
                matrix[i] = [a - x * b for a, b in zip(matrix[i], matrix[j])]
    return tuple(row[-1] for row in matrix)


def vertices(d, bounds):
    """Each triple is (component conditional means, lower, upper)."""
    rows = [(tuple(map(exact, row)), exact(lo), exact(hi)) for row, lo, hi in bounds]
    if d < 1 or any(len(row) != d or lo > hi for row, lo, hi in rows):
        raise ValueError("invalid summaries")
    result = set()
    for k in range(1, min(d, len(rows) + 1) + 1):
        for support in combinations(range(d), k):
            for active in combinations(rows, k - 1):
                for ends in product(*(sorted({lo, hi}) for _, lo, hi in active)):
                    system = [[F(1)] * (k + 1)] + [
                        [row[i] for i in support] + [v] for (row, _, _), v in zip(active, ends)
                    ]
                    x = unique(system)
                    if x is None or min(x) <= 0:
                        continue
                    w = [F(0)] * d
                    for i, v in zip(support, x):
                        w[i] = v
                    if all(lo <= dot(w, row) <= hi for row, lo, hi in rows):
                        result.add(tuple(w))
    if not result:
        raise ValueError("inconsistent summaries")
    return sorted(result)


def compatible(base, bounds):
    """Reweight the model, never delete a hard scenario."""
    v = vertices(base.h, bounds)
    atoms = [replace(w, mass=tuple(dot(p, w.mass) for p in v)) for w in base.atoms]
    return v, Controller(base.q, base.waves, atoms, complete_support=True)


def check():
    from accept import (
        HALF,
        ONE,
        Atom,
        Q,
        Query,
        bits,
        directs,
        frozen,
        rejected,
        scan_waves,
        verify,
    )

    assert len(vertices(3, [])) == 3
    assert len(vertices(3, [((1, 0, 0), Q, HALF)])) == 4
    rejected(ValueError, lambda: vertices(2, [((1, 1), 0, Q)]))
    table = []
    # Four components ordered by environment A/B, empty-group false open on/off.
    for e, rates in enumerate(((1 - Q, Q / 2, Q / 2, Q / 2), (Q / 2, HALF, HALF, HALF))):
        for flag in (1, 0):
            for y, p in bits((*rates, Q / 4, Q / 4)):
                z = directs(y, 2)
                z["group"] = frozen(y, (4, 5), any(y[4:]) or flag, 2)
                table.append(Atom(tuple(p if j == 2 * e + 1 - flag else 0 for j in range(4)), y, z))
    base = Controller(
        Query(1, (7,)), scan_waves(6, [("group", (4, 5))]), table, complete_support=True
    )
    b = F(17, 32)
    rows = [((1, 1, 0, 0), HALF, HALF), ((1, 0, 1, 0), b, b)]
    v, ctrl = compatible(base, rows)
    assert v == [(F(1, 32), F(15, 32), HALF, 0), (HALF, 0, F(1, 32), F(15, 32))]
    ideal, common = ctrl.diagnose()
    assert common is None
    dec = choose(ctrl, regret=True)
    for _, r in dec.plan.parts:
        verify(ctrl, r)
    # Independent one-slot reduction. Every route reduces to a pure triple
    # or a gate followed by a single item on open-empty and a triple on close.
    from math import prod

    outside = ((1 - Q, Q / 2, Q / 2, Q / 2), (Q / 2, HALF, HALF, HALF))
    direct = F(407, 512)
    pts = [(direct, direct)]
    for i in range(4):
        for triple in combinations(range(4), 3):

            def miss(w, i=i, triple=triple):
                return F(225, 256) * sum(
                    w[2 * e] * (1 - o[i]) + w[2 * e + 1] * prod(1 - o[j] for j in triple)
                    for e, o in enumerate(outside)
                )

            pts.append(tuple(1 - miss(w) for w in v))
    assert ideal == tuple(map(max, zip(*pts)))
    loss = [tuple(a - b for a, b in zip(ideal, point)) for point in pts]
    bound = min(max(pair) for pair in loss)
    for (a, b1), (c, d) in product(loss, repeat=2):
        if a > b1 and c < d:
            t = (d - c) / (a - b1 + d - c)
            bound = min(bound, t * a + (1 - t) * c)
    assert dec.shortfall == bound == F(5558653, 294420480)
    assert {r.policy.move: t for t, r in dec.plan.parts}["group"] == F(5504, 134775)
    print("T64 extreme optima", *ideal)
    print("T64 robust", dec.shortfall, *(f"{t}*{r.policy.move}" for t, r in dec.plan.parts))
    for p in (HALF, Q):
        r = verify(ctrl, ctrl.solve((p, 1 - p)))
        print("mixture", p, r.policy.move, r.point((p, 1 - p))[0])
    # Adding one joint moment identifies the initial T52 instance.
    _, known = compatible(base, rows + [((1, 0, 0, 0), HALF, HALF)])
    r = verify(known, known.solve(ONE))
    assert r.value == (F(26693, 32768),) and r.policy.move == "group"
    print("T64 joint moment", r.policy.move, r.value[0])


if __name__ == "__main__":
    check()
