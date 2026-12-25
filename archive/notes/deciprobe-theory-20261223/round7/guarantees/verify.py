"""Compare the bounds with independent grids, complete policies and stopping sets."""

from fractions import Fraction as Q
from itertools import product
from random import Random

from bounds import Arc, compare, extreme, local_gap, qualify, stop_reserve


def simplexes(n, total):
    if n == 1:
        yield (total,)
    else:
        for x in range(total + 1):
            for tail in simplexes(n - 1, total - x):
                yield (x, *tail)


def money(g, n):
    return tuple(g.randrange(-5, 6) for _ in range(n))


def check_extreme():
    g = Random(7160)
    cases = 0
    for n, k in product(range(1, 6), range(1, 8)):
        pool = list(simplexes(n, k))
        for _ in range(12):
            v = money(g, n)
            x = g.choice(pool)
            r = g.randrange(k + 1)
            p = tuple(Q(t, k) for t in x)
            feasible = [
                sum(a * b for a, b in zip(v, q, strict=True))
                for q in pool
                if sum(abs(a - b) for a, b in zip(q, x, strict=True)) <= 2 * r
            ]
            for high in (False, True):
                got, y = extreme(v, p, Q(r, k), high=high)
                assert sum(y) == 1 and min(y) >= 0
                assert sum(abs(a - b) for a, b in zip(p, y, strict=True)) <= Q(2 * r, k)
                assert got == Q((max if high else min)(feasible), k)
                cases += 1
    print("TV transport vs simplex enumeration", cases)


def leaf(lo, hi=None):
    return Arc((None,), (1,), 0, (lo,), (lo if hi is None else hi,))


def branch(i, j, p=Q(1, 2), tv=0, values=(0, 0)):
    return Arc((i, j), (p, 1 - p), tv, values, values)


def check_paired():
    # Two alternatives with distinct disjoint subtrees. The grid endpoints
    # span the extrema of every policy contrast by separate affinity.
    rng = Random(71601)
    count = 0
    for _ in range(24):
        lows = money(rng, 8)
        highs = [x + rng.randrange(4) for x in lows]
        rows = [
            tuple(leaf(lows[i], highs[i]) for i in pair)
            for pair in ((0, 1), (2, 3), (4, 5), (6, 7))
        ]
        disturbances = money(rng, 4)
        rows.append(
            (
                branch(0, 1, tv=Q(1, 4), values=disturbances[:2]),
                branch(2, 3, tv=Q(1, 4), values=disturbances[2:]),
            )
        )
        policy = [rng.randrange(2) for _ in range(5)]
        got = compare(rows, policy)[-1]
        j = policy[-1]
        index = j * 4 + policy[2 * j] * 2 + policy[2 * j + 1]
        worst, optimistic, conservative = 0, -1000, 1000
        for vals in product(*[sorted({x, y}) for x, y in zip(lows, highs, strict=True)]):
            for p in product((1, 3), repeat=2):
                payouts = [
                    p[a] * (vals[a * 4 + x] + disturbances[a * 2])
                    + (4 - p[a]) * (vals[a * 4 + 2 + y] + disturbances[a * 2 + 1])
                    for a, x, y in product(range(2), repeat=3)
                ]
                incumbent = payouts[index]
                worst = max(worst, max(payouts) - incumbent)
                optimistic = max(optimistic, max(payouts))
                conservative = min(conservative, incumbent)
                count += 1
        assert (got.regret, got.optimistic, got.conservative) == (
            Q(worst, 4),
            Q(optimistic, 4),
            Q(conservative, 4),
        )
    # One mandatory uncertain prefix. The common payoff must cancel.
    locked = [(leaf(0, 1),), (Arc((0,), (1,), 0, (-100,), (100,)),)]
    result = compare(locked, [0, 0])[-1]
    assert result.regret == 0 and result.optimistic - result.conservative == 201
    # If both choices always share one common number, interval re-pasting is loose.
    assert compare([(leaf(0, 1), leaf(0, 1))], [1])[0].regret == 1
    assert all(max(z, z) - z == 0 for z in (0, 1))
    print("rectangular kernels x complete route lists", count, "paired common-prefix gap", 0)


def check_local():
    rng = Random(7159)
    count = 0
    for _ in range(300):
        # Four possible fee/eligibility states after a decision. All transitions public.
        rows = []
        for i in range(7):
            children = (
                (None, None) if i < 4 else ((0, 1) if i == 4 else ((2, 3) if i == 5 else (4, 5)))
            )
            rows.append(
                tuple(
                    branch(*children, p=Q(rng.randrange(5), 4), values=money(rng, 2))
                    for _ in range(4)
                )
            )
        v, chosen, exact, losses, bounds = [], [], [], [], []
        for row in rows:
            q = [
                sum(
                    p * (r + (v[s] if s is not None else 0))
                    for p, r, s in zip(a.p, a.low, a.next_nodes, strict=True)
                )
                for a in row
            ]
            v.append(max(q))
            n = rng.randrange(1, 5)
            scores = [x + Q(rng.randrange(-4, 5), 2) for x in q[:n]]
            pick = rng.randrange(n)
            chosen.append(pick)
            loss = v[-1] - q[pick]
            losses.append(loss)
            miss = max(q[n:], default=None)
            bounds.append(local_gap(scores, [(-2, 2)] * n, pick, miss))
            assert loss <= bounds[-1] <= max(q) - max(q[:n]) + max(scores) - scores[pick] + 4
            a = row[pick]
            exact.append(
                sum(
                    p * (r + (exact[s] if s is not None else 0))
                    for p, r, s in zip(a.p, a.low, a.next_nodes, strict=True)
                )
            )
        weights = [Q(0)] * 6 + [Q(1)]
        for i in reversed(range(len(rows))):
            a = rows[i][chosen[i]]
            for p, s in zip(a.p, a.next_nodes, strict=True):
                if s is not None:
                    weights[s] += p * weights[i]
        total = sum(x * y for x, y in zip(weights, losses, strict=True))
        assert total == v[-1] - exact[-1] == compare(rows, chosen)[-1].regret
        count += 1
    assert local_gap([2, 1], [(-1, 1), (-1, 1)], 1, 6) == 6
    print("occupancy telescoping control trees", count)


def check_quality():
    rng = Random(7161)
    counts = {}
    corners = 0
    for _ in range(150):

        def interval():
            lo = rng.randrange(-4, 4)
            return lo, lo + rng.randrange(6)

        rows = [(interval(), interval(), interval()) for i in range(3)]
        result = qualify([x for x, y, z in rows], [(y, z) for x, y, z in rows])
        counts[result.status] = counts.get(result.status, 0) + 1
        certain, possible, worst = set(range(3)), set(), 0
        for flat in product(*(sorted(set(it)) for row in rows for it in row)):
            feasible = {j for j in range(3) if min(flat[3 * j + 1 : 3 * j + 3]) >= 0}
            certain &= feasible
            possible |= feasible
            j = result.winner
            if j is not None:
                assert j in feasible
                worst = max(worst, max(flat[3 * i] for i in feasible) - flat[3 * j])
            corners += 1
        assert sorted(certain) == list(result.eligible)
        assert sorted(possible) == list(result.possible)
        if certain:
            assert result.winner in certain and result.gap == worst
        elif not possible:
            assert result.status == "EMPTY_IN_MENU"
        else:
            assert result.status == "UNRESOLVED"
    assert len(counts) == 3
    for k in (1, 5, 50, 1000):
        e = Q(1, 10**6)
        p = qualify([(0, 0), (-k, -k)], [[(-e, e)], [(1, 1)]])
        assert p.winner == 1 and p.gap == k
        # A precommitted legal mixture with a slack-one policy.
        share = e / (1 + e)
        assert (1 - share) * (-e) + share == 0 and k * share < k
    print("quality boxes", counts, "corners", corners)


def check_interruptions():
    rng = Random(7162)
    total = 0
    for _ in range(90):
        local = money(rng, 7)
        # The physical path visits nodes 6, then 4/5, then 0..3.
        p = [Q(rng.randrange(1, 4), 4) for i in range(3)]
        rows = [leaf(0)] * 4 + [branch(0, 1, p[0]), branch(2, 3, p[1]), branch(4, 5, p[2])]
        want = stop_reserve(rows, local)[-1]
        losses = []
        for switches in product((0, 1), repeat=7):
            expected = 0
            for mid, last in product((0, 1), repeat=2):
                prob = (1 - p[2] if mid else p[2]) * (1 - p[mid] if last else p[mid])
                for i in (6, 4 + mid, 2 * mid + last):
                    if not switches[i]:
                        break
                    expected += prob * local[i]
            losses.append(expected)
            total += 1
        assert want == max(losses)
    rows = [leaf(0), leaf(0), branch(0, 1, Q(1, 10))]
    assert stop_reserve(rows, [4, 0, -1])[-1] == 0
    assert stop_reserve(rows, [-10, 0, 1])[-1] == 1
    rows[-1] = branch(0, 1, Q(1, 10), Q(1, 5))
    assert stop_reserve(rows, [4, 0, -1])[-1] == Q(1, 5)
    print("stopping sets vs reserve", total)


def check_rejection():
    bad = [
        lambda: extreme([0], [0], 0, high=True),
        lambda: compare([(branch(0, 0),)], [0]),
        lambda: compare([(leaf(0),)], [-1]),
        lambda: compare([(leaf(1, 0),)], [0]),
        lambda: stop_reserve([leaf(1)], []),
        lambda: qualify([(0, 1)], [[(0, 1)], []]),
        lambda: qualify([(0, 1)], [[(0.0, 1)]]),
        lambda: local_gap([0], [(2, 1)], 0),
    ]
    for f in bad:
        try:
            f()
        except (TypeError, ValueError):
            continue
        raise AssertionError("invalid certificate accepted")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_local()
    check_extreme()
    check_paired()
    check_quality()
    check_interruptions()
    check_rejection()
