"""T57–T58. Independent finite-world checks, Python standard library only."""

from fractions import Fraction as F
from itertools import combinations, product
from math import lcm, prod

ZERO, HALF, ONE = F(0), F(1, 2), F(1)
P, X, Y = 0, 1, 2
ITEMS = (P, X, Y)
RATES = ((HALF, F(3, 4), F(1, 4)), (HALF, F(1, 4), F(3, 4)))


def worlds(channel):
    """Hidden bits and attached tag. Integer weights have the same scale in A and B."""
    table = []
    for env, rates in enumerate(RATES):
        for bits in product(range(2), repeat=3):
            mass = prod(p if b else 1 - p for b, p in zip(bits, rates))
            for z, w in enumerate(channel[bits[P]][env]):
                if w:
                    table.append((env, bits, z, mass * w))
    scale = lcm(*(w.denominator for *_, w in table))
    rows = [(e, b, z, int(w * scale)) for e, b, z, w in table]
    assert all(sum(w for e, *_, w in rows if e == i) == scale for i in (0, 1))
    return scale, rows


def policies(channel, k):
    """Enumerate all stop/scan decisions per observable cell, even after saturation."""
    scale, rows = worlds(channel)
    values = {None: {(ZERO, ZERO)}}
    shared = {}
    for first in ITEMS:
        cells = {}
        for e, bits, z, w in rows:
            obs = bits[first], z if first == P else None
            cell = cells.setdefault(obs, {})
            for nxt in (None, *ITEMS):
                if nxt == first:
                    continue
                payoff = min(k, bits[first] + (bits[nxt] if nxt is not None else 0))
                cell.setdefault(nxt, [0, 0])[e] += w * payoff
        # Local support test versus explicit enumeration of complete strategies.
        shared[first] = all(
            any(
                all(v[e] == max(u[e] for u in cell.values()) for e in (0, 1)) for v in cell.values()
            )
            for cell in cells.values()
        )
        values[first] = {
            (F(sum(u), scale), F(sum(v), scale))
            for plan in product(*(cell.values() for cell in cells.values()))
            for u, v in [zip(*plan)]
        }
    union = set.union(*values.values())
    oracle = tuple(max(v[e] for v in union) for e in (0, 1))
    common = {
        first
        for first in ITEMS
        if shared[first] and all(max(v[e] for v in values[first]) == oracle[e] for e in (0, 1))
    }
    assert common == {a for a in ITEMS if oracle in values[a]}
    return values, oracle, common


def flow_check(channel, k, oracle):
    """Test T57.2 on a randomized scan. The suffix depends on the observed tag."""
    scale, rows = worlds(channel)
    for env, start in enumerate(oracle):
        loss = actual = F(0)
        for first, x in zip(ITEMS, (F(1, 6), F(1, 3), HALF)):
            remaining = [i for i in ITEMS if i != first]
            cells = {}
            for e, bits, z, w in rows:
                if e != env:
                    continue
                # Ignore tag unless P was paid for as the first execution.
                obs = bits[first], z if first == P else 2
                pay = [min(k, bits[first] + bits[i]) for i in remaining]
                cell = cells.setdefault(obs, [0, 0])
                coin = F(1 + obs[0] + obs[1], 5)
                for i in range(2):
                    cell[i] += w * pay[i]
                actual += x * F(w, scale) * (coin * pay[0] + (1 - coin) * pay[1])
            q = F(sum(max(v) for v in cells.values()), scale)
            assert q <= start
            loss += x * (start - q)
            for (j, z), pair in cells.items():
                coin = F(1 + j + z, 5)
                for x_next, value in zip((x * coin, x * (1 - coin)), pair):
                    # Conditional gap multiplied by its branch probability.
                    loss += x_next * F(max(pair) - value, scale)
        assert loss == start - actual


def minimax(values):
    """Maximize the lower coordinate on the convex hull without assuming symmetry."""
    frontier = []
    for u, v in sorted(values, reverse=True):
        if not frontier or v > frontier[-1][1]:
            frontier.append((u, v))
    best = max(min(v) for v in frontier)
    for (a, b), (c, d) in combinations(frontier, 2):
        if a > b and c < d:
            x = (d - c) / (a - b + d - c)
            best = max(best, x * a + (1 - x) * c)
    return best


def labels(compatible, n):
    """Count the smallest number of guaranteed environment labels at query start."""
    size = [0] + [n + 1] * (2**n - 1)
    for mask in range(1, 2**n):
        subset = mask
        while subset:
            if subset in compatible:
                size[mask] = min(size[mask], 1 + size[mask ^ subset])
            subset = (subset - 1) & mask
    return size[-1]


def triangle():
    good = [{X, Y}, {P, Y}, {P, X}]
    compatible = {
        mask
        for mask in range(1, 8)
        if set.intersection(*(good[i] for i in range(3) if (mask >> i) & 1))
    }
    assert compatible == set(range(1, 7))
    count = labels(compatible, 3)
    assert count == 2
    print("triangle", "pairs feasible", 3, "triple feasible", False, "labels", count)


def tag(correct, flipped=ZERO):
    null = ONE - correct - flipped
    assert min(null, correct, flipped) >= 0
    return ((correct, flipped, null), (flipped, correct, null))


def overlap(kernel):
    return sum(map(min, *kernel))


def check(channel, k):
    values, oracle, shared = policies(channel, k)
    u = F(7, 8) if k == 1 else F(5, 4)
    assert oracle == (u, u)
    flow_check(channel, k, oracle)
    loss = sum(map(overlap, channel[:k])) / 8
    other = F(1, 16) if k == 1 else F(3, 16)
    via_p = minimax(values[P])
    via_xy = minimax(values[X] | values[Y])
    best = minimax(set.union(*values.values()))
    assert (via_p, via_xy, best) == (u - loss, u - other, u - min(loss, other))
    assert shared == ({P} if best == u else set())
    count = labels({1, 2, 3} if shared else {1, 2}, 2)
    assert count == 1 + (u > best)
    if k == 2:
        assert (best >= F(19, 16)) == (loss <= F(1, 16))
        assert (F(19, 16), F(15, 16)) in values[X]
        assert (F(15, 16), F(19, 16)) in values[Y]
    return via_p, via_xy, best, u - best, count


def main():
    triangle()
    kernels = [tag(F(i, 4), F(j, 4)) for i in range(5) for j in range(5 - i)]
    total = 0
    for a, b, k in product(kernels, kernels, (1, 2)):
        check((a, b), k)
        total += 1
    print("symmetric channels x quotas", total)
    print("t K P-first XY-first optimum regret labels")
    for t, k in product((ZERO, HALF, F(3, 4), ONE), (1, 2)):
        print(t, k, *check((tag(t), tag(ZERO)), k))


if __name__ == "__main__":
    main()
