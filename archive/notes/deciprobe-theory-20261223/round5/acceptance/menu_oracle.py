"""Tiny full-menu oracles. Standard library only, no planner or policy imports.

Assume one fixed bit per reference identity, every binary layout possible
with the same uninformative auxiliary transcript, and no reward or debt from
an auxiliary. Failures cannot increase regret if neither side can return them.
"""

from fractions import Fraction as F
from functools import cache
from itertools import combinations, combinations_with_replacement, permutations
from random import Random


def _integer(v):
    if type(v) is not int or v < 0:
        raise ValueError("expected a nonnegative integer")
    return v


def _indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


def windows(
    direct: tuple[tuple[int, ...], ...], extra: tuple[tuple[int, ...], ...], cash: int
) -> frozenset[int]:
    """Reachable S0 masks. Each physical key can occur at most once.

    Bit i identifies direct[i]. Retain the auxiliary bits until after the last
    wave. Immediate submasks of an affordable batch need not be affordable.
    """
    _integer(cash)
    if not 1 <= len(direct) <= 4 or not 0 <= len(extra) <= 3:
        raise ValueError("use one to four direct keys and at most three auxiliaries")
    rows = tuple(tuple(map(_integer, row)) for row in (*direct, *extra))
    width = len(rows[0])
    if not width or any(len(row) != width for row in rows):
        raise ValueError("use complete fee rows of the same positive width")
    all_keys = (1 << len(rows)) - 1
    price = {}
    for batch in range(1, all_keys + 1):
        w = batch.bit_count()
        if w <= width:
            price[batch] = sum(rows[i][w - 1] for i in _indices(batch))
    # Adding keys strictly increases the mask, even for a zero-cost batch.
    # A cheaper prefix using exactly the same physical keys admits every suffix.
    best = {0: 0}
    for used in range(all_keys):
        if used not in best:
            continue
        free = all_keys ^ used
        add = free
        while add:
            if add in price:
                spent = best[used] + price[add]
                if spent <= cash and spent < best.get(used | add, cash + 1):
                    best[used | add] = spent
            add = (add - 1) & free
    keep = (1 << len(direct)) - 1
    return frozenset(used & keep for used in best)


def _family(masks):
    masks = frozenset(map(_integer, masks))
    union = 0
    for m in masks:
        union |= m
    if not masks or union.bit_length() > 4:
        raise ValueError("nonempty window family on at most four identities required")
    return masks, union


def pure(windows, k: int | None) -> int:
    """Exact deterministic regret, including feedback and arbitrary early stops.

    On the all-negative path let the policy reach S. Make precisely T minus S
    positive to preserve this transcript. The informed comparator buys T.
    Conversely a static S loses at most the number of hits outside S in any
    feasible T, clipped by the quota.
    """
    masks, union = _family(windows)
    k = union.bit_count() if k is None else _integer(k)
    return min(max(min(k, (t & ~s).bit_count()) for t in masks) for s in masks)


def _det(rows):
    if not rows:
        return 1
    return sum(
        (-1) ** j * a * _det(tuple(row[:j] + row[j + 1 :] for row in rows[1:]))
        for j, a in enumerate(rows[0])
        if a
    )


@cache
def _dual(maximal, union):
    # Nature distributes a single positive among reachable identities.
    # Minimize t with sum(q)=1, q >= 0 and t - q(S) >= 0 for all S.
    ids = tuple(_indices(union))
    d = len(ids)
    constraints = [tuple(int(i == j) for j in range(d)) + (0,) for i in range(d)]
    constraints.extend(tuple(-((s >> i) & 1) for i in ids) + (1,) for s in maximal)
    best = None
    for active in combinations(constraints, d):
        # Cofactors span the common nullspace of d independent tight rows.
        vector = tuple(
            (-1) ** j * _det(tuple(row[:j] + row[j + 1 :] for row in active)) for j in range(d + 1)
        )
        mass = sum(vector[:-1])
        if not mass:
            continue
        if mass < 0:
            vector = tuple(-x for x in vector)
            mass = -mass
        if any(sum(a * b for a, b in zip(row, vector, strict=True)) < 0 for row in constraints):
            continue
        value = F(vector[-1], mass)
        if best is None or value < best:
            best = value
    assert best is not None and 0 < best <= 1
    return best


def single(windows) -> F:
    """Private minimax regret for K=1. Return zero if no direct key is reachable.

    A lottery on windows hits any nonempty reachable positive set at least as
    often as its least-covered member. Conversely the all-negative paths of
    any randomized feedback policy induce a window lottery; a singleton hit
    cannot be obtained unless that identity is in the corresponding window.
    """
    masks, union = _family(windows)
    if not union:
        return F(0)
    maximal = tuple(sorted(s for s in masks if not any(s != t and s & t == s for t in masks)))
    return 1 - _dual(maximal, union)


def _ordered(direct, extra, cash):
    """Independent enumeration by permutations and consecutive wave boundaries."""
    rows = direct + extra
    reached = set()
    for order in permutations(range(len(rows))):
        fee = [0]
        mask = 0
        reached.add(mask)
        for end, key in enumerate(order, 1):
            if key < len(direct):
                mask |= 1 << key
            fee.append(
                min(
                    fee[end - w] + sum(rows[i][w - 1] for i in order[end - w : end])
                    for w in range(1, min(end, len(rows[0])) + 1)
                )
            )
            if fee[-1] <= cash:
                reached.add(mask)
    return frozenset(reached)


def _check_prices():
    rng = Random(121)
    total = 0
    for n in range(1, 5):
        for m in range(4):
            for width in (1, 2, 3, n + m):
                for _ in range(2):
                    rows = tuple(
                        tuple(rng.randrange(6) for _ in range(width)) for _ in range(n + m)
                    )
                    args = (rows[:n], rows[n:], rng.randrange(10))
                    assert windows(*args) == _ordered(*args)
                    total += 1
    assert windows(((5, 1),) * 2, ((5, 5),), 2) == {0, 3}
    assert windows(((4, 4, 1),), ((0, 0, 0),), 1) == {0}
    assert windows(((4, 4, 1),), ((0, 0, 0),) * 2, 1) == {0, 1}
    print("price tables vs ordered waves", total, "nonhereditary and single-use checks", 3)


def _check_games():
    games = trials = 0
    for n in range(1, 5):
        # All antichains on nonempty masks, including the empty antichain.
        for selector in range(1 << ((1 << n) - 1)):
            candidates = tuple(i + 1 for i in _indices(selector))
            if any(a & b == a for a, b in combinations(candidates, 2)):
                continue
            family = (0, *candidates)
            games += 1
            for k in range(n + 1):
                payoffs = [[min(k, (s & y).bit_count()) for s in family] for y in range(1 << n)]
                expected = min(
                    max(max(row) - row[i] for row in payoffs) for i in range(len(family))
                )
                assert pure(family, k) == expected
                trials += 1
            assert pure(family, None) == expected
            loss = single(family)
            if not candidates:
                assert loss == 0
                continue
            # Exhibit a primal lottery matching the dual bound in each tiny game.
            ids = tuple(i for i in range(n) if any(s >> i & 1 for s in candidates))
            assert any(
                all(sum(s >> i & 1 for s in draws) >= d * (1 - loss) for i in ids)
                for d in range(1, 7)
                for draws in combinations_with_replacement(candidates, d)
            )
    print("maximal window families", games, "quota checks", trials, "private K=1 games", games)


def _examples():
    # A cheap mixed batch can expand the comparator's choices too.
    wider = ((5, 1), (2, 4))
    before, after = windows(wider, (), 2), windows(wider, ((1, 1),), 2)
    assert before == {0, 2} and after == {0, 1, 2}
    assert (pure(before, 1), pure(after, 1)) == (0, 1)
    assert (single(before), single(after)) == (0, F(1, 2))
    cheaper = ((3, 3, 1),) * 2
    left, right = windows(cheaper, (), 3), windows(cheaper, ((1, 1, 1),), 3)
    assert (pure(left, 1), pure(right, 1)) == (1, 0)
    assert (single(left), single(right)) == (F(1, 2), 0)
    print(
        "private regret with one S4",
        single(before),
        "->",
        single(after),
        "and",
        single(left),
        "->",
        single(right),
    )


if __name__ == "__main__":
    _check_prices()
    _check_games()
    _examples()
