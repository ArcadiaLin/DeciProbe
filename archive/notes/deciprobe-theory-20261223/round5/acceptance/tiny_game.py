"""Independent T111 reference game with named identities (at most four).

Enumerate all binary layouts and all feedback trees, merging only equal or
pointwise dominated TP vectors at a common information state. No price-class
symmetry, assumed sampling law or structural theorem enters this computation.
The only shared primitive is the exact rational matrix game from round 4.
"""

import sys
from fractions import Fraction as F
from functools import cache
from itertools import product
from pathlib import Path

_REFERENCE = str(Path(__file__).resolve().parents[2] / "round4")
if _REFERENCE not in sys.path:
    sys.path.insert(0, _REFERENCE)

from robust import _master


def _maximal(vectors):
    # Thermometer codes: one set bit per hit, in a separate field per layout.
    # Superset is exactly weak dominance. A strict superset has more bits.
    out = []
    for v in sorted(vectors, key=lambda x: (-x.bit_count(), x)):
        if not any((v & w) == v for w in out):
            out.append(v)
    return tuple(out)


def _game(target, columns):
    # One row per binary layout. One column per distinct achievable TP vector.
    paid, _, _ = _master(target, dict.fromkeys(columns))
    return max(t - v for t, v in zip(target, paid, strict=True))


def truth(prices, budget, k):
    """Return pure, static mixture and adaptive mixture worst TP regrets.

    prices[i][w-1] is i's cost in any w-item wave. A flat price list means
    singleton waves only. k=None means no quota. No worlds are sampled.
    """
    rows = tuple((r,) if type(r) is int else tuple(r) for r in prices)
    n = len(rows)
    if n > 4 or (n and (not rows[0] or any(len(r) != len(rows[0]) for r in rows))):
        raise ValueError("the reference needs a rectangular table for at most four items")
    if any(type(c) is not int or c <= 0 for row in rows for c in row):
        raise ValueError("use positive integer prices")
    if type(budget) is not int or budget < 0 or (k is not None and (type(k) is not int or k < 0)):
        raise ValueError("invalid budget or quota")
    quota = n if k is None else min(k, n)
    if not quota:
        return F(0), F(0), F(0)
    layouts = range(1 << n)
    waves = []
    for wave in range(1, 1 << n):
        width = wave.bit_count()
        if width <= len(rows[0]):
            fee = sum(row[width - 1] for i, row in enumerate(rows) if wave & (1 << i))
            waves.append((wave, fee))

    @cache
    def static(seen, cash):
        schedules = {seen}
        for w, fee in waves:
            if not seen & w and fee <= cash:
                schedules.update(static(seen | w, cash - fee))
        return schedules

    # The informed comparator may choose a different payable schedule per layout.
    fixed = tuple(
        tuple(min(quota, (s & x).bit_count()) for x in layouts) for s in sorted(static(0, budget))
    )
    target = tuple(map(max, zip(*fixed, strict=True)))

    @cache
    def adaptive(seen, positive, cash):
        hits = min(quota, positive.bit_count())
        mask = (1 << hits) - 1
        # Outside this branch's cylinder all fields remain zero. Therefore
        # combining independently chosen continuations is disjoint addition.
        stop = sum(mask << (quota * x) for x in layouts if x & seen == positive)
        options = {stop}
        if hits < quota:
            for w, fee in waves:
                if seen & w or fee > cash:
                    continue
                branches = [
                    adaptive(seen | w, positive | y, cash - fee) for y in layouts if y & w == y
                ]
                options.update(map(sum, product(*branches)))
        return _maximal(options)

    values = tuple(
        tuple(((code >> (x * quota)) & ((1 << quota) - 1)).bit_count() for x in layouts)
        for code in adaptive(0, 0, budget)
    )
    assert tuple(map(max, zip(*values, strict=True))) == target
    pure = min(max(t - v for t, v in zip(target, col, strict=True)) for col in values)
    return F(pure), _game(target, fixed), _game(target, values)


if __name__ == "__main__":
    separated = (F(1), F(4, 5), F(3, 4))
    for p, b, k, expected in (
        ((1, 1, 1, 2), 3, 2, separated),
        (((3, 2),) * 3 + ((5, 5),), 8, 2, separated),
        ((3, 3, 3, 5), 8, 2, (F(2), F(1), F(1))),
    ):
        result = truth(p, b, k)
        assert result == expected
        print(p, b, k, *result)
