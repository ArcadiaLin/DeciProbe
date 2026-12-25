"""Round complexity in a complete binary routing example. Exact values are hit counts."""

from dataclasses import dataclass
from fractions import Fraction as Q


def natural(x):
    if type(x) is not int or x < 0:
        raise ValueError("expected a nonnegative integer")
    return x


def leaves(depth):
    return 1 << natural(depth)


def upper(depth, budget, direct, rounds):
    """Maximum covered leaves allowed by the laminar counting bound."""
    natural(budget)
    natural(rounds)
    if not natural(direct):
        raise ValueError("need a positive direct price")
    n = leaves(depth)
    value = min(n, budget // direct)
    if not rounds or value == n:
        return value
    for tests in range(1, min(n - 1, budget - direct) + 1):
        batches = min(rounds, tests)
        m, r = divmod(tests, batches)
        cells = (m + 1) ** (batches - r) * (m + 2) ** r
        value = max(value, cells * ((budget - tests) // direct))
        if value >= n:
            return n
    return value


def unlimited(depth, budget, direct):
    n = leaves(depth)
    if not natural(direct):
        raise ValueError("need positive direct price")
    if natural(budget) < direct:
        return 0
    return min(n, 1 << min(depth, budget - direct))


def right_blocks(depth):
    """Each internal node signal is membership of its right child."""
    n = leaves(depth)
    return tuple(
        (base + half, base + 2 * half)
        for level in range(depth)
        for half in [n >> (level + 1)]
        for base in range(0, n, 2 * half)
    )


def simulate(depth, levels, target_count):
    """Construct equal subtrees per round and reference-test a prefix of the last cell."""
    n = leaves(depth)
    levels = tuple(natural(v) for v in levels)
    if sum(levels) > depth:
        raise ValueError("insufficient depth")
    natural(target_count)
    hits, spend = 0, sum((1 << a) - 1 for a in levels)
    for target in range(n):
        lo, hi = 0, n
        asked = set()
        for a in levels:
            # The whole batch is selected without access to this wave's responses.
            scale = (hi - lo) >> a
            batch = [(lo + i * scale, lo + j * scale) for i, j in right_blocks(a)]
            assert asked.isdisjoint(batch)
            asked.update(batch)
            signal = tuple(i <= target < j for i, j in batch)
            consistent = [x for x in range(lo, hi) if tuple(i <= x < j for i, j in batch) == signal]
            assert len(consistent) == scale
            lo, hi = min(consistent), max(consistent) + 1
        assert len(asked) == spend
        hits += target in range(lo, min(hi, lo + target_count))
    return hits, spend


@dataclass(frozen=True)
class Delta:
    reuse: Q
    react: Q
    acquire: Q


def compare(skip, mass, values):
    """Split probe value into common continuation and adaptation on the *same* paid state."""
    if (
        type(skip) not in (int, Q)
        or any(type(p) not in (int, Q) for p in mass)
        or any(type(x) not in (int, Q) for v in values for x in v)
    ):
        raise TypeError("use integers or fractions")
    if not mass or sum(mass) != 1 or min(mass) < 0 or not values:
        raise ValueError("missing a continuation or probability law")
    if any(len(v) != len(mass) for v in values):
        raise ValueError("incomplete feedback rows")
    frozen = max(sum(p * x for p, x in zip(mass, v, strict=True)) for v in values)
    adaptive = sum(p * max(v[i] for v in values) for i, p in enumerate(mass))
    return Delta(frozen - skip, adaptive - frozen, adaptive - skip)
