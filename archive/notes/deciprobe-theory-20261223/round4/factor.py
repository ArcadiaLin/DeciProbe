"""T91.1. Finest simultaneous product partition of a sparse set of finite laws.

Each input record is (component_values, mass_vector). Every distinct record key
is in the hard support, even if its mass is zero in every probability column.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F


def _read(rows):
    width = columns = None
    data = {}
    for values, mass in rows:
        if type(values) is not tuple or type(mass) is not tuple:
            raise TypeError("need tuple-valued records and tuple-valued weights")
        if width is None:
            width, columns = len(values), len(mass)
        if len(values) != width or len(mass) != columns:
            raise ValueError("inconsistent row dimensions")
        if values not in data:
            data[values] = [0] * columns
        for j, m in enumerate(mass):
            if type(m) not in (int, F) or m < 0:
                raise ValueError("nonnegative integer or Fraction weights required")
            data[values][j] += m
    if not data:
        raise ValueError("nonempty hard support required")
    return data, width, columns


def _split(table, group, rest):
    """Check a bipartition on positive distinct rows only."""
    left, right = defaultdict(int), defaultdict(int)
    cells = []
    for x, mass in table.items():
        a, b = tuple(x[i] for i in group), tuple(x[i] for i in rest)
        left[a] += mass
        right[b] += mass
        cells.append((a, b, mass))
    if len(left) * len(right) != len(table):
        return False
    total = sum(table.values())
    return all(m * total == left[a] * right[b] for a, b, m in cells)


def _one(table, axes):
    """Factor one positive table. All coordinates outside axes are fixed here."""
    if len(table) == 1:
        return tuple((i,) for i in axes)
    first = next(iter(table))
    active = tuple(i for i in axes if any(x[i] != first[i] for x in table))
    remaining = set(active)
    found = [(i,) for i in axes if i not in remaining]
    if len(active) == 1:
        return (*found, active)
    pivot = active[0]
    counts = Counter(x[pivot] for x in table)
    value = min(counts, key=counts.get)
    section = {x: m for x, m in table.items() if x[pivot] == value}
    assert 0 < 2 * len(section) <= len(table)
    for group in _one(section, active[1:]):
        members = set(group)
        rest = tuple(i for i in active if i not in members)
        if _split(table, group, rest):
            found.append(group)
            remaining.difference_update(group)
    found.append(tuple(i for i in active if i in remaining))
    return tuple(found)


def finest(rows):
    """Return sorted zero-based blocks, finest for hard support and every model.

    Nonnegative rational column totals must be positive. Normalization is implicit.
    Empty mass tuples mean that only the hard support is to be decomposed.
    Component values must be stable hashable objects with ordinary equality.
    """
    data, width, columns = _read(rows)
    parent = list(range(width))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    axes = tuple(range(width))
    for j in range(-1, columns):
        if j < 0:
            # Give every distinct hard row unit weight, regardless of duplicates.
            table = dict.fromkeys(data, 1)
        else:
            table = {x: values[j] for x, values in data.items() if values[j] > 0}
            if not table:
                raise ValueError("a model column has no positive mass")
        for group in _one(table, axes):
            for i in group[1:]:
                parent[root(i)] = root(group[0])
    blocks = defaultdict(list)
    for i in axes:
        blocks[root(i)].append(i)
    return tuple(map(tuple, blocks.values()))


# Small independent oracle: enumerate all partitions, then rebuild the entire
# joint table from the projected marginals. No pivot, factor tree or union-find.
def _partitions(d):
    out = [()]
    for i in range(d):
        grown = []
        for part in out:
            grown.append(part + ((i,),))
            for j in range(len(part)):
                grown.append((*part[:j], (*part[j], i), *part[j + 1 :]))
        out = grown
    return out


def _exhaustive(rows, partitions):
    from itertools import product
    from math import prod

    columns = range(len(rows[0][1]))
    total = tuple(sum(m[h] for _, m in rows) for h in columns)

    def valid(part):
        marginals = [{} for _ in part]
        joint = {}
        for x, m in rows:
            z = tuple(tuple(x[i] for i in block) for block in part)
            weight = joint.setdefault(z, [0] * len(columns))
            for h in columns:
                weight[h] += m[h]
            for j, value in enumerate(z):
                marginal = marginals[j].setdefault(value, [0] * len(columns))
                for h in columns:
                    marginal[h] += m[h]
        for z in product(*marginals):
            if z not in joint:
                return False
            for h in columns:
                expected = prod(marginals[j][x][h] for j, x in enumerate(z))
                if joint[z][h] * total[h] ** (len(part) - 1) != expected:
                    return False
        return True

    answers = [p for p in partitions if valid(p)]
    best = max(answers, key=len)
    for partition in answers:
        assert all(any(set(b) <= set(c) for c in partition) for b in best)
    return best


def _small():
    from itertools import product
    from random import Random

    def check(rows, parts):
        result = finest(rows)
        assert result == _exhaustive(rows, parts)
        assert finest(reversed(rows)) == result

    checks = []
    for d, menu in [
        (3, (None, (0,), (1,))),
        (2, (None, (0, 0), (1, 0), (0, 1), (1, 1))),
    ]:
        domain = tuple(product((0, 1), repeat=d))
        parts = _partitions(d)
        cases = 0
        for assignment in product(menu, repeat=len(domain)):
            rows = tuple((x, m) for x, m in zip(domain, assignment, strict=True) if m is not None)
            if not rows or not all(map(any, zip(*(m for _, m in rows), strict=True))):
                continue
            check(rows, parts)
            cases += 1
        checks.append(cases)
    print("exhaustive binary tables", *checks)
    rng = Random(9101)
    parts = _partitions(5)
    for _ in range(48):
        rows = []
        for x in product((0, 1), repeat=5):
            if rng.randrange(5):
                rows.append((x, (rng.randrange(4), rng.randrange(4))))
        rows.append(((0,) * 5, (F(1, 2), F(1, 3))))
        check(tuple(rows), parts)
    print("weighted tables", 48, "partitions each", len(parts))


def _examples():
    from itertools import combinations, product

    parity = tuple((x, (int(sum(x) % 2 == 0),)) for x in product((0, 1), repeat=3))
    singletons = ((0,), (1,))
    for i, j in combinations(range(3), 2):
        assert finest((((x[i], x[j]), m) for x, m in parity)) == singletons
    assert finest(parity) == ((0, 1, 2),)
    hard = tuple((x, ()) for x, (mass,) in parity if mass)
    assert finest(hard) == ((0, 1, 2),)
    incomplete = (((0, 0), (1,)), ((0, 1), (0,)), ((1, 0), (0,)))
    assert finest(incomplete) == ((0, 1),)
    assert finest((*incomplete, ((1, 1), (0,)))) == singletons
    split = (
        ((0, 0), (F(1, 3),)),
        ((0, 0), (F(2, 3),)),
        ((0, 1), (1,)),
        ((1, 0), (1,)),
        ((1, 1), (1,)),
    )
    assert finest(split) == singletons
    assert finest((((), (1,)),)) == ()
    assert finest((((0, 3), ()), ((0, 2), ()))) == singletons
    mixed = tuple((x, (int(x == (0, 0)), int(x == (1, 1)))) for x in product((0, 1), repeat=2))
    assert finest(mixed) == singletons
    assert finest((x, (a + b,)) for x, (a, b) in mixed) == ((0, 1),)
    joint = tuple((x, (int(x[0] == x[1]), int(x[1] == x[2]))) for x in product((0, 1), repeat=4))
    assert finest(joint) == ((0, 1, 2), (3,))
    print("parity", finest(parity), "joint", finest(joint))

    for bad in ((), (((0,), (0,)),), (((0,), (-1,)),), (((0,), (1,)), ((1, 2), (1,)))):
        try:
            finest(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid table accepted")

    # 96 variables, 6 hidden fair bits. Opaque tokens do not share an ordering.
    rows = []
    for bits in product((0, 1), repeat=6):
        values = tuple(((i,) if bits[i % 6] else ("absent", i)) for i in range(96))
        rows.append((values, (1, 2 ** sum(bits))))
    blocks = finest(rows)
    assert blocks == tuple(tuple(range(i, 96, 6)) for i in range(6))
    print("variables", len(rows[0][0]), "hard rows", len(rows), "blocks", len(blocks))


if __name__ == "__main__":
    _examples()
    _small()
