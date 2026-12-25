"""T147. Finite observation channels, exact robust widths and deployment regret.

Rows are public hypothetical laws, never an index of the deployment record.
The solver works on tiny rational models, without third-party libraries.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product


def number(x):
    if type(x) not in (int, F):
        raise TypeError("use int or Fraction")
    return F(x)


def integer(x, minimum=0):
    if type(x) is not int or x < minimum:
        raise ValueError("integer out of range")
    return x


def probability(x):
    x = number(x)
    if not 0 <= x <= 1:
        raise ValueError("not a probability")
    return x


def distribution(p):
    p = tuple(map(probability, p))
    if sum(p) != 1:
        raise ValueError("not a distribution")
    return p


def width(v):
    return max(v) - min(v)


def dot(u, v):
    return sum((x * y for x, y in zip(u, v, strict=True)), F(0))


def tv(p, q):
    return sum((abs(a - b) for a, b in zip(p, q, strict=True)), F(0)) / 2


@dataclass(frozen=True)
class Channel:
    """rows[h][z] is the probability of paid receipt z in component h."""

    rows: tuple
    radius: F = F(0)

    def __post_init__(self):
        table = tuple(map(distribution, self.rows))
        if not table or len({len(row) for row in table}) != 1:
            raise ValueError("empty or ragged channel")
        object.__setattr__(self, "rows", table)
        object.__setattr__(self, "radius", probability(self.radius))

    @property
    def size(self):
        return len(self.rows[0])

    @property
    def columns(self):
        return tuple(zip(*self.rows, strict=True))

    def law(self, mix):
        p = distribution(mix)
        return tuple(dot(p, column) for column in self.columns)


def validated(d, channels):
    d = tuple(map(number, d))
    channels = tuple(channels)
    if not d or not all(isinstance(c, Channel) and len(c.rows) == len(d) for c in channels):
        raise ValueError("component dimension")
    return d, channels


def _simplex(obj, constraints):
    """max c*x subject to A*x<=b, x>=0, b>=0. Return primal and dual."""
    n, m = len(obj), len(constraints)
    basis = list(range(n, n + m))
    table = []
    for i, (coeff, rhs) in enumerate(constraints):
        if rhs < 0 or len(coeff) != n:
            raise ValueError("requires feasible origin")
        table.append(list(map(F, coeff)) + [F(j == i) for j in range(m)] + [F(rhs)])
    last = [-F(x) for x in obj] + [F(0)] * (m + 1)
    while True:
        # Bland's rule for degenerate vertices.
        j = next((k for k, v in enumerate(last[:-1]) if v < 0), None)
        if j is None:
            solution = [F(0)] * (n + m)
            for k, row in zip(basis, table, strict=True):
                solution[k] = row[-1]
            return last[-1], solution[:n], last[n:-1]
        choices = [(row[-1] / row[j], basis[i], i) for i, row in enumerate(table) if row[j] > 0]
        if not choices:
            raise ValueError("unexpected unbounded program")
        i = min(choices)[-1]
        basis[i] = j
        pivot = table[i] = [x / table[i][j] for x in table[i]]
        for k, row in enumerate(table + [last]):
            if k != i and row[j]:
                row[:] = [x - row[j] * y for x, y in zip(row, pivot, strict=True)]


def _blocks(channels, start):
    for c in channels:
        yield range(start, start + c.size)
        start += c.size


@dataclass(frozen=True)
class Scope:
    diameter: F
    regret: F
    witness: tuple
    opposing: tuple
    scores: tuple
    residual: tuple


def analyze(d, channels=()):
    """Maximum ambiguity of d*mu, maximum unavoidable deterministic regret.

    The witnesses are pairs of mixtures compatible with a common report.
    Scores and residual provide the matching diameter certificate.
    """
    d, channels = validated(d, channels)
    h = len(d) - 1
    z = sum(c.size for c in channels)
    n = 2 * h + z
    v = [x - d[-1] for x in d[:-1]]
    rows = [([1] * h + [0] * (h + z), 1), ([0] * h + [1] * h + [0] * z, 1)]
    indicators = []
    for c, block in zip(channels, _blocks(channels, 2 * h), strict=True):
        indicators.append(range(len(rows), len(rows) + c.size))
        for j, col in zip(block, c.columns, strict=True):
            a = [x - col[-1] for x in col[:-1]]
            r = a + [-x for x in a] + [0] * z
            r[j] = -1
            rows.append((r, 0))
        rows.append(([int(j in block) for j in range(n)], 2 * c.radius))

    def witness(sol):
        def expand(t):
            y = tuple(sol[t : t + h])
            return distribution(y + (1 - sum(y),))

        return expand(0), expand(h)

    diameter, sol, shadow = _simplex(v + [-x for x in v] + [0] * z, rows)
    scores = tuple(tuple(shadow[j] for j in block) for block in indicators)
    residual = tuple(
        value - sum(dot(c.rows[i], f) for c, f in zip(channels, scores, strict=True))
        for i, value in enumerate(d)
    )
    bound = width(residual) + sum(
        2 * c.radius * width(f) for c, f in zip(channels, scores, strict=True)
    )
    if bound != diameter:
        raise ArithmeticError("duality gap")
    # Shift the lower of the two opposing gains upward so that the origin is legal.
    t = max(map(abs, d))
    rr = [(a + [0], b) for a, b in rows]
    rr.append(([-x for x in v] + [0] * (h + z) + [1], t + d[-1]))
    rr.append(([0] * h + v + [0] * z + [1], t - d[-1]))
    val, conflict, _ = _simplex([0] * n + [1], rr)
    return Scope(diameter, max(F(0), val - t), witness(sol), witness(conflict), scores, residual)


def interval(d, channels, reports):
    """Exact range after a report. Raise on inconsistent observations/assumptions."""
    d, channels = validated(d, channels)
    reports = tuple(map(distribution, reports))
    h = len(d)
    n = h + sum(c.size for c in channels)
    # Homogenize by the (initially subprobability) mass so all right sides are >=0.
    rows = [([1] * h + [0] * (n - h), 1)]
    for c, q, block in zip(channels, reports, _blocks(channels, h), strict=True):
        for j, col, y in zip(block, c.columns, q, strict=True):
            row = [x - y for x in col] + [0] * (n - h)
            row[j] = -1
            rows.append((row, 0))
        rows.append(([-c.radius] * h + [int(j in block) for j in range(h, n)], 0))

    def upper(vector):
        shift = 1 - min(vector)
        v, sol, _ = _simplex([x + shift for x in vector] + [0] * (n - h), rows)
        if sum(sol[:h]) != 1:
            raise ValueError("inconsistent bands")
        return v - shift

    return -upper(tuple(-x for x in d)), upper(d)


def minimum_fee(d, levels, tolerance=0):
    """Least price of a static choice, one level per family or omit.

    Costs are additive upper reservations in a single unit. A level describes
    a guaranteed report envelope, not the number of empirical samples.
    """
    tolerance = number(tolerance)
    if tolerance < 0:
        raise ValueError("negative tolerance")
    menu = [(None,) + tuple((integer(fee), c) for fee, c in family) for family in levels]
    d, _ = validated(d, (entry[1] for family in menu for entry in family if entry is not None))
    best = None
    for choice in product(*menu):
        picked = tuple(x for x in choice if x is not None)
        cost = sum(x[0] for x in picked)
        if best is not None and cost >= best[0]:
            continue
        scope = analyze(d, (x[1] for x in picked))
        if scope.regret <= tolerance:
            best = cost, choice, scope
    return best
