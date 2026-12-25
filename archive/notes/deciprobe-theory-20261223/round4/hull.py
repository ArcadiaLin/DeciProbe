"""T92.1. Exact common optimality across a simplex with at most one varying promise.

The evaluated candidate is fixed. Its adversary may use the actual law when
choosing a policy, but has no further information about the realized hard row.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations

from decide import Lottery, Row
from interior import Quad, worst
from interior import Row as Pair
from physical import Space, ordered
from pure import frontier
from search import Point, Policy, evaluate


@dataclass(frozen=True)
class Finding:
    regret: Quad
    weights: tuple[Quad, ...]
    comparator: tuple[tuple[Quad, Point], ...]
    columns: int
    pairs: int


@dataclass(frozen=True)
class Violation:
    priority: int
    gain: F
    weights: tuple[F, ...]
    comparator: tuple[tuple[F, Point], ...]


@dataclass(frozen=True)
class _Data:
    points: tuple
    # Translated so that the supplied subject has objective zero in every component.
    gains: tuple
    slack: tuple
    distribution: tuple
    constrained: bool


def _prepare(p, levels, promises, subject, randomize):
    from mosaic import Mosaic

    if (
        type(p) not in (Space, Mosaic)
        or type(subject) is not Lottery
        or type(randomize) is not bool
    ):
        raise TypeError("need a standard Space or Mosaic, a Lottery and explicit permissions")

    def rows(seq):
        v = ordered(seq)
        if len(v) != p.h or not all(type(r) is Row for r in v):
            raise ValueError("one affine Row for each component is required")
        return tuple(r.check(p.h) for r in v)

    objectives = tuple(rows(level) for level in ordered(levels))
    if not objectives:
        raise ValueError("at least one level required")
    promises = ordered(promises)
    g = rows(promises) if promises else ()

    def validated(x):
        if type(x) is not Point or (type(p) is Space and type(x.policy) is not Policy):
            raise TypeError("a compiled physical policy is required")
        z = evaluate(p, x.policy) if type(p) is Space else p.certified(x.policy)
        if (x.value, x.cost, x.covered, x.uses) != (z.value, z.cost, z.covered, z.uses):
            raise ValueError("candidate vector does not match the physical policy")
        return z

    actual = Lottery(tuple((w, validated(x)) for w, x in subject.parts))
    if not randomize and len(actual.parts) != 1:
        raise ValueError("randomized subject not permitted")
    if any(actual.value(r) < 0 for r in g):
        raise ValueError("candidate must be feasible at every component")

    table = {}
    base = tuple(r for level in objectives for r in level) + g

    def store(x):
        values = tuple(r.value(x) for r in base)
        table.setdefault(values, x)
        return values

    if type(p) is Mosaic:
        from mosaic_pure import frontier as compressed

        points = compressed(p, base)
    else:
        points = frontier(p, base)
    for x in points:
        store(x)
    # The subject or some of its pure parts may themselves be dominated.
    mass = {}
    for w, x in actual.parts:
        v = store(x)
        mass[v] = mass.get(v, F(0)) + w
    origin = tuple(actual.value(r) for r in base)
    h = p.h
    gains = tuple(
        tuple(
            tuple(v[j] - origin[j] for j in range(i, i + h))
            for i in range(0, len(objectives) * h, h)
        )
        for v in table
    )
    slack = tuple(v[-h:] if g else (F(0),) * h for v in table)
    return _Data(
        tuple(table.values()), gains, slack, tuple(mass.get(v, F(0)) for v in table), bool(g)
    )


def _edges(h, constrained):
    if constrained and h > 1:
        return combinations(range(h), 2)
    return ((i, i) for i in range(h))


def _weights(h, i, j, t):
    return tuple((1 - t) * int(a == i) + t * int(a == j) for a in range(h))


def check_hull(p, objectives, promises, subject, *, randomize):
    """Exact worst regret for one objective and zero or one promise.

    Both tuples are flat, one Row per model, with () meaning no promise.
    The comparator's weights may be quadratic irrationals, for diagnosis only.
    """
    d = _prepare(p, (objectives,), promises, subject, randomize)
    shift = max(F(0), max(max(v[0]) for v in d.gains))
    best = None
    pairs = 0
    for i, j in _edges(p.h, d.constrained):
        rows = tuple(
            Pair((g[i], g[j]), (shift - v[0][i], shift - v[0][j]))
            for v, g in zip(d.gains, d.slack, strict=True)
        )
        hit = worst(rows, 0, d.distribution, randomize=randomize)
        pairs += 1
        if best is None or hit.regret > best.regret:
            best, edge = hit, (i, j)
    assert best is not None and best.regret >= 0
    return Finding(
        best.regret,
        _weights(p.h, *edge, best.t),
        tuple((w, d.points[a]) for a, w in best.mix),
        len(d.points),
        pairs,
    )


def _at(values, i, j, t):
    return values[i] + (values[j] - values[i]) * t


def _zeros(q, i, j):
    yield F(0)
    yield F(1)
    if q[i] * q[j] < 0:
        yield q[i] / (q[i] - q[j])


def _stationary(d, i, j, a, b):
    """Stationary points of the advantage numerators, not of the ratios."""
    yield F(0)
    yield F(1)
    q, r = d.slack[a], d.slack[b]
    u, v = q[j] - q[i], r[j] - r[i]
    for x, y in zip(d.gains[a], d.gains[b], strict=True):
        dx, dy = x[j] - x[i], y[j] - y[i]
        quadratic = u * dy - v * dx
        linear = u * y[i] + q[i] * dy - v * x[i] - r[i] * dx
        if quadratic < 0:
            t = -linear / (2 * quadratic)
            if 0 < t < 1:
                yield t


def find_violation(p, levels, promises, subject, *, randomize):
    """A rational lexicographic improvement at one law, or None if none exists.

    Each level has one affine Row per model. 'priority' is zero-based. This
    returns a witness of strict improvement, not a largest regret or gain.
    """
    d = _prepare(p, levels, promises, subject, randomize)

    def test(i, j, t, mix):
        for k in range(len(d.gains[0])):
            z = sum(w * _at(d.gains[a][k], i, j, t) for w, a in mix)
            if z < 0:
                break
            if z > 0:
                return Violation(
                    k, z, _weights(p.h, i, j, t), tuple((w, d.points[a]) for w, a in mix)
                )
        return None

    for i, j in _edges(p.h, d.constrained):
        for a, q in enumerate(d.slack):
            for t in _zeros(q, i, j):
                if _at(q, i, j, t) >= 0 and (hit := test(i, j, t, ((F(1), a),))):
                    return hit
        if not randomize or not d.constrained:
            continue
        for a, q in enumerate(d.slack):
            if max(q[i], q[j]) <= 0:
                continue
            for b, r in enumerate(d.slack):
                if a == b or min(r[i], r[j]) >= 0:
                    continue
                for t in _stationary(d, i, j, a, b):
                    x, y = _at(q, i, j, t), _at(r, i, j, t)
                    if x > 0 > y:
                        mix = ((-y / (x - y), a), (x / (x - y), b))
                        if hit := test(i, j, t, mix):
                            return hit
    return None


def _shop(totals, costs):
    """One direct read allowed. Model means in totals, payment in costs."""
    from decide import each, saving
    from physical import Bill, Budget, Count, Device, Query, Request, World

    keys = "abc"
    actions = [
        Request(k, "S0", (i,), tier=1, exclude=tuple(j for j in keys if j != k))
        for i, k in enumerate(keys)
    ]
    worlds = []
    for h, mean in enumerate(totals):
        mass = tuple(F(int(i == h), 3) for i in range(len(totals)))
        for level in range(3):
            truth = tuple(int(level < n) for n in mean)
            reads = {k: (truth[i],) for i, k in enumerate(keys)}
            worlds.append(World(mass, truth, reads, mode=str(h)))

    def price(batch, reads, mode):
        return Bill(exec=costs[int(mode)][batch[0].ids[0]])

    cap = Budget(Bill(exec=max(map(max, costs))))
    q = Query(cap, 1, (Count("direct", 1),), min_score=1, tp=3, fp=0, fn=0, monitor=("b",))
    p = Space(q, Device(1, price=price, complete=True), actions, worlds)
    f = tuple(saving(p, tuple(int(j == h) for j in range(p.h))) for h in range(p.h))
    return p, f, each(p, (1,) * p.h)


def _audit(pool, x, levels, g, hit, randomize):
    """Check a lower witness against exhaustive raw vectors and the actual inequalities."""
    w, mix = hit.weights, hit.comparator
    assert sum(w) == 1 and min(w) >= 0 and sum(t > 0 for t in w) <= 2
    assert 1 <= len(mix) <= 1 + int(randomize) and sum(t for t, _ in mix) == 1
    vectors = {(a.value, a.cost, a.covered, a.uses) for a in pool}
    for t, b in mix:
        assert t > 0 and (b.value, b.cost, b.covered, b.uses) in vectors

    def value(rows):
        return sum(w[i] * t * r.value(a) for i, r in enumerate(rows) for t, a in mix)

    assert value(g) >= 0
    gains = tuple(
        value(rows) - sum(w[i] * x.value(r) for i, r in enumerate(rows)) for rows in levels
    )
    if type(hit) is Finding:
        assert gains == (hit.regret,)
    else:
        assert all(t == 0 for t in gains[: hit.priority])
        assert gains[hit.priority] == hit.gain > 0


def _upper(pool, x, f, g, bound, randomize):
    """Check the upper bound without differentiating ratios or using the DP."""
    from itertools import combinations_with_replacement, permutations

    for i, j in combinations_with_replacement(range(len(f)), 2):
        data = []
        for y in pool:
            q, r = (g[k].value(y) if g else F(0) for k in (i, j))
            s, v = (f[k].value(y) - x.value(f[k]) for k in (i, j))
            cuts = {F(0), F(1)}
            if q * r < 0:
                cuts.add(q / (q - r))
            for t in cuts:
                if (1 - t) * q + t * r >= 0:
                    assert (1 - t) * s + t * v <= bound
            data.append((q, r, s, v, cuts))

        if not randomize or not g:
            continue
        for (q, r, s, v, c), (a, b, u, z, d) in permutations(data, 2):
            ok = [t for t in c | d if (1 - t) * q + t * r >= 0 >= (1 - t) * a + t * b]
            if not ok:
                continue

            def gap(t, q=q, r=r, a=a, b=b, s=s, v=v, u=u, z=z):
                return ((1 - t) * q + t * r) * ((1 - t) * u + t * z - bound) - (
                    (1 - t) * a + t * b
                ) * ((1 - t) * s + t * v - bound)

            # Reconstruct the quadratic on the closed sign interval in [0,1] units.
            left, right = min(ok), max(ok)
            l0, mid, l1 = map(gap, (left, (left + right) / 2, right))
            assert max(l0, l1) <= 0
            aa = 2 * (l0 + l1 - 2 * mid)
            bb = l1 - l0 - aa
            if aa < 0 and bb > 0 and 2 * aa + bb < 0:
                assert l0 - bb * bb / (4 * aa) <= 0


def _test():
    from dataclasses import replace
    from random import Random

    from common import common
    from decide import each
    from enumerate_exact import all_points
    from mesh import paired
    from runtime import Intent
    from search import Price

    def endpoint(levels, g):
        goals = [Intent(tuple((r[i],) for r in levels), (g[i],), coin) for i in range(p.h)]
        result = common(p, goals)
        assert result.status == "COMMON_OPTIMUM"
        return result.plan

    def compare(pool, f, g, x):
        hit = check_hull(p, f, g, x, randomize=coin)
        _audit(pool, x, (f,), g, hit, coin)
        _upper(pool, x, f, g, hit.regret, coin)
        violation = find_violation(p, (f,), g, x, randomize=coin)
        assert (violation is None) == (hit.regret == 0)
        if violation:
            _audit(pool, x, (f,), g, violation, coin)
        return hit

    p = paired()
    f = tuple(Row(Price((0, 0), w)) for w in ((1, 0), (0, 1)))
    g = each(p, (F(1, 2),) * 2)
    for coin in (False, True):
        x = endpoint((f,), g)
        hit = compare(all_points(p), f, g, x)
        assert hit.regret == F(1, 2) and hit.weights == (F(1, 2),) * 2
    print("paired: vertex optima, regret 1/2 at midpoint (pure and mixed)")

    p, f, g = _shop(((1, 2, 0), (1, 2, 0), (1, 3, 0)), ((3, 5, 4), (3, 5, 1), (3, 5, 2)))
    for coin in (False, True):
        x = endpoint((f,), g)
        hit = compare(all_points(p), f, g, x)
        assert hit.regret == (Quad(5, -2, 6) if coin else 0)
        if coin:
            assert hit.weights == (0, Quad(3, -1, 6), Quad(-2, 1, 6))
    print("3 models: pure 0, mixed 5-2*sqrt(6) at (0,3-sqrt(6),sqrt(6)-2)")

    p, f, g = _shop(((1, 2, 0), (1, 3, 0)), ((10, 19, 2), (10, 19, 6)))
    u = tuple(Row(Price((0, 0), uses=w + (0, 0))) for w in ((1, 0), (0, 1)))
    for coin in (False, True):
        x = endpoint((f, u), g)
        pool = all_points(p)
        assert compare(pool, f, g, x).regret == 0
        v = find_violation(p, (f, u), g, x, randomize=coin)
        if coin:
            _audit(pool, x, (f, u), g, v, coin)
            assert v.priority == 1 and v.gain == F(2, 5) and v.weights == (F(1, 2),) * 2
        else:
            assert v is None
    print("isolated midpoint: priority 0 regret 0, priority 1 gain 2/5")

    rng = Random(9201)
    cases = 0
    for index in range(16):
        h = index % 4 + 1
        means = tuple((rng.randrange(2, 4), rng.randrange(4), rng.randrange(4)) for _ in range(h))
        fees = tuple(tuple(rng.randrange(1, 7) for _ in range(3)) for _ in range(h))
        p, f, g = _shop(means, fees)
        pool = all_points(p)

        def get(k, pool=pool, means=means):
            return next(
                z
                for z in pool
                if z.policy.move.keys == ("abc"[k],) and z.value == tuple(t[k] for t in means)
            )

        a, b = get(0), get(1)
        for coin in (False, True):
            x = Lottery(((F(1, 2), a), (F(1, 2), b)) if coin else ((F(1), a),))
            for floors in (g, ()):
                compare(pool, f, floors, x)
                cases += 1
    print("exhaustive lower and quadratic upper checks:", cases, "seed 9201")

    for obj, pr, plan, coin in (
        (f[:-1], g, x, True),
        (f, g[:-1], x, True),
        (f, g, x, False),
        (f, each(p, (4,) * p.h), x, True),
        (f, g, Lottery(((F(1), replace(a, cost=(0,) * p.h)),)), False),
    ):
        try:
            check_hull(p, obj, pr, plan, randomize=coin)
        except ValueError:
            continue
        raise AssertionError("malformed query accepted")
    print("rejections: 5")


if __name__ == "__main__":
    _test()
