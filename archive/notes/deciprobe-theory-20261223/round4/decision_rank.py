"""T94. Fewest linear inputs that always suffice to CHOOSE one optimal plan.

A scalar affine objective, unknown query-wide mixture of finitely many laws,
common hard feasibility, no law-specific promise. No mixture is guessed.
"""

from dataclasses import dataclass, field, replace
from fractions import Fraction as F

from decide import Row, _sum, each
from moments_needed import _eye, _fit, _Span, _sub, _vector
from mosaic import Mosaic
from optimizer import _extremes
from physical import Space, count, dot, ordered
from search import Illegal, search


def _optimize(p, rows, weights):
    price = _sum(weights, rows).price
    result = p.interval(price) if type(p) is Mosaic else search(p, price)
    if result.status not in ("OPTIMAL", "INFEASIBLE"):
        raise ArithmeticError("need an exact scalar maximizer")
    return result.point


@dataclass(frozen=True)
class Cover:
    lower: int
    upper: int
    complete: bool
    calls: int
    known: tuple
    extra: tuple
    scores: tuple
    witnesses: tuple
    points: tuple
    _problem: object = field(repr=False)
    _objectives: tuple = field(repr=False)

    def plan_at(self, known_means=(), extra_means=()):
        """No further physical solver calls on a complete cover.

        An interrupted cover has full identifying coordinates instead, and
        requires a separate exact scalar solve after they are supplied.
        """
        n = self._problem.h
        v = _vector(known_means, len(self.known)) + _vector(extra_means, self.upper)
        w = _fit(n, self.known + self.extra, v)
        if w is None:
            raise ValueError("inconsistent statistics")
        if self.complete:
            best = max(range(len(self.points)), key=lambda i: dot(self.scores[i], w))
            return self.points[best]
        point = _optimize(self._problem, self._objectives, w)
        if point is None:
            raise Illegal("no feasible physical policy")
        return point

    def execute(self, *, observe, known_means=(), extra_means=()):
        """Select by identified differences, then follow only the funded branches."""
        from decide import Lottery
        from runtime import Intent, run

        point = self.plan_at(known_means, extra_means)
        fixed = Lottery(((F(1), point),))
        # Preserve the component rows for validation. Do not use a fitted law
        # for prediction, state revision, or admission of a new promise.
        intent = Intent((self._objectives,), (), False)
        if type(self._problem) is Mosaic:
            return self._problem.run(intent, fixed, observe=observe, randbelow=None)
        return run(self._problem, intent, fixed, observe=observe, randbelow=None)


class _Limit(Exception):
    pass


def solve(p, objectives=None, *, known=(), limit=None):
    """Find an exact menu and its minimal linear dimension by scalar separation."""
    if type(p) not in (Space, Mosaic):
        raise TypeError("use a T66 or T87 problem")
    if limit is not None:
        count(limit)
    h = p.h
    rows = each(p) if objectives is None else ordered(objectives)
    if len(rows) != h or any(type(r) is not Row for r in rows):
        raise ValueError("one affine row per generating law required")
    rows = tuple(r.check(h) for r in rows)
    known = tuple(_vector(u, h) for u in ordered(known))
    menu = {}
    memo = {}
    center = (F(1, h),) * h

    def best(w):
        if w not in memo:
            if limit is not None and len(memo) >= limit:
                raise _Limit
            memo[w] = _optimize(p, rows, w)
        return memo[w]

    def complete(finished):
        span = _Span()
        span.add((1,) * h)
        for a in known:
            span.add(a)
        extra = []
        if menu:
            anchor = next(iter(menu))
            for v in menu:
                direction = _sub(v, anchor)
                if span.add(direction):
                    extra.append(direction)
        lower = len(extra)
        if not finished:
            for i in range(h):
                if span.add(_eye(h, i)):
                    extra.append(_eye(h, i))
        return Cover(
            lower,
            len(extra),
            finished,
            len(memo),
            known,
            tuple(extra),
            tuple(menu),
            tuple(w for w, x in menu.values()),
            tuple(x for w, x in menu.values()),
            p,
            rows,
        )

    def score(x):
        return tuple(r.value(x) for r in rows)

    def violation():
        examined = set()
        for u in menu:
            constraints = []
            for other in menu:
                if u != other:
                    diff = _sub(u, other)
                    constraints.append((diff, 0, max(diff)))
            # Each cell has at least its original strictly positive witness.
            for w in _extremes(h, constraints):
                if w in examined:
                    continue
                examined.add(w)
                candidate = best(w)
                v = score(candidate)
                gap = dot(w, _sub(v, u))
                assert gap >= 0
                if not gap:
                    continue
                if min(w) > 0:
                    return v, w, candidate
                # An optimizer at a boundary may never matter in the interior.
                # Move just far enough to preserve strict improvement.
                d = max(dot(center, _sub(old, v)) for old in menu)
                assert d >= 0
                t = gap / (2 * (gap + d))
                inside = tuple((1 - t) * m + t * c for m, c in zip(w, center, strict=True))
                point = best(inside)
                a = score(point)
                assert all(dot(inside, _sub(a, old)) >= gap / 2 for old in menu)
                return a, inside, point
        return None

    try:
        first = best(center)
        if first is None:
            return None
        menu[score(first)] = (center, first)
        while (sep := violation()) is not None:
            v, w, point = sep
            assert min(w) > 0 and v not in menu
            menu[v] = (w, point)
    except _Limit:
        return complete(False)
    return complete(True)


@dataclass(frozen=True)
class Regret:
    """Loss against the best plan informed of the law, still subject to the physical contract."""

    value: F
    plan: object
    vertices: tuple
    targets: tuple
    engine: str
    _problem: object = field(repr=False)
    _intent: object = field(repr=False)

    def execute(self, *, observe, randbelow):
        from runtime import run

        if type(self._problem) is Mosaic:
            return self._problem.run(self._intent, self.plan, observe=observe, randbelow=randbelow)
        return run(self._problem, self._intent, self.plan, observe=observe, randbelow=randbelow)


def bands(cover, bounds, *, randomize):
    """Exact worst-regret choice for linear error intervals on the original laws.

    Each bound is (coefficients, lower, upper). The caller supplies a *joint*
    valid set and explicitly accepts the regret criterion and coin permission.
    """
    from decide import Lottery
    from physical import Missing
    from robust import _master
    from runtime import Intent

    if type(randomize) is not bool:
        raise TypeError("explicit permission required")
    if not cover.complete:
        raise Missing("complete optimality cover required")
    p = cover._problem
    vertices = _extremes(p.h, bounds)
    table = {}
    for v, x in zip(cover.scores, cover.points, strict=True):
        table.setdefault(tuple(dot(u, v) for u in vertices), x)
    targets = tuple(max(row) for row in zip(*table, strict=True))
    rows = []
    for w, t in zip(vertices, targets, strict=True):
        quality = _sum(w, cover._objectives)
        rows.append(Row(quality.price, quality.target + t))
    intent = Intent((tuple(rows),), (), randomize)
    if targets in table:
        return Regret(
            F(0), Lottery(((F(1), table[targets]),)), vertices, targets, "common", p, intent
        )
    if randomize:
        values, parts, dual = _master(targets, table)
        choice = Lottery(parts)
        worst = max(_sub(targets, values))
        assert worst == -choice.score(rows)
        mean = tuple(dot(dual, v) for v in zip(*vertices, strict=True))
        assert worst == dot(dual, targets) - max(dot(mean, v) for v in cover.scores)
        return Regret(worst, choice, vertices, targets, "menu", p, intent)
    # A never-Bayes pure strategy may be the best deterministic compromise.
    exact = intent.plan(p)
    assert exact.status == "OPTIMAL"
    return Regret(-exact.fixed[0], exact.plan, vertices, targets, "physical", p, intent)


def _arms():
    from physical import Bill, Budget, Device, Query, Request, World

    req = tuple(Request(k, "S0", (i,)) for i, k in enumerate("abc"))
    rows = []
    for j in (0, 1):
        for z in (0, 1):
            y = (1 - j, j, z)
            rate = F(2 if z else 3, 5)
            masses = (rate * (1 - j), rate * j)
            rows.append(World(masses, y, {a.key: (y[a.ids[0]],) for a in req}))
    q = Query(Budget(Bill(exec=1)), k=1, fn=0, min_score=1)
    return Space(q, Device(0, complete=True), req, rows)


def _test():
    from itertools import combinations
    from math import comb

    from moments_needed import _bits, analyze
    from mosaic_demo import build
    from physical import Bill, Feedback, Space
    from physical_check import requires

    p = _arms()
    r = solve(p)
    assert r.complete and r.lower == r.upper == 1 and len(r.points) == 2
    assert solve(p, known=((1, 0),)).upper == 0
    c = solve(p, limit=1)
    assert not c.complete and c.lower == 0 and c.upper == 1
    for w in ((0, 1), (1, 0), (F(1, 2), F(1, 2))):
        for report in (r, c):
            supplied = tuple(dot(w, a) for a in report.extra)
            x = report.plan_at(extra_means=supplied)
            assert dot(w, x.value) == max(w)
            for j, row in enumerate(p.worlds):
                result = report.execute(
                    observe=lambda wave, j=j: p.predict(wave.keys, j), extra_means=supplied
                )
                assert result.status == "FROZEN" and result.spent.exec == 1
                i = "abc".index(x.policy.move.keys[0])
                assert result.final.returned == ((i,) if row.truth[i] else ())
    print("three actions", len(r.points), "decisive means", r.upper, "already known", 0)
    pure = bands(r, (), randomize=False)
    mixed = bands(r, (), randomize=True)
    assert pure.value == F(3, 5) and mixed.value == F(1, 2)
    assert pure.plan.parts[0][1].policy.move.keys == ("c",)
    for solution in (pure, mixed):
        for j in range(len(p.worlds)):
            run = solution.execute(
                observe=lambda a, j=j: p.predict(a.keys, j), randbelow=lambda n: 0
            )
            assert run.spent.exec == 1
    print("unbounded prior regret", pure.engine, pure.value, mixed.engine, mixed.value)
    checks = 0
    for i, j in combinations(range(11), 2):
        lo, hi = F(i, 10), F(j, 10)
        result = bands(r, (((1, 0), lo, hi),), randomize=True)
        a, b = max(0, 1 - 2 * lo), max(0, 2 * hi - 1)
        assert result.value == F(a * b, a + b)
        assert (result.engine == "common") == (result.value == 0)
        checks += 1
    requires(ValueError, lambda: bands(r, (((1, 0), 2, 2),), randomize=True))
    print("intervals", checks)
    # All assignments and no assumed frequencies. The target has only one direct seat.
    for n in (1, 2, 3):
        results = []
        for b in range(n + 1):
            base = _bits(n, b)
            h = len(base.worlds)
            worlds = [replace(w, mass=_eye(h, i)) for i, w in enumerate(base.worlds)]
            direct = Space(base.q, base.device, base.spec.values(), worlds)
            rank = solve(direct)
            assert rank.lower == rank.upper == comb(n, b) - 1
            full = analyze(direct, components=True)
            assert rank.upper <= full.required
            results.append(rank.upper)
        print("direct selection", n, *results)
    z = build(variant=True)
    report = solve(z)
    assert report.complete and report.upper == 1
    robust = bands(report, (), randomize=True)
    a, b = F(319, 400) - F(781, 1024), 1 - F(73, 100) ** 5 - (1 - F(73, 100) ** 4)
    assert robust.value == a * b / (a + b)
    print(
        "conditional blocks",
        z.n,
        "menu",
        len(report.points),
        "calls",
        report.calls,
        "regret",
        robust.value,
    )

    def receipt(orders):
        return Feedback(((0,),), Bill(exec=1 if orders[0].key in ("g", "l") else 3))

    for hit in (0, 1):
        outcome = report.execute(observe=receipt, extra_means=(report.extra[0][hit],))
        assert not outcome.returned and outcome.spent.exec <= 7
        assert (
            robust.execute(observe=receipt, randbelow=lambda n, hit=hit: hit * (n - 1)).spent.exec
            <= 7
        )


if __name__ == "__main__":
    _test()
