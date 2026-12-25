"""T94 independent checks by full labeled policies, determinants and exposed ties."""

from fractions import Fraction as F
from itertools import combinations, pairwise
from random import Random

from decide import Row
from decision_rank import solve
from enumerate_exact import all_points
from physical import Bill, Budget, Count, Device, Query, Request, Space, World
from search import Illegal, Price, evaluate


def _dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def _sub(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def _axes(n):
    return tuple(tuple(int(j == i) for j in range(n)) for i in range(n))


def _det(rows):
    if not rows:
        return 1
    return sum(
        (-1) ** j * a * _det(tuple(r[:j] + r[j + 1 :] for r in rows[1:]))
        for j, a in enumerate(rows[0])
        if a
    )


def _basis(rows):
    """Add a row iff there is a nonzero maximal minor."""
    kept = ()
    for row in rows:
        test = (*kept, row)
        if any(
            _det(tuple(tuple(v[j] for j in cols) for v in test))
            for cols in combinations(range(len(row)), len(test))
        ):
            kept = test
    return kept


def _normal(rows, n):
    assert len(rows) == n - 1
    return tuple((-1) ** j * _det(tuple(r[:j] + r[j + 1 :] for r in rows)) for j in range(n))


def _cell(u, scores):
    """Vertices of the closed optimality region of u, including all ties."""
    n = len(u)
    facets = _axes(n) + tuple(_sub(u, v) for v in scores if u != v)
    corners = set()
    for tight in combinations(facets, n - 1):
        ray = _normal(tight, n)
        if total := sum(ray):
            w = tuple(F(x, total) for x in ray)
            if all(_dot(w, f) >= 0 for f in facets):
                corners.add(w)
    return tuple(sorted(corners))


def _center(corners):
    return tuple(F(sum(xs), len(corners)) for xs in zip(*corners, strict=True))


def _means(rows, w):
    return tuple(_dot(u, w) for u in rows)


def _winners(w, scores):
    values = _means(scores, w)
    best = max(values)
    return {s for s, v in zip(scores, values, strict=True) if v == best}


def _necessity(base, extra, cells):
    """For each removed input, exhibit indistinguishable laws with disjoint winners."""
    h = len(base[0])
    scores = tuple(cells)
    for j, drop in enumerate(extra):
        keep = _basis(base + extra[:j] + extra[j + 1 :])
        d = next(
            v
            for fill in combinations(_axes(h), h - len(keep) - 1)
            if _dot(v := _normal(keep + fill, h), drop)
        )
        for a, b in combinations(scores, 2):
            if not _dot(_sub(a, b), d):
                continue
            tie = tuple(w for w in cells[a] if w in cells[b])
            if not tie or min(w := _center(tie)) <= 0:
                continue
            eps = min(t / abs(2 * z) for t, z in zip(w, d, strict=True) if z)
            left, right = (tuple(t + s * z for t, z in zip(w, d, strict=True)) for s in (eps, -eps))
            assert min(left + right) > 0 and sum(left) == sum(right) == 1
            assert _means(keep, left) == _means(keep, right)
            assert _winners(left, scores).isdisjoint(_winners(right, scores))
            break
        else:
            raise AssertionError("could not force a change of plan")
    return len(extra)


def _verify(p, objectives=None, known=(), *, all_limits=False):
    def score(x):
        return tuple(r.value(x) for r in objectives) if objectives else x.value

    def raw(x):
        return x.value, x.cost, x.covered, x.uses

    h = p.h
    policies = all_points(p)
    records = {raw(x) for x in policies}
    scores = tuple(dict.fromkeys(map(score, policies)))
    cells = {s: _cell(s, scores) for s in scores}
    active = tuple(s for s, vs in cells.items() if vs and min(_center(vs)) > 0)
    base = _basis(((1,) * h, *known))
    diffs = tuple(_sub(s, active[0]) for s in active)
    rank = len(_basis(base + diffs)) - len(base)
    exact = solve(p, objectives, known=known)
    assert exact.complete and rank == exact.lower == exact.upper
    assert len(_basis(base + exact.extra + diffs)) == len(base) + rank
    counterexamples = _necessity(base, exact.extra, cells)
    cases = set(_axes(h)) | {w for vs in cells.values() for w in vs}
    cases.update(_center(cells[s]) for s in active)
    limits = range(exact.calls + 1) if all_limits else {0, 1, max(exact.calls - 1, 0)}
    cuts = checks = 0

    def verify_point(x):
        assert raw(x) in records and raw(evaluate(p, x.policy)) == raw(x)

    def check(report, weights):
        assert report.known == known
        assert 0 <= report.lower <= rank <= report.upper <= h - len(base)
        assert len(report.extra) == report.upper
        assert len(_basis(base + report.extra)) == len(base) + report.upper
        if not report.complete:
            assert report.upper == h - len(base)
        assert len(set(report.scores)) == len(report.scores)
        witnessed = tuple(_sub(s, report.scores[0]) for s in report.scores)
        assert len(_basis(base + witnessed)) == len(base) + report.lower
        for s, w, x in zip(report.scores, report.witnesses, report.points, strict=True):
            verify_point(x)
            assert min(w) > 0 and sum(w) == 1
            assert s == score(x) and s in active and s in _winners(w, scores)
        for w in weights:
            x = report.plan_at(_means(known, w), _means(report.extra, w))
            verify_point(x)
            assert score(x) in _winners(w, scores)
            if report.complete:
                assert score(x) in report.scores
        return len(weights)

    checks += check(exact, sorted(cases))
    for limit in sorted(limits):
        report = solve(p, objectives, known=known, limit=limit)
        assert report.calls <= limit and report.complete == (limit >= exact.calls)
        if report.complete:
            assert report.lower == report.upper == rank
        else:
            cuts += 1
        checks += check(report, (_axes(h)[0], _center(_axes(h))))
    return rank, len(active), len(records), checks, cuts, counterexamples


def _arms(table, fees=None):
    """The table gives expected utility if the selected S0 is returned on success."""
    keys = tuple(map(str, range(len(table))))
    req = [
        Request(k, "S0", (j,), exclude=tuple(t for t in keys if t != k)) for j, k in enumerate(keys)
    ]
    worlds = []
    for h, col in enumerate(zip(*table, strict=True)):
        ticks = sorted({0, 4, *col})
        for a, b in pairwise(ticks):
            y = tuple(int(v > a) for v in col)
            mass = tuple(F((h == i) * (b - a), 4) for i in range(len(table[0])))
            worlds.append(World(mass, y, {k: (y[j],) for j, k in enumerate(keys)}, str(h)))

    def tariff(batch, reads, mode):
        return Bill(exec=fees[batch[0].ids[0]][int(mode)] if fees else 1)

    cap = max(map(max, fees)) if fees else 1
    q = Query(
        Budget(Bill(exec=cap)), 1, (Count("direct", 1),), min_score=1, tp=4, fn=0, monitor=("0",)
    )
    return Space(q, Device(0, complete=True, price=tariff), req, worlds)


def _group():
    req = (
        Request("a", "S0", (0,)),
        Request("b", "S0", (1,)),
        Request("g", "S1", (0, 1), exclude=("a", "b")),
    )
    table = [
        World(m, (a, b), {"a": (a,), "b": (b,), "g": (a | b,)})
        for m, (a, b) in zip(_axes(3), ((0, 0), (1, 0), (1, 1)), strict=True)
    ]
    q = Query(Budget(Bill(exec=3)), 1, (Count("logical", 2),), min_score=1, tp=2, fn=0)
    return Space(q, Device(0, complete=True), req, table)


def _hard():
    # Even the zero-mass row must complete the required direct judgment.
    p = Space(
        Query(Budget(Bill(exec=1)), coverage=(Count("direct", 1),)),
        Device(0, complete=True),
        (Request("a", "S0", (0,)),),
        (World((1,), (1,), {"a": (1,)}), World((0,), (1,), {"a": ()})),
    )
    assert not all_points(p)
    assert solve(p) is None and solve(p, limit=1) is None
    pending = solve(p, limit=0)
    assert not pending.complete and not pending.calls
    try:
        pending.plan_at()
    except Illegal:
        return
    raise AssertionError("zero-limit run issued an infeasible plan")


def verify():
    counts = []

    def run(*args, **kwargs):
        result = _verify(*args, **kwargs)
        counts.append(result[2:])
        return result[:2]

    a, b = (4, 0, 2), (0, 4, 2)
    tiny = F(1, 10**12)
    result = []
    for third in ((2, 2, 1), (2, 2, 2), (3, 3, 1), (2 + tiny, 2 + tiny, 1)):
        result.append(run(_arms((a, b, third)), all_limits=True))
    assert result == [(1, 2), (1, 3), (2, 3), (2, 3)]
    print("boundary, tie, hidden, narrow (rank, active)", result)

    p = _arms(((4, 0, 0, 2), (0, 4, 0, 2), (0, 0, 4, 2)))
    f, g = (1, -1, 0, 0), (0, 1, -1, 0)
    unrelated = (0, 0, 0, 1)
    known = ((), (unrelated,), (f,), (f, f, (3, 3, 3, 3)), (f, g), (unrelated, f, g))
    extra = [run(p, known=rows)[0] for rows in known]
    assert extra == [2, 2, 1, 1, 0, 0]
    print("known statistics, extra ranks", extra)
    cert = solve(p, known=(f, f))
    try:
        cert.plan_at((1, 0), (0,))
    except ValueError:
        pass
    else:
        raise AssertionError("inconsistent supplied statistics accepted")

    fees = ((1, 4, 3), (3, 1, 4), (4, 3, 1))
    price_rows = tuple(Row(Price((0, 0, 0), e), F(i - 1, 3)) for i, e in enumerate(_axes(3)))
    cost = run(_arms((a, b, (2, 2, 1)), fees), price_rows)
    grouped = run(_group(), tuple(Row(Price(e, e)) for e in _axes(3)), all_limits=True)
    assert cost == (2, 3) and grouped == (1, 2)
    print("cost", cost, "paid group vs direct", grouped)

    rng = Random(9401)
    for i in range(20):
        h = i % 4 + 1
        matrix = tuple(tuple(rng.randrange(5) for _ in range(h)) for _ in range(3 + i % 3))
        row = tuple(rng.randrange(-1, 2) for _ in range(h))
        known = (row,) if (i // 4) % 2 else ()
        obj = None
        if i >= 8:
            obj = tuple(
                Row(Price(e, uses=tuple(x * row[j] for x in e) + (0,) * h), F(j, h))
                for j, e in enumerate(_axes(h))
            )
        run(_arms(matrix), obj, known)
    print("seed 9401, random instances 20")
    _hard()
    print("hard zero-mass failure: no plan; zero-limit execution rejected")
    print(
        "instances, raw vectors, plan checks, interruptions, deletion pairs",
        len(counts),
        *map(sum, zip(*counts, strict=True)),
    )


if __name__ == "__main__":
    verify()
