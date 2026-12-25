"""T93. Independent all-policy check on explicit hard rows. No runtime labels."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, product

from enumerate_exact import all_points
from moments_needed import analyze
from physical import Bill, Budget, Count, Device, Gate, Query, Request, Space, World
from search import evaluate

METRICS = ("utility", "cost", "coverage", "now", "late", "loss")


def _dot(a, b):
    return sum((u * v for u, v in zip(a, b, strict=True)), F(0))


def _minus(a, b):
    return tuple(u - v for u, v in zip(a, b, strict=True))


def _residual(row, orthogonal):
    """Exact Gram-Schmidt, without normalization or a choice of pivot columns."""
    for u in orthogonal:
        if overlap := _dot(row, u):
            scale = overlap / _dot(u, u)
            row = tuple(v - scale * w for v, w in zip(row, u, strict=True))
    return row


def _extend(start, rows):
    basis = list(start)
    for row in rows:
        if any(r := _residual(row, basis)):
            basis.append(r)
        if len(basis) == len(row):
            break
    return basis


def _point_masses(p):
    n = len(p.worlds)
    # Clone with point masses, keeping the *same* unobserved alternative rows.
    worlds = tuple(
        replace(w, mass=tuple(int(j == i) for i in range(n))) for j, w in enumerate(p.worlds)
    )
    return Space(p.q, p.device, p.spec.values(), worlds)


def _values(p, x):
    n = len(p.worlds)
    ideal = tuple(p.q.tp * min(p.k, sum(w.truth)) for w in p.worlds)
    return x.value, x.cost, x.covered, x.uses[:n], x.uses[n:], _minus(ideal, x.value)


def _directions(rows, metrics, mode):
    vectors = set()
    for metric in metrics:
        values = {r[METRICS.index(metric)] for r in rows}
        if mode == "absolute":
            vectors.update(values)
        else:
            vectors.update(_minus(x, y) for x, y in combinations(sorted(values), 2))
    return sorted(vectors)


def _witness(known, targets, n):
    """After deleting one direction, exhibit positive, indistinguishable laws."""
    basis = _extend([], known)
    for target in targets:
        if any(delta := _residual(target, basis)):
            scale = F(1, 2 * n) / max(map(abs, delta))
            a = tuple(F(1, n) + scale * v for v in delta)
            b = tuple(F(1, n) - scale * v for v in delta)
            assert sum(a) == sum(b) == 1 and min(a + b) > 0
            assert all(_dot(a, v) == _dot(b, v) for v in known)
            assert _dot(a, target) != _dot(b, target)
            return
    raise AssertionError("an extra moment was redundant")


def _verify(p, oracle, rows, metrics, mode, known):
    result = analyze(p, metrics, mode=mode, known=known)
    if not rows:
        assert result is None
        return None
    n = len(p.worlds)
    initial = ((1,) * n, *known)
    start = _extend([], initial)
    targets = _directions(rows, metrics, mode)
    expected = len(_extend(start, targets)) - len(start)
    assert result is not None and type(result.required) is int
    assert result.required == len(result.extra) == expected, (metrics, mode, expected, result)
    assert all(len(row) == n and all(type(v) in (int, F) for v in row) for row in result.extra)
    completed = _extend(start, result.extra)
    assert len(completed) == len(start) + expected
    assert len(_extend(completed, targets)) == len(completed)

    def play(plan):
        record = _values(oracle, evaluate(oracle, plan))
        assert record in rows
        return record

    for source in result.sources:
        assert source.metric in metrics
        j = METRICS.index(source.metric)
        actual = play(source.left)[j]
        if source.right is not None:
            actual = _minus(actual, play(source.right)[j])
        else:
            assert mode == "absolute"
        assert actual == source.vector
    for i in range(expected):
        keep = result.extra[:i] + result.extra[i + 1 :]
        _witness((*initial, *keep), targets, n)
    return expected


def _worlds(data):
    # These deliberately poor nominal columns do not describe the unknown law.
    return tuple(
        World((int(j == 0), int(j == 1), F(int(j < 2), 2)), y, r, m)
        for j, (y, r, m) in enumerate(data)
    )


def _cases():
    bits = tuple(product((0, 1), repeat=2))
    a, b = Request("a", "S0", (0,)), Request("b", "S0", (1,))
    dev = Device(0, complete=True)
    q = Query(Budget(Bill(exec=2)), k=1, fn=F(3, 2), tp=2, fp=F(2, 3), monitor=("a",))
    solo = _worlds((y, {"a": (y[0],)}, "") for y in bits)
    yield "single", Space(replace(q, min_score=1), dev, (a,), solo)
    yield "no_slots", Space(replace(q, k=0), dev, (a,), solo)
    yield "cannot_buy", Space(replace(q, budget=Budget(Bill())), dev, (a,), solo)

    both = _worlds((y, {"a": (y[0],), "b": (y[1],)}, "") for y in bits)
    full = replace(q, coverage=(Count("direct", 2),), k=2)
    yield "two_slots", Space(full, dev, (a, b), both)

    # Truth and raw readings agree. Only the settled bill distinguishes the rows.
    def tariff(batch, raw, mode):
        return Bill(exec=int(mode) if batch[0].key == "signal" else 1)

    reads = {"signal": (1,), "a": (1,)}
    rule = replace(q, budget=Budget(Bill(exec=4)))
    same = _worlds(((1,), reads, str(fee)) for fee in (1, 2, 3))
    pair = (Request("signal", "S4", (0,)), a)
    yield "bill_only", Space(rule, replace(dev, price=tariff), pair, same)

    failed = _worlds((y, {"a": (0,) if not y[0] else (), "b": (y[1],)}, "") for y in bits)
    for name, ids in (("paid_failure", (0, 1)), ("hard_failure", (0,))):
        rule = replace(q, coverage=(Count("direct", 1, ids),))
        yield name, Space(rule, dev, (a, b), failed)

    for kind in ("S1", "S2"):
        g = Request("g", kind, (1, 0), gates=(Gate(), Gate(1, 1)), exclude=("a", "b"))
        data = []
        for y in (*bits, bits[0]):
            if kind == "S1":
                raw = (F(3, 4) if any(y) else F(1, 4),)
            else:
                raw = (int(not any(y)), y[1], y[0], 0) if sum(y) < 2 else (0, 0, 0, 1)
            data.append((y, {"a": (y[0],), "b": (y[1],), "g": raw}, ""))
        rule = replace(
            q,
            budget=Budget(Bill(exec=3)),
            coverage=(Count("logical", 2),),
            monitor=("g", "a"),
            min_score=1,
        )
        yield kind, Space(rule, replace(dev, width=2), (a, b, g), _worlds(data))

    # An unrelated zero-mass mode can force a pre-dispatch tuning release.
    def price(batch, raw, mode):
        r = batch[0]
        return Bill(**{r.account: 2 if r.key == "a" and mode == "shock" else 1})

    specs = (
        Request("v", "view", (0, 1)),
        replace(a, when=(("v", (1,)),)),
        Request("h", "S0", (0,), tier=1, anchor_for="a"),
        replace(b, tier=1),
    )
    data = [
        (y, {"a": (F(1, 2),), "v": (int(j != 2),), "h": (y[0],), "b": (y[1],)}, mode)
        for j, (y, mode) in enumerate(zip((*bits, bits[0]), ("", "", "", "shock", ""), strict=True))
    ]
    for total in (2, 3):
        budget = Budget(
            Bill(part=1, exec=2, tune=1), minimize=("part", "exec", "tune"), earmark=(total, 1)
        )
        rule = replace(q, budget=budget, monitor=("h",))
        yield (
            f"total_{total}",
            Space(rule, Device(1, price=price, complete=True), specs, _worlds(data)),
        )


def _faces(p, rows):
    # A binary feature known to have expectation zero. Retain the excluded
    # worlds in every feasibility check, projecting only the target vectors.
    y = tuple(w.truth[0] for w in p.worlds)
    face = tuple(i for i, t in enumerate(y) if not t)
    if not face:
        return 0
    columns = tuple(zip(*(w.mass for w in p.worlds), strict=True))
    for mode in ("contrast", "absolute"):
        targets = _directions(rows, METRICS, mode)
        for use_mix in (False, True):
            if use_mix:
                result = analyze(p, METRICS, mode=mode, components=True)
                target = [tuple(_dot(v, m) for m in columns) for v in targets]
                support = tuple(range(p.h))
            else:
                result = analyze(p, METRICS, mode=mode, known=(y,), measured=(0,))
                target = [tuple(v[i] for i in face) for v in targets]
                support = face
            if not rows:
                assert result is None
                continue
            assert result.support == support
            extra = [tuple(v[i] for i in support) for v in result.extra]
            start = [(1,) * len(support)]
            complete = _extend(start, extra)
            assert len(_extend(start, target)) == len(complete) == 1 + result.required
            assert len(_extend(complete, target)) == len(complete)
            mu = (F(1, len(support)),) * len(support)
            fit = result.representative(additions=tuple(_dot(v, mu) for v in extra))
            actual = tuple(fit[j] for j in support)
            assert sum(actual) == 1 and min(fit) >= 0
            assert all(_dot(v, actual) == _dot(v, mu) for v in target)
    return 4


def check():
    checked = witnesses = faces = 0
    print("case vectors utility(C,A) all(C,A) all+known(C,A)")
    for name, p in _cases():
        oracle = _point_masses(p)
        rows = [_values(oracle, x) for x in all_points(oracle)]
        faces += _faces(p, rows)
        n = len(p.worlds)
        y = tuple(w.truth[0] for w in p.worlds)
        known = (y, tuple(2 * v + 3 for v in y), (F(1, 3),) * n)
        settings = [((m,), ()) for m in METRICS]
        basis = tuple(tuple(int(i == j) for i in range(n)) for j in range(1, n))
        settings += [
            (METRICS, ()),
            (METRICS, known),
            (("utility", "loss"), known),
            (("cost", "coverage", "late"), basis),
        ]
        report = []
        for metrics, given in settings:
            ranks = []
            for mode in ("contrast", "absolute"):
                rank = _verify(p, oracle, rows, metrics, mode, given)
                checked += 1
                witnesses += rank or 0
                ranks.append(rank)
            if rows and (metrics == ("now",) or given is basis):
                assert ranks == [0, 0]
            if rows and metrics == ("late",) and name in ("total_2", "total_3"):
                assert bool(ranks[0]) == (name == "total_3")
            if metrics in (("utility",), METRICS):
                report.append(",".join(map(str, ranks)))
        if name in ("S1", "S2"):
            assert any(x[3][0] and x[1][0] == 1 for x in rows)
        print(name, len(rows), *report if rows else ("infeasible",))
    print("rank checks", checked, "source and deletion witnesses", witnesses, "face or mix", faces)


if __name__ == "__main__":
    check()
