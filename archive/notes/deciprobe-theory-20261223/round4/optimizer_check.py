"""T92 end-to-end analytic examples on public synthetic contracts, plus independent checks."""

from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random

from catalogue import Family
from common import common
from decide import Row, each, saving
from enumerate_exact import all_points
from generate import Domain, direct
from mosaic import Mosaic
from omissions import Projection
from optimizer import Demand, choose, prepare
from physical import Bill, Budget, Count, Device, Feedback, Missing, Query, Request, Space, World
from physical_check import requires
from portfolio import fixed
from runtime import Intent
from search import Illegal, Price


def _accept(a):
    return "AVAILABLE"


def _run(x, j, coin=0):
    # This stand-in backend is created AFTER optimization. The subject sees neither j nor this table.
    return x.execute(
        observe=lambda wave: x.problem.predict(wave.keys, j),
        randbelow=lambda n: n - 1 if coin else 0,
    )


def _join(coverage, cap):
    d = Domain("synthetic-join", "join", tuple(("doc", str(i)) for i in range(4)))
    query = Query(Budget(Bill(exec=cap)), coverage=(Count(coverage, 4),), min_score=1)

    def laws(r):
        for y in product((0, 1), repeat=4):

            def signal(a, y=y):
                v = tuple(y[i] for i in a.ids)
                if a.kind != "S2":
                    return (max(v),)
                return (int(not sum(v)), *(b * int(sum(v) == 1) for b in v), int(sum(v) > 1))

            yield World((F(9 ** (4 - sum(y)), 10000),), y, {a.key: signal(a) for a in r.requests})

    return prepare(
        d,
        query,
        Device(0, complete=True),
        (0,),
        (Family(kind, 0, side="L", mode="packed", fresh=True) for kind in ("S1", "S2")),
        admit=_accept,
        hypotheses=laws,
        staircase=True,
    )


def contracts():
    demand = Demand(("cost",), "weighted", False, prior=(1,), epsilon=0)
    for coverage, cap, charge in (("logical", 5, F(938, 625)), ("direct", 5, 4), ("logical", 4, 4)):
        bundle = _join(coverage, cap)
        a = choose(bundle, demand)
        assert a.status == "OPTIMAL" and a.proof.fixed == (-charge,), a.proof.fixed
        traces = [_run(a, j) for j in range(16)]
        for w, r in zip(bundle.problem.worlds, traces, strict=True):
            assert r.status == "FROZEN" and not r.evidence.owed
            assert set(r.final.returned) == {i for i, x in enumerate(w.truth) if x}
        paid = sum(
            w.mass[0] * r.spent.exec for w, r in zip(bundle.problem.worlds, traces, strict=True)
        )
        assert paid == charge
        print(
            "join",
            coverage,
            cap,
            traces[0].records[0].action.keys[0],
            paid,
            "max",
            max(r.spent.exec for r in traces),
        )
    x = _join("logical", 5)
    fixed_scan = fixed(x.problem, range(4), 0, (1,))
    limited = choose(x, demand, calls=0, baselines=(fixed_scan,))
    assert limited.status == "FEASIBLE" and _run(limited, 0).spent.exec == 4
    empty = choose(x, demand, calls=0)
    assert empty.status == "UNRESOLVED"
    requires(Illegal, lambda: _run(empty, 0))
    print("no solver calls", limited.status, limited.proof.lower, empty.status)


def _arms(cap, *, summaries=(), coverage=(), complete=True):
    d = Domain("no-frequency", "filter", (("A",), ("B",)))

    def table(registry):
        for j, y in enumerate(((1, 0), (0, 1))):
            reads = {a.key: (j,) if a.kind == "S4" else (y[a.ids[0]],) for a in registry.requests}
            yield World((), y, reads)

    def price(batch, raw, mode):
        return Bill(exec=1 if batch[0].kind == "S4" else 2)

    q = Query(Budget(Bill(exec=cap)), 1, coverage, min_score=1, fn=0)
    return prepare(
        d,
        q,
        Device(0, price=price, complete=complete),
        (0,),
        (),
        admit=_accept,
        extra=(Request("rank", "S4", (0, 1)),),
        hypotheses=table,
        summaries=summaries,
    )


def ambiguity():
    raw = _arms(2)
    assert raw.unweighted and len(raw.vertices) == 2
    utility = Demand(("utility",), "hull", True)
    opposed = choose(raw, utility)
    assert (
        opposed.status == "NEED_PREFERENCE_OR_SIGNAL"
        and not opposed.plan
        and opposed.proof.feasible
    )
    requires(Illegal, lambda: _run(opposed, 0))
    requires(ValueError, lambda: choose(raw, replace(utility, risk="common")))
    requires(Missing, lambda: _arms(2, complete=False))
    requires(Missing, lambda: _arms(2, summaries=None))
    requires(ValueError, lambda: _arms(2, summaries=(((1, 0), 2, 2),)))
    for coefficients in ({0: 1, 1: 0}, {0, 1}):
        requires(TypeError, lambda v=coefficients: _arms(2, summaries=((v, F(2, 3), F(3, 4)),)))
    requires(ValueError, lambda: Demand(("utility",), "worst", True, (1,)))
    worst = replace(utility, risk="worst")
    a = choose(raw, worst)
    b = choose(raw, replace(worst, randomize=False))
    assert a.proof.fixed == (F(1, 2),) and b.proof.fixed == (0,)
    assert {_run(a, 0, t).final.returned for t in (0, 1)} == {(), (0,)}
    print("no frequencies", opposed.status, "worst pure", *b.proof.fixed, "mixed", *a.proof.fixed)
    paid = choose(_arms(3), utility)
    assert paid.status == "COMMON_OPTIMUM"
    for j in (0, 1):
        r = _run(paid, j)
        assert (
            r.records[0].action.keys == ("rank",) and r.final.returned == (j,) and r.spent.exec == 3
        )
    short = choose(_arms(3), replace(utility, priorities=("utility", "cost")))
    assert short.status == "NEED_PREFERENCE_OR_SIGNAL"
    limited = _arms(2, summaries=(((1, 0), F(2, 3), F(3, 4)),))
    same = choose(limited, utility)
    assert same.status == "COMMON_OPTIMUM" and _run(same, 0).records[0].action.keys == (
        direct(0, 0),
    )
    assert choose(limited, replace(worst, randomize=False)).proof.fixed == (F(2, 3),)
    print("paid signal", paid.status, "cost tie-break", short.status, "one moment", same.status)
    high = choose(raw, replace(utility, floor=F(3, 4)))
    impossible = choose(raw, replace(utility, floor=2))
    hard = choose(_arms(2, coverage=(Count("direct", 2),)), utility)
    assert (high.status, impossible.status, hard.status) == (
        "JOINT_CONFLICT",
        "INDIVIDUAL_CONFLICT",
        "HARD_INFEASIBLE",
    )
    print("three conflicts", high.status, impossible.status, hard.status)


def projections():
    d = Domain("missing", "filter", tuple((str(i),) for i in range(4)))

    def table(r):
        for i, w in enumerate((7, 1, 1, 1)):
            y = tuple(int(i == j) for j in range(4))
            yield World((F(w, 10),), y, {a.key: (y[a.ids[0]],) for a in r.requests})

    x = prepare(
        d,
        Query(Budget(Bill(exec=3)), 1, min_score=1, fn=0),
        Device(0, complete=True),
        (0,),
        (),
        extra=(Request("extra", "S4", tuple(range(4))),),
        admit=lambda a: "UNOBSERVED" if a.kind == "S4" else "AVAILABLE",
        hypotheses=table,
    )
    demand = Demand(("utility",), "weighted", False, (1,))
    inner = choose(x, demand)
    assert inner.scope == "KNOWN_ONLY" and inner.missing == ("extra",)
    assert inner.proof.fixed == (F(9, 10),)
    for fee in (1, 3):
        attestation = Projection((("exec", fee),), False, True)
        a = choose(x, demand, projection=attestation)
        assert a.status == ("OPEN" if fee == 1 else "CLOSED")
        assert a.proof.lower == F(9, 10) and a.proof.upper == (1 if fee == 1 else F(9, 10))
        assert _run(a, 0).final.returned == (0,)
        print("omitted", inner.scope, fee, a.status, a.proof.lower, a.proof.upper)
        for limit in (0, 1, 2, 7):
            c = choose(x, demand, projection=attestation, calls=limit, expansions=limit)
            assert max(c.proof.calls, c.proof.expansions) <= limit
            assert c.proof.lower is None or c.proof.lower <= a.proof.lower
            assert c.proof.upper is None or c.proof.upper >= a.proof.upper


def compressed():
    from mosaic_demo import build

    n = 3

    def table(r):
        for y in product((0, 1), repeat=n):
            yield World((F(1, 2**n),), y, {a.key: (y[a.ids[0]],) for a in r.requests})

    d = Domain("three-items", "filter", tuple((str(i),) for i in range(n)))
    x = prepare(
        d,
        Query(Budget(Bill(exec=2)), 1, min_score=1, fn=0),
        Device(0, width=2, complete=True),
        (0,),
        (),
        admit=_accept,
        hypotheses=table,
    )
    obj = Demand(("utility", "cost"), "worst", False)
    a = choose(x, obj)
    assert a.engine == "T91" and a.proof.fixed == (F(3, 4), -F(3, 2))
    b = choose(x, replace(obj, risk="common"))
    assert b.status == "COMMON_OPTIMUM" and b.engine == "T91"
    for j in range(8):
        for answer in (a, b):
            assert _run(answer, j).status == "FROZEN"
    p = build()
    c = choose(p, Demand(("utility",), "worst", False))

    def read(orders):
        return Feedback(((0,),), Bill(exec=1 if orders[0].key in ("g", "l") else 3))

    end = c.execute(observe=read, randbelow=None)
    assert c.proof.fixed == (F(319, 400),) and not end.returned and end.spent.exec <= 7
    print("native lift", a.engine, *a.proof.fixed, "blocks", p.n, c.engine, *c.proof.fixed)


def edges():
    from compile_space import compile_space
    from mesh import paired

    p = paired()
    total = 0
    for space in (p, compile_space(p).engine):
        for coin in (False, True):
            for priorities in (("cost",), ("cost", "coverage")):
                demand = Demand(priorities, "hull", coin, floor=F(1, 2))
                answer = choose(space, demand)
                assert answer.proof.status == "COMMON_OPTIMUM"
                assert answer.status == "NEED_PREFERENCE_OR_SIGNAL" and answer.plan is None
                proof = answer.interior
                assert proof.weights == (F(1, 2), F(1, 2))
                assert (proof.regret if len(priorities) == 1 else proof.gain) == F(1, 2)
                limited = choose(space, demand, calls=70)
                assert limited.status in ("UNRESOLVED", "UNRESOLVED_HULL") and not limited.plan
                total += 1
    print("vertex agreement reversed", total, "law", F(1, 2), "gap", F(1, 2))


def hard_rows():
    # A row becomes zero-mass after restricting the possible laws, but still
    # vetoes every direct call. A zero mean fee is not a hard resource proof.
    d = Domain("mode", "filter", (("a",),))
    q = Query(Budget(Bill(exec=1)), coverage=(Count("direct", 1),))

    def rows(reg):
        for j in (0, 1):
            yield World((1 - j, j), (1,), {reg.requests[0].key: (1,)}, str(j))

    dev = Device(0, price=lambda batch, raw, mode: Bill(exec=1 + int(mode)), complete=True)
    x = prepare(d, q, dev, (0,), (), admit=_accept, hypotheses=rows, summaries=(((1, 0), 1, 1),))
    assert x.vertices == ((1, 0),) and x.problem.worlds[1].mass == (0,)
    assert choose(x, Demand(("utility",), "hull", False)).status == "HARD_INFEASIBLE"


def profiles():
    """Direct optimization over complete histories for three unknown lexicographic profiles."""
    rng = Random(2401)
    req = [Request("v", "S4", (0, 1)), Request("a", "S0", (0,)), Request("b", "S0", (1,))]
    ws = []
    for j, y in enumerate(((1, 0), (0, 1), (0, 0))):
        ws.append(
            World(
                ((F(3, 4), F(1, 4), 0)[j], (F(1, 5), F(3, 5), F(1, 5))[j]),
                y,
                {"v": (j % 2,), "a": (1,), "b": (1,)},
                str(j),
            )
        )
    p = Space(Query(Budget(Bill(exec=2)), k=1, monitor=("v",)), Device(1, complete=True), req, ws)
    pts = all_points(p)

    def row():
        return Row(
            Price(
                (rng.randrange(3), rng.randrange(3)),
                (rng.randrange(2), rng.randrange(2)),
                (rng.randrange(2), rng.randrange(2)),
                tuple(rng.randrange(-3, 4) for _ in range(4)),
            ),
            rng.randint(-2, 2),
        )

    def goal():
        return Intent(((row(), row()), (row(),)), (row(),) if rng.randrange(2) else (), False)

    def opt(g):
        vals = {
            i: tuple(min(r.value(pt) for r in grp) for grp in g.levels)
            for i, pt in enumerate(pts)
            if all(r.value(pt) >= 0 for r in g.promises)
        }
        return set(vals), {i for i, v in vals.items() if v == max(vals.values())}

    counts = Counter()
    for _ in range(80):
        gs = (goal(), goal(), goal())
        ok, best = zip(*(opt(g) for g in gs), strict=True)
        if any(not x for x in ok):
            status = "INDIVIDUAL_CONFLICT"
        elif not set.intersection(*ok):
            status = "JOINT_CONFLICT"
        elif not set.intersection(*best):
            status = "NEED_PREFERENCE_OR_SIGNAL"
        else:
            status = "COMMON_OPTIMUM"
        v = common(p, gs)
        assert v.status == status, (v.status, status)
        counts[status] += 1
        if v.plan:
            assert all(all(v.plan.value(r) >= 0 for r in g.promises) for g in gs)
    print("profiles", len(pts), dict(sorted(counts.items())))


def frontiers():
    from mosaic_check import flatten, price, shape, trials
    from mosaic_pure import frontier

    total = labels = 0
    for t in trials():
        p = flatten(t)[0]
        b = Mosaic(t.q, t.blocks, width=t.width, shape=shape, price=price, complete=True)
        basis = tuple(tuple(int(i == j) for j in range(p.h)) for i in range(p.h))
        rows = (
            each(p)
            + tuple(saving(p, w) for w in basis)
            + (Row(Price((0, 0), uses=(1, -1, -1, 1))),)
        )

        def point(x, rows=rows):
            return tuple(r.value(x) for r in rows)

        original = set(map(point, all_points(p)))
        compact = set(map(point, frontier(b, rows)))
        assert compact <= original
        for candidate in original:
            assert any(all(a >= v for a, v in zip(y, candidate, strict=True)) for y in compact)
        for candidate in compact:
            assert not any(
                y != candidate and all(a >= v for a, v in zip(y, candidate, strict=True))
                for y in compact
            )
        total += 1
        labels += len(compact)
    print("labeled to block Pareto frontiers", total, "retained", labels)


def demo():
    contracts()
    ambiguity()
    projections()
    hard_rows()
    compressed()
    edges()


if __name__ == "__main__":
    demo()
    profiles()
    frontiers()
