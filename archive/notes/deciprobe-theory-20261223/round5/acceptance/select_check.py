"""T97. Oracle checks independent of the public graph transitions or valuation."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import pairwise, product

from decide import Lottery, Row, each
from engine.contract import Contract, Denied
from engine.examples import signal, signal_backend
from engine.graph import Graph, Language, Model
from engine.guards import Board, Stock
from engine.plans import reduction
from engine.running import Receipt, Stop, run
from engine.solve import Demand, choose, difference, protect_baseline, regret
from engine.stats import Catalog, Source
from enumerate_exact import all_points
from generate import Domain, Registry
from mesh import paired
from physical import (
    Bill,
    Budget,
    Count,
    Device,
    Feedback,
    Missing,
    Query,
    Request,
    Space,
    Wave,
    World,
)
from runtime import Intent
from search import Price


def rejects(error, f):
    try:
        f()
    except error:
        return
    raise AssertionError("should reject")


def expected(mu):
    return Demand(("utility",), "weighted", False, mu)


def pilot():
    mu = (F(1, 2), F(1, 2))
    common = Demand(("utility",), "common", False)
    for cap in (2, 3):
        b, m, programs = signal(cap)

        def make(states, ban=False, b=b, m=m, programs=programs):
            language = Language(disabled={"S4"} if ban else ())
            return Graph(b, m, language).seed(programs.items()).grow(states=states)

        original = make(0)
        full = make(None)
        solo = make(None, True)
        ours = choose(original, expected(mu))
        direct = choose(solo, expected(mu))
        answer = choose(full, expected(mu))
        assert direct.lower == direct.upper == F(1, 2)
        assert answer.lower == answer.upper == (F(1, 2) if cap == 2 else 1)
        assert difference(answer, direct) == (answer.lower - direct.lower,) * 2
        assert ours.lower == answer.lower and ours.upper == 1
        assert ours.best_named == (("A", (F(1, 2),)),)
        assert len(original.nodes) <= 1 + 4 * 3 * 2
        co = choose(full, common)
        if cap == 2:
            assert co.status == "NEED_PREFERENCE_OR_SIGNAL" and co.safe and not co.plan
            assert choose(original, common).status == "UNRESOLVED"
            rejects(Denied, lambda co=co: co.execute(None))
        else:
            assert co.status == "COMMON_OPTIMUM" and co.plan and choose(original, common).plan
            assert len(original.nodes) == 14
            assert co.execute(signal_backend(0, failed=True)).status == "FROZEN"
        for i in (0, 1):
            out = ours.execute(signal_backend(i))
            assert out.status == "FROZEN"
            if cap == 3:
                assert out.final.returned == (i,) and out.spent.exec == 3
                assert tuple(z.ticket.wave.keys for z in out.records) == (
                    ("direction",),
                    (("A", "B")[i],),
                )
            else:
                assert out.spent.exec == 2 and out.final.returned == (() if i else (0,))
        for coin in (False, True):
            worst = choose(full, Demand(("utility",), "worst", coin))
            assert worst.lower == (1 if cap == 3 else F(1, 2) if coin else F(1, 4))
            gap = choose(full, regret(full, randomize=coin))
            assert gap.lower == (0 if cap == 3 else F(-1, 4) if coin else F(-1, 2))
            if cap == 2 and coin:
                assert len(worst.plan.parts) == 2
                rejects(Denied, lambda worst=worst: worst.execute(None))
                outputs = [
                    worst.execute(signal_backend(0), randbelow=coinflip)
                    for coinflip in (lambda n: 0, lambda n: n - 1)
                ]
                assert {r.final.returned for r in outputs} == {(), (0,)}
        goal = protect_baseline(full, "A", expected((0, 1)).compile(full))
        assert choose(full, goal).lower == (1 if cap == 3 else F(1, 4))
        print(
            "signal budget",
            cap,
            "prefixes",
            len(original.nodes),
            len(full.nodes),
            "named",
            ours.best_named[0][1][0],
            "chosen",
            ours.lower,
            "common",
            co.status,
        )
    for model in (
        replace(m, complete=False),
        replace(m, protocol="other"),
        replace(m, catalog=replace(m.catalog, source=replace(m.catalog.source, kind="ranking"))),
    ):
        rejects(Missing, lambda model=model: Graph(b, model))
    rejects(Missing, lambda: Graph(replace(b, hard=False), m))
    rejects(Missing, lambda: Graph(b, None))

    # Equal to a good raw as a Python dictionary key. Every row must itself
    # be canonicalizable, even if it has zero mass in every law.
    def malformed(i, f, wave):
        good = m.predict(0 if i == 2 else i, f, wave)
        return Feedback(((float(good.reads[0][0]),),), good.bill) if i == 2 else good

    rejects(Missing, lambda: Graph(b, replace(m, predict=malformed)).grow(states=None))
    rejects(Missing, lambda: choose(full, None))
    wrong = answer.execute(lambda ticket: Receipt(ticket, Feedback(((2,),), Bill(exec=1))))
    assert wrong.reason == "UNMODELED_RECEIPT" and wrong.spent.exec == 1 and not wrong.final
    stale = replace(answer, plan=Lottery(((F(1), replace(answer.plan.parts[0][1], value=(7, 7))),)))
    rejects(Denied, lambda: stale.execute(None))
    stale = replace(answer, plan=Lottery(((F(1), full.programs["A"]),)))
    rejects(Denied, lambda: stale.execute(None))


def adapt(p, *, good=(), fixed_price=True, envelope=False):
    c = Contract(
        Domain("finite", "filter", tuple((str(i),) for i in range(p.n))), p.q, p.device.ref, "toy"
    )
    stock = Stock(Registry(c.domain, tuple(p.spec.values()), ()), frozenset(good))
    board = Board(
        c,
        "oracle",
        p.device.width,
        lambda s: stock,
        lambda s, batch: (1,) * len(batch) if fixed_price else (2,),
        True,
    )
    source = Source(
        "bridge", "v1", c.domain.identity, "query", "exact", "envelope" if envelope else "declared"
    )
    model = Model(
        Catalog(source, tuple(w.mass for w in p.worlds)),
        tuple(w.truth for w in p.worlds),
        lambda i, f, a: p.predict(a.keys, i),
        c.protocol,
        board.version,
        True,
    )
    return board, model


def interior():
    p = paired()
    b, m = adapt(p, fixed_price=False)
    g = Graph(b, m).grow(states=None)
    cone = Graph(*adapt(p, fixed_price=False, envelope=True)).grow(states=None)
    for coin in (False, True):
        req = Demand(("cost",), "common", coin, floor=F(1, 2))
        assert choose(g, req).status == "COMMON_OPTIMUM"
        rejects(Missing, lambda req=req: choose(cone, req))
        inside = choose(cone, replace(req, risk="hull"))
        assert inside.status == "NEED_PREFERENCE_OR_SIGNAL" and not inside.plan
        assert inside.conflict[2] == (F(1, 2),) * 2 and inside.conflict[1] == F(1, 2)
    print("common endpoints defeated at midpoint by", inside.conflict[1])


def unique():
    # Two S2 witnesses have disjoint followups. A universal all-expand rescue
    # needs 3 but an exact support allows a contingent guarantee for 2.
    specs = (Request("a", "S0", (0,)), Request("b", "S0", (1,)), Request("g", "S2", (1, 0)))
    q = Query(Budget(Bill(exec=2)), 1, (Count("logical", 2),), min_score=1, fn=0)
    rows = [
        World((F(1, 2),), (1 - i, i), {"a": (1 - i,), "b": (i,), "g": (0, i, 1 - i, 0)})
        for i in (0, 1)
    ]

    def plan():
        return reduction((0, 1), 0, (("g", specs[-1].gates[0]),))

    for failure in (False, True):
        if failure:
            rows.append(World((0,), (0, 0), {"a": (0,), "b": (0,), "g": ()}))
        p = Space(q, Device(0, complete=True), specs, rows)
        b, m = adapt(p, good=("a", "b"))
        assert run(b, plan(), None).reason.startswith("COMPLETION_CAP")
        g = Graph(b, m).seed([("unique", plan())]).grow()
        assert ("unique" in g.rejected) == failure
        if failure:
            assert len(g.nodes) == 1
            assert choose(g, expected((1,))).status == "UNRESOLVED"
            continue
        d = choose(g, expected((1,)))
        for i in (0, 1):
            out = d.execute(lambda t, i=i, p=p: Receipt(t, p.predict(t.wave.keys, i)))
            assert out.final.returned == (i,) and out.spent.exec == 2
            assert out.records[0].reserve[1] == 2
            assert out.records[1].ticket.wave.keys == (("a", "b")[i],)
    print("S2 exact reserve 2 vs universal 3; adding zero-mass failure rejects program")


def instance(kind, cover, limit, cap, w):
    reqs = (Request("a", "S0", (0,)), Request("b", "S0", (1,)), Request("aux", kind, (1, 0)))
    clauses = (Count(cover, 2),) if cover else ()
    q = Query(Budget(Bill(exec=cap)), limit, clauses, min_score=1, fn=1, monitor=("aux",))
    rows = []
    for a, b in product(range(2), repeat=2):
        # Contrasting finite models, correlated with a noisy gate and a paid failure.
        masses = (F((1 + a) * (2 - b), 9), F((2 - a) * (1 + b), 9))
        z = {
            "S1": (a | b,),
            "S2": (int(not (a or b)), b * (1 - a), a * (1 - b), a * b),
            "S4": (a ^ b,),
        }[kind]
        rows.append(World(masses, (a, b), {"a": (a,), "b": (b,), "aux": z}))
    rows.append(World((0, 0), (0, 1), {"a": (), "b": (1,), "aux": ()}))
    return Space(q, Device(0, width=w, complete=True), reqs, rows)


def oracle():
    count = points = paths = 0
    for kind, cover, k, cap, w in product(
        ("S1", "S2", "S4"), (None, "logical", "direct"), (1, None), (1, 2, 3), (1, 2)
    ):
        p = instance(kind, cover, k, cap, w)
        pts = all_points(p)
        points += len(pts)
        b, m = adapt(p)
        lang = Language(ordered_batch=False)
        graphs = [Graph(b, m, lang).grow(states=n) for n in (0, 1, 3, None)]
        full = graphs[-1]
        for price in (
            Price((2, 1)),
            Price((0, 1), (1, 0), (1, 0)),
            Price((0, 0), uses=(1, -2, -3, 5)),
        ):
            target = max(map(price.score, pts), default=None)
            x = [g.scalar(price) for g in graphs]
            assert x[-1].lower == x[-1].upper == target
            for prev, next_ in pairwise(x):
                if prev.lower is not None:
                    assert next_.lower is not None and prev.lower <= next_.lower
                if next_.upper is not None:
                    assert prev.upper is not None and prev.upper >= next_.upper
            count += 1
        for prior in ((F(1, 2),) * 2, (1, 0)):
            for floor in (None, 0):
                demand = Demand(("utility", "cost"), "weighted", False, prior, floor=floor)
                goal = demand.compile(full)
                assignments = [
                    tuple(group[0].value(x) for group in goal.levels)
                    for x in pts
                    if all(t.value(x) >= 0 for t in goal.promises)
                ]
                d = choose(full, demand)
                if assignments:
                    assert d.status == "OPTIMAL" and d.proof[0].fixed == max(assignments)
                    for i in range(len(p.worlds)):
                        out = d.execute(lambda t, p=p, i=i: Receipt(t, p.predict(t.wave.keys, i)))
                        assert out.status == "FROZEN" and not out.frame.log.owed
                        assert out.spent.exec <= cap
                        paths += 1
                else:
                    assert d.plan is None
                    assert d.status == ("PROMISE_CONFLICT" if pts else "HARD_INFEASIBLE")
                count += 1
    print("independent graph comparisons", count, "vectors", points, "hard paths", paths)


def purchased_view():
    # The paid ordering is independent of the hit. Only the S2 distribution
    # is informative, and its two positions reverse with the public ordering.
    d = Domain("layout", "join", (("l", "r0"), ("l", "r1")))
    budget = Budget(Bill(part=1, exec=3), pools=((("part", "exec"), 4),))
    c = Contract(d, Query(budget, 1, min_score=1, fn=0), 0, "virtual")
    base = (Request("a", "S0", (0,)), Request("b", "S0", (1,)), Request("v", "view", (0, 1)))

    def offers(s):
        specs = base
        if s.paid.get("v"):
            order = (1, 0) if s.paid["v"][0] else (0, 1)
            specs += (Request("g", "S2", order, needs=("v",)),)
        return Stock(Registry(d, specs, ()), frozenset(("a", "b")))

    def price(s, batch):
        return tuple(2 if r.kind == "S0" else 1 for r in batch)

    b = Board(c, "sim", 1, offers, price, True)
    laws = Catalog(
        Source("joint", "v1", d.identity, "query", "example", "declared"),
        ((F(1, 4),),) * 4 + ((0,),),
    )
    truth = ((1, 0), (0, 1)) * 2 + ((0, 0),)

    def read(i, r):
        if r.kind == "view":
            return Feedback(((i // 2,) if i != 4 else (),), Bill(part=1))
        if r.kind == "S2":
            return Feedback(((0, *(truth[i][k] for k in r.ids), 0),), Bill(exec=1))
        return Feedback(((truth[i][r.ids[0]],),), Bill(exec=2))

    m = Model(laws, truth, lambda i, f, w: read(i, f.spec[w.keys[0]]), c.protocol, b.version, True)
    yes = Graph(b, m).grow(states=None)
    assert "g" not in yes.start.frame.spec
    result = choose(yes, expected((1,)))
    for kind in ("view", "S2"):
        disabled = Graph(b, m, Language(disabled={kind})).grow(states=None)
        assert difference(result, choose(disabled, expected((1,)))) == (F(1, 2),) * 2
    for i in range(5):
        out = result.execute(lambda t, i=i: Receipt(t, read(i, t.requests[0])))
        assert out.status == "FROZEN" and out.records[0].ticket.wave.keys == ("v",)
        if i < 4:
            g = out.records[1].ticket.requests[0]
            assert g.key == "g" and g.ids[0] == i // 2
            assert out.spent == Bill(part=1, exec=3) and out.final.returned == (i % 2,)
        else:
            assert "g" not in out.frame.spec
    print("paid view unlocks ordered S2, matched optima 1 vs 1/2 without either")


def transfers():
    # A keeps law 1 happy and B keeps law 2 happy. Law 0 fixes the minimum at zero.
    specs = (
        Request("coin", "S4", (0, 1)),
        Request("A", "S0", (0,), needs=("coin",)),
        Request("B", "S0", (1,), needs=("coin",)),
    )
    rows = []
    for j, bit in product(range(3), range(2)):
        y = (int(j == 1), int(j == 2))
        mass = tuple(F(int(i == j), 2) for i in range(3))
        rows.append(World(mass, y, {"A": y[:1], "B": y[1:], "coin": (bit,)}))
    q = Query(Budget(Bill(exec=2)), 1, (Count("direct", 1),), min_score=1, fn=0)
    p = Space(q, Device(0, complete=True), specs, rows)
    g = Graph(*adapt(p)).grow(states=None)

    def alternate(f):
        return Wave(("B",)) if "B" not in f.state.paid else Stop()

    def propose(f):
        return alternate if len(f.log.paid) == 1 else None

    for floor, expected in ((0, "SWITCH"), (F(1, 2), "KEEP")):
        goal = Intent((each(g),), (Row(Price((0, 1, 0)), floor),), False)
        d = choose(g, goal)
        assert d.plan.parts[0][1].value == (0, 1, 0)
        payoff = [F(0)] * 3
        for i, w in enumerate(rows):
            backend = lambda t, i=i: Receipt(t, p.predict(t.wave.keys, i))
            r = d.execute(backend, propose=propose)
            assert r.records[1].reason == expected
            for j, m in enumerate(w.mass):
                payoff[j] += m * q.utility(w.truth, r.final.returned)
            invalid = d.execute(backend, propose=lambda f: lambda _: Stop((0, 1)))
            assert all(x.reason == "REJECT_ILLEGAL" for x in invalid.records)
        assert min(payoff) == d.lower == 0 and payoff[1] >= floor
        print("starting floor", floor, expected, "utilities", *payoff)


if __name__ == "__main__":
    pilot()
    interior()
    unique()
    purchased_view()
    transfers()
    oracle()
