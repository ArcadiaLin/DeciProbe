"""Exhaustive clause implications and adversarial primitive protocol checks."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, product

from physical import (
    FAIL,
    LEVELS,
    Bill,
    Budget,
    Count,
    Device,
    Feedback,
    Gate,
    Missing,
    Query,
    Request,
    Space,
    Wave,
    World,
    simplify,
)


def requires(error, f):
    try:
        f()
    except error:
        return
    raise AssertionError(f"expected {error}")


def check_clauses():
    total = 0
    for n in range(5):
        clauses = [
            Count(level, k, ids)
            for level in LEVELS
            for l in range(n + 1)
            for ids in combinations(range(n), l)
            for k in range(l + 1)
        ]
        valuations = tuple(product(range(4), repeat=n))
        sat = {
            c: {
                s for s in valuations if sum(s[i] > LEVELS.index(c.kind) for i in c.scope) >= c.need
            }
            for c in clauses
        }
        for a, b in product(clauses, repeat=2):
            assert (sat[a] <= sat[b]) == a.implies(b)
            total += 1
    assert simplify([Count("direct", 2), Count("logical", 1), Count("reference", 0)], 2) == (
        Count("direct", 2, (0, 1)),
    )
    # A conjunction can imply a further clause even without single-clause implication.
    a, b, c = Count("direct", 1, (0,)), Count("direct", 1, (1,)), Count("logical", 2, (0, 1))
    assert len(simplify([a, b, c], 2)) == 3
    print("count implications", total, "exhaustive pairs through n=4")


def single(p, s, keys):
    (a,) = (a for a in p.waves(s) if a.keys == keys)
    (t,) = p.children(s, a).values()
    return t


def protocol():
    q = Query(
        Budget(
            Bill(part=2, exec=7, tune=1, audit=1),
            ((("part", "exec", "tune", "audit"), 11),),
            hold=1,
        ),
        k=1,
        min_score=F(1, 2),
        coverage=(Count("logical", 2),),
    )
    specs = [
        Request("x", "view", (0,)),
        Request("all", "view", (0, 1), needs=("x",)),
        Request("a", "S0", (0,)),
        Request("b", "S0", (1,)),
        Request("r", "S0", (0,), 1, anchor_for="a"),
        Request("w", "S2", (1, 0), when=(("all", (1, 2)),)),
        Request("bad", "S1", (0, 1)),
        Request("g", "S1", (0, 1)),
        Request("e", "S4", (0, 1)),
        Request("s", "S0", (1,), 1),
    ]
    w = World(
        (1,),
        (0, 1),
        {
            "x": (1,),
            "all": (1, 2),
            "a": (1,),
            "b": (1,),
            "r": (0,),
            "w": (0, 1, 0, 0),
            "bad": FAIL,
            "g": (0,),
            "e": (10, 7),
            "s": FAIL,
        },
    )
    hw = Device(1, complete=True, width=2)
    p = Space(q, hw, specs, [w])
    s = p.start
    assert not any(set(a.keys) & {"w", "all", "r"} for a in p.waves(s))
    assert not any(set(a.keys) == {"a", "w"} for a in p.waves(s))
    s = single(p, s, ("x",))
    assert not any("w" in a.keys for a in p.waves(s))
    s = single(p, s, ("all",))
    assert not any(set(a.keys) == {"a", "w"} for a in p.waves(s))
    s = single(p, s, ("w",))
    assert not p.evidence(s.log)[1] and not p.stop(s) and s.log.owed == {(0, 1)}
    s = single(p, s, ("s",))
    assert s.log.owed == {(0, 1)} and not any("s" in a.keys for a in p.waves(s))
    s = single(p, s, ("b",))
    assert p.stop(s) and p.evidence(s.log)[1] == {1}
    s = single(p, s, ("a",))
    assert p.evidence(s.log)[1] == {0, 1}
    s = single(p, s, ("g",))
    assert p.evidence(s.log)[1] == {0, 1}
    s = single(p, s, ("r",))
    assert p.evidence(s.log)[1] == {1}
    s = single(p, s, ("bad",))
    assert p.stop(s) and s.log.spent == Bill(2, 6, 1)
    t = single(p, p.start, ("bad",))
    assert t.log.owed == {(0, 0), (0, 1)}
    t = single(p, p.start, ("g",))
    assert p.stop(t) and not p.evidence(t.log)[1]
    t = single(p, t, ("e",))
    assert not p.evidence(t.log)[1]
    assert p.stop(single(p, t, ("a", "b")))
    assert not q.budget.fits(Bill(2, 8, 0))
    tight = replace(q.budget, pools=((("part", "exec", "audit"), 4),))
    assert not tight.fits(Bill(2, 2))
    assert tight.fits(Bill(2, 1))
    requires(ValueError, lambda: replace(q.budget, units=("gpu", "gpu", "anchors", "gpu")))
    requires(ValueError, lambda: Space(q, hw, specs + [Request("also", "S0", (0,))], [w]))
    requires(Missing, lambda: Space(q, replace(hw, complete=False), specs, [w]))
    requires(ValueError, lambda: Space(q, hw, specs, [replace(w, truth=(1, 1))]))
    requires(ValueError, lambda: Space(q, hw, specs, [replace(w, reads={})]))
    requires(TypeError, lambda: Query(q.budget, min_score=0.5))
    # Closed members are reopened by a paid direct call only.
    assert Gate().expand("S1", (0, 1), (F(1, 2),)) == (0, 1)
    assert Gate().expand("S2", (0, 1), (F(1, 2), F(1, 2), 0, 0)) == (0, 1)
    assert Gate().expand("S2", (0, 1), (F(3, 4), F(1, 4), 0, 0)) == ()
    print("feedback and evidence", s.log.spent, "eligible", sorted(p.evidence(s.log)[1]))


def hard_and_soft():
    v = Request("v", "view", (0,))
    spec = [v, Request("one", "S0", (0,), when=(("v", (1,)),))]
    first = World((1,), (1,), {"v": (1,), "one": (1,)})
    rare = World((0,), (1,), first.reads, "shock")

    def price(batch, reads, mode):
        return Bill(**{batch[0].account: 1 + int(bool(mode))})

    q = Query(Budget(Bill(part=1, exec=2)))
    p = Space(q, Device(0, complete=True, price=price), spec, [first, rare])
    assert not p.children(p.start, Wave(("v",)))
    p = Space(replace(q, budget=Budget(Bill(part=2, exec=2))), p.device, spec, [first, rare])
    children = p.children(p.start, Wave(("v",)))
    assert len(children) == 2
    assert children[Feedback(((1,),), Bill(part=2))].possible == (1,)
    wrong = Device(0, complete=True, price=lambda b, r, m: Bill(part=1, tune=1))
    p = Space(q, wrong, spec, [first])
    requires(ValueError, lambda: p.children(p.start, Wave(("v",))))
    print("hard-only shock blocks dispatch at part=1, paid bill splits at part=2")


def purposes():
    q = Query(Budget(Bill(exec=2, tune=1)))
    a = Request("a", "S0", (0,))
    g = Request("g", "S2", (0, 1), 1)
    r = Request("r", "S0", (0,), 1, anchor_for="a")
    w = World((1,), (1, 0), {"a": (1,), "g": (0, 1, 0, 0), "r": (1,)})
    hw = Device(1, complete=True)
    requires(Missing, lambda: Space(q, Device(1), [a, g, r], [w]))
    requires(TypeError, lambda: Space(q, hw, [a, replace(g, when=(("a", None),)), r], [w]))
    requires(ValueError, lambda: Space(q, hw, [a, g, r], [replace(w, truth=(1.0, 0))]))
    p = Space(q, hw, [a, g, r], [w])
    first = single(p, p.start, ("a",))
    debt = single(p, first, ("g",))
    assert not p.stop(debt) and not list(p.waves(debt))
    assert not p.children(debt, Wave(("r",)))
    cached = single(p, first, ("r",))
    assert p.stop(single(p, cached, ("g",)))
    print("reject unpaid null, floating truth and new tuning for execution debt")


def frozen_inputs():
    names, covered, ids = ["exec", "tune"], [0], [0]
    b = Budget(Bill(part=1, exec=1), ((names, 1),), earmark=iter((1, 0)))
    q = Query(b, coverage=iter((Count("direct", 1, covered),)), monitor=iter(("r",)))
    spec = (Request("v", "view", ids), Request("r", "S0", ids, when=iter((("v", (1,)),))))
    raw, truth = {"v": (1,), "r": (1,)}, [1]
    world = World([1], truth, raw)
    p = Space(q, Device(0, complete=True), spec, (world,))
    names.clear()
    covered.clear()
    ids.clear()
    raw.clear()
    truth.clear()
    assert q.budget.pools == ((("exec", "tune"), 1),)
    assert p.worlds[0].truth == (1,) and q.monitor == ("r",)
    assert p.needs == (Count("direct", 1, (0,)),)
    assert not p.stop(p.start) and not p.children(p.start, Wave(("r",)))
    first = single(p, p.start, ("v",))
    assert not p.children(first, Wave(("v",)))
    assert not p.children(first, Wave(("r",), (Gate(),)))
    assert single(p, first, ("r",)).log.activation == 2
    requires(TypeError, lambda: replace(q, monitor="r"))
    print("frozen permissions, observations, scopes and event keys")


if __name__ == "__main__":
    check_clauses()
    protocol()
    hard_and_soft()
    purposes()
    frozen_inputs()
