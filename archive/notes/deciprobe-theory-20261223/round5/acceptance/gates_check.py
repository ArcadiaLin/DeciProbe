"""T97. Public optimum, necessity vs rates, minimal messages and hard-branch tests."""

from dataclasses import replace
from fractions import Fraction as F

from engine.choice_gate import messages, timing
from engine.examples import signal, signal_backend
from engine.graph import Graph
from engine.plans import cascade
from engine.running import Receipt
from engine.solve import Demand, choose
from physical import Bill, Budget, Count, Device, Missing, Query, Request, Space, World

from .quota_gate import problem
from .select_check import adapt, rejects


def quotas():
    objective = Demand(("utility", "cost"), "weighted", False, (1,))
    for b, k, gain, now, later in (
        (3, 1, F(24, 625), 1, 0),
        (4, 2, F(72, 3125), 0, F(3, 5)),
        (3, 2, 0, 0, 0),
        (2, 1, 0, 0, 0),
    ):
        graph = Graph(*adapt(problem(b, k, (0,)))).grow(states=None)
        d = choose(graph, objective)
        z = timing(d)
        assert z.now == (now,) * 2 and z.later == (later,) * 2
        assert z.ever == (now + later,) * 2
        assert z.delta == (gain,) * 2 and z.necessary == bool(gain)
        print(
            "budget", b, "K", k, "now", now, "later", later, "gain", gain, "requires", z.necessary
        )


def hard():
    # All nominal paths can stop after closing. A null-mass all-expand
    # event still needs a's paid confirmation for every legal strategy.
    specs = (Request("a", "S0", (0,)), Request("b", "S0", (1,)), Request("g", "S1", (0, 1)))
    q = Query(Budget(Bill(exec=3)), 0, (Count("logical", 2),), monitor=("a",))
    rows = tuple(
        World((1 - i,), (0, 0), {"a": (0,), "b": (0,), "g": () if i else (0,)}) for i in (0, 1)
    )
    p = Space(q, Device(0, complete=True), specs, rows)
    b, m = adapt(p)
    req = Demand(("cost",), "weighted", False, (1,))
    g = Graph(b, m).grow(states=None)
    d = choose(g, req)
    z = timing(d)
    assert z.necessary and z.ever == (0, 0) and z.forbidden.status == "HARD_INFEASIBLE"
    out = d.execute(lambda t: Receipt(t, p.predict(t.wave.keys, 1)))
    assert out.status == "FROZEN" and out.spent.exec == 3 and out.final.returned == ()
    # Same leading objective, strict improvement only at the second level.
    g2 = Graph(replace(b, contract=replace(b.contract, query=replace(q, monitor=("g",)))), m)
    z = timing(choose(g2.grow(states=None), replace(req, priorities=("utility", "cost"))))
    assert z.delta == (0, 0) and z.necessary and z.forbidden.status == "OPTIMAL"
    print("zero nominal activation with hard necessity, zero primary gain with cost necessity OK")


def labels():
    need = Demand(("utility",), "common", False)
    for cap in (2, 3):
        b, m, programs = signal(cap)
        parts = messages(Graph(b, m).grow(states=None), need)
        assert len(parts) == 4 - cap
        for advice in parts:
            for i in advice.profiles:
                outcome = advice.decision.execute(signal_backend(i))
                assert outcome.final.returned == (i,)
        g = Graph(b, m).seed(programs.items()).grow()
        rejects(Missing, lambda g=g: messages(g, need))
        rejects(Missing, lambda g=g: timing(choose(g, need), prior=(1, 0)))
    print("minimum deterministic advice cells", 2, 1)


def limits():
    b, m, programs = signal()
    attempts = []

    def fail(batch):
        attempts.append(batch)
        return False

    for cap in (0, 1, 4):
        attempts.clear()
        g = Graph(replace(b, width=3, shape=fail), m).grow(states=None, offers=cap)
        assert g.checks == len(attempts) == cap and not g.complete
    g = Graph(b, m).seed(programs.items()).grow(states=None, offers=0)
    req = Demand(("utility",), "weighted", False, (1, 0))
    d = choose(g, req, calls=0)
    assert d.lower == F(3, 4) and d.status == "FEASIBLE"
    b, m = adapt(
        Space(
            Query(Budget(Bill(exec=1, tune=1))),
            Device(1, complete=True),
            (Request("L", "S0", (0,)), Request("H", "S0", (0,), 1, anchor_for="L")),
            (World((1,), (1,), {"L": (F(1, 2),), "H": (1,)}),),
        )
    )
    g = Graph(b, m).seed([("plain", cascade(0, 1, (0,), (0, 1)))]).grow(states=None)
    assert g.rejected["plain"].startswith("TUNING_IS_NOT_AN_UPGRADE")
    print("bounded attempted shapes, retained baseline and separate tuning OK")


if __name__ == "__main__":
    limits()
    labels()
    hard()
    quotas()
