"""Small and large synthetic contracts for T87, independent of production data."""

from fractions import Fraction as F
from itertools import product

from mosaic import Mosaic
from physical import Bill, Budget, Device, Feedback, Query, Request, Space, World
from search import Price


def build(*, budget=7, k=1, gate=True, screen=True, m=5000, n=15000, fn=0, variant=False):
    a = (
        Request("a", "S0", (0,), tier=1),
        Request("b", "S0", (1,), tier=1),
        Request("g", "S1", (0, 1), tier=1, exclude=("a", "b")),
    )
    b = (
        Request("l", "S0", (0,)),
        Request("h", "S0", (0,), tier=1),
    )
    ra = (F(1, 5), F(0)) if variant else (F(1, 5),)
    rb = (F(1, 4), F(27, 100)) if variant else (F(1, 4),)
    left = []
    for x, y in product((0, 1), repeat=2):
        mass = tuple(p ** (x + y) * (1 - p) ** (2 - x - y) for p in ra)
        left.append(World(mass, (x, y), {"a": (x,), "b": (y,), "g": (max(x, y),)}))
    right = [
        World(tuple(p if y else 1 - p for p in rb), (y,), {"l": (y,), "h": (y,)}) for y in (0, 1)
    ]
    q = Query(Budget(Bill(exec=budget)), k, min_tier=1, min_score=1, fn=fn, monitor=("g",))
    device = Device(1, complete=True)
    local = Query(Budget(Bill()))
    blocks = ((m, Space(local, device, a, left)), (n, Space(local, device, b, right)))

    def shape(roles):
        key = roles[0].key
        return (gate or key != "g") and (screen or key != "l")

    def price(roles, reads):
        return Bill(exec=1 if roles[0].key in ("l", "g") else 3)

    return Mosaic(q, blocks, width=1, price=price, shape=shape, complete=True)


def compare():
    weight = Price((1,))
    results = []
    for gate, screen in product((False, True), repeat=2):
        problem = build(gate=gate, screen=screen)
        plan = problem.solve(weight)
        results.append(plan.score)
        assert problem.n == 25000
        print(
            "gate",
            int(gate),
            "low",
            int(screen),
            "value",
            plan.score,
            "first",
            plan.root.wave[0].wave.keys[0],
            "states",
            plan.stats.states,
        )
    miss = F(3, 4)
    assert results == [1 - miss**2, 1 - miss**5, 1 - F(16, 25) * miss**2, 1 - F(16, 25) * miss**4]
    assert build(budget=6).solve(weight).score == 1 - miss**4
    assert plan.uses == (1, 0)
    calls = []

    def observe(batch):
        a = batch[0]
        calls.append((a.t, a.block, a.key))
        found = int(a.t == 1 and a.block == 1)
        return Feedback(((found,),), Bill(exec=1 if a.key in ("g", "l") else 3))

    end = plan.execute(observe)
    assert end.returned == ((1, 1, 0),) and end.spent.exec <= 7
    print("physical orders", calls, "bill", end.spent.exec)
    for k in (1, 2):
        ws = build(k=k)
        val = ws.solve(weight)
        print(
            "quota",
            k,
            "value",
            val.score,
            "first",
            val.root.wave[0].wave.keys[0],
            "gate rate",
            val.uses,
        )
        for limit in (0, 1, 4, 10):
            t = ws.interval(weight, limit=limit)
            assert t.lower <= val.score <= t.upper
            paid = ws.interval(weight, limit=limit, baseline=val)
            assert paid.lower == val.score <= paid.upper


def unknown():
    from common import common
    from decide import each
    from runtime import Intent

    p = build(variant=True)
    goals = tuple(Intent(((r,),), (), True) for r in each(p))
    diagnosis = common(p, goals)
    assert diagnosis.status == "NEED_PREFERENCE_OR_SIGNAL"
    print("missing prior", diagnosis.status)
    # Explicit worst expected TP in the two models.
    mixed = Intent((each(p),), (), True)
    out = mixed.plan(p)
    assert out.status == "OPTIMAL"
    # Independent two-action game. The two exhaustive scalar bounds below
    # come from the branch-count argument in the proof.
    a, b = F(319, 400), 1 - F(73, 100) ** 4
    c, d = F(781, 1024), 1 - F(73, 100) ** 5
    alpha = (d - c) / (a - c + d - b)
    value = alpha * a + (1 - alpha) * c
    assert out.fixed == (value,)
    assert sum(x for x, y in out.plan.parts if y.uses[0]) == alpha
    print("robust lottery, gate share", alpha, "TP", value)
    for i in (0, 1):

        def observe(orders):
            key = orders[0].key
            return Feedback(((0,),), Bill(exec=1 if key in ("l", "g") else 3))

        run = p.run(mixed, out.plan, observe=observe, randbelow=lambda n, i=i: i * (n - 1))
        assert run.spent.exec <= 7 and not run.returned
    pure = Intent((each(p),), (), False)
    exact = pure.plan(p)
    assert exact.fixed == (c,)
    print("robust pure", exact.fixed[0])
    coarse = p.pure(pure, step=F(1, 2))
    assert coarse.lower <= c <= coarse.upper
    fine = p.pure(pure, step=F(1, 200))
    assert fine.fixed == (c,)
    print("coarse bounds", coarse.lower, coarse.upper, "fine error", max(fine.stats.error))
    # A change of tariff/instance invalidates a previous certificate.
    try:
        build(variant=True).run(mixed, out.plan, observe=observe, randbelow=lambda n: 0)
    except ValueError:
        pass
    else:
        raise AssertionError("a certificate was used in a different instance")


if __name__ == "__main__":
    compare()
    unknown()
