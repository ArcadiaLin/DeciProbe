"""T91. Structural checks, physical asymmetries and exact lift back to T66."""

from collections import Counter
from fractions import Fraction as F
from itertools import product

from catalogue import Domain, Family, bind, widths
from compile_space import compile_space
from decide import Row, each, saving
from enumerate_exact import all_points
from mosaic_check import flatten, objectives, trials
from physical import Bill, Budget, Count, Device, Gate, Query, Request, Space, World
from runtime import Intent, run
from search import Price, evaluate


def example(mode):
    specs = [Request(k, "S0", (i,)) for i, k in enumerate("zbyc")]
    if mode in ("request", "wide"):
        specs.append(Request("g", "S1", (2, 0)))
    q = Query(
        Budget(Bill(exec=3)),
        1,
        coverage=(Count("logical", 1, (0, 1)),) if mode == "scope" else (),
        monitor=("z",) if mode == "monitor" else (),
        min_score=1,
        fn=0,
    )

    def price(actions, raw, hidden):
        if mode == "hidden":
            return Bill(exec=1 + int(hidden))
        if mode == "free":
            return Bill()
        if mode == "cost" and (len(actions) == 2 and any(a.key == "z" for a in actions)):
            return Bill(exec=3)
        return Bill(exec=1)

    def shape(batch):
        return not (mode == "shape" and len(batch) == 2 and any(a.key == "z" for a in batch))

    width = 1 if mode in ("request", "parity") else 2
    device = Device(0, width=width, price=price, shape=shape, complete=True)
    data = []
    for y in product((0, 1), repeat=4):
        if mode == "parity" and sum(y) % 2:
            continue
        reads = {k: (v,) for k, v in zip("zbyc", y, strict=True)}
        if mode in ("request", "wide"):
            reads["g"] = (max(y[2], y[0]),)
        for h in range(2 if mode == "hidden" else 1):
            data.append((y, reads, str(h)))
    return Space(q, device, specs, (World((F(1, len(data)),), *row) for row in data))


def asymmetries():
    for mode, kind, sizes in (
        ("symmetric", "CERTIFIED", (4,)),
        ("shape", "CERTIFIED", (1, 3)),
        ("cost", "CERTIFIED", (1, 3)),
        ("monitor", "CERTIFIED", (1, 3)),
        ("request", "CERTIFIED", (1, 2)),
        ("wide", "MULTIPLE_KEYS_IN_ONE_BLOCK", ()),
        ("scope", "NON_GLOBAL_COVERAGE", ()),
        ("hidden", "PRICE_REVEALS_EXTRA_INFORMATION", ()),
        ("free", "ZERO_WAVE_PRICE", ()),
        ("parity", "SINGLE_BLOCK", ()),
    ):
        p = example(mode)
        compiler = compile_space(p)
        actual = tuple(sorted(map(len, compiler.layout)))
        assert kind == compiler.reason and actual == sizes, (mode, actual, compiler.reason)
        print(mode, compiler.reason, actual)
        if compiler.engine is not None:
            for weights in (Price((1,)), Price((1,), uses=(-1, 1))):
                result = compiler.engine.solve(weights)
                assert weights.score(compiler.lift(result)) == result.score
    p = example("symmetric")
    c = compile_space(p)
    v = c.engine.solve(Price((1,)))
    assert v.score == F(15, 16)  # enough for two batches
    family = Intent((each(p), (saving(p, (1,)),)), (), False)
    optimum = c.solve(family)
    assert optimum.fixed == (F(15, 16), -F(5, 4))
    for j in range(len(p.worlds)):
        receipt = run(
            p,
            family,
            optimum.plan,
            observe=lambda a, j=j: p.predict(a.keys, j),
            randbelow=lambda n: 0,
        )
        assert receipt.final is not None
    print("identity lift", *optimum.fixed, "worlds", len(p.worlds))


def custom():
    class Inspect(Gate):
        def expand(self, kind, ids, raw):
            return ids if 0 in ids else ()

    p = Space(
        Query(Budget(Bill(exec=1)), coverage=(Count("logical", 2),)),
        Device(0, complete=True),
        [Request("g", "S1", (1, 2), gates=(Inspect(),))],
        [World((1,), (0, 0, 0), {"g": (0,)})],
    )
    request = Intent((each(p),), (), False)
    c = compile_space(p)
    answer = c.solve(request)
    assert c.reason == "CUSTOM_RULE" and answer.status == request.plan(p).status == "OPTIMAL"
    print("identity-sensitive gate", c.reason, answer.status)


def families():
    # Reverse local orders, two laws, a zero-mass subset, batch and monitoring asymmetries.
    inputs = goals = paths = 0
    for kind in ["S1", "S2"]:
        d = Domain("x", "filter", tuple((str(i),) for i in range(4)))
        reg = widths(
            d,
            (0,),
            [Family(kind, 0, mode="packed", partitions=((3, 1), (2, 0)), fresh=True)],
            admit=lambda a: "AVAILABLE",
        )
        ws = []
        for u, v in product(range(3), repeat=2):
            y = (int(u == 1), int(v == 1), int(u == 2), int(v == 2))
            raw = {}
            for a in reg.requests:
                if a.kind == "S0":
                    raw[a.key] = (y[a.ids[0]],)
                elif a.kind == "S1":
                    raw[a.key] = (max(y[t] for t in a.ids),)
                else:
                    left, right = (y[t] for t in a.ids)
                    raw[a.key] = (1 - left - right, left, right, 0)
            ws.append(World((F(1, 9), F(int(u != 1 and v != 1), 4)), y, raw, str(y[0])))
        groups = tuple(a.key for a in reg.requests if a.grouped)
        for case in range(6):

            def price(actions, z, mode, case=case):
                if case == 1 and len(actions) > 1:
                    return Bill(exec=1 + int(z[0][0] < z[1][0]))
                if case == 2 and actions[0].key == "S0.0.0":
                    return Bill(exec=1 + int(mode))
                return Bill(exec=1)

            def shape(actions, case=case):
                return len({a.ids[0] % 2 for a in actions}) == len(actions) and (
                    case != 3 or len(actions) == 2
                )

            q = Query(
                Budget(Bill(exec=2)),
                k=1,
                coverage=(Count("logical", 3), Count("direct", 1)),
                monitor=groups[:1] if case == 4 else groups,
                min_score=1,
            )
            dev = Device(0, width=2, complete=True, price=price, shape=shape)
            p = bind(
                reg,
                q,
                dev,
                ws,
                permit=lambda a, m, case=case: case != 5 or a.ids[0] != 3,
                staircase=True,
            ).problem
            c = compile_space(p)
            assert c.engine
            inputs += 1
            for obj, rand in [
                (Price((1, 1), uses=(1, -1, -2, 3)), False),
                (None, False),
                (None, True),
            ]:
                intn = Intent((each(p) if obj is None else (Row(obj),),), (), rand)
                g = intn.plan(p)
                h = c.solve(intn)
                assert (g.status, g.fixed) == (h.status, h.fixed), (
                    g.status,
                    g.fixed,
                    h.status,
                    h.fixed,
                )
                goals += 1
                if h.plan:
                    paths += len(ws)
                    for j in range(len(ws)):
                        assert (
                            run(
                                p,
                                intn,
                                h.plan,
                                observe=lambda a, p=p, j=j: p.predict(a.keys, j),
                                randbelow=lambda n: 0,
                            ).final
                            is not None
                        )
    print("catalogue to native", inputs, "goals", goals, "replays", paths)


def regression():
    counts = Counter()
    scored = checks = restored = 0
    for t in trials():
        p = flatten(t)[0]
        c = compile_space(p)
        counts[c.reason] += 1
        grid = all_points(p)
        for w in objectives(t):
            best = max(map(w.score, grid), default=None)
            if c.engine is not None:
                plan = c.engine.solve(w)
                assert (None if plan is None else plan.score) == best
                if plan:
                    assert w.score(c.lift(plan)) == best
                    restored += 1
                scored += 1
        for permission in (False, True):
            row = Intent((each(p),), (), permission)
            plain = row.plan(p)
            via = c.solve(row)
            assert (plain.status, plain.fixed) == (via.status, via.fixed)
            if via.plan:
                for _, part in via.plan.parts:
                    assert evaluate(p, part.policy).value == part.value
            checks += 1
    print(
        "dispatches",
        dict(sorted(counts.items())),
        "scalar",
        scored,
        "lifted",
        restored,
        "goals",
        checks,
    )


if __name__ == "__main__":
    asymmetries()
    custom()
    regression()
    families()
