"""Cross-check T66/T73 with deterministic exhaustive controls and hard-only worlds."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product

from enumerate_exact import all_points
from physical import Bill, Budget, Count, Device, Gate, Missing, Query, Request, Space, Wave, World
from physical_check import requires
from search import Illegal, Price, Stats, evaluate, search


def tiny(idx):
    # A deterministic covering array, not sample evidence.
    bits = tuple(product((0, 1), repeat=2))
    obs = []
    group = "S1" if idx % 2 else "S2"
    rule = (Gate(), Gate(F(4, 5), F(9, 10))) if idx % 3 == 0 else (Gate(),)
    extras = (
        Request("z", "S0", (0,), 1),
        Request("z", "S0", (0,), 1, anchor_for="a"),
        Request("z", "view", (0, 1)),
        Request("z", "S4", (0, 1)),
    )
    x = extras[idx // 2 % len(extras)]
    spec = [
        Request("a", "S0", (0,)),
        Request("b", "S0", (1,)),
        Request("g", group, (1, 0), gates=rule, needs=("z",) if x.kind == "view" else ()),
        x,
    ]
    for j, (a, b) in enumerate(bits):
        if group == "S1":
            raw = (F((j + idx) % 5, 4),)
        else:
            raw = [F(0)] * 4
            raw[(j + idx) % 4] += F(3, 4)
            raw[0] += F(1, 4)
            raw = tuple(raw)
        obs.append(
            World(
                ((F(1, 2), F(0)), (F(0), F(2, 3)), (F(1, 2), F(1, 3)), (0, 0))[j],
                (a, b),
                {
                    "a": () if (idx + 3 * j) % 11 == 0 else (F((a + j + idx) % 3, 2),),
                    "b": () if (2 * idx + j) % 13 == 0 else (F((j + idx + b) % 3, 2),),
                    "g": () if (idx + j) % 7 == 0 else raw,
                    "z": ((a,) if idx % 7 != 2 else ()) if x.kind == "S0" else ((j + idx) % 2,),
                },
                str((j + idx) % 3),
            )
        )

    def priced(batch, reads, mode):
        charge = 1 + int(len(batch) > 1 and idx % 5 == 1) + int(mode == "2" and idx % 4 == 0)
        return Bill(**{batch[0].account: charge})

    b = Budget(
        Bill(1, idx % 4 + 1, 2, 1),
        ((("exec", "part", "tune", "audit"), (idx // 3) % 4 + 2),),
        minimize=("exec", "tune") if idx % 3 else ("part", "exec"),
        hold=idx % 2,
    )
    patterns = (
        (),
        (Count("logical", 2),),
        (Count("direct", 1, (0,)),),
        (Count("reference", 1),),
        (Count("direct", 2),),
        (Count("logical", 2), Count("direct", 1, (1,))),
    )
    q = Query(
        b,
        k=(0, 1, None, 1, None)[idx % 5],
        coverage=patterns[(idx // 3) % len(patterns)],
        min_tier=int(idx % 9 == 4),
        min_score=(0, F(1, 2), 1)[idx % 3],
        tp=F(2, 3),
        fp=idx % 3,
        fn=F(idx % 4, 2),
    )
    return Space(q, Device(1, complete=True, width=1 + (idx // 4) % 2, price=priced), spec, obs)


def compare(n=144):
    count = empty = total = pruned = refused = 0
    for idx in range(n):
        p = tiny(idx)
        points = all_points(p)
        total += len(points)
        if not points:
            empty += 1
        for price in (
            Price((1, 0)),
            Price((0, 1)),
            Price((0, 0), (1, 2)),
            Price((F(1, 4), F(3, 4)), (1, 0), (0, F(1, 3))),
        ):
            price = price.checked(p.h)
            optimum = max(map(price.score, points), default=None)
            stats = Stats()
            sol = search(p, price, stats=stats)
            assert sol.lower == sol.upper == optimum, (idx, price, sol, optimum)
            if sol.point:
                checked = evaluate(p, sol.point.policy)
                assert any(
                    (v.value, v.cost, v.covered) == (checked.value, checked.cost, checked.covered)
                    for v in points
                )
            for cap in (0, 1, 3):
                b = points[0].policy if points and idx % 2 else None
                ops = Stats()
                part = search(p, price, limit=cap, baseline=b, stats=ops)
                assert ops.expanded <= cap
                if optimum is not None:
                    assert part.upper is not None and part.upper >= optimum
                    if b:
                        assert part.lower is not None and part.lower >= price.score(points[0])
                if part.point:
                    assert price.score(evaluate(p, part.point.policy)) == part.lower <= optimum
            count += 1
            pruned += stats.trimmed
            refused += stats.refused
    print("exhaustive", n, "contracts", total, "distinct points", empty, "hard conflicts")
    print(
        "support",
        count,
        "exact",
        count * 3,
        "interrupted",
        "bound cuts",
        pruned,
        "refusals",
        refused,
    )


def opaque():
    # Even relaxing capacity to one, a hidden bit is not actionable if the last
    # acquisition reports no information about it.
    p = Space(
        Query(Budget(Bill(exec=1)), k=1, fp=2, fn=1),
        Device(1, complete=True),
        [Request("blind", "S0", (0,))],
        [World((F(1, 2),), (i,), {"blind": (1,)}) for i in (0, 1)],
    )
    out = search(p, Price((1,)), limit=0)
    assert out.lower == out.upper == F(-1, 2)
    assert out.point.policy.move == ()
    print("indistinguishable at zero expansions", out.upper, "fully informed", F(1, 2))
    requires(Illegal, lambda: evaluate(p, lambda h: (0,)))
    requires(Illegal, lambda: evaluate(p, lambda h: Wave(("missing",))))
    x = search(p, Price((1,)), first=Wave(("blind",)))
    requires(Missing, lambda: x.point.policy.run(lambda a: "unexpected"))


def recheck():
    q = Query(Budget(Bill(exec=3)), 1, (Count("direct", 2),), min_score=1, fn=0)
    spec = [Request("a", "S0", (0,)), Request("b", "S0", (1,)), Request("g", "S1", (0, 1))]
    w = [
        World((F(1, 4),), (a, b), {"a": (a,), "b": (b,), "g": (max(a, b),)})
        for a, b in product((0, 1), repeat=2)
    ]
    p = Space(q, Device(0, complete=True), spec, w)

    def freeze(log, a):
        # In this instance the only group spans the full domain.
        return not log.closed

    root = Wave(("g",), (Gate(),))
    score = Price((1,))
    assert search(p, score, first=root, restrict=freeze).status == "INFEASIBLE"
    assert search(p, score, first=root).lower == F(3, 4)
    assert search(p, score, restrict=freeze).lower == F(3, 4)
    # At zero expansions, mere absence of a witness must not be reported as infeasible.
    assert search(p, score, limit=0).status == "UNRESOLVED"
    impossible = Space(replace(q, budget=Budget(Bill(exec=1))), Device(0, complete=True), spec, w)
    assert search(impossible, score, limit=0).status == "INFEASIBLE"
    print("forced ideal gate, direct coverage: freeze infeasible, recheck 3/4, free choice 3/4")


def chain(length=220):
    spec = [Request(str(i), "S0", (i,), needs=(str(i - 1),) if i else ()) for i in range(length)]
    q = Query(Budget(Bill(exec=length)), 1, (Count("direct", length),))
    w = World((1,), (1,) * length, {a.key: (1,) for a in spec})
    p = Space(q, Device(0, complete=True), spec, [w])
    sol = search(p, Price((1,)))
    assert sol.lower == sol.upper == 1
    assert evaluate(p, sol.point.policy).cost == (length,)
    print("explicit stack, forced chain", length, "covered", sol.point.covered[0])


if __name__ == "__main__":
    compare()
    opaque()
    recheck()
    chain()
