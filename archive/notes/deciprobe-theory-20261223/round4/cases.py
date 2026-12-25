"""T81. Six user scenarios and cross-cutting cases on synthetic, public DM models."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from pickle import dumps

from certification import Look
from decide import Lottery, each, expected, saving
from enumerate_exact import all_points
from generate import Domain, Layout, direct, generate
from physical import (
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
)
from physical_check import requires
from runtime import Guard, Intent, audit, run
from search import Illegal, Policy, Price, evaluate, search


def available(request):
    return "AVAILABLE"


def domain(n):
    return Domain("frozen-synthetic", "filter", tuple((str(i),) for i in range(n)))


def no_draw(n):
    raise AssertionError(f"unexpected random draw on {n} alternatives")


def replay(p, goal, decision, *, chosen=0, **options):
    """Pick a synthetic backend only after planning. Its index is never sent to a policy."""

    def observe(wave):
        return p.predict(wave.keys, chosen)

    return run(p, goal, decision.plan, observe=observe, randbelow=no_draw, **options)


def _coverage(kind, b):
    layout = Layout("S1", 0, 4, (Gate(),), fresh=True)
    menu = generate(domain(4), (0,), (layout,), admit=available)
    worlds = []
    for y in product((0, 1), repeat=4):
        raw = {a.key: (max(y[i] for i in a.ids),) for a in menu.requests}
        worlds.append(World((F(3 ** (4 - sum(y)), 256),), y, raw))
    q = Query(Budget(Bill(exec=b)), coverage=(Count(kind, 4),), min_score=1)
    p = menu.bind(q, Device(0, complete=True), worlds)
    return p, Intent(((saving(p, (1,)),),), (expected(p, (1,), epsilon=0),), False)


def coverage_cases():
    for kind, b, best in (("logical", 5, F(239, 64)), ("direct", 5, 4), ("logical", 4, 4)):
        p, goal = _coverage(kind, b)
        out = goal.plan(p)
        assert out.fixed == (-best,)
        trace = replay(p, goal, out)
        pos = replay(p, goal, out, chosen=15)
        item = trace.records[0].action.keys[0]
        assert pos.final.returned == (0, 1, 2, 3) and not trace.final.returned
        assert trace.records[0].continuation[1] == pos.spent.exec
        assert not trace.evidence.owed and not pos.evidence.owed
        print(
            "coverage", kind, b, item, "expected", best, "paths", trace.spent.exec, pos.spent.exec
        )


def _views(total):
    v = Request("rank", "view", (0, 1, 2))
    menu = generate(domain(3), (0,), (), admit=available, extra=(v,))
    q = Query(Budget(Bill(part=1, exec=1), ((("exec", "part"), total),)), min_score=1, fn=0)
    worlds = []
    for j in range(3):
        y = tuple(int(i == j) for i in range(3))
        raw = {direct(i, 0): (v,) for i, v in enumerate(y)}
        raw["rank"] = (j,)
        worlds.append(World((F(1, 3),), y, raw))
    p = menu.bind(q, Device(0, complete=True), worlds)
    return p, Intent(((expected(p, (1,)),),), (), False)


def view_cases():
    def fixed_order(history):
        if not history:
            return Wave((direct(0, 0),))
        return (0,) if history[0][1].reads[0] == (1,) else ()

    for pool in (1, 2):
        p, goal = _views(pool)
        base = evaluate(p, fixed_order)
        assert base.value == (F(1, 3),)
        answer = goal.plan(p, baselines=(fixed_order,))
        assert answer.fixed == ((1,) if pool == 2 else (F(1, 3),))
        trace = replay(p, goal, answer, chosen=2)
        assert trace.final.returned == ((2,) if pool == 2 else ())
        if pool == 2:
            assert trace.records[0].continuation[-1] == 2
            assert trace.spent == Bill(1, 1)
        print("paid ranking pool", pool, "value", answer.fixed[0], "versus", base.value[0])
        # No support calls. Keep complete baseline, or improve it before dispatch.
        seed = goal.plan(p, calls=0, baselines=(fixed_order,))
        assert seed.status == "FEASIBLE"
        offered = answer.plan.parts[0][1].policy
        updated = replay(
            p, goal, seed, chosen=2, propose=lambda h, offer=offered: offer if not h else None
        )
        assert updated.final == trace.final
        if pool == 2:
            assert updated.records[0].revision == "SWITCH"
        unsafe = Policy((99,), {})
        fallback = replay(p, goal, seed, propose=lambda h, bad=unsafe: bad)
        assert fallback.records[0].revision == "REJECT_ILLEGAL" and fallback.final.returned == (0,)
    # A bill outside the promise invalidates the certificate, even after a planned choice.
    broken = run(
        p, goal, answer.plan, observe=lambda a: Feedback(((5,),), Bill(part=3)), randbelow=no_draw
    )
    assert broken.status == "SUPPORT_FAILURE" and broken.spent == Bill(part=3) and not broken.final
    requires(
        Illegal,
        lambda: audit(broken, (), epsilon=0, delta=0, reserve=None, observe=None, randbelow=None),
    )


def high_precision():
    m = generate(domain(2), (0, 1), (), admit=available)
    w = tuple(
        World(
            (F(1, 2),),
            y,
            {direct(i, t): ((F(4, 5),) if t == 0 else (y[i],)) for i in range(2) for t in range(2)},
        )
        for y in ((0, 1), (1, 0))
    )
    hw = Device(1, price=lambda b, r, m: Bill(exec=1 + b[0].tier), complete=True)
    for n in (1, 2):
        q = Query(Budget(Bill(exec=n)), min_tier=1, min_score=F(1, 2), fp=5, fn=1)
        p = m.bind(q, hw, w)
        goal = Intent(
            ((expected(p, (1,)),), (saving(p, (1,)),)), (expected(p, (1,), floor=0),), False
        )
        answer = goal.plan(p)
        if n == 1:
            assert answer.status == "PROMISE_CONFLICT" and not answer.plan
            assert search(p, Price((1,))).lower == -1  # legally empty, but below the floor
        else:
            assert answer.fixed == (0, -2)
            for j in range(2):
                u = replay(p, goal, answer, chosen=j)
                assert u.spent.exec == 2 and all(w[j].truth[i] for i in u.final.returned)
        print("precision cap", n, answer.status)


def witness():
    menu = generate(
        domain(2),
        (0,),
        (Layout("S1", 0, 2, (Gate(),)), Layout("S2", 0, 2, (Gate(),), partitions=((1, 0),))),
        admit=available,
    )
    worlds = []
    for j, y in enumerate(((0, 1), (1, 0))):
        table = {}
        for a in menu.requests:
            if a.kind == "S2":
                table[a.key] = (0, y[1], y[0], 0)
            elif a.kind == "S1":
                table[a.key] = (1,)
            else:
                table[a.key] = (y[a.ids[0]],)
        worlds.append(World((F(1, 2),), y, table))

    def bill(batch, raw, mode):
        return Bill(exec=3 if batch[0].kind == "S0" else 1)

    q = Query(Budget(Bill(exec=4)), k=1, min_score=1, coverage=(Count("logical", 2),))
    p = menu.bind(q, Device(0, price=bill, complete=True), worlds)
    goal = Intent(((expected(p, (1,)),),), (), False)
    d = goal.plan(p)
    assert d.fixed == (1,)
    for j in range(2):
        trace = replay(p, goal, d, chosen=j)
        assert trace.final.returned == (1 - j,)
        assert trace.records[0].action.keys == ("S2.0.F.1.0",)
        assert trace.records[1].action.keys == (direct(1 - j, 0),)
        assert trace.spent.exec == 4 and not trace.evidence.owed
    print("S2 ordered witness confirmed", trace.records[0].continuation[1])


def post_freeze():
    d = domain(10)
    menu = generate(d, (0,), (), admit=available)
    q = Query(
        Budget(Bill(exec=4, audit=7), ((("audit", "exec"), 8),), hold=6),
        k=5,
        min_score=1,
        coverage=(Count("reference", 2, (0, 1)),),
    )
    states = []
    for y in ((1, 1) + (0,) * 8, (1,) * 10):
        states.append(World((F(1, 2),), y, {a.key: (y[a.ids[0]],) for a in menu.requests}))
    p = menu.bind(q, Device(0, complete=True), states)
    goal = Intent(((expected(p, (1,)),),), (), False)
    out = goal.plan(p)
    receipt = replay(p, goal, out, auditable=range(10))
    before = receipt.final
    duplicate = deepcopy(receipt)
    requires(TypeError, lambda: dumps(receipt))
    assert before.returned == (0, 1) and receipt.audit_account.limit == 6
    assert before.known == ((0, 1), (1, 1))
    assert not before.blocked
    risk = F(1, 20)

    def inspect(a, k):
        return audit(
            a,
            (Look(0, k, risk),),
            epsilon=2,
            delta=risk,
            reserve=lambda i: 1,
            observe=lambda i: (0, 1),
            randbelow=lambda n: 0,
        )

    audited = inspect(receipt, 6)
    assert audited.status == "CERTIFIED" and audited.spent == (6,) and audited.upper == 2
    assert receipt.final == before and len(receipt.audit_account.charges) == 6
    requires(Illegal, lambda: inspect(receipt, 6))
    requires(Illegal, lambda: inspect(duplicate, 6))
    second = replay(p, goal, out, auditable=range(10))
    too_long = inspect(second, 7)
    assert (
        too_long.spent == (6,)
        and too_long.reason == "AUDIT_BUDGET"
        and too_long.status == "UNRESOLVED"
    )
    third = replay(p, goal, out, auditable=range(10))
    requires(
        ValueError,
        lambda: audit(
            third,
            (Look(0, 6, risk),),
            epsilon=2,
            delta=risk,
            reserve=lambda i: 1,
            observe=lambda i: (0, 2),
            randbelow=lambda n: 0,
        ),
    )
    assert third.audit_account.charges == [(2, 2)] and third.final == before
    print(
        "freeze",
        before.returned,
        "exec",
        receipt.spent.exec,
        "audit",
        audited.spent[0],
        "regret upper",
        audited.upper,
        "seventh",
        too_long.reason,
    )


def _calibration(b):
    def visible(a):
        return "AVAILABLE" if a.tier == 1 or a.ids == (0,) else "INELIGIBLE"

    menu = generate(domain(3), (0, 1), (), admit=visible, anchors=((0, 1, 0),))
    states = []
    for j, y in enumerate(((1, 1, 0), (0, 0, 1))):
        m = (1, 0) if j == 0 else (0, 1)
        reads = {a.key: ((y[a.ids[0]],) if a.tier else (F(1, 2),)) for a in menu.requests}
        states.append(World(m, y, reads))

    def price(batch, raw, mode):
        a = batch[0]
        return Bill(**{a.account: 1 + int(a.ids[0] > 0)})

    p = menu.bind(Query(b, k=1, min_score=1, fn=0), Device(1, price=price, complete=True), states)
    return p, Intent((each(p),), (), True)


def drift():
    for pool, best in ((0, F(1, 2)), (3, F(1, 2)), (4, F(1)), (None, F(1))):
        b = Budget(Bill(exec=3, tune=0 if pool == 0 else 1), earmark=(pool, 1) if pool else None)
        p, goal = _calibration(b)
        solution = goal.plan(p)
        assert solution.fixed == (best,)
        if best == 1:
            log = replay(p, goal, solution, chosen=1)
            assert log.spent == Bill(exec=3, tune=1) and log.final.returned == (2,)
            assert len(log.records) == 3
        print("drift", pool, "worst", best)
    # Strictly conservative statistical update of an old route on a paid prefix.
    first = Wave((direct(0, 0),))

    def seed(h):
        return first if not h else ()

    original = Lottery(((F(1), evaluate(p, seed)),))
    protected = Intent((each(p),), iter(each(p, (1, 1))), False)
    requires(Illegal, lambda: run(p, protected, original, observe=None, randbelow=no_draw))

    def revise(h):
        if len(h) == 1:
            return solution.plan.parts[0][1].policy.children[h[0][1]]
        return None

    u = run(
        p,
        goal,
        original,
        observe=lambda a: p.predict(a.keys, 1),
        randbelow=no_draw,
        propose=revise,
        guard=Guard(0, 0, (F(1, 2), F(1, 2))),
    )
    assert u.records[1].revision == "SWITCH" and u.risk_loss == 0 and u.final.returned == (2,)
    requires(
        ValueError,
        lambda: run(
            p,
            replace(goal, promises=each(p)),
            original,
            observe=None,
            randbelow=no_draw,
            guard=Guard(0, 0, (F(1, 2), F(1, 2))),
        ),
    )


def release():
    # The first low-tier fee can be 1 or 2. Local total 2, reserve 1.
    # It is illegal to "release" only on seeing the expensive receipt.
    low = Request("low", "S0", (0,))
    anchor = Request("anchor", "S0", (0,), 1, anchor_for="low")

    def bill(batch, raw, mode):
        return Bill(tune=1) if batch[0].account == "tune" else Bill(exec=int(mode))

    worlds = [
        World((1,), (1,), {"low": (0,), "anchor": (1,)}, "1"),
        World((0,), (0,), {"low": (0,), "anchor": (0,)}, "2"),
    ]
    for total, value in ((2, 0), (3, 1)):
        q = Query(
            Budget(Bill(exec=2, tune=1), earmark=(total, 1)),
            min_score=1,
            fn=0,
            coverage=(Count("direct", 1),),
        )
        p = Space(q, Device(1, price=bill, complete=True), (low, anchor), worlds)
        goal = Intent(((expected(p, (1,)),),), (), False)
        result = goal.plan(p)
        assert result.fixed == (value,) == max(x.value for x in all_points(p))
        obs = replay(p, goal, result)
        assert obs.records[0].released == (total == 2)
        assert obs.spent == Bill(exec=1, tune=value)
        if total == 2:
            first = p.children(p.start, Wave(("low",)))[obs.records[0].receipt]
            assert first.log.released and not p.children(first, Wave(("anchor",)))
        if total == 3:
            # Max execution 2 and max tuning 1 can be paid on the same branch.
            assert obs.records[0].continuation[1] == 2
        print(
            "first bill 1 hard alternative 2",
            total,
            "released",
            obs.records[0].released,
            "value",
            value,
        )

    # Peak independent spends cannot be added as if they occurred jointly.
    b = Budget(Bill(exec=2, tune=1), ((("exec", "tune"), 2),))
    p = Space(replace(q, budget=b), p.device, (low, anchor), worlds)
    solution = goal.plan(p)
    trace = replay(p, goal, solution)
    first = trace.records[0]
    assert first.continuation == (0, 2, 1, 0, 2)
    assert solution.fixed == (1,)
    print("shared reserve", first.continuation, "actual", trace.spent)


def generation():
    requires(TypeError, lambda: Domain("x", "filter", ("a", ("a",))))
    requires(TypeError, lambda: Domain("x", "join", ("ab", ("a", "b"))))
    d = Domain("synthetic-join", "join", (("a", "x"), ("a", "y"), ("a", "z"), ("b", "x")))
    v = Request("full", "view", (0, 1, 2, 3))
    left = Layout(
        "S1",
        0,
        2,
        (Gate(),),
        "L",
        partitions=((2, 0, 3, 1),),
        mode="sliding",
        when=(("full", (1,)),),
    )
    right = Layout("S2", 0, 2, (Gate(),), "R")
    assert tuple(left.groups(d)) == ((2, 0), (0, 1))
    assert tuple(right.groups(d)) == ((0, 3),)
    assert tuple(replace(left, mode="all").groups(d)) == ((2, 0), (2, 1), (0, 1))

    def check(a):
        if a.ids == (2, 0):
            return "UNOBSERVED"
        if a.kind == "S2":
            return "TOO_LONG"
        return "AVAILABLE"

    reg = generate(d, (0,), (left, right), admit=check, extra=(v,))
    assert reg.missing == ("S1.0.L.2.0",)
    assert len(reg.excluded) == 2
    assert len(reg.requests) == 6
    requires(
        ValueError, lambda: generate(d, (0,), (replace(left, partitions=((0, 1),)),), admit=check)
    )
    requires(Missing, lambda: reg.bind(Query(Budget(Bill())), Device(0), ()))
    rows = []
    for x in (0, 1):
        w = World(
            (F(1, 2),),
            (0, 0, 0, 0),
            {a.key: ((x,) if a.key == "full" else (0,)) for a in reg.requests},
        )
        rows.append(w)
    p = reg.bind(Query(Budget(Bill(1, 1))), Device(0, complete=True), rows)
    assert not any("S1" in a.keys[0] for a in p.waves(p.start))
    for z, s in p.children(p.start, Wave(("full",))).items():
        assert any("S1" in a.keys[0] for a in p.waves(s)) == bool(z.reads[0][0])
    print("templates", len(reg.requests), reg.excluded)


def scoped():
    # Mixed coverage on overlapping scopes, finite K, robust protection.
    p, goal = _calibration(Budget(Bill(exec=3, tune=1)))
    q = replace(p.q, coverage=(Count("reference", 1, (0,)), Count("direct", 2)))
    p = Space(q, p.device, p.spec.values(), p.worlds)
    goal = replace(goal, promises=each(p, (1, 1)), randomize=False)
    answer = goal.plan(p)
    assert answer.fixed == (1,)
    for j in range(p.h):
        r = replay(p, goal, answer, chosen=j)
        assert len(r.final.returned) == 1 and len(r.final.known) == 2
    print("scoped reference, two direct and K=1", answer.status)


def admission_checks():
    from activation import at_most, rate
    from omissions import Projection, _Outer

    v = Request("full", "view", (0, 1, 2, 3))
    lay = Layout("S1", 0, 2, (Gate(),), partitions=iter((range(4),)), when=iter((("full", (1,)),)))
    menu = generate(domain(4), (0,), (lay,), admit=available, extra=(v,))
    groups = [r for r in menu.requests if r.grouped]
    assert len(groups) == 2 and all(r.when == (("full", (1,)),) for r in groups)
    world = World((1,), (0,) * 4, {r.key: (0,) for r in menu.requests})
    q = Query(Budget(Bill(exec=2)), coverage=(Count("logical", 4),))
    p = menu.bind(q, Device(0, complete=True), (world,))
    assert search(p, Price((1,))).status == "INFEASIBLE"
    requires(
        ValueError,
        lambda: generate(
            domain(1),
            (0,),
            (),
            admit=available,
            anchors=((0, 1, 0),),
            extra=(Request(direct(0, 1), "view", (0,)),),
        ),
    )
    q = Query(Budget(Bill(exec=1)), monitor=iter(("a",)))
    p = Space(
        q, Device(0, complete=True), (Request("a", "S0", (0,)),), (World((1,), (1,), {"a": (1,)}),)
    )
    goal = Intent(((expected(p, (1,)),),), (at_most(rate(p, "ever"), 0),), False)
    result = goal.plan(p)
    assert result.fixed == (-1,) and not replay(p, goal, result).records
    outer = _Outer(p, Projection((("exec", 0),), True, True))
    requires(Illegal, lambda: replay(outer, goal, result))
    print("conditional groups locked, monitored call forbidden, ideal outer not deployable")


def canonical_feedback():
    # A backend may encode the same rational with int or Fraction. A proposer
    # must not recover a hidden world from the representation of this receipt.
    acts = [Request("v", "S4", (0, 1)), Request("a", "S0", (0,)), Request("b", "S0", (1,))]
    worlds = [
        World((F(1, 2),), y, {"v": (x,), "a": (1,), "b": (1,)})
        for y, x in [((1, 0), 1), ((0, 1), F(1))]
    ]
    p = Space(
        Query(Budget(Bill(exec=2)), 1, fp=F(1, 2), fn=0), Device(1, complete=True), acts, worlds
    )
    base = Lottery(iter([(1, evaluate(p, lambda h: Wave(("v",)) if not h else ()))]))

    def propose(h):
        if len(h) != 1:
            return None
        i = int(type(h[0][1].reads[0][0]) is int)
        return Policy(Wave(("ab"[i],)), {Feedback(((1,),), Bill(exec=1)): Policy((i,), {})})

    for g in (None, Guard(0, 0, (1,))):
        goal = Intent(((expected(p, (1,)),),), () if g else (expected(p, (1,), floor=0),), False)
        results = []
        for j in range(2):
            c = run(
                p,
                goal,
                base,
                observe=lambda a, j=j: p.predict(a.keys, j),
                randbelow=no_draw,
                propose=propose,
                guard=g,
            )
            assert c.status == "FROZEN" and c.records[1].revision == "SWITCH"
            assert type(c.records[0].receipt.reads[0][0]) is type(worlds[j].reads["v"][0])
            results.append(c.final.returned)
        assert results[0] == results[1]
        assert sum(p.q.utility(w.truth, r) for w, r in zip(worlds, results, strict=True)) / 2 == F(
            1, 4
        )


if __name__ == "__main__":
    canonical_feedback()
    coverage_cases()
    view_cases()
    high_precision()
    post_freeze()
    drift()
    scoped()
    witness()
    generation()
    release()
    admission_checks()
