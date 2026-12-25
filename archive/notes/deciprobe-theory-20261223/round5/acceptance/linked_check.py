"""T112. Compare against Cartesian enumeration, then price all selected physical paths."""

import json
from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import comb, lcm, prod
from random import Random

from engine import candidates, dialogue
from engine.assembly import Section
from engine.compile_query import Capabilities, Hypotheses
from engine.contract import Contract, Denied
from engine.explain import describe, plain, trace
from engine.linked import Linked
from engine.linked_run import validate
from engine.running import Receipt
from engine.serial_example import Example, linked_sample, recall, serial
from engine.stats import Source
from engine.wire import parse
from engine.workflow import Library, Work, compare, optimize
from generate import Domain
from optimizer import Demand
from physical import Bill, Budget, Count, Feedback, Query, World

from .product_oracle import truth

exact = Work(None)


def piece(i, probabilities, tier, price, reads):
    name = f"local-{i}"
    key = f"S0.{tier}.0"
    device = Capabilities("v1", (tier,), 1, lambda r: "AVAILABLE", lambda s, b: (price,), True)
    rows = tuple(
        World(tuple(p if y else 1 - p for p in probabilities), (y,), {key: reads[y]})
        for y in (0, 1)
    )
    source = Source("test", "v1", name, "test", "synthetic", "declared")
    return Section(i + 1, name, device, Hypotheses(source, rows, "r", "v1", True, True), Library())


def contract(n, q):
    return Contract(Domain("joint", "filter", tuple((str(i),) for i in range(n))), q, 1, "r")


def trial(rng, index):
    h = rng.choice((1, 2, 2, 3))
    n = 2 + int(index % 3 != 0)
    parts = []
    for i in range(n):
        p = tuple(F(rng.randrange(5), 4) for _ in range(h))
        tier = rng.choice((0, 0, 1))
        reads = [(0,), (1,)] if tier else [rng.choice(((0,), (F(1, 2),), (1,))) for _ in range(2)]
        if rng.randrange(8) == 0:
            reads[rng.randrange(2)] = ()
        parts.append(piece(i, p, tier, rng.choice((1, 1, 2)), reads))
    clauses = []
    if index % 3:
        clauses.append(Count(rng.choice(("logical", "direct")), rng.randint(1, n)))
    if index % 4 == 0:
        clauses.append(Count(rng.choice(("direct", "reference")), 1, (0, n - 1)))
    q = Query(
        Budget(Bill(exec=rng.randint(1, n + 2))),
        rng.choice((0, 1, 1, 2, None)),
        clauses,
        min_score=rng.choice((0, F(1, 2))),
        tp=rng.choice((1, 2)),
        fp=rng.choice((0, 1, 2)),
        fn=rng.choice((0, 1)),
    )
    priorities = rng.choice(
        (("cost",), ("utility", "cost"), ("coverage", "utility"), ("cost", "coverage", "utility"))
    )
    risk = rng.choice(("weighted", "worst"))
    prior = (F(1, h),) * h if risk == "weighted" else ()
    kwargs = {}
    if index % 5 == 1:
        kwargs["floor"] = F(rng.randint(-2, 2), 2)
    elif index % 5 == 2:
        kwargs["epsilon"] = F(rng.randint(0, 4), 2)
    d = Demand(priorities, risk, bool(rng.randrange(2)), prior, **kwargs)
    return Linked(
        contract(n, q),
        tuple(parts),
        "generated conditional product",
        tuple(map(str, range(h))),
        rng.choice(("fixed", "free")),
        d,
    )


def verify_paths(t, d):
    """Evaluate actual utility only after freeze, including zero-weight hard worlds."""
    if not d.ready:
        return 0, 0
    x = d.result
    sets = tuple(product(*(s.model.rows for s in t.sections)))
    fixture = Example(t, sets)
    q = t.contract.query
    den = lcm(*(p.denominator for p, _ in x.plan.parts))
    left = n = waves = 0
    for weight, pt in x.plan.parts:
        sums = [[F(), F(), F()] for _ in t.labels]
        for i, layout in enumerate(sets):
            result = fixture.play(d, i, randbelow=lambda _, pick=left: pick)
            n += 1
            assert result.status == "FROZEN" and not result.overspent, (t, result)
            if t.order == "fixed":
                assert [v[0] for v in result.stages] == list(range(len(t.sections)))
            out = result.final.returned
            y = tuple(bit for row in layout for bit in row.truth)
            spent = 0
            for row in result.records:
                waves += 1
                assert row.settled_reads is not None
                reserve = row.reserve[1]
                assert result.spent.exec - spent <= reserve <= t.capacity - spent
                spent += row.ticket.due.exec
            assert spent == result.spent.exec
            covered = t.contract.n - len(result.unresolved)
            for j, col in enumerate(sums):
                m = prod(row.mass[j] for row in layout)
                col[0] += m * q.utility(y, out)
                col[1] += m * spent
                col[2] += m * covered
        left += int(weight * den)
        for j, (value, cost, count) in enumerate(sums):
            assert pt.value[j] <= value <= pt.value[j] + x.error, (value, pt.value[j], x.error)
            assert (cost, count) == (pt.cost[j], pt.covered[j])
    assert left == den
    return n, waves


def small():
    rng = Random(112)
    result = Counter()
    paths = waves = approx = mixed = 0
    for i in range(216):
        task = trial(rng, i)
        oracle = truth(task.contract, task.sections, task.target, task.order)
        d = optimize(task, work=exact)
        assert (d.status, d.result.scores) == oracle, (i, d.status, d.result.scores, oracle)
        result[d.status] += 1
        mixed += int(d.ready and len(d.result.plan.parts) > 1)
        a, b = verify_paths(task, d)
        paths += a
        waves += b
        if i % 2:
            t = replace(task, bins=rng.randint(1, 5))
            x = optimize(t, work=exact)
            if d.ready:
                assert x.upper >= d.lower
                if x.ready:
                    assert x.lower <= d.lower
                else:
                    assert x.status == "UNRESOLVED"
            else:
                assert not x.ready
            a, b = verify_paths(t, x)
            paths += a
            waves += b
            approx += 1
    print("product cases", sorted(result.items()), "selected lotteries", mixed)
    print("rounded comparisons", approx, "executions", paths, "waves", waves)


def crossing():
    checks = []
    src = serial().task
    for order, lottery, fee in (
        ("fixed", False, F(53, 8)),
        ("fixed", True, F(53, 8)),
        ("free", False, F(207, 32)),
        ("free", True, F(51, 8)),
    ):
        d = Demand(("cost",), "weighted", lottery, (1,), epsilon=src.epsilon)
        t = Linked(src.contract, src.sections, src.independence, ("one",), order, d)
        x = optimize(t, work=exact)
        assert truth(t.contract, t.sections, t.target, order) == ("OPTIMAL", (-fee,))
        assert x.status == "OPTIMAL" and x.lower == x.upper == -fee
        a, b = verify_paths(t, x)
        checks.append((str(fee), a, b))
    assert {p for p, _ in x.result.plan.parts} == {F(1, 13), F(12, 13)}
    assert all(pt.policy.move == 1 for _, pt in x.result.plan.parts)
    print("fixed/free pure/mixed", checks)


def controlled():
    t, work = parse(linked_sample())
    x = compare(t, work=work, kinds=("S4",))
    assert x.gain == (F(1, 8),) * 2 and x.disabled.lower == F(1, 2)
    d = x.enabled
    assert d.result.scores == (F(5, 8), -F(5, 2))
    assert truth(t.contract, t.sections, t.target) == (d.status, d.result.scores)
    assert verify_paths(t, d) == (16, 40)
    assert describe(d, details=True)["search"]["max_queue"] == 2
    example = recall()
    laws = []
    outcomes = []
    for i in (0, 10, 11):
        sent = []

        def receive(i=i, sent=sent):
            ticket = sent[-1]["dispatch"]
            row = example.rows[i][ticket["stage"]]
            return json.dumps(
                plain(
                    {
                        "ticket": ticket,
                        "reads": [row.reads[k] for k in ticket["keys"]],
                        "bill": ticket["bill"],
                    }
                )
            )

        result = dialogue.run(d, receive, lambda s, sent=sent: sent.append(json.loads(s)))
        assert "diagnostic_error" not in sent[-1]["execution"]
        outcomes.append((result.spent.exec, result.final.returned))
        if i:
            before = trace(d, result)["steps"][-1]["before"]
            assert {b["next"]["answer"] for b in before["branches"]} == {(0,), (1,)}
            laws.append(before)
    assert outcomes == [(2, (0,)), (3, (1,)), (3, (0,))] and laws[0] == laws[1]
    assert [optimize(replace(t, bins=r), work=work).lower for r in (1, 3, 4, 6)] == [
        F(1, 4),
        F(1, 2),
        F(5, 8),
        F(1, 2),
    ]
    print("late signal", outcomes, "gain", x.gain[0], "same prefix")

    for mode in ("unknown", "wrong", "missing"):

        def failed(ticket, mode=mode):
            if ticket.stage == 0:
                readings = example.rows[10][0].reads
                return Receipt(
                    ticket, Feedback(tuple(readings[k] for k in ticket.wave.keys), ticket.due)
                )
            if mode == "missing":
                return None
            if mode == "unknown":
                return Receipt(ticket, Feedback(((F(1, 3),),), ticket.due))
            return Receipt(ticket, Feedback(((0,),), Bill(exec=2)))

        r = d.execute(failed)
        assert r.final is None and r.records[-1].settled_reads is None
        assert (r.spent.exec if r.spent is not None else None) == {
            "unknown": 3,
            "wrong": 4,
            "missing": None,
        }[mode]
        assert trace(d, r)["steps"][-1]["before"] == laws[0]

    for task in (
        replace(t, labels=("one",)),
        replace(t, independence=""),
        replace(t, target=Demand(("utility",), "common", False)),
    ):
        assert optimize(task, work=exact).status == "MISSING"

    for k in (0, 1, 2, 4, 8):
        for restricted in (Work(k), Work(None, offers=k), Work(None, profiles=k)):
            cut = optimize(t, work=restricted)
            assert cut.upper >= d.lower and cut.ready and cut.lower <= d.lower
            validate(cut.result)
    print("failed receipts 3, missing premises 3, safe cutoffs 15")


def revoked():
    q = Query(Budget(Bill(exec=2)), 1, (Count("direct", 2),), fn=0)
    a, b = (piece(i, (F(1, 2),), 1, 1, ((0,), (1,))) for i in (0, 1))
    paid = []

    def admit(r):
        return "BROKEN" if paid else "AVAILABLE"

    def price(s, batch):
        if paid:
            raise OSError("unavailable")
        return (1,)

    def observe(ticket):
        paid.append(ticket.turn)
        return Receipt(ticket, Feedback(((1,),), ticket.due))

    target = Demand(("utility", "cost"), "weighted", False, (1,))
    for dev in (replace(b.device, admit=admit), replace(b.device, price=price)):
        paid.clear()
        task = Linked(
            contract(2, q), (a, replace(b, device=dev)), "synthetic", ("one",), "fixed", target
        )
        d = optimize(task, work=exact)
        out = d.execute(observe)
        assert out.status == "SUPPORT_FAILURE" and out.final is None
        assert paid == [0] and out.spent == Bill(exec=1) and out.unresolved == (1,)
        assert len(trace(d, out)["steps"]) == 1
    print("revoked availability or tariff, prior paid wave preserved")


def pricing():
    q = Query(Budget(Bill(exec=2)), 1, (Count("direct", 2),), tp=2, fn=0)
    parts = tuple(
        replace(piece(i, (i, 1 - i), 0, 1, ((1,), (1,))), library=Library(generate=False))
        for i in (0, 1)
    )
    target = Demand(("utility", "cost"), "worst", True)
    task = Linked(contract(2, q), parts, "synthetic", ("L", "R"), "fixed", target)
    full = optimize(task, work=exact)
    assert full.result.scores == (F(1, 2), -2)
    assert verify_paths(task, full) == (8, 16)
    assert optimize(replace(task, target=replace(target, randomize=False)), work=exact).lower == 0
    for d in (None, 10):
        for limit in range(10):
            a = optimize(replace(task, bins=d), work=Work(None, calls=limit))
            assert a.result.stats[5] <= limit
            assert a.upper >= full.lower
            if a.ready:
                validate(a.result)
                assert a.lower <= full.lower
    for bad in (None, lambda n: n, lambda n: True):
        observed = []
        try:
            full.execute(observed.append, randbelow=bad)
        except Denied:
            assert not observed
        else:
            raise AssertionError("accepted invalid random draw")
    print("worst pure 0 mixed", full.lower, "pricing caps 20, invalid draws 3")


def queues():
    xs = tuple(F(i, 101) for i in range(1, 101))
    options = tuple(((x, 1 - x * x / 2), i) for i, x in enumerate(xs))
    assert len(candidates.retain(options, 1)) == 100
    for i, x in enumerate(xs):
        assert max(options, key=lambda v: v[0][0] * x + v[0][1])[1] == i
    balanced = (((1, 0), 0), ((0, 1), 1), ((F(3, 5), F(3, 5)), 2))
    assert len(candidates.retain(balanced, 1)) == 3
    for h, k, bins in product((1, 2, 3), (0, 1, 2, 3), (2, 4, 6)):
        grid = tuple(product(range(bins + 1), repeat=h))
        pool = candidates.retain(tuple((v, i) for i, v in enumerate(grid * 4)), k)
        assert len(pool) <= k * (bins + 1) ** (h - 1)
    print("exposed candidates 100, balanced 3, queue bounds 36")


def scale():
    n, b, k = 48, 7, 2
    parts = tuple(piece(i, (F(1, 2),), 1, 1, ((0,), (1,))) for i in range(n))
    q = Query(Budget(Bill(exec=b)), k, fn=0)
    task = Linked(
        contract(n, q),
        parts,
        "independent",
        ("one",),
        "fixed",
        Demand(("utility", "cost"), "weighted", False, (1,)),
    )
    d = optimize(task, work=Work(20_000))
    assert d.ready and d.status == "OPTIMAL"
    hits = F(sum(min(k, j) * comb(b, j) for j in range(b + 1)), 2**b)
    price = sum(F(sum(comb(i, j) for j in range(k)), 2**i) for i in range(b))
    assert d.result.scores == (hits, -price)
    for y in (0, 1):
        result = d.execute(lambda t, y=y: Receipt(t, Feedback(((y,),), t.due)))
        assert result.spent.exec == (k if y else b) and len(result.final.returned) == k * y
    print("fixed 48, layouts 2^48, states", d.result.stats[0], "value", hits, "fee", price)


if __name__ == "__main__":
    small()
    crossing()
    controlled()
    revoked()
    pricing()
    queues()
    scale()
