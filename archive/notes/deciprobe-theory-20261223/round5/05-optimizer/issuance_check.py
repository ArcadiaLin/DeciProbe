"""T100. Independently enumerate outcomes, uniform audit draws and public T95 tickets."""

import sys
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import lcm
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.contract import Contract
from engine.graph import Graph, Language, Model
from engine.guards import Board, Stock
from engine.issuance import AuditReceipt, Goal, Law, Terms, dispatch, report, solve
from engine.plans import fixed
from engine.running import Receipt, run
from engine.stats import Catalog, Source
from generate import Domain, Registry
from physical import Bill, Budget, Count, Feedback, Missing, Query, Request
from search import Illegal


def _reject(exc, op):
    try:
        op()
    except exc:
        return
    raise AssertionError("expected rejection")


def _build(name, q, spec, fees, truths, mass, public, *, guaranteed=(), disabled=(), expand=True):
    d = Domain(name, "filter", tuple((str(i),) for i in range(len(truths[0]))))
    c = Contract(d, q, 1, "binary")
    stock = Stock(Registry(d, spec, ()), frozenset(guaranteed))
    b = Board(
        c, "v1", 1, lambda s: stock, lambda s, batch: tuple(fees[r.key] for r in batch), hard=True
    )
    src = Source("test", "v1", name, "query", "synthetic", "declared")

    def predict(i, f, w):
        (key,) = w.keys
        return Feedback((public[i][key],), Bill(exec=fees[key]))

    m = Model(Catalog(src, mass), truths, predict, c.protocol, b.version, True)
    g = Graph(
        b,
        m,
        Language(
            "without-" + ",".join(disabled) if disabled else "full",
            disabled_keys=frozenset(disabled),
        ),
    )
    return g.grow(states=None) if expand else g


def _law(g, t, rows):
    return Law(g.model.catalog, g.board.contract.protocol, g.board.version, t.ids, rows)


def _buy(bits):
    def review(ticket):
        (i,) = ticket.request.ids
        assert ticket.inside == (i in ticket.frozen.returned)
        assert i not in dict(ticket.frozen.known) and i not in ticket.frozen.blocked
        return AuditReceipt(ticket, bits[i], ticket.reserve)

    return review


def _one(disabled=(), *, hold=0, cap=4, expand=True):
    q = Query(
        Budget(
            Bill(exec=4, audit=1),
            ((("exec", "audit"), cap),),
            minimize=("exec", "audit"),
            hold=hold,
        ),
        1,
        (Count("direct", 1),),
        min_score=1,
    )
    spec = (Request("low", "S0", (0,)), Request("high", "S0", (0,), tier=1))
    return _build(
        "one",
        q,
        spec,
        {"low": 1, "high": 4},
        ((0,), (1,)),
        ((F(1, 5),), (F(4, 5),)),
        tuple({"low": (1,), "high": (i,)} for i in (0, 1)),
        guaranteed=("low", "high"),
        disabled=disabled,
        expand=expand,
    )


def _one_backend(bit):
    def observe(ticket):
        (key,) = ticket.wave.keys
        assert ticket.requests[0].key == key
        return Receipt(
            ticket,
            Feedback(((1,),), Bill(exec=1)) if key == "low" else Feedback(((bit,),), Bill(exec=4)),
        )

    return observe


def _switch():
    g = _one()
    t = Terms((0,), (1, 1), 0, 0, True)
    law = _law(g, t, ((0,), (1,)))
    base = Goal("worst", (F(3, 5),), (), (), False)
    totals = []
    paths = 0
    for coin in (False, True):
        costs = []
        for target in (0, F(1, 5), F(4, 5), F(9, 10), 1):
            goal = replace(base, issued=(target,), randomize=coin)
            plan = solve(g, t, goal, law=law)
            # The three nondominated choices have (issue, cost) = (0,1), (4/5,2), (1,4).
            expected = (
                (1 + target * F(5, 4) if target <= F(4, 5) else 2 + 10 * (target - F(4, 5)))
                if coin
                else (1 if target == 0 else 2 if target <= F(4, 5) else 4)
            )
            assert plan.cost == expected and plan.status == "OPTIMAL"
            assert plan.issued == plan.valid and plan.issued[0] >= target
            costs.append(str(plan.cost))
            den = lcm(*(w.denominator for w, _ in plan.parts))
            score = issued = price = 0
            for bit, position in product((0, 1), range(den)):
                chance = F(1 + 3 * bit, 5 * den)
                tape = iter((position,)) if den > 1 else iter(())
                out = dispatch(
                    plan,
                    _one_backend(bit),
                    review=_buy((bit,)),
                    randbelow=lambda n, tape=tape: next(tape) if n > 1 else 0,
                )
                paths += 1
                assert out.outcome.status == "FROZEN" and not out.overspent
                a = out.outcome.final.returned
                score += chance * ((2 * bit - 1) if a else -bit)
                issued += chance * (out.status == "CERTIFIED")
                price += chance * (out.spent.exec + out.spent.audit)
                assert len(out.outcome.records) == 1 and len(out.records) == out.spent.audit
                if out.records:
                    assert a == (0,) and out.status == ("CERTIFIED" if bit else "VIOLATED")
                if out.outcome.records[0].ticket.wave.keys == ("high",):
                    assert not out.records and a == ((0,) if bit else ())
            assert (score, issued, price) == (plan.utility[0], plan.issued[0], plan.cost)
        totals.append(",".join(costs))
    print("one item pure, randomized", *totals, "T95 paths", paths)
    best = solve(g, t, base, law=law, objective="issued")
    assert (
        best.score == 1
        and best.cost == 4
        and best.parts[0][1](g.start.frame).wave.keys == ("high",)
    )
    assert best.execute(_one_backend(0)).status == "CERTIFIED"
    target = replace(base, valid=(F(9, 10),))
    low = _one(("high",))
    assert solve(low, t, target, law=law).status == "PROMISE_CONFLICT"
    high = _one(("low",))
    assert solve(high, t, target, law=law).cost == 4
    # Additional purchases denied or unreachable under a shared cap.
    no = replace(t, ids=())
    assert solve(g, no, replace(base, issued=(F(4, 5),)), law=_law(g, no, ((), ()))).cost == 4
    assert (
        solve(_one(cap=1), t, replace(base, issued=(F(4, 5),)), law=law).status
        == "PROMISE_CONFLICT"
    )
    held = solve(_one(cap=2, hold=1), t, replace(base, issued=(F(4, 5),)), law=law)
    r = dispatch(held, _one_backend(1), review=_buy((1,)), randbelow=lambda n: 0)
    assert r.status == "CERTIFIED" and r.outcome.records[0].reserve == (0, 1, 0, 0, 1)
    assert r.spent == Bill(exec=1, audit=1)
    # Stand-alone physical dispatch, followed by a separate model-free frozen report.
    f = run(g.board, fixed(0, (0,)), _one_backend(0), auditable=t.ids)
    checked = report(g.board, f, t, (1, 0), review=_buy((0,)), randbelow=lambda n: 0)
    assert (
        f.final.returned == (0,)
        and checked.status == "VIOLATED"
        and checked.spent == Bill(exec=1, audit=1)
    )
    _reject(Illegal, lambda: report(g.board, f, t, (0, 0)))
    _reject(Illegal, lambda: dispatch(replace(held), _one_backend(0)))
    _reject(Missing, lambda: solve(g, t, target, law=replace(law, rows=((0,), (None,)))))
    prefix = _one(expand=False).seed((("low-only", fixed(0, (0,))),))
    _reject(Missing, lambda: solve(prefix, t, target, law=law))
    partial = solve(prefix, t, target, law=law, restricted=True)
    assert partial.status == "PROMISE_CONFLICT" and partial.scope[1] == "PREFIXES"
    print(
        "post-freeze",
        checked.status,
        "frozen",
        f.final.returned,
        "audit",
        f.audit_spent,
        "hold charged once",
    )


def _gate():
    q = Query(
        Budget(Bill(exec=5, audit=1), ((("exec", "audit"), 5),), minimize=("exec", "audit")),
        1,
        (Count("logical", 2),),
        min_score=1,
        fn=0,
    )
    spec = (
        Request("gate", "S1", (0, 1), 1),
        Request("a", "S0", (0,), 1),
        Request("b", "S0", (1,), 1),
    )
    prices = {"gate": 1, "a": 2, "b": 2}
    truths = ((0, 0), (1, 0))

    def graph(disabled):
        return _build(
            "gate",
            q,
            spec,
            prices,
            truths,
            ((F(3, 4),), (F(1, 4),)),
            tuple({"gate": (i,), "a": (i,), "b": (0,)} for i in (0, 1)),
            guaranteed=("a", "b"),
            disabled=disabled,
        )

    g = graph(())
    goal = Goal("worst", (), (), (), False, True)
    t = Terms((0, 1), (2, 1), 0, F(1, 2), True)
    law = _law(g, t, truths)
    plan = solve(g, t, goal, law=law)
    assert plan.cost == F(11, 4)
    assert solve(graph(("gate",)), t, goal, law=law).cost == 4
    assert plan.parts[0][1](g.start.frame).wave.keys == ("gate",)
    for bit in (0, 1):

        def observe(ticket, bit=bit):
            (key,) = ticket.wave.keys
            return Receipt(ticket, Feedback(((0 if key == "b" else bit,),), Bill(exec=prices[key])))

        for draw in (0, 1):
            r = dispatch(plan, observe, review=_buy((bit, 0)), randbelow=lambda n, d=draw: d)
            assert r.status == "CERTIFIED" and r.outcome.records[0].reserve == (0, 5, 0, 1, 5)
            if bit:
                assert r.spent == Bill(exec=5) and len(r.outcome.records) == 3
                assert [len(x.owed) for x in r.outcome.records] == [2, 1, 0]
                assert r.outcome.final.returned == (0,) and not r.records
            else:
                assert r.spent == Bill(exec=1, audit=1) and len(r.outcome.records) == 1
                assert r.outcome.final.returned == () and r.records[0][0].request.ids == (draw,)
    broken = dispatch(
        plan,
        lambda k: Receipt(k, Feedback(((F(1, 3),),), Bill(exec=1))),
        review=_buy((0, 0)),
        randbelow=lambda n: 0,
    )
    assert broken.status == "SUPPORT_FAILURE" and broken.spent == Bill(exec=1)
    assert broken.outcome.final is None and not broken.records
    print("mandatory gate", plan.cost, "no gate", 4, "shared reserve", 5)


def _empty(truths, mass, cap):
    n = len(truths[0])
    q = Query(Budget(Bill(audit=cap), minimize=("exec", "audit")), 1)
    spec = tuple(Request(str(i), "S0", (i,), 1) for i in range(n))
    return _build(
        "sample", q, spec, {r.key: 1 for r in spec}, truths, mass, tuple({} for w in truths)
    )


def _never(ticket):
    raise AssertionError("unexpected pre-freeze purchase")


def _sampling():
    # Fixed worlds with zero and one missed positives. 2 of 3 draws, risk 1/3.
    worlds = ((0, 0, 0), (1, 0, 0))
    g = _empty(worlds, ((F(1, 2), F(1, 4)), (F(1, 2), F(3, 4))), 2)
    t = Terms((0, 1, 2), (2, 1), 0, F(1, 3), True)
    goal = Goal((F(1, 2), F(1, 2)), (), (F(2, 3), F(1, 2)), (), False)
    plan = solve(g, t, goal, law=_law(g, t, worlds))
    assert plan.cost == 2 and plan.issued == goal.issued and plan.valid == (F(1, 2), F(1, 4))
    for mode in ("issued", "valid"):
        for aggregation in ("worst", (F(1, 2), F(1, 2))):
            for coin in (False, True):
                best = solve(
                    g,
                    t,
                    Goal(aggregation, (), (), (), coin),
                    law=_law(g, t, worlds),
                    objective=mode,
                )
                rates = plan.issued if mode == "issued" else plan.valid
                assert best.score == (min(rates) if aggregation == "worst" else sum(rates) / 2)
    counts = []
    for w in worlds:
        won = 0
        for a, b in product(range(3), range(2)):
            tape = iter((a, b))
            result = dispatch(plan, _never, review=_buy(w), randbelow=lambda n, t=tape: next(t))
            assert result.spent == Bill(audit=2)
            picked = {r.request.ids[0] for r, _ in result.records}
            assert len(picked) == 2
            assert (result.status == "CERTIFIED") == all(not w[i] for i in picked)
            won += result.status == "CERTIFIED"
        counts.append(won)
    assert counts == [6, 2]
    assert (
        solve(g, t, replace(goal, valid=goal.issued), law=_law(g, t, worlds)).status
        == "PROMISE_CONFLICT"
    )
    print("audit wins per six draws", *counts, "issued", *plan.issued, "valid", *plan.valid)


def _blocked():
    q = Query(Budget(Bill(exec=1, audit=1)), 1)
    g = _build(
        "blocked", q, (Request("r", "S0", (0,), 1),), {"r": 1}, ((0,),), ((1,),), ({"r": ()},)
    )
    t = Terms((0,), (1, 1), 0, 0, True)
    f = run(
        g.board,
        fixed(1, (0,)),
        lambda ticket: Receipt(ticket, Feedback(((),), Bill(exec=1))),
        auditable=t.ids,
    )
    assert f.final.blocked == (0,) and f.spent == Bill(exec=1)
    _reject(ValueError, lambda: report(g.board, f, t, (0, 1), review=_never, randbelow=lambda n: 0))
    assert report(g.board, f, t, (0, 0)).status == "UNRESOLVED" and f.audit_spent == 0


def _faults():
    worlds = ((0,), (0,))
    g = _empty(worlds, ((1,), (0,)), 1)
    t = Terms((0,), (1, 1), 0, 0, True)
    law = _law(g, t, ((0,), (None,)))
    target = Goal("worst", (), (1,), (), False)
    p = solve(g, t, target, law=law)
    assert (
        p.cost == 1
        and solve(g, t, replace(target, mandatory=True), law=law).status == "CERTIFICATE_CONFLICT"
    )
    fail = dispatch(p, _never, review=_buy((None,)), randbelow=lambda n: 0)
    assert fail.status == "UNRESOLVED" and fail.spent == Bill(audit=1)
    for fee in (0, 2, None):
        r = dispatch(
            p,
            _never,
            review=lambda ticket, fee=fee: AuditReceipt(ticket, 0, fee),
            randbelow=lambda n: 0,
        )
        assert r.status == "SUPPORT_FAILURE" and not r.report
        assert r.spent == (Bill(audit=fee) if fee is not None else None)
        assert r.overspent == ({0: False, 2: True, None: None}[fee])
    wrong = dispatch(
        p, _never, review=lambda ticket: AuditReceipt(replace(ticket), 0, 1), randbelow=lambda n: 0
    )
    assert wrong.reason == "BAD_AUDIT_RECEIPT" and wrong.spent == Bill(audit=1)
    worlds = ((0, 0), (1, 0), (0, 1))
    g = _empty(worlds, ((F(1, 2),), (F(1, 4),), (F(1, 4),)), 2)
    t = replace(t, ids=(0, 1))
    p = solve(g, t, replace(target, issued=(F(1, 2),)), law=_law(g, t, worlds))
    assert p.cost == 2
    r = dispatch(p, _never, review=_buy((1, 1)), randbelow=lambda n: 0)
    assert r.reason == "UNSUPPORTED_AUDIT_TRAJECTORY" and not r.report and r.spent == Bill(audit=2)
    print(
        "zero-mass failure", fail.status, "joint contradiction", r.reason, "charged", r.spent.audit
    )


if __name__ == "__main__":
    _switch()
    _gate()
    _sampling()
    _blocked()
    _faults()
