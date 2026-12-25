"""Reconcile compact T106 tickets, full T95 histories, and native-shaped T99 replies."""

import json
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

from engine import blindfold, scenarios
from engine.contract import Denied
from engine.dialogue import run as interact
from engine.explain import describe, plain
from engine.portable_check import HIGH, UNIT, Mock, fixture, p
from engine.running import Receipt, Send, run
from engine.wire import parse, sample
from engine.workflow import DirectRegret, Task, Work, optimize
from physical import Bill, Budget, Feedback, Query, Wave


def ticket_matches(t, layouts, draws, mode):
    d = optimize(t, work=Work(0))
    assert d.ready and d.metric == "worst_regret_min" and d.method == "direct-regret"
    plan = d.result.result.plan
    assert plan.mode == mode
    total = 0
    for y in layouts:

        def light(ticket, y=y):
            return blindfold.Receipt(ticket, (y[ticket.ids[0]],), ticket.fee)

        def full(ticket, y=y, job=plan.job):
            i = ticket.requests[0].ids[0]
            reading = () if y[i] is None else ((F(3, 4),) if y[i] else (F(1, 4),))
            return Receipt(ticket, Feedback((reading,), Bill(exec=job.prices[i])))

        for tape in draws:
            a, b = iter(tape), iter(tape)
            raw = plan.execute(light, randbelow=lambda n, a=a: next(a))
            selected = d.execute(full, randbelow=lambda n, b=b: next(b))
            assert selected.status == raw.status == "FROZEN" and not selected.overspent
            assert selected.final.returned == raw.returned and selected.spent.exec == raw.spent
            assert len(selected.records) == len(raw.records)
            for i, j in zip(selected.records, raw.records, strict=True):
                assert (i.ticket.turn, i.ticket.requests[0].ids, i.reserve[1], i.first.exec) == (
                    j.ticket.turn,
                    j.ticket.ids,
                    j.reserve,
                    j.ticket.fee,
                )
            total += 1
    return total


def multiple():
    count = 0
    for randomize, feedback, mode, tapes in (
        (False, True, "fixed", [()]),
        (True, False, "mixed", tuple(product(range(3), range(5)))),
        (True, True, "adaptive", tuple(product(range(3), range(4)))),
    ):
        t = scenarios.unweighted(2, randomize=randomize, feedback=feedback).task
        d = optimize(t, work=Work(0))
        expected = {"fixed": F(1), "mixed": F(4, 5), "adaptive": F(3, 4)}
        assert d.lower == d.upper == expected[mode]
        count += ticket_matches(t, product((None, 0, 1), repeat=4), tapes, mode)
    for costs, budget, mode, den in (((1,) * 6, 1, "cyclic", 6), ((1,) * 5 + (2,), 2, "ticks", 7)):
        domain = scenarios._domain("alternate", 6)
        c = replace(
            t.board.contract,
            domain=domain,
            tie_ids=(),
            query=Query(Budget(Bill(exec=budget)), k=2, fn=0),
        )
        dev = scenarios._device((0,), lambda r, costs=costs: costs[r.ids[0]])
        job = replace(t, board=dev.bind(c))
        count += ticket_matches(
            job, [(1,) * 6, (0,) * 6, (None,) * 6], tuple((k,) for k in range(den)), mode
        )
    print("direct compact vs T95", count, "paths, five modes, regrets 1 4/5 3/4")


def single():
    t = scenarios.unweighted(1).task
    for count in (0, 2, None):
        d = optimize(t, work=Work(count))
        assert d.ready and d.lower == d.upper == F(1, 2)
        json.dumps(plain(describe(d, details=True)))

    def reply(ticket):
        fee = sum(4 if r.ids[0] == 0 else 2 for r in ticket.requests)
        return Receipt(ticket, Feedback(tuple(() for _ in ticket.requests), Bill(exec=fee)))

    windows = set()
    for coin in (0, 1):
        x = d.execute(reply, randbelow=lambda n, coin=coin: coin)
        assert x.status == "FROZEN" and x.spent == Bill(exec=4) and x.final.returned == ()
        assert x.records[0].reserve == (0, 4, 0, 0)
        windows.add(tuple(r.ticket.requests[0].ids[0] for r in x.records))
    assert windows == {(0,), (1, 2)}
    for fee in (3, 5):

        def bad(f, fee=fee):
            return Send(Wave(("S0.0.0",)), "BAD_RETAIN", retain=Bill(exec=fee))

        assert run(t.board, bad, lambda ticket: 1 / 0).status == "REFUSED"
    print("single quota reached all three ids, updated path holds and invalid retention rejected")


def native():
    m = Mock()
    ss = fixture(
        m,
        tiers=(HIGH,),
        groups=(),
        certified_s0=False,
        query=Query(Budget(Bill(exec=3 * UNIT), units=p.UNITS), k=1, fn=0),
        width=2,
    )
    t = Task(ss.board, DirectRegret(True, True, True))
    d = optimize(t, work=Work(0))
    assert d.status == "OPTIMAL" and d.lower == d.upper == F(1, 2)
    assert not m.hits("prob_true")
    try:
        d.execute_session(fixture(Mock()), randbelow=lambda n: 0)
    except Denied:
        pass
    else:
        raise AssertionError("foreign session granted")
    ans = d.execute_session(ss, randbelow=lambda n: 0)
    assert ans.status == "FROZEN" and ans.spent == Bill(exec=3 * UNIT)
    assert len(m.hits("prob_true")) == 1 and len(m.hits("prob_true")[0]) == 2
    assert len(ans.records) == 1 and len(ans.final.returned) == 1
    print("native mock, no score before dispatch, bought 2 keys in one wave, fee", ans.spent.exec)


def wire():
    q = sample()
    del q["hypotheses"], q["library"]
    q["domain"]["items"] = [["id" + str(i)] for i in range(4)]
    q["query"].update(coverage=[], monitor=[], k=2, min_score="1/2")
    q["query"]["budget"].update(pools=[], minimize=["exec"])
    q["device"].update(extra=[], rates={"S0.0": [1], "S0.0.3": [2]})
    q["target"] = {
        "risk": "direct-regret",
        "randomize": True,
        "complete": True,
        "width_prices": True,
    }
    t, w = parse(q)
    d = optimize(t, work=w)
    assert d.ready and d.lower == d.upper == F(3, 4)
    for first in (0, 1):
        sent = []

        def recv(first=first, sent=sent):
            ticket = json.loads(sent[-1])["dispatch"]
            return json.dumps(
                {
                    "ticket": ticket,
                    "reads": [[first if ticket["turn"] == 0 else 0]],
                    "bill": ticket["bill"],
                }
            )

        ans = interact(d, recv, sent.append, draw=lambda n: int(n == 4))
        assert ans.status == "FROZEN" and ans.spent.exec == 3
        rows = [json.loads(s)["dispatch"] for s in sent[:-1]]
        assert rows[0]["turn"] == 0 and len(rows) == 3 - first
        assert [t["bill"]["exec"] for t in rows] == ([1, 2] if first else [1, 1, 1])
    for key in ("complete", "randomize", "feedback", "width_prices"):
        q["target"][key] = "false"
        try:
            parse(q)
        except ValueError:
            pass
        else:
            raise AssertionError(key)
        q["target"][key] = True
    q["device"]["extra"] = [{"key": "pad", "kind": "view", "ids": [0], "needs": ["S0.0.0"]}]
    for k in (1, 2):
        q["query"]["k"] = k
        t, w = parse(q)
        assert not t.board.closed_menu and "pad" not in t.board.frame().spec
        d = optimize(t, work=w)
        assert d.status == "MISSING" and not d.ready
    print("two paid JSON branches, rejected four malformed flags and two expanding menus")


if __name__ == "__main__":
    multiple()
    single()
    native()
    wire()
