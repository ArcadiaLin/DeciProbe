"""Reconcile T110's reachable indices, reserve, score ties and real-shaped synthetic bills."""

import json
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

from engine import scenarios, wide_quota
from engine.contract import Denied
from engine.dialogue import run as interact
from engine.explain import describe
from engine.portable_check import HIGH, UNIT, Mock, fixture, p
from engine.running import Receipt
from engine.wire import parse, sample
from engine.workflow import DirectRegret, Task, Work, optimize
from physical import Bill, Budget, Feedback, Missing, Query


def build(prices, budget, k, randomize=True):
    base = scenarios.wide().task
    contract = replace(
        base.board.contract,
        domain=scenarios._domain("tariff", len(prices)),
        query=Query(Budget(Bill(exec=budget)), k=k, min_score=F(1, 2), fn=2),
        tie_ids=tuple(str(j) for j in reversed(range(len(prices)))),
    )
    dev = replace(
        scenarios._device((0,), lambda r: 1),
        width=len(prices[0]),
        price=lambda s, requests: tuple(prices[r.ids[0]][len(requests) - 1] for r in requests),
    )
    return Task(dev.bind(contract), DirectRegret(randomize, True, True))


def cases():
    # Certified constant-cardinality examples. The sets and batch widths are independent inputs.
    total = bills = early = 0
    for prices, budget, ids, steps in (
        (((3, 1), (4, 2), (3, 1), (4, 2)), 4, (0, 1, 2, 3), (2,)),
        (((9, 1), (9, 9), (9, 1)), 2, (0, 2), (2,)),
        (((5, 1),) * 5, 4, tuple(range(5)), (2, 2)),
    ):
        for k, rand in product((0, 2, None), (False, True)):
            t = build(prices, budget, k, rand)
            d = optimize(t, work=Work(0))
            x = d.result.result
            assert isinstance(x, wide_quota.Decision) and x.reachable == ids
            n, m = len(ids), sum(steps)
            quota = min(n, k) if k is not None else n
            expected = F(min(quota, m) * (n - m), n) if rand else F(min(quota, m, n - m))
            assert d.status == "OPTIMAL" and d.lower == d.upper == 3 * expected
            assert describe(d, details=True)["search"]["sizes"] == steps
            worst = F(0)
            for layout in product((None, 0, 1), repeat=len(prices)):
                target = min(quota, m, sum(layout[i] == 1 for i in ids))
                scores = []
                for rank in range(n if rand and 0 < m < n and k != 0 else 1):
                    draws = []
                    route = (ids[rank:] + ids[:rank])[:m]

                    def draw(den, draws=draws, rank=rank):
                        draws.append(den)
                        return rank

                    def reply(ticket, layout=layout, prices=prices):
                        width = len(ticket.requests)
                        seq = tuple(r.ids[0] for r in ticket.requests)
                        # Positive hits use the exact threshold. Failures remain unresolved.
                        raw = tuple(() if layout[i] is None else (F(layout[i], 2),) for i in seq)
                        due = sum(prices[i][width - 1] for i in seq)
                        return Receipt(ticket, Feedback(raw, Bill(exec=due)))

                    o = d.execute(reply, randbelow=draw)
                    assert o.status == "FROZEN" and o.spent.exec <= budget
                    assert draws == ([n] if rand and 0 < m < n and k != 0 else [])
                    kept = []
                    used = j = 0
                    amounts = []
                    for w in steps:
                        amounts.append(sum(prices[i][w - 1] for i in route[j : j + w]))
                        j += w
                    j = 0
                    for a, w in enumerate(steps):
                        if len(kept) >= quota:
                            early += bool(a)
                            break
                        record = o.records[a]
                        batch = route[j : j + w]
                        assert tuple(r.ids[0] for r in record.ticket.requests) == batch
                        assert record.reserve == (0, sum(amounts[a:]), 0, 0)
                        assert record.first.exec == amounts[a]
                        kept.extend(i for i in batch if layout[i] == 1)
                        used += amounts[a]
                        j += w
                        bills += 1
                    assert o.spent.exec == used
                    assert o.final.returned == tuple(sorted(kept, reverse=True)[:quota])
                    scores.append(len(o.final.returned))
                    total += 1
                worst = max(worst, target - F(sum(scores), len(scores)))
            assert worst == expected
    print("wide paths", total, "wave charges", bills, "full quota before last wave", early)


def exclusions():
    charges = ((1, 2), (1, 2), (1, 2), (2, 2))
    fallback = build(charges, 3, 2)
    d = optimize(fallback, work=Work(0))
    info = describe(d)["search"]
    assert info["mode"] == "adaptive" and info["singles_dominate"] is True
    assert d.lower == d.upper == F(9, 4)
    assert optimize(fallback, work=Work(0, cpu_ms=0)).interrupted
    parent = scenarios.wide().task
    for other in (
        replace(parent, target=replace(parent.target, width_prices=False)),
        replace(parent, target=replace(parent.target, complete=False)),
        replace(parent, board=replace(parent.board, closed_menu=False)),
        replace(parent, board=replace(parent.board, hard=False)),
        replace(parent, board=replace(parent.board, shape=lambda batch: len(batch) == 1)),
        replace(parent, board=replace(parent.board, price=lambda s, b: (0,) * len(b))),
        replace(parent, board=replace(parent.board, price=lambda s, b: None)),
    ):
        denied = optimize(other, work=Work(0))
        assert not denied.ready and denied.status == "MISSING"
    d = optimize(parent, work=Work(0))
    for bad in (None, lambda n: n, lambda n: True):
        try:
            d.execute(lambda t: 1 / 0, randbelow=bad)
        except (Missing, Denied):
            pass
        else:
            raise AssertionError("draw validated after dispatch")
    for fee in (2, 5):

        def wrong(t, fee=fee):
            return Receipt(t, Feedback(((1,), (1,)), Bill(exec=fee)))

        result = d.execute(wrong, randbelow=lambda n: 0)
        assert result.status == "SUPPORT_FAILURE" and result.spent.exec == fee
        assert result.overspent == (fee > 4)
    print("singletons recovered adaptive 9/4, seven gaps, three invalid draws, two off-price bills")


def native():
    memory = Mock()
    ss = fixture(
        memory,
        tiers=(HIGH,),
        groups=(),
        certified_s0=False,
        query=Query(Budget(Bill(exec=3 * UNIT), units=p.UNITS), k=2, fn=0),
        width=2,
    )
    d = optimize(Task(ss.board, DirectRegret(True, True, True)), work=Work(0))
    assert d.status == "OPTIMAL" and d.lower == d.upper == 1 and not memory.hits("prob_true")
    o = d.execute_session(ss, randbelow=lambda n: n - 1)
    assert o.status == "FROZEN" and o.spent.exec == 3 * UNIT
    assert len(memory.hits("prob_true")) == 1
    assert tuple(r.ids[0] for r in o.records[0].ticket.requests) == (3, 0)
    print("native mock bought positions 3 and 0 after planning, one wave", o.spent.exec)


def wire():
    q = sample()
    del q["hypotheses"], q["library"]
    q["domain"]["items"] = [["item" + str(i)] for i in range(4)]
    q["query"].update(coverage=[], monitor=[], k=2, min_score="1/2")
    q["query"]["budget"].update(pools=[], minimize=["exec"])
    q["query"]["budget"]["caps"]["exec"] = 4
    q["device"].update(
        extra=[], width=2, rates={"S0.0": [3, 1], "S0.0.1": [4, 2], "S0.0.3": [4, 2]}
    )
    q["target"] = {
        "risk": "direct-regret",
        "randomize": True,
        "complete": True,
        "width_prices": True,
    }
    t, w = parse(q)
    d = optimize(t, work=w)
    assert d.ready and d.lower == d.upper == 1
    out = []

    def reply():
        ticket = json.loads(out[-1])["dispatch"]
        assert ticket["members"] == [[3], [0]] and ticket["bill"]["exec"] == 3
        return json.dumps({"ticket": ticket, "reads": [[1], []], "bill": ticket["bill"]})

    o = interact(d, reply, out.append, draw=lambda n: 3)
    assert o.status == "FROZEN" and o.final.returned == (3,)
    print("wire width two, confirmed 3, paid unresolved 0, exec", o.spent.exec)


if __name__ == "__main__":
    cases()
    exclusions()
    native()
    wire()
