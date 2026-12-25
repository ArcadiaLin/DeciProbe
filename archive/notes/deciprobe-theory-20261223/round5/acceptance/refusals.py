"""Six boundary errors from the independent review and a lost receipt."""

from dataclasses import replace
from fractions import Fraction as F

from engine.contract import Denied
from engine.guards import Stock
from engine.plans import obligations
from engine.running import Receipt, Send, Stop, run
from engine.synthetic import tiny, unit_backend
from generate import Registry
from physical import Bill, Budget, Feedback, Gate, Query, Request, Wave


def changing_identity():
    base = tiny(None, n=2, query=Query(Budget(Bill(part=1, exec=3))))
    direct = tuple(r for r in base.offers(None).registry.requests if r.kind == "S0")
    reqs = direct + (Request("view", "view", (0, 1)),)

    def stock(s):
        specs = reqs
        if "view" in s.paid:
            ids = (0, 1) if s.paid["view"] == (0,) else (1, 0)
            specs += (Request("choice", "S2", ids, needs=("view",)),)
        return Stock(Registry(base.contract.domain, specs, ()), frozenset(r.key for r in direct))

    def program(f):
        if "view" not in f.state.paid:
            return Wave(("view",))
        if "choice" not in f.state.paid:
            return Wave(("choice",), (Gate(),))
        return obligations(f) or Stop()

    board = replace(base, offers=stock)
    stale = []

    def observer(bit):
        def answer(ticket):
            if ticket.turn == 0:
                return Receipt(ticket, Feedback(((bit,),), Bill(part=1)))
            if ticket.turn == 1:
                stale.append(Receipt(ticket, Feedback(((0, 1, 0, 0),), Bill(exec=1))))
                return stale[0]
            return Receipt(ticket, Feedback(((1,),), Bill(exec=1)))

        return answer

    assert run(board, program, observer(0)).final.returned == (0,)
    rejected = run(board, program, observer(1))
    assert rejected.reason == "FOREIGN_RECEIPT" and stale[0].ticket != stale[1].ticket


def guards():
    b = tiny(None, n=2, width=2, query=Query(Budget(Bill(exec=2, tune=2), earmark=(3, 2))))
    stock = b.offers(None)
    requests = tuple(
        replace(r, anchor_for="S0.0.0") if r.key == "S0.1.0" else r for r in stock.registry.requests
    )
    board = replace(
        b,
        offers=lambda s: Stock(Registry(b.contract.domain, requests, ())),
        price=lambda s, batch: (1,) * len(batch),
    )
    out = run(
        board,
        lambda f: Wave(("S0.0.1", "S0.1.0") if f.log.paid else ("S0.0.0",)),
        unit_backend(lambda k: (1,)),
    )
    assert len(out.records) == 1 and out.reason == "TUNING_NOT_AVAILABLE"
    assert not run(replace(b, hard=False), lambda f: Send(None, "invalid"), None).records

    def numeric(f):
        if not f.log.paid:
            return Wave(("S0.0.0",))
        if type(f.log.paid[0][1][0]) is int:
            return Wave(("S0.0.1",))
        return Stop()

    one, two = [run(b, numeric, unit_backend(lambda k, x=x: (x,))) for x in (1, F(1))]
    assert one.final == two.final and one.final.returned == (0,)
    assert type(one.records[0].receipt.feedback.reads[0][0]) is int
    assert type(one.frame.log.paid[0][1][0]) is F

    def broken(s):
        hidden = Request("hidden", "S1", (1, 0), when=(("view", None),))
        return Stock(Registry(b.contract.domain, (hidden,), ()))

    try:
        replace(b, offers=broken).frame()
    except Denied as e:
        assert e.code == "BAD_CONDITION"
    else:
        raise AssertionError("malformed condition disclosed the group")


def failures():
    b = tiny(None, n=1, cap=5)

    def plan(f):
        return Wave(("S0.0.0",)) if not f.log.paid else Stop()

    probe = replace(b, probes=frozenset(("S0.0.0",)), probe_cap=1)
    result = run(probe, plan, unit_backend(lambda k: (1,), charge=lambda t: Bill(exec=2)))
    assert result.status == "SUPPORT_FAILURE" and result.overspent and result.probe_spent == 2

    def change(s):
        stock = b.offers(s)
        r = stock.registry
        return replace(stock, registry=replace(r, requests=r.requests * 2)) if s.history else stock

    result = run(replace(b, offers=change), plan, unit_backend(lambda k: (1,)))
    assert result.reason.startswith("BAD_REGISTRY") and result.spent.exec == 1

    def lost(t):
        raise TimeoutError

    result = run(b, plan, lost)
    assert result.status == "SUPPORT_FAILURE" and result.spent is None and result.overspent is None


if __name__ == "__main__":
    changing_identity()
    guards()
    failures()
    print(
        "ordered identity, release, malformed proposal, equal receipts, visibility, charge and loss OK"
    )
