"""T98 vs T95: re-execute the same paid histories, including malformed callbacks."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product

if __package__:
    from . import scaling as api
    from .scaling_bridge import bridge
else:
    import scaling as api
    from scaling_bridge import bridge

from engine.contract import Denied
from engine.running import Receipt as Signed
from engine.running import Send, Stop, run
from physical import Bill, Feedback, Wave


def _denied(f):
    try:
        f()
    except Denied:
        return
    raise AssertionError("expected refusal")


def _check(plan, bound, observe):
    direct = plan.execute(observe)
    result = bound.execute(observe)
    assert result.status == direct.status == "FROZEN"
    assert result.spent == Bill(exec=direct.spent)
    assert bound.returned(result) == direct.returned
    assert len(direct.records) == len(result.frame.state.history)
    marked = 0
    for j, ((order, z), r) in enumerate(zip(direct.records, result.records, strict=True)):
        assert r.ticket == bound.ticket(order, j)
        assert bound.order(r.ticket) == order
        assert tuple(a.key for a in r.ticket.requests) == r.ticket.wave.keys
        assert r.receipt.feedback == bound.feedback(order, z)
        assert bound.receipt(r.ticket, r.receipt.feedback) == z
        assert r.first == Bill(exec=z.fee) and not r.owed
        assert r.reserve == (0, z.fee, 0, 0)
        if order.kind == "S4":
            assert not marked
            marked = z.fee
    assert result.frame.state.probe_spent == marked
    assert len(result.final.returned) <= bound.board.contract.k
    assert all(dict(result.final.known)[i] == 1 for i in result.final.returned)
    return len(direct.records)


def _small():
    direct = (api.Batch((1, 0), 2), api.Batch((0, 1), 2))
    basic = api.Job((2, 2), (1, -1), direct, (api.Probe(2, 1),), 3, 1, 1, 1, True)
    table = direct + (api.Batch((1, 1), 3), api.Batch((0, 2), 3), api.Batch((2, 0), 3))
    jobs = (basic, replace(basic, k=3, batches=table, budget=5), replace(basic, k=0))
    paths = waves = 0
    for n, job in enumerate(jobs):
        result = api.solve(job)
        if n == 0:
            assert result.next().kind == "S4"
        if n == 2:
            assert result.next() is None
        policies = (
            result,
            result.baseline_plan,
            api.solve(job, limit=1),
            api.solve(job, probe=False),
        )
        for p, plan in enumerate(policies):
            bound = bridge(plan, scope=f"small-{n}-{p}")
            names = tuple((i, j) for i in (-1, 0, 1) for j in range(2))
            for bits in product((0, 1), repeat=6):
                raw = dict(zip(names, bits, strict=True))

                def observe(o, raw=raw):
                    return api.Receipt(tuple(raw[k] for k in o.keys), o.fee)

                waves += _check(plan, bound, observe)
                paths += 1
    print("labeled paths", paths, "waves", waves)


def _paths():
    job = api.witness()
    enabled = api.solve(job)
    bound = bridge(enabled, scope="live-demo")
    assert bound.prefixes == (7, 7)
    assert bound.board.contract.n == 14
    mixed = api.solve(job, probe=False)
    other = bridge(mixed, scope="mixed")
    assert other.prefixes == (4, 4) and not other.board.probes
    assert len(mixed.next().keys) == 8 and mixed.next().fee == 4
    assert _check(mixed, other, lambda o: api.Receipt((1,) * 8, 4)) == 1
    assert other.returned(other.execute(lambda o: api.Receipt((1,) * 8, 4))) == (
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 0),
    )
    for j in range(10):

        def read(o, j=j):
            if o.kind == "S4":
                return api.Receipt((1,) * j + (0,) * (9 - j), o.fee)
            assert all(i == int(j < 5) for i, k in o.keys)
            return api.Receipt((1,) * 7, o.fee)

        assert _check(enabled, bound, read) == 2
    print("100000 candidates, direct prefixes", other.prefixes, "with panel", bound.prefixes)

    delayed = api.solve(replace(job, alpha=2, budget=7, k=14))
    link = bridge(delayed, scope="delayed")
    paths = 0
    for h in range(8):
        for j in range(10) if h == 3 else (0,):

            def response(o, h=h, j=j):
                if o.kind == "S4":
                    return api.Receipt((1,) * j + (0,) * (9 - j), o.fee)
                if o.keys == tuple((0, i) for i in range(7)):
                    return api.Receipt((1,) * h + (0,) * (7 - h), o.fee)
                return api.Receipt((1,) * len(o.keys), o.fee)

            assert _check(delayed, link, response) == 2 + int(h == 3)
            paths += 1
    print("delayed paths", paths, "prefixes", link.prefixes)
    huge = 10**20
    job = api.Job((huge,), (1,), (api.Batch((1,), 1),), (), huge, 1, huge, 1, True)
    plan = api.solve(job, limit=1)
    cut = bridge(plan, scope="prefix")
    assert cut.prefixes == (129,)
    assert _check(plan, cut, lambda order: api.Receipt((0,), 1)) == 129
    print("10^20 inventory, truncated direct prefix", cut.prefixes)


def _bad():
    job = api.witness()
    plan = api.solve(job)
    bound = bridge(plan, scope="negative")
    order = plan.next()
    t = bound.ticket(order, 0)
    _denied(lambda: bound.order(replace(t, version="foreign")))
    _denied(lambda: bound.order(replace(t, requests=t.requests[:-1])))
    _denied(lambda: bound.ticket(replace(order, kind="S0"), 0))
    _denied(lambda: bound.ticket(replace(order, keys=order.keys[::-1]), 0))
    _denied(lambda: bound.ticket(replace(order, fee=0), 0))
    _denied(lambda: bound.board.quote(bound.board.frame(), Wave(t.wave.keys[1:])))
    _denied(lambda: bound.receipt(t, Feedback(((F(1, 2),),) * 9, Bill(exec=1))))
    assert bound.receipt(t, Feedback(((F(1),),) * 9, Bill(exec=1))) == api.Receipt((1,) * 9, 1)

    def success(o):
        return api.Receipt((1,) * len(o.keys), o.fee)

    for bad in (Stop((0,)), Send(t.wave, "repeat")):
        failed = run(
            bound.board,
            lambda f, bad=bad: bad if f.state.history else bound.program(f),
            bound.observe(success),
        )
        assert failed.status == "REFUSED" and failed.spent == Bill(exec=1) and failed.final is None
        assert not failed.frame.eligible and not failed.frame.coverage[0]
    paid = 0
    for z in (
        api.Receipt((1,) * 9, 0),
        api.Receipt((1,) * 9, 2),
        api.Receipt((1,) * 8, 1),
        api.Receipt((2,) * 9, 1),
        api.Receipt((True,) * 9, 1),
        api.Receipt((F(1),) * 9, 1),
        api.Receipt((), 1),
        api.Receipt((0,) * 9, 8),
    ):
        _denied(lambda z=z: bound.feedback(order, z))
        report = bound.execute(lambda o, z=z: z)
        assert report.status == "SUPPORT_FAILURE" and bound.returned(report) is None
        assert len(report.records) == 1 and not report.frame.state.history
        assert report.spent == Bill(exec=z.fee)
        assert report.overspent == (z.fee > job.budget)
        paid += 1
    for fee in (1, 3, 8):

        def synthetic(ticket, fee=fee):
            if not ticket.turn:
                return bound.observe(success)(ticket)
            return Signed(ticket, Feedback(((F(1, 2),),) * 7, Bill(exec=fee)))

        failed = run(bound.board, bound.program, synthetic)
        assert failed.status == "SUPPORT_FAILURE" and failed.final is None
        assert failed.spent == Bill(exec=1 + fee) and len(failed.records) == 2
        assert len(failed.frame.state.history) == 1 and failed.frame.state.probe_spent == 1
        paid += 1
    wrong = bound.execute(lambda o: None)
    assert wrong.spent is None and wrong.status == "SUPPORT_FAILURE"
    print(
        "duplicate and fabricated qualification refused, paid failures",
        paid,
        "unknown bill retained",
    )


if __name__ == "__main__":
    _small()
    _paths()
    _bad()
