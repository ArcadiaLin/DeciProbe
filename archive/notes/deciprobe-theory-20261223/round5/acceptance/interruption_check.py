"""Synthetic interrupted providers after a paid prefix, including frozen simulated fees."""

import json

from engine import blindfold, dialogue, multi_quota, projected, scaling
from engine.projected_check import G1, UNIT, Native, group_law
from engine.running import Receipt
from engine.scenarios import combined, unweighted
from engine.wire import parse, sample
from engine.workflow import Work, optimize
from physical import Bill, Feedback


def binary(error, plan):
    accepted = []

    def observe(ticket):
        if accepted:
            raise error
        if isinstance(ticket, scaling.Order):
            z = scaling.Receipt((0,), ticket.fee)
        else:
            z = blindfold.Receipt(ticket, (0,), ticket.fee)
        accepted.append(z)
        return z

    out = plan.execute(observe)
    assert out.status == "SUPPORT_FAILURE" and out.spent is out.returned is None
    first, last = out.records
    failure = ("TRANSPORT_ERROR", type(error).__name__)
    if isinstance(out, scaling.Run):
        assert first[1] == accepted[0] and last[1] == failure
    else:
        assert first.receipt == accepted[0] and last.receipt == failure
        assert out.reason == "UNBOUND_RECEIPT"
        if isinstance(out, blindfold.Run):
            assert out.known_spent == 1 and out.valid == 1 and out.attempted == 2
    assert accepted[0].fee == 1


def adaptive(error, via_board):
    paid = []

    def toss(_):
        if paid:
            raise error
        return 0

    def observe(t):
        paid.append(t)
        if via_board:
            return Receipt(t, Feedback(((0,),), Bill(exec=1)))
        return blindfold.Receipt(t, (0,), t.fee)

    if via_board:
        plan = optimize(unweighted().task, work=Work(None))
    else:
        job = multi_quota.Job("adaptive", (1, 1, 1, 2), 3, 2, complete=True)
        plan = multi_quota.solve(job, randomize=True).plan
    out = plan.execute(observe, randbelow=toss)
    assert out.reason == "BAD_DRAW" and len(out.records) == len(paid) == 1
    assert out.spent == (Bill(exec=1) if via_board else 1)
    assert out.status == ("REFUSED" if via_board else "SUPPORT_FAILURE")


def audit(error, at_draw):
    e = combined()
    plan = optimize(e.task, work=Work(None))
    paid = []

    def observe(t):
        paid.append(t)
        raw = tuple(e.rows[0].reads[k] for k in t.wave.keys)
        return Receipt(t, Feedback(raw, Bill(exec=sum(plan.board.price(None, t.requests)))))

    def draw(_):
        if paid and at_draw:
            raise error
        return 0

    def review(_):
        assert not at_draw
        raise error

    out = plan.execute(observe, review=review, randbelow=draw)
    assert out.outcome.status == "FROZEN" and out.outcome.spent == Bill(exec=4)
    assert out.status == "SUPPORT_FAILURE" and out.report is None
    if at_draw:
        assert out.reason == "BAD_AUDIT_DRAW" and not out.records
        assert out.spent == out.outcome.spent
    else:
        assert out.reason == "UNKNOWN_AUDIT_CHARGE" and out.spent is None
        ((ticket, receipt),) = out.records
        assert ticket.frozen == out.outcome.final
        assert receipt == ("TRANSPORT_ERROR", type(error).__name__)


def native(error, compressed):
    rows = Native((0.9, 0.9), p_group_positive=1.0)

    def reader(table, task, ids, fields, tier, **opts):
        if "prob_true" in fields:
            raise error
        return rows(table, task, ids, fields, tier, **opts)

    s, choice, link, plan = group_law(reader, G1)
    out = projected.dispatch(s, choice, link) if compressed else s.run(plan)
    assert out.status == "SUPPORT_FAILURE" and out.reason == "BAD_RECEIPT"
    assert s.incident == (1, "READER_FAILURE") and out.spent == Bill(exec=5 * UNIT)
    assert out.frame.log.spent == Bill(exec=UNIT) and out.frame.log.owed == {(3, 0), (3, 1)}
    assert len(out.records) == 2 and len(out.frame.state.history) == 1


def wire(error):
    events = []

    def receive():
        ticket = events[-1]["dispatch"]
        if len(events) > 1:
            raise error
        return json.dumps({"ticket": ticket, "reads": [[0]], "bill": ticket["bill"]})

    task, work = parse(sample())
    decision = optimize(task, work=work)
    dialogue.run(decision, receive, lambda line: events.append(json.loads(line)))
    result = events[-1]["execution"]
    assert result["status"] == "SUPPORT_FAILURE" and result["spent"] is None
    first, last = result["steps"]
    assert first["actual"]["part"] == 1 and first["incorporated"]
    assert last["actual"] is None and not last["incorporated"]


def main():
    job = blindfold.Job("blind", 3, 2, 3, ((1, 1),), complete=True)
    blind = blindfold.solve(job, comparator="feasible", randomize=False).plan
    hetero = multi_quota.Job("fixed", (1, 1, 1), 3, 2, complete=True)
    fixed = multi_quota.solve(hetero, randomize=False).plan
    batch = scaling.Batch((1,), 1)
    stream = scaling.solve(scaling.Job((2,), (1,), (batch,), (), 2, 2, 1, 1, complete=True))
    ok = stream.execute(lambda t: scaling.Receipt((0,), t.fee))
    assert ok.status == "FROZEN" and ok.spent == 2 and ok.returned == ()

    cases = [(binary, p) for p in (blind, fixed, stream)]
    cases.extend((fn, mode) for fn in (adaptive, audit, native) for mode in (False, True))
    cases.append((wire,))
    for fn, *args in cases:
        for kind in (EOFError, StopIteration):
            fn(kind(), *args)
        marker = AssertionError("provider defect")
        try:
            fn(marker, *args)
        except AssertionError as caught:
            assert caught is marker
        else:
            raise AssertionError("provider assertion swallowed")
    print(f"paid-prefix cases={len(cases)} EOFError=ok StopIteration=ok")
    print("AssertionError=propagated normal-generator-end=FROZEN")


if __name__ == "__main__":
    main()
