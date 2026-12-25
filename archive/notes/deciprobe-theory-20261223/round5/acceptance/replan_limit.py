"""T97.4. Optional planning limits, paid prefixes and non-optional faults."""

from dataclasses import replace
from itertools import product
from unittest.mock import patch

from engine.contract import Denied
from engine.deploy import ProposalLimit
from engine.explain import ledger
from engine.running import Receipt
from engine.wire import parse, sample
from engine.workflow import optimize
from physical import Bill, Feedback, Wave

LIMIT = "REJECT_PROPOSAL_LIMIT"


def backend(bit, *, lost=False):
    def observe(ticket):
        if not ticket.turn:
            assert ticket.wave.keys == ("view",)
            return Receipt(ticket, Feedback(((bit,),), Bill(part=1)))
        assert ticket.turn == 1 and ticket.wave.keys == (f"S0.0.{bit}",)
        if lost:
            raise TimeoutError("lost after dispatch")
        return Receipt(ticket, Feedback(((1,),), Bill(exec=2)))

    return observe


def interrupted(at, program, error):
    def propose(frame):
        if len(frame.state.history) != at:
            return None
        if not program:
            raise error

        def candidate(f):
            if len(f.state.history) == at < 2:
                # Begin compiling a legal suffix, then abort at a descendant.
                # At the paid view deliberately try the other direction.
                if at == 0:
                    return Wave(("view",))
                return Wave((f"S0.0.{1 - int(f.state.paid['view'][0])}",))
            raise error

        return candidate

    return propose


def snapshot(g):
    edges = tuple(
        (s, s.frame, tuple((a, tuple(cells.items())) for a, cells in s.edges.items()))
        for s in g.nodes
    )
    return edges, tuple(g.programs.items()), tuple(g.rejected.items()), g.checks, g.scanned


def limits(report):
    graph = report.result.graph
    saved = snapshot(graph)
    checks = 0
    for bit in (0, 1):
        base = report.execute(backend(bit))
        assert base.status == "FROZEN" and base.final.returned == (bit,)
        assert base.spent == Bill(part=1, exec=2)
        for at, program, error in product(range(3), (False, True), (TimeoutError, ProposalLimit)):
            out = report.execute(backend(bit), propose=interrupted(at, program, error))
            assert out.status == "FROZEN" and out.final == base.final
            assert out.frame == base.frame and out.spent == base.spent
            assert out.records == tuple(
                replace(rec, reason=LIMIT) if i == at else rec for i, rec in enumerate(base.records)
            )
            assert ledger(report, out)["terminal_revision"] == (LIMIT if at == 2 else "CONTINUE")
            assert snapshot(graph) == saved
            checks += 1
    print("optional limits", checks, "frozen, both directions, part 1 exec 2, graph unchanged")


def faults(report, break_quote):
    decline = interrupted(1, False, TimeoutError)
    lost = report.execute(backend(0, lost=True), propose=decline)
    assert lost.status == "SUPPORT_FAILURE" and lost.reason == "NO_RECEIPT"
    assert lost.spent is None and lost.frame.log.spent == Bill(part=1)
    assert len(lost.records) == 2 and lost.records[-1].reason == LIMIT

    def candidate(f):
        return (lambda _: Wave(("S0.0.0",))) if f.state.history else None

    with patch.object(report.result.graph, "compile", side_effect=TimeoutError):
        internal = report.execute(backend(0), propose=candidate)
    break_quote()
    quote = report.execute(backend(0), propose=decline)
    for failed in (internal, quote):
        assert (
            failed.status == "SUPPORT_FAILURE" and failed.reason == "UNAVAILABLE_PLAN TimeoutError"
        )
        assert failed.spent == Bill(part=1) and len(failed.records) == 1
        assert failed.final is None
    try:
        replace(report.result, lower=2).execute(backend(0), propose=decline)
    except Denied as error:
        assert error.code == "STALE_GUARANTEE"
    else:
        raise AssertionError("stale starting guarantee was accepted")
    print("hard faults retained: compiler, quote, lost receipt, stale guarantee")


def main():
    task, work = parse(sample())
    broken = False

    def break_quote():
        nonlocal broken
        broken = True

    def price(state, batch):
        if broken and state.history:
            raise TimeoutError("quote unavailable")
        return task.board.price(state, batch)

    report = optimize(replace(task, board=replace(task.board, price=price)), work=work)
    assert report.ready and report.lower == report.upper == 1
    limits(report)
    faults(report, break_quote)


if __name__ == "__main__":
    main()
