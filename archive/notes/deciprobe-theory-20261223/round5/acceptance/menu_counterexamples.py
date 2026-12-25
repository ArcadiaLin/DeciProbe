"""T121. Full T97 graphs for three boundaries of the reduction to direct requests."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import lcm

from engine.compile_query import Capabilities, Hypotheses
from engine.contract import Contract
from engine.graph import Graph, Language
from engine.running import Receipt
from engine.solve import choose, regret
from engine.stats import Source
from generate import Domain, direct
from physical import Bill, Budget, Feedback, Query, Request, World


def layouts(n):
    """One point-mass law per binary vector, with the same auxiliary response."""
    for j, truth in enumerate(product((0, 1), repeat=n)):
        mass = tuple(F(int(i == j)) for i in range(2**n))
        reads = {direct(i, 0): (v,) for i, v in enumerate(truth)}
        yield World(mass, truth, {**reads, "signal": (0,)})


def game(rows, rates, cap, *, signal):
    n = len(rows[0].truth)
    domain = Domain("T121", "filter", tuple((str(i),) for i in range(n)))
    q = Query(Budget(Bill(exec=cap)), k=1, min_score=F(1, 2), fn=0)
    c = Contract(domain, q, 0, "synthetic-binary")

    def quote(state, batch):
        return tuple(1 if r.kind == "S4" else rates[len(batch) - 1] for r in batch)

    device = Capabilities(
        "fixture",
        (0,),
        len(rates),
        lambda r: "AVAILABLE",
        quote,
        True,
        extra=(Request("signal", "S4", tuple(range(n))),),
    )
    board = device.bind(c)
    src = Source("binary", "v1", domain.identity, "layout", "synthetic", "declared")
    model = Hypotheses(src, rows, c.protocol, board.version, True, True).bind(board)
    language = Language(disabled=() if signal else ("S4",))
    g = Graph(board, model, language).grow(states=None)
    assert g.complete and not g.missing
    values = []
    for private in (False, True):
        goal = regret(g, randomize=private)
        informed = tuple(r.target for r in goal.levels[0])
        d = choose(g, goal)
        assert d.status == "OPTIMAL" and d.lower == d.upper
        # Replay the entire private draw space, accumulating TP under each law.
        den = lcm(*(p.denominator for p, _ in d.plan.parts))
        assert private or den == 1
        hits = [F()] * g.h
        for row in rows:

            def observe(ticket, row=row):
                reads = tuple(row.reads[k] for k in ticket.wave.keys)
                fee = sum(quote(None, ticket.requests))
                return Receipt(ticket, Feedback(reads, Bill(exec=fee)))

            for draw in range(den):
                out = d.execute(observe, randbelow=lambda _, draw=draw: draw)
                assert out.status == "FROZEN" and out.spent.exec <= cap
                ids = out.final.returned
                assert len(ids) <= 1 and all(row.truth[i] for i in ids)
                for j, mass in enumerate(row.mass):
                    hits[j] += mass * len(ids) / den
        loss = max(v - h for v, h in zip(informed, hits, strict=True))
        assert loss == -d.lower
        values.append(loss)
    return informed, tuple(values)


def padding():
    # S0 alone costs 4. Two S0 cost 2+2. One S0 with a constant S4 costs 2+1.
    rows = tuple(layouts(2))
    direct_tp, direct_loss = game(rows, (4, 2), 3, signal=False)
    mixed_tp, mixed_loss = game(rows, (4, 2), 3, signal=True)
    assert direct_tp == (0,) * 4 and mixed_tp == (0, 1, 1, 1)
    assert direct_loss == (0, 0) and mixed_loss == (1, F(1, 2))
    print("padding TP 0 -> 1, pure 0 -> 1, private 0 ->", mixed_loss[1])


def informed_law():
    # Keep all four uninformative point masses. Only the fifth law splits
    # evenly between 01 with signal 0 and 10 with signal 1.
    rows = [replace(r, mass=r.mass + (F(1, 2) if r.truth == (0, 1) else F(),)) for r in layouts(2)]
    positive = rows[2]
    rows.append(
        replace(positive, mass=(F(),) * 4 + (F(1, 2),), reads={**positive.reads, "signal": (1,)})
    )
    direct_tp, direct_loss = game(rows, (2,), 3, signal=False)
    full_tp, full_loss = game(rows, (2,), 3, signal=True)
    assert direct_tp[:4] == full_tp[:4] == (0, 1, 1, 1)
    assert (direct_tp[4], full_tp[4]) == (F(1, 2), 1)
    assert direct_loss == full_loss == (1, F(1, 2))
    print("known law TP", direct_tp[4], "->", full_tp[4], "unchanged regrets", *full_loss)


def leakage():
    # Both 0 and 1/4 are negative. Their distinction reveals the second bit.
    rows = tuple(layouts(3))
    changed = tuple(
        replace(r, reads={**r.reads, direct(0, 0): (F(1, 4),)}) if r.truth[:2] == (0, 1) else r
        for r in rows
    )
    for signal in (False, True):
        tp, plain = game(rows, (1,), 2, signal=signal)
        other, leak = game(changed, (1,), 2, signal=signal)
        assert tp == other == (0,) + (1,) * 7
        assert plain == (1, F(1, 3)) and leak == (0, 0)
    print("raw leakage, pure 1 -> 0, private", plain[1], "-> 0")


def chance():
    # Truth is fixed per law, but the paid score supplies a fair coin.
    rows = tuple(
        replace(
            r,
            mass=tuple(F(x, 2) for x in r.mass),
            reads={**r.reads, "signal": (s,)},
        )
        for r in layouts(2)
        for s in (0, 1)
    )
    _, base = game(rows, (2,), 3, signal=False)
    _, coin = game(rows, (2,), 3, signal=True)
    assert base == (1, F(1, 2)) and coin == (F(1, 2),) * 2
    print("paid random bit without leakage, pure", base[0], "->", coin[0])


if __name__ == "__main__":
    padding()
    informed_law()
    leakage()
    chance()
