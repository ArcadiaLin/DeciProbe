"""Small synthetic fixtures. The observer is constructed after the program."""

from fractions import Fraction as F

from generate import Domain, Layout, generate
from physical import Bill, Budget, Count, Feedback, Gate, Query

from .contract import Contract
from .guards import Board, Stock
from .running import Receipt

GATE = Gate(F(1, 2), F(3, 4))
S1 = "S1.0.F.0.1"
S2 = "S2.0.F.0.1"
BAND = F(1, 4), F(3, 4)


def tiny(cover="logical", *, n=3, k=None, cap=12, width=2, query=None, good=True):
    d = Domain("demo:v1", "filter", tuple((str(i),) for i in range(n)))
    if query is None:
        clauses = () if cover is None else (Count(cover, n),)
        query = Query(Budget(Bill(exec=cap)), k, clauses)
    c = Contract(d, query, 1, "synthetic:positive-at-half")
    layouts = tuple(Layout(kind, 0, 2, (GATE,)) for kind in ("S1", "S2"))
    reg = generate(d, (0, 1), layouts, admit=lambda r: "AVAILABLE")
    valid = frozenset(r.key for r in reg.requests if r.kind == "S0" and good)
    stock = Stock(reg, valid)
    return Board(
        c,
        "unit-v1",
        width,
        lambda state: stock,
        lambda state, batch: tuple(1 + r.tier for r in batch),
        True,
    )


def unit_backend(read, *, charge=None):
    """Only access values of dispatched keys. No price or read table in the policy."""

    def observe(ticket):
        keys = ticket.wave.keys
        b = Bill(exec=sum(2 if k.startswith("S0.1.") else 1 for k in keys))
        if charge is not None:
            b = charge(ticket)
        return Receipt(ticket, Feedback(tuple(read(k) for k in keys), b))

    return observe
