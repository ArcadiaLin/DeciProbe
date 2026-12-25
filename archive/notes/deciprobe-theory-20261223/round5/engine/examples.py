"""Input-only examples. Each observer is created separately from the optimizer."""

from fractions import Fraction as F

from generate import Domain, Registry
from physical import Bill, Budget, Feedback, Query, Request

from .contract import Contract
from .graph import Model
from .guards import Board, Stock
from .plans import after, fixed, v2_queue
from .running import Receipt
from .stats import Catalog, Source


def signal(cap=3):
    """Two potential directions and one execution signal. Exactly one positive."""
    d = Domain("signal:v1", "filter", (("A",), ("B",)))
    c = Contract(
        d,
        Query(Budget(Bill(exec=cap)), 1, min_score=1, fn=0, monitor=("direction",)),
        0,
        "toy-reference",
    )
    specs = (Request("A", "S0", (0,)), Request("B", "S0", (1,)), Request("direction", "S4", (0, 1)))
    stock = Stock(Registry(d, specs, ()), frozenset(("A", "B")))
    b = Board(
        c,
        "signal-prices",
        1,
        lambda s: stock,
        lambda s, batch: tuple(1 if r.kind == "S4" else 2 for r in batch),
        hard=True,
    )
    y = ((1, 0), (0, 1), (1, 0))
    mass = ((F(3, 4), F(1, 4)), (F(1, 4), F(3, 4)), (0, 0))
    src = Source("opposed", "v1", d.identity, "query", "synthetic", "declared")

    def predict(i, f, w):
        r = f.spec[w.keys[0]]
        if r.kind == "S4":
            return Feedback(((i,) if i != 2 else (),), Bill(exec=1))
        return Feedback(((y[i][r.ids[0]],),), Bill(exec=2))

    model = Model(Catalog(src, mass), y, predict, c.protocol, b.version, True)
    templates = {}
    for label, ids in (("A", (0, 1)), ("B", (1, 0))):
        p = v2_queue(b, fixed(0, ids))
        templates[label] = p
        templates["signal-" + label] = after("direction", lambda z, p=p: p)
    return b, model, templates


def signal_backend(position, *, failed=False):
    """Head-only backend. It receives neither the planning hypotheses nor their index."""

    def observe(ticket):
        key = ticket.wave.keys[0]
        if key == "direction":
            z = Feedback((() if failed else (position,),), Bill(exec=1))
        else:
            z = Feedback(((int(key == ("A", "B")[position]),),), Bill(exec=2))
        return Receipt(ticket, z)

    return observe
