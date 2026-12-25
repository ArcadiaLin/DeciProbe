"""Six query families, a composition and control cases. All inputs are synthetic."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import product

from generate import Domain, Layout, direct
from optimizer import Demand
from physical import Bill, Budget, Count, Feedback, Gate, Query, Request, Wave, World
from review import Goal, Terms

from .calibrated_example import calibrated
from .compile_query import Capabilities, Hypotheses
from .contract import Contract, State
from .issuance import AuditReceipt, Law
from .plans import Program, after, partition, v2_queue
from .running import Receipt, Stop
from .serial_example import recall, serial
from .stats import Source
from .workflow import DirectRegret, Issuance, Library, Task, Universal


@dataclass(frozen=True)
class Example:
    task: Task
    # A separate synthetic backend fixture. Never pass this wrapper to optimize.
    rows: tuple
    title: str

    def play(self, report, index, *, randbelow=None):
        """Select a synthetic realization AFTER planning. Examples have stationary fees."""
        row = self.rows[index]
        if index < 0 or report.board != self.task.board:
            raise ValueError("wrong example")

        def observe(ticket):
            rates = report.board.price(State(), ticket.requests)
            fees = dict.fromkeys(Bill._fields, 0)
            for r, fee in zip(ticket.requests, rates, strict=True):
                fees[r.account] += fee
            return Receipt(
                ticket, Feedback(tuple(row.reads[k] for k in ticket.wave.keys), Bill(**fees))
            )

        def review(ticket):
            bit = row.truth[ticket.request.ids[0]]
            return AuditReceipt(ticket, bit, ticket.reserve)

        options = (
            {} if randbelow is None or report.method == "reference" else {"randbelow": randbelow}
        )
        if type(self.task.target) is Issuance:
            options["review"] = review
        return report.execute(observe, **options)


def _weighted(*keys, **terms):
    return Demand(keys, "weighted", False, (1,), **terms)


def _example(title, domain, q, ref, device, rows, target, library=None):
    c = Contract(domain, q, ref, "synthetic/half-positive")
    b = device.bind(c)
    source = Source("illustration", "v1", domain.identity, "query", "synthetic", "declared")
    m = Hypotheses(source, tuple(rows), c.protocol, b.version, True, True)
    return Example(Task(b, target, m, library or Library()), m.rows, title)


def _domain(key, n):
    return Domain(key, "filter", tuple((str(i),) for i in range(n)))


def _device(tiers, fee, *, admit=lambda r: "AVAILABLE", **kwargs):
    return Capabilities(
        "synthetic/v1",
        tiers,
        1,
        admit,
        lambda s, batch: tuple(fee(r) for r in batch),
        True,
        **kwargs,
    )


def sparse(cover="logical", *, cap=3, miss=False):
    """Same exact instance for logical vs individual coverage."""
    d = Domain("sparse/v1", "join", (("left", "A"), ("left", "B")))
    keys = ("S1.0.L.0.1", "S2.0.L.0.1")
    q = Query(Budget(Bill(exec=cap)), coverage=(Count(cover, 2),), min_score=1, monitor=keys)
    layouts = tuple(Layout(k, 0, 2, (Gate(),), "L", fresh=True) for k in ("S1", "S2"))
    dev = _device((0,), lambda r: 1, layouts=layouts)
    rows = []
    for y, w in zip(product((0, 1), repeat=2), (16, 2, 1, 1), strict=True):
        reads = {direct(i, 0): (v,) for i, v in enumerate(y)}
        j = 0 if not any(y) or (miss and y == (0, 1)) else 3 if all(y) else 1 + y.index(1)
        reads.update({keys[0]: (int(any(y)),), keys[1]: tuple(int(i == j) for i in range(4))})
        rows.append(World((F(w, 20),), y, reads))
    return _example(
        "逻辑全覆盖" if cover == "logical" else "逐项全覆盖",
        d,
        q,
        0,
        dev,
        rows,
        _weighted("cost", "utility", epsilon=0),
    )


def vertical():
    """An ambiguous low score must be followed up, a zero need not be."""
    d = _domain("grades/v1", 2)
    q = Query(Budget(Bill(exec=8)), coverage=(Count("direct", 2),))
    rows = []
    mass = (F(1, 2), F(1, 4), F(1, 4))
    for bits in product(range(3), repeat=2):
        y = tuple(int(v == 2) for v in bits)
        reads = {direct(i, 0): (F(int(v > 0), 2),) for i, v in enumerate(bits)}
        reads.update((direct(i, 1), (v,)) for i, v in enumerate(y))
        rows.append(World((mass[bits[0]] * mass[bits[1]],), y, reads))
    dev = _device((0, 1), lambda r: 1 + 2 * r.tier)
    library = Library(bands=((0, 1, (F(1, 4), F(3, 4))),))
    return _example("逐项选择性升级", d, q, 1, dev, rows, _weighted("cost", epsilon=0), library)


def direction(cap=3):
    """A paid partition feature competes with ordinary scan in a shared pool."""
    d = _domain("direction/v1", 2)
    b = Budget(Bill(part=1, exec=3), ((("part", "exec"), cap),), minimize=("part", "exec"))
    q = Query(b, 1, (Count("logical", 1),), min_score=1, fn=0, monitor=("view",))
    view = Request("view", "view", (0, 1))
    dev = _device((0,), lambda r: 1 if r.kind == "view" else 2, extra=(view,))
    rows = []
    for j in (0, 1):
        y = (1 - j, j)
        reads = {direct(i, 0): (v,) for i, v in enumerate(y)}
        rows.append(World((F(1, 2),), y, {**reads, "view": (j,)}))
    e = _example("紧预算分区", d, q, 0, dev, rows, _weighted("utility", "cost"))
    b = e.task.board

    def scan(first):
        queues = (("a", (first,), 0, 1), ("b", (1 - first,), 0, 1))
        return v2_queue(b, partition(b.contract, queues))

    progs = (
        ("public-partition", scan(0)),
        ("view-then-pin", after("view", lambda raw: scan(int(raw[0])))),
    )
    library = Library(orders=(("lexical", (1, 0)),), programs=progs)
    return replace(e, task=replace(e.task, library=library))


def precision(cap=2, *, floor=F(1, 2)):
    d = _domain("precision/v1", 2)
    q = Query(Budget(Bill(exec=cap)), 1, (Count("direct", 1),), min_tier=1, min_score=1, fp=5, fn=0)
    dev = _device((0, 1), lambda r: 1 + r.tier)
    rows = []
    for y in ((0, 1), (1, 0)):
        reads = {direct(i, 0): (F(1, 2),) for i in range(2)}
        reads.update((direct(i, 1), (v,)) for i, v in enumerate(y))
        rows.append(World((F(1, 2),), y, reads))
    return _example("预算和质量", d, q, 1, dev, rows, _weighted("utility", floor=floor))


def quota():
    """The first qualified hit may be displaced by a stronger one in another bucket."""
    d = _domain("quota/v1", 2)
    q = Query(Budget(Bill(exec=2)), 1, min_score=F(85, 100), fp=5, fn=0)
    dev = _device((0,), lambda r: 1)
    rows = []
    for a in (F(9, 10), F(99, 100)):
        b = F(95, 100)
        for y in product((0, 1), repeat=2):
            w = (a if y[0] else 1 - a) * (b if y[1] else 1 - b) / 2
            reads = {direct(0, 0): (a,), direct(1, 0): (b,)}
            rows.append(World((w,), y, reads))
    return _example(
        "名额替换",
        d,
        q,
        1,
        dev,
        rows,
        _weighted("utility", "cost"),
        Library(orders=(("lexical", (1, 0)),)),
    )


def cold(mode="extra", *, risk="common", randomize=False):
    """Pairing the two readings of 0 reveals direction. Only 1 and 2 can qualify."""
    if mode not in ("none", "shared", "extra", "reuse"):
        raise ValueError("unknown anchor funding")
    reuse = mode == "reuse"
    d = _domain("cold/v1", 3)
    tune = int(mode in ("shared", "extra"))
    b = Budget(
        Bill(exec=4 if reuse else 3, tune=tune),
        minimize=("exec", "tune"),
        earmark=(3, 1) if mode == "shared" else None,
    )
    clauses = (Count("reference", 1, (0,)),) if reuse else ()
    q = Query(b, 1, clauses, min_tier=1, min_score=1, fp=5, fn=0, monitor=(direct(0, 1),))

    def admit(r):
        return "AVAILABLE" if r.tier == 1 or r.ids == (0,) else "INELIGIBLE"

    dev = _device(
        (0, 1),
        lambda r: 1 if r.ids == (0,) else 2,
        admit=admit,
        anchors=() if reuse else ((0, 1, 0),),
    )
    rows = []
    for i, j in product((0, 1), repeat=2):
        y = (j, 1 - i, i)
        reads = {
            direct(0, 0): (F(3 * (j ^ i), 4),),
            direct(0, 1): (F(3 * j, 4),),
            direct(1, 1): (1 - i,),
            direct(2, 1): (i,),
        }
        rows.append(World((F(3 - 2 * i, 8), F(1 + 2 * i, 8)), y, reads))
    target = Demand(("utility", "cost"), risk, randomize)

    def scan(i):
        key = direct(i, 1)
        prefix = (direct(0, 1),) if reuse else ()

        def step(f):
            for k in (*prefix, key):
                if k not in f.state.paid:
                    return Wave((k,))
            return Stop()

        return Program("scan", step)

    fixed = tuple(("direction/" + str(i), scan(i)) for i in (1, 2))
    paired = after(
        direct(0, 0), lambda low: after(direct(0, 1), lambda ref: scan(1 + int(low != ref)))
    )
    library = Library(programs=fixed + (("paired", paired),))
    return _example("冷启动 " + mode, d, q, 1, dev, rows, target, library)


def combined():
    d = _domain("combined/v1", 2)
    b = Budget(Bill(exec=4, audit=1), ((("exec", "audit"), 5),), minimize=("exec", "audit"), hold=1)
    q = Query(b, 1, (Count("direct", 2), Count("reference", 1, (0,))), min_score=1)
    dev = _device((0, 1), lambda r: 1 + 2 * r.tier)
    rows = []
    for i in (0, 1):
        reads = {direct(0, t): (0,) for t in (0, 1)}
        reads.update({direct(1, 0): (1,), direct(1, 1): (i,)})
        rows.append(World((F(1 + 3 * i, 5),), (0, i), reads))
    e = _example("局部参考和冻结抽审", d, q, 1, dev, rows, None)
    task = e.task.bind()
    terms = Terms((1,), (1, 1), 0, 0, True)
    goal = Goal((1,), (F(3, 5),), (F(4, 5),), (), False)
    law = Law(
        task.model.catalog,
        task.board.contract.protocol,
        task.board.version,
        terms.ids,
        ((0,), (1,)),
    )
    return replace(e, task=replace(task, target=Issuance(terms, goal, law, "issued")))


def exact_reference():
    d = _domain("unknown/v1", 3)
    q = Query(Budget(Bill(exec=3)), 1)
    dev = _device((0,), lambda r: 1, guaranteed=frozenset(direct(i, 0) for i in range(3)))
    b = dev.bind(Contract(d, q, 0, "binary"))
    rows = tuple(
        World((), y, {direct(i, 0): (x,) for i, x in enumerate(y)})
        for y in product((0, 1), repeat=3)
    )
    return Example(Task(b, Universal(True)), rows, "任意布局保真")


def unweighted(k=2, *, randomize=True, feedback=True):
    """The observer has raw bits, but no table or prior enters the plan."""
    fees, cap = ((4, 2, 2), 4) if k == 1 else ((1, 1, 1, 2), 3)
    d = _domain("unweighted/" + str(k), len(fees))
    b = Budget(Bill(exec=cap))
    q = Query(b, k, min_score=F(1, 2), fn=0)
    dev = _device((0,), lambda r: fees[r.ids[0]])
    board = dev.bind(Contract(d, q, 0, "binary/v1"))
    rows = tuple(
        World((), y, {direct(i, 0): (v,) for i, v in enumerate(y)})
        for y in product((0, 1), repeat=len(fees))
    )
    return Example(
        Task(board, DirectRegret(randomize, True, True, feedback)), rows, "异价无先验 K=" + str(k)
    )


def wide(*, conditional=False):
    """Four identities and an explicit discount for paired requests."""
    tariff = ((3, 2),) * 3 + ((5, 5),) if conditional else ((3, 1), (4, 2), (3, 1), (4, 2))
    e = unweighted()
    contract = e.task.board.contract
    q = replace(contract.query, budget=Budget(Bill(exec=8 if conditional else 4)))
    c = replace(contract, domain=_domain("paired/v1" if conditional else "wide/v1", 4), query=q)
    dev = Capabilities(
        "synthetic/wide-v1",
        (0,),
        2,
        lambda r: "AVAILABLE",
        lambda s, batch: tuple(tariff[r.ids[0]][len(batch) - 1] for r in batch),
        True,
    )
    title = "依回执改批宽 K=2" if conditional else "异价同波折扣 K=2"
    return Example(Task(dev.bind(c), e.task.target), e.rows, title)


def batch_sample():
    """Four reference keys, neutral S4, two slots. No modeled row feeds the optimizer."""
    from .wire import mixed_sample

    d = mixed_sample()
    d["domain"].update(identity="conditional-batch/v1", items=[[str(i)] for i in range(4)])
    d["query"].update(k=2)
    d["device"]["rates"] = {"S0.0": [1, 4], "S0.0.3": [3, 1], "panel": [1, 1]}
    d["target"]["feedback"] = True
    return d


def batch():
    from .wire import parse

    task, _ = parse(batch_sample())
    rows = []
    for y in product((0, 1), repeat=4):
        reads = {direct(i, 0): (v,) for i, v in enumerate(y)}
        rows.append(World((), y, {**reads, "panel": (0,)}))
    return Example(task, tuple(rows), "按命中决定是否混批 K=2")


CASES = {
    "batch": batch,
    "calibrated": calibrated,
    "conditional": lambda: calibrated(feedback=True),
    "wide": wide,
    "paired": lambda: wide(conditional=True),
    "serial": serial,
    "recall": recall,
    "single": lambda: unweighted(1),
    "adaptive": unweighted,
    "sparse": sparse,
    "direct": lambda: sparse("direct"),
    "upgrade": vertical,
    "partition": direction,
    "quality": precision,
    "quota": quota,
    "tune": cold,
    "drift": lambda: cold("none"),
    "worst": lambda: cold("none", risk="worst", randomize=True),
    "audit": combined,
    "reference": exact_reference,
}
