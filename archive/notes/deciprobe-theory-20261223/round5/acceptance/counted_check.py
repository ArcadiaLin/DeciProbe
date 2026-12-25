"""Agreement of T98, T98.5, T99.2 on intersecting classes. No backend or saved data."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, product
from math import comb

from engine.contract import Contract, Denied
from engine.guards import Board, Stock
from engine.running import Receipt as Signed
from engine.scaling import Batch, Probe, Receipt
from engine.stats import Source
from engine.workflow import Beta, Blocks, Demand, Task, Universal, Work, optimize
from generate import Domain, Registry
from physical import Bill, Budget, Count, Feedback, Query, Request

PRICE = ((6, 2, 3), (4, 1, 6), (3, 8, 8), (5, 5, 4))
N = len(PRICE)
SCOPE = "four-labeled-singletons"
PROTOCOL = "synthetic-binary"
EXACT = Work(None)
PRIOR = Source("urn", "1", SCOPE, "query", "artificial", "declared")


def table():
    # Tabulate the cost of every attainable subset in a forward search.
    item = range(N)
    waves = {}
    for width in range(1, len(PRICE[0]) + 1):
        for subset in combinations(item, width):
            waves[frozenset(subset)] = sum(PRICE[i][width - 1] for i in subset)
    cost = {frozenset(): 0}
    for size in item:
        for subset, price in tuple(cost.items()):
            if len(subset) != size:
                continue
            for batch, fee in waves.items():
                if batch.isdisjoint(subset):
                    used = subset | batch
                    cost[used] = min(cost.get(used, price + fee), price + fee)
    menu = tuple(Batch(tuple(int(i in s) for i in item), c) for s, c in waves.items())
    return cost, menu


def blocks(cap, k, menu):
    b = Budget(
        Bill(part=8, exec=21, tune=18),
        pools=((("exec", "part"), 17), (("part", "exec", "tune"), cap)),
    )
    return Blocks(
        SCOPE,
        PROTOCOL,
        Query(b, k=k, fn=0, min_score=1),
        Demand(("utility",), "common", False),
        (1,) * N,
        menu,
        (Probe(2, 1),),
        True,
        symmetry="constructed exchangeability after all paid histories",
    )


def weighted(task, sign):
    law = Beta(PRIOR, (sign,) * N, 2, 3)
    return replace(
        task,
        law=law,
        symmetry=None,
        target=Demand(("utility",), "weighted", True, (1,)),
    )


def capped(r, k, a, b):
    # Beta-binomial PMF by stars and bars; no solver transition.
    total = comb(a + b + r - 1, r)
    return F(
        sum(min(k, h) * comb(a + h - 1, h) * comb(b + r - h - 1, r - h) for h in range(r + 1)),
        total,
    )


def zeros(order):
    return Receipt((0,) * len(order.keys), order.fee)


def intersection(cost, menu):
    counted = laws = cuts = 0
    for cap, k in product(range(18), (0, 1, 2, None)):
        task = blocks(cap, k, menu)
        r = max(len(s) for s, p in cost.items() if p <= cap)
        answer = optimize(task, work=EXACT)
        assert answer.ready and answer.basis == "A2" and answer.status == "COMMON_OPTIMUM"
        assert answer.metric == "direct_capacity" and answer.lower == r == answer.upper
        run = answer.execute(zeros)
        assert run.status == "FROZEN" and run.returned == ()
        assert run.spent <= cap and task.query.budget.fits(Bill(exec=run.spent))
        assert sum(len(w.keys) for w, _ in run.records) == (r if k != 0 else 0)
        counted += 1
        for sign, a, b in ((1, 2, 3), (-1, 3, 2)):
            job = weighted(task, sign)
            expectation = capped(r, N if k is None else k, a, b)
            exact = optimize(job, work=EXACT)
            assert exact.ready and exact.basis == "A1" and exact.status == "OPTIMAL"
            assert exact.metric == "confirmed_hits" and exact.lower == expectation == exact.upper
            run = exact.execute(zeros)
            assert run.status == "FROZEN" and run.returned == () and run.spent <= cap
            laws += 1
            for limit in (0, 1):
                cut = optimize(job, work=Work(limit))
                assert cut.baseline <= cut.lower <= expectation <= cut.upper
                assert cut.ready and cut.execute(zeros).spent <= cap
                cuts += 1
    print("capacity", counted, "beta directions", laws, "cuts", cuts)


def physical(cap):
    domain = Domain(SCOPE, "filter", tuple((str(i),) for i in range(N)))
    keys = tuple(Request(str(i), "S0", (i,)) for i in range(N))
    group = Request("whole", "S1", tuple(range(N)))
    stock = Stock(Registry(domain, keys + (group,), ()), frozenset(r.key for r in keys))
    budget = Budget(
        Bill(part=8, exec=23, tune=18, audit=4),
        pools=(
            (("exec", "part"), 17),
            (("audit", "part", "exec"), cap + 2),
            (("exec", "tune"), 18),
        ),
        hold=2,
        earmark=(24, 18),
    )
    q = Query(
        budget,
        k=1,
        coverage=(Count("reference", 1, (2,)), Count("direct", 2)),
        min_score=F(1, 2),
    )

    def fee(state, batch):
        return tuple(1 if r.grouped else PRICE[r.ids[0]][len(batch) - 1] for r in batch)

    return Board(
        Contract(domain, q, 0, PROTOCOL), "tariff", 3, lambda s: stock, fee, True, closed_menu=True
    )


def universal(cost):
    must_pay = cost[frozenset(range(N))]
    assert must_pay == 11
    executed = released = stopped = unresolved = 0
    for cap in range(18):
        board = physical(cap)
        task = Task(board, Universal(True))
        budget = board.contract.query.budget
        assert budget.fits(Bill(exec=cap)) and not budget.fits(Bill(exec=cap + 1))
        answer = optimize(task, work=EXACT)
        assert answer.result.capacity == cap
        assert answer.ready == (cap >= must_pay)
        assert answer.status == ("OPTIMAL" if answer.ready else "PROMISE_CONFLICT")
        assert answer.lower == answer.upper == must_pay
        quick = optimize(task, work=Work(0))
        assert (quick.lower, quick.upper) == (10, 16)
        if 10 <= cap < 16:
            assert quick.status == "UNRESOLVED" and not quick.ready
            unresolved += 1
        if not answer.ready:
            continue
        for labels in product((0, 1), repeat=N):

            def read(ticket, labels=labels):
                width = len(ticket.requests)
                items = tuple(r.ids[0] for r in ticket.requests)
                price = sum(PRICE[i][width - 1] for i in items)
                return Signed(
                    ticket, Feedback(tuple((labels[i],) for i in items), Bill(exec=price))
                )

            trace = answer.execute(read)
            executed += 1
            assert trace.status == "FROZEN" and trace.spent.exec <= must_pay
            assert budget.fits(trace.spent)
            assert len(trace.final.returned) == min(1, sum(labels))
            assert all(labels[i] for i in trace.final.returned)
            assert 2 in trace.frame.coverage[2] and len(trace.frame.coverage[1]) >= 2
            paid = 0
            for step in trace.records:
                assert len(step.reserve) == len(budget.rows())
                for value, (axes, limit) in zip(step.reserve, budget.rows(), strict=True):
                    committed = (paid if "exec" in axes else 0) + (2 if "audit" in axes else 0)
                    assert value == (must_pay - paid if "exec" in axes else 0)
                    assert committed + value <= limit
                paid += step.receipt.feedback.bill.exec
                assert step.released == (paid > 6)
            assert paid == trace.spent.exec
            released += trace.records[-1].released
            stopped += bool(trace.unresolved)
    print(
        "full cost",
        must_pay,
        "unresolved cuts",
        unresolved,
        "paths",
        executed,
        "released",
        released,
        "early",
        stopped,
    )


def edge(menu):
    # Even a perfect statistical declaration cannot compensate for unreliable support.
    normal = blocks(11, 1, menu)
    law = weighted(normal, 1)
    for job in (
        replace(normal, reliable=False),
        replace(law, reliable=False),
        replace(normal, symmetry=None),
        replace(normal, law=law.law),
        replace(law, law=replace(law.law, source=replace(PRIOR, scope="other"))),
        replace(law, law=replace(law.law, source=replace(PRIOR, kind="ranking"))),
        replace(normal, query=replace(normal.query, coverage=(Count("logical", 1),))),
        replace(law, target=replace(law.target, floor=0)),
    ):
        refusal = optimize(job, work=EXACT)
        assert not refusal.ready and refusal.basis == "B2" and refusal.status == "MISSING"
        try:
            refusal.execute(zeros)
        except Denied as error:
            assert error.code == "NO_DECISION"
        else:
            raise AssertionError("unexpected dispatch")
    for value in (True, 1.0):
        try:
            optimize(replace(law, target=replace(law.target, prior=(value,))), work=EXACT)
        except (ValueError, TypeError):
            continue
        raise AssertionError("non-exact prior accepted")

    board = physical(11)
    for kind, tariff in product(("S0", "S1"), (None, (), (None,))):

        def price(state, batch, kind=kind, tariff=tariff):
            return tariff if batch[0].kind == kind else board.price(state, batch)

        bad = Task(replace(board, price=price), Universal(True))
        refusal = optimize(bad, work=EXACT)
        assert not refusal.ready and refusal.status == "MISSING" and refusal.basis == "B2"

    for candidate in (normal, law):
        for job in (replace(candidate, sizes=(0,) * N), replace(candidate, batches=())):
            plan = optimize(job, work=EXACT)
            assert plan.lower == plan.upper == 0
            assert plan.execute(None).records == ()
    print("8 invalid scopes, 2 invalid priors, 6 missing quotes, 4 empty menus")


if __name__ == "__main__":
    costs, batches = table()
    intersection(costs, batches)
    universal(costs)
    edge(batches)
