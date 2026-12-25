"""T105 independent tiny adaptive games, T95 settlement and restricted pricing bounds."""

import sys
from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from functools import cache
from itertools import permutations, product
from math import lcm
from pathlib import Path
from random import Random

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import coverage_game as api
from engine import reference
from engine.contract import Contract
from engine.guards import Board, Stock
from engine.running import Receipt, Send, Stop, run
from generate import Domain, Registry
from physical import Bill, Budget, Count, Feedback, Missing, Query, Request, Wave


def _board(n, width, fee, cash, *, table=None, pools=()):
    domain = Domain("synthetic", "filter", tuple((str(i),) for i in range(n)))
    query = Query(Budget(Bill(exec=cash), pools=pools), 1, min_score=F(1, 2))
    contract = Contract(domain, query, 1, "direct")
    stock = Stock(Registry(domain, tuple(Request(str(i), "S0", (i,), 1) for i in range(n)), ()))

    def ids(batch):
        return tuple(x.ids[0] for x in batch)

    def price(state, batch):
        if table is not None:
            return tuple(table[i][len(batch) - 1] for i in ids(batch))
        return (fee(ids(batch)),) + (0,) * (len(batch) - 1)

    return Board(
        contract,
        "paid",
        width,
        lambda _: stock,
        price,
        True,
        shape=lambda batch: fee(ids(batch)) is not None,
        closed_menu=True,
    )


def _width(table, cash):
    def fee(ids):
        return sum(table[i][len(ids) - 1] for i in ids)

    return _board(len(table), len(table[0]), fee, cash, table=table), fee


def _response(row, fee, adjustment=0):
    def read(t):
        bits = tuple(row[r.ids[0]] for r in t.requests)
        reads = tuple(() if b is None else (F(b, 2),) for b in bits)
        price = fee(tuple(r.ids[0] for r in t.requests))
        return Receipt(t, Feedback(reads, Bill(exec=price + adjustment)))

    return read


def _game(n, width, cash, fee):
    # No packing recurrence. Explore labeled waves at each prefix, branching on
    # negative vs failed reads and ending immediately on a confirmed hit.
    actions = tuple(
        (ids, fee(ids))
        for k in range(1, width + 1)
        for ids in permutations(range(n), k)
        if fee(ids) is not None and fee(ids) <= cash
    )
    can = {i for ids, _ in actions for i in ids}

    def optimum(worlds, weights=None):
        @cache
        def rec(rows, left, budget):
            if not rows:
                return 0
            best = sum(weights[i] for i in rows) if weights is not None else 1
            for ids, price in actions:
                if price > budget or not left.issuperset(ids):
                    continue
                children = {}
                for i in rows:
                    z = tuple(worlds[i][j] for j in ids)
                    if 1 not in z:
                        children.setdefault(z, []).append(i)
                losses = [
                    rec(tuple(child), left.difference(ids), budget - price)
                    for child in children.values()
                ]
                loss = sum(losses) if weights is not None else max(losses, default=0)
                best = min(best, loss)
            return best

        rows = tuple(i for i, w in enumerate(worlds) if any(w[j] == 1 for j in can))
        return rec(rows, frozenset(range(n)), cash)

    worlds = tuple(product((0, 1, None), repeat=n))
    deterministic = optimum(worlds)
    # Independent Bayes lower bounds for any lottery. Search a small exact grid,
    # no LP. The grid's sufficiency is checked, not assumed in the theorem.
    single = tuple(tuple(int(i == j) for j in range(n)) for i in sorted(can))
    lower = F(0)
    if single:
        for den in range(1, 7):
            for weights in product(range(den + 1), repeat=len(single)):
                if sum(weights) == den:
                    lower = max(lower, F(optimum(single, weights), den))
    return can, worlds, deterministic, lower


def _play(d, row, fee):
    den = lcm(*(p.denominator for p, w in d.parts))
    count = 0
    for ticket in range(den):

        def draw(bound, ticket=ticket):
            assert bound == den
            return ticket

        out = d.execute(_response(row, fee), randbelow=draw)
        assert out.status == "FROZEN" and not out.overspent and not out.frame.log.owed
        assert len(out.final.returned) <= 1 and all(row[i] == 1 for i in out.final.returned)
        seen = []
        total = 0
        for r in out.records:
            ids = tuple(x.ids[0] for x in r.ticket.requests)
            assert all(row[i] != 1 for i in seen)
            seen.extend(ids)
            assert r.first.exec == fee(ids) == r.receipt.feedback.bill.exec
            total += fee(ids)
        assert len(set(seen)) == len(seen)
        assert total == out.spent.exec
        count += len(out.final.returned)
    return F(count, den)


def _tiny():
    fixtures = (
        (3, 1, 4, lambda ids: (4, 2, 2)[ids[0]]),
        (4, 2, 1, lambda ids: 1 if ids in ((1, 0), (2, 1), (2, 0)) else 3),
        (3, 1, 1, lambda ids: (0, 1, 1)[ids[0]]),
        (3, 2, 1, lambda ids: 0 if ids == (1, 0) else (1 if ids == (2,) else None)),
        (3, 2, 0, lambda ids: 1),
        (4, 2, 4, lambda ids: 3 if len(ids) == 2 else (2, 3, 2, 1)[ids[0]]),
    )
    cases = 0
    for n, width, cash, fee in fixtures:
        board = _board(n, width, fee, cash)
        can, worlds, pure, lower = _game(n, width, cash, fee)
        for randomized, target in ((True, lower), (False, pure)):
            d = api.solve(board, randomize=randomized, certified=True)
            assert d.status == "OPTIMAL" and set(d.reachable) == can
            assert d.lower == d.upper == target
            regret = F(0)
            for row in worlds:
                hits = _play(d, row, fee)
                regret = max(regret, int(any(row[i] == 1 for i in can)) - hits)
                cases += 1
            assert regret == target
        print("exact", n, "reachable", len(can), "private", lower, "pure", pure)
    print("all visible layouts and policies", cases)


def _support(dual, table, cash):
    # Independent pricing by trying every legal next labeled batch.
    y = dict(dual)

    @cache
    def best(left, b):
        value = F(0)
        for k in range(1, len(table[0]) + 1):
            for group in permutations(sorted(left), k):
                fee = sum(table[i][k - 1] for i in group)
                if fee <= b:
                    value = max(
                        value,
                        sum(y.get(i, 0) for i in group) + best(left.difference(group), b - fee),
                    )
        return value

    return best(frozenset(range(len(table))), cash)


def _bounded():
    rng = Random(105)
    tests = exact = improved = 0
    for _ in range(80):
        n = rng.randrange(2, 6)
        width = rng.randrange(1, min(3, n) + 1)
        table = tuple(tuple(rng.randrange(1, 11) for _ in range(width)) for _ in range(n))
        cash = rng.randrange(1, 16)
        board, fee = _width(table, cash)
        tariff = reference.prices(board, certified=True)
        assert tariff == reference.Tariff(table, True)
        for randomize in (True, False):
            kwargs = {"randomize": randomize, "certified": True}
            raw = api.solve(board, **kwargs)
            total = api.solve(board, tariff=tariff, **kwargs)
            assert raw.upper == total.upper and raw.reachable == total.reachable
            for checks in (0, 2, 8):
                d = api.solve(board, checks=checks, tariff=tariff, **kwargs)
                assert d.reachable == total.reachable
                assert d.lower <= total.upper <= d.upper
                marginal = Counter()
                for p, w in d.parts:
                    assert len(w.ids) == sum(len(b.ids) for b in w.batches)
                    assert sum(fee(b.ids) for b in w.batches) == w.fee <= cash
                    for i in w.ids:
                        marginal[i] += p
                assert d.upper == 1 - min((marginal[i] for i in d.reachable), default=1)
                if d.dual:
                    assert sum(x for _, x in d.dual) == 1 and min(x for _, x in d.dual) >= 0
                    assert d.lower <= 1 - _support(d.dual, table, cash)
                if checks == 0:
                    start = d.upper
                if checks == 8:
                    improved += int(d.upper < start)
                exact += int(d.lower == d.upper)
                tests += 1
    print("restricted", tests, "closed", exact, "improved", improved)


def _counterexamples():
    board, fee = _width(((1,), (1,)), 2)

    def fragile(frame):
        if () in frame.state.paid.values() or frame.admission() or not frame.ready:
            return Stop()
        return Send(Wave((frame.ready[0],)), "NEXT")

    negative = run(board, fragile, _response((0, 0), fee))
    failed = run(board, fragile, _response((None, 1), fee))
    plan = api.solve(board, randomize=True, certified=True)
    assert len(negative.records) == 2 and not failed.final.returned
    assert plan.upper == 0 and plan.execute(_response((None, 1), fee)).final.returned == (1,)
    print(
        "adaptive stop after failure",
        len(negative.records),
        "negative-path attempts, regret 1 vs 0",
    )

    table = ((2,), (2,), (1,), (1,), (1,))
    board, _ = _width(table, 3)
    args = {"randomize": True, "certified": True, "tariff": reference.Tariff(table, True)}
    start = api.solve(board, checks=0, **args)
    end = api.solve(board, checks=10, **args)
    assert start.upper == F(2, 3)
    assert end.lower == end.upper == F(4, 7)
    print("heterogeneous", start.lower, start.upper, "to", end.lower, end.upper)


def _rejects():
    board, fee = _width(((1,), (1,), (1,)), 2)
    d = api.solve(board, randomize=True, certified=True)
    for delta in (-1, 1):
        r = d.execute(_response((0, None, 1), fee, delta), randbelow=lambda n: 0)
        assert r.status == "SUPPORT_FAILURE" and r.final is None and len(r.records) == 1
        assert r.spent == Bill(exec=1 + delta)
    c = board.contract
    covered = replace(
        board, contract=replace(c, query=replace(c.query, coverage=(Count("direct", 1),)))
    )
    cases = (
        lambda: d.execute(_response((0, None, 1), fee)),
        lambda: api.solve(board, randomize=True),
        lambda: api.solve(board, randomize=True, certified=True, checks=2),
        lambda: api.solve(covered, randomize=True, certified=True),
        lambda: api.solve(
            board, randomize=True, certified=True, tariff=reference.Tariff(((2,),) * 3, True)
        ),
    )
    for call in cases:
        try:
            call()
        except Missing:
            continue
        raise AssertionError("missing refusal")
    pooled = _board(3, 1, lambda ids: 1, 9, pools=((("exec", "part"), 1),))
    assert api.solve(pooled, randomize=True, certified=True).upper == F(2, 3)
    print("fail closed", len(cases) + 2, "pooled cap ok")


def _large():
    table = ((2, 4), (2, 4), (1, 4)) * 1000
    board, fee = _width(table, 5)
    tariff = reference.prices(board, certified=True)
    d = api.solve(board, randomize=True, certified=True, tariff=tariff, checks=0)
    assert d.lower == d.upper == F(999, 1000)
    out = d.execute(_response((None,) * len(table), fee), randbelow=lambda n: n - 1)
    assert out.status == "FROZEN" and out.final.returned == ()
    print(
        "large",
        len(d.reachable),
        "windows",
        len(d.parts),
        "regret",
        d.upper,
        "failed paid",
        out.spent.exec,
    )


if __name__ == "__main__":
    _tiny()
    _bounded()
    _counterexamples()
    _rejects()
    _large()
