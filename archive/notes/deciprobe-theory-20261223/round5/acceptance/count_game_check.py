"""Independent strategy trees, exact coin averages and adversarial limits for T111."""

import json
import sys
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import lcm
from random import Random
from time import process_time

from engine import count_game as game
from engine import scenarios
from engine.contract import Denied
from engine.dialogue import run
from engine.explain import describe
from engine.reference import Tariff
from engine.running import Receipt
from engine.workflow import Work, optimize
from physical import Bill, Feedback, Missing

from .tiny_game import truth
from .wide_check import build

PAIRED = ((3, 2),) * 3 + ((5, 5),)
DISJOINT = ((1, 1),) * 5 + ((6, 3),) * 2


def verify(tariff, budget, k):
    costs = Tariff(tariff, True)
    opt = truth(tariff, budget, k)
    for (mixed, feedback), z in zip(((False, True), (True, False), (True, True)), opt, strict=True):
        d = game.solve(costs, budget, k, randomize=mixed, feedback=feedback)
        assert d.lower == z == d.upper, (tariff, budget, k, mixed, feedback, z, d)
        t = build(tariff, budget, k, mixed)
        t = replace(t, target=replace(t.target, feedback=feedback))
        for limit in (None, 0):
            p = optimize(t, work=Work(limit))
            assert p.ready and p.lower <= 3 * z <= p.upper
            if limit is None:
                assert p.lower == p.upper
    return opt


def reference():
    rng = Random(111)
    for _ in range(500):
        n = rng.randint(2, 4)
        w = rng.randint(1, n)
        tariff = tuple(tuple(rng.randint(1, 5) for _ in range(w)) for i in range(n))
        verify(tariff, rng.randint(0, 12), rng.choice((2, 3, None, 0)))
    print("500 tables, 1500 exact games, 3000 integrated full and zero-state comparisons")
    for table, budget in (
        (PAIRED, 8),
        (((3, 4), (3, 1), (5, 3), (4, 5)), 7),
        (((2, 4), (6, 5), (2, 5), (3, 1)), 6),
    ):
        before = verify(tuple((row[0],) for row in table), budget, 2)
        after = verify(table, budget, 2)
        assert after[2] < after[1]
        print("width one", *before, "width two", *after)


def deployment():
    trajectories = steps = 0
    for feedback in (False, True):
        task = build(PAIRED, 8, 2)
        task = replace(task, target=replace(task.target, feedback=feedback))
        d = optimize(task, work=Work(None))
        choice = d.result.result
        assert isinstance(choice, game.Decision) and choice.fee <= 8
        den = lcm(*(w.denominator for w, p in choice.parts))
        # One mixture coin, then all permutations of three cheap IDs.
        tapes = tuple(product(range(den), range(3), range(2)))
        worst = F()
        for layout in product((None, 0, 1), repeat=4):

            def recv(t, layout=layout):
                ids = tuple(r.ids[0] for r in t.requests)
                bits = tuple(() if layout[i] is None else (layout[i],) for i in ids)
                due = sum(PAIRED[i][len(ids) - 1] for i in ids)
                return Receipt(t, Feedback(bits, Bill(exec=due)))

            total = 0
            for tape in tapes:
                rng = iter(zip((den, 3, 2), tape, strict=True))

                def draw(bound, rng=rng):
                    n, coin = next(rng)
                    assert n == bound
                    return coin

                x = d.execute(recv, randbelow=draw)
                assert x.status == "FROZEN" and not x.overspent and not tuple(rng)
                ids = tuple(r.ids[0] for row in x.records for r in row.ticket.requests)
                assert len(ids) == len(set(ids))
                assert set(x.final.returned) <= set(ids)
                assert all(layout[i] == 1 for i in x.final.returned)
                assert len(x.final.returned) == min(2, sum(layout[i] == 1 for i in ids))
                balance = x.spent.exec
                for row in x.records:
                    assert balance <= row.reserve[1] <= 8 - x.spent.exec + balance
                    balance -= row.first.exec
                    steps += 1
                assert balance == 0
                total += len(x.final.returned)
                trajectories += 1
            # All pairs are physically affordable, including a mixed pair.
            target = min(2, sum(x == 1 for x in layout))
            worst = max(worst, target - F(total, len(tapes)))
        assert worst == d.lower / 3 == d.upper / 3
        for bad in (None, lambda n: n, lambda n: False):
            try:
                d.execute(lambda t: 1 / 0, randbelow=bad)
            except (Missing, Denied):
                pass
            else:
                raise AssertionError("undeclared coin reached backend")
    print("all fixed failures and mixture coins", trajectories, "paths", steps, "paid waves")


def cuts():
    task = build(DISJOINT, 5, 2)
    exact = F(13, 14)
    early = optimize(task, work=Work(0))

    def neg(t):
        ids = tuple(r.ids[0] for r in t.requests)
        charge = sum(DISJOINT[i][len(ids) - 1] for i in ids)
        return Receipt(t, Feedback(((0,),) * len(ids), Bill(exec=charge)))

    run0 = early.execute(neg)
    assert run0.status == "FROZEN" and run0.spent.exec == 5 and len(run0.final.known) == 5
    assert early.lower == 3 * F(6, 11) and early.upper == 3
    print("sparse cover", early.lower / 3, early.upper / 3, "attempts", len(run0.final.known))
    trials = 0
    for key in ("states", "offers", "profiles", "calls"):
        l, u = F(0), F(6)
        for n in (0, 1, 2, 3, 17, 18, 19, 32, 45, 46, 51, 80, 81, 120, None):
            d = optimize(task, work=Work(**{"states": None, key: n}))
            assert d.ready and l <= d.lower <= exact * 3 <= d.upper <= u
            l, u = d.lower, d.upper
            trials += 1
            path = d.execute(neg, randbelow=lambda n: 0)
            assert path.status == "FROZEN" and path.spent.exec <= 5
        assert l == u
    print("monotone truncation checks", trials)
    result = game.solve(Tariff(DISJOINT, True), 5, 2, randomize=True)
    print(
        "paired padding",
        result.lower,
        result.upper,
        result.grid,
        result.states,
        result.edges,
        result.calls,
    )
    assert {r: p for p, r in result.dual} == {(0, 1): F(2, 7), (1, 1): F(5, 7)}
    large = Tariff(((1, 1),) * 96 + ((6, 3),) * 32, True)
    tic = process_time()
    result = game.solve(large, 5, 2, randomize=True)
    elapsed = process_time() - tic
    print("128 items", result.upper, result.layouts, result.states, result.edges, result.calls)
    if "--time" in sys.argv:
        print("price classes CPU", round(elapsed, 3), file=sys.stderr)


def explain():
    e = scenarios.wide(conditional=True)
    d = optimize(e.task, work=Work(None))
    assert describe(d)["search"]["mode"] == "count-feedback"
    for i in (0, 2):
        o = e.play(d, i, randbelow=Random(0).randrange)
        assert tuple(row.first.exec for row in o.records) == (3, 4 + int(i == 2))
        assert o.records[0].ticket.requests[0].ids == (2,)
        sent = []

        def recv(sent=sent, i=i):
            ticket = json.loads(sent[-1])["dispatch"]
            row = e.rows[i]
            return json.dumps(
                {
                    "ticket": ticket,
                    "reads": [list(row.reads[k]) for k in ticket["keys"]],
                    "bill": ticket["bill"],
                }
            )

        again = run(d, recv, sent.append, draw=Random(0).randrange)
        assert again.final == o.final and again.spent == o.spent
    print("seed 0, receipt change switches from pair (0,1) to singleton (3)")


if __name__ == "__main__":
    reference()
    deployment()
    cuts()
    explain()
