"""T123. Compare the optimizer to full feedback trees and to all physical draw tapes."""

import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random

from engine.explain import describe, plain
from engine.guards import WidthFees
from engine.running import Receipt
from engine.scenarios import batch, batch_sample
from engine.wire import parse
from engine.workflow import Work, optimize
from physical import Bill, Feedback

from .menu_check import exhaust, job, plan
from .menu_oracle import pure, windows
from .mixed_tree import value

ROWS = ((1, 4),) * 3 + ((3, 1),)
AUX = ((1, 1),)


def external():
    raw = subprocess.check_output([sys.executable, "-B", "-E", "-m", "engine", "sample", "--batch"])
    assert json.loads(raw) == batch_sample()
    d = batch_sample()
    e = batch()
    r = plan(d)
    for index, expected in ((0, (1, 1, 1)), (4, (1, 2))):
        run = e.play(optimize(e.task, work=Work(None)), index, randbelow=Random(1).randrange)
        assert tuple(len(rec.ticket.requests) for rec in run.records) == expected
        assert run.records[0].ticket.wave.keys == ("S0.0.1",)
        if index:
            assert run.records[-1].ticket.wave.keys == ("S0.0.3", "panel")
        assert run.status == "FROZEN" and run.spent == Bill(exec=3)
    s = describe(r, details=True)["search"]["mixed_game"]
    assert s["initial_interval"] == (F(1, 4), F(3, 2))
    assert s["selected"] and s["nonleaking_game"] == (F(3, 4),) * 2
    assert s["grid"] == 16 and len(s["price_classes"]) == 3
    print("seed 1 widths 1/1/1 vs 1/2, grid", s["grid"], "states", s["states"], "calls", s["calls"])


def trees():
    rng = Random(123)
    cases = searched = cuts = 0
    for i in range(200):
        n, w, a = rng.randint(2, 4), rng.randint(2, 3), rng.randint(1, 2)
        b = rng.randint(1, 9)
        refs = tuple(tuple(rng.randint(1, 6) for _ in range(w)) for _ in range(n))
        extra = tuple(tuple(rng.randint(0, 2) for _ in range(w)) for _ in range(a))
        # Every third offer set lacks a price at the largest mixed width. In
        # the independent tree make just those appearances too costly.
        missing = i % 3 == 0
        full_extra = tuple(row[:-1] + (b + 1,) for row in extra) if missing else extra
        k = (2, None, 3, 1)[i % 4]
        for feedback in (False, True):
            expected = value(refs, full_extra, b, k, feedback=feedback)
            d = job(refs, extra, b, k, True)
            if missing:
                for j in range(a):
                    d["device"]["rates"][f"aux.{j}"].pop()
            d["target"]["feedback"] = feedback
            r = plan(d)
            assert r.lower == r.upper == expected, (i, expected, r, d)
            cases += 1
            if r.result.refinement:
                searched += 1
                json.dumps(plain(describe(r, details=True)))
            if i % 11 == 0:
                d["work"].update(states=20, offers=50, profiles=10, calls=2)
                cut = plan(d)
                assert cut.lower <= expected <= cut.upper
                cuts += 1
    print(
        "seed 123", cases, "private games vs identity trees, mixed search", searched, "cuts", cuts
    )


def paths():
    executions = 0
    for feedback in (False, True):
        d = job(ROWS, AUX, 3, 2, True)
        d["target"]["feedback"] = feedback
        r = plan(d)
        optimum = F(3, 4) if feedback else F(4, 5)
        assert r.lower == r.upper == optimum and r.result.use_counts
        assert r.can_stream == (not feedback)
        executions += exhaust(r, d, windows(ROWS, AUX, 3), failures=True)

        def bad(t):
            return Receipt(t, Feedback(((1,),), Bill(exec=2)))

        out = r.execute(bad, randbelow=lambda _: 0)
        assert out.status == "SUPPORT_FAILURE" and out.spent == Bill(exec=2)
        assert out.final is None and not out.frame.state.paid

        d["target"]["binary_family"] = False
        assert (plan(d).lower, plan(d).upper) == (0, optimum)
        d["target"]["binary_family"] = True
        for field in ("states", "calls", "offers", "profiles"):
            low, high = 0, 2
            for cap in (0, 1, 3, 5, 16, 32, 64, 1024):
                d["work"] = {"states": None, field: cap}
                answer = plan(d)
                assert low <= answer.lower <= optimum <= answer.upper <= high
                low, high = answer.lower, answer.upper
            assert low == high
    print("failures and private tapes", executions, "four independent cutoffs x 16, bad bills 2")


def tiers():
    # Unqualified low-tier positives cannot fill even one slot. At a tier-local
    # price they do not change reference charges; with a whole-wave price they do.
    d = job(ROWS, (), 3, 2, True)
    d["reference"]["tier"] = 1
    d["query"]["min_tier"] = 1
    rates = {k.replace(".0.", ".1."): v for k, v in d["device"]["rates"].items()}
    rates.update({"S0.0": [4, 4], "S0.0.0": [1, 1]})
    d["device"].update(tiers=[0, 1], rates=rates)
    t, work = parse(d)
    r = optimize(t, work=work)
    assert r.upper == r.lower == F(3, 4) and r.result.use_counts
    separate = replace(t.board, price=WidthFees(t.board.price.rate, by_tier=True))
    s = optimize(replace(t, board=separate), work=work)
    assert s.upper == s.lower == F(2, 3) and s.result.screen.method == "PROJECTION"

    def observe(ticket):
        fees = [1] * len(ticket.requests)
        reads = tuple((int(req.tier == 0),) for req in ticket.requests)
        return Receipt(ticket, Feedback(reads, Bill(exec=sum(fees))))

    out = r.execute(observe, randbelow=lambda n: n - 1)
    assert out.status == "FROZEN" and not out.final.returned
    assert any(req.tier == 0 for rec in out.records for req in rec.ticket.requests)
    assert out.spent == Bill(exec=3)
    # The same price must never merge an auxiliary with a reference.
    for aux, coins in product((((3, 1),), ((1, 4), (3, 1))), (False, True)):
        d = job(ROWS, aux, 3, 2, coins)
        expected = (
            value(ROWS, aux, 3, 2, feedback=True) if coins else pure(windows(ROWS, aux, 3), 2)
        )
        r = plan(d)
        assert r.upper == r.lower == expected
    print("nonqualifying low tier, tier-local 2/3 vs whole-wave 3/4, equal-price role checks 4")


if __name__ == "__main__":
    external()
    trees()
    paths()
    tiers()
