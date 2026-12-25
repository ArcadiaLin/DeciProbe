"""T95/T97/T109. Adversarial checks on visible branches, receipts and frozen quality."""

import json
from fractions import Fraction as F
from itertools import product
from random import Random

from certification import Frozen
from engine import scenarios
from engine.explain import describe, plain, quality, trace
from engine.running import Receipt
from engine.serial_example import serial_sample
from engine.wire import parse, sample
from engine.workflow import Work, optimize
from physical import Bill, Budget, Feedback, Query


def intervals():
    n = 4
    total = 0
    for flags in product((0, 1), repeat=n):
        ids = tuple(i for i, yes in enumerate(flags) if yes)
        for k in (0, 1, 2, 3, None):
            if k is not None and k < len(ids):
                continue
            for tp, fp, fn in ((1, 0, 0), (F(3, 2), 5, 2)):
                q = Query(Budget(Bill()), k, tp=tp, fp=fp, fn=fn)
                for row in product((-1, 0, 1), repeat=n):
                    known = tuple((i, v) for i, v in enumerate(row) if v >= 0)
                    blocked = tuple(i for i, v in enumerate(row) if v < 0 and i % 2)
                    f = Frozen(n, ids, k, known, blocked, tp + fn, fp)
                    info = quality(f, q)
                    scores, loss = [], []
                    for binary in product((0, 1), repeat=n):
                        if any(binary[i] != v for i, v in known):
                            continue
                        u = q.utility(binary, ids)
                        optimum = q.tp * min(n if k is None else k, sum(binary))
                        scores.append(u)
                        loss.append(optimum - u)
                    assert info["known_reference_count"] + info["unknown_reference_count"] == n
                    assert info["utility_interval"] == (min(scores), max(scores))
                    assert info["reference_regret_interval"] == (min(loss), max(loss))
                    total += 1
    print("frozen completions", total, "sharp utility and reference loss intervals")


def missing():
    def solve(doc):
        t, w = parse(doc)
        return optimize(t, work=w)

    q = sample()
    q["query"]["coverage"] = [{"kind": "direct", "need": 2}]
    q["query"]["budget"]["caps"]["exec"] = 4
    q["query"]["budget"]["pools"][0][1] = 4
    key = "S0.0.0"
    for flag, label in (
        ("AVAILABLE", "OPTIMAL"),
        ("UNOBSERVED", "MISSING"),
        ("TOO_LONG", "HARD_INFEASIBLE"),
        ("INELIGIBLE", "HARD_INFEASIBLE"),
    ):
        q["device"]["availability"]["keys"] = {key: flag}
        d = solve(q)
        assert d.status == label
        if flag == "UNOBSERVED":
            assert d.scope == ("declared", "PREFIXES", (key,))
            assert describe(d)["search"]["missing_replay"] == (key,)
            assert d.upper == 1 and not d.ready and d.basis == "B2"
    q["device"]["availability"]["keys"] = {key: "UNOBSERVED"}
    q["target"] = {"risk": "regret", "randomize": False}
    assert solve(q).status == "MISSING"
    q = sample()
    q["device"]["availability"]["keys"] = {"view": "UNOBSERVED"}
    d = solve(q)
    assert d.status == "FEASIBLE" and d.ready and (d.lower, d.upper) == (F(1, 2), 1)
    q["restrict"] = {"disabled_keys": ["view"]}
    d = solve(q)
    assert d.status == "OPTIMAL" and d.scope[1:] == ("FULL", ())
    s = serial_sample()
    s["sections"][0]["device"]["availability"]["keys"] = {"S1.1.L.0.1": "UNOBSERVED"}
    d = solve(s)
    assert d.status == "FEASIBLE" and d.lower <= F(53, 8) < d.upper
    print("unobserved reference MISSING, unobserved view FEASIBLE, permanent exclusions separate")


def receipts():
    total = 0
    for name in ("quota", "serial", "audit", "sparse", "drift", "worst", "tune"):
        e = scenarios.CASES[name]()
        d = optimize(e.task, work=Work(None))
        if not d.ready:
            continue
        plan = describe(d, details=True)
        if name == "quota":
            branches = plan["initial"]["matching_original_tickets"][0]["branches"]
            assert {
                (x["hypothetical_reads"][0][0], bool(x["next"].get("stop"))) for x in branches
            } == {(F(9, 10), False), (F(99, 100), True)}
        for i in range(len(e.rows)):
            o = e.play(d, i, randbelow=Random(95).randrange)
            data = json.loads(json.dumps(plain(trace(d, o))))
            for step in data["steps"]:
                assert step["incorporated"] and step["settled_reads"] is not None
                before = step.get("before", {})
                if name == "serial":
                    branch = next(
                        x
                        for x in before["branches"]
                        if x["hypothetical_reads"] == step["settled_reads"]
                    )
                    assert branch["exec_after"] == before["balance_before"] - step["actual"]["exec"]
                    j = step["turn"] + 1
                    if j < len(data["steps"]):
                        assert branch["next"] == data["steps"][j]["action"]
                    else:
                        assert branch["next"]["stop"]
                total += 1
            if name == "audit":
                assert data["quality"]["reference_regret_interval"] == ["0", "1"]
                audit = data["audit"]
                assert audit["lower"] == audit["upper"] == audit["hard_upper"] == str(int(i == 0))
    for name in ("quota", "serial"):
        e = scenarios.CASES[name]()
        d = optimize(e.task, work=Work(None))
        # Valid-shaped but outside every declared branch. Do not publish as settled data.
        o = d.execute(
            lambda t: Receipt(t, Feedback(((F(1, 3),),), Bill(exec=1))), randbelow=lambda n: 0
        )
        row = trace(d, o)
        assert row["status"] == "SUPPORT_FAILURE" and row["quality"] is None
        s = row["steps"][0]
        assert not s["incorporated"] and s["settled_reads"] is None and s["actual"].exec == 1
    print("accepted paid steps", total, "hypotheses separated from settlement, audit and refusal")


if __name__ == "__main__":
    intervals()
    missing()
    receipts()
