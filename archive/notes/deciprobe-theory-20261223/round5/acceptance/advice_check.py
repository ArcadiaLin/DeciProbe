"""T120 integration. Small-domain exact oracles, external CLI and conditional dispatch."""

import json
import subprocess
import sys
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations_with_replacement, product
from math import ceil

from engine.advice import diagnose
from engine.choice_gate import messages
from engine.contract import Denied
from engine.explain import advice_summary, describe
from engine.running import Receipt
from engine.wire import conflict_sample, parse, sample
from engine.workflow import Library, Task, Work, optimize
from optimizer import Demand
from physical import Bill, Feedback, Missing

from .advice_oracle import build, minimum
from .select_check import adapt, paired

FULL = Work(None)


def execute(case, masks, min_hit=1, exact_cost=None):
    """On each actual row, replay every ticket in every label including off-label rows."""
    observed = 0
    assert sorted(i for c in case.groups for i in c.profiles) == list(range(len(masks)))
    for c in case.groups:
        plan = c.decision.plan
        assert sum(w for w, _ in plan.parts) == 1

        def actual(mask):
            def read(t):
                assert t.turn == 0 and len(t.requests) == 1
                i = t.requests[0].ids[0]
                return Receipt(t, Feedback((((mask >> i) & 1,),), Bill(exec=1)))

            return read

        # Choose one draw from the interior of each ticket interval.
        for i, mask in enumerate(masks):
            hits = fee = w0 = F()
            for w, _ in plan.parts:

                def draw(n, offset=w0):
                    assert (n * offset).denominator == 1
                    return int(n * offset)

                out = c.decision.execute(actual(mask), randbelow=draw)
                assert out.final and out.spent.exec in (0, 1) and not out.overspent
                assert not out.final.returned or mask & (1 << out.final.returned[0])
                hits += w * len(out.final.returned)
                fee += w * out.spent.exec
                w0 += w
                observed += 1
            if i in c.profiles:
                assert hits >= min_hit
                if exact_cost is not None:
                    assert fee == exact_cost
    return observed


def mask_oracle():
    trials = partial = replay = cross = 0
    for n, h in ((2, 3), (3, 3), (3, 4)):
        for masks in combinations_with_replacement(range(1, 1 << n), h):
            optimum = minimum(masks)
            for coin in (False, True):
                task = build(masks, n, coin)
                r = optimize(task, work=FULL)
                start = (1, h)
                for limit in (0, 2, 6, 200):
                    a = diagnose(r, steps=limit)
                    assert start[0] <= a.lower <= optimum <= a.upper <= start[1]
                    assert a.solves <= a.attempts <= limit
                    if not a.exact:
                        assert a.stop == "STEP_LIMIT" and a.attempts == limit
                        partial += 1
                    start = (a.lower, a.upper)
                assert a.lower == a.upper == optimum and a.stop == "EXACT"
                if trials % 11 == 0:
                    assert len(messages(r.result.graph, task.target)) == optimum
                    cross += 1
                if trials % 7 == 0 or optimum > 2:
                    replay += execute(a, masks)
                trials += 1
    print("minimum hitting sets", trials, "bounded runs", 4 * trials, "open intervals", partial)
    print("complete subset solves", cross, "conditional and off-label trajectories", replay)


def ties():
    # None of the selected personal examples uses identity 3. A tied optimum does.
    masks = (1, 10, 12)
    r = optimize(build(masks, 4), work=FULL)
    witnesses = describe(r, details=True)["conflict"]["informed_examples"]
    first = tuple(t["tickets"][0]["first"]["keys"][0] for t in witnesses)
    assert first == ("S0.0.0", "S0.0.1", "S0.0.2")
    easy = diagnose(r, steps=0)
    assert (easy.lower, easy.upper) == (2, 3)
    answer = diagnose(r, steps=5)
    assert answer.exact and answer.lower == 2
    assert tuple(a.profiles for a in answer.groups) == ((0,), (1, 2))
    assert answer.groups[-1].decision.plan.parts[0][1].policy.move.keys == ("S0.0.3",)
    assert execute(answer, masks) == 6
    cut = diagnose(r, steps=100, cpu_ms=0)
    assert (cut.stop, cut.lower, cut.upper, cut.solves) == ("CPU_LIMIT", 2, 3, 0)
    assert execute(cut, masks) == 9
    print("three first examples, hidden tie at S0.0.3, messages [2,3] -> 2, zero CPU [2,3]")


def floors():
    cases = paths = 0
    for h, coin in product((2, 3, 4), (False, True)):
        masks = tuple(1 << i for i in range(h))
        base = build(masks, h, coin)
        for f in (F(1, 4), F(1, 3), F(1, 2), F(2, 3), F(1)):
            t = replace(base, target=Demand(("cost",), "common", coin, floor=f))
            r = optimize(t, work=FULL)
            assert not r.ready
            for purpose in ("optimal", "feasible"):
                exact = purpose == "optimal"
                a = diagnose(r, steps=1000, purpose=purpose)
                target = h if exact or not coin else ceil(F(h, 1 // f))
                assert a.exact and a.lower == target
                assert all(
                    c.decision.status == ("COMMON_OPTIMUM" if exact else "FEASIBLE")
                    for c in a.groups
                )
                paths += execute(a, masks, f, (f if coin else 1) if exact else None)
                cases += 1
    print("promise and optimum formulas", cases, "off-label and on-label draws", paths)


def cli(doc, *args):
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "engine", "plan", "--details", *args],
        check=True,
        input=json.dumps(doc),
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout)["planning"]


def contracts():
    raw = subprocess.check_output([sys.executable, "-B", "-m", "engine", "sample", "--conflict"])
    assert json.loads(raw) == conflict_sample()
    for pool, secondary in product((2, 3), (False, True)):
        doc = conflict_sample()
        doc["query"]["budget"]["pools"][0][1] = pool
        if not secondary:
            doc["target"]["priorities"] = ["utility"]
        info = cli(doc, "--advice-steps", "5")
        t, w = parse(doc)
        r = optimize(t, work=w)
        free = pool == 3 and not secondary
        a = info["advice"]
        assert info["ready"] is free and a["lower"] == a["upper"] == (1 if free else 3)
        assert a["bits"] == ([0, 0] if free else [2, 2])
        assert a["solves"] == (0 if free else 3)
        if free:
            assert info["predicted"]["tickets"][0]["first"]["keys"] == ["view"]
            for hit in range(3):

                def read(ticket, i=hit):
                    if ticket.turn == 0:
                        assert ticket.wave.keys == ("view",)
                        return Receipt(ticket, Feedback(((i,),), Bill(part=1)))
                    assert ticket.turn == 1 and ticket.requests[0].ids == (i,)
                    return Receipt(ticket, Feedback(((1,),), Bill(exec=2)))

                z = r.execute(read)
                assert z.final.returned == (hit,) and z.spent == Bill(part=1, exec=2)
        else:
            assert info["basis"] == "B1" and "incompatible optima" in info["reason"]
            assert info["conflict"]["joint_test"] == "PROMISE_CONFLICT"
            for i, example in enumerate(info["conflict"]["informed_examples"]):
                assert [s[0] for s in example["scores"]] == [str(int(i == j)) for j in range(3)]
            try:
                r.execute(lambda t: 1 / 0)
            except Denied as e:
                assert e.code == "NO_DECISION"
            else:
                raise AssertionError("unapproved advice dispatch")
    print("pool 2 -> 3, utility only 3 -> 1 messages, cost tiebreak 3 -> 3, 3 paid signals")


def limits():
    d = sample()
    d["protect"] = "queue/fixed/input/0"
    for templates in range(3):
        d["work"]["templates"] = templates
        z = cli(d)
        assert z["protect"] == d["protect"] and z["work"]["templates"] == templates
        if templates < 2:
            assert not z["ready"] and z["status"] == "UNRESOLVED" and z["basis"] == "UNSET"
            assert "TEMPLATE_LIMIT" in z["reason"]
        else:
            assert z["ready"] and z["status"] == "OPTIMAL" and z["basis"] == "A3"
    d["work"]["templates"] = None
    for name, reason in (("fixed/input/0", "WAVE_CAP"), ("unknown", "absent")):
        d["protect"] = name
        z = cli(d)
        assert z["basis"] == "B2" and z["status"] == "MISSING" and reason in z["reason"]
    for key, reason in (
        ("calls", "CALL_LIMIT"),
        ("states", "STATE_LIMIT"),
        ("offers", "OFFER_LIMIT"),
    ):
        doc = conflict_sample()
        doc["work"][key] = 0
        z = cli(doc, "--advice-steps", "5")
        assert z["status"] == "UNRESOLVED" and reason in z["reason"]
        assert z["advice"]["status"] == "UNAVAILABLE" and not z["ready"]
    for key in ("disabled", "disabled_keys"):
        d = sample()
        d["restrict"] = {key: ["view"], "ordered_batch": False}
        z = cli(d)
        assert z["scope"][1] == "FULL" and z["lower"] == z["upper"] == "1/2"
        lang = z["languages"][0]
        assert lang[key] == ["view"] and not lang["ordered_batch"]
        assert "view" in z["initial"]["ready_keys"]
        assert "view" not in z["initial"]["ready_after_exclusions"]
        assert all("view" not in a["keys"] for a in z["initial"]["modeled_waves"])
    print("3 template caps, rejected vs absent, 3 search limits, 2 physical restrictions")


def hull():
    b, m = adapt(paired(), fixed_price=False, envelope=True)
    req = Demand(("cost",), "hull", True, floor=F(1, 2))
    r = optimize(Task(b, req, m, library=Library(generate=False)), work=FULL)
    assert describe(r)["conflict"]["strict_gain"] == F(1, 2)
    assert advice_summary(r, steps=10)["status"] == "UNAVAILABLE"
    try:
        diagnose(r, steps=1)
    except Missing:
        pass
    else:
        raise AssertionError("convex hull turned into finite advice")
    print("hull midpoint gain 1/2, finite messages refused")


if __name__ == "__main__":
    ties()
    limits()
    contracts()
    hull()
    floors()
    mask_oracle()
