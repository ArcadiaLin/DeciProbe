"""Synthetic finite-v1 paid probe, frozen queue and template budget checks."""

import json
from copy import deepcopy
from fractions import Fraction as F

from engine.running import Receipt
from engine.serial_example import linked_sample, serial_sample
from engine.wire import loads, parse, pinned_sample, sample
from engine.workflow import optimize
from physical import Bill, Feedback

NAME = "view-then-pin"


def solve(doc):
    t, w = parse(loads(json.dumps(doc)))
    return optimize(t, work=w)


def ledger(report, probe, raw, i, tier):
    first = Bill(part=1) if probe == "view" else Bill(exec=1)
    second = Bill(exec=2)
    steps = ((probe, raw, first), (f"S0.{tier}.{i}", (1,), second))

    def observe(ticket):
        key, values, cost = steps[ticket.turn]
        assert ticket.wave.keys == (key,)
        return Receipt(ticket, Feedback((values,), cost))

    out = report.execute(observe)
    assert out.status == "FROZEN" and out.final.returned == (i,)
    assert out.spent == first.add(second) and out.probe_spent == int(probe != "view")
    assert [x.first for x in out.records] == [first, second]
    assert out.frame.state.paid[probe] == raw


def compare():
    base = sample()
    base["work"]["states"] = 0
    initial = solve(base)
    doc = pinned_sample()
    r = solve(doc)
    assert initial.lower == F(1, 2) and initial.selected_named.startswith("queue/fixed/")
    assert r.status == "FEASIBLE" and r.selected_named == NAME and r.lower == r.upper == 1
    assert r.baseline == ((NAME, (1, -3)),)
    for x in (base, doc):
        x["work"] = {"states": None}
        full = solve(x)
        assert full.status == "OPTIMAL" and full.lower == full.upper == 1
        assert tuple(full.result.plan.score(g) for g in full.result.goal.levels) == (1, -3)
    print("states=0 fixed", initial.lower, "pinned", r.lower, "complete", full.lower)

    for i in (0, 1):
        ledger(r, "view", (i,), i, 0)
    # A fallback in the source program cannot expand the verified policy's support.
    bad = r.execute(lambda t: Receipt(t, Feedback(((),), Bill(part=1))))
    assert bad.status == "SUPPORT_FAILURE" and bad.reason == "UNMODELED_RECEIPT"
    assert bad.spent == Bill(part=1) and len(bad.records) == 1 and bad.final is None
    print("view 0/1 -> S0.0.0/S0.0.1, part 1 + exec 2, unseen failure charged and halted")


def protection():
    doc = pinned_sample()
    doc["target"]["priorities"] = ["cost"]
    cheap = solve(doc)
    doc["protect"] = NAME
    keep = solve(doc)
    assert (cheap.lower, keep.lower) == (-2, -3) and keep.selected_named == NAME
    assert keep.result.goal.promises[-1].target == 1
    doc["work"]["templates"] = 0
    r = solve(doc)
    assert r.status == "UNRESOLVED" and "TEMPLATE_LIMIT" in r.reason and not r.ready
    doc["work"]["templates"] = 1
    assert tuple(solve(doc).result.graph.programs) == (NAME,)
    doc["library"]["generate"] = False
    second = deepcopy(doc["library"]["pinned"][0])
    second["name"] = doc["protect"] = "second"
    doc["library"]["pinned"].append(second)
    assert solve(doc).status == "UNRESOLVED"
    doc["work"]["templates"] = 2
    assert tuple(solve(doc).result.graph.programs) == (NAME, "second")
    print("cost 2 -> protected 3, templates=0/1/2 enforced")

    for key in ("disabled", "disabled_keys"):
        doc = pinned_sample()
        doc["restrict"] = {key: ["view"]}
        r = solve(doc)
        assert r.result.graph.rejected[NAME] == "OUTSIDE_LANGUAGE" and r.lower == F(1, 2)
        doc["protect"] = NAME
        blocked = solve(doc)
        assert blocked.status == "MISSING" and not blocked.ready
    doc = pinned_sample()
    doc["device"]["availability"]["keys"] = {"view": "TOO_LONG"}
    assert solve(doc).result.graph.rejected[NAME] == "NOT_EXPOSED"
    doc = pinned_sample()
    doc["query"]["budget"]["pools"][0][1] = 2
    assert solve(doc).result.graph.rejected[NAME] == "INSUFFICIENT_COVERAGE"
    print("disabled kind/key, unavailable probe and insufficient pool refused")


def signal():
    doc = pinned_sample()
    doc["library"]["generate"] = False
    pin = doc["library"]["pinned"][0]
    pin.update(key="panel", cases=[], otherwise=["reverse", 1])
    doc["reference"]["tier"] = 1
    doc["query"]["monitor"] = ["panel"]
    doc["device"].update(
        tiers=[0, 1],
        extra=[{"key": "panel", "kind": "S4", "ids": [0, 1]}],
        rates={"S0.0": [2], "S0.1": [2], "panel": [1]},
        probes=["panel"],
        probe_cap=1,
    )
    for i, row in enumerate(doc["hypotheses"]["rows"]):
        reads = row["reads"]
        del reads["view"]
        reads["panel"] = [] if not i else ["3/5", "1/3"]
        reads["S0.1.0"], reads["S0.1.1"] = reads["S0.0.0"], reads["S0.0.1"]
    for cases in ([], [[["0.60", "1/3"], "reverse", 1]]):
        pin["cases"] = cases
        pin["otherwise"] = ["input", 0] if cases else ["reverse", 1]
        task, work = parse(doc)
        pin["failure"][0] = "reverse"  # the compiled table owns the prior choice
        r = optimize(task, work=work)
        pin["failure"][0] = "input"
        assert r.lower == 1 and r.selected_named == NAME
        ledger(r, "panel", (), 0, 0)
        ledger(r, "panel", (F(3, 5), F(1, 3)), 1, 1)
    print("S4 failure / otherwise / exact vector, tiers 0 and 1, exec 1 + 2")


def invalid():
    def broken():
        for field, values in {
            "name": ("", " ", "a/b", "a\nb", 1),
            "key": ("", "bad", "S0.0.0", []),
            "cases": ({}, [1], [[[0], "input"]], [[[1], "input", 0], [["1.0"], "reverse", 0]]),
            "failure": (None, ["input"], ["input", True], ["not-an-order", 0]),
            "otherwise": (["input", -1], ["input", 2], {"order": "input"}),
            "code": ("lambda x: x",),
        }.items():
            for value in values:
                doc = pinned_sample()
                doc["library"]["pinned"][0][field] = value
                yield doc
        for raw in ([], 1, [False], [1.5], ["1/0"], ["bad"], [None]):
            doc = pinned_sample()
            doc["library"]["pinned"][0]["cases"][0][0] = raw
            yield doc
        for label, ids in (("input", [0, 1]), (1, [1, 0]), ("reverse", [True, 0]), ("a", [0, 0])):
            doc = pinned_sample()
            doc["library"]["orders"].append([label, ids])
            yield doc
        for field in ("name", "key", "cases", "failure", "otherwise"):
            doc = pinned_sample()
            del doc["library"]["pinned"][0][field]
            yield doc
        for declaration in (None, {}, [False], pinned_sample()["library"]["pinned"] * 2):
            doc = pinned_sample()
            doc["library"]["pinned"] = declaration
            yield doc
        for field in ("tiers", "extra"):
            doc = pinned_sample()
            doc["device"][field] *= 2
            yield doc
        for condition in ({"needs": ["S0.0.0"]}, {"when": [["S0.0.0", [0]]]}):
            doc = pinned_sample()
            doc["device"]["extra"][0].update(condition)
            yield doc
        for doc in (serial_sample(), linked_sample()):
            doc["sections"][0]["library"] = pinned_sample()["library"]
            yield doc

    for n, doc in enumerate(broken(), 1):
        try:
            parse(loads(json.dumps(doc)))
        except ValueError:
            continue
        raise AssertionError(n)
    print("malformed or unsupported declarations refused", n)


if __name__ == "__main__":
    compare()
    protection()
    signal()
    invalid()
