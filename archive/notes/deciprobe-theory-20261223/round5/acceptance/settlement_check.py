"""Receipt fields are independent of syntax errors in another decoded field."""

import json
from pathlib import Path

from engine.calibrated_example import certified_sample
from engine.dialogue import run
from engine.explain import describe, trace
from engine.scenarios import CASES
from engine.serial_example import linked_sample, serial_sample
from engine.wire import parse, sample
from engine.workflow import Work, optimize

from .wire_check import audit_sample, call


def drive(d, make):
    sent = []

    def receive():
        ((kind, ticket),) = sent[-1].items()
        return make(kind, ticket)

    def send(line):
        sent.append(json.loads(line))

    run(d, receive, send, draw=lambda n: 0)
    return sent[-1]["execution"], len(sent) - 1


def invalid_numbers():
    trials = 0
    for data in (
        sample(),
        certified_sample(),
        serial_sample(),
        linked_sample(),
        certified_sample(feedback=True),
    ):
        task, w = parse(data)
        plan = optimize(task, work=w)
        for raw in ("0.9", "NaN", "true", "-Infinity", "1" * 5000, '1]],"reads":[[0'):

            def emit(kind, t, raw=raw):
                return (
                    '{"ticket":'
                    + json.dumps(t)
                    + ',"bill":'
                    + json.dumps({**t["bill"], "exec": 99})
                    + ',"reads":[['
                    + raw
                    + "]]}"
                )

            result, n = drive(plan, emit)
            assert n == 1 and result["status"] == "SUPPORT_FAILURE" and result["overspent"]
            assert result["spent"]["exec"] == 99 and not result["steps"][0]["incorporated"]
            assert result["steps"][0]["settled_reads"] is None and result["frozen"] is None
            trials += 1

        def paid(kind, t):
            return json.dumps({"ticket": t, "reads": [[0.0]], "bill": t["bill"]})

        result, n = drive(plan, paid)
        assert n == 1 and not result["overspent"] and result["status"] == "SUPPORT_FAILURE"
        assert result["spent"] == result["steps"][0]["first"] and result["frozen"] is None
        trials += 1

        def ambiguous(kind, t):
            return (
                '{"ticket":'
                + json.dumps(t)
                + ',"bill":'
                + json.dumps(t["bill"])
                + ',"bill":'
                + json.dumps(t["bill"])
                + ',"reads":[[0]]}'
            )

        result, n = drive(plan, ambiguous)
        assert n == 1 and result["spent"] is None and result["overspent"] is None
        trials += 1
    print("malformed receipts", trials, "including 30 verified excess charges, 5 ambiguous bills")


def blind():
    q = sample()["query"]
    q.update(coverage=[], monitor=[], k=4)
    q["budget"].update(
        caps={"part": 0, "exec": 9, "tune": 0, "audit": 0}, pools=[], minimize=["exec"]
    )
    task, w = parse(
        {
            "schema": "blind-v1",
            "scope": "unknown",
            "protocol": "binary",
            "query": q,
            "prices": [[2, 3], [5, 8]],
            "size": 9,
            "failures": None,
            "complete": True,
            "target": {"comparator": "feasible", "randomize": True},
            "work": {"states": None},
        }
    )
    plan = optimize(task, work=w)
    for choice in ("over", "lost", "invalid", "complete"):

        def emit(kind, t, choice=choice):
            if choice == "lost" and t["turn"]:
                return ""
            fee = 20 if choice == "over" else 3
            bits = [0.0, 1] if choice == "invalid" or choice == "over" else [0, 0]
            return json.dumps({"ticket": t, "fee": fee, "bits": bits})

        a, n = drive(plan, emit)
        assert a["attempted"] == n * 2 and a["unresolved_count"] == 9 - a["valid"]
        if choice == "lost":
            assert a["spent"] is None and a["known_spent"] == 3 and a["overspent"] is None
        elif choice == "over":
            assert a["overspent"] and a["spent"] == a["known_spent"] == 20
        else:
            assert not a["overspent"] and a["spent"] == a["known_spent"] == 3 * n
        assert (a["status"] == "FROZEN") == (choice == "complete")
    print("blind batches, excess 20, partial 3, invalid bit and complete 9")


def review():
    task, w = parse(audit_sample())
    plan = optimize(task, work=w)

    def emit(kind, t):
        if kind == "dispatch":
            return json.dumps({"ticket": t, "reads": [[1]], "bill": t["bill"]})
        return json.dumps({"ticket": t, "bit": 1.0, "fee": 7})

    result, n = drive(plan, emit)
    assert n == 2 and result["frozen"] == [0] and result["spent"]["exec"] == 1
    audit = result["audit"]
    assert audit["status"] == "SUPPORT_FAILURE" and audit["overspent"]
    assert audit["spent_total"]["audit"] == 7
    print("audit invalid label, excess 7, frozen output unchanged")


def scope():
    e = CASES["tune"]()
    report = optimize(e.task, work=Work(None))
    info = describe(report, details=True, resolve=True)
    assert info["predicted"]["scores"] == ((1, -4), (1, -4))
    assert info["solves"][-1]["purpose"] == "common optimum feasibility"
    menu = info["initial"]["if_required_from_start"]
    for opt in menu:
        if opt["action"].get("keys") == ("S0.0.0",):
            assert opt["status"] == "PRESERVES_COMMON_OPTIMUM"
            assert opt["root_scores"] == ((1, -4), (1, -4))
        else:
            assert opt["status"] == "BREAKS_COMMON_OPTIMUM"
    run = trace(report, e.play(report, 2))
    assert run["reason"] == "POLICY_STOP" and run["terminal_revision"] == "CONTINUE"
    task, _ = parse(sample())
    r = describe(optimize(task, work=Work(0, templates=0)))
    assert r["status"] == "UNRESOLVED" and r["solves"][0]["scope"] == "generated subgraph only"
    data = sample()
    data["work"]["cpu_ms"] = 10**20
    call(["plan"], stdin=json.dumps(data), ok=False)
    print("scoped subproblem status, per-law goals, distinct terminal reason, timer range checked")


def handbook():
    doc = (Path(__file__).resolve().parents[1] / "run.md").read_text(encoding="utf-8")
    raw = doc.split("<<'SYNTHETIC_RECEIPTS'\n")[1].split("\nSYNTHETIC_RECEIPTS")[0]
    events = [
        json.loads(x) for x in call(["run"], stdin=call(["sample"]) + raw + "\n").splitlines()
    ]
    assert len(events) == 4 and events[0]["planning"]["ready"]
    for line, event in zip(raw.splitlines(), events[1:3], strict=True):
        assert json.loads(line)["ticket"] == event["dispatch"]
    final = events[-1]["execution"]
    assert final["spent"] == {"part": 1, "exec": 2, "tune": 0, "audit": 0} and final["frozen"] == [
        1
    ]
    print("handbook two-ticket JSON view -> S0.0.1 paid 1+2 frozen [1]")


if __name__ == "__main__":
    invalid_numbers()
    blind()
    review()
    scope()
    handbook()
