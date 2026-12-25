"""Exercise constrained alternatives without changing either side of the paid handshake."""

import json
from time import process_time_ns
from unittest.mock import patch

from engine.dialogue import run
from engine.explain import describe, plain
from engine.inspection import Inspection
from engine.wire import loads, mixed_sample, pinned_sample, sample

from .wire_check import _reply, _solve, _steps, call


def actions(info):
    return [
        (a["action"].get("keys", ["stop"])[0], a["root_scores"])
        for a in info["if_required_from_start"]
    ]


def erase(execution):
    execution.pop("resolution")
    for obj in [s["before"] for s in execution["steps"]] + [execution.get("terminal", {})]:
        obj.pop("if_required_from_start", None)
        obj.pop("comparisons_complete", None)
    return execution


def drive():
    data = sample()
    starts = []
    for truth in (0, 1):
        baseline, replies = _steps(
            data, lambda tag, t, i=truth: _reply(t, [[i if not t["turn"] else 1]])
        )
        payload = "\n".join([json.dumps(data), *replies]) + "\n"
        for cap in range(7):
            result = [
                loads(s)
                for s in call(["run", "--resolve-steps", str(cap)], stdin=payload).splitlines()
            ]
            report = result[0]["planning"]
            root = report["initial"]
            before = report["resolution"]
            done = result[-1]["execution"]
            after = done["resolution"]
            assert before["completed"] == min(3, cap)
            assert before["status"] == ("COMPLETE" if cap >= 3 else "STEP_LIMIT")
            assert done["frozen"] == [truth]
            assert after["completed"] == after["started"] == cap
            assert after["cpu_ns"] >= before["cpu_ns"] >= 0
            assert after["status"] == ("COMPLETE" if cap == 6 else "STEP_LIMIT")
            assert root["comparisons_complete"] == (cap >= 3)
            assert (
                actions(root)
                == [
                    ("S0.0.0", ["1/2", "-2"]),
                    ("S0.0.1", ["1/2", "-2"]),
                    ("view", ["1", "-3"]),
                ][:cap]
            )
            assert actions(done["steps"][0]["before"]) == actions(root)
            if cap >= 5:
                xs = actions(done["steps"][1]["before"])
                assert xs[truth] == (f"S0.0.{truth}", ["1", "-3"])
                assert xs[1 - truth] == (f"S0.0.{1 - truth}", ["1/2", "-3"])
            if cap == 6:
                assert actions(done["terminal"]) == [("stop", ["1", "-3"])]
                starts.append(root)
            erase(done)
            assert result[1:] == baseline
    assert starts[0] == starts[1]
    print("2 directions x 7 caps, 3 root + 2 paid + 1 terminal, all tickets and ledgers identical")


def guards():
    doc = sample()
    info = loads(call(["plan", "--resolve"], stdin=json.dumps(doc)))["planning"]
    assert len(actions(info["initial"])) == 3 and "named" not in info
    assert loads(call(["sample", "--pinned"])) == pinned_sample()
    for d in (pinned_sample(), mixed_sample()):
        report = loads(call(["plan", "--resolve"], stdin=json.dumps(d)))["planning"]
        assert report["resolution"]["status"] == "UNAVAILABLE" and report["ready"]
        assert report["resolution"]["completed"] == 0
    for field in ("--resolve-steps", "--resolve-cpu-ms"):
        call(["plan", field, "-1"], stdin=json.dumps(doc), ok=False)

    r = _solve(doc)
    for ms, signal in ((0, "CPU_LIMIT"), (None, "DIAGNOSTIC_ERROR"), (2, "CPU_LIMIT")):
        inspection = Inspection(r, cpu_ms=ms)
        info = describe(r)

        def limit(ms=ms):
            if ms is None:
                raise ArithmeticError("artificial solver failure")
            start = process_time_ns()
            while process_time_ns() - start < 500_000_000:
                pass
            raise AssertionError("timer did not interrupt the optional comparison")

        with patch("engine.inspection._score_trial", lambda *a, f=limit: f()):
            inspection.planning(info)
        assert info["resolution"]["status"] == signal
        assert info["resolution"]["completed"] == 0
        sent = []
        run(
            r,
            lambda sent=sent: json.dumps(_reply(sent[-1]["dispatch"], [[1]])),
            lambda x, sent=sent: sent.append(loads(x)),
            inspection=inspection,
        )
        last = sent[-1]["execution"]
        assert last["status"] == "FROZEN" and last["frozen"] == [1]
        assert last["resolution"]["status"] == signal

    current = _solve(doc)
    resolve = Inspection(r)
    try:
        run(current, lambda: 1 / 0, lambda line: 1 / 0, inspection=resolve)
    except ValueError as e:
        assert "scope" in str(e)
    else:
        raise AssertionError("different decisions shared comparison histories")
    print("zero and running CPU limits, diagnostic error, foreign decision, two unavailable scopes")


def damage():
    # A corrupt second bill must not populate a terminal, spend diagnostic money
    # on the fabricated outcome or lose the paid first prefix.
    doc = sample()
    answer, replies = _steps(doc, lambda kind, t: _reply(t, [[0]]))
    second = loads(replies[1])
    second["bill"]["exec"] = 9
    payload = "\n".join((json.dumps(doc), replies[0], json.dumps(second))) + "\n"
    events = [loads(s) for s in call(["run", "--resolve"], stdin=payload).splitlines()]
    assert events[1:3] == plain(answer[:2])
    failure = events[-1]["execution"]
    assert failure["resolution"]["completed"] == 5
    assert failure["status"] == "SUPPORT_FAILURE" and failure["overspent"]
    assert failure["spent"]["exec"] == 9 and failure["spent"]["part"] == 1
    assert "terminal" not in failure and failure["steps"][1]["settled_reads"] is None
    print("corrupt second bill kept, 5 constrained solves, no false successor")


if __name__ == "__main__":
    drive()
    guards()
    damage()
