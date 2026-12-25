"""Round-trip the line protocol through an external Python process, using synthetic rows."""

import json
import subprocess
import sys
from collections import deque
from copy import deepcopy
from fractions import Fraction as F
from pathlib import Path

from engine.dialogue import run
from engine.explain import describe, plain
from engine.wire import loads, parse, sample
from engine.workflow import optimize

ROOT = Path(__file__).resolve().parents[1]


def call(cmd, *, stdin="", ok=True):
    result = subprocess.run(
        [sys.executable, "-B", "-m", "engine", *cmd],
        input=stdin,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    if ok:
        assert not result.returncode and not result.stderr, result.stderr
    else:
        assert result.returncode and not result.stdout and "error" in loads(result.stderr)
    return result.stdout


def _solve(data):
    task, work = parse(loads(json.dumps(data)))
    return optimize(task, work=work)


def _steps(data, respond):
    out = []
    answers = []

    def send(x):
        out.append(loads(x))

    def receive():
        assert out and "execution" not in out[-1]
        ((kind, t),) = out[-1].items()
        obj = respond(kind, t)
        row = json.dumps(obj) if obj is not None else ""
        answers.append(row)
        return row

    a = _solve(data)
    run(a, receive, send, draw=lambda n: 0)
    assert "execution" in out[-1]
    return out, answers


def _reply(t, reads):
    return {"ticket": t, "reads": reads, "bill": t["bill"]}


def sample_run():
    data = loads(call(["sample"]))
    assert data == sample()
    plan = loads(call(["plan"], stdin=json.dumps(data)))["planning"]
    assert plan["ready"] and plan["predicted"]["utility"] == ["1"]
    assert plan["baseline"][0][1][0] == "1/2" and "truth" not in json.dumps(plan)
    starts = []
    for i in (0, 1):

        def reply(kind, t, i=i):
            assert kind == "dispatch" and t["turn"] in (0, 1) and len(t["keys"]) == 1
            if t["turn"] == 0:
                starts.append(t)
                assert t["keys"] == ["view"]
                return _reply(t, [[i]])
            assert t["keys"] == [f"S0.0.{i}"]
            return _reply(t, [[1]])

        out, answers = _steps(data, reply)
        assert len(answers) == 2 and out[-1]["execution"]["frozen"] == [i]
        payload = "\n".join([json.dumps(data), *answers]) + "\n"
        got = call(["run"], stdin=payload).splitlines()
        assert loads(got[0])["planning"]["status"] == "OPTIMAL"
        assert [loads(k) for k in got[1:]] == out
    assert starts[0] == starts[1]

    changed = deepcopy(data)
    changed["query"]["budget"]["pools"][0][1] = 2
    cut = loads(call(["plan", "--details"], stdin=json.dumps(changed)))["planning"]
    assert cut["predicted"]["utility"] == ["1/2"]
    print("JSON external plan and two paid paths, same first ticket, budget 3 -> 2 changes plan")


def malformed():
    data = sample()
    for case in ('{"query":1,"query":2}', "0.5", "NaN", "Infinity"):
        try:
            loads(case)
        except ValueError:
            pass
        else:
            raise AssertionError(case)
    for patch in (
        {"observed": {"view": [1]}},
        {"target": {"randomize": True}},
        {"schema": "demo"},
        {"work": {"states": False}},
    ):
        call(["plan"], stdin=json.dumps({**data, **patch}), ok=False)
    for bad in ("late", "foreign", "unknown", "surplus", "foreign-bool", "invalid", "other", "fee"):

        def fail(kind, t, bad=bad):
            assert kind == "dispatch" and t["turn"] == 0
            reply = deepcopy(_reply(t, [[0]]))
            if bad == "late":
                return None
            if bad == "foreign":
                reply["ticket"]["turn"] += 1
            elif bad == "unknown":
                reply["bill"]["part"] = -1
            elif bad == "surplus":
                reply["raw_future"] = [1]
            elif bad == "foreign-bool":
                reply["ticket"]["turn"] = False
            elif bad == "invalid":
                reply["reads"] = [[True]]
            elif bad == "other":
                reply["reads"] = [[2]]
            else:
                reply["bill"]["part"] = 2
            return reply

        out, _ = _steps(data, fail)
        x = out[-1]["execution"]
        assert len(out) == 2 and x["status"] == "SUPPORT_FAILURE" and x["frozen"] is None
        assert (x["spent"] is None) == (bad in ("late", "unknown"))
        if bad == "fee":
            assert x["overspent"] and x["spent"]["part"] == 2
    print("8 invalid inputs, 8 receipt faults, all stopped before the next wave")


def audit_sample():
    data = sample()
    data["domain"]["items"] = [["row"]]
    data["reference"]["tier"] = 1
    q = data["query"]
    q.update(fn=1, monitor=[])
    q["budget"].update(
        caps={"part": 0, "exec": 4, "tune": 0, "audit": 1},
        minimize=["exec", "audit"],
        pools=[[["exec", "audit"], 4]],
    )
    data["device"].update(tiers=[0, 1], extra=[], rates={"S0.0": [1], "S0.1": [4]})
    data.pop("library")
    data["hypotheses"]["rows"] = [
        {"mass": [m], "truth": [i], "reads": {"S0.0.0": [1], "S0.1.0": [i]}}
        for i, m in enumerate(("1/5", "4/5"))
    ]
    data["target"] = {
        "objective": "cost",
        "terms": {"ids": [0], "fees": [1, 1], "epsilon": 0, "delta": 0, "complete": True},
        "goal": {
            "weights": [1],
            "utility": ["3/5"],
            "issued": ["4/5"],
            "valid": [],
            "randomize": False,
            "mandatory": False,
        },
        "law": {"protocol": "toy-v1", "version": "sim-v1", "ids": [0], "rows": [[0], [1]]},
    }
    return data


def one_audit():
    data = audit_sample()
    assert _solve(data).lower == 2
    for i in (0, 1):

        def reply(kind, t, i=i):
            if kind == "dispatch":
                assert t["keys"] == ["S0.0.0"]
                return _reply(t, [[1]])
            assert kind == "audit" and t["frozen"] == [0] and t["key"] == "S0.1.0"
            return {"ticket": t, "bit": i, "fee": 1}

        out, _ = _steps(data, reply)
        assert len(out) == 3 and out[-1]["execution"]["frozen"] == [0]
        assert out[-1]["execution"]["audit"]["status"] == ("VIOLATED", "CERTIFIED")[i]
    print("frozen before audit, decision identical on both independent reviews")


def blind():
    q = sample()["query"]
    q.update(coverage=[], monitor=[], k=4)
    q["budget"].update(
        caps={"part": 0, "exec": 9, "tune": 0, "audit": 0}, pools=[], minimize=["exec"]
    )
    data = {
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
    r = _solve(data)
    assert r.lower == r.upper == F(4, 3)
    assert plain(describe(r))["predicted"]["attempts"] == 6
    bits = deque((None, 1, 0, 0, 1, None))

    def reply(kind, t):
        assert kind == "dispatch" and t["fee"] == 3
        return {"ticket": t, "bits": [bits.popleft() for _ in t["ids"]], "fee": t["fee"]}

    out, _ = _steps(data, reply)
    x = out[-1]["execution"]
    assert x["spent"] == 9 and x["invalid"] == 2 and x["frozen"] == [1, 4]
    data["target"]["comparator"] = "ideal"
    r = _solve(data)
    assert r.lower == 4 and r.result.plan.fee == 0 and r.ready
    data["target"].update(tolerance=2)
    assert _solve(data).status == "PROMISE_CONFLICT"
    data["failures"] = 2
    r = _solve(data)
    assert r.metric == "worst_exec_min" and not r.ready
    data["target"]["comparator"] = "feasible"
    r = _solve(data)
    assert r.lower == r.upper == 8 and r.result.plan.regret == F(16, 9)
    q["coverage"] = [{"kind": "direct", "need": 5}]
    assert _solve(data).status == "HARD_INFEASIBLE"
    data["work"]["states"] = 0
    assert _solve(data).status == "UNRESOLVED"
    print("prior-free failure support, 4/3 vs 4, two failed receipts charged, tolerance fee 8")


def consistency():
    hits = 0
    for states in (0, 1, None):
        for cap in (1, 4):
            data = audit_sample()
            data["work"]["states"] = states
            data["query"]["budget"]["caps"]["exec"] = cap
            for raw in ([], [0], [2]):
                bad = deepcopy(data)
                bad["hypotheses"]["rows"][1]["reads"]["S0.1.0"] = raw
                result = _solve(bad)
                assert result.status == "MISSING" and result.basis == "B2" and not result.ready
                hits += 1
            # Both fixing the conflicting row and leaving it unknown have distinct meanings.
            if cap == 1 and states is None:
                for w in data["hypotheses"]["rows"]:
                    del w["reads"]["S0.1.0"]
                assert _solve(data).ready
    invalid = 0
    for location, key, value in [
        (("device", "availability"), "keys", [["view", "UNOBSERVED"], ["view", "AVAILABLE"]]),
        (("device",), "version", True),
        (("hypotheses",), "version", 1),
        (("device",), "guaranteed", [""]),
        (("device",), "probes", [0]),
        ((), "protect", []),
        ((), "protect", ""),
        ((), "protect", False),
    ]:
        item = d = sample()
        for part in location:
            item = item[part]
        item[key] = value
        try:
            _solve(d)
        except (TypeError, ValueError):
            invalid += 1
        else:
            raise AssertionError((location, key))
    print("preflight audit/reference discrepancies", hits, "invalid declarations", invalid)


if __name__ == "__main__":
    sample_run()
    malformed()
    one_audit()
    blind()
    consistency()
