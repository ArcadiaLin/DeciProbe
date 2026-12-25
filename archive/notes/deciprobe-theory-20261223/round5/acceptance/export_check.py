"""Only generated data. No source snapshot or test registry is opened."""

import json
import math
import subprocess
import sys
from copy import deepcopy
from fractions import Fraction as F
from itertools import product

from engine.calibrated_example import pooled_sample
from engine.calibration_export import export, sample
from engine.contract import Denied
from engine.portable import _threshold
from engine.running import canonical
from engine.wire import parse
from engine.workflow import optimize
from physical import Feedback, Missing, Wave

from .wire_check import call


def send(rows):
    return export(map(json.dumps, rows))


def fail(rows):
    try:
        send(rows)
    except (ValueError, TypeError, Denied, KeyError, Missing):
        return 1
    raise AssertionError("invalid calibration input accepted")


def short(n=1):
    it = sample()
    h = next(it)
    h["units"] = h["units"][:n]
    return [h] + [deepcopy(next(it)) for _ in range(n)]


def groups(q):
    return q["target"]["calibration"]["cohorts"]


def pipeline():
    cmd = [sys.executable, "-B", "-E", "-m", "engine.calibration_export"]
    source = subprocess.check_output(cmd + ["--sample"])
    public = subprocess.check_output(cmd, input=source)
    assert len(source.splitlines()) == 257 and len(public.splitlines()) == 1
    assert json.loads(public) == pooled_sample() == send(sample())
    assert b"source-g" not in public and b'units":[' not in public.split(b'"target"')[-1]
    answer = json.loads(call(["plan", "--details"], stdin=public.decode()))["planning"]
    assert answer["ready"] and answer["method"] == "certified"
    assert answer["model"]["registered"] == 1
    # A malformed line must not leave stdout with a prefix result or echo identifiers.
    for suffix in (b"", b"\n", b"not-json-secret", b'{"gate":[0.0]}', b'{"x":1,"x":2}'):
        proc = subprocess.run(
            cmd, input=source.rsplit(b"\n", 2)[0] + b"\n" + suffix, capture_output=True, check=False
        )
        assert proc.returncode == 2 and not proc.stdout
        assert proc.stderr == b'{"error":"INVALID_PAIRED_CALIBRATION"}\n'
    print("256 cal units -> 5 cells -> 2 target groups, plan", answer["status"], answer["upper"])


def filters():
    rows = short(2)
    errors = 0
    for field, value in (
        ("split", "test"),
        ("snapshot", "stale"),
        ("scope", "other"),
        ("protocol", "mismatch"),
        ("tier", False),
        ("tier", 2),
        ("kind", "S1"),
        ("cohort", "leak"),
        ("request", "other"),
        ("members", ["0-b", "0-a"]),
        ("gate", None),
        ("gate", [2, -1, 0, 0]),
        ("gate", [0, 1, 0]),
        ("gate", [0, "3/4", 0, 0]),
        ("gate", [True, 0, 0, 0]),
        ("s0", []),
        ("s0", [["0-b", 0], ["0-a", 0]]),
        ("s0", [["0-a", 0], ["0-a", 0]]),
        ("s0", [["0-a", None], ["0-b", 0]]),
        ("s0", [["0-a", False], ["0-b", 0]]),
        ("s0", [["0-a", "4/3"], ["0-b", 0]]),
        ("gold", 0),
    ):
        z = deepcopy(rows)
        z[1][field] = value
        errors += fail(z)
    errors += fail(rows[:-1]) + fail([*rows, rows[1]]) + fail([rows[0], rows[2], rows[1]])
    for key, value in (("request", "source-g0"), ("members", ["0-b", "0-a"])):
        z = deepcopy(rows)
        z[0]["units"][1][key] = z[2][key] = value
        z[2]["s0"] = [[m, 0] for m in z[2]["members"]]
        errors += fail(z)
    for change in ("source", "source_law", "target", "prior", "fixed", "extra", "empty", "miss"):
        z = deepcopy(rows)
        q = z[0]["query"]
        cal = q["target"]["calibration"]
        if change == "source":
            cal["source"]["scope"] = "foreign"
        elif change == "source_law":
            cal["source"]["kind"] = "ranking"
        elif change == "target":
            groups(q)[0]["targets"][0]["members"].reverse()
        elif change == "prior":
            q["hypotheses"] = {}
        elif change == "fixed":
            cal["fixed"] = False
        elif change == "extra":
            q["work"]["oracle"] = True
        elif change == "empty":
            z[0]["units"].clear()
            z = z[:1]
        else:
            groups(q)[0]["cells"] = groups(pooled_sample())[0]["cells"]
        errors += fail(z)
    print(
        "registration, split, key, order, width or readout refused", errors, "plus 5 CLI failures"
    )


def pairs():
    rows = short()
    q, u = rows[0]["query"], rows[0]["units"][0]
    c = groups(q)[0]
    b = deepcopy(c)
    b["name"] = "second-cut"
    b["targets"] = [c["targets"].pop()]
    groups(q).append(b)
    rows[0]["units"].append(dict(u, cohort=b["name"]))
    rows.append(dict(rows[1], cohort=b["name"]))
    assert [g["cells"][0]["frequency"] for g in groups(send(rows))] == [1, 1]
    z = deepcopy(rows)
    z[2]["gate"] = []
    fail(z)
    z = deepcopy(rows)
    z[2]["s0"] = [["0-a", 1], ["0-b", 0]]
    fail(z)
    # Setting a second gate on a previously acquired group is legal only if
    # the classification was registered in advance and preserves its raw reply.
    b["gate"] = ["1", "1"]
    q["device"]["layouts"][0]["gates"].append(b["gate"])
    assert [g["cells"][0]["branch"] for g in groups(send(rows))] == ["closed", "full"]
    z = deepcopy(rows)
    z[0]["units"][1]["members"] = ["new", "other"]
    z[2]["members"] = ["new", "other"]
    z[2]["s0"] = [["new", 1], ["other", 0]]
    fail(z)
    print("shared frozen reads across two registered gates, 3 cache mismatches rejected")


def thresholds():
    checks = 0
    for kind, tie, gate in product(("S1", "S2"), (True, False), (0, 1, None)):
        rows = short()
        d, row = rows[0]["query"], rows[1]
        c = groups(d)[0]
        d["target"]["calibration"]["tie_positive"] = d["reference"]["tie_positive"] = tie
        d["device"]["layouts"][0]["kind"] = c["kind"] = row["kind"] = kind
        for dest in c["targets"]:
            dest["key"] = dest["key"].replace("S2", kind)
        row["gate"] = [] if gate is None else [gate] if kind == "S1" else [1 - gate, gate, 0, 0]
        row["s0"] = [["0-a", "1/2"], ["0-b", 0]]
        (cell,) = groups(send(rows))[0]["cells"]
        branch = "closed" if gate == 0 else "full" if not gate or kind == "S1" else 0
        assert (cell["branch"], cell["positives"], cell["confirmed"]) == (
            branch,
            int(tie),
            int(tie and gate != 0),
        )
        checks += 1
    rows = short()
    q, r = rows[0]["query"], rows[1]
    # A binary64 rounded sum reaches the cut despite falling short as a rational.
    cut = [str(F(0.9)), str(_threshold(0.95))]
    v = (F(0.2), F(math.nextafter(0.75, 0.0)), F(), F(0.05))
    assert v[0] + v[1] < F(0.95) and float(v[0]) + float(v[1]) == 0.95
    r["gate"] = list(map(str, v))
    groups(q)[0]["gate"] = cut
    q["device"]["layouts"][0]["gates"] = [cut]
    assert fail(rows)
    q["device"]["choice_error"] = "1/10000000000"
    doc = send(rows)
    assert groups(doc)[0]["cells"][0]["branch"] == 0
    t, w = parse(doc)
    report = optimize(t, work=w)
    assert report.ready
    f = report.board.frame()
    k = groups(doc)[0]["targets"][0]["key"]
    a = Wave((k,), f.spec[k].gates)
    receipt = Feedback((v,), t.board.quote(f, a))
    assert canonical(t.board, f, a, receipt) == receipt
    assert a.gates[0].expand("S2", f.spec[k].ids, v) == (0,)
    for err in (-1, True, 1, "3/2"):
        q["device"]["choice_error"] = err
        assert fail(rows)
    print("threshold, tie, paid failure branches", checks, "binary64 cut and explicit tolerance OK")


if __name__ == "__main__":
    pipeline()
    filters()
    pairs()
    thresholds()
