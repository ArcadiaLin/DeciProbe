"""T119. Construct a large fixed table and verify a compact paid trajectory."""

import argparse
import json
from dataclasses import replace
from time import process_time_ns

from engine.calibrated_example import pooled_sample
from engine.contract import Denied
from engine.dialogue import run
from engine.explain import trace
from engine.running import Receipt
from engine.wire import parse
from engine.workflow import optimize
from physical import Bill, Feedback


def table(n):
    d = pooled_sample()
    scope = "synthetic/shared-class/" + str(n)
    d["domain"].update(identity=scope, items=[[str(j // 2), str(j)] for j in range(n)])
    d["query"].update(k=None, coverage=[{"kind": "logical", "need": n}])
    d["query"]["budget"].update(
        caps={"part": 0, "exec": 13 * n // 2, "tune": 0, "audit": 0},
        pools=[[["part", "exec"], 13 * n // 2]],
    )
    d["device"].update(
        guaranteed=[f"S0.0.{i}" for i in range(n)], rates={"S0.0": [6, 5], "S2.0": [3]}
    )
    d["target"].update(epsilon=n // 10, feedback=False)
    cal = d["target"]["calibration"]
    cal["source"]["scope"] = scope
    cal["cohorts"][0].update(
        targets=[
            {"key": f"S2.0.L.{j}.{j + 1}", "members": [j, j + 1], "tv": 0} for j in range(0, n, 2)
        ],
        basis="synthetic conditional transfer law for every position, identical paired probabilities",
    )
    d["work"] = {"states": 0}
    return d


def response(ticket):
    costs = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1), ()
    raw = []
    width = len(ticket.requests)
    for r in ticket.requests:
        if r.kind == "S2":
            raw.append(costs[(r.ids[0] // 2) % 4])
            fee = 3
        else:
            raw.append((int(r.ids[0] % 2 == 0),))
            fee = 6 if width == 1 else 10
    return Receipt(ticket, Feedback(tuple(raw), Bill(exec=fee)))


def large(timed):
    n = 10_000
    start = process_time_ns()
    task, w = parse(table(n))
    t1 = process_time_ns()
    r = optimize(task, work=w)
    t2 = process_time_ns()
    assert r.can_stream and r.status == "OPTIMAL" and r.lower == r.upper < r.baseline == 50_000
    assert r.result.choice.generated == 0
    z = r.execute_static(response, compact=True)
    t3 = process_time_ns()
    assert z.final and not z.overspent and not z.unresolved and z.spent.exec == 47_500
    assert len(z.final.known) == 6250 and len(z.final.returned) == 3750
    assert len(z.frame.log.closed) == 3750 and len(z.records) == 8750
    # Independent replay of the compact trace, including all failure paths in the fixture.
    data = trace(r, z)
    assert data["trace_mode"] == "compact"
    paid = 0
    locked = set()
    hits = set()
    for i, step in enumerate(data["steps"]):
        assert step["turn"] == i and step["settled_reads"]
        assert step["provisional_after"] is None and step["owed_after"] is None
        holds = step["reserve"]
        assert holds[1] == holds[-1] and 47500 - paid <= holds[1] <= 65000 - paid
        paid += step["actual"].exec
        for key, ids, raw in zip(
            step["action"]["keys"], step["members"], step["settled_reads"], strict=True
        ):
            if key.startswith("S2."):
                assert not locked
                if not raw or raw[-1] == 1:
                    locked.update(ids)
                elif raw[1] == 1:
                    locked.add(ids[0])
            else:
                locked.remove(ids[0])
                if raw[0]:
                    hits.add(ids[0])
        assert len(locked) == step["remaining_checks"]
    assert not locked and paid == z.spent.exec
    assert z.final.returned == tuple(sorted(hits, key=task.board.contract.tie_ids.__getitem__))
    t4 = process_time_ns()
    print("items", n, "waves", len(z.records), "reserve", 65000, "paid", paid, "frozen", len(hits))
    print("primary certificate", r.upper, "loss", r.result.loss, "segments", len(r.result.segments))
    if timed:
        print(
            "CPU ms input / plan / validate+run / trace+checks",
            *(round((a - b) / 1e6, 2) for a, b in ((t1, start), (t2, t1), (t3, t2), (t4, t3))),
        )


def integrity():
    d = pooled_sample()
    task, w = parse(d)
    d["device"]["availability"]["default"] = "TOO_LONG"
    d["device"]["rates"]["S2.0"] = [500]
    report = optimize(task, work=w)
    assert report.can_stream

    def by_tariff(t):
        x = response(t)
        fee = sum(task.board.price(None, t.requests))
        return Receipt(t, Feedback(x.feedback.reads, Bill(exec=fee)))

    full = report.execute(by_tariff)
    compact = report.execute_static(by_tariff, compact=True)
    assert compact.final and (full.final, full.spent, full.frame) == (
        compact.final,
        compact.spent,
        compact.frame,
    )
    for key in ("price", "offers", "shape"):
        original = getattr(task.board, key)

        def wrapper(*args, original=original):
            return original(*args)

        b = replace(task.board, **{key: wrapper})
        r = optimize(replace(task, board=b), work=w)
        assert r.ready and not r.can_stream
        try:
            r.execute_static(lambda _: 1 / 0)
        except Denied as exc:
            assert exc.code == "STATIC_TABLE_REQUIRED"
        else:
            raise AssertionError("mutable service accepted")
    lines = []

    def receive():
        t = lines[-1]["dispatch"]
        return json.dumps({"ticket": t, "bill": t["bill"], "reads": [[1, 0, 0, 0]]})

    run(report, receive, lambda x: lines.append(json.loads(x)), compact=True)
    last = lines[-1]["execution"]
    assert last["trace_mode"] == "compact" and last["status"] == "FROZEN"
    assert last["spent"]["exec"] == 6 and len(last["steps"]) == 2
    print("sealed service, 3 replaced callbacks refused, two compact wire tickets")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--time", action="store_true")
    args = ap.parse_args()
    integrity()
    large(args.time)
