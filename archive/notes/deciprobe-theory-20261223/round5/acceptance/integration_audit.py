"""Independent T102 integration audit. Purely synthetic data and in-memory dialogue."""

import json
import sys
from fractions import Fraction as F
from itertools import permutations, product
from pathlib import Path
from unittest.mock import patch

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.dialogue import run as interact
from engine.explain import compare_moves, plain
from engine.graph import Language
from engine.running import Receipt, Send, Stop, run
from engine.wire import parse, sample
from engine.workflow import Work, compare, optimize
from physical import Bill, Feedback, Missing, Wave
from search import Price

KEYS = tuple("S0.0." + str(i) for i in range(3))
FEES = ((4, 1), (3, 2), (2, 1))
LAYOUTS = tuple(product((0, 1), repeat=3))


def _schedules(prefix, unused, balance):
    if prefix:
        yield prefix
    for width in (1, 2):
        for choice in permutations(unused, width):
            cost = sum(FEES[i][width - 1] for i in choice)
            if cost <= balance:
                left = tuple(i for i in unused if i not in choice)
                yield from _schedules(prefix + (choice,), left, balance - cost)


def _score(schedule):
    value = cost = penalty = F(0)
    for w, bits in enumerate(LAYOUTS, 1):
        mass = F(w, 36)
        for t, batch in enumerate(schedule):
            cost += mass * sum(FEES[i][len(batch) - 1] for i in batch)
            if 2 in batch:
                penalty += mass * F(1, 8 if t else 7)
            if any(bits[i] for i in batch):
                value += mass
                break
    return value, -cost, value - cost / 12 - penalty


def _query(cap, gap):
    q = sample()
    q["library"] = {"generate": False}
    q["domain"]["items"] = [["A"], ["B"], ["C"]]
    q["query"].update(monitor=[KEYS[2]])
    q["query"]["budget"].update(
        caps={"part": 0, "exec": cap, "tune": 0, "audit": 0}, pools=[], minimize=["exec"]
    )
    prices = {k: list(fee) for k, fee in zip(KEYS, FEES, strict=True)}
    if gap == "price":
        prices[KEYS[2]].pop()
    q["device"].update(width=2, extra=[], rates=prices)
    q["hypotheses"]["rows"] = [
        {
            "mass": [str(F(w, 36))],
            "truth": list(bits),
            "reads": {k: [bits[i]] for i, k in enumerate(KEYS) if gap != "model" or i != 2},
        }
        for w, bits in enumerate(LAYOUTS, 1)
    ]
    return parse(q)[0]


def _unforced():
    comparisons = bounds = 0
    rule = Price((1,), (F(1, 12),), uses=(-F(1, 7), -F(1, 8)))
    for cap in (3, 4, 5, 6, 7, 8, 9):
        table = {path: _score(path) for path in _schedules((), (0, 1, 2), cap)}
        best = max(x[:2] for x in table.values())
        mixed = max(x[2] for x in table.values())
        for gap in (None, "price", "model"):
            task = _query(cap, gap)
            for states in (0, 1, None):
                r = optimize(task, work=Work(states))
                assert (r.lower is None or r.lower <= best[0]) and best[0] <= r.upper
                z = r.result.graph.scalar(rule)
                assert (z.lower is None or z.lower <= mixed) and mixed <= z.upper
                bounds += 2
                if gap is None and states is None:
                    full = r.result
                    assert r.status == "OPTIMAL" and r.lower == r.upper == best[0]
                    assert z.lower == z.upper == mixed
        # Only all-negative prefixes. Before the first hit, the execution path is
        # exactly an ordered schedule. A first hit can stop immediately for free.
        g = full.graph
        for s in g.nodes:
            h = s.frame.state.history
            if any(any(x[0] for x in z.reads) for a, z in h):
                continue
            prefix = tuple(tuple(KEYS.index(k) for k in a.keys) for a, z in h)
            for a, status, v in compare_moves(full, h):
                if a is None:
                    expected = table[prefix][:2]
                else:
                    required = prefix + (tuple(KEYS.index(k) for k in a.keys),)
                    expected = max(
                        m[:2] for route, m in table.items() if route[: len(required)] == required
                    )
                assert status == "OPTIMAL" and v == expected
                comparisons += 1
    print("schedule comparisons", comparisons, "cut and omission bounds", bounds)


def _universal(n, cap):
    q = sample()
    q.pop("hypotheses")
    q.pop("library")
    q["target"] = {"fixed_width_prices": True}
    q["domain"]["items"] = [[str(i)] for i in range(n)]
    q["query"].update(coverage=[], min_score="1/2", monitor=[])
    q["query"]["budget"].update(
        caps={"part": 1, "exec": cap, "tune": 0, "audit": 0}, pools=[], minimize=["exec"]
    )
    q["device"].update(extra=[], guaranteed=list(KEYS[:n]), rates={"S0.0": [3]})
    return q


def _locked():
    def step(frame):
        n = len(frame.state.history)
        if n == 0:
            assert "pad" not in frame.spec
            return Send(Wave(KEYS[:2]), "first")
        if n == 1:
            assert "pad" in frame.spec
            return Send(Wave((KEYS[2], "pad")), "last")
        return Stop()

    issues = 0
    for cap in (3, 12):
        q = _universal(3, cap)
        q["device"].update(
            width=2,
            rates={"S0.0": [10, 1], "pad": [1, 1]},
            extra=[{"key": "pad", "kind": "view", "ids": [0], "needs": [KEYS[0]]}],
        )
        try:
            task, work = parse(q)
        except (TypeError, ValueError, Missing):
            print("locked padding", cap, "rejected")
            continue
        for bits in LAYOUTS:

            def observe(ticket, bits=bits):
                reads = tuple(
                    (bits[r.ids[0]],) if r.kind == "S0" else (0,) for r in ticket.requests
                )
                return Receipt(
                    ticket, Feedback(reads, Bill(part=1, exec=1) if ticket.turn else Bill(exec=2))
                )

            x = run(task.board, step, observe)
            assert x.status == "FROZEN" and x.spent == Bill(part=1, exec=3)
            assert len(x.final.returned) == int(any(bits)) and all(
                bits[i] for i in x.final.returned
            )
        report = optimize(task, work=work)
        issue = report.status in ("PROMISE_CONFLICT", "HARD_INFEASIBLE") or (
            report.lower is not None and report.lower > 3
        )
        issues += int(issue)
        print(
            "locked padding",
            cap,
            "certified",
            report.status,
            report.lower,
            report.upper,
            "witness 3",
            "FAIL" if issue else "OK",
        )
    return issues


def _settlement():
    task, work = parse(_universal(1, 3))
    r = optimize(task, work=work)
    assert r.ready and r.lower == r.upper == 3
    issues = 0
    for paid in (3, 0, 4):
        sent = []

        def observe(paid=paid, sent=sent):
            t = json.loads(sent[-1])["dispatch"]
            assert t["bill"]["exec"] == 3
            return json.dumps(
                {
                    "ticket": t,
                    "reads": [[1]],
                    "bill": {"part": 0, "exec": paid, "tune": 0, "audit": 0},
                }
            )

        x = interact(r, observe, sent.append)
        assert x.spent == Bill(exec=paid)
        assert x.overspent == (paid > 3)
        issue = (x.status == "FROZEN") != (paid == 3)
        issues += int(issue)
        print("exact quote 3, paid", paid, x.status, "FAIL" if issue else "OK")
    return issues


def _permission():
    issues = 0
    for field, token in (("disabled", "view"), ("disabled_keys", "view")):
        for explicit in (True, False):
            q = sample()
            q["restrict"] = {field: [token] if explicit else token}
            try:
                t, w = parse(q)
                r = optimize(t, work=w)
            except (TypeError, ValueError, Missing):
                assert not explicit
                print(field, "scalar rejected")
                continue
            assert r.ready
            path = r.result.plan.parts[0][1]
            issue = token in path.policy.move.keys
            if explicit:
                assert not issue and r.lower == F(1, 2)
            else:
                issues += int(issue)
                print(field, "scalar", path.policy.move.keys, "FAIL" if issue else "OK")
    return issues


def _more():
    def rejected(fn):
        try:
            fn()
        except (TypeError, ValueError):
            return
        raise AssertionError("invalid permission or number")

    t, w = parse(sample())
    for args in (
        {"disabled": "view"},
        {"disabled": {"view": True}},
        {"disabled": ["T9"]},
        {"disabled_keys": [None]},
        {"disabled_keys": "view"},
        {"disabled_keys": [""]},
    ):
        rejected(lambda args=args: Language(**args))
    rejected(lambda: compare(t, work=w, kinds="view"))
    rejected(lambda: compare(t, work=w, keys="view"))
    data = sample()
    data["library"] = {"generate": False}
    a, b = data["hypotheses"]["rows"]
    a["mass"] = ["1e-5000"]
    rejected(lambda: parse(data))

    # Two summands with legal decimal denominators can produce a much longer exact sum.
    n = (sys.get_int_max_str_digits() or 4300) // 2 + 10
    x = 10**n
    y = x + 1

    def mass(row, v):
        return dict(row, mass=[str(v)])

    data["hypotheses"]["rows"] = [
        mass(a, F(1, 2 * x)),
        mass(a, F(1, 2 * y)),
        mass(b, F(x - 1, 2 * x)),
        mass(b, F(y - 1, 2 * y)),
    ]
    task, w = parse(data)
    report = optimize(task, work=w)
    assert report.ready
    wanted = F(1, 2 * x) + F(1, 2 * y)
    assert plain(Bill(exec=x * y))["exec"] == (
        {"integer_hex": hex(x * y)} if sys.get_int_max_str_digits() else x * y
    )
    sent = []

    def pay():
        ticket = json.loads(sent[-1])["dispatch"]
        return json.dumps({"ticket": ticket, "reads": [[ticket["turn"]]], "bill": ticket["bill"]})

    def paid():
        sent.clear()
        outcome = interact(report, pay, sent.append)
        last = json.loads(sent[-1])["execution"]
        assert outcome.status == last["status"] == "FROZEN" and len(sent) == 3
        assert last["spent"] == {"part": 1, "exec": 2, "tune": 0, "audit": 0}
        return last

    z = paid()["steps"][1]["before"]["likelihood"][0]
    if type(z) is dict:
        z = F(*(int(h, 16) for h in z["rational_hex"]))
    assert F(z) == wanted
    with patch("engine.dialogue.trace", side_effect=ValueError("optional diagnostic")):
        assert paid()["diagnostic_error"] == "ValueError"
    print("typed permissions, long rationals and final ledger on diagnostic failure OK")


if __name__ == "__main__":
    _more()
    _unforced()
    failures = _locked() + _settlement() + _permission()
    print("unexpected outcomes", failures)
    if "--strict" in sys.argv and failures:
        raise SystemExit(1)
