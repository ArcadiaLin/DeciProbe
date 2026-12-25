"""T119. Differential execution against full T95 and an independent synthetic ledger."""

from dataclasses import replace
from fractions import Fraction as F
from functools import partial
from itertools import product
from random import Random

from engine.calibrated_example import certified_sample, pooled_sample
from engine.running import Receipt
from engine.wire import parse
from engine.workflow import optimize
from physical import Bill, Feedback

S1 = ((), (0,), (F(1, 2),))
S2 = ((), (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
TIES = ((F(1, 2), F(1, 2), 0, 0), (0, F(1, 2), F(1, 2), 0))
SEED = 119


def _plan(doc):
    task, work = parse(doc)
    report = optimize(task, work=work)
    assert report.ready and report.board is task.board
    return report


def _fee(doc, t):
    total = 0
    prices = doc["device"]["rates"]
    for req in t.requests:
        key = req.key if req.key in prices else f"{req.kind}.{req.tier}"
        total += prices[key][len(t.requests) - 1]
    return Bill(exec=total)


def _opened(req, gate, raw):
    if not raw:
        return req.ids
    if req.kind == "S1":
        return () if raw[0] < gate.cut else req.ids
    winner = max(range(len(raw)), key=raw.__getitem__)
    if winner == 0 and raw[0] > gate.cut:
        return ()
    if 1 <= winner <= len(req.ids) and raw[0] + raw[winner] >= gate.witness:
        return (req.ids[winner - 1],)
    return req.ids


def _ledger(doc, out, compact):
    """Recompute charges, ordered debt, provisional rank and final confirmed hits."""
    q, ref = doc["query"], doc["reference"]
    budget = q["budget"]
    bands = [([axis], cap) for axis, cap in budget["caps"].items()] + budget.get("pools", [])
    assert tuple(budget["caps"]) == Bill._fields
    tie_ids = ref.get("tie_ids", [repr(tuple(x)) for x in doc["domain"]["items"]])
    threshold = F(ref["threshold"])
    known, eligible, closed, owed, seen = {}, set(), set(), set(), set()
    spent = 0
    last = None
    history = []
    for turn, r in enumerate(out.records):
        t = r.ticket
        assert t.turn == turn and t.scope == doc["domain"]["identity"]
        assert t.protocol == ref["protocol"] and t.version == doc["device"]["version"]
        assert tuple(x.key for x in t.requests) == t.wave.keys
        assert r.first == _fee(doc, t)
        hold = r.reserve[1]
        assert r.first.exec <= hold and (last is None or hold <= last)
        for amount, (axes, cap) in zip(r.reserve, bands, strict=True):
            assert amount == (hold if "exec" in axes else 0)
            assert amount + (spent if "exec" in axes else 0) <= cap
        last = hold - r.first.exec
        if r.settled_reads is None:
            assert turn + 1 == len(out.records) and out.status == "SUPPORT_FAILURE"
        else:
            assert r.receipt.ticket == t and r.receipt.feedback.bill == r.first
            spent += r.first.exec
            assert r.settled_reads == r.receipt.feedback.reads
            assert all(type(x) is F for row in r.settled_reads for x in row)
            history.append((t.wave, Feedback(r.settled_reads, r.first)))
            for req, raw in zip(t.requests, r.settled_reads, strict=True):
                assert req.key not in seen
                seen.add(req.key)
                if req.grouped:
                    assert not owed and len(t.requests) == 1
                    ids = _opened(req, t.wave.gates[0], raw)
                    closed.update(set(req.ids) - set(ids))
                    owed.update((req.tier, i) for i in ids)
                else:
                    (i,) = req.ids
                    assert i not in known and i not in closed and req.tier == ref["tier"]
                    known[i] = int(
                        raw[0] > threshold or (raw[0] == threshold and ref["tie_positive"])
                    )
                    if raw[0] >= F(q["min_score"]):
                        eligible.add(i)
                    owed.discard((req.tier, i))
        ranked = sorted(eligible, key=lambda i: (-known[i], tie_ids[i]))
        provisional = tuple(i for i in ranked if known[i] or not q["fp"])[: q["k"]]
        if compact:
            assert r.returned is r.owed is None and r.remaining_checks == len(owed)
        else:
            assert r.returned == provisional and r.owed == tuple(sorted(owed))
            assert r.remaining_checks is None
        assert not r.released
    f = out.frame
    assert f.state.history == tuple(history) and f.log.spent == Bill(exec=spent)
    assert f.log.owed == owed and f.log.closed == closed and f.eligible == eligible
    assert f.coverage == (set(known) | closed, set(known), set(known))
    if out.status == "FROZEN":
        assert not owed and not out.unresolved and not out.overspent
        assert out.spent == Bill(exec=spent)
        assert out.final.known == tuple(sorted(known.items()))
        hits = sorted((i for i in eligible if known[i]), key=tie_ids.__getitem__)
        assert out.final.returned == tuple(hits[: q["k"]])
    else:
        assert out.status == "SUPPORT_FAILURE" and out.final is None
        bill = getattr(getattr(out.records[-1].receipt, "feedback", None), "bill", None)
        actual = None if bill is None else Bill(exec=spent).add(bill)
        assert out.spent == actual
        exceed = (
            None
            if actual is None
            else any(sum(getattr(actual, k) for k in axes) > cap for axes, cap in bands)
        )
        assert out.overspent == exceed


def _compare(report, doc, bits, gates, *, draw=None, fault=None):
    def run(execute, compact=False):
        calls = []
        tickets = []

        def toss(n):
            assert draw is not None and not calls and not tickets and n == 69
            calls.append(n)
            return draw

        def observe(t):
            assert len(tickets) == t.turn
            tickets.append(t)
            reads = tuple(
                gates[r.kind, min(r.ids)] if r.grouped else (bits[r.ids[0]],) for r in t.requests
            )
            z = Receipt(t, Feedback(reads, _fee(doc, t)))
            return fault(z) if fault else z

        out = execute(observe, randbelow=toss)
        assert calls == ([] if draw is None else [69])
        assert tuple(tickets) == tuple(r.ticket for r in out.records)
        _ledger(doc, out, compact)
        return out

    normal = run(report.execute)
    static = run(report.execute_static)
    assert static.records == normal.records and static.frame == normal.frame
    assert static.final == normal.final and static == normal
    compact = run(partial(report.execute_static, compact=True), True)
    reduced = tuple(
        replace(r, owed=None, returned=None, remaining_checks=len(r.owed)) for r in normal.records
    )
    assert replace(normal, records=reduced) == compact
    if normal.final:
        assert normal._audit.audit_account is not static._audit.audit_account
    return normal


def _gates(a, b):
    return {(kind, i): raw for kind, raw in (("S1", a), ("S2", b)) for i in (0, 2)}


def paths():
    count = waves = 0
    observed = set()
    for feedback, k in product((False, True), (0, 1, None)):
        d = certified_sample(feedback=feedback)
        q = d["query"]
        q.update(k=k, fp=0, min_score=0)
        q["budget"]["pools"] = [[["exec", "audit"], q["budget"]["caps"]["exec"]]]
        d["reference"].update(tie_ids=["z", "c", "d", "a"], tie_positive=False)
        cal = d["target"]["calibration"]
        cal.update(k=k, tie_positive=False)
        if k == 0:
            for h in cal["histograms"]:
                h["missed"] = 0
        report = _plan(d)
        for bits, a, b in product(product((F(1, 2), 1), repeat=4), S1, S2):
            out = _compare(report, d, bits, _gates(a, b))
            assert out.status == "FROZEN"
            observed.update(r.reason.split("/")[0] for r in out.records)
            count += 1
            waves += len(out.records)
    assert {"trigger", "bypass", "confirm"} <= observed
    print("K=0/1/all, zero FP penalty, ties and pools", count, "paths", waves, "waves")


def ordering():
    d = certified_sample(feedback=True)
    for layout in d["device"]["layouts"]:
        layout["partitions"] = [[3, 2, 1, 0]]
    for h in d["target"]["calibration"]["histograms"]:
        i, j = h["members"]
        h["members"] = [3 - i, 3 - j]
        h["key"] = h["key"].split(".L.")[0] + f".L.{3 - i}.{3 - j}"
    report = _plan(d)
    for a, b in product(S1, S2 + TIES):
        out = _compare(report, d, (1, 1, 1, 1), _gates(a, b))
        assert out.records[0].ticket.requests[0].ids == (3, 2)
        if a == (0,):
            assert out.records[1].ticket.requests[0].ids == (1, 0)
    d = pooled_sample()
    report = _plan(d)
    amounts = set()
    for a, b in product(S2 + TIES, repeat=2):
        out = _compare(report, d, (0, 1, 1, 0), {("S2", 0): a, ("S2", 2): b})
        amounts.add(out.spent.exec)
    assert min(amounts) == 6 and max(amounts) == 26
    print("reverse visits and positions 21, pooled S2 49, spent", sorted(amounts))


def direct():
    # Force a single and a triplet, with a reference tie and a raw eligibility tie.
    for width, price in product((1, 3), (0, 2)):
        d = certified_sample()
        d["target"].pop("calibration")
        d["query"].update(k=2, min_score="1/4", coverage=[{"kind": "reference", "need": 4}])
        d["device"].update(width=width, rates={"S0.0": [price] * width})
        d["reference"].update(tie_positive=False, tie_ids=["3", "0", "1", "2"])
        d["query"]["budget"]["pools"] = [[["exec", "tune"], 4 * price]]
        report = _plan(d)
        out = _compare(report, d, (1, F(1, 2), F(1, 4), 1), {})
        assert out.spent.exec == 4 * price and out.final.returned == (3, 0)
        assert tuple(len(r.ticket.requests) for r in out.records) == (
            (1, 1, 1, 1) if width == 1 else (1, 3)
        )
    print("direct reference, width 1/3, zero tariff and pooled cap OK")


def lottery():
    d = certified_sample(feedback=True)
    d["target"].update(epsilon="1/16", randomize=True)
    report = _plan(d)
    order = list(range(69))
    Random(SEED).shuffle(order)
    for i in order:
        out = _compare(report, d, (1, 0, 0, 1), _gates((0,), S2[2]), draw=i)
        assert out.spent.exec == (12 if i < 10 else 11)
    print("seed", SEED, "private root draws", len(order), "two paths 10/59")


def faults():
    d = certified_sample()
    report = _plan(d)
    for kind, turn, reason in (
        ("lost", 1, "NO_RECEIPT"),
        ("end", 1, "NO_RECEIPT"),
        ("closed", 1, "NO_RECEIPT"),
        ("bool_turn", 1, "FOREIGN_RECEIPT"),
        ("bool_member", 0, "FOREIGN_RECEIPT"),
        ("foreign", 1, "FOREIGN_RECEIPT"),
        ("unknown", 2, "PRICE_VIOLATION"),
        ("over", 2, "PRICE_VIOLATION"),
        ("under", 2, "SETTLEMENT_MISMATCH"),
        ("axis", 1, "PRICE_VIOLATION"),
        ("arity", 1, "BAD_RECEIPT"),
        ("failure", 1, "UNSUPPORTED_READ"),
        ("bool", 0, "UNSUPPORTED_READ"),
        ("sum", 2, "UNSUPPORTED_READ"),
        ("failure", 3, "UNSUPPORTED_READ"),
    ):

        def corrupt(z, i=turn, how=kind):
            t = z.ticket
            if t.turn != i:
                return z
            if how == "lost":
                raise OSError("simulated loss")
            if how == "end":
                raise StopIteration()
            if how == "closed":
                raise EOFError()
            if how == "bool_turn":
                return Receipt(replace(t, turn=True), z.feedback)
            if how == "bool_member":
                r = t.requests[0]
                assert r.ids == (0, 1)
                req = replace(r, ids=(False, 1))
                return Receipt(replace(t, requests=(req,)), z.feedback)
            if how == "foreign":
                return Receipt(replace(t, turn=0), z.feedback)
            raw, bill = z.feedback
            bills = {
                "unknown": None,
                "over": Bill(exec=99),
                "under": Bill(exec=bill.exec - 1),
                "axis": Bill(tune=bill.exec),
            }
            if how in bills:
                bill = bills[how]
            elif how == "arity":
                raw = ()
            else:
                raw = ({"failure": (), "bool": (True,), "sum": (1, 0, 1, 0)}[how], *raw[1:])
            return Receipt(t, Feedback(raw, bill))

        out = _compare(report, d, (1, 0, 0, 1), _gates((1,), S2[2]), fault=corrupt)
        assert out.reason.split()[0] == reason and len(out.records) == turn + 1
    print("15 faults, failed-wave ledger and accepted prefix preserved")


if __name__ == "__main__":
    paths()
    ordering()
    direct()
    lottery()
    faults()
