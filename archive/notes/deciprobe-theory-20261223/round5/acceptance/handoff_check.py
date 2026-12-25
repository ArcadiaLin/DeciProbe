"""End-to-end handoff checks on every synthetic CLI case. No external backend."""

import json
from collections import Counter
from fractions import Fraction as F
from itertools import product
from random import Random

from engine.contract import Denied, State
from engine.explain import describe, plain, trace
from engine.scenarios import CASES
from engine.workflow import Work, optimize
from physical import Bill

# Published primary values. Finite cost objectives use the negative sign.
OPTIMA = {
    "batch": F(3, 4),
    "calibrated": F(19045, 2048),
    "conditional": F(42269, 4096),
    "wide": 1,
    "paired": F(3, 4),
    "serial": F(53, 8),
    "recall": F(5, 8),
    "single": F(1, 2),
    "adaptive": F(3, 4),
    "sparse": -F(5, 4),
    "direct": -2,
    "upgrade": -5,
    "partition": 1,
    "quality": F(1, 2),
    "quota": F(41, 50),
    "worst": F(1, 2),
    "audit": F(4, 5),
    "reference": 3,
}
WORK = (Work(0), Work(1), Work(None, cpu_ms=0), Work(None))
SEEDS = (0, 95)


def wire(data):
    return json.loads(json.dumps(plain(data), allow_nan=False))


def unavailable(report):
    touched = []

    def forbidden(ticket):
        touched.append(ticket)
        raise AssertionError(f"unapproved backend call {ticket}")

    try:
        report.execute(forbidden)
    except Denied as error:
        assert not touched and error.code == "NO_DECISION"
    else:
        raise AssertionError("execution accepted without a plan")


def plans(name, example, counts):
    reports = [optimize(example.task, work=w) for w in WORK]
    full = reports[-1]
    if name in OPTIMA:
        assert full.ready and full.status == "OPTIMAL"
        assert full.lower == full.upper == OPTIMA[name], name
    elif name == "drift":
        assert (full.ready, full.basis, full.status) == (False, "B1", "NEED_PREFERENCE_OR_SIGNAL")
    else:
        assert name == "tune" and full.ready and full.status == "COMMON_OPTIMUM"
        assert describe(full)["predicted"]["utility"] == (1, 1)

    for w, report in zip(WORK, reports, strict=True):
        info = wire(describe(report, details=True))
        assert (info["ready"], info["status"]) == (report.ready, report.status)
        counts["reports"] += 1
        assert report.interrupted == (w.cpu_ms == 0)
        if report.interrupted:
            assert not report.ready and report.status == "UNRESOLVED"
            assert "CPU_LIMIT" in report.reason
            counts["interruptions"] += 1
        if name in OPTIMA and (
            report.ready or report.lower is not None or report.upper is not None
        ):
            assert report.metric == full.metric
            assert report.lower <= full.lower == full.upper <= report.upper, (name, w)
            if report.status == "OPTIMAL":
                assert report.lower == report.upper
            counts["bounds"] += 1
        if report.ready:
            assert full.ready
            assert report.status in {"OPTIMAL", "COMMON_OPTIMUM", "FEASIBLE"}
            counts["ready"] += 1
            yield report
        else:
            unavailable(report)
            counts["denied"] += 1


def limits(budget):
    yield from (((account,), cap) for account, cap in budget.caps._asdict().items())
    yield from budget.pools
    if budget.earmark is not None:
        total, tune = budget.earmark
        yield ("exec", "tune"), total
        yield ("tune",), tune


def charge(bill, axes):
    return sum(getattr(bill, a) for a in axes)


def decision(seen, history, move, counts):
    # One table per report and seed. Neither row number nor hidden truth enters the key.
    if history in seen:
        assert seen[history] == move
        counts["matches"] += 1
    else:
        seen[history] = move


def check_paid(example, rows, contract, outcome, data, seen, counts):
    budget = contract.query.budget
    cap = tuple(limits(budget))
    spent = Bill()
    history = ()
    known = {}
    paid_direct = set()
    eligible = set()
    for turn, (step, record) in enumerate(zip(data["steps"], outcome.records, strict=True)):
        t = record.ticket
        stage = step.get("stage")
        if stage is None:
            i, offset, device = 0, 0, example.task.board
        else:
            sections = example.task.sections
            i, offset, device = (
                stage,
                sections[stage - 1].end if stage else 0,
                sections[stage].device,
            )
            assert (t.stage, t.offset, t.local_scope) == (i, offset, sections[i].identity)
            assert step["members"] == tuple(tuple(offset + j for j in r.ids) for r in t.requests)
        assert t.turn == step["turn"] == turn and record.receipt.ticket == t
        assert step["action"]["keys"] == t.wave.keys == tuple(r.key for r in t.requests)
        assert step["action"]["gates"] == tuple((g.cut, g.witness) for g in t.wave.gates)
        assert step["incorporated"] and step["reserve"] == record.reserve
        decision(seen, history, (t, step["first"], step["reserve"]), counts)
        reads = tuple(rows[i].reads[k] for k in t.wave.keys)
        assert reads == step["settled_reads"] == record.receipt.feedback.reads
        # All CASES use stationary batch tariffs. Rebill each original request by account.
        fees = device.price(State(), t.requests)
        amounts = dict.fromkeys(Bill._fields, 0)
        for r, raw, fee in zip(t.requests, reads, fees, strict=True):
            assert type(fee) is int and fee >= 0
            amounts[r.account] += fee
            if r.kind == "S0" and raw:
                member = offset + r.ids[0]
                paid_direct.add(member)
                if r.tier >= contract.query.min_tier and raw[0] >= contract.query.min_score:
                    eligible.add(member)
                if r.tier == contract.ref:
                    known[member] = int(
                        raw[0] > contract.threshold
                        or (raw[0] == contract.threshold and contract.tie_positive)
                    )
        paid = Bill(**amounts)
        assert paid == step["first"] == step["actual"] == record.receipt.feedback.bill
        for (axes, ceiling), reserve in zip(cap, step["reserve"], strict=True):
            # Every unexecuted suffix on this path must fit the pre-dispatch reservation.
            before = charge(spent, axes)
            hold = budget.hold if "audit" in axes else 0
            assert charge(data["spent"], axes) - before <= reserve <= ceiling - before - hold
        spent = Bill(*(a + b for a, b in zip(spent, paid, strict=True)))
        history += ((stage, t.wave, reads, paid),)
        counts["waves"] += 1
    assert spent == data["spent"] == outcome.spent
    assert not data.get("owed") and not spent.audit
    for axes, ceiling in cap:
        assert charge(spent, axes) + (budget.hold if "audit" in axes else 0) <= ceiling
    assert set(data["frozen"]) <= eligible
    universe = set(range(contract.n))
    coverage = {
        "logical": universe.difference(data["unresolved"]),
        "direct": paid_direct,
        "reference": set(known),
    }
    for clause in contract.query.coverage:
        scope = universe if clause.scope is None else set(clause.scope)
        assert len(coverage[clause.kind] & scope) >= clause.need
    assert dict(outcome.final.known) == known
    decision(seen, history, ("freeze", data["frozen"], data["quality"]), counts)
    return known


def score(q, truth, returned):
    positives = sum(truth)
    possible = positives if q.k is None else min(q.k, positives)
    hits = sum(truth[i] for i in returned)
    utility = hits * q.tp - (len(returned) - hits) * q.fp - (possible - hits) * q.fn
    return utility, possible * q.tp - utility


def frozen_quality(q, truth, known, data, counts):
    returned = data["frozen"]
    assert len(set(returned)) == len(returned) <= (len(truth) if q.k is None else q.k)
    assert all(0 <= i < len(truth) for i in returned)
    assert all(truth[i] == bit for i, bit in known.items())
    actual = score(q, truth, returned)
    # Recompute sharp intervals from paid reference bits only, without the audit labels.
    scores = [
        score(q, y, returned)
        for y in product((0, 1), repeat=len(truth))
        if all(y[i] == bit for i, bit in known.items())
    ]
    for j, key in enumerate(("utility_interval", "reference_regret_interval")):
        lo, hi = data["quality"][key]
        assert lo <= actual[j] <= hi
        assert (lo, hi) == (min(s[j] for s in scores), max(s[j] for s in scores))
    counts["completions"] += len(scores)
    return actual[1]


def audit(task, run, data, truth, regret, counts):
    summary = data["audit"]
    terms = task.target.terms
    budget = task.board.contract.query.budget
    assert not summary["overspent"] and summary["purchases"] == len(run.records) == 1
    total = data["spent"]
    for turn, (ticket, receipt) in enumerate(run.records):
        assert ticket.turn == turn and receipt.ticket == ticket
        assert ticket.frozen == run.outcome.final and ticket.frozen.returned == data["frozen"]
        (i,) = ticket.request.ids
        assert i in terms.ids and i not in dict(ticket.frozen.known)
        assert ticket.inside == (i in data["frozen"]) and receipt.bit == truth[i]
        assert ticket.reserve == receipt.fee == terms.fees[int(not ticket.inside)]
        total = total._replace(audit=total.audit + receipt.fee)
        assert all(charge(total, axes) <= ceiling for axes, ceiling in limits(budget))
    assert total == summary["spent_total"] == run.spent and total.audit == budget.hold
    assert summary["lower"] == summary["upper"] == regret
    assert summary["status"] == ("CERTIFIED" if regret <= terms.epsilon else "VIOLATED")
    counts[summary["status"]] += 1


def replay(example, report, counts):
    grouped = report.method in ("serial", "linked")
    c = example.task.contract if grouped else example.task.board.contract
    for seed in SEEDS:
        seen = {}
        for index in range(len(example.rows)):
            run = example.play(report, index, randbelow=Random(seed).randrange)
            data = trace(report, run)
            assert wire(data)["status"] == "FROZEN" and data["overspent"] is False
            outcome = run.outcome if report.method == "issuance" else run
            assert outcome.final.returned == data["frozen"]
            # Only after freeze may the checker inspect the synthetic realization.
            row = example.rows[index]
            rows = row if grouped else (row,)
            known = check_paid(example, rows, c, outcome, data, seen, counts)
            truth = tuple(bit for part in rows for bit in part.truth)
            assert len(truth) == c.n
            regret = frozen_quality(c.query, truth, known, data, counts)
            if report.method == "issuance":
                audit(example.task, run, data, truth, regret, counts)
            counts["paths"] += 1


def main():
    counts = Counter()
    assert set(CASES) == set(OPTIMA) | {"drift", "tune"}
    for name, build in CASES.items():
        example = build()
        for report in plans(name, example, counts):
            replay(example, report, counts)
    assert counts["ready"] + counts["denied"] == len(CASES) * len(WORK)
    print(
        f"{len(CASES)} synthetic cases, {counts['reports']} reports, {counts['bounds']} scalar bounds"
    )
    print(
        f"{counts['interruptions']} CPU interruptions, {counts['denied']} rejected dispatches, {counts['ready']} executable plans"
    )
    print(
        f"seeds {SEEDS}, {counts['paths']} freezes, {counts['waves']} waves, {counts['matches']} repeated prefixes"
    )
    print(
        f"{counts['completions']} reference completions, audits {counts['CERTIFIED']} certified and {counts['VIOLATED']} violated"
    )


if __name__ == "__main__":
    main()
