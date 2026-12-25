"""Round 5. End-to-end tests for family switches, unused evidence and interrupted planning."""

import json
import signal
from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from time import process_time_ns

from engine import scenarios as s
from engine.choice_gate import messages
from engine.compile_query import Capabilities
from engine.contract import Denied, State
from engine.explain import compare_moves, describe, plain, trace
from engine.graph import Language
from engine.running import Receipt
from engine.workflow import Demand, Issuance, Library, Regret, Work, compare, optimize
from generate import Layout, direct
from physical import Bill, Evidence, Feedback, Gate, Request, Wave

FULL = Work(None)


def _play(e, r, *, resolve=True):
    actual = []
    for i in range(len(e.rows)):
        run = e.play(r, i, randbelow=lambda n: 0)
        data = trace(r, run, resolve=resolve and i == 0)
        assert data["status"] == "FROZEN" and not data["owed"] and not data["overspent"]
        assert data["spent"] == sum_bills(data["steps"])
        assert all(z["incorporated"] for z in data["steps"])
        json.dumps(plain(data))
        actual.append(data)
    return actual


def sum_bills(steps):
    total = Bill()
    for step in steps:
        total = total.add(step["actual"])
    return total


def _exact(e, score, *, chosen=None):
    r = optimize(e.task, work=FULL)
    assert r.status == "OPTIMAL" and r.lower == score == r.upper
    assert r.domain == e.task.board.contract.domain.identity and r.cpu_ns >= 0
    if chosen:
        assert r.selected_named.startswith(chosen)
    json.dumps(plain(describe(r, details=True, resolve=True)))
    return r, _play(e, r)


def families():
    counts = 0
    for e, score, name in (
        (s.sparse(), -F(5, 4), "reduction/input/S2"),
        (s.sparse("direct"), -2, "fixed"),
        (s.sparse(cap=2), -2, "fixed"),
        (s.sparse(miss=True), -F(7, 5), "reduction/input/S1"),
        (s.vertical(), -5, "cascade"),
        (s.direction(), 1, "view-then-pin"),
        (s.direction(2), F(1, 2), "public-partition"),
        (s.precision(), F(1, 2), "queue/fixed"),
        (s.quota(), F(41, 50), None),
        (s.exact_reference(), 3, None),
    ):
        r, paths = _exact(e, score, chosen=name)
        counts += len(paths)
        q = e.task.board.contract.query
        if r.method == "reference":
            assert paths[0]["spent"].exec == 3 and paths[-1]["spent"].exec == 1
            continue
        # Independently price the actual results over all synthetic rows.
        u, c = F(0), F(0)
        for row, data in zip(e.rows, paths, strict=True):
            u += row.mass[0] * q.utility(row.truth, data["frozen"])
            c += row.mass[0] * q.budget.cost(data["spent"])
        predicted = describe(r)["predicted"]
        assert predicted["cost"] == (c,) and predicted["utility"] == (u,)
        if e.title == "名额替换":
            assert c == F(3, 2) and r.baseline[0][1] == (F(7, 10), -1)
            assert paths[0]["steps"][0]["provisional_after"] == (0,)
            assert paths[0]["frozen"] == (1,) and len(paths[-1]["steps"]) == 1
            t = replace(e.task, language=Language(permit=lambda f, a: not f.admission()))
            assert optimize(t, work=FULL).lower == F(7, 10)
        if e.title == "逻辑全覆盖" and score == -F(5, 4):
            assert paths[0]["unresolved"] == ()
            assert paths[0]["spent"].exec == 1 and not paths[0]["frozen"]
            assert paths[1]["steps"][0]["owed_after"] == ((0, 1),)
            assert paths[3]["spent"].exec == 3
        if name == "cascade":
            assert sorted(p["spent"].exec for p in paths) == [2] + [5] * 4 + [8] * 4
        if name == "view-then-pin":
            assert [x["frozen"] for x in paths] == [(0,), (1,)]
            assert all(x["spent"] == Bill(part=1, exec=2) for x in paths)
    print(
        "ten physical decisions", counts, "synthetic paths; quota 41/50 vs 7/10, expected cost 3/2"
    )

    for example, drop, delta in (
        (s.sparse(), ("S1", "S2"), F(3, 4)),
        (s.sparse(), ("S2",), F(3, 20)),
        (s.sparse("direct"), ("S2",), 0),
        (s.direction(), ("view",), F(1, 2)),
    ):
        out = compare(example.task, work=FULL, kinds=drop)
        assert out.selected_gain == delta and out.gain == (delta, delta)
    print("reoptimized gains 3/4 3/20 0 1/2")

    for e, status in (
        (s.precision(0), "HARD_INFEASIBLE"),
        (s.precision(1), "PROMISE_CONFLICT"),
        (s.precision(floor=F(3, 4)), "PROMISE_CONFLICT"),
    ):
        r = optimize(e.task, work=FULL)
        assert r.status == status and not r.ready
        try:
            r.execute(lambda ticket: 1 / 0)
        except Denied as exc:
            assert exc.code == "NO_DECISION"
        else:
            raise AssertionError("unexpected dispatch")
    r = optimize(s.precision().task, work=FULL)
    assert [z for a, z, _ in compare_moves(r.result) if a.keys[0].startswith("S0.0")] == [
        "PROMISE_CONFLICT"
    ] * 2


def cold():
    for mode in ("none", "shared", "extra", "reuse"):
        e = s.cold(mode)
        r = optimize(e.task, work=FULL)
        json.dumps(plain(describe(r, details=True)))
        info = messages(r.result.graph, e.task.target)
        if mode in ("none", "shared"):
            assert r.basis == "B1" and not r.ready and len(info) == 2
            assert r.result.conflict == ((F(3, 4), -2),) * 2
            assert all(v.decision.plan for v in info)
            for coin in (False, True):
                sample = s.cold(mode, risk="worst", randomize=coin)
                a, data = _exact(sample, F(1, 2))
                assert a.basis == "A3" and len(a.result.plan.parts) == 1 + coin
                assert all(d["spent"] == Bill(exec=3 - coin) for d in data)
                if coin:
                    # A pure path restriction at the root would lose half the guarantee.
                    assert max(v[0] for _, _, v in compare_moves(a.result) if v) == F(1, 2)
                    forced = tuple(
                        v[0]
                        for act, _, v in compare_moves(a.result)
                        if v and act and act.keys[0] in (direct(1, 1), direct(2, 1))
                    )
                    assert forced == (F(1, 4),) * 2
                reg = optimize(replace(e.task, target=Regret(coin)), work=FULL)
                assert reg.ready and reg.lower == reg.upper == -F(1, 4)
            t = replace(e.task, target=Demand(("utility",), "worst", True), protect="direction/1")
            protected = optimize(t, work=FULL)
            assert protected.ready and protected.lower == F(1, 4)
            assert protected.result.plan.parts[0][1].value == (F(3, 4), F(1, 4))
        else:
            assert r.basis == "A2" and r.ready and len(info) == 1 and r.selected_named == "paired"
            paths = _play(e, r)
            assert [p["frozen"] for p in paths] == [(1,), (1,), (2,), (2,)]
            expected = Bill(exec=4) if mode == "reuse" else Bill(exec=3, tune=1)
            assert all(x["spent"] == expected for x in paths)
    print("shared / extra / reuse, B1 two labels, common 1, worst 1/2, regret 1/4, protected 1/4")


def frozen():
    e = s.combined()
    r, paths = _exact(e, F(4, 5))
    assert all(p["spent"] == Bill(exec=4) and p["frozen"] == (1,) for p in paths)
    assert all(p["audit"]["spent_total"] == Bill(exec=4, audit=1) for p in paths)
    assert [p["audit"]["status"] for p in paths] == ["VIOLATED", "CERTIFIED"]
    assert r.result.valid == (F(4, 5),)
    assert type(e.task.target) is Issuance
    for limited in (False, True):
        task = replace(e.task, target=replace(e.task.target, restricted=limited))
        cut = optimize(task, work=Work(0, templates=0))
        assert cut.status == "UNRESOLVED" and not cut.ready
    target = replace(e.task.target, goal=replace(e.task.target.goal, mandatory=True))
    assert optimize(replace(e.task, target=target), work=FULL).status == "CERTIFICATE_CONFLICT"
    print("audit 4/5, spent 4+1, immutable under violation and certification")


def evidence():
    t = s.direction().task
    hyp = t.model
    source = replace(hyp.source, kind="envelope")
    blocked = replace(t, language=Language(disabled=frozenset({"view"})))
    for bounds, status in (((0, 1), "NEED_PREFERENCE_OR_SIGNAL"), ((F(1, 2), 1), "COMMON_OPTIMUM")):
        rows = tuple(replace(w, mass=()) for w in hyp.rows)
        m = replace(hyp, rows=rows, source=source, summaries=(((1, 0), *bounds),))
        task = replace(blocked, target=Demand(("utility",), "hull", False), model=m)
        assert optimize(task, work=FULL).status == status
        assert (
            optimize(replace(task, target=Demand(("utility",), "common", False)), work=FULL).status
            == "MISSING"
        )
    for job in (
        replace(t, target=None),
        replace(t, model=None),
        replace(t, board=replace(t.board, hard=False)),
        replace(t, model=replace(hyp, source=replace(hyp.source, kind="ranking"))),
        replace(t, model=replace(hyp, complete=False)),
        replace(t, model=replace(hyp, exact_prices=False)),
        replace(t, model=replace(hyp, version="other")),
        replace(t, protect="absent"),
    ):
        r = optimize(job, work=FULL)
        assert (r.basis, r.status, r.ready) == ("B2", "MISSING", False)
    seen = []

    def admit(r):
        seen.append(r.key)
        return "UNOBSERVED" if r.key == "other" else "AVAILABLE"

    locked = Request("other", "view", (0,), needs=("view",))
    view = Request("view", "view", (0, 1))
    gate = Layout("S1", 0, 2, (Gate(),), needs=("view",))
    b = Capabilities(
        "demo", (0,), 1, admit, t.board.price, True, layouts=(gate,), extra=(view, locked)
    ).bind(t.board.contract)
    f = b.frame()
    assert not f.declined and "other" not in seen and s1() not in seen
    f = b.frame(State(Evidence((("view", (1,)),))))
    assert f.declined == (("other", "UNOBSERVED"),) and s1() in f.ready
    print("moments, locked availability, eight missing input cases")


def s1():
    return "S1.0.F.0.1"


def partial():
    e = s.sparse()
    t = e.task
    key = "S2.0.L.0.1"
    rows = tuple(replace(w, reads={k: v for k, v in w.reads.items() if k != key}) for w in e.rows)
    hyp = replace(t.model, rows=rows)
    sub = replace(t, model=hyp)
    r = optimize(sub, work=FULL)
    assert r.scope == ("declared", "PREFIXES", (key,))
    assert r.status == "FEASIBLE" and r.lower == -F(7, 5) and r.upper == -1
    assert r.result.graph.start.unknown == {Wave((key,), (Gate(),)): Bill(exec=1)}
    # Complete S2 with every binary combination of none vs multi.
    exact = 0
    for mask in product((0, 1), repeat=4):
        actual = tuple(
            replace(w, reads={**w.reads, key: (1 - bit, 0, 0, bit)})
            for w, bit in zip(rows, mask, strict=True)
        )
        x = optimize(replace(t, model=replace(hyp, rows=actual)), work=FULL)
        assert r.lower <= x.lower == x.upper <= r.upper
        exact += 1
    assert optimize(t, work=FULL).lower == -F(5, 4)
    _play(e, r)

    # Without a lower bound on actual payment the quoted cap cannot be subtracted.
    def settle(f, a, z, mode):
        return t.board.quote(f, a)

    seq = replace(hyp, exact_prices=False, settle=settle)
    weak = optimize(replace(t, model=seq), work=FULL)
    assert weak.lower == r.lower and weak.upper == 0
    for value in (None, (None,), ()):
        b = replace(t.board, price=lambda st, batch, v=value: v if batch[0].key == key else (1,))
        x = optimize(replace(t, board=b), work=FULL)
        assert x.ready and x.lower == r.lower and x.upper == 0 and x.result.graph.unpriced == {key}
    b = replace(t.board, price=lambda st, batch: None)
    y = optimize(replace(t, board=b), work=FULL)
    assert y.status == "MISSING" and y.basis == "B2" and not y.ready
    for n in (0, 1, 2, 3, 6, 20, None):
        for m in (0, 2, 4, None):
            c = optimize(t, work=Work(n, offers=m))
            assert c.ready and c.lower <= -F(5, 4) <= c.upper
            if n is not None:
                assert c.result.graph.scanned <= n
            if m is not None:
                assert c.result.graph.checks <= m
    unsafe = optimize(t, work=Work(0, templates=0))
    assert unsafe.status == "UNRESOLVED" and not unsafe.ready
    print("missing S2", exact, "extensions, score [-7/5,-1], upper without realized fee 0, 28 cuts")


def interrupted():
    e = s.direction()
    t = e.task
    first = optimize(t, work=Work(None, cpu_ms=0))
    assert first.interrupted and first.status == "UNRESOLVED" and not first.ready
    # Interrupt a public offer outside the saved named program.
    if (
        hasattr(signal, "ITIMER_PROF")
        and signal.getsignal(signal.SIGPROF) == signal.SIG_DFL
        and signal.getitimer(signal.ITIMER_PROF) == (0, 0)
    ):

        def slow(f, a):
            if a.keys == ("view",):
                until = process_time_ns() + 400_000_000
                while process_time_ns() < until:
                    pass
            return True

        task = replace(
            t,
            language=Language(permit=slow),
            library=Library(programs=t.library.programs[:1], generate=False),
        )
        cut = optimize(task, work=Work(None, cpu_ms=100))
        assert cut.interrupted and cut.ready and cut.lower == F(1, 2) and cut.upper == 1
        assert cut.result.graph._sealed and cut.result.graph.scanned == 0
        assert signal.getitimer(signal.ITIMER_PROF) == (0, 0)
        assert signal.getsignal(signal.SIGPROF) == signal.SIG_DFL
        _play(e, cut)
        # Second baseline consumes the slice before exploration even starts.
        slow_seed = replace(task, library=t.library)
        cut = optimize(slow_seed, work=Work(None, cpu_ms=100))
        assert cut.interrupted and cut.ready and cut.lower == F(1, 2)
        assert tuple(cut.result.graph.programs) == ("public-partition",)
        _play(e, cut)
        no_early = optimize(
            replace(slow_seed, protect="view-then-pin"), work=Work(None, cpu_ms=100)
        )
        assert no_early.interrupted and not no_early.ready
    r = optimize(t, work=FULL)

    def foreign(ticket):
        assert ticket.turn == 0
        return Receipt(ticket, Feedback(((2,),), Bill(part=1)))

    stopped = r.execute(foreign)
    assert stopped.status == "SUPPORT_FAILURE" and stopped.spent == Bill(part=1)
    assert not trace(r, stopped)["steps"][0]["incorporated"] and len(stopped.records) == 1
    print("CPU cutoff, checkpoint separation and unsupported receipt OK")


if __name__ == "__main__":
    families()
    cold()
    frozen()
    evidence()
    partial()
    interrupted()
