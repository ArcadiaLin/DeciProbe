"""T95. Closed-form trace oracle plus adversarial resource and visibility checks."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

from certification import Look
from engine.guards import Stock, protect
from engine.plans import after, cascade, fixed, menu, obligations, partition, reduction, waves
from engine.running import Receipt, Send, Stop, run
from engine.synthetic import BAND, GATE, S1, S2, tiny, unit_backend
from generate import Registry, direct
from physical import Bill, Budget, Count, Feedback, Query, Request, Wave
from search import Illegal

IDS = (0, 1, 2)


def calls(out):
    return tuple(r.ticket.wave.keys for r in out.records)


def must_freeze(out, expected, cost, answer):
    assert out.status == "FROZEN", out.reason
    assert calls(out) == expected, (calls(out), expected)
    assert out.spent == Bill(exec=cost)
    assert out.final.returned == answer, (out.final, answer)
    assert not out.frame.log.owed and not out.frame.missing and not out.overspent
    used = 0
    for i, r in enumerate(out.records):
        assert r.ticket.turn == i
        assert r.receipt.ticket == r.ticket
        assert used + r.reserve[1] <= out.frame.contract.query.budget.caps.exec
        used += r.receipt.feedback.bill.exec
    assert used == cost


def programs():
    # Independent comparison: build the complete request list analytically for
    # these specific controls without invoking the implementation's generator.
    n = 0
    for width, kind in product((1, 2), ("logical", "direct")):
        b = tiny(kind, width=width)
        f = b.frame()
        operators = dict(menu(f, bands=((0, 1, BAND),)))
        assert len(operators) == (6 if kind == "logical" else 8)
        low = tuple(direct(i, 0) for i in IDS)
        high = tuple(direct(i, 1) for i in IDS)
        for xs in product((0, F(1, 4), F(1, 3), F(3, 4)), repeat=3):
            for ys in product((0, 1), repeat=3):
                raw = {**dict(zip(low, xs)), **dict(zip(high, ys))}
                obs = unit_backend(lambda k, table=raw: (table[k],))
                for use_band in (False, True):
                    mask = sorted(
                        (i for i, x in enumerate(xs) if use_band and F(1, 4) <= x < F(3, 4)),
                        key=lambda i: (abs(xs[i] - F(1, 3)), i),
                    )
                    p = tuple(ys[i] if i in mask else xs[i] for i in IDS)
                    returned = tuple(
                        sorted((i for i in IDS if 3 * p[i] >= 1), key=lambda i: (-p[i], i))
                    )
                    expected = tuple(
                        seq[j : j + width]
                        for seq in (low, tuple(high[i] for i in mask))
                        for j in range(0, len(seq), width)
                    )
                    op = cascade(0, 1, IDS, BAND) if use_band else fixed(0, IDS)
                    must_freeze(run(b, op, obs), expected, 3 + 2 * len(mask), returned)
                    n += 1
            for gate_key, signal, required in (
                (S1, (0,), ()),
                (S1, (F(1, 2),), (0, 1)),
                (S1, (), (0, 1)),
                (S2, (1, 0, 0, 0), ()),
                (S2, (F(1, 2), F(1, 2), 0, 0), (0, 1)),
                (S2, (F(1, 4), 0, F(1, 2), F(1, 4)), (1,)),
                (S2, (), (0, 1)),
            ):
                table = {k: (v,) for k, v in zip(low, xs)}
                table[gate_key] = signal
                op = reduction(IDS, 0, ((gate_key, GATE),), complete_direct=kind == "direct")
                tail = tuple(i for i in IDS if i == 2 or (kind == "direct" and i not in required))
                expected = ((gate_key,),) + tuple(
                    tuple(low[i] for i in seq[j : j + width])
                    for seq in (required, tail)
                    for j in range(0, len(seq), width)
                )
                eligible = [i for i in required + tail if xs[i] >= F(1, 3)]
                answer = tuple(sorted(eligible, key=lambda i: (-xs[i], i)))
                must_freeze(
                    run(b, op, unit_backend(table.__getitem__)),
                    expected,
                    1 + len(tail) + len(required),
                    answer,
                )
                n += 1
    return n


def timeline():
    b = tiny(None, width=1, k=1)
    signal = lambda k: (F(1, 2),)
    a, t, v = (
        run(b, p, unit_backend(signal))
        for p in (
            fixed(0, IDS),
            cascade(0, 1, IDS, BAND),
            cascade(0, 1, IDS, BAND, interleave=True),
        )
    )
    assert calls(a) == (("S0.0.0",),)
    assert calls(t)[1] == ("S0.0.1",) and calls(v)[1] == ("S0.1.0",)
    assert t.spent.exec == v.spent.exec == 9
    assert t.final.returned == v.final.returned == (0,)
    assert t.frame.valid == v.frame.valid
    # Full direct coverage is still due at K=0.
    zero = tiny("direct", k=0)
    strict = run(zero, fixed(0, IDS), unit_backend(signal))
    assert strict.status == "REFUSED" and not strict.records
    filled = run(zero, fixed(0, IDS), unit_backend(signal), repair=True)
    assert not filled.final.returned and len(filled.frame.valid) == 3
    assert all(r.reason.startswith("FALLBACK") for r in filled.records)

    # A logical closure cannot erase a previous, valid direct positive.
    def close(f):
        if not f.log.paid:
            return Wave(("S0.0.1",))
        if S1 not in f.state.paid:
            return Wave((S1,), (GATE,))
        return Stop()

    out = run(tiny("logical", n=2), close, unit_backend(lambda k: (int(k != S1),)))
    must_freeze(out, (("S0.0.1",), (S1,)), 2, (1,))
    assert out.frame.coverage == (frozenset({0, 1}), frozenset({1}), frozenset())
    blocked = run(tiny("direct", n=2), close, unit_backend(lambda k: (int(k != S1),)))
    assert blocked.status == "REFUSED" and blocked.reason == "INSUFFICIENT_COVERAGE"
    # Harder eligibility than direct coverage.
    q = Query(Budget(Bill(exec=4)), 1, (Count("direct", 2),), min_tier=1)
    r = run(tiny(n=2, query=q), fixed(0, (0, 1)), unit_backend(signal))
    assert not r.final.returned and len(r.frame.coverage[1]) == 2


def resources():
    b = tiny(n=2, cap=3)
    op = reduction((0, 1), 0, ((S1, GATE),))
    group = Wave((S1,), (GATE,))
    assert protect(b, b.frame(), group).total == Bill(exec=3)
    for sig in ((0,), (1,), ()):
        obs = unit_backend(lambda k, s=sig: s if k == S1 else (1,))
        out = run(b, op, obs)
        assert out.status == "FROZEN" and out.spent.exec == (1 if sig == (0,) else 3)
        assert out.records[0].reserve[1] == 3
        denied = run(tiny(n=2, cap=2), op, obs)
        assert not denied.records and denied.reason.startswith("COMPLETION_CAP")
    assert run(tiny(n=2, good=False), op, obs).reason.startswith("UNPROVEN_VERIFICATION")
    assert run(replace(b, hard=False), op, obs).reason == "NO_COST_GUARANTEE"
    assert run(b, lambda f: Send(group, "bad", ()), obs).reason == "INCOMPLETE_SUFFIX"
    repaired = run(b, lambda f: group if not f.log.paid else Stop(), obs, repair=True)
    assert repaired.spent.exec == 3 and repaired.records[-1].reason == "FALLBACK/UNPAID_OBLIGATION"
    bad = run(b, op, unit_backend(lambda k: (0,), charge=lambda t: Bill(exec=4)))
    assert bad.status == "SUPPORT_FAILURE" and bad.spent.exec == 4 and bad.overspent
    assert len(bad.records) == 1 and not bad.final and not bad.frame.log.paid
    wrong = run(
        b, op, lambda t: Receipt(replace(t, scope="stale"), Feedback(((1,),), Bill(exec=1)))
    )
    assert wrong.reason == "FOREIGN_RECEIPT" and wrong.spent.exec == 1
    invalid = run(b, fixed(0, (0, 1)), unit_backend(lambda k: ()))
    assert invalid.reason.startswith("UNSUPPORTED_READ") and invalid.spent.exec == 2
    m = tiny(n=1, cap=3, width=1)
    stock = m.offers(None)
    m = replace(m, offers=lambda s: replace(stock, guaranteed=frozenset(("S0.1.0",))))
    r = run(m, fixed(0, (0,)), unit_backend(lambda k: () if k == "S0.0.0" else (1,)), repair=True)
    must_freeze(r, (("S0.0.0",), ("S0.1.0",)), 3, (0,))
    assert r.frame.log.paid[0][1] == ()
    a = tiny(None, n=2, cap=4, width=2)
    profile = replace(a, price=lambda s, batch: tuple(1 if len(batch) > 1 else 2 for _ in batch))
    assert protect(profile, profile.frame(), group).total.exec == 4
    narrow = replace(profile, width=1)
    assert not run(narrow, op, obs).records
    # A failed greedy completion search need not imply physical infeasibility.
    b = tiny("direct", n=1, cap=1)
    b = replace(b, price=lambda s, batch: tuple(2 - r.tier for r in batch))
    miss = run(b, lambda f: Stop(), obs, repair=True)
    assert miss.status == "REFUSED"
    high = Wave(("S0.1.0",))
    assert protect(b, b.frame(), witness=(high,)).total.exec == 1
    ok = run(b, fixed(1, (0,)), unit_backend(lambda k: (1,), charge=lambda t: Bill(exec=1)))
    must_freeze(ok, (("S0.1.0",),), 1, (0,))


def views():
    q = Query(Budget(Bill(part=2, exec=3), pools=((("part", "exec"), 5),)), k=1)
    b = tiny(n=2, query=q)
    v = Request("sample", "view", (0,))
    full = Request("full", "view", (0, 1), needs=("sample",))
    aux = Request("signal", "S4", (0,))
    basic = b.offers(None)
    initial = tuple(r for r in basic.registry.requests if not r.grouped) + (v, full, aux)

    def offers(s):
        reg = initial
        if s.paid.get("full"):
            ids = (0, 1) if s.paid["full"][0] else (1, 0)
            reg += (Request("unlock", "S1", ids, needs=("full",)),)
        return Stock(Registry(qdomain, reg, ()), basic.guaranteed)

    qdomain = b.contract.domain
    b = replace(
        b,
        offers=offers,
        price=lambda s, batch: (1,) * len(batch),
        probes=frozenset(("signal",)),
        probe_cap=1,
    )

    def program(f):
        if not f.state.paid:
            return Wave(("sample",))
        if "full" not in f.state.paid:
            assert "unlock" not in f.spec
            return Wave(("full",))
        if "unlock" not in f.state.paid:
            return Wave(("unlock",), f.spec["unlock"].gates)
        return obligations(f) or Stop()

    traces = []
    for bit in (0, 1):
        seen = []

        def policy(f, seen=seen):
            seen.append(tuple(waves(f, b.shape)))
            return program(f)

        obs = unit_backend(
            lambda k, y=bit: (y,) if k == "full" else (1,),
            charge=lambda t: (
                Bill(part=1)
                if t.wave.keys[0] in ("full", "sample")
                else Bill(exec=len(t.wave.keys))
            ),
        )
        out = run(b, policy, obs)
        assert out.final.returned == (0,) and out.spent == Bill(part=2, exec=3)
        assert out.frame.spec["unlock"].ids == ((0, 1) if bit else (1, 0))
        traces.append((seen[:2], calls(out)[:2]))
    assert traces[0] == traces[1]
    # Even an already registered gated group must not be visible to the planner.
    early = initial + (Request("lock", "S1", (1, 0), needs=("full",)),)
    hidden = replace(b, offers=lambda s: Stock(Registry(qdomain, early, ()), basic.guaranteed))
    assert "lock" not in hidden.frame().spec and "full" not in hidden.frame().spec
    p = after("signal", lambda z: fixed(0, (0, 1) if z == (1,) else (1, 0), width=1))
    o = run(b, p, unit_backend(lambda k: (int(k != "signal"),)))
    assert o.final.returned == (1,) and o.frame.state.probe_spent == 1
    assert run(replace(b, probe_cap=0), p, obs).reason == "PROBE_CAP"
    alt = partition(b.contract, (("a", (0,), 0, 1), ("b", (1,), 0, 2)))
    out = run(b, alt, unit_backend(lambda k: (1,)))
    assert calls(out) == (("S0.0.1", "S0.0.0"),) and out.final.returned == (0,)


def audit_and_tuning():
    q = Query(Budget(Bill(exec=2, audit=2), pools=((("exec", "audit"), 4),), hold=2), k=1)
    b = tiny(n=2, query=q)
    verdicts = []
    for label in (1, 0, None):
        res = run(b, fixed(0, (0, 1)), unit_backend(lambda k: (1,)), auditable=(0, 1))
        snap = res.final
        assert snap.returned == (0,)
        duplicate = deepcopy(res._audit)
        report = res.audit(
            (Look(1, 1, F(1, 10)),),
            epsilon=0,
            delta=F(1, 10),
            reserve=lambda i: 1,
            observe=lambda i, y=label: (y if i == 0 else 0, 1),
            randbelow=lambda n: 0,
        )
        verdicts.append(report.status)
        assert duplicate.audit_account.opened and res.audit_spent == 2
        assert res.final == snap and res.spent == Bill(exec=2)
        try:
            res.audit((), epsilon=0, delta=0, reserve=None, observe=None, randbelow=None)
        except Illegal:
            pass
        else:
            raise AssertionError("double audit")
    assert verdicts == ["CERTIFIED", "VIOLATED", "UNRESOLVED"]
    # A paid reference anchor belongs to the tuning account once, and cannot
    # be bought after an explicitly earmarked share has been released.
    for mark in (3, 2):
        q = Query(Budget(Bill(exec=3, tune=1), earmark=(mark, 1)))
        b = tiny(None, n=2, query=q)
        stock = b.offers(None)
        a = "S0.1.0"
        reg = replace(
            stock.registry,
            requests=tuple(
                replace(r, anchor_for="S0.0.0") if r.key == a else r
                for r in stock.registry.requests
            ),
        )
        obj = replace(
            b,
            offers=lambda s, reg=reg, stock=stock: Stock(reg, stock.guaranteed),
            price=lambda s, batch: (1,) * len(batch),
        )

        def plan(f, a=a):
            if not f.log.paid:
                return Wave(("S0.0.0", "S0.0.1"))
            return Stop() if a in f.state.paid else Wave((a,))

        result = run(
            obj,
            plan,
            unit_backend(lambda k: (1,), charge=lambda t: Bill(tune=1) if t.turn else Bill(exec=2)),
        )
        if mark == 2:
            assert result.status == "REFUSED" and result.records[0].released
        else:
            assert result.spent == Bill(exec=2, tune=1) and result.status == "FROZEN"


if __name__ == "__main__":
    timeline()
    resources()
    views()
    audit_and_tuning()
    print("T95 timeline, rollback, caps, views, quota, anchor release and one-shot audit OK")
    print("independent ordered traces", programs())
