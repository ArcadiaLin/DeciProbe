"""T121–T122 independent, exact window, LP and full-graph comparisons."""

import json
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, product
from math import factorial, lcm, prod
from random import Random

from engine.compile_query import Hypotheses
from engine.contract import Denied
from engine.dialogue import run
from engine.explain import describe, plain
from engine.running import Receipt
from engine.stats import Source
from engine.wire import mixed_sample, parse
from engine.workflow import Library, Regret, Task, Work, optimize
from physical import Bill, Feedback, World

from .menu_oracle import pure, single, windows


def job(rows, extra, cash, quota, private, *, limit=None):
    n = len(rows)
    d = mixed_sample()
    d["domain"].update(identity="T121-122", items=[[str(i)] for i in range(n)])
    d["query"].update(k=quota)
    b = d["query"]["budget"]
    b["caps"]["exec"] = cash + 1
    b["pools"] = [[["part", "exec"], cash]]
    rates = {f"S0.0.{i}": list(r) for i, r in enumerate(rows)}
    rates.update({f"aux.{i}": list(r) for i, r in enumerate(extra)})
    d["device"].update(
        width=len(rows[0]),
        rates=rates,
        extra=[{"key": f"aux.{i}", "kind": "S4", "ids": [0]} for i in range(len(extra))],
    )
    d["target"]["randomize"] = private
    d["work"] = {"states": limit}
    return d


def plan(d):
    t, w = parse(d)
    r = optimize(t, work=w)
    assert r.ready and r.method == "menu-regret", r.reason
    return r


def adversary(all_windows, bits, k):
    return max(min(k, (mask & bits).bit_count()) for mask in all_windows)


def tape(r, n):
    if r.result.use_counts:
        y = r.result.refinement
        tickets = lcm(*(p.denominator for p, _ in y.parts))
        orders = prod(factorial(len(g)) for g in y.groups if type(g[0]) is int)
        return tickets * (orders if y.randomize else 1)
    if r.result.slots is not None:
        z = r.result.slots.size
        if r.result.target.randomize and 0 < z < n:
            return n
    a = r.result.direct
    if a is not None and r.result.target.randomize:
        if hasattr(a.result, "parts"):
            return lcm(*(w.denominator for w, _ in a.result.parts))
        return len(a.result.reachable) if 0 < a.result.m < len(a.result.reachable) else 1
    return 1


def coins(seed, den):
    def draw(maximum):
        nonlocal den, seed
        assert den % maximum == 0
        den //= maximum
        seed, x = divmod(seed, maximum)
        return x

    return draw


def agree(r, out, draw):
    def echo(ticket):
        original = out.records[ticket.turn]
        assert original.ticket == ticket
        return original.receipt

    assert r.execute_static(echo, randbelow=draw()) == out
    compact = tuple(
        replace(rec, owed=None, returned=None, remaining_checks=len(rec.owed))
        for rec in out.records
    )
    assert r.execute_static(echo, randbelow=draw(), compact=True) == replace(out, records=compact)


def exhaust(r, d, all_windows, *, failures=False):
    n = len(d["domain"]["items"])
    k = n if d["query"]["k"] is None else d["query"]["k"]
    b = d["query"]["budget"]["pools"][0][1]
    prices = d["device"]["rates"]
    count = 0
    worst = F()
    den = tape(r, n)
    for row in product((0, 1, None) if failures else (0, 1), repeat=n):
        mask = sum(1 << i for i, a in enumerate(row) if a)
        informed = adversary(all_windows, mask, k)
        total = 0
        for seed in range(den):
            paid = 0
            used = set()
            successes = set()

            def draw(seed=seed, den=den):
                return coins(seed, den)

            def read(ticket, used=used, row=row, successes=successes, seed=seed):
                nonlocal paid
                width = len(ticket.requests)
                fee = sum(prices[t.key][width - 1] for t in ticket.requests)
                paid += fee
                assert paid <= b
                reads = []
                for t in ticket.requests:
                    assert t.key not in used
                    used.add(t.key)
                    if t.kind == "S4":
                        reads.append(() if seed % 2 else (0,))
                        continue
                    assert t.kind == "S0"
                    i = t.ids[0]
                    reads.append(() if row[i] is None else (row[i],))
                    if row[i]:
                        successes.add(i)
                return Receipt(ticket, Feedback(tuple(reads), Bill(exec=fee)))

            out = r.execute(read, randbelow=draw())
            if r.can_stream:
                agree(r, out, draw)
            assert out.final and out.spent == Bill(exec=paid) and not out.overspent, out.reason
            assert set(out.final.returned) <= successes
            assert len(out.final.returned) == min(len(successes), k)
            total += len(out.final.returned)
            count += 1
        worst = max(worst, informed - F(total, den))
    assert r.lower <= worst <= r.upper, (worst, r)
    return count


def tariffs():
    seed = 122
    rng = Random(seed)
    methods = Counter()
    tight = distinct = routes = improved = cases = 0
    for index in range(216):
        n, extras, width = rng.randint(1, 4), rng.randint(1, 3), rng.randint(1, 4)
        rows = tuple(tuple(rng.randint(1, 8) for _ in range(width)) for _ in range(n))
        aux = tuple(tuple(rng.randint(0, 3) for _ in range(width)) for _ in range(extras))
        cash = rng.randint(1, 12)
        legal = windows(rows, aux, cash)
        bare = windows(rows, (), cash)
        distinct += legal != bare
        for k, coin in ((1, False), (1, True), (2, False), (None, False)):
            doc = job(rows, aux, cash, k, coin)
            exact = single(legal) if coin else pure(legal, k)
            r = plan(doc)
            assert r.lower <= exact <= r.upper, (index, exact, r.lower, r.upper, doc)
            tight += r.lower == r.upper
            methods[r.result.screen.method] += 1
            cases += 1
            s = r.result.screen
            assert max(x.bit_count() for x in legal) <= s.maximum_count <= n
            for ids in combinations(range(n), s.universal_count):
                assert sum(1 << i for i in ids) in legal
            if s.method == "PROJECTION":
                assert legal == bare, (index, s, legal, bare)
            if r.result.slots and any(b.extra for b in r.result.slots.batches):
                improved += 1
            if index % 11 == 0 or s.method == "ENVELOPE":
                routes += exhaust(r, doc, legal, failures=(index % 37 == 0))
            if index % 13 == 0:
                doc["work"].update(states=0, profiles=0, calls=0)
                cut = plan(doc)
                assert cut.lower <= exact <= cut.upper
                json.dumps(plain(describe(cut, details=True)))
    assert tight == cases == 864
    print("seed", seed, "changed window sets", distinct, "comparisons", cases, "exact", tight)
    print("methods", sorted(methods.items()), "mixed plans", improved, "executions", routes)


def full_graph():
    # This comparator explicitly enumerates orders, all feedback and all point laws.
    results = 0
    mixed = 0
    for rates, aux, cash in (
        ((4, 2), (1, 1), 3),
        ((2,), (1,), 3),
        ((3, 2, 1), (1, 1, 0), 2),
        ((5, 3, 2), (2, 2, 1), 5),
    ):
        n = 3
        for k, coin in product((1, 2, None), (False, True)):
            doc = job((rates,) * n, (aux,), cash, k, coin)
            r = plan(doc)
            b = r.board
            rows = []
            for mask in range(1 << n):
                truth = tuple((mask >> i) & 1 for i in range(n))
                reads = {f"S0.0.{i}": (bit,) for i, bit in enumerate(truth)}
                reads["aux.0"] = (0,)
                rows.append(World(tuple(int(i == mask) for i in range(1 << n)), truth, reads))
            src = Source(
                "fixed", "v1", b.contract.domain.identity, "query", "synthetic", "declared"
            )
            hyp = Hypotheses(src, tuple(rows), b.contract.protocol, b.version, True, True)
            base = Task(b, Regret(coin), hyp, library=Library(generate=False))
            optimal = optimize(base, work=Work(None))
            assert optimal.status == "OPTIMAL" and optimal.ready
            assert r.lower <= -optimal.lower <= r.upper
            results += 1
            mixed += r.result.slots is not None
    print("independent full graphs", results, "universal slot schedules", mixed)


def boundary():
    raw = subprocess.check_output([sys.executable, "-B", "-m", "engine", "sample", "--mixed"])
    assert json.loads(raw) == mixed_sample()
    d = mixed_sample()
    r = plan(d)
    x = describe(r, details=True)["search"]
    assert (r.lower, r.upper) == (F(1, 2),) * 2
    assert x["screen"]["first_gap"] == (1, 2, 2, 1) and x["padding"] == ("panel",)
    for seed, fee in product((0, 1), (0, 3, 4)):
        lines = []

        def receive(lines=lines, seed=seed, fee=fee):
            ticket = lines[-1]["dispatch"]
            assert ticket["keys"] == [f"S0.0.{seed}", "panel"] and ticket["bill"]["exec"] == 3
            charge = dict(ticket["bill"], exec=fee)
            return json.dumps({"ticket": ticket, "reads": [[1], []], "bill": charge})

        run(
            r, receive, lambda s, lines=lines: lines.append(json.loads(s)), draw=lambda n, i=seed: i
        )
        z = lines[-1]["execution"]
        assert z["spent"]["exec"] == fee and z["overspent"] == (fee > 3)
        if fee == 3:
            assert z["status"] == "FROZEN" and z["frozen"] == [seed]
        else:
            assert z["status"] == "SUPPORT_FAILURE" and z["steps"][0]["settled_reads"] is None

    # A reference confirmation and a neutral low tier request cost 2+1.
    low = mixed_sample()
    low["reference"]["tier"] = 1
    low["query"]["min_tier"] = 1
    low["device"].update(tiers=[0, 1], rates={"S0.1": [4, 2], "S0.0": [1, 1]}, extra=[])
    r = plan(low)
    assert r.lower == r.upper == F(1, 2)
    out = r.execute(
        lambda t: Receipt(t, Feedback(((0,), (1,)), Bill(exec=3))), randbelow=lambda _: 0
    )
    assert out.status == "FROZEN" and out.final.returned == ()
    agree(r, out, lambda: lambda _: 0)
    anchor = json.loads(json.dumps(low))
    anchor["device"]["anchors"] = [[0, 1, 0]]
    low["device"]["same_tier"] = True
    assert describe(plan(low))["search"]["zero_scope"] == "NO_REFERENCE_FITS"
    low["query"]["min_tier"] = 0
    cases = [low, anchor]
    for edit in ("identity", "physical", "missing", "coverage", "monitor", "minimum", "locked"):
        d = mixed_sample()
        if edit == "identity":
            d["target"]["fixed_outcomes"] = False
        elif edit == "physical":
            d["device"]["hard"] = False
        elif edit == "missing":
            d["device"]["availability"]["keys"] = {"panel": "UNOBSERVED"}
        elif edit == "coverage":
            d["query"]["coverage"] = [{"kind": "direct", "need": 1}]
        elif edit == "monitor":
            d["query"]["monitor"] = ["panel"]
        elif edit == "minimum":
            d["query"]["min_score"] = 1
        elif edit == "locked":
            d["device"]["extra"][0]["needs"] = ["S0.0.0"]
        cases.append(d)
    for d in cases:
        t, w = parse(d)
        r = optimize(t, work=w)
        assert not r.ready and r.status == "MISSING", r
        try:
            r.execute(lambda _: 1 / 0)
        except Denied as e:
            assert e.code == "NO_DECISION"
        else:
            raise AssertionError("unsupported comparison entered execution")

    d = mixed_sample()
    d["target"]["binary_family"] = False
    r = plan(d)
    assert (r.lower, r.upper) == (0, F(1, 2)) and r.status == "FEASIBLE"
    d["query"].update(k=0)
    assert describe(plan(d))["search"]["zero_scope"] == "EMPTY_QUOTA"
    d["query"].update(k=2)
    d["query"]["budget"].update(caps={"exec": 4, "audit": 0, "tune": 0, "part": 0}, pools=[])
    r = plan(d)
    assert describe(r)["search"]["zero_scope"] == "ALL_ATTEMPTS_AFFORDABLE"
    z = r.execute(lambda t: Receipt(t, Feedback(((), ()), Bill(exec=4))))
    assert z.final.returned == () and z.final.known == () and r.upper == 0
    agree(r, z, lambda: None)
    d = mixed_sample()
    d["query"].update(tp=2, fn=3, fp=7)
    r = plan(d)
    assert r.lower == r.upper == F(5, 2) and r.result.lower == F(1, 2)
    print(
        "wire 6 mixed receipts, tier eligibility, refusals", len(cases), "unverified family [0,1/2]"
    )
    print("zero quota, zero accessible, two failures, regret rescaled 1/2 -> 5/2")


def resource():
    # Relaxing the identity of a single padding key would allow two triples.
    rows = ((10, 10, 1),) * 4
    aux = ((0, 0, 0),)
    r = plan(job(rows, aux, 4, None, True))
    assert r.lower == r.upper == F(3, 4)
    s = r.result.screen
    assert (s.universal_count, s.maximum_count) == (3, 3)
    assert max(m.bit_count() for m in windows(rows, aux, 4)) == 3
    assert max(m.bit_count() for m in windows(rows, aux * 2, 4)) == 4

    # Uniform reference rate rows make the price envelopes tight for one
    # unconstrained S4, and for distinct S4s at width two.
    rng = Random(121)
    count = 0
    for n, w in product((1, 2, 3, 4), (2, 3, 4)):
        for _ in range(18):
            fees = tuple(rng.randint(1, 7) for _ in range(w))
            rows = (fees,) * n
            aux = tuple(
                tuple(rng.randint(0, 3) for _ in range(w)) for _ in range(3 if w == 2 else 1)
            )
            budget = rng.randint(1, 9)
            ranges = windows(rows, aux, budget)
            m = max(s.bit_count() for s in ranges)
            for k, coin in ((1, True), (2, True), (None, False)):
                r = plan(job(rows, aux, budget, k, coin))
                top = min(m, k or n)
                expected = F(top * (n - m), n) if coin else min(top, n - m)
                assert r.lower == r.upper == expected, (fees, aux, budget, n, m, k, coin, r)
                count += 1
    print("single-use capacity 3 vs two distinct 4, homogeneous exact", count)

    n = 10_000
    d = job(((5, 2),) * n, ((1, 1),), 10_003, 8, True, limit=0)
    r = plan(d)
    assert r.lower == r.upper == F(8 * 4999, n)
    assert r.result.slots.size == 5001 and r.result.slots.fee == 10003
    assert r.can_stream
    for raw, charge, tickets, attempts, returned in (
        ((), 10003, 2501, 5001, 0),
        ((1,), 19, 5, 9, 8),
    ):
        keys = set()

        def read(t, raw=raw, keys=keys):
            bought = t.wave.keys
            assert len(bought) == 2 and not keys.intersection(bought)
            keys.update(bought)
            fee = sum(d["device"]["rates"][k][1] for k in bought)
            results = tuple(raw if x.kind == "S0" else () for x in t.requests)
            return Receipt(t, Feedback(results, Bill(exec=fee)))

        out = r.execute_static(read, randbelow=lambda m: m - 1, compact=True)
        assert out.status == "FROZEN" and out.reason == "T122_COMPLETE"
        assert len(out.records) == tickets and out.spent == Bill(exec=charge)
        assert "aux.0" in keys and len(keys) == attempts + 1
        assert out.records[0].reserve[1] == 10003
        assert out.records[-1].reserve[1] == 10003 - (charge - 4)
        assert all(rec.owed is None and rec.remaining_checks == 0 for rec in out.records)
        assert len(out.final.returned) == returned
    print("large", n, "zero expansions, slots", r.result.slots.size, "private regret", r.upper)
    print("compact failure path 2501 waves paid 10003, early stop 5 waves paid 19")


if __name__ == "__main__":
    tariffs()
    full_graph()
    boundary()
    resource()
