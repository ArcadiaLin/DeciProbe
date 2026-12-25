"""T115. Independent interval tilings, price and clipped-loss arithmetic; synthetic only."""

import json
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, pairwise, product
from math import ceil, lcm
from random import Random

from engine import dialogue, portable
from engine.calibrated_example import calibrated, certified_sample
from engine.certified import Certified
from engine.certified_run import validate
from engine.contract import Denied
from engine.explain import describe, plain, trace
from engine.gate_data import Calibration, Histogram, bound, summarize
from engine.portable_check import HIGH, UNIT, Mock
from engine.projected_check import CIDS, G2, Tariff
from engine.running import Receipt
from engine.sample_bounds import zero_minimum
from engine.stats import Source
from engine.wire import parse
from engine.workflow import Task, Work, compare, optimize
from physical import Bill, Budget, Count, Feedback, Gate, Query


def scalar(n, total, alpha, bits):
    """Direct integer powers at each binary search step, independently of T113."""
    k = ceil(total)
    if n == k:
        return F(1)
    den = 1 << bits
    right = alpha * (k**k) * (n - k) ** (n - k) * den**n
    lo, hi = k * den // n, den
    while lo + 1 < hi:
        i = (lo + hi) // 2
        if n**n * (i**k) * (den - i) ** (n - k) <= right:
            hi = i
        else:
            lo = i
    return F(hi, den)


def reference(doc):
    """Exhaust all segment boundaries, root distributions, mandatory full/one fallbacks."""
    t, q = doc["target"], doc["query"]
    cap = q["budget"]["caps"]["exec"]
    samples = t["calibration"]
    rates = doc["device"]["rates"]
    n = len(doc["domain"]["items"])
    k = n if q["k"] is None else q["k"]
    gamma = q["tp"] + q["fn"]
    points = []
    a, b = rates["S0.0"]
    bounds = {}
    for z in samples["histograms"]:
        amounts = (0, min(a * 2, b * 2), *((a,) * len(z["witnesses"])))
        counts = (z["closed"], z["full"], *z["witnesses"])
        size = sum(counts)
        m = max(amounts)
        pay = sum(x * y for x, y in zip(counts, amounts, strict=True))

        def infer(num, scale, drift, size=size):
            if not scale:
                return F()
            alpha = F(samples["delta"]) / (len(samples["histograms"]) * 2)
            y = scalar(size, F(num, scale), alpha, samples["bits"])
            return scale * min(F(1), y + F(drift))

        base = rates[z["key"].split(".L.")[0]][0]
        bounds[z["key"]] = (
            base + m,
            base + infer(pay, m, z["cost_drift"]),
            gamma * infer(z["missed"], min(k, 2), z["loss_drift"]),
        )

    for flags in product((0, 1), repeat=n - 1):
        cut = [0] + [j + 1 for j, v in enumerate(flags) if v] + [n]
        choices = []
        for i, j in pairwise(cut):
            numbers = list(range(i, j))
            options = []
            if j - i <= 2:
                due = (j - i) * rates["S0.0"][j - i - 1]
                options.append((due, F(due), F()))
            for h in samples["histograms"]:
                if h["members"] == numbers:
                    options.append(bounds[h["key"]])
            choices.append(options)
        for path in product(*choices):
            debit = sum(v[0] for v in path)
            if debit <= cap:
                points.append((sum(v[2] for v in path), sum(v[1] for v in path)))

    eps = F(t["epsilon"])
    if eps >= k * gamma:
        eps = n * gamma
    feasible = [c for l, c in points if l <= eps]
    if t["randomize"]:
        for u, v in combinations(sorted(points), 2):
            if u[0] < eps < v[0]:
                feasible.append(u[1] + (eps - u[0]) * (v[1] - u[1]) / (v[0] - u[0]))
    return min(feasible, default=None)


def placements():
    rng = Random(115)
    tickets = mixed = infeasible = 0
    for i in range(192):
        doc = certified_sample()
        q = doc["query"]
        t = doc["target"]
        z = t["calibration"]
        k = rng.choice((None, 0, 1, 1, 2, 3))
        q.update(k=k, fn=rng.randrange(2), tp=rng.randint(1, 2))
        z.update(k=k, bits=rng.randrange(3, 10))
        q["budget"]["caps"]["exec"] = rng.randint(8, 38)
        t.update(randomize=bool(i % 2), epsilon=rng.choice(("1/8", "1/4", "1/2", "1", "2", "0")))
        rates = doc["device"]["rates"]
        rates["S0.0"] = [rng.randint(3, 10), rng.randint(1, 6)]
        for key in ("S1.0", "S2.0"):
            rates[key] = [rng.randint(1, 5)]
        for h in z["histograms"]:
            h["missed"] = 0 if k == 0 else rng.randrange(4)
            h["cost_drift"] = rng.choice((0, "1/32"))
            h["loss_drift"] = rng.choice((0, "1/32"))
        task, _ = parse(doc)
        optimum = reference(doc)
        for limit in (None, 0, 4):
            d = optimize(task, work=Work(limit))
            if optimum is None:
                assert not d.ready and d.status == "HARD_INFEASIBLE"
                infeasible += 1
                continue
            assert d.ready and d.lower <= optimum <= d.upper
            if limit is None:
                assert d.status == "OPTIMAL" and d.lower == d.upper
            x = d.result
            assert x.loss <= F(t["epsilon"])
            validate(x)
            if len(x.choice.parts) > 1:
                t["randomize"] = False
                pure = reference(doc)
                t["randomize"] = True
                assert d.upper < pure, (i, limit, d.upper, pure)
                mixed += 1
            den = lcm(*(weight.denominator for weight, path in x.choice.parts))
            left = 0
            for weight, path in x.choice.parts:
                result = d.execute(
                    lambda u, rates=rates: Receipt(
                        u,
                        Feedback(
                            tuple(() if r.grouped else (1,) for r in u.requests),
                            Bill(
                                exec=sum(
                                    rates[f"{r.kind}.0"][len(u.requests) - 1] for r in u.requests
                                )
                            ),
                        ),
                    ),
                    randbelow=lambda _, p=left: p,
                )
                assert result.status == "FROZEN" and not result.overspent
                assert result.spent.exec <= sum(e.hold for e in path)
                tickets += 1
                left += int(weight * den)
    print("placements 576, hard conflicts", infeasible, "lotteries", mixed, "tickets", tickets)


def paths():
    e = calibrated()
    d = optimize(e.task, work=Work(None))
    assert d.lower == d.upper == F(19045, 2048) and d.result.loss == F(69, 1024)
    assert d.baseline == 20
    f = d.board.frame()
    s1, s2 = "S1.0.L.0.1", "S2.0.L.2.3"
    assert [
        d.result.segments[edge.tag].first.wave.keys[0] for edge in d.result.choice.parts[0][1]
    ] == [s1, s2]
    heads = ((0,), (1,), ())
    tails = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), ())
    obligations = {tails[0]: (), tails[1]: (2,), tails[2]: (3,), tails[3]: (2, 3), tails[4]: (2, 3)}
    fees = {}
    for y in product((0, 1), repeat=4):
        for a, b in product(heads, tails):
            raw = {s1: a, s2: b} | {f"S0.0.{i}": (v,) for i, v in enumerate(y)}

            def observe(u, raw=raw):
                prices = d.board.price(f.state, u.requests)
                return Receipt(
                    u, Feedback(tuple(raw[k] for k in u.wave.keys), Bill(exec=sum(prices)))
                )

            x = d.execute(observe)
            assert x.status == "FROZEN" and not x.unresolved
            wanted = (() if a == (0,) else (0, 1)) + obligations[b]
            assert tuple(i for i, v in x.final.known) == wanted
            ids = tuple(i for i in wanted if y[i])[:1]
            assert x.final.returned == ids
            price = 5 + 10 * int(a != (0,)) + (0, 6, 10)[len(obligations[b])]
            assert x.spent.exec == price
            fees[price] = fees.get(price, 0) + 1
            debit = 0
            for r in x.records:
                assert price - debit <= r.reserve[1] <= 25 - debit
                debit += r.receipt.feedback.bill.exec
    print("all layouts and gate receipts", sum(fees.values()), "charges", sorted(fees))
    for i, cost in enumerate((11, 25, 25, 5)):
        sent = []

        def receive(i=i, sent=sent):
            t = sent[-1]["dispatch"]
            values = [e.rows[i].reads[k] for k in t["keys"]]
            return json.dumps(plain({"ticket": t, "reads": values, "bill": t["bill"]}))

        out = dialogue.run(d, receive, lambda s, sent=sent: sent.append(json.loads(s)))
        assert out.spent.exec == cost and out.final is not None
        assert "diagnostic_error" not in sent[-1]["execution"]
        if i == 3:
            assert trace(d, out)["quality"]["reference_regret_interval"] == (0, 1)
    print("wire 11 25 25 5, mean bounds", d.upper, d.result.loss)
    bad = d.execute(lambda u: Receipt(u, Feedback(((1,),), Bill(exec=1))))
    assert bad.final is None and bad.spent.exec == 1 and bad.reason == "SETTLEMENT_MISMATCH"

    def failure(u):
        return Receipt(
            u,
            Feedback(
                tuple((1,) if q.grouped else () for q in u.requests),
                Bill(exec=sum(d.board.price(f.state, u.requests))),
            ),
        )

    bad = d.execute(failure)
    assert bad.final is None and bad.spent.exec == 12 and bad.status == "SUPPORT_FAILURE"
    assert len(bad.frame.log.owed) == 2
    x = replace(d.result, choice=replace(d.result.choice, upper=F(0)))
    caught = []
    try:
        x.execute(caught.append)
    except Denied:
        assert not caught
    else:
        raise AssertionError("accepted different certificate")
    print("misbilling, failed guaranteed read, changed claims refused")


def catalog():
    e = calibrated()
    task = e.task
    t = task.target
    data = t.calibration
    gate = Gate()
    key = "S2.0.L.2.3"
    pairs = (
        ((1, 0, 0, 0), (1, 1)),
        ((0, 1, 0, 0), (F(1, 2), 1)),
        ((0, 0, 1, 0), (1, 0)),
        ((0, 0, 0, 1), (1, 1)),
        ((), (1, 1)),
    )

    def collect(z):
        return summarize(task.board, key, gate, z, cost_drift=0, loss_drift=0)

    h = collect(pairs)
    assert (h.closed, h.full, h.witnesses, h.missed) == (1, 2, (1, 1), 2)
    for bad in (((), (None, 0)), ((0, 1), (1, 0)), ((0, 1, 0, 0), (1,))):
        try:
            collect((bad,))
        except (TypeError, ValueError):
            pass
        else:
            raise AssertionError("broken calibration pair")
    for item in (
        replace(data, k=None),
        replace(data, threshold=F(3, 4)),
        replace(data, tie_positive=False),
        replace(data, fixed=False),
        replace(data, ref=1),
        replace(data, protocol="changed"),
        replace(data, version="changed"),
        replace(data, source=replace(data.source, kind="ranking")),
        replace(data, source=replace(data.source, scope="other")),
        replace(data, histograms=(replace(h, members=(3, 2)),)),
        replace(data, histograms=(replace(h, gate=Gate(0)),)),
    ):
        r = optimize(replace(task, target=replace(t, calibration=item)), work=Work(None))
        assert r.status == "MISSING" and not r.ready
    for item in (
        None,
        replace(
            data, histograms=tuple(replace(h, cost_drift=1, loss_drift=1) for h in data.histograms)
        ),
    ):
        r = optimize(replace(task, target=replace(t, calibration=item)), work=Work(None))
        assert r.ready and r.lower == r.upper == 20
    print("paired failures retained, 3 malformed pairs, 11 external mismatches, 2 direct fallbacks")
    for kinds, cost in ((("S1",), F(31289, 2048)), (("S2",), F(27561, 2048)), (("S1", "S2"), 20)):
        v = compare(task, work=Work(None), kinds=kinds)
        assert v.gain == (cost - F(19045, 2048),) * 2
        assert describe(v.disabled)["model"]["per_mean_alpha"] == F(1, 80)
    for cap in range(19, 27):
        doc = certified_sample()
        doc["query"]["budget"]["pools"] = [[["part", "exec"], cap]]
        doc["query"]["budget"]["caps"]["exec"] = 30
        subject, w = parse(doc)
        r = optimize(subject, work=w)
        assert r.upper == (
            None if cap < 20 else 20 if cap < 22 else F(27561, 2048) if cap < 25 else F(19045, 2048)
        )
    print(
        "omissions 3, pools 8, zero misses per gate",
        zero_minimum(F(1, 24), data.alpha),
        zero_minimum(F(170, 4096), data.alpha),
    )


def histogram_limits():
    # Enumerate possible clipped sums from raw endpoint scores, independently
    # for one closed, one fully verified and each singly verified observation.
    accepted = rejected = 0
    for cut, tie, limit in product((0, 1), (False, True), (0, 1, 2, None)):
        doc = certified_sample()
        doc["query"].update(min_score=0, k=limit)
        doc["reference"].update(threshold=cut, tie_positive=tie)
        doc["target"]["calibration"].update(threshold=cut, tie_positive=tie, k=limit)
        task, _ = parse(doc)
        data = task.target.calibration
        board = task.board
        frame = board.frame()
        k = 2 if limit is None else limit
        labels = {
            tuple(int(x >= cut if tie else x > cut) for x in scores)
            for scores in product((0, 1), repeat=2)
        }
        for item in data.histograms[:2]:
            witnesses = (1, 1) if item.witnesses else ()
            h = replace(item, closed=1, full=1, witnesses=witnesses)
            possible = {0}
            for seen in [(), (0, 1)] + [(i,) for i in range(len(witnesses))]:
                possible = {
                    v + min(k, sum(y)) - min(k, sum(y[i] for i in seen))
                    for v in possible
                    for y in labels
                }
            for total in range(6):
                updated = replace(data, histograms=(replace(h, missed=total),))
                try:
                    updated.bind(board, frame)
                except ValueError as error:
                    assert "clipped misses" in str(error) and total not in possible
                    rejected += 1
                else:
                    assert total in possible
                    accepted += 1
            if k == 0:
                zero = bound(data, replace(h, missed=0), 0, (0,) * len(witnesses), k)
                assert zero.fallback == zero.missed == 0
    for pos, cut in enumerate((0, 1)):
        doc = certified_sample()
        gate = [cut, "1/2"]
        doc["device"]["layouts"][pos]["gates"] = [gate]
        doc["target"]["calibration"]["histograms"][pos]["gate"] = gate
        task, w = parse(doc)
        try:
            optimize(task, work=w)
        except ValueError as error:
            assert "cannot close" in str(error)
        else:
            raise AssertionError("impossible gate closure accepted")
    print("endpoint histograms", accepted, "accepted", rejected, "rejected, 2 impossible gates")


def single_gate(witnesses, prices, gate_fee):
    doc = certified_sample()
    n = len(witnesses)
    doc["domain"]["items"] = [["same", str(i)] for i in range(n)]
    doc["query"]["coverage"][0]["need"] = n
    doc["query"]["budget"]["caps"]["exec"] = 200
    device = doc["device"]
    device.update(
        width=n,
        layouts=[dict(device["layouts"][1], width=n)],
        guaranteed=[f"S0.0.{i}" for i in range(n)],
        rates={"S2.0": [gate_fee], **prices},
    )
    cal = doc["target"]["calibration"]
    h = cal["histograms"][1]
    key = "S2.0.L." + ".".join(map(str, range(n)))
    h.update(key=key, members=list(range(n)), closed=0, full=0, witnesses=witnesses, missed=0)
    cal["histograms"] = [h]
    return doc


def external_premises():
    # A single execution cannot distinguish a stable negative from a positive
    # that turns negative on its singleton confirmation after a gate.
    doc = single_gate([128, 0], {"S0.0": [5, 5]}, 2)
    task, w = parse(doc)
    t = task.target
    for target in (
        replace(t, stationary=False),
        replace(t, calibration=replace(t.calibration, fixed=False)),
    ):
        refusal = optimize(replace(task, target=target), work=w)
        assert (refusal.status, refusal.basis) == ("MISSING", "B2") and not refusal.ready
    d = optimize(task, work=w)
    raw = {"S2.0.L.0.1": (0, 1, 0, 0), "S0.0.0": (0,)}
    out = d.execute(
        lambda u: Receipt(u, Feedback((raw[u.wave.keys[0]],), Bill(exec=2 if u.wave.gates else 5)))
    )
    assert out.status == "FROZEN" and out.spent.exec == 7 and not out.final.returned
    assert out.final.known == ((0, 0),) and d.result.loss == F(95, 4096) < 1

    # Invalid declaration on purpose. Pricing every seen witness at 1 after
    # sampling makes all eight calibration charges 1 even if indices repeat.
    counts = [1] * 8 + [0] * 24
    prices = {f"S0.0.{i}": [1 if v else 100] + [100] * 30 + [2] for i, v in enumerate(counts)}
    doc = single_gate(counts, prices, 1)
    doc["target"]["epsilon"] = 1
    task, w = parse(doc)
    adaptive = optimize(task, work=w)
    real = 1 + F(sum(v[0] for v in prices.values()), len(counts))
    assert adaptive.upper == F(55999, 1024) < adaptive.baseline == 64 < real == F(305, 4)
    print("external guarantees required, false declarations", d.result.loss, adaptive.upper, real)


def native():
    q = Query(
        Budget(Bill(exec=5 * UNIT), units=portable.UNITS),
        k=1,
        coverage=(Count("logical", 2),),
        min_score=F(1, 2),
        fn=0,
    )
    for raw, count, expense in (
        ([1.0, 0.0, 0.0, 0.0], 0, 1),
        ([0.0, 1.0, 0.0, 0.0], 1, 3),
        ([0.0, 0.0, 1.0, 0.0], 1, 3),
        (None, 2, 5),
    ):
        reader = Mock(choice_probs=raw)
        s = portable.Session(
            reader,
            Tariff(),
            task="synthetic",
            split="cal",
            snapshot="v1",
            cids=CIDS,
            op="filter",
            tiers=(HIGH,),
            groups=(G2,),
            query=q,
            width=2,
            certified_s0=True,
        )
        b = s.board
        c = b.contract
        request = b.frame().spec[G2.key]
        hist = Histogram(G2.key, request.gates[0], (1, 0), 124, 2, (1, 1), 0, 0, 0)
        src = Source("fixture", "v1", c.domain.identity, "group", "fixed synthetic", "envelope")
        data = Calibration(
            src,
            b.version,
            c.protocol,
            c.ref,
            c.threshold,
            c.tie_positive,
            1,
            True,
            F(1, 10),
            12,
            (hist,),
        )
        d = optimize(Task(b, Certified(F(1, 12), False, True, data)), work=Work(100))
        assert d.ready and d.upper < 4 * UNIT
        assert not reader.hits("choice_probs") and not reader.hits("prob_true")
        outcome = d.execute_session(s)
        assert outcome.spent.exec == expense * UNIT and outcome.status == "FROZEN"
        assert len(outcome.final.known) == count
        if count == 1:
            assert reader.hits("prob_true") == [(22 if raw[1] else 17,)]
        elif not count:
            assert not reader.hits("prob_true")
        assert len(reader.hits("choice_probs")) == 1
    print("T99 synthetic only, reversed members, confirmations 0 1 1 2")


def overlap():
    doc = certified_sample()
    doc["domain"]["items"] = [["L", str(i)] for i in range(4)]
    for layout in doc["device"]["layouts"]:
        layout["mode"] = "sliding"
    stats = doc["target"]["calibration"]["histograms"]
    mid = dict(stats[0], key="S1.0.L.1.2", members=[1, 2], closed=128, full=0)
    stats.append(mid)

    def plan():
        task, w = parse(doc)
        return optimize(task, work=w)

    full = plan()
    assert full.upper == reference(doc)
    assert "gate/0/S1.0.L.1.2" in full.result.segments
    doc["query"]["coverage"].append({"kind": "direct", "need": 1, "scope": [0]})
    first = plan()
    assert all(not s.bound or s.edge.start for s in first.result.segments.values())
    doc["query"]["coverage"] = [{"kind": "reference", "need": 4}]
    direct = plan()
    assert direct.upper == direct.lower == 20
    assert all(not s.bound for s in direct.result.segments.values())
    doc["device"]["guaranteed"].pop()
    assert plan().status == "MISSING"
    print("overlap, mixed coverage, reference fallback and unavailable guarantee")


def clipped():
    # Per-layout check for arbitrary dependence between three completed segments.
    patterns = tuple((t, h) for t in range(4) for h in range(t + 1))
    count = 0
    for law in product(patterns, repeat=3):
        for k in range(10):
            loss = min(k, sum(t for t, h in law)) - min(k, sum(h for t, h in law))
            upper = sum(min(k, t) - min(k, h) for t, h in law)
            assert loss <= min(k, upper)
            count += 1
    print("clipped loss bound", count)


if __name__ == "__main__":
    placements()
    paths()
    catalog()
    histogram_limits()
    external_premises()
    native()
    overlap()
    clipped()
