"""T116. Independent joint moment LP vertices, all response rules and physical ledgers."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, product
from random import Random

from engine.calibrated_example import calibrated, certified_sample
from engine.contract import Denied
from engine.explain import describe
from engine.running import Receipt
from engine.trigger import thresholds
from engine.wire import parse
from engine.workflow import Work, optimize
from physical import Bill, Feedback


def extremes(fees, u, seconds, v):
    """All vertices on a grid under two upper means, including inactive inequalities."""
    points = tuple(product(range(len(fees)), seconds))
    xy = tuple((fees[i], z) for i, z in points)
    rhs = (F(u), F(v))

    def law(ids, weights):
        if min(weights) <= 0:
            return
        for j in range(2):
            if sum(w * xy[i][j] for i, w in zip(ids, weights, strict=True)) > rhs[j]:
                return
        yield tuple((*points[i], w) for i, w in zip(ids, weights, strict=True))

    for i in range(len(points)):
        yield from law((i,), (F(1),))
    for a, b in combinations(range(len(points)), 2):
        for j in range(2):
            diff = xy[a][j] - xy[b][j]
            if diff:
                p = (rhs[j] - xy[b][j]) / diff
                yield from law((a, b), (p, 1 - p))
    for a, b, c in combinations(range(len(points)), 3):
        ax, ay = xy[a]
        bx, by = xy[b]
        x, y = xy[c]
        det = (ax - x) * (by - y) - (ay - y) * (bx - x)
        if det:
            p = ((u - x) * (by - y) - (v - y) * (bx - x)) / det
            q = ((v - y) * (ax - x) - (u - x) * (ay - y)) / det
            yield from law((a, b, c), (p, q, 1 - p - q))


def comparisons():
    rng = Random(116)
    counter = prefix = 0
    for i in range(160):
        d = rng.randint(1, 10)
        g = rng.randrange(d)
        m = rng.randint(d, 14)
        a = rng.randint(1, 8)
        # Repeated prices allow response rules that break equal-price ties.
        fees = (0, rng.randint(1, 10), rng.randint(1, 10), rng.randint(1, 10))
        u = max(fees) * F(rng.randrange(11), 10)
        v = m * F(rng.randrange(11), 10)
        other = tuple(sorted({0, m, m // 2})) if i % 4 == 0 else (0, m)
        vertices = tuple(extremes(fees, u, other, v))
        rules = tuple(thresholds(a, fees, u, g, d, m, v))
        bounds = [(a + max(fees) + d, a + u + d), (a + max(fees) + g + m, a + u + g + v)]
        bounds.extend((r.hold, r.cost) for r in rules)
        for flags in product((False, True), repeat=len(fees)):
            upper = a + max(
                sum(w * (fees[j] + (g + y if flags[j] else d)) for j, y, w in law)
                for law in vertices
            )
            hold = a + max(t + (g + m if flag else d) for flag, t in zip(flags, fees, strict=True))
            assert any(h <= hold and c <= upper for h, c in bounds), (a, fees, u, g, d, m, v, flags)
            counter += 1
            for r in rules:
                if tuple(t <= r.cutoff for t in fees) == flags:
                    assert (r.hold, r.cost) == (hold, upper)
                    prefix += 1
    print("joint moment vertices, 160 cases", counter, "rules", prefix, "threshold equalities")


def route():
    e = calibrated(feedback=True)
    d = optimize(e.task, work=Work(None))
    fixed = optimize(
        replace(e.task, target=replace(e.task.target, feedback=False)), work=Work(None)
    )
    assert d.lower == d.upper == F(42269, 4096) and fixed.lower == F(27561, 2048)
    ticket = describe(d)["predicted"]["tickets"][0]
    assert ticket["reserve"] == 22 and ticket["triggers"][0]["if_fallback_at_most"] == 0
    assert ticket["triggers"][0]["activation_lower"] == F(3499, 4096)
    assert d.result.loss == F(69, 1024)
    charges = []
    for i in range(len(e.rows)):
        z = e.play(d, i)
        assert z.final is not None and not z.overspent and not z.unresolved
        charges.append(z.spent.exec)
        if i in (1, 2):
            assert z.records[-1].reason.startswith("bypass/") and len(z.final.known) == 4
        else:
            assert z.records[1].reason.startswith("trigger/")
    assert charges == [11, 22, 22, 5]
    print("fixed", fixed.upper, "paired", d.upper, "charges", charges)


def middle():
    doc = certified_sample(feedback=True)
    doc["device"]["rates"].update({"S1.0": [4], "S2.0": [2]})
    doc["restrict"] = {"disabled_keys": ["S1.0.L.0.1", "S2.0.L.2.3"]}
    hist = doc["target"]["calibration"]["histograms"]
    hist[1]["missed"] = 0
    hist[2].update(closed=120, full=8, missed=0)
    task, w = parse(doc)
    d = optimize(task, work=w)
    rule = describe(d)["predicted"]["tickets"][0]["triggers"][0]
    assert rule["if_fallback_at_most"] == 6 and "S2" in rule["lead"]
    a, b = "S2.0.L.0.1", "S1.0.L.2.3"
    first = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1), ())
    second = ((0,), (1,), ())
    count = waves = 0
    peak = 0
    for y, v, u in product(product((0, 1), repeat=4), first, second):
        data = {a: v, b: u} | {f"S0.0.{i}": (p,) for i, p in enumerate(y)}

        def observe(ticket, data=data):
            fees = task.board.price(None, ticket.requests)
            return Receipt(
                ticket, Feedback(tuple(data[k] for k in ticket.wave.keys), Bill(exec=sum(fees)))
            )

        out = d.execute(observe)
        assert out.final and not out.unresolved and not out.overspent
        trigger = v in first[:3]
        keys = set(out.frame.state.paid)
        assert (b in keys) == trigger
        verification = (
            () if v == first[0] else (0,) if v == first[1] else (1,) if v == first[2] else (0, 1)
        )
        expected = verification + (() if trigger and u == (0,) else (2, 3))
        assert tuple(i for i, val in out.final.known) == expected
        left = 22
        for r in out.records:
            assert out.spent.exec - (22 - left) <= r.reserve[1] <= left
            left -= r.receipt.feedback.bill.exec
            waves += 1
        peak = max(peak, out.spent.exec)
        count += 1
    assert peak == 22
    print("S2 trigger <= 6", count, "paths", waves, "waves, peak", peak, "bound", d.upper)


def lottery():
    e = calibrated(feedback=True)
    target = replace(e.task.target, epsilon=F(1, 16), randomize=True)
    task = replace(e.task, target=target)
    result = optimize(task, work=Work(None))
    assert result.result.loss == target.epsilon
    assert tuple(w for w, _ in result.result.choice.parts) == (F(10, 69), F(59, 69))
    assert result.lower == result.upper == F(3045091, 282624)
    for idx in range(69):

        def toss(n, i=idx):
            assert n == 69
            return i

        out = e.play(result, 0, randbelow=toss)
        assert out.final and out.spent.exec == (12 if idx < 10 else 11)
    # Pre-dispatch verification must also cover a conditional path not drawn.
    proof = result.result
    steps = dict(proof.segments)
    tag = proof.choice.parts[1][1][0].tag
    s = steps[tag]
    rule = replace(s.switch.rule, cutoff=9)
    steps[tag] = replace(s, switch=replace(s.switch, rule=rule))
    try:
        replace(proof, segments=steps).execute(None, randbelow=None)
    except Denied as error:
        assert error.code == "CHANGED_GATE_CERTIFICATE"
    else:
        raise AssertionError("altered threshold accepted")
    for states in (0, 1, 2, 4, 8, 64):
        r = optimize(task, work=Work(states))
        assert r.ready and r.lower <= result.lower <= r.upper <= 20
        assert r.result.loss <= target.epsilon
        for i in range(4):
            assert e.play(r, i, randbelow=lambda n: n - 1).final
    print("69 draws, altered threshold refused, 6 bounded searches")


if __name__ == "__main__":
    comparisons()
    route()
    middle()
    lottery()
