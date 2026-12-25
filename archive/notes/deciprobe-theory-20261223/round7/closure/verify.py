"""Independent full-history oracle, raw conditional executions and cross-round checks."""

from collections import Counter
from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations, product
from math import prod

from round6.optimizer.robust import Outcome, select
from round7.complexity.adaptive import plan
from round7.complexity.join import forecast
from round7.complexity.probe import choose
from round7.control.planning import trigger
from round7.control.portfolio import affine
from round7.guarantees.bounds import Arc, qualify, stop_reserve
from round7.statistics.panels import population, ticket
from round7.statistics.receipts import Channel, interval

from .case import PRICES, SENSOR, compile_query, offers, run
from .case import execute as run_mixture


def worlds(r, side):
    hi, lo = Q(3, 4), Q(1, 4)
    probs = (hi, hi, lo, lo) if side == 0 else (lo, lo, hi, hi)
    rows = []
    for bits in product((0, 1), repeat=4):
        mass = prod(p if x else 1 - p for x, p in zip(bits, probs, strict=True))
        actual = tuple(x * y for x in bits[:2] for y in bits[2:])
        for symbol in range(2):
            w = r if symbol == side else 1 - r
            rows.append((mass * w, actual + (symbol,)))
    assert sum(a for a, _ in rows) == 1
    return rows


def nondominated(items):
    out = []
    best = -1
    for cost, success in sorted(set(items), key=lambda x: (x[0], -x[1])):
        if success > best:
            out.append((cost, success))
            best = success
    return out


def oracle(r, budget, k):
    """Raw outcomes only, no rules, posteriors, optimal charges or values from case.py."""
    rows = [(p / 2, x) for i in (0, 1) for p, x in worlds(r, i)]

    @lru_cache(None)
    def rec(pool, used, left, hits):
        mass = sum(rows[i][0] for i in pool)
        stop = [(Q(0), mass * hits)]
        if not mass or hits == k:
            return stop
        for a, fee in enumerate((2, 2, 2, 2, 1)):
            if used >> a & 1 or fee > left:
                continue
            children = [
                rec(
                    tuple(i for i in pool if rows[i][1][a] == bit),
                    used | 1 << a,
                    left - fee,
                    hits + bit * (a != 4),
                )
                for bit in (0, 1)
            ]
            for (c, x), (d, y) in product(*children):
                stop.append((c + d + mass * fee, x + y))
        return nondominated(stop)

    return rec(tuple(range(len(rows))), 0, budget, 0)


def mixed_fee(rows, t):
    costs = [c for c, v in rows if v >= t]
    for (c, x), (d, y) in combinations(rows, 2):
        if x < t < y:
            costs.append(c + (d - c) * Q(t - x, y - x))
    return min(costs, default=None)


def execute(b, k, r):
    evaluated = {}
    count = 0
    for item in offers(b, k, r):
        results = []
        for side in (0, 1):
            value = spent = ref = Q(0)
            for blind, (weight, raw) in product((0, 1), worlds(r, side)):
                if not weight:
                    continue
                calls = []

                def dispatch(key, calls=calls, raw=raw, b=b):
                    assert key not in calls
                    calls.append(key)
                    assert sum(PRICES[t] for t in calls) <= b
                    return raw[key]

                status, got, fee, trace = run(item.rule, b, k, lambda x=blind: x, dispatch)
                assert status == "DONE" and len(got) <= k and trace == tuple(calls)
                assert fee == sum(PRICES[t] for t in calls) <= item.rule.cap
                assert SENSOR not in got and all(t in calls and raw[t] for t in got)
                if SENSOR in calls:
                    assert raw[0] == 1 and calls.index(SENSOR) == 1
                counted = weight / 2
                value += counted * len(got)
                spent += counted * fee
                ref += counted * min(k, sum(raw[:4]))
                count += 1
            assert (value, spent) == (item.value, item.cost)
            results.append(Outcome(value, value - ref, spent))
        evaluated[str(item.rule)] = tuple(results)
    # Only fixed complete components enter the R6 comparison. A policy with a
    # fair blind choice is represented by its exact internal expected response.
    winner = select(evaluated, mode="worst")
    assert winner.value == compile_query(b, k, r).value
    return count


def check_join():
    tests = executed = fronts = 0
    for r, b, k in product((Q(i, 16) for i in range(8, 17)), (4, 5), (1, 2)):
        exact = oracle(r, b, k)
        tests += 1
        executed += execute(b, k, r)
        optimum = compile_query(b, k, r)
        assert (optimum.cost, optimum.value) == exact[-1]
        for t in {Q(j, 32) for j in range(18)} | {v for _, v in exact}:
            out = compile_query(b, k, r, floor=t)
            fee = mixed_fee(exact, t)
            assert (out.cost if out else None) == fee
            if out is not None:
                assert sum(p for p, _ in out.mix) == 1 and out.value >= t
                nodes = {x.rule: x for x in offers(b, k, r)}
                assert sum(nodes[x].value * p for p, x in out.mix) == out.value
                assert sum(nodes[x].cost * p for p, x in out.mix) == out.cost
            fronts += 1
    print("Join full strategy frontiers", tests, "quality targets", fronts, "paid paths", executed)


def thresholds():
    p, q, r = Q(3, 4), Q(1, 4), Q(3, 4)
    z = p * q
    for k in (1, 2):
        diag = forecast([p] * 2, [q] * 2, [(0, 0), (1, 1)], k)
        assert (diag.expected_hits, diag.expected_calls) == (
            (Q(87, 256), Q(29, 16)) if k == 1 else (Q(96, 256), 2)
        )
        assert plan(2, k, p, q).expected_hits == Q(87 if k == 1 else 123, 256)
    assert compile_query(5, 1, r).cost == Q(29, 8)
    a = compile_query(4, 2, r)
    d = compile_query(5, 2, r)
    assert (a.value, a.cost) == (Q(111, 256), 4)
    assert (d.value, d.cost) == (Q(117, 256), Q(67, 16))
    assert d.mix[0][1].after_hit == "pilot"
    assert a.mix[0][1].cap == 4 and run(a.mix[0][1], 5, 2, lambda: 0, lambda key: 1)[2] == 4
    for side in (0, 1):
        wrong = value = Q(0)
        for mass, row in worlds(1, side):
            error = Q(1) if row[0] else Q(1, 13)
            wrong += mass * error
            for bit, prob in ((side, 1 - error), (1 - side, error)):
                raw = (*row[:4], bit)
                result = run(d.mix[0][1], 5, 2, lambda: 0, raw.__getitem__)
                value += mass * prob * len(result[1])
        assert wrong == Q(1, 4) and value == Q(99, 256) < a.value
    t = Q(115, 256)
    out = compile_query(5, 2, r, floor=t)
    assert out.value == t and out.cost == Q(197, 48)
    assert sum(prob for prob, x in out.mix if x.after_miss) == Q(37, 39)
    # Cover every distinct draw, including the exact boundary between components.
    spent = hits = 0
    for draw in range(39):

        def uniform(n, i=draw):
            assert n == 39
            return i

        status, got, cost, trace = run_mixture(out, 5, 2, uniform, lambda key: int(key == 3))
        assert status == "DONE" and trace in ((0,), (0, 3))
        hits += len(got)
        spent += cost
    assert hits == 37 and spent == 39 * 2 + 2 * 37
    # Deferring the private draw until the first miss preserves the entire paid
    # history distribution, conditional even on each fixed environment row.
    for side in (0, 1):
        for _, row in worlds(r, side):
            compiled = Counter(
                run_mixture(out, 5, 2, lambda n, i=i: i, row.__getitem__) for i in range(39)
            )
            delayed = Counter()
            for i in range(39):
                if row[0]:
                    trace = (0, 4, 1 if row[4] else 2)
                else:
                    trace = (0, 3) if i < 37 else (0,)
                confirmed = tuple(key for key in trace if key < 4 and row[key])
                fee = sum(1 if key == 4 else 2 for key in trace)
                delayed["DONE", confirmed, fee, trace] += 1
            assert compiled == delayed
    assert {run_mixture(a, 4, 2, lambda n, x=i: x, lambda key: 1)[3] for i in (0, 1)} == {
        (0, 1),
        (0, 2),
    }
    for bad in (-1, 39, True):
        calls = []
        try:
            run_mixture(out, 5, 2, lambda n, x=bad: x, calls.append)
        except ValueError:
            assert not calls
        else:
            raise AssertionError("invalid draw accepted")
    assert min(c for c, v in oracle(r, 5, 2) if v >= t) == Q(67, 16)
    for b, accuracy in product((4, 5), (Q(1, 2), Q(5, 8), Q(2, 3), Q(3, 4), 1)):
        rows = oracle(accuracy, b, 2)
        feasible = b == 5 and accuracy >= Q(2, 3)
        actual = compile_query(b, 2, accuracy, floor=t)
        assert (actual is not None) == feasible == (rows[-1][1] >= t)
        assert mixed_fee(rows, t) == (actual.cost if actual else None)
    half = Q(1, 2)
    lines = [(half, half), (p, q), (q, p)]
    args = [(half, half), (1 - r, r), lines]
    assert [affine(*args, limit=i).value for i in range(3)] == [half, Q(9, 16), Q(5, 8)]
    delta = z * (affine(*args, limit=2).value - half)
    assert delta == d.value - a.value == Q(6, 256)
    assert trigger("blind", {"pilot": (delta, delta)}, witnesses=("pilot",)) == (
        "improve",
        "pilot",
        0,
    )
    low = compile_query(5, 2, Q(5, 8))
    assert qualify([(-d.cost,) * 2], [[(low.value - t, d.value - t)]]).status == "UNRESOLVED"
    # Execute the same blind policy until hit. Then switch to buying the sensor.
    # Loss is relative to staying blind at the observed paid state.
    arcs = [Arc((None,), (1,), 0, (0,), (0,)), Arc((0, None), (z, 1 - z), 0, (0, 0), (0, 0))]
    assert stop_reserve(arcs, (-delta / z, 0)) == (0, 0)
    assert stop_reserve(arcs, (delta / z, 0)) == (delta / z, delta)
    assert delta > d.value - t > 0 and a.value < t
    for invalid in (-1, None, "unavailable"):

        def broken(key, value=invalid):
            return value if key == 4 else 1

        assert run(d.mix[0][1], 5, 2, lambda: 0, broken) == ("UNSUPPORTED", (0,), 3, (0, 4))
    print(
        "threshold 2/3, static/blind/signal/known", 96, 111, 117, 123, "/256, floor cost", out.cost
    )


def probe_reports():
    pops = [population(z) for z in (True, False)]
    raw = ticket(pops, lambda row: sum(row[:3]) % 2)
    band = Channel(raw.rows, Q(1, 44))
    assert tuple(row[1] for row in raw.rows) == (Q(18, 22), Q(2, 22))
    for i in range(17):
        samples = []
        for pop, m in zip(pops, (i, 16 - i), strict=True):
            for row in pop:
                bits = sum(x << j for j, x in enumerate(row[:7]))
                samples.append((row[-1], bits, m))
        answer = choose(samples, 7, 3, exact=True)
        delta = Q(4 * Q(i, 16) - 3, 22)
        assert Q(answer.no_probe.lo, answer.mass) == Q(20, 22)
        assert Q(max(answer.now[0], answer.scan[0]), answer.mass) == Q(20, 22) + max(0, delta)
        assert answer.decision == ("MUST_PROBE_FIRST" if delta > 0 else "SKIP_SUFFICES")
    for j, mid, decision in ((6, -4, "retain"), (7, 0, "unresolved"), (8, 4, "improve")):
        f = Q(j, 11)
        bounds = interval((Q(1, 22), Q(-3, 22)), [band], [(1 - f, f)])
        assert bounds == (Q(mid - 1, 176), Q(mid + 1, 176))
        assert trigger("backups", {"ABC": bounds}, witnesses=("ABC",))[0] == decision
    print("17 explicit laws and three TV report gates verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_join()
    thresholds()
    probe_reports()
