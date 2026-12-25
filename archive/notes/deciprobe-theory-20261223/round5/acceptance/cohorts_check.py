"""T118. Integer hull witnesses, class reuse, finite quota changes and transfer limits."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random

from engine.calibrated_example import pooled_sample
from engine.cohorts import Cell, concave_upper, layer_bound, summarize
from engine.explain import describe
from engine.running import Receipt
from engine.sample_bounds import upper
from engine.wire import parse
from engine.workflow import Work, compare, optimize
from physical import Bill, Feedback, Gate

from .cohort_oracle import lp


def rounding():
    checks = 0
    for n in (0, 1, 2, 3, 5, 7, 11, 16, 23, 37, 60):
        for bits in (1, 2, 4, 8, 13):
            for risk in (F(1, 2), F(1, 90), F(1, 1279)):
                values = []
                for k in range(n + 1):
                    g = concave_upper(n, k, risk, bits)
                    # A finer *ordinary* upper grid brackets the exact KL endpoint.
                    fine = max(32, bits + 16)
                    ub = upper(n, k, risk, fine)
                    assert ub <= g <= ub + F(1, 2**bits) and g <= 1
                    values.append(g)
                    checks += 1
                assert values[-1] == 1 and values == sorted(values)
                assert all(a + c <= 2 * b for a, b, c in zip(values, values[1:], values[2:]))
    print("dyadic concavity and error", checks)


def transport():
    trials = 0
    rng = Random(118)
    for r in (1, 2, 3):
        for _ in range(96):
            n = rng.randrange(21)
            fees = tuple(rng.randrange(12) for _ in range(r))
            samples = [rng.randrange(r + 1) for _ in range(n)]
            sizes = tuple(samples.count(i) for i in range(r))
            tv = F(rng.randrange(9), 8)
            caps = tuple(concave_upper(n, k, F(1, 90), 4) for k in range(n + 1))

            def limit(k, caps=caps, tv=tv):
                return min(F(1), caps[k] + tv)

            value = layer_bound(fees, sizes, limit)
            # Independent LP, plus explicit source and target distributions attaining it.
            source = {}
            target = {}
            for mask in range(1, 1 << r):
                k = sum(v for i, v in enumerate(sizes) if mask >> i & 1)
                source[mask] = caps[k]
                target[mask] = limit(k)
            assert lp(fees, target) == value
            order = sorted(range(r), key=lambda i: -fees[i])
            witnesses = []
            for table in (source, target):
                x = [0] * (r + 1)
                mask = 0
                for idx in order:
                    previous = table.get(mask, 0)
                    mask |= 1 << idx
                    x[idx] = table[mask] - previous
                x[-1] = 1 - sum(x)
                assert min(x) >= 0
                for mask, cap in table.items():
                    assert sum(v for j, v in enumerate(x) if mask >> j & 1) <= cap
                witnesses.append(x)
            assert sum(abs(a - b) for a, b in zip(*witnesses, strict=True)) <= 2 * tv
            assert sum(v * fees[j] for j, v in enumerate(witnesses[-1][:-1])) == value
            trials += 1
    print("subset LP and source-to-target witnesses", trials)


def example():
    def exact(f):
        def limit(m):
            return f(7, m, F(1, 90), 4)

        values = (3, 2, 1)
        combined = (6, 3, 3)
        counts = (1, 1, 1)
        caps = [0] + [limit(i.bit_count()) for i in range(1, 8)]
        estimate = layer_bound(values, counts, limit)
        return lp(values, caps), estimate, lp(combined, caps)

    ordinary = exact(upper)
    adjusted = exact(concave_upper)
    assert ordinary[:2] == (F(39, 16), F(5, 2))
    assert adjusted == (F(641, 256), F(641, 256), F(159, 32))
    print("raw LP and bound", *ordinary[:2], "corrected", *adjusted[:2])
    print("two tariffs, separate", 2 * adjusted[1], "same unknown law", adjusted[2])


def calibrated():
    gate = Gate()
    closed, full, left, right = (1, 0, 0, 0), (0, 0, 0, 1), (0, 1, 0, 0), (0, 0, 1, 0)
    pairs = (
        [(closed, (0, 0))] * 184
        + [(full, (1, 1))] * 7
        + [((), (1, 1))]
        + [(left, (1, 0))] * 44
        + [(left, (1, 1))] * 16
        + [(right, (0, 1))] * 4
    )

    def tally(rows):
        return summarize("S2", 2, gate, rows, threshold=F(1, 2), tie_positive=True)

    task, w = parse(pooled_sample())
    cal = task.target.calibration
    group = cal.cohorts[0]
    assert set(tally(pairs)) == set(group.cells)
    assert set(tally(reversed(pairs))) == set(group.cells)
    assert cal.alpha == F(1, 90) and group.tests == 9
    for pair in ((None, (0, 0)), (left, (1,)), ((0, 1, 1, 0), (0, 1)), (left, (True, False))):
        try:
            tally([pair])
        except (TypeError, ValueError):
            continue
        raise AssertionError(pair)
    for cell in (
        Cell("closed", 1, 1, 4),
        Cell("full", 1, 0, 2),
        Cell(0, 2, 0, 1),
        Cell(2, 1, 1, 2),
    ):
        try:
            replace(group, cells=(cell,))
        except ValueError:
            continue
        raise AssertionError(cell)
    for patch in ({"version": "obsolete"}, {"fixed": False}, {"tie_positive": False}):
        job = replace(task, target=replace(task.target, calibration=replace(cal, **patch)))
        assert optimize(job, work=w).status == "MISSING"
    r = optimize(task, work=w)
    summary = describe(r, details=True)
    assert summary["model"]["comparison_count"] == 9
    gates = [s["calibration"] for s in summary["menu"] if s["calibration"]]
    assert [x["mean_fallback"] for x in gates] == [F(37, 32), F(79, 32)]
    assert [x["tv"] for x in gates] == [0, F(1, 128)]
    for x in (
        replace(group, cells=()),
        replace(group, targets=tuple(replace(t, tv=1) for t in group.targets)),
    ):
        job = replace(task, target=replace(task.target, calibration=replace(cal, cohorts=(x,))))
        old = optimize(job, work=w)
        assert old.result.loss == 0
        assert old.lower == old.upper == 16
    print(
        "256 pairs in 5 cells, shared risk",
        cal.alpha,
        "tariffs",
        *(x["mean_fallback"] for x in gates),
    )


def portfolios():
    replies = ((1, 0, 0, 0), (0, 0, 0, 1), (0, 1, 0, 0), (0, 0, 1, 0), ())
    paths = 0
    for budget in (16, 22, 23, 25, 26):
        doc = pooled_sample()
        doc["query"]["budget"]["caps"]["exec"] = budget
        task, w = parse(doc)
        d = optimize(task, work=w)
        assert d.lower == d.upper <= d.baseline == 16 and d.result.loss <= F(1, 16)
        cut = optimize(task, work=Work(0))
        assert cut.ready and cut.lower <= d.lower <= cut.upper
        tags = tuple(s.tag for s in d.result.choice.parts[0][1])
        if budget < 23:
            assert d.upper == 16 and all(t.startswith("batch") for t in tags)
        if budget in (23, 25):
            trigger = d.result.segments[tags[0]].switch
            assert trigger.rule.cutoff == (3 if budget == 23 else 9)
        if budget == 26:
            assert d.upper == F(374232865, 33554432) and d.result.loss == F(11, 256)
            assert all(t.startswith("gate") for t in tags)
        test = compare(task, work=w, kinds=("S2",))
        assert test.gain == (16 - d.lower,) * 2
        for i, j in product(replies, repeat=2):
            data = {"S2.0.L.0.1": i, "S2.0.L.2.3": j}

            def observe(ticket, data=data, task=task):
                charged = task.board.price(None, ticket.requests)
                reads = tuple(data.get(r.key, (1,)) for r in ticket.requests)
                return Receipt(ticket, Feedback(reads, Bill(exec=sum(charged))))

            out = d.execute(observe)
            assert (
                out.final and not out.unresolved and not out.overspent and out.spent.exec <= budget
            )
            paths += 1
    doc = pooled_sample()
    doc["query"]["k"] = 2
    task, w = parse(doc)
    res = optimize(task, work=w)
    assert res.lower == res.upper == 16 and res.result.loss == 0
    assert all(x.bound.mean_missed == F(1, 16) for x in res.result.segments.values() if x.bound)
    print("budgets 16 22 23 25 26, paths", paths, "switches 3 9, K=2 direct", res.upper)


if __name__ == "__main__":
    rounding()
    transport()
    example()
    calibrated()
    portfolios()
