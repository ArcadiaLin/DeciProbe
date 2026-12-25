"""T98 synthetic checks. Exhaustive labeled supports, paid replay and scale records."""

from dataclasses import replace
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import comb, factorial
from sys import argv
from time import process_time

if __package__:
    from .scaling import (
        Batch,
        Job,
        Missing,
        Probe,
        Receipt,
        _oracle,
        contrast,
        review,
        solve,
        witness,
    )
else:
    from scaling import (
        Batch,
        Job,
        Missing,
        Probe,
        Receipt,
        _oracle,
        contrast,
        review,
        solve,
        witness,
    )


def _beta(a, b):
    return F(factorial(a - 1) * factorial(b - 1), factorial(a + b - 1))


def _labeled(job):
    """Integrate each full candidate/signal vector once, without a posterior recursion."""
    keys = tuple((i, j) for i, n in enumerate(job.sizes) for j in range(n))
    size = max((p.width for p in job.probes), default=0)
    keys += tuple((-1, t) for t in range(size))
    for bits in product(range(2), repeat=len(keys)):
        readings = dict(zip(keys, bits, strict=True))
        j = sum(x if i < 0 or job.signs[i] > 0 else 1 - x for (i, _), x in readings.items())
        mass = _beta(job.alpha + j, job.beta + len(keys) - j) / _beta(job.alpha, job.beta)
        yield mass, readings


def _brute(job, rows, enabled):
    """All labeled wave subsets; branches use every ordered raw bit and hard possibility."""

    def actions(paid):
        for batch in job.batches:
            parts = []
            for i, n in enumerate(batch.counts):
                pool = ((i, j) for j in range(job.sizes[i]) if (i, j) not in paid)
                parts.append(tuple(combinations(pool, n)))
            for selection in product(*parts):
                yield batch.fee, sum(selection, ()), True
        if enabled and (-1, 0) not in paid:
            for panel in job.probes:
                yield panel.fee, tuple((-1, t) for t in range(panel.width)), False

    @cache
    def walk(paid, remaining, ids, hits):
        best = min(hits, job.k) * sum(rows[i][0] for i in ids)
        for fee, keys, direct in actions(paid):
            if fee > remaining:
                continue
            by_reply = {}
            for j in ids:
                response = tuple(rows[j][1][key] for key in keys)
                by_reply.setdefault(response, []).append(j)
            value = sum(
                walk(
                    paid.union(keys),
                    remaining - fee,
                    tuple(group),
                    hits + (sum(bits) if direct else 0),
                )
                for bits, group in by_reply.items()
            )
            best = max(best, value)
        return best

    return walk(frozenset(), job.budget, tuple(range(len(rows))), 0)


def _replay(plan, job, rows, enabled):
    value = F(0)
    for mass, layout in rows:

        def observe(order, layout=layout):
            return Receipt(tuple(layout[k] for k in order.keys), order.fee)

        done = plan.execute(observe)
        assert done.status == "FROZEN" and done.spent <= job.budget
        assert done.spent == sum(z.fee for _, z in done.records)
        paid = set()
        good = []
        for t, (o, z) in enumerate(done.records):
            assert plan.next(done.records[:t]) == o
            assert len(set(o.keys)) == len(o.keys) and not paid.intersection(o.keys)
            if o.kind == "S4":
                assert enabled and (-1, 0) not in paid
                assert o.keys == tuple((-1, i) for i in range(len(o.keys)))
                assert Probe(len(o.keys), z.fee) in job.probes
            else:
                assert o.kind == "S0" and all(i >= 0 for i, _ in o.keys)
                counts = tuple(sum(i == j for i, _ in o.keys) for j in range(len(job.sizes)))
                assert Batch(counts, z.fee) in job.batches
                good.extend(k for k in o.keys if layout[k])
            paid.update(o.keys)
        assert plan.next(done.records) is None
        assert plan.freeze(done.records) == done.returned == tuple(good[: job.k])
        value += mass * len(done.returned)
    return value


def _tiny():
    batches = tuple(
        Batch(x, c) for x, c in (((1, 0), 1), ((0, 1), 1), ((2, 0), 2), ((0, 2), 2), ((1, 1), 1))
    )
    base = Job((2, 2), (1, -1), batches, (Probe(2, 1), Probe(1, 1)), 3, 2, 1, 1, True)
    jobs = [replace(base, budget=b, k=k, alpha=a) for b, k, a in product((1, 2, 3), (1, 3), (1, 2))]
    jobs.extend(
        (
            replace(base, k=0),
            replace(base, budget=0),
            replace(base, batches=()),
            replace(base, sizes=(1, 0)),
            replace(base, signs=(-1, -1), beta=4),
            replace(base, batches=(Batch((2, 0), 2), Batch((0, 2), 2)), k=2, beta=2),
            replace(
                base,
                sizes=(1, 2, 1),
                signs=(1, -1, 1),
                batches=(
                    Batch((1, 0, 0), 1),
                    Batch((0, 0, 1), 1),
                    Batch((0, 1, 0), 1),
                    Batch((0, 1, 1), 2),
                ),
            ),
        )
    )
    replays = cuts = 0
    for job in jobs:
        rows = tuple(_labeled(job))
        assert sum(x for x, _ in rows) == 1
        for enabled in (False, True):
            target = _brute(job, rows, enabled)
            previous = (F(0), F(job.k))
            for limit in (0, 1, 3, None):
                report = solve(job, probe=enabled, limit=limit)
                assert previous[0] <= report.lower <= target <= report.upper <= previous[1]
                assert report.baseline <= report.lower
                assert _replay(report, job, rows, enabled) == report.lower
                replays += len(rows)
                previous = report.lower, report.upper
                if limit is not None:
                    assert report.expanded <= limit
                    cuts += int(report.cut > 0)
                else:
                    assert report.complete and report.cut == 0
                    assert _replay(report.baseline_plan, job, rows, False) == report.baseline
                    replays += len(rows)
    print("labeled problems", 2 * len(jobs), "cut runs", cuts, "paid replays", replays)


def _integrals():
    # Independent integral on [1/2,1] via the binomial theorem.
    def half(x, y):
        return sum(
            (-1) ** i * comb(y - 1, i) * (1 - F(1, 2 ** (x + i))) / (x + i) for i in range(y)
        )

    checks = 0
    for a, b, n in product(range(1, 4), range(1, 4), range(7)):
        for k in range(n + 1):
            value = sum(
                min(k, j) * comb(n, j) * (half(a + j, b + n - j) + half(b + j, a + n - j))
                for j in range(n + 1)
            ) / _beta(a, b)
            assert _oracle(a, b, n, k) == value
            checks += 1
    print("polynomial integral checks", checks)


def _sequences(job):
    """Independent raw-vector recursion for saturated supply. No aggregate wave law."""
    assert min(job.sizes) >= max(sum(m.counts) for m in job.batches) * job.budget

    @cache
    def values(budget, k, a, b, unused):
        result = {}
        for x in job.batches + (job.probes if unused else ()):
            if x.fee > budget or k == 0:
                continue
            scout = type(x) is Probe
            signs = (
                (1,) * x.width
                if scout
                else tuple(job.signs[i] for i, n in enumerate(x.counts) for _ in range(n))
            )
            counts = {}
            for raw in product((0, 1), repeat=len(signs)):
                y = sum(z if s > 0 else 1 - z for z, s in zip(raw, signs, strict=True))
                hits = 0 if scout else sum(raw)
                counts[y, hits] = counts.get((y, hits), 0) + 1
            total = F(0)
            for (y, hits), mult in counts.items():
                aa, bb = a + y, b + len(signs) - y
                child = values(budget - x.fee, max(0, k - hits), aa, bb, unused and not scout)
                total += mult * _beta(aa, bb) * (min(k, hits) + max(child.values(), default=0))
            result[x] = total / _beta(a, b)
        return result

    return values


def _effects():
    job = witness()
    short = contrast(job, limit=1)
    both = contrast(job)
    assert both.disabled.lower == both.disabled.baseline == F(817, 210)
    assert both.enabled.lower == F(85049, 19448)
    assert short.gain[0] == both.gain[0] == both.gain[1] == F(985637, 2042040)
    assert contrast(replace(job, probes=(Probe(9, 2),))).gain == (0, 0)
    first = both.plan.next()
    assert first.kind == "S4" and first.fee == 1
    for n in range(10):
        z = Receipt((1,) * n + (0,) * (9 - n), 1)
        second = both.plan.next(((first, z),))
        assert second.keys == tuple((int(n < 5), j) for j in range(7)) and second.fee == 3
    print(
        "pay 1, lose a direct slot",
        both.disabled.lower,
        both.enabled.lower,
        "gain",
        both.gain[0],
        "pay 2 gain 0",
    )

    quick = _sequences(job)
    wrong = (
        sum(
            quick(3, 5, 1 + j, 10 - j, False)[Batch((0, 7) if j >= 5 else (7, 0), 3)]
            for j in range(10)
        )
        / 10
    )
    assert wrong == F(36501, 19448) < both.disabled.lower
    assert max(quick(4, 5, 1, 1, True).values()) == both.enabled.lower
    assert max(quick(4, 5, 1, 1, False).values()) == both.disabled.lower
    tight = contrast(replace(job, k=3))
    assert tight.enabled.lower == tight.disabled.lower == F(607, 210)
    scores = quick(4, 3, 1, 1, True)
    assert scores[Probe(9, 1)] < tight.enabled.lower
    print("wrong signal orientation", wrong, "K=3 optimal without signal", tight.disabled.lower)

    delayed = replace(job, alpha=2, budget=7, k=14)
    pair = contrast(delayed)
    raw = _sequences(delayed)
    scores = raw(7, 14, 2, 1, True)
    leader = Batch((7, 0), 3)
    assert scores.pop(leader) == pair.enabled.lower == F(8595097, 831402)
    assert max(scores.values()) == F(5782, 561) < pair.enabled.lower
    assert max(raw(7, 14, 2, 1, False).values()) == pair.disabled.lower == F(1580, 153)
    assert pair.gain == (F(9377, 831402),) * 2
    o = pair.plan.next()
    assert o.keys == tuple((0, i) for i in range(7))
    for h in range(8):
        q = raw(4, 14 - h, 2 + h, 8 - h, True).copy()
        winner = Probe(9, 1) if h == 3 else Batch((0, 8) if h < 3 else (8, 0), 4)
        assert q.pop(winner) > max(q.values())
        nxt = pair.plan.next(((o, Receipt((1,) * h + (0,) * (7 - h), 3)),))
        assert (nxt.kind == "S4") == (h == 3)
        if h != 3:
            assert all(i == int(h < 3) for i, _ in nxt.keys)
    print("delayed only at 3/7", pair.disabled.lower, pair.enabled.lower, "gain", pair.gain[0])


def _reject():
    def rejects(error, f):
        try:
            f()
        except error:
            return
        raise AssertionError("missing rejection")

    j = witness()
    plan = solve(j)
    o = plan.next()
    rejects(Missing, lambda: replace(j, complete=False))
    rejects(ValueError, lambda: replace(j, alpha=0))
    rejects(ValueError, lambda: solve(j, limit=-1))
    rejects(ValueError, lambda: plan.freeze())
    rejects(ValueError, lambda: plan.next(((replace(o, fee=2), Receipt((0,) * 9, 1)),)))
    rejects(Missing, lambda: plan.next(((o, Receipt((True,) * 9, 1)),)))
    for z in (Receipt((), 1), Receipt((0,) * 9, 2), Receipt((0,) * 9, 9)):
        failed = plan.execute(lambda wave, z=z: z)
        assert failed.status == "SUPPORT_FAILURE" and not failed.returned
        assert failed.spent == z.fee and len(failed.records) == 1
    print("invalid inputs and unsupported receipts rejected")


def _extreme_inputs():
    huge = 10**20
    one = Job((1,), (1,), (Batch((1,), 1),), (), 1, 1, huge, 1, True)
    result = solve(one, limit=0)
    assert result.lower == F(huge, huge + 1) and result.upper >= result.lower
    huge_price = replace(
        witness(),
        budget=4 * huge,
        batches=tuple(replace(m, fee=m.fee * huge) for m in witness().batches),
        probes=(Probe(9, huge),),
    )
    for limit in (0, 1, None):
        scaled, original = solve(huge_price, limit=limit), solve(witness(), limit=limit)
        assert scaled.capacity_mode == "SPARSE"
        assert (scaled.lower, scaled.upper, scaled.states) == (
            original.lower,
            original.upper,
            original.states,
        )
    dense = replace(one, sizes=(huge,), budget=huge)
    plan = solve(dense, limit=0)
    assert plan.capacity_mode == "RATE" and plan.bound_mode == "MOMENT"
    assert plan.execute(lambda o: Receipt((0,), 1)).spent == 128
    stopped = solve(dense, limit=1)
    assert stopped.execute(lambda o: Receipt((0,), 1)).spent == 129
    small = replace(witness(), sizes=(2, 2), budget=huge, alpha=huge, probes=(Probe(2, 1),))
    levels = (0, 1, 2, 3, 5, 10, 15, 20, None)
    for x in (one, small, replace(witness(), alpha=huge), replace(small, alpha=1)):
        prior = (0, x.k)
        for limit in levels:
            report = solve(x, limit=limit)
            assert report.bound_mode == "MOMENT"
            assert prior[0] <= report.lower <= report.upper <= prior[1]
            prior = report.lower, report.upper
        assert report.complete
    print("10^20 concentration, money and stocks: sparse rescaling, rate bound, monotone cuts")


def _screening():
    modest = Job(
        (1, 3, 3),
        (1, 1, -1),
        (Batch((1, 0, 0), 1), Batch((1, 3, 0), 2), Batch((1, 0, 3), 2)),
        (Probe(1, 1),),
        3,
        4,
        1,
        1,
        True,
    )
    d = contrast(modest)
    assert d.gain == (F(1, 2),) * 2 and d.enabled.next().kind == "S4"
    for b in (False, True):
        rows = tuple(_labeled(modest))
        assert _brute(modest, rows, b) == (d.enabled if b else d.disabled).lower
    plentiful = replace(modest, sizes=(3, 3, 3))
    assert contrast(plentiful).gain == (0, 0)
    alt = review(solve(plentiful)).options[0]
    assert alt.replaced_by.action == modest.batches[0] and alt.replaced_by.waves == 1
    w = replace(plentiful, probes=(Probe(2, 2),))
    assert review(solve(w)).options[0].replaced_by.waves == 2
    large = replace(w, probes=(Probe(2, 2), Probe(3, 2)))
    assert review(solve(large)).options[0].replaced_by.action == Probe(3, 2)
    trials = pruned = 0
    for stock, cap, k, fee, signs in product(
        (1, 2, 6), (2, 3, 4, 6), (1, 3), (1, 2, 3), ((1, -1), (1, 1))
    ):
        job = Job(
            (stock, 3),
            signs,
            (Batch((1, 0), 1), Batch((0, 2), 2), Batch((1, 1), 2)),
            (Probe(2, fee), Probe(1, 2)),
            cap,
            k,
            2,
            3,
            True,
        )
        exact = solve(job, screen=False)
        checked = solve(job)
        assert exact.complete and checked.complete and exact.lower == checked.lower
        pruned += checked.pruned
        trials += 1
        for limit in (0, 1, 5):
            result = solve(job, limit=limit)
            assert result.lower <= exact.lower <= result.upper
            assert review(result).lower == result.lower
            path = result.execute(lambda order: Receipt((0,) * len(order.keys), order.fee))
            for j in range(len(path.records) + 1):
                r = review(result, path.records[:j])
                assert r.lower <= r.upper and r.order == result.next(path.records[:j])
                if r.options:
                    assert max(v.lower for v in r.options if v.lower is not None) == r.lower
                    assert max(v.upper for v in r.options if v.upper is not None) == r.upper
                else:
                    assert r.locked or r.order is None
    print("stock counterexample 5/2 vs 2, screened comparisons", trials, "eliminations", pruned)


def _large(timing):
    job = replace(witness(), budget=12, k=13)
    target = F(193990823087, 15123958200)
    print("probe limit expanded states cut lower upper")
    for flag in (False, True):
        for limit in (0, 1, 500, None):
            start = process_time()
            r = solve(job, probe=flag, limit=limit)
            duration = process_time() - start
            assert r.baseline == F(56166321, 4828850)
            assert r.lower <= target <= r.upper
            if limit is None:
                assert r.lower == r.upper
                same = solve(replace(job, sizes=(28, 28)), probe=flag)
                assert (r.lower, r.states, r.expanded) == (same.lower, same.states, same.expanded)
            for bit in (0, 1):
                run = r.execute(lambda wave, bit=bit: Receipt((bit,) * len(wave.keys), wave.fee))
                assert run.status == "FROZEN" and run.spent <= job.budget
                assert r.freeze(run.records) == run.returned
            print(
                int(flag),
                limit,
                r.expanded,
                r.states,
                r.cut,
                f"{float(r.lower):.8f}",
                f"{float(r.upper):.8f}",
                *(("cpu", f"{duration:.6f}") if timing else ()),
            )


if __name__ == "__main__":
    _tiny()
    _integrals()
    _effects()
    _reject()
    _extreme_inputs()
    _screening()
    _large("--time" in argv)
