"""Independent finite labeled checks of T98.5. Standard library and synthetic CPU only."""

import sys
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from random import Random
from time import process_time

if __package__:
    from . import exchange as api
else:
    import exchange as api


def _inventory(sizes):
    return tuple((i, j) for i, n in enumerate(sizes) for j in range(n))


def _oracle(job, worlds, signal=None):
    """Enumerate legal labeled waves and observations. Equal mass per supplied layout."""
    items = _inventory(job.sizes)
    cases = tuple(range(len(worlds)))

    @cache
    def step(remaining, possible, cash, hits, unused):
        best = min(hits, job.k) * len(possible)
        for a in job.batches:
            if a.fee > cash:
                continue
            choices = [
                tuple(combinations([j for j in remaining if items[j][0] == i], d))
                for i, d in enumerate(a.counts)
            ]
            for wave in product(*choices):
                selected = tuple(j for group in wave for j in group)
                rest = tuple(j for j in remaining if j not in selected)
                branches = {}
                for t in possible:
                    obs = tuple(worlds[t][j] for j in selected)
                    branches.setdefault(obs, []).append(t)
                value = sum(
                    step(rest, tuple(group), cash - a.fee, hits + sum(obs), unused)
                    for obs, group in branches.items()
                )
                best = max(best, value)
        if unused and signal is not None:
            for p in job.probes:
                if p.fee > cash:
                    continue
                parts = {}
                for t in possible:
                    code = signal(worlds[t])
                    assert 0 <= code < 2**p.width
                    parts.setdefault(code, []).append(t)
                best = max(
                    best,
                    sum(
                        step(remaining, tuple(group), cash - p.fee, hits, False)
                        for group in parts.values()
                    ),
                )
        return best

    return F(step(tuple(range(len(items))), cases, job.budget, 0, True), len(cases))


def _replay(plan, bound, world):
    labels = dict(zip(_inventory(plan.job.sizes), world, strict=True))
    history = []
    expected = []
    while (o := plan.next(history)) is not None:
        assert o.kind == "S0" and len(expected) < plan.job.k
        bits = tuple(labels[k] for k in o.keys)
        expected.extend(k for k in o.keys if labels[k])
        history.append((o, api.Receipt(bits, o.fee)))
    frozen = plan.freeze(history)
    assert frozen == tuple(expected[: plan.job.k])
    report = bound.execute(lambda o: api.Receipt(tuple(labels[k] for k in o.keys), o.fee))
    stream = plan.execute(lambda o: api.Receipt(tuple(labels[k] for k in o.keys), o.fee))
    assert stream.status == "FROZEN" and stream.records == tuple(history)
    assert stream.returned == frozen and stream.spent == report.spent.exec
    assert report.status == "FROZEN" and bound.returned(report) == frozen
    assert report.spent == api.Bill(exec=sum(z.fee for _, z in history))
    assert report.spent.exec <= plan.job.budget
    assert len(report.frame.state.history) == len(history) == len(report.records)
    for turn, ((o, z), record) in enumerate(zip(history, report.records, strict=True)):
        assert bound.ticket(o, turn) == record.ticket and bound.order(record.ticket) == o
        assert record.receipt.feedback == bound.feedback(o, z)
        assert record.reserve == (0, o.fee, 0, 0)
    return len(frozen)


def _labeled():
    table = tuple(
        api.Batch(c, p)
        for c, p in (((1, 0), 2), ((0, 1), 3), ((1, 1), 3), ((2, 0), 3), ((0, 2), 5))
    )
    job = api.Job((2, 2), table, 5, 1, (api.Probe(3, 1),), True, True)
    tests = paths = 0
    layouts = tuple(product((0, 1), repeat=4))
    cases = [tuple(w for w in layouts if sum(w) == t) for t in range(5)] + [layouts]
    for cash, k in product((0, 3, 5, 7), (0, 1, 2, 4)):
        j = replace(job, budget=cash, k=k)
        result = api.solve(j)
        b = result.bridge(scope=f"test-{cash}-{k}")
        scores = {w: _replay(result, b, w) for w in layouts}
        paths += len(scores)
        gate = None
        if cash:
            residual = replace(j, budget=cash - 1, probes=())
            gate = api.solve(residual)
        for worlds in cases:
            actual = F(sum(scores[w] for w in worlds), len(worlds))
            assert actual == _oracle(j, worlds, sum) == _oracle(j, worlds)
            if gate is not None:
                forced = _oracle(residual, worlds)
                assert forced <= actual
                if worlds is layouts:
                    assert (forced == actual) == (k == 0 or gate.lower == result.lower)
            tests += 1
    empty = api.solve(replace(job, sizes=(0, 0), batches=()))
    assert _replay(empty, empty.bridge(scope="empty"), ()) == 0
    nonempty = api.solve(job)
    bound = nonempty.bridge(scope="fault")
    for fee in (0, nonempty.next().fee, job.budget + 1):
        failure = bound.execute(lambda o, fee=fee: api.Receipt((2,) * len(o.keys), fee))
        stream = nonempty.execute(lambda o, fee=fee: api.Receipt((2,) * len(o.keys), fee))
        assert stream.status == "SUPPORT_FAILURE" and stream.spent == fee
        assert failure.spent == api.Bill(exec=fee) and failure.status == "SUPPORT_FAILURE"
        assert failure.overspent == (fee > job.budget) and bound.returned(failure) is None

    def lost(order):
        raise OSError("receipt missing")

    failed = nonempty.execute(lost)
    assert failed.spent is None and failed.returned is None and len(failed.records) == 1
    for bit in ("exchangeable", "complete"):
        try:
            replace(job, **{bit: False})
        except api.Missing:
            continue
        raise AssertionError("missing guarantee accepted")
    print("labeled oracle cases", tests, "T95 paths", paths, "+ empty, paid faults", 3)


def _pack(job):
    """Raw table with all affordable multiplicities. No stock tightening before enumeration."""
    best = fixed = 0
    for amounts in product(*(range(job.budget // x.fee + 1) for x in job.batches)):
        pairs = tuple(zip(amounts, job.batches, strict=True))
        if sum(n * x.fee for n, x in pairs) > job.budget:
            continue
        used = [sum(n * x.counts[i] for n, x in pairs) for i in range(len(job.sizes))]
        if all(n <= cap for n, cap in zip(used, job.sizes, strict=True)):
            best = max(best, sum(used))
            if sum(n > 0 for n in amounts) <= 1:
                fixed = max(fixed, sum(used))
    return fixed, best


def _boxes():
    random = Random(872)
    shapes = ((1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (3, 1), (2, 2), (1, 3))
    splits = 0
    tests = 300
    for _ in range(tests):
        batch = tuple(
            api.Batch(shape, random.randrange(1, 8))
            for shape in random.sample(shapes, random.randrange(1, 5))
        )
        job = api.Job(
            (random.randrange(9), random.randrange(9)),
            batch,
            random.randrange(12),
            random.randrange(5),
            (),
            True,
            True,
        )
        baseline, exact = _pack(job)
        plan = api.solve(job)
        assert plan.complete and plan.lower == exact and not plan.pending
        assert plan.baseline == baseline == plan.fixed().lower
        low, high = baseline, sum(job.sizes)
        for limit in range(plan.expanded + 1):
            p = api.solve(job, limit=limit)
            assert p.expanded == limit and low <= p.lower <= exact <= p.upper <= high
            low, high = p.lower, p.upper
            assert p.max_fee <= job.budget
            assert sum(sum(a.counts) * n for a, n in p.runs) == p.lower
            assert all(
                sum(a.counts[i] * n for a, n in p.runs) <= cap for i, cap in enumerate(job.sizes)
            )
            assert bool(p.pending) == (not p.complete)
        splits += plan.expanded
    print("raw packings", tests, "splits", splits)


def _gaps():
    checked = 0
    for n in range(10):
        worlds = tuple(product((0, 1), repeat=n))
        groups = tuple(tuple(w for w in worlds if sum(w) == t) for t in range(n + 1))
        for k in range(n + 2):
            truth = [
                [F(sum(min(k, sum(w[:m])) for w in group), len(group)) for group in groups]
                for m in range(n + 1)
            ]
            for u in range(n + 1):
                for low in range(u + 1):
                    gains = [x - y for x, y in zip(truth[u], truth[low], strict=True)]
                    t, gap = api.sharp_gap(n, k, low, u)
                    assert gains[t] == gap == max(gains)
                    assert u * gap <= (u - low) * min(k, u)
                    checked += 1
    t, gap = api.sharp_gap(20, 1, 3, 6)
    job = api.Job((20,), (api.Batch((3,), 1),), 2, 1, (), True, True)
    shorter = api.solve(job).prefix(3)
    assert shorter.gap == F(1, 2)
    assert (t, gap) == shorter.sharp() == (4, F(1379, 4845))
    print("sharp gaps", checked, "N=20 K=1 L=3 U=6 worst", t, gap)


def _failures():
    # These laws have no exchangeability attestation. Use only the raw labeled oracle.
    @dataclass(frozen=True)
    class Menu:
        sizes: tuple
        batches: tuple
        budget: int
        k: int
        probes: tuple

    job = Menu((1, 1), (api.Batch((1, 0), 2), api.Batch((0, 1), 2)), 3, 1, (api.Probe(1, 1),))
    worlds = ((1, 0), (0, 1))
    blind = _oracle(job, worlds)
    pointed = _oracle(job, worlds, lambda w: w[0])
    assert blind == F(1, 2) and pointed == 1
    for world in worlds:
        assert _oracle(job, (world,)) == 1
        assert [_oracle(replace(job, batches=(a,)), (world,)) for a in job.batches] == list(world)
    group = replace(
        job, sizes=(2, 2), budget=1, batches=(api.Batch((2, 0), 1), api.Batch((1, 1), 1)), probes=()
    )
    correlated = ((1, 1, 0, 0), (0, 0, 1, 1))
    single, cross = (_oracle(replace(group, batches=(a,)), correlated) for a in group.batches)
    assert single == F(1, 2) and cross == 1
    print("failed symmetry, blind -> pointed", blind, pointed, "cluster -> cross", single, cross)


def _large():
    table = tuple(
        api.Batch(s, p)
        for s, p in [
            ((1, 0), 5),
            ((0, 1), 7),
            ((7, 1), 17),
            ((0, 6), 15),
            ((4, 4), 15),
            ((6, 0), 9),
        ]
    )
    job = api.Job((61327, 44861), table, 99078, 125, (api.Probe(4, 45),), True, True)
    before = process_time()
    exact = api.solve(job)
    elapsed = process_time() - before
    single = api.solve(replace(job, batches=tuple(a for a in table if 0 in a.counts)))
    panel = api.solve(replace(job, budget=job.budget - job.probes[0].fee, probes=()))
    disabled = api.solve(replace(job, probes=()))
    assert disabled.runs == exact.runs and disabled.lower == exact.upper == 64476
    assert exact.baseline == 61326 and single.lower == 64159 and panel.lower == 64454
    print(
        "N",
        sum(job.sizes),
        "fixed",
        exact.baseline,
        "no mixed",
        single.lower,
        "panel first",
        panel.lower,
        "no panel",
        disabled.lower,
    )
    for limit in (0, 8, 32, 64, 100, None):
        plan = api.solve(job, limit=limit)
        assert plan.lower <= exact.lower <= plan.upper
        print(
            "limit",
            limit,
            "bounds",
            plan.lower,
            plan.upper,
            "split",
            plan.expanded,
            "live",
            plan.pending,
            "gap<=",
            plan.gap,
        )
    if "--time" in sys.argv:
        print("one exact planning CPU", format(elapsed, ".6f"), "s")
    small = exact.prefix(20)
    b = small.bridge(scope="small", max_items=20)
    assert not small.complete and small.lower == 18 and small.upper == 64476
    assert b.prefixes == (18, 0)
    assert b.returned(b.execute(lambda o: api.Receipt((1,) * len(o.keys), o.fee))) == b.items
    try:
        exact.bridge(scope="small", max_items=20)
    except ValueError:
        pass
    else:
        raise AssertionError("oversized plan silently accepted")
    huge = 10**20
    big = api.Job((huge,), (api.Batch((2,), huge),), huge**2, 3, (), True, True)
    p = api.solve(big, limit=0)
    assert p.complete and p.lower == huge and p.next().keys == ((0, 0), (0, 1))
    assert p.prefix(7).lower == 6
    print("T95 explicit prefix", small.lower, "giant count", p.lower, "splits", p.expanded)
    before = process_time()
    full = exact.execute(lambda o: api.Receipt((0,) * len(o.keys), o.fee))
    duration = process_time() - before
    assert len({k for o, z in full.records for k in o.keys}) == 64476
    assert len(full.records) == 10484 and not full.returned and full.spent == job.budget
    filled = exact.execute(lambda o: api.Receipt((1,) * len(o.keys), o.fee))
    assert len(filled.records) == 21 and len(filled.returned) == 125 and filled.spent == 189
    assert len(p.execute(lambda o: api.Receipt((1, 1), o.fee)).records) == 2
    print("stream 64476 items", len(full.records), "waves, filled in", len(filled.records))
    if "--time" in sys.argv:
        print("all negative stream CPU", format(duration, ".6f"), "s")


if __name__ == "__main__":
    _labeled()
    _boxes()
    _gaps()
    _failures()
    _large()
