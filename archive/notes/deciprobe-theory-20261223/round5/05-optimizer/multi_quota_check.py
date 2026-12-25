"""Independent finite decision trees, target laws, and exact all-draw execution for T106."""

import sys
from dataclasses import replace
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import comb, gcd
from random import Random
from time import process_time

if __package__:
    from . import multi_quota as api
else:
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from engine import multi_quota as api


def windows(job):
    items = range(len(job.prices))
    return tuple(
        set(ids)
        for n in range(len(items) + 1)
        for ids in combinations(items, n)
        if sum(job.prices[i] for i in ids) <= job.budget
    )


def informed(job, routes, good):
    return max(min(job.limit, len(good.intersection(s))) for s in routes)


def laws(job, w):
    """Integer multiplicities for an adversarial lower bound, never given to the tested plan."""
    ids, k = w.ids, job.limit
    if w.kind in ("ticks", "lattice"):
        unit = gcd(*(job.prices[i] for i in ids))
        ticks = tuple(i for i in ids for _ in range(job.prices[i] // unit))
        if w.kind == "lattice":
            length = len(ticks)
            groups = tuple(
                ({ticks[(i + j * length // w.hits) % length] for j in range(w.hits)}, 1)
                for i in range(length)
            )
            assert all(len(t) == w.hits for t, _ in groups)
            return groups
        return tuple((set(t), 1) for t in combinations(ticks, w.hits))
    if w.kind == "uniform":
        return tuple((set(t), 1) for t in combinations(ids, w.hits))
    if w.kind == "parity":
        return tuple(
            (set(t) if len(t) == k + 1 else set(t) | {ids[-1]}, 1)
            for size in range(k + 1, -1, -2)
            for t in combinations(ids[:-1], size)
        )
    if w.kind == "static":
        extra = (({0, 1}, 1), ({0, 2}, 1), ({1, 2}, 1)) if k == 2 else ()
        assert k != 2 or ids == (0, 1, 2, 3)
        return extra + tuple(
            (set(t) | {ids[-1]}, 4 if k == 2 else 1) for t in combinations(ids[:-1], k - 1)
        )
    raise AssertionError("missing lower law")


def prior(job, routes, worlds, *, static=False):
    total = sum(w for y, w in worlds)
    informed_sum = sum(w * informed(job, routes, y) for y, w in worlds)
    if static:
        best = max(
            sum(w * min(job.limit, len(y.intersection(s))) for y, w in worlds) for s in routes
        )
    else:

        @cache
        def value(free, possible, cash, left):
            if not left or not possible:
                return 0
            score = 0
            for item in free:
                price = job.prices[item]
                if price > cash:
                    continue
                remaining = free.difference((item,))
                positive = tuple(j for j in possible if item in worlds[j][0])
                negative = tuple(j for j in possible if item not in worlds[j][0])
                reward = sum(worlds[j][1] for j in positive)
                reward += value(remaining, positive, cash - price, left - 1)
                reward += value(remaining, negative, cash - price, left)
                score = max(score, reward)
            return score

        best = value(
            frozenset(range(len(job.prices))), tuple(range(len(worlds))), job.budget, job.limit
        )
    return F(informed_sum - best, total)


def pay(plan, labels, draws):
    it = iter(draws)

    def read(ticket):
        (i,) = ticket.ids
        assert ticket.scope == plan.job.scope and ticket.fee == plan.job.prices[i]
        return api.Receipt(ticket, (labels[i],), ticket.fee)

    outcome = plan.execute(read, randbelow=lambda d: next(it) % d)
    assert outcome.status == "FROZEN" and outcome.spent <= plan.fee <= plan.job.budget
    spent = 0
    ids = []
    for j, record in enumerate(outcome.records):
        ticket = record.ticket
        assert ticket.turn == j and ticket.fee <= record.reserve <= plan.job.budget - spent
        spent += ticket.fee
        ids.extend(ticket.ids)
    assert len(set(ids)) == len(ids) and spent == outcome.spent
    answer = tuple(i for i in ids if labels[i] == 1)
    assert outcome.returned == answer and len(answer) <= plan.job.limit
    return outcome


def expected(plan, labels):
    if plan.mode == "fixed":
        x = pay(plan, labels, ())
        return F(len(x.returned)), 1
    n = len(plan.ids)
    if plan.mode in ("cyclic", "ticks"):
        if plan.mode == "ticks":
            costs = tuple(plan.job.prices[i] for i in plan.ids)
            n = sum(costs) // gcd(*costs)
        shots = sum(len(pay(plan, labels, (i,)).returned) for i in range(n))
        return F(shots, n), n
    total = F(0)
    pairs = comb(n - 1, 2)
    for j in range(pairs):
        plus = pay(plan, labels, (j, 0))
        minus = pay(plan, labels, (j, -1))
        k = plan.job.limit
        pivot = k - 1
        assert plus.records[:pivot] == minus.records[:pivot]
        h = sum(r.receipt.bits[0] == 1 for r in plus.records[:pivot])
        assert plus.records[pivot].ticket.ids == (plan.ids[-1],)
        if plan.mode == "mixed":
            p = F(3, 5)
        else:
            # Independently compute the probability by enumerating counts.
            p = F(sum(comb(k + 1, i) for i in range(h, -1, -2)), (1 << k) * comb(k - 1, h))
        assert plus.draws[-1][0] == p.denominator and minus.draws[-1][0] == p.denominator
        total += p * len(plus.returned) + (1 - p) * len(minus.returned)
    return total / pairs, 2 * pairs


def separation():
    played = trees = 0
    for k in range(2, 8):
        job = api.Job("separation", (1,) * (k + 1) + (2,), k + 1, k, complete=True)
        routes = windows(job)
        full = api.solve(job, randomize=True)
        static = api.solve(job, randomize=True, feedback=False)
        assert full.lower == full.upper == 1 - F(1, 1 << k)
        assert static.lower == static.upper == (F(4, 5) if k == 2 else 1)
        assert full.static == static.plan and full.upper < static.lower
        assert prior(job, routes, laws(job, full.witness)) == full.lower
        assert prior(job, routes, laws(job, static.witness), static=True) == static.lower
        trees += 1
        if k <= 4:
            worst = [F(0), F(0)]
            for labels in product((0, 1, None), repeat=k + 2):
                optimum = informed(job, routes, {i for i, x in enumerate(labels) if x == 1})
                for j, plan in enumerate((full.plan, static.plan)):
                    hits, paths = expected(plan, labels)
                    played += paths
                    worst[j] = max(worst[j], optimum - hits)
            assert worst == [full.lower, static.lower]
    print("dual trees", trees, "paid paths with failures", played, "K2 static 4/5 adaptive 3/4")
    for k in range(2, 130):
        p0 = api.gate(k, 0)
        assert p0 == F(1, 1 << k) and api.gate(k, k - 1) == 1 - p0
        assert all(api.gate(k, h) < api.gate(k, h + 1) for h in range(k - 1))
        d = comb(k + 1, 2)
        for h in range(k):
            z = api.gate(k, h - 2) if h >= 2 else F(0)
            assert comb(k + 1 - h, 2) * api.gate(k, h) - comb(h, 2) * z == d * p0
    print("128 exact gate recurrences, K7 gap", static.lower - full.lower)


def arbitrary():
    rng = Random(106)
    counts = proofs = 0
    for _ in range(80):
        n = rng.randrange(7)
        job = api.Job(
            "tariff",
            tuple(rng.randrange(1, 8) for _ in range(n)),
            rng.randrange(17),
            rng.choice((0, 1, 2, 3, None)),
            0,
            True,
        )
        routes = windows(job)
        pure = api.solve(job, randomize=False)
        blind = min(max(min(job.limit, len(b - a)) for b in routes) for a in routes)
        assert pure.lower == pure.upper == blind
        answer = api.solve(job, randomize=True)
        if answer.witness.kind in ("uniform", "ticks"):
            assert prior(job, routes, laws(job, answer.witness)) >= answer.lower
            proofs += 1
        assert answer.upper <= pure.upper
        worst = F(0)
        for labels in product((0, 1), repeat=n):
            ref = informed(job, routes, {i for i, x in enumerate(labels) if x})
            hits, _ = expected(answer.plan, labels)
            worst = max(worst, ref - hits)
            counts += 1
        assert answer.lower <= worst <= answer.upper
    print("80 tariffs, independent lower laws", proofs, "binary layouts", counts)


def ticks():
    paths = 0
    for scale in (1, 10**20):
        price = (scale, scale, scale, scale, 2 * scale)
        j = api.Job("ticks", price, 4 * scale - 1, 2, complete=True)
        routes = windows(j)
        for feedback in (False, True):
            x = api.solve(j, randomize=True, feedback=feedback)
            assert x.plan.mode == "ticks" and x.upper == F(7, 6)
            assert x.lower == (F(14, 15) if feedback else 1)
            assert prior(j, routes, laws(j, x.witness), static=not feedback) >= x.lower
            worst = F(0)
            for layout in product((0, 1), repeat=5):
                reward, count = expected(x.plan, layout)
                ref = informed(j, routes, {i for i, b in enumerate(layout) if b})
                worst = max(worst, ref - reward)
                paths += count
            assert worst == x.upper
    print("price rotations", paths, "scaled by 10^20, bounds 14/15 1 7/6")


def boundary():
    job = api.Job("surcharge", (7, 3, 3, 3, 15), 10, 2, 0, True)
    x = api.solve(job, randomize=True)
    assert x.plan.mode == "adaptive" and x.lower == F(3, 4)
    assert x.plan.fee == 10
    first = pay(x.plan, (1, 1, 1, 1, 1), (1, 0))
    assert first.spent == 10 and first.records[0].reserve == 10 and first.records[-1].reserve == 7
    assert api.solve(replace(job, budget=9), randomize=True).plan.mode != "adaptive"
    assert api.solve(replace(job, budget=13), randomize=True).plan.mode != "adaptive"

    def run(callback):
        return x.plan.execute(callback, randbelow=lambda d: 0)

    bad = run(lambda t: api.Receipt(t, (None,), t.fee))
    assert bad.status == "SUPPORT_FAILURE" and bad.reason == "FAILURE_CAP" and bad.spent == 3
    assert run(lambda t: api.Receipt(t, (True,), t.fee)).reason == "INVALID_READOUT"
    assert run(lambda t: api.Receipt(t, (0,), 12)).spent == 12
    assert run(lambda t: api.Receipt(replace(t), (0,), t.fee)).spent is None
    bad = x.plan.execute(
        lambda t: api.Receipt(t, (0,), t.fee), randbelow=lambda d: 0 if d == 3 else d
    )
    assert bad.reason == "BAD_DRAW" and bad.spent == 3
    try:
        x.plan.execute(None)
    except api.Missing:
        pass
    else:
        raise AssertionError("private randomness not enforced")
    print("slack budget, identity, malformed readout, price and draw boundaries checked")


if __name__ == "__main__":
    separation()
    arbitrary()
    ticks()
    boundary()
    if "--time" in sys.argv:
        n = 100_000
        job = api.Job("large", tuple(1 + i % 7 for i in range(n)), 124_000, 125, complete=True)
        start = process_time()
        answer = api.solve(job, randomize=True)
        print(
            "large",
            answer.plan.mode,
            answer.lower,
            answer.upper,
            "CPU",
            round(process_time() - start, 6),
        )
