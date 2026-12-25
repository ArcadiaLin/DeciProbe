"""T104. Independent tiny games with hidden failed positives and an executable stream."""

from dataclasses import replace
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product

if __package__:
    from . import blindfold as api
else:
    import blindfold as api


def _worlds(job):
    # Symbols 0,1 are valid negative/positive. 2,3 fail, hiding a negative/positive.
    return tuple(w for w in product(range(4), repeat=job.size) if sum(x >= 2 for x in w) <= job.f)


def _bills(n, prices, cash):
    # All ordered width compositions, no pivot or dominance rule.
    yield 0, 0
    for w, c in prices:
        if w <= n and c <= cash:
            for d, fee in _bills(n - w, prices, cash - c):
                yield d + w, fee + c


def _finite_game(job, ref, worlds, randomize):
    # Feasible comparator can buy *any* subset of an attainable size. Enumerate those
    # subsets independently and put coverage on the comparator too.
    bills = set(_bills(job.size, job.prices, job.budget))
    domain = tuple(range(job.size))
    caps = []
    for w in worlds:
        if ref == "ideal":
            caps.append(min(job.limit, sum(x % 2 for x in w)))
        else:
            caps.append(
                min(
                    job.limit,
                    max(
                        (
                            sum(w[i] == 1 for i in ids)
                            for m in {m for m, c in bills}
                            for ids in combinations(domain, m)
                            if sum(w[i] < 2 for i in ids) >= job.coverage
                        ),
                        default=0,
                    ),
                )
            )

    def game(cases):
        @cache
        def play(left, rows, cash, hits, valid):
            # Pure minimax or Bayes-optimal on a uniform finite prior.
            best = None
            if valid >= job.coverage:
                terminal = [caps[i] - min(job.limit, hits) for i in rows]
                best = sum(terminal) if randomize else max(terminal)
            for width, fee in job.prices:
                if fee > cash:
                    continue
                for batch in combinations(left, width):
                    rest = tuple(i for i in left if i not in batch)
                    branches = {}
                    for i in rows:
                        bits = tuple(min(worlds[i][a], 2) for a in batch)
                        branches.setdefault(bits, []).append(i)
                    values = []
                    for z, possible in branches.items():
                        child = play(
                            rest,
                            tuple(possible),
                            cash - fee,
                            hits + z.count(1),
                            valid + width - z.count(2),
                        )
                        if child is None:
                            break
                        values.append(child)
                    else:
                        candidate = sum(values) if randomize else max(values)
                        best = candidate if best is None else min(best, candidate)
            return best

        value = play(domain, cases, job.budget, 0, 0)
        return None if value is None else F(value, len(cases) if randomize else 1)

    if not randomize:
        return game(tuple(range(len(worlds))))
    # A lower bound for any private lottery, using every orbit of the four symbols.
    orbits = {}
    for i, w in enumerate(worlds):
        orbits.setdefault(tuple(sorted(w)), []).append(i)
    bounds = [game(tuple(rows)) for rows in orbits.values()]
    return None if None in bounds else max(bounds)


def _check_path(plan, world, rotation):
    def observe(ticket):
        bits = tuple(world[i] if world[i] < 2 else None for i in ticket.ids)
        return api.Receipt(ticket, bits, ticket.fee)

    j = plan.job
    result = plan.execute(observe, randbelow=lambda _: rotation)
    assert result.status == "FROZEN" and result.valid >= j.coverage
    seen = []
    expected = []
    spent = 0
    for t, r in enumerate(result.records):
        a = r.ticket
        assert (a.scope, a.turn) == (j.scope, t)
        assert spent + r.reserve == plan.fee <= j.budget
        assert dict(j.prices)[len(a.ids)] == a.fee
        assert r.receipt.ticket is a and r.receipt.fee == a.fee
        spent += a.fee
        seen.extend(a.ids)
        expected.extend(i for i in a.ids if world[i] == 1)
    assert len(seen) == len(set(seen)) == result.valid + result.invalid
    assert result.invalid == sum(world[i] >= 2 for i in seen) <= j.f
    assert set(seen) <= set(range(j.size))
    assert result.returned == tuple(expected[: j.limit]) and result.spent == spent
    return len(result.returned), spent


def _games():
    games = paths = refused = 0
    tariffs = ((1, 2), (2, 3), (3, 5))
    for size, budget in ((0, 0), (2, 0), (3, 2), (3, 3), (3, 5), (4, 5)):
        for f, k, coverage in product(range(size + 1), range(size + 1), range(size + 2)):
            job = api.Job("tiny", size, k, budget, tariffs, f, coverage, True)
            worlds = _worlds(job)
            for ref, rand in product(("ideal", "feasible"), (False, True)):
                answer = api.solve(job, comparator=ref, randomize=rand)
                lower = _finite_game(job, ref, worlds, rand)
                assert lower == answer.minimum
                if lower is None:
                    assert answer.status == "HARD_INFEASIBLE" and answer.plan is None
                    refused += 1
                    continue
                plan = answer.plan
                games += 1
                assert answer.status == "OPTIMAL" and plan.regret == lower
                if lower > 0:
                    deny = api.solve(job, comparator=ref, randomize=rand, tolerance=lower / 2)
                    assert deny.status == "PROMISE_CONFLICT" and deny.plan is None
                worst = fee = 0
                for w in worlds:
                    trials = [_check_path(plan, w, s) for s in range(max(size, 1) if rand else 1)]
                    paths += len(trials)
                    fee = max(fee, max(cost for _, cost in trials))
                    truth = sum(x % 2 for x in w)
                    if ref == "feasible":
                        truth = min(w.count(1), answer.capacity)
                    gain = F(sum(tp for tp, _ in trials), len(trials))
                    worst = max(worst, min(k, truth) - gain)
                assert (worst, fee) == (lower, plan.fee)
    print("finite games", games, "hard conflicts", refused, "paths", paths)


def _tariffs():
    count = 0
    for costs in product((None, 2, 3, 7), repeat=4):
        prices = tuple((i, c) for i, c in enumerate(costs, 1) if c is not None)
        for size, budget in ((7, 8), (9, 13), (10, 19)):
            job = api.Job("bill", size, None, budget, prices, 0, 0, True)
            bills = set(_bills(size, prices, budget))
            n = max(x for x, c in bills)
            for target in range(n + 1):
                answer = api.solve(job, comparator="ideal", randomize=True, tolerance=size - target)
                fee, negative = min((c, -m) for m, c in bills if m >= target)
                plan = answer.plan
                assert answer.capacity == n and plan.attempts == -negative
                assert plan.regret == size + negative and plan.fee == fee
                assert _check_path(plan, (0,) * size, 0) == (0, fee)
                count += 1
    print("sparse tariff targets", count)


def _faults():
    job = api.Job("bad", 5, 2, 3, ((1, 1),), 1, 0, True)
    plan = api.solve(job, comparator="ideal", randomize=True).plan

    def lost(a):
        raise OSError("no receipt")

    cases = (
        (lost, "UNBOUND_RECEIPT", None),
        (lambda a: api.Receipt(replace(a), (1,), 1), "UNBOUND_RECEIPT", None),
        (lambda a: api.Receipt(a, (True,), 1), "INVALID_READOUT", 1),
        (lambda a: api.Receipt(a, (), 1), "INVALID_READOUT", 1),
        (lambda a: api.Receipt(a, (1,), 4), "PRICE_CHANGED", 4),
        (lambda a: api.Receipt(a, (1,), False), "UNKNOWN_PRICE", None),
        (lambda a: api.Receipt(a, (None,), 1), "FAILURE_CAP", 2),
    )
    for observe, reason, fee in cases:
        out = plan.execute(observe, randbelow=lambda _: 0)
        assert out.status == "SUPPORT_FAILURE" and out.returned is None
        assert (out.reason, out.spent) == (reason, fee)
    for fn in (lambda: replace(job, complete=False), lambda: plan.execute(lost)):
        try:
            fn()
        except api.Missing:
            continue
        raise AssertionError("missing warrant or rotation")
    print("receipt faults", len(cases), "missing inputs", 2)


def _examples():
    j = api.Job("sample", 9, 4, 10, ((1, 2), (2, 3), (3, 5)), 2, 3, True)
    for ref in ("feasible", "ideal"):
        for rand in (True, False):
            d = api.solve(j, comparator=ref, randomize=rand)
            print(
                ref,
                "private" if rand else "pure",
                "capacity",
                d.capacity,
                "regret",
                d.minimum,
                "attempts",
                d.plan.attempts,
                "fee",
                d.plan.fee,
            )
    d = api.solve(j, comparator="feasible", randomize=True, tolerance=2)
    print("tolerance 2", d.plan.attempts, d.plan.fee, d.plan.regret)
    free = replace(j, failures=None, coverage=0)
    for ref in ("feasible", "ideal"):
        d = api.solve(free, comparator=ref, randomize=True)
        print("no success guarantee", ref, d.minimum, "fee", d.plan.fee)
    big = api.Job("large", 10**12, 3, 10**9 + 2, ((1, 2), (8, 4), (13, 7)), 1, 0, True)
    d = api.solve(big, comparator="ideal", randomize=True)
    events = []
    out = d.plan.execute(
        lambda a: api.Receipt(a, (1,) * len(a.ids), a.fee),
        randbelow=lambda n: n - 1,
        journal=events.append,
    )
    assert out.records is None and len(events) == 1
    assert out.returned == (big.size - 1, 0, 1)
    print(
        "large",
        big.size,
        "capacity",
        d.capacity,
        "runs",
        d.plan.runs,
        "reserved",
        events[0].reserve,
        "settled",
        out.spent,
    )


if __name__ == "__main__":
    _games()
    _tariffs()
    _faults()
    _examples()
