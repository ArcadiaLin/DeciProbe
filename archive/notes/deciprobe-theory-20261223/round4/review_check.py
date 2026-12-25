"""Independent tiny T90 tests. Enumerate audit identities and complete online histories.

The pre-freeze action and accounting oracle is the independent T66 enumerator.
No planner state transitions, audit inversion, LP solver, or simulated observations
are used as ground truth for values. All probabilities are exact.
"""

from collections import Counter
from dataclasses import replace
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import lcm

from certification import Frozen
from enumerate_exact import _actions, _facts, _within
from physical import Bill, Budget, Count, Device, Feedback, Missing, Query, Request, Space, World
from review import Goal, Planner, Terms, likelihood
from search import Illegal


@cache
def _frame(f):
    known = dict(f.known)
    layers = []
    for s in (0, 1):
        ids = [i for i in range(f.size) if (i not in f.returned) == s]
        errors = sum(known.get(i) == s for i in ids)
        blocked = sum(i in f.blocked for i in ids)
        free = tuple(i for i in ids if i not in known and i not in f.blocked)
        layers.append((errors, blocked, free))
    return tuple(layers)


def _loss(f, false, outside):
    hits = len(f.returned) - false
    k = f.size if f.k is None else f.k
    return f.A * (min(k, hits + outside) - hits) + f.F * false


def _initial(f, eps):
    sides = _frame(f)
    if _loss(f, *(x for x, _, _ in sides)) > eps:
        return 0
    if _loss(f, *(x + b + len(free) for x, b, free in sides)) <= eps:
        return 1
    return None


@cache
def _subsets(N, n):
    return tuple(product(*(combinations(range(m), a) for m, a in zip(N, n, strict=True))))


@cache
def _cdf(N, n, counts, total):
    # In each candidate population, put true adverse labels at the first positions.
    draws = _subsets(N, n)
    below = 0
    for sample in draws:
        hits = sum(i < counts[s] for s in (0, 1) for i in sample[s])
        below += hits <= total
    return F(below, len(draws))


@cache
def _bound(f, n, observed, delta):
    known, blocked, pool = zip(*_frame(f), strict=True)
    N = tuple(map(len, pool))
    total = sum(x + u for x, u in observed)
    ranges = [range(x, N[s] - n[s] + x + u + 1) for s, (x, u) in enumerate(observed)]
    return max(
        _loss(f, *(known[s] + blocked[s] + candidate[s] for s in (0, 1)))
        for candidate in product(*ranges)
        if _cdf(N, n, candidate, total) > delta
    )


@cache
def _rate(f, n, population, eps, delta):
    immediate = _initial(f, eps)
    if immediate is not None or not sum(n):
        return F(immediate or 0)
    N = tuple(len(row[2]) for row in _frame(f))
    samples = _subsets(N, n)
    issued = 0
    for sample in samples:
        observed = []
        for slots, (bad, fail) in zip(sample, population, strict=True):
            x = sum(i < bad for i in slots)
            u = sum(bad <= i < bad + fail for i in slots)
            observed.append((x, u))
        issued += _bound(f, n, tuple(observed), delta) <= eps
    return F(issued, len(samples))


def _rates():
    examples = (
        Frozen(4, (0, 1), 2, A=2),
        Frozen(7, (0, 1, 2, 3), 5, ((0, 1), (6, 1)), (1,), A=F(4, 3), F=F(1, 2)),
        Frozen(3, (), None, F=0),
        Frozen(3, (0, 1, 2), 3, ((2, 0),)),
        Frozen(3, (0,), 1, ((0, 1),), (1, 2)),
    )
    total = fractional = 0
    for f in examples:
        N = tuple(len(x[2]) for x in _frame(f))
        pairs = [tuple((a, b) for a in range(k + 1) for b in range(k - a + 1)) for k in N]
        for pop in product(*pairs):
            for sizes in product(*(range(x + 1) for x in N)):
                for eps, delta in product((0, 1, 2, F(7, 3)), (0, F(1, 4), F(1, 2))):
                    truth = _rate(f, sizes, pop, eps, delta)
                    got = likelihood(f, sizes, pop, eps, delta)
                    assert got == truth and type(got) is F
                    total += 1
                    fractional += 0 < truth < 1
    print("issue probabilities", total, "strictly fractional", fractional)


def _snapshot(p, t, answer, paid):
    known, blocked = [], []
    for i in range(p.n):
        key = p.singles.get((p.device.ref, i))
        if paid.get(key):
            known.append((i, int(paid[key][0] >= p.device.threshold)))
        elif i not in t.ids or key in paid:
            blocked.append(i)
    return Frozen(p.n, answer, p.q.k, tuple(known), tuple(blocked), p.q.tp + p.q.fn, p.q.fp)


def _performance(p, world, result, eps):
    hits = sum(world.truth[i] for i in result)
    ideal = min(p.k, sum(world.truth))
    score = p.q.tp * hits - p.q.fn * (ideal - hits) - p.q.fp * (len(result) - hits)
    return score, p.q.tp * ideal - score <= eps


def _post(p, t, f, ids, spent):
    budget = p.q.budget
    sides = _frame(f)
    sizes = product(*(range(len(x[2]) + 1) for x in sides))
    if _initial(f, t.epsilon) is not None:
        sizes = ((0, 0),)
    for n in sizes:
        fee = sum(a * b for a, b in zip(n, t.fees, strict=True))
        bill = dict(zip(Bill._fields, spent, strict=True))
        bill["audit"] += fee
        # The pre-freeze hold has become available. Do not charge it again.
        if bill["audit"] > budget.caps.audit or any(
            sum(bill[k] for k in group) > cap for group, cap in budget.pools
        ):
            continue
        cost = sum(bill[k] for k in budget.minimize)
        vector = [F(0)] * (4 * p.h)
        all_paths = True
        for i in ids:
            w = p.worlds[i]
            population = []
            for s, (_, _, free) in enumerate(sides):
                valid = [j for j in free if w.reads[p.singles[p.device.ref, j]]]
                population.append((sum(w.truth[j] == s for j in valid), len(free) - len(valid)))
            chance = _rate(f, n, tuple(population), t.epsilon, t.delta)
            score, correct = _performance(p, w, f.returned, t.epsilon)
            all_paths &= chance == 1
            for r, x in enumerate((score, chance, chance * correct, -cost)):
                for h, m in enumerate(w.mass):
                    vector[r * p.h + h] += x * m
        yield tuple(vector), all_paths


def _unpruned(p, t):
    def visit(trace, ids, spent, released):
        paid, stop, eligible, _, owed = _facts(p, trace)
        out = set()
        if stop:
            for k in range(min(len(eligible), p.k) + 1):
                for ans in combinations(eligible, k):
                    out.update(_post(p, t, _snapshot(p, t, ans, paid), ids, spent))
        for wave, batch in _actions(p, paid, owed):
            if released and batch[0].account == "tune":
                continue
            cells = {}
            for i in ids:
                w = p.worlds[i]
                reads = tuple(w.reads[key] for key in wave.keys)
                fee = p.device.price(batch, reads, w.mode)
                cells.setdefault(Feedback(reads, fee), []).append(i)
            after = released
            if p.q.budget.earmark is not None:
                cap, hold = p.q.budget.earmark
                after |= spent.exec + max(z.bill.exec for z in cells) > cap - hold
            children = []
            for z, subset in cells.items():
                total = Bill(*(x + y for x, y in zip(spent, z.bill, strict=True)))
                if not _within(p, total):
                    break
                branches = visit((*trace, (wave, z)), subset, total, after)
                if not branches:
                    break
                children.append(branches)
            else:
                for branches in product(*children):
                    values, hard = zip(*branches, strict=True)
                    out.add((tuple(map(sum, zip(*values, strict=True))), all(hard)))
        return out

    return visit((), range(len(p.worlds)), Bill(), False)


def _cost(values, goal, h):
    costs = tuple(-x for x in values[3 * h :])
    if goal.weights == "worst":
        return max(costs)
    return sum(x * w for x, w in zip(costs, goal.weights, strict=True))


def _margins(values, goal, h):
    return tuple(
        values[h * j + i] - t
        for j, row in enumerate((goal.utility, goal.issued, goal.valid))
        for i, t in enumerate(row)
    )


def _linear_system(matrix):
    # Row reduce a candidate system of binding constraints on positive probabilities.
    a = [list(map(F, row)) for row in matrix]
    for j in range(len(a)):
        pivot = next((i for i in range(j, len(a)) if a[i][j]), None)
        if pivot is None:
            return None
        a[pivot], a[j] = a[j], a[pivot]
        a[j] = [x / a[j][j] for x in a[j]]
        for i, row in enumerate(a):
            if i != j and row[j]:
                a[i] = [v - row[j] * x for v, x in zip(row, a[j], strict=True)]
    return tuple(row[-1] for row in a)


def _truth(menu, goal, h):
    if not menu:
        return "HARD_INFEASIBLE", None
    choices = sorted({v for v, hard in menu if hard or not goal.mandatory})
    if not choices:
        return "CERTIFICATE_CONFLICT", None
    best = None
    # In each region with a fixed cost-maximizing model the objective is linear.
    # All vertices bind promises and/or ties between two models' costs.
    ties = tuple(combinations(range(3 * h, 4 * h), 2)) if goal.weights == "worst" else ()
    rows = [(*_margins(v, goal, h), *(v[i] - v[j] for i, j in ties)) for v in choices]
    dim = len(rows[0])
    for r in range(1, min(len(choices), dim + 1 if goal.randomize else 1) + 1):
        for support in combinations(range(len(choices)), r):
            for active in combinations(range(dim), r - 1):
                system = [[1] * r + [1]] + [[rows[i][j] for i in support] + [0] for j in active]
                weights = _linear_system(system)
                if weights is None or min(weights) <= 0:
                    continue
                x = tuple(
                    sum(w * choices[i][j] for w, i in zip(weights, support, strict=True))
                    for j in range(4 * h)
                )
                if min(_margins(x, goal, h), default=0) < 0:
                    continue
                cost = _cost(x, goal, h)
                best = cost if best is None else min(best, cost)
    return ("OPTIMAL", best) if best is not None else ("PROMISE_CONFLICT", None)


class _Split(Exception):
    pass


def _replay(engine, decision, goal):
    """Branch on every random audit ticket after choosing a root lottery interval."""
    p, t = engine.p, engine.terms
    den = lcm(*(x.denominator for x, _ in decision.parts))
    cursor = traces = 0
    for probability, option in decision.parts:
        values = [F(0)] * (4 * p.h)
        for j, world in enumerate(p.worlds):
            pending = [((cursor,) if den != 1 else (), F(1))]
            total = F(0)
            while pending:
                tickets, mass = pending.pop()
                source = iter(tickets)
                paid = {}
                seen = {}
                audited = []

                def choose(n, source=source):
                    x = next(source, None)
                    if x is None:
                        raise _Split(n)
                    assert 0 <= x < n
                    return x

                def execute(wave, j=j, paid=paid, audited=audited):
                    assert not audited and not paid.keys() & set(wave.keys)
                    z = p.predict(wave.keys, j)
                    paid.update(zip(wave.keys, z.reads, strict=True))
                    return z

                def audit(i, f, w=world, seen=seen, paid=paid, audited=audited):
                    assert f == _snapshot(p, t, f.returned, paid)
                    assert i in t.ids and i not in seen
                    key = p.singles[p.device.ref, i]
                    assert key not in paid
                    seen[i] = w.truth[i] if w.reads[key] else None
                    audited.append(f)
                    return seen[i], t.fees[int(i not in f.returned)]

                try:
                    receipt, report = engine.execute(
                        decision, observe=execute, review=audit, randbelow=choose
                    )
                except _Split as s:
                    n = s.args[0]
                    pending.extend(((*tickets, x), mass / n) for x in range(n))
                    continue
                traces += 1
                total += mass
                f = receipt.final
                assert f == _snapshot(p, t, f.returned, paid)
                assert all(snapshot == f for snapshot in audited)
                assert {d.cid: d.label for d in report.draws} == seen
                amount = sum(t.fees[int(i not in f.returned)] for i in seen)
                assert report.spent == (amount,)
                bill = receipt.spent.add(Bill(audit=amount))
                assert all(p.q.budget.charge(bill, a) <= b for a, b in p.q.budget.rows())
                if _initial(f, t.epsilon) is not None:
                    assert amount == 0 and not seen
                cost = p.q.budget.cost(bill)
                issued = report.status == "CERTIFIED"
                assert issued or not goal.mandatory
                u, valid = _performance(p, world, f.returned, t.epsilon)
                for r, y in enumerate((u, issued, issued and valid, -cost)):
                    for h, x in enumerate(world.mass):
                        values[p.h * r + h] += x * mass * y
            assert total == 1
        assert tuple(values) == option.values
        cursor += int(probability * den)
    assert cursor == den
    return traces


def _tiny():
    def no_online(n, rows, *, cover=0):
        query = Query(
            Budget(Bill(audit=1), minimize=("exec", "audit")),
            coverage=(Count("direct", cover),),
            fn=0,
        )
        keys = [Request(str(i), "S0", (i,), tier=1) for i in range(n)]
        return Space(query, Device(1, complete=True), keys, rows)

    one = (0,)
    ok = World((1,), (0,), {"0": (0,)})
    fail = World((0,), (1,), {"0": ()})
    unit = Terms(one, (1, 1), 0, 0, complete=True)
    yield "clean", no_online(1, (ok,)), unit
    yield "zero-weight", no_online(1, (ok, fail)), unit
    yield "uncovered", no_online(1, (ok,), cover=1), unit
    false = World((1,), (1, 0), {"0": (1,), "1": (0,)})
    yield "false", no_online(2, (false,)), Terms((0, 1), (2, 1), 0, F(1, 2), True)
    yield "blocked", no_online(2, (false,)), Terms((1,), (1, 1), 0, F(1, 2), True)

    # A prior favors one of two oppositely priced scans. Worst expected cost
    # has a unique balancing mixture. No audit can buy online coverage.
    q = Query(
        Budget(Bill(exec=2), minimize=("exec", "audit")),
        1,
        (Count("direct", 1),),
    )
    keys = (Request("l", "S0", one), Request("h", "S0", one, 1))
    rows = tuple(World((1 - i, i), (i,), {"l": (i,), "h": (i,)}) for i in (0, 1))

    def alternating(batch, raw, mode):
        return Bill(exec=1 + int(batch[0].tier != raw[0][0]))

    yield "opposite", Space(q, Device(1, price=alternating, complete=True), keys, rows), unit

    # With a one-unit hold, low-tier coverage still leaves capacity for a
    # two-unit inside audit. If held twice the feasible route would disappear.
    q = replace(
        q,
        budget=Budget(
            Bill(exec=3, audit=2),
            pools=((("exec", "audit"), 3),),
            minimize=("exec", "audit"),
            hold=1,
        ),
    )
    rows = tuple(
        World((p,), (i,), {"l": (1,), "h": (i,)}) for i, p in enumerate((F(1, 4), F(3, 4)))
    )

    def tier_price(batch, raw, mode):
        return Bill(exec=1 if batch[0].key == "l" else 3)

    p = Space(q, Device(1, price=tier_price, complete=True), keys, rows)
    yield "hold", p, replace(unit, fees=(2, 1))

    # Conditional audit after a gate. Open groups consume the full shared
    # allowance on direct confirmations, closed groups still need audit.
    q = Query(
        Budget(Bill(exec=5, audit=1), ((("exec", "audit"), 5),), minimize=("exec", "audit")),
        1,
        (Count("logical", 2),),
        min_score=1,
        fn=0,
    )
    keys = (
        Request("g", "S1", (0, 1), 1),
        Request("a", "S0", (0,), 1),
        Request("b", "S0", (1,), 1),
    )
    rows = tuple(
        World((p,), (i, 0), {"a": (i,), "b": (0,), "g": (i,)})
        for i, p in enumerate((F(3, 4), F(1, 4)))
    )

    def gate_price(batch, raw, mode):
        return Bill(exec=1 if batch[0].key == "g" else 2)

    p = Space(q, Device(1, price=gate_price, complete=True), keys, rows)
    yield "gate", p, Terms((0, 1), (2, 1), 0, F(1, 2), True)

    # The failed high key unlocks a direct low key. It stays blocked in the
    # audit. The second reference is auditable but too costly before freeze.
    q = Query(
        Budget(Bill(exec=2, audit=1), minimize=("exec", "audit")),
        coverage=(Count("direct", 1),),
        min_score=1,
        fn=0,
    )
    keys = (
        Request("a", "S0", (0,), 1),
        Request("l", "S0", (1,), when=(("a", ()),)),
        Request("b", "S0", (1,), 1),
    )
    rows = (
        World((F(1, 2),), (0, 0), {"a": (), "l": (0,), "b": (0,)}),
        World((F(1, 2),), (1, 1), {"a": (), "l": (0,), "b": ()}),
    )

    def failed_price(batch, raw, mode):
        return Bill(exec=3 if batch[0].key == "b" else 1)

    p = Space(q, Device(1, price=failed_price, complete=True), keys, rows)
    yield "blocked-attempt", p, Terms((0, 1), (1, 1), 1, 0, True)

    # A costly inside review and a cheaper outside review are both required.
    # The zero-weight hard row has the opposite reference labels.
    q = Query(
        Budget(
            Bill(exec=1, audit=3),
            pools=((("exec", "audit"), 4),),
            minimize=("exec", "audit"),
            hold=3,
        ),
        coverage=(Count("direct", 1),),
        min_score=1,
    )
    keys = (keys[0], Request("l", "S0", (0,)), keys[2])
    rows = tuple(World((i,), (i, 1 - i), {"a": (i,), "l": (1,), "b": (1 - i,)}) for i in (0, 1))
    p = Space(q, Device(1, price=tier_price, complete=True), keys, rows)
    yield "both", p, Terms((0, 1), (2, 1), 0, 0, True)


def _goals(p):
    for coin in (False, True):
        basic = Goal("worst", (), (), (), coin)
        yield "cost", basic
        yield "mandatory", replace(basic, mandatory=True)
        if p.h == 2:
            yield "weighted", replace(basic, weights=(F(3, 4), F(1, 4)))
            yield "joint", replace(basic, issued=(1, 1))
            continue
        yield "half-issued", replace(basic, issued=(F(1, 2),))
        yield "half-valid", replace(basic, valid=(F(1, 2),))
        yield "issued", replace(basic, issued=(1,))
        yield "joint", replace(basic, utility=(0,), issued=(F(1, 2),), valid=(F(1, 4),))


def _decisions():
    counts = Counter()
    costs = {}
    played = labels = 0
    for name, p, t in _tiny():
        menu = _unpruned(p, t)
        labels += len(menu)
        engine = Planner(p, t)
        for mode, goal in _goals(p):
            truth = _truth(menu, goal, p.h)
            result = engine.solve(goal)
            assert truth == (result.status, result.cost), (name, mode, goal, truth, result)
            counts[result.status] += 1
            costs[name, mode, goal.randomize] = result.cost
            if result.status != "OPTIMAL":
                assert not result.parts
                continue
            assert len(result.parts) == 1 or goal.randomize
            assert all(w > 0 for w, _ in result.parts) and sum(w for w, _ in result.parts) == 1
            support = {v for v, hard in menu if hard or not goal.mandatory}
            assert all(x.values in support for _, x in result.parts)
            point = tuple(sum(w * x.values[j] for w, x in result.parts) for j in range(4 * p.h))
            assert min(_margins(point, goal, p.h), default=0) >= 0
            assert _cost(point, goal, p.h) == result.cost
            played += _replay(engine, result, goal)
    assert costs["opposite", "cost", False] == 2
    assert costs["opposite", "cost", True] == F(3, 2)
    assert costs["opposite", "weighted", True] == F(5, 4)
    assert costs["false", "half-issued", False] == 1
    assert costs["false", "half-valid", False] is None
    assert costs["gate", "mandatory", False] == F(11, 4)
    assert costs["hold", "half-valid", False] == 3
    assert costs["blocked-attempt", "half-valid", False] == 3
    assert costs["both", "issued", False] == 4
    assert costs["zero-weight", "issued", False] == 1
    assert costs["zero-weight", "mandatory", False] is None
    print(
        "unpruned vectors", labels, "contracts", sum(counts.values()), dict(sorted(counts.items()))
    )
    print(
        "replayed worlds/tickets", played, "mandatory gate cost", costs["gate", "mandatory", False]
    )
    print("worst pure/lottery", *(costs["opposite", "cost", x] for x in (False, True)))


def _rejections():
    _, p, t = next(_tiny())
    engine = Planner(p, t)
    result = engine.solve(Goal("worst", (), (), (), False, True))
    assert result.cost == 1
    errors = 0
    for decision, receipt in (
        (replace(result), (0, 1)),
        (result, (None, 1)),
        (result, (1, 1)),
        (result, (0, 2)),
    ):
        try:
            engine.execute(
                decision,
                observe=lambda wave: None,
                review=lambda i, f, z=receipt: z,
                randbelow=lambda n: 0,
            )
        except (Illegal, Missing):
            errors += 1
        else:
            raise AssertionError("changed route or receipt was trusted")
    _, p, t = next(x for x in _tiny() if x[0] == "both")
    engine = Planner(p, t)
    result = engine.solve(Goal("worst", (), (1,), (), False))
    # Both positive bits are individually supported, but no world has both.
    seen = []

    def contradictory(i, frozen):
        seen.append(i)
        return 1, t.fees[int(i not in frozen.returned)]

    try:
        engine.execute(
            result,
            observe=lambda wave: p.predict(wave.keys, 0),
            review=contradictory,
            randbelow=lambda n: 0,
        )
    except Missing:
        assert seen == [0, 1]
        errors += 1
    else:
        raise AssertionError("incompatible joint audit support")
    print("unsupported decisions/receipts rejected", errors)


if __name__ == "__main__":
    _rates()
    _decisions()
    _rejections()
