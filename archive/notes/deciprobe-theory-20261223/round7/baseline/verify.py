"""T151–154 exact checks. Run as python3 -B verify.py in this directory."""

import sys
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, prod
from pathlib import Path

from bounds import (
    BudgetRow,
    Item,
    cascade,
    check_bill,
    envelope,
    frontier,
    prefix_caps,
    screen_value,
)
from oracle import fixed_blocks, make_worlds, replay, solve, solve_blocks


def binary(p, value=1):
    return ((p, (value,)), (1 - p, ()))


def check_blocks():
    count = levels = tight = collisions = 0
    laws = (
        binary(F(2, 3), F(3, 5)),
        ((F(1, 4), (1, 1)), (F(3, 4), ())),
        ((F(2, 5), (F(4, 5), F(1, 5))), (F(3, 5), (F(1, 2),))),
    )
    for n in (2, 3, 4):
        for values in product(range(len(laws)), repeat=n):
            blocks = tuple(laws[i] for i in values)
            for k in (1, 2, 3):
                for cap in (2, 4, 6):
                    budgets = (
                        BudgetRow(cap, tuple(1 + (i + v) % 3 for i, v in enumerate(values))),
                        BudgetRow(3, tuple((i + 2 * v) % 3 for i, v in enumerate(values))),
                    )
                    upper, log = envelope(blocks, budgets, k)
                    optimum = solve_blocks(blocks, budgets, k)
                    assert optimum <= upper
                    selected = tuple(range(n - 1))
                    fixed, _ = envelope(blocks, (), k, fixed=selected)
                    assert fixed == fixed_blocks(blocks, k, selected)
                    levels += len(log)
                    tight += int(optimum == upper)
                    collisions += sum(layer.raised for layer in log)
                    count += 1
    print("blocks adaptive / layers / exact / raised", count, levels, tight, collisions)

    # With a crossing survival spectrum, the largest mean is not sufficient.
    blocks = (((1, (1,)),), ((F(2, 5), (1, 1)), (F(3, 5), ())), binary(F(7, 10)))
    caps = (BudgetRow(2, (1, 1, 1)),)
    first = fixed_blocks(blocks, 2, (0, 1))
    exact = solve_blocks(blocks, caps, 2)
    upper, _ = envelope(blocks, caps, 2)
    assert (first, exact, upper) == (F(7, 5), F(17, 10), F(91, 50))
    print("crossing", first, exact, upper)

    # One unit extra overhead per singleton. The alternative may choose a pair at once.
    blocks = (binary(F(7, 10), F(4, 5)), binary(1, F(2, 5)), binary(F(3, 10)))
    caps = (BudgetRow(4, (1, 1, 1)), BudgetRow(2, (1, 1, 1)))
    adaptive = solve_blocks(blocks, caps, 1)
    fixed = max(fixed_blocks(blocks, 1, sub) for sub in combinations(range(3), 2))
    upper, _ = envelope(blocks, caps, 1)
    assert (fixed, adaptive, upper) == (F(173, 250), F(361, 500), F(97, 125))
    print("adaptivity", fixed, adaptive, upper)

    fair = F(1, 2)
    independent, _ = envelope((binary(fair),) * 2, (), 1)
    paired, _ = envelope((((fair, (1, 0)), (fair, (0, 1))),), (), 1)
    assert independent == F(3, 4) < paired == 1


def check_heap():
    cases = 0
    for weights in product(range(4), repeat=5):
        for cap in range(7):
            row = BudgetRow(cap, weights)
            got = prefix_caps(range(5), (row,))
            for r in range(1, 6):
                expected = max(
                    size
                    for size in range(r + 1)
                    if any(sum(xs) <= cap for xs in combinations(weights[:r], size))
                )
                assert got[r - 1] == expected
                cases += 1
    print("prefix capacities", cases)
    assert prefix_caps(range(3), (BudgetRow(5, (5, 1, 1)),)) == (1, 1, 2)
    d = (5, 5, 1, 1, 1, 1)
    p = (F(4, 5), F(3, 4), F(2, 3), F(1, 2), F(1, 3), F(1, 4))
    blocks = tuple(map(binary, p))
    limits = (BudgetRow(8, d),)
    upper, layers = envelope(blocks, limits, 2)
    assert layers[0].ranks == (1, 1, 2, 3, 4, 4)
    fixed = fixed_blocks(blocks, 2, (0, 2, 3, 4))
    second = fixed_blocks(blocks, 2, (0, 2, 3, 5))
    assert fixed == upper == solve_blocks(blocks, limits, 2, batch=4)
    assert (fixed, upper - second) == (F(161, 90), F(1, 45))
    print("mixed width and near gap", fixed, upper - second)
    assert check_bill((0, 1), (1,), 4, (1, 1), (3, 3))
    assert not check_bill((0, 1), (0, 1), 5, (1, 1), (3, 3))


def check_adaptive_order():
    """Stop at quota. Vary width according to actual paid hits after the first two."""
    p = (F(3, 4), F(2, 3), F(1, 2), F(1, 2), F(1, 3), F(1, 4), F(1, 5))
    blocks = tuple(map(binary, p))
    upper, _ = envelope(blocks, (BudgetRow(6, (1,) * len(p)),), 2)
    hits = fee = F(0)
    paths = set()
    worlds = make_worlds(p)
    for w in worlds:
        paid = got = 0
        trace = []
        while got < 2 and paid < 6:
            width = 4 if paid == 2 and got == 0 else 2
            trace.append(width)
            assert paid + width <= 6
            got += sum((w.truth >> i) & 1 for i in range(paid, paid + width))
            paid += width
        paths.add(tuple(trace))
        assert min(2, got) == min(2, (w.truth & 63).bit_count())
        hits += w.weight * min(2, got)
        fee += w.weight * paid
    assert paths == {(2,), (2, 4), (2, 2), (2, 2, 2)}
    assert hits == upper and fee < 6
    print("adaptive width paths / hits / fee", len(worlds), hits, fee)


def check_cascade():
    count = closed = losses = 0
    for p in product((F(1, 4), F(1, 2), F(3, 4)), repeat=3):
        worlds = make_worlds(p)
        for k, (l, h) in product((1, 2, 3), ((1, 3), (2, 3), (1, 1))):
            low, high = (l,) * 3, (h,) * 3
            for b in range(3 * h + 2):
                result = cascade(p, k, b, l, h)
                brute = solve(worlds, k, b, low, high)
                actual, _, _ = replay(worlds, k, result.order, low, high, (True,) * 3, budget=b)
                fixed, _, _ = replay(worlds, k, result.order, low, high, (False,) * 3, budget=b)
                assert fixed == result.fixed_high
                assert actual == result.perfect
                assert max(fixed, actual) <= brute <= result.upper
                assert result.upper - actual <= result.max_shortfall
                assert 2 * actual >= result.upper
                if k == 1:
                    assert actual == brute == result.upper
                count += 1
                closed += int(max(fixed, actual) == result.upper)
                losses += int(brute < result.upper)
    print("reserve cascade / closed by either / slack upper", count, closed, losses)
    sharp = 0
    for h in range(1, 7):
        for l, k in product(range(1, h + 1), range(1, 12)):
            plan = cascade((1,) * k, k, k * h, l, h)
            assert plan.upper == k
            assert plan.upper - plan.perfect == plan.max_shortfall
            sharp += 1
    print("attained absolute bound", sharp)
    p = (F(1, 2),) * 3
    plan = cascade(p, 2, 7, 1, 3)
    optimum = solve(make_worlds(p), 2, 7, (1,) * 3, (3,) * 3)
    assert (plan.fixed_high, plan.perfect, optimum, plan.upper) == (1, F(9, 8), F(5, 4), F(11, 8))
    assert cascade((), 1, 5, 1, 3).upper == 0
    p = (F(0), F(1), F(1, 2))
    assert cascade(p, 9, F(7, 2), F(1, 2), F(3, 2)) == cascade(p, 9, 7, 1, 3)
    print("single slot", cascade((F(1, 2),) * 8, 1, 6, 1, 3))

    ncase = 0
    for p in ((F(3, 4), F(1, 2), F(1, 4)), (F(1, 8), F(3, 8), F(5, 8))):
        for fn, fp in ((F(1, 8), F(1, 4)), (F(0), F(1, 2)), (F(1), F(1))):
            worlds = make_worlds(p, fn, fp)
            errors = [v * fn + (1 - v) * fp for v in p]
            for k, b in product((1, 2, 3), range(3, 11)):
                plan = cascade(p, k, b, 1, 3, errors=errors)
                low, high = (1,) * 3, (3,) * 3
                actual, _, _ = replay(worlds, k, plan.order, low, high, (True,) * 3, budget=b)
                brute = solve(worlds, k, b, low, high)
                assert plan.perfect - plan.noise_bound <= actual <= brute <= plan.upper
                ncase += 1
    print("noisy finite checks", ncase)


def check_cost():
    banks = (
        Item(F(1, 8), 4, 1),
        Item(F(1, 2), 5, 1),
        Item(F(3, 4), 3, 1),
        Item(F(1, 4), 4, 1),
    )
    points = supports = smaller = 0
    for items in product(banks, repeat=3):
        worlds = make_worlds([x.p for x in items])
        high = tuple(x.high for x in items)
        low = tuple(x.low for x in items)
        tests = tuple(x.screen for x in items)
        for k in (1, 2, 3):
            curve = frontier(items, k)
            for j, knot in enumerate(curve.knots):
                triple = replay(worlds, k, curve.order[:j], low, high, tests)
                assert triple == knot
                points += 1
                if j and knot.hits > curve.knots[j - 1].hits:
                    previous = curve.knots[j - 1]
                    middle = curve.need((previous.hits + knot.hits) / 2)
                    assert middle.probability_other == F(1, 2)
                    assert middle.lower_cost == (previous.cost + knot.cost) / 2
            rates = sorted({x.rate for x in items})
            probes = [*rates, rates[-1] + 1]
            for w in probes:
                bound = max(w * x.hits - x.cost for x in curve.knots)
                for b in (curve.knots[-1].reserve, min(high)):
                    actual = solve(worlds, k, b, low, high, multiplier=w, penalize=True)
                    assert actual <= bound
                    if b == curve.knots[-1].reserve:
                        assert actual == bound
                    smaller += int(actual < bound)
                    supports += 1
    print("cost prefixes / derivative checks / loose cap", points, supports, smaller)
    print("cost curve", frontier(banks, 2))
    curve = frontier((Item(F(1, 2), 3, 1),), 1)
    small = solve(make_worlds((F(1, 2),)), 1, 3, (1,), (3,), multiplier=8, penalize=True)
    assert curve.need(F(1, 2)).lower_cost == F(5, 2)
    assert curve.need(F(1, 4)).lower_cost == F(5, 4)
    assert curve.need(F(3, 4)) is None
    assert small == 1
    p = (F(1, 2),) * 2
    assert frontier((Item(p[0], 3, 1),) * 2, 1).need(F(3, 4)).lower_cost == F(15, 4)
    for w in (6, 7):
        obj = solve(make_worlds(p), 1, 4, (1,) * 2, (3,) * 2, multiplier=w, penalize=True)
        assert obj == w * F(3, 4) - 4
    useless = make_worlds(p[:1], false_negative=1)
    assert solve(useless, 1, 4, (1,), (3,), multiplier=8, penalize=True) == 1


def check_mandatory():
    points = supports = noisy = 0
    p = (F(1, 8), F(3, 4), F(1, 2))
    high = (4, 3, 5)
    low = (1, 1, 1)
    fn, fp = F(1, 4), F(1, 8)
    perfect = make_worlds(p)
    errors = make_worlds(p, fn, fp)
    pairs = [(u * (1 - fn) + (1 - u) * fp, u * (1 - fn)) for u in p]
    for mask in product((False, True), repeat=3):
        required = [i for i, a in enumerate(mask) if a]
        items = tuple(Item(*args) for args in zip(p, high, low, mask, strict=True))
        tests = tuple(x.screen for x in items)
        for k in (0, 1, 2, 3):
            curve = frontier(items, k)
            assert curve.knots[0].cost == len(required)
            if required:
                assert solve(perfect, k, len(required) - 1, low, high, required=required) is None
            for j, knot in enumerate(curve.knots):
                chosen = curve.order[:j]
                assert replay(perfect, k, chosen, low, high, tests, required=required) == knot
                points += 1
                predicted = screen_value(items, k, chosen, pairs)
                actual = replay(errors, k, chosen, low, high, tests, required=required)
                assert actual[:2] == predicted[:2] and actual[2] <= predicted.reserve
                assert curve.need(predicted.hits).lower_cost <= predicted.cost
                if k == 1 and all(mask) and j == 3:
                    assert curve.order == (1, 0, 2)
                    assert predicted == (F(879, 1024), F(11671, 2048), 14)
                    assert predicted.cost - curve.need(predicted.hits).lower_cost == F(385, 2048)
                noisy += 1
            for w in sorted({x.rate for x in items} | {F(12)}):
                args = {"multiplier": w, "penalize": True, "required": required}
                optimum = solve(perfect, k, curve.knots[-1].reserve, low, high, **args)
                assert max(w * v.hits - v.cost for v in curve.knots) == optimum
                supports += 1
    assert frontier((Item(0, 3, 1, True),), 1).need(0).lower_cost == 1
    print("coverage endpoints / supports / noisy plans", points, supports, noisy)


def check_t73():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "round4"))
    from physical import Bill, Budget, Device, Query, Request, Space, World
    from search import Price, search

    sys.path.pop(0)

    def solve73(p, k, b, h, l, *, gate=None, mask=False, weight=None, fn=F(0), fp=F(0)):
        n = len(p)
        keys = [Request(f"h{i}", "S0", (i,), 1) for i in range(n)]
        if not mask:
            keys.extend(Request(f"l{i}", "S0", (i,)) for i in range(n))
        if gate:
            keys.append(Request("g", "S1", (0, 1), 1))

        def price(batch, reads, mode):
            return Bill(
                exec=sum(gate if a.kind == "S1" else (h if a.tier else l)[a.ids[0]] for a in batch)
            )

        worlds = []
        for w in make_worlds(p, fn, fp):
            truth = tuple((w.truth >> i) & 1 for i in range(n))
            inputs = {f"h{i}": (y,) for i, y in enumerate(truth)}
            if not mask:
                inputs.update({f"l{i}": ((w.screen >> i) & 1,) for i in range(n)})
            if gate:
                inputs["g"] = (max(truth[:2]),)
            worlds.append(World((w.weight,), truth, inputs))
        space = Space(
            Query(Budget(Bill(exec=b)), k=k, fn=0, min_tier=1, min_score=1),
            Device(1, price=price, complete=True),
            keys,
            worlds,
        )
        goal = Price((1,)) if weight is None else Price((weight,), (1,))
        answer = search(space, goal)
        assert answer.status == "OPTIMAL"
        return answer.lower

    p = (F(1, 2),) * 4
    fees = (1,) * 4
    no_gate = solve73(p, 1, 3, fees, fees, mask=True)
    with_gate = solve73(p, 1, 3, fees, fees, mask=True, gate=1)
    assert (no_gate, with_gate) == (F(7, 8), F(15, 16))
    assert not check_bill((0, 1), (), 1, fees, fees)
    assert check_bill((0, 1), (), 1, (F(1, 2),) * 4, fees)
    corrected, _ = envelope(tuple(map(binary, p)), (BudgetRow(3, (F(1, 2), F(1, 2), 1, 1)),), 1)
    assert corrected == with_gate
    print("T73 enlarged menu", no_gate, with_gate)

    # A low tier can be optimal despite residual reference uncertainty.
    q = (F(9, 10), F(4, 5), F(3, 4))
    triggers = (F(3, 5), F(1, 2), F(2, 5))
    blocks = tuple(binary(g, 2 * u - 1) for g, u in zip(triggers, q, strict=True))
    upper, _ = envelope(blocks, (BudgetRow(2, (1, 1, 1)),), 1)
    local = [
        [(g * u, 1, 1), (g * (1 - u), 0, 1), (1 - g, 0, 0)]
        for g, u in zip(triggers, q, strict=True)
    ]
    worlds = []
    keys = [Request(f"l{i}", "S0", (i,)) for i in range(3)]
    keys.extend(Request(f"h{i}", "S0", (i,), 1) for i in range(3))
    for chosen in product(*local):
        truth = tuple(row[1] for row in chosen)
        inputs = {f"h{i}": (y,) for i, y in enumerate(truth)}
        inputs.update({f"l{i}": (row[2],) for i, row in enumerate(chosen)})
        worlds.append(World((prod(w for w, _, _ in chosen),), truth, inputs))

    def tariff(batch, reads, mode):
        return Bill(exec=sum(3 if a.tier else 1 for a in batch))

    space = Space(
        Query(Budget(Bill(exec=2)), k=1, fn=0, min_score=1),
        Device(2, price=tariff, complete=True),
        keys,
        worlds,
    )
    result = search(space, Price((1,)))
    assert result.status == "OPTIMAL" and result.lower == upper == F(3, 5)
    print("T73 optimal noisy direct", upper)
    p = (F(1, 4), F(3, 4), F(1, 2))
    for k in (1, 2):
        for b, fn, fp in ((4, F(0), F(0)), (5, F(0), F(0)), (6, F(1, 4), F(1, 8))):
            brute = solve(make_worlds(p, fn, fp), k, b, (1,) * 3, (3,) * 3)
            assert brute == solve73(p, k, b, (3,) * 3, (1,) * 3, fn=fn, fp=fp)
    fees = (4,) * 2
    p = (F(4, 5), F(9, 10))
    for k, t in product((1, 2), (F(4), F(5), F(6))):
        curve = frontier(tuple(Item(x, 4, 1) for x in p), k)
        bound = max(t * v.hits - v.cost for v in curve.knots)
        assert solve73(p, k, 10, fees, (1, 1), gate=2, weight=t) == bound
    print("T73 reserve and cost comparisons", 12)


def scale():
    n = 20_000
    p = (F(1, 2),) * (n // 4) + (F(1, 4),) * (3 * n // 4)
    d = (2,) * (n // 2) + (1,) * (n // 2)
    blocks = tuple(map(binary, p))
    upper, log = envelope(blocks, (BudgetRow(64, d),), 5)
    fixed = 5 - sum((5 - j) * comb(32, j) for j in range(5)) * F(1, 2**32)
    assert upper - fixed == F(875961257669518164889835, 79228162514264337593543950336)
    assert log[0].ranks[-1] == 64
    print("scale blocks / visits / TP gap", n, log[0].ranks[-1], upper - fixed)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    check_blocks()
    check_heap()
    check_adaptive_order()
    check_cascade()
    check_cost()
    check_mandatory()
    check_t73()
    scale()
