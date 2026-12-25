"""T78. Full direct coverage, independent items, noisy tiers, one hard account.

No reference-bit access at execution. The planner uses exact local models.
All costs are fixed positive integers. Highest valid paid tier controls eligibility.
"""

from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import pairwise, product
from math import comb, isqrt, prod

ZERO, ONE = F(0), F(1)


class NoCoverage(Exception):
    """Even the minimum guaranteed direct charges exceed the budget."""


def _exact(x):
    if type(x) not in (int, F):
        raise TypeError("integer or Fraction required")
    return F(x)


def _score(z):
    if z is not None and not 0 <= _exact(z) <= 1:
        raise ValueError("invalid positive score")


@dataclass(frozen=True)
class Rule:
    tp: F = ONE
    fp: F = ONE
    fn: F = ONE
    min_tier: int = 0
    min_score: F = ZERO

    def __post_init__(self):
        if (
            _exact(self.tp) <= 0
            or min(_exact(self.fp), _exact(self.fn)) < 0
            or type(self.min_tier) is not int
            or self.min_tier < 0
            or not 0 <= _exact(self.min_score) <= 1
        ):
            raise ValueError("invalid utility or eligibility rule")


@dataclass(frozen=True)
class Atom:
    mass: F
    truth: int
    reads: tuple[F | None, ...]


@dataclass(frozen=True)
class Item:
    costs: tuple[int, ...]
    atoms: tuple[Atom, ...]

    def __post_init__(self):
        if (
            type(self.costs) is not tuple
            or not self.costs
            or any(type(c) is not int or c < 1 for c in self.costs)
            or any(c <= self.costs[0] for c in self.costs[1:])
        ):
            raise ValueError("need fixed positive prices and a strictly cheapest tier 0")
        if type(self.atoms) is not tuple:
            raise TypeError("immutable local support required")
        for a in self.atoms:
            if (
                type(a) is not Atom
                or _exact(a.mass) < 0
                or type(a.truth) is not int
                or a.truth not in (0, 1)
                or type(a.reads) is not tuple
                or len(a.reads) != len(self.costs)
                or a.reads[0] is None
            ):
                raise ValueError("invalid support or unreliable fallback")
            for v in a.reads:
                _score(v)
        if sum(a.mass for a in self.atoms) != 1:
            raise ValueError("local masses must sum to one")


@dataclass(frozen=True, eq=False)
class Route:
    # Conditional local continuation. A leaf decides whether to return this item.
    value: F
    cost: F
    worst: int
    pmf: tuple[tuple[int, F], ...]
    tier: int | None = None
    children: tuple[tuple[F | None, "Route"], ...] = ()
    admit: bool = False


def _slope(a, b):
    return (b.value - a.value) / (b.cost - a.cost)


def _hull(routes):
    result = []
    for r in sorted(routes, key=lambda p: (p.cost, -p.value, p.worst)):
        if result and (result[-1].cost == r.cost or result[-1].value >= r.value):
            continue
        while len(result) > 1 and _slope(result[-2], result[-1]) <= _slope(result[-1], r):
            result.pop()
        result.append(r)
    return tuple(result)


def _join(tier, fee, chosen, weights):
    value = cost = ZERO
    worst = 0
    pmf = defaultdict(F)
    for z, p in chosen.items():
        worst = max(worst, p.worst)
        if weights[z]:
            value += weights[z] * p.value
            cost += weights[z] * (fee + p.cost)
            for b, q in p.pmf:
                pmf[b + fee] += weights[z] * q
    return Route(value, cost, fee + worst, tuple(sorted(pmf.items())), tier, tuple(chosen.items()))


def envelope(item, limit, rule=Rule()):
    """Concave frontier for one item. Every continuation must fit limit, even at mass 0."""
    if type(item) is not Item or type(rule) is not Rule:
        raise TypeError("need immutable Item and Rule")

    @cache
    def visit(paid):
        observed = dict(paid)
        valid = [t for t, z in paid if z is not None]
        rest = limit - sum(item.costs[t] for t in observed)
        atoms = [a for a in item.atoms if all(a.reads[t] == z for t, z in paid)]
        mass = sum((_exact(a.mass) for a in atoms), ZERO)
        options = []
        if valid:
            top = max(valid)
            eligible = top >= rule.min_tier and observed[top] >= rule.min_score
            prob = sum((a.mass for a in atoms if a.truth), ZERO) / mass if mass else ZERO
            accept = rule.tp * prob - rule.fp * (ONE - prob)
            reject = -rule.fn * prob
            take = eligible and accept > reject
            options.append(Route(accept if take else reject, ZERO, 0, ((0, ONE),), admit=take))
        for tier, fee in enumerate(item.costs):
            if tier in observed or fee > rest:
                continue
            cells = defaultdict(F)
            for a in atoms:
                cells[a.reads[tier]] += a.mass
            front = {z: visit(tuple(sorted((*paid, (tier, z))))) for z in cells}
            if not all(front.values()):
                continue
            weights = {z: u / mass if mass else ZERO for z, u in cells.items()}
            current = {z: plans[0] for z, plans in front.items()}
            options.append(_join(tier, fee, current, weights))
            # Independent choices after each readout form a weighted Minkowski sum.
            edges = [
                (_slope(a, b), z, b)
                for z, plans in front.items()
                if weights[z]
                for a, b in pairwise(plans)
            ]
            for _, z, next_plan in sorted(edges, key=lambda t: -t[0]):
                current[z] = next_plan
                options.append(_join(tier, fee, current, weights))
        if not mass and options:
            return (min(options, key=lambda r: r.worst),)
        return _hull(options)

    if type(limit) is not int or limit < 0:
        raise ValueError("nonnegative integer capacity required")
    result = visit(())
    visit.cache_clear()
    return result


@dataclass(frozen=True)
class Run:
    start: int
    count: int
    item: Item
    plan: Route
    fallback: Route

    @property
    def ratio(self):
        if self.plan.cost == self.fallback.cost:
            return ZERO
        return _slope(self.fallback, self.plan)


@dataclass(frozen=True)
class Trace:
    returned: tuple[int, ...]
    spent: int
    calls: int
    fallbacks: int


@dataclass(frozen=True)
class Vertical:
    budget: int
    reserved: int
    baseline: F
    planned: F
    expected_cost: F  # Nominal full plans before guard. Upper bound on deployed expectation.
    lower: F
    upper: F
    runs: tuple[Run, ...]
    variance: F

    def threshold(self, floor):
        u = _exact(floor)
        if self.lower >= u:
            return "FEASIBLE"
        return "QUALITY_CONFLICT" if self.upper < u else "UNRESOLVED"

    def execute(self, observe):
        # Actual tier readouts have not been inspected before route selection.
        paid = calls = fallbacks = 0
        hold = self.reserved
        answer = []
        for g in self.runs:
            for i in range(g.start, g.start + g.count):
                hold -= g.fallback.worst
                route = g.plan
                if paid + hold + route.worst > self.budget:
                    route = g.fallback
                    fallbacks += 1
                while route.tier is not None:
                    t = route.tier
                    fee = g.item.costs[t]
                    if paid + hold + route.worst > self.budget:
                        raise AssertionError("unfunded continuation")
                    z = observe(i, t)
                    calls += 1
                    paid += fee
                    _score(z)
                    nxt = dict(route.children)
                    if z not in nxt:
                        raise ValueError("outside hard support")
                    route = nxt[z]
                if route.admit:
                    answer.append(i)
        return Trace(tuple(answer), paid, calls, fallbacks)

    def distribution(self):
        """Optional exact forward evaluation of the deployed rule. Pseudopolynomial."""
        left = {self.budget - self.reserved: ONE}
        value = ZERO
        for g in self.runs:
            base = g.fallback.worst
            for _ in range(g.count):
                nxt = defaultdict(F)
                for b, m in left.items():
                    p = g.plan if g.plan.worst - base <= b else g.fallback
                    value += m * p.value
                    for c, q in p.pmf:
                        nxt[b + base - c] += m * q
                left = nxt
        assert sum(left.values()) == 1 and min(left) >= 0
        return value, self.budget - sum(b * p for b, p in left.items())


def _root_upper(x):
    n = x.numerator * x.denominator
    r = isqrt(n)
    return F(r + int(r * r < n), x.denominator)


def _groups(groups):
    snapshot = tuple((n, item) for n, item in groups)
    if any(type(n) is not int or n <= 0 or type(item) is not Item for n, item in snapshot):
        raise ValueError("invalid group")
    return snapshot


def vertical(groups, budget, rule=Rule()):
    """Groups are (count, Item) pairs in candidate-ID order. Deterministic policy.

    The upper bound requires independent items AND a product hard support.
    For a smaller joint hard support replace upper with positive_upper().
    """
    groups = _groups(groups)
    if type(budget) is not int or budget < 0 or type(rule) is not Rule:
        raise ValueError("invalid query")
    reserve = sum(n * i.costs[0] for n, i in groups)
    if reserve > budget:
        raise NoCoverage("mandatory direct coverage is unaffordable")
    extra = budget - reserve
    fronts = [envelope(i, i.costs[0] + extra, rule) for _, i in groups]
    assert all(f[0].worst == f[0].cost == i.costs[0] for f, (_, i) in zip(fronts, groups))
    counts = [[n] + [0] * (len(f) - 1) for (n, _), f in zip(groups, fronts)]
    edges = sorted(
        (
            (_slope(a, b), i, j, b.cost - a.cost)
            for i, f in enumerate(fronts)
            for j, (a, b) in enumerate(pairwise(f))
        ),
        key=lambda x: -x[0],
    )
    left = F(extra)
    fractional = ZERO
    for slope, i, j, fee in edges:
        n = counts[i][j]
        take = min(n, left // fee)
        counts[i][j] -= take
        counts[i][j + 1] += take
        left -= take * fee
        if take < n:
            fractional = slope * left
            break

    runs = []
    offset = 0
    for (_, item), count, front in zip(groups, counts, fronts, strict=True):
        for amount, route in zip(count, front, strict=True):
            if amount:
                runs.append(Run(offset, amount, item, route, front[0]))
                offset += amount
    runs.sort(key=lambda g: -g.ratio)
    assert all(0 <= g.ratio <= rule.tp + rule.fp + rule.fn for g in runs)
    planned = sum((g.plan.value * g.count for g in runs), ZERO)
    baseline = sum((g.fallback.value * g.count for g in runs), ZERO)
    variance = sum(
        (g.count * sum(p * (b - g.plan.cost) ** 2 for b, p in g.plan.pmf) for g in runs), ZERO
    )
    # The longest deterministic prefix is always funded; the remainder can only
    # lose at the largest ratio of a potentially skipped run.
    room = extra
    guaranteed = baseline
    ratio = ZERO
    maximum = max((g.plan.worst - g.fallback.worst for g in runs), default=0)
    for g in runs:
        d = g.plan.worst - g.fallback.worst
        safe = min(g.count, room // d) if d else g.count
        guaranteed += safe * (g.plan.value - g.fallback.value)
        room -= safe * d
        if safe < g.count:
            ratio = g.ratio
            break
    center = F(maximum) - left
    missed = (center + _root_upper(center**2 + variance)) / 2
    lower = max(guaranteed, planned - ratio * missed)
    return Vertical(
        budget,
        reserve,
        baseline,
        planned,
        F(budget) - left,
        lower,
        planned + fractional,
        tuple(runs),
        variance,
    )


def positive_upper(groups, budget, rule=Rule()):
    """Upper bound only when nominal independence holds but hard support may not factor."""
    groups = _groups(groups)
    relaxed = ((n, Item(i.costs, tuple(a for a in i.atoms if a.mass))) for n, i in groups)
    return vertical(relaxed, budget, rule).upper


# Verification below uses exhaustive whole-query worlds only for tiny instances.


def profiles():
    """Synthetic easy, direct-high, and upgrade-on-ambiguity classes."""
    half = F(1, 2)
    templates = []
    for kind in range(3):
        rows = []
        for y in (0, 1):
            low = (((y, ONE),), ((half, ONE),), ((y, 1 - half / 2), (half, half / 2)))[kind]
            for z, t in low:
                for err, p in enumerate((F(7, 8), F(1, 8))):
                    rows.append(Atom(t * p / 2, y, (z, y ^ err)))
        templates.append(Item((1, 3), tuple(rows)))
    return tuple(templates)


def _value(truth, decision, rule):
    hit = sum(truth[i] for i in decision)
    return rule.tp * hit - rule.fp * (len(decision) - hit) - rule.fn * (sum(truth) - hit)


def _worlds(items):
    return tuple(
        (
            prod(_exact(a.mass) for a in state),
            tuple(a.truth for a in state),
            tuple(a.reads for a in state),
        )
        for state in product(*(i.atoms for i in items))
    )


def _exact_tree(items, rule=Rule(), price=ZERO):
    """Alternative recursion on the joint history. No local hull, no reserved order."""
    worlds = _worlds(items)
    ready = tuple((i, t) for i, a in enumerate(items) for t in range(len(a.costs)))

    @cache
    def visit(ids, paid, left):
        history = dict(paid)
        covered = {}
        for (i, t), z in paid:
            if z is not None and (i not in covered or covered[i][0] < t):
                covered[i] = (t, z)
        best = None
        if len(covered) == len(items):
            eligible = [
                i for i, (t, z) in covered.items() if t >= rule.min_tier and z >= rule.min_score
            ]
            cost = sum(items[i].costs[t] for (i, t), _ in paid)
            for chosen in product((False, True), repeat=len(eligible)):
                answer = [i for i, b in zip(eligible, chosen) if b]
                u = sum(
                    worlds[j][0] * (_value(worlds[j][1], answer, rule) - price * cost) for j in ids
                )
                if best is None or u > best:
                    best = u
        for i, t in ready:
            c = items[i].costs[t]
            if (i, t) in history or c > left:
                continue
            cells = defaultdict(list)
            for j in ids:
                cells[worlds[j][2][i][t]].append(j)
            total = ZERO
            for z, branch in cells.items():
                value = visit(tuple(branch), tuple(sorted((*paid, ((i, t), z)))), left - c)
                if value is None:
                    break
                total += value
            else:
                if best is None or total > best:
                    best = total
        return best

    return lambda budget: visit(tuple(range(len(worlds))), (), budget)


def _replay(items, result, rule):
    value = cost = ZERO

    def one(reads):
        queried = set()
        top = {}

        def observe(i, t):
            assert (i, t) not in queried
            queried.add((i, t))
            score = reads[i][t]
            if score is not None:
                top[i] = max(t, top.get(i, -1))
            return score

        trace = result.execute(observe)
        assert len(top) == len(items) and trace.calls == len(queried)
        assert all(
            top[i] >= rule.min_tier and reads[i][top[i]] >= rule.min_score for i in trace.returned
        )
        assert len(set(trace.returned)) == len(trace.returned)
        assert trace.spent == sum(items[i].costs[t] for i, t in queried) <= result.budget
        return trace

    for p, y, reads in _worlds(items):
        trace = one(reads)
        value += p * _value(y, trace.returned, rule)
        cost += p * trace.spent
    return value, cost


def _failing_profile():
    return Item(
        (1, 2, 4),
        (
            Atom(F(1, 4), 1, (F(1, 4), 0, 1)),
            Atom(F(1, 4), 0, (F(1, 4), 1, 0)),
            Atom(F(1, 4), 1, (F(1, 4), None, 1)),
            Atom(F(1, 4), 0, (F(1, 4), None, None)),
            Atom(0, 1, (F(1, 2), None, None)),
        ),
    )


def _checks():
    a, b, c = profiles()
    d = _failing_profile()
    cases = exact = 0
    for items, rule in [
        ((a, b, c), Rule()),
        ((c, c), Rule()),
        ((b, d), Rule()),
        ((c, d), Rule(min_score=F(1, 2))),
        ((d,), Rule(min_tier=1)),
    ]:
        oracle = _exact_tree(items, rule)
        base = sum(i.costs[0] for i in items)
        assert oracle(base - 1) is None
        for budget in range(base, 1 + sum(sum(i.costs) for i in items)):
            result = vertical([(1, i) for i in items], budget, rule)
            optimal = oracle(budget)
            deployed, paid = result.distribution()
            assert result.lower <= deployed <= optimal <= result.upper
            assert paid <= result.expected_cost <= budget
            assert (deployed, paid) == _replay(items, result, rule)
            cases += 1
            exact += deployed == optimal
    print("joint recursion and replay", cases, "deployed optimal", exact)

    checks = 0
    for item in (a, b, c, d):
        for cap in range(item.costs[0], sum(item.costs) + 1):
            hull = envelope(item, cap)
            slopes = tuple(_slope(x, y) for x, y in pairwise(hull))
            for price in (ZERO, F(1, 7), ONE, *slopes):
                direct = _exact_tree((item,), price=price)(cap)
                assert direct == max(p.value - price * p.cost for p in hull)
                checks += 1
    print("local weighted checks", checks)
    result = vertical(((2, c),), 5)
    value, cost = result.distribution()
    assert value == _exact_tree((c, c))(5) == F(227, 256) < result.upper == F(29, 32)
    assert result.threshold(F(9, 10)) == "UNRESOLVED"
    print("two ambiguous", result.lower, value, result.upper, "spent", cost)
    try:
        vertical(((2, c),), 1)
    except NoCoverage:
        pass
    else:
        raise AssertionError("missing minimum coverage reserve")


def _boundaries():
    # A correlated joint law can beat the independent-item upper bound.
    half = F(1, 2)
    first = Item((1,), (Atom(half, 0, (0,)), Atom(half, 1, (1,))))
    second = Item((1,), (Atom(half, 0, (half,)), Atom(half, 1, (half,))))
    independent = vertical(((1, first), (1, second)), 2)
    shared = sum(half * _value((y, y), (0, 1) if y else (), Rule()) for y in (0, 1))
    assert independent.upper == half < shared == 1
    # Caller-owned lists cannot alter a plan after compilation.
    raw = [[2, first]]
    saved = vertical(raw, 2)
    raw[0][:] = [1, second]
    assert saved.reserved == 2 and saved.lower == 1
    try:
        Item((1,), (Atom(1, 1, [1]),))
    except ValueError:
        pass
    else:
        raise AssertionError("mutable read vector accepted")
    try:
        positive_upper([(1, object())], 2)
    except ValueError:
        pass
    else:
        raise AssertionError("must validate the original item before relaxing hard support")
    # Independence in probability does not make zero-mass support rectangular.
    risky = Item(
        (1, 2), (Atom(half, 0, (half, 0)), Atom(half, 1, (half, 1)), Atom(0, 0, (half, None)))
    )
    sentinel = Item((1,), (Atom(1, 0, (1,)), Atom(0, 0, (0,))))
    groups = ((1, risky), (1, sentinel))
    # The only zero-mass joint path pairs first-item failure with sentinel score 0.
    witness = ZERO
    for a, b in [
        (risky.atoms[0], sentinel.atoms[0]),
        (risky.atoms[1], sentinel.atoms[0]),
        (risky.atoms[2], sentinel.atoms[1]),
    ]:
        t = b.reads[0]
        assert a.reads[t] is not None and 1 + risky.costs[t] <= 3
        witness += a.mass * _value((a.truth, b.truth), (0,) if t and a.reads[t] else (), Rule())
    assert vertical(groups, 3).upper == 0 < witness == positive_upper(groups, 3) == half
    # Equal-price risky first requests violate the cheap endpoint requirement.
    try:
        Item((1, 1), risky.atoms)
    except ValueError:
        pass
    else:
        raise AssertionError("a tied risky item needs a separate block analysis")
    # Two singleton high requests cost 4; a joint one-wave offer costs only 2.
    separate = Item((1, 2), (Atom(half, 0, (half, 0)), Atom(half, 1, (half, 1))))
    isolated = vertical(((2, separate),), 2)
    batched = sum(half**2 * sum(y) for y in product((0, 1), repeat=2))
    assert isolated.upper == 0 < batched == 1
    # At score floor 1/2, paying the next tier can remove eligibility.
    forced = Item((1, 2), (Atom(F(1, 4), 1, (1, 1)), Atom(F(3, 4), 1, (1, 0))))
    good = vertical(((1, forced),), 3, Rule(min_score=half))
    bad = sum(a.mass * (1 if a.reads[1] else -1) for a in forced.atoms)
    assert bad == -half < good.lower == good.upper == 1
    # Equal marginals (Y, low) and (Y, high), different upgrade value at low=1/2.
    for error_when_ambiguous, gain in [(half, ZERO), (ZERO, half)]:
        atoms = tuple(
            Atom(mass * prob / 2, y, (low, y ^ flip))
            for y in (0, 1)
            for low, mass, err in (
                (half, F(1, 4), error_when_ambiguous),
                (y, F(3, 4), (half - error_when_ambiguous) / 3),
            )
            for flip, prob in ((1, err), (0, 1 - err))
        )
        profile = Item((1, 3), atoms)
        for y in (0, 1):
            assert sum(a.mass for a in atoms if a.truth == y and a.reads[0] == half) == F(1, 8)
            assert sum(a.mass for a in atoms if a.truth == y and a.reads[1] != y) == F(1, 16)
        assert _exact_tree((profile,))(4) == F(3, 8) + gain / 4
    competitor = Item((1, 4), profiles()[1].atoms)
    assert ZERO < _exact_tree((competitor,))(4) == F(5, 16) < half
    print(
        "correlation",
        independent.upper,
        shared,
        "batch",
        isolated.upper,
        batched,
        "forced upgrade",
        good.lower,
        bad,
    )


def _tight():
    # Low identifies the truth or signals ambiguity. Only then is high reliable.
    item = Item(
        (1, 3),
        tuple(Atom(F(1, 4), y, (F(1, 2), y)) for y in (0, 1))
        + tuple(Atom(F(1, 8), y, (y, z)) for y, z in product((0, 1), repeat=2)),
    )
    for m in (1, 2, 4, 8, 16, 32):
        result = vertical(((2 * m, item),), 5 * m)
        gap = F(m * comb(2 * m, m), 4 ** (m + 1))
        value, paid = result.distribution()
        assert result.upper == m and result.lower <= value == m - gap
        assert paid == 5 * m - 6 * gap
        if m == 1:
            assert _exact_tree((item, item))(5) == value == F(7, 8)
    print("tight gaps checked through", 2 * m, "items")


def _large():
    m = 40000
    a, b, c = profiles()
    solution = vertical(((m, a), (m, b), (m, c)), 23 * m // 4)
    assert solution.variance == 67500
    assert solution.upper == solution.planned == F(81, 64) * m
    assert solution.lower == F(4858685, 96)
    assert solution.threshold(50611) == "FEASIBLE"
    assert solution.threshold(50626) == "QUALITY_CONFLICT"
    assert solution.threshold(50612) == "UNRESOLVED"
    assert [g.plan.tier for g in solution.runs] == [1, 0, 0]
    static = F(19, 16) * m + F(5, 64) * (m // 4)
    assert static < solution.lower
    print("items", 3 * m, "reserve", solution.reserved, "budget", solution.budget)
    print("base", solution.baseline, "static", static, "vertical", solution.lower, solution.upper)

    def observe(i, t):
        # One intentionally adverse but supported path. Every uncertain item triggers.
        return F(1, 2) if i >= 2 * m and t == 0 else 1

    trace = solution.execute(observe)
    assert trace.spent == solution.budget and trace.fallbacks == 3 * m // 4
    assert len(trace.returned) == 3 * m
    print("all-trigger path", trace.spent, "calls", trace.calls, "fallbacks", trace.fallbacks)


def stress():
    """Optional independent recursion and replay across synthetic two-item queries."""
    from random import Random

    rng = Random(3391)
    cases = hits = 0
    for _ in range(60):
        items = []
        for _ in range(2):
            n = rng.randint(2, 3)
            costs = (rng.randint(1, 2),) + tuple(rng.randint(3, 7) for _ in range(n - 1))
            rows = tuple(
                Atom(
                    p,
                    rng.randrange(2),
                    (F(rng.randrange(3), 2),)
                    + tuple(rng.choice((0, F(1, 2), 1, None)) for _ in range(n - 1)),
                )
                for p in (F(2, 5), F(2, 5), F(1, 5), F(0))
            )
            items.append(Item(costs, rows))
        rule = Rule(
            rng.randint(1, 3),
            rng.randint(0, 3),
            rng.randint(0, 3),
            min_tier=rng.randint(0, 2),
            min_score=F(rng.randrange(3), 2),
        )
        oracle = _exact_tree(items, rule)
        for budget in range(sum(i.costs[0] for i in items), 1 + sum(sum(i.costs) for i in items)):
            result = vertical([(1, item) for item in items], budget, rule)
            optimal = oracle(budget)
            deployed, paid = result.distribution()
            assert result.lower <= deployed <= optimal <= result.upper
            assert paid <= result.expected_cost <= budget
            assert (deployed, paid) == _replay(items, result, rule)
            cases += 1
            hits += deployed == optimal
    print("stress", cases, "deployed optimal", hits)


def cross_check():
    """Optional T65/T73 cross-check using separate exact public wave semantics."""
    from physical import Bill, Budget, Count, Device, Query, Request, Space, World
    from search import Price, search

    def compare(items, rule):
        n = len(items)
        actions = [
            Request(f"{i}-{t}", "S0", (i,), tier=t)
            for i, item in enumerate(items)
            for t in range(len(item.costs))
        ]
        worlds = [
            World(
                (p,),
                truth,
                {
                    f"{i}-{t}": (() if z is None else (z,))
                    for i, scores in enumerate(reads)
                    for t, z in enumerate(scores)
                },
            )
            for p, truth, reads in _worlds(items)
        ]

        def cost(batch, raw, mode):
            (a,) = batch
            return Bill(exec=items[a.ids[0]].costs[a.tier])

        device = Device(ref=3, width=1, complete=True, price=cost)
        oracle = _exact_tree(items, rule)
        checked = 0
        for budget in range(n - 1, 1 + sum(sum(item.costs) for item in items)):
            query = Query(
                Budget(Bill(exec=budget)),
                coverage=(Count("direct", n),),
                min_tier=rule.min_tier,
                min_score=rule.min_score,
            )
            answer = search(Space(query, device, actions, worlds), Price((1,)))
            assert answer.lower == answer.upper == oracle(budget)
            checked += 1
        return checked

    _, b, c = profiles()
    d = _failing_profile()
    total = (
        compare((c, c), Rule()) + compare((b, d), Rule()) + compare((c, d), Rule(min_score=F(1, 2)))
    )
    print("T73 comparisons", total)


if __name__ == "__main__":
    _checks()
    _boundaries()
    _tight()
    _large()
