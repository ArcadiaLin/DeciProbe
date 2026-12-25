"""T84. Is there a plan that needs no preference over the supplied profiles?"""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache

from decide import Choice, Lottery, Row
from physical import count
from runtime import Intent
from search import Price, evaluate


@dataclass(frozen=True)
class Verdict:
    status: str
    personal: tuple[Choice, ...]
    # Only the pair below authorizes a common optimum.
    intent: Intent | None
    plan: Lottery | None
    # Separate witness to the original promises. No objective is imputed.
    feasible: Lottery | None
    calls: int
    expansions: int


def _profiles(p, goals):
    goals = tuple(goals)
    if not goals or any(g.randomize != goals[0].randomize for g in goals):
        raise ValueError("nonempty profiles with one permission for lotteries required")
    for g in goals:
        g.rows(p)
    return goals


def _feasibility(p, randomize, rows):
    # No numeric scalarization of the goals. This dummy objective is constant.
    zero = Row(Price((0,) * p.h))
    return Intent(((zero,),), tuple(dict.fromkeys(rows)), randomize)


def _attain(goal, fixed):
    if len(fixed) != len(goal.levels):
        raise ValueError("need the entire lexicographic optimum")
    return goal.promises + tuple(
        Row(r.price, r.target + z)
        for group, z in zip(goal.levels, fixed, strict=True)
        for r in group
    )


def common(p, goals, *, baselines=(), calls=None, expansions=None):
    """No averaging of candidate laws. Work caps are shared by all T74 solves."""
    goals = _profiles(p, goals)
    coin = goals[0].randomize
    for limit in (calls, expansions):
        if limit is not None:
            count(limit)
    from mosaic import Mosaic

    seeds = [
        p.certified(b).policy if type(p) is Mosaic else evaluate(p, b).policy for b in baselines
    ]
    used = expanded = 0
    known = []

    def solve(goal):
        nonlocal used, expanded
        reply = goal.plan(
            p,
            baselines=seeds,
            calls=None if calls is None else calls - used,
            expansions=None if expansions is None else expansions - expanded,
        )
        used += reply.calls
        expanded += reply.expansions
        if reply.plan:
            seeds.extend(x.policy for _, x in reply.plan.parts)
        return reply

    def done(status, *, intent=None, plan=None, safe=None):
        return Verdict(status, tuple(known), intent, plan, safe, used, expanded)

    necessary = tuple(r for g in goals for r in g.promises)
    complete = []
    for g in goals:
        result = solve(g)
        known.append(result)
        if result.status == "HARD_INFEASIBLE":
            return done("HARD_INFEASIBLE")
        if result.status == "PROMISE_CONFLICT":
            return done("INDIVIDUAL_CONFLICT")
        if result.status == "OPTIMAL":
            complete.extend(_attain(g, result.fixed))

    def satisfies(plan, rows):
        return plan is not None and all(plan.value(r) >= 0 for r in rows)

    # A single policy returned for a particular law may already work everywhere.
    if all(r.status == "OPTIMAL" for r in known):
        optimal = _feasibility(p, coin, complete)
        witness = next((x.plan for x in known if satisfies(x.plan, complete)), None)
        if witness is None:
            response = solve(optimal)
            witness = response.plan
            if witness is None and response.status != "PROMISE_CONFLICT":
                safe = next((x.plan for x in known if satisfies(x.plan, necessary)), None)
                return done("UNRESOLVED", safe=safe)
        if witness:
            return done("COMMON_OPTIMUM", intent=optimal, plan=witness, safe=witness)
        opposed = True
    else:
        opposed = False

    # Check a different question only when no common optimum is available.
    safe = next((x.plan for x in known if satisfies(x.plan, necessary)), None)
    if safe is None:
        result = solve(_feasibility(p, coin, necessary))
        if result.status == "HARD_INFEASIBLE":
            return done("HARD_INFEASIBLE")
        if result.status == "PROMISE_CONFLICT":
            return done("JOINT_CONFLICT" if opposed else "PROMISE_CONFLICT")
        safe = result.plan
    if opposed:
        return done("NEED_PREFERENCE_OR_SIGNAL" if safe else "NO_COMMON_OPTIMUM", safe=safe)
    return done("UNRESOLVED", safe=safe)


@dataclass(frozen=True)
class Advice:
    profiles: tuple[int, ...]
    intent: Intent
    plan: Lottery


def deterministic_advice(p, goals):
    """Small profile sets only. Return a minimum partition, not an actual label source."""
    goals = _profiles(p, goals)
    coin = goals[0].randomize
    solutions = tuple(g.plan(p) for g in goals)
    if any(c.status != "OPTIMAL" for c in solutions):
        raise ValueError("the individual optima must exist")
    groups = tuple(_attain(g, s.fixed) for g, s in zip(goals, solutions, strict=True))

    @cache
    def cell(m):
        ids = tuple(i for i in range(len(goals)) if m & (1 << i))
        intent = _feasibility(p, coin, (r for i in ids for r in groups[i]))
        c = intent.plan(p)
        if c.status == "PROMISE_CONFLICT":
            return None
        if not c.plan:
            raise ArithmeticError("incomplete feasibility oracle")
        return Advice(ids, intent, c.plan)

    @cache
    def split(mask):
        if not mask:
            return ()
        if answer := cell(mask):
            return (answer,)
        first = mask & -mask
        rest = mask ^ first
        best = None
        s = rest
        while s:
            s = (s - 1) & rest
            if part := cell(s | first):
                option = (part,) + split(rest ^ s)
                if best is None or len(option) < len(best):
                    best = option
                if len(best) == 2:
                    break
        if best is None:
            raise AssertionError("singletons are feasible")
        return best

    return split((1 << len(goals)) - 1)


def _branches(signal=True, need=0):
    from physical import Bill, Budget, Count, Device, Query, Request, Space, World

    q = Query(Budget(Bill(exec=3)), 1, (Count("direct", need),), min_score=1, fn=0)
    actions = (Request("a", "S0", (0,)), Request("b", "S0", (1,)))
    if signal:
        actions += (Request("p", "S4", (0, 1)),)
    worlds = []
    for j in (0, 1):
        y = (1 - j, j)
        reads = {"a": (y[0],), "b": (y[1],)}
        if signal:
            reads["p"] = (j,)
        worlds.append(World(y, y, reads))

    def price(batch, reads, mode):
        return Bill(exec=1 if batch[0].kind == "S4" else 2)

    return Space(q, Device(0, price=price, complete=True), actions, worlds)


def _rates(n, coin):
    from decide import each, saving
    from physical import Bill, Budget, Count, Device, Query, Request, Space, World

    q = Query(Budget(Bill(exec=2)), 1, (Count("direct", 1),), min_score=1, fn=0)
    v = tuple(F(i + 2, n + 1) for i in range(n))
    actions = (Request("a", "S0", (0,)), Request("b", "S0", (1,)))
    worlds = (
        World(tuple(1 - x for x in v), (0, 0), {"a": (0,), "b": (0,)}),
        World(v, (0, 1), {"a": (0,), "b": (1,)}),
    )

    def price(batch, reads, mode):
        return Bill(exec=1 if batch[0].key == "a" else 2)

    p = Space(q, Device(0, price=price, complete=True), actions, worlds)
    floors = each(p, (F(1, n + 1),) * n)
    return p, tuple(Intent(((saving(p, r.price.gain),),), (r,), coin) for r in floors)


def _check_intervals():
    from collections import Counter
    from itertools import product

    from decide import each, saving
    from physical import Bill, Budget, Count, Device, Query, Request, Space, World

    # Compare two mutually exclusive direct checks. If x is the chance of
    # buying B, the quality-feasible choices form one closed interval per law.
    q = Query(Budget(Bill(exec=2)), 1, (Count("direct", 1),), min_score=1, fn=0)
    actions = (Request("a", "S0", (0,), exclude=("b",)), Request("b", "S0", (1,)))
    tally = Counter()
    half = F(1, 2)

    def interval(a, b, coin):
        if a == b:
            return (0, 1) if a >= half else (1, 0)
        cut = (half - a) / (b - a)
        lo, hi = (max(0, cut), 1) if b > a else (0, min(1, cut))
        if not coin:
            lo, hi = (int(lo > 0), int(hi >= 1))
            if max(a, b) < half:
                return (1, 0)
        return lo, hi

    for rates in product((F(0), half, F(1)), repeat=4):
        worlds = []
        for j in range(2):
            for a, b in product((0, 1), repeat=2):
                mass = (rates[2 * j] if a else 1 - rates[2 * j]) * (
                    rates[2 * j + 1] if b else 1 - rates[2 * j + 1]
                )
                worlds.append(
                    World((mass * (1 - j), mass * j), (a, b), {"a": (a,), "b": (b,)}, str(j))
                )
        for invert in (0, 1):

            def price(batch, reads, mode, invert=invert):
                return Bill(exec=1 + (batch[0].ids[0] ^ (int(mode) * invert)))

            p = Space(q, Device(0, price=price, complete=True), actions, worlds)
            for coin in (False, True):
                demands = each(p, (half, half))
                goals = tuple(
                    Intent(((saving(p, r.price.gain),), (Row(r.price),)), (r,), coin)
                    for r in demands
                )
                sides = [interval(rates[2 * i], rates[2 * i + 1], coin) for i in (0, 1)]
                left, right = sides[0][0], sides[1][invert]
                if any(l > u for l, u in sides):
                    status = "INDIVIDUAL_CONFLICT"
                elif max(l for l, u in sides) > min(u for l, u in sides):
                    status = "JOINT_CONFLICT"
                elif left != right:
                    status = "NEED_PREFERENCE_OR_SIGNAL"
                else:
                    status = "COMMON_OPTIMUM"
                result = common(p, goals)
                assert result.status == status, (rates, invert, coin, status, result)
                if result.plan:
                    assert left == sum(
                        m for m, x in result.plan.parts if x.policy.move.keys == ("b",)
                    )
                tally[status] += 1
    print("two-arm intersections", sum(tally.values()), dict(sorted(tally.items())))


def _test():
    from decide import each, saving
    from runtime import run

    p = _branches()
    for coin in (False, True):
        solo = tuple(Intent(((r,),), (), coin) for r in each(p))
        lex = tuple(Intent(((r,), (saving(p, r.price.gain),)), (), coin) for r in each(p))
        hard = tuple(Intent(g.levels, (Row(g.levels[0][0].price, 1),), coin) for g in solo)
        x = common(p, solo)
        assert x.status == "COMMON_OPTIMUM"
        for j in (0, 1):
            receipt = run(
                p,
                x.intent,
                x.plan,
                observe=lambda a, j=j: p.predict(a.keys, j),
                randbelow=lambda n: 0,
            )
            assert receipt.final is not None and receipt.final.returned == (j,)
            assert receipt.spent.exec == 3 and receipt.records[0].action.keys == ("p",)
        y = common(p, lex)
        assert y.status == "NEED_PREFERENCE_OR_SIGNAL" and y.plan is None and y.feasible
        assert all(z.fixed == (1, -2) for z in y.personal)
        bare = _branches(False)
        assert common(bare, hard).status == "JOINT_CONFLICT"
        assert common(_branches(False, 2), hard).status == "HARD_INFEASIBLE"
        excessive = tuple(Intent(g.levels, (Row(g.promises[0].price, 2),), coin) for g in hard)
        assert common(bare, excessive).status == "INDIVIDUAL_CONFLICT"
        print("lottery", coin, "TP", x.status, "TP then cost", y.status)

        for g, status in ((solo, x.status), (lex, y.status)):
            for cap in range(8):
                partial = common(p, g, calls=cap, expansions=2 * cap)
                assert partial.status in (status, "UNRESOLVED", "NO_COMMON_OPTIMUM")
                assert partial.calls <= cap and partial.expansions <= 2 * cap
                if partial.plan is not None:
                    assert status == "COMMON_OPTIMUM"

    n = 5
    for coin in (False, True):
        p, goals = _rates(n, coin)
        x = common(p, goals)
        coding = deterministic_advice(p, goals)
        if coin:
            assert x.status == "NEED_PREFERENCE_OR_SIGNAL"
            assert len(coding) == n
            for i, z in enumerate(x.personal):
                assert z.fixed == (-1 - F(1, i + 2),)
        else:
            assert len(coding) == 1 and x.plan
        print("distinct rates", n, "lottery", coin, "deterministic labels", len(coding))
    print("shared caps checked", 32, "conflict cases", 6)


if __name__ == "__main__":
    _test()
    _check_intervals()
