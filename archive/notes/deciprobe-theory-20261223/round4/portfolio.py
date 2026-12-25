"""T86. Fixed baselines, pre-execution mixtures, and feedback-closed action classes."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import product

from decide import Lottery, each, expected
from physical import (
    Bill,
    Budget,
    Device,
    Gate,
    Query,
    Request,
    Space,
    Wave,
    World,
    count,
    exact,
    ordered,
)
from robust import _master
from runtime import Intent, run
from search import Illegal, evaluate


def fixed(p, order, tier, fees, *, upgrade=None, interleave=False, probe=None, group=None):
    """A fixed scan/cascade recipe for singleton execution waves.

    order is a public prefix. fees[t] is the static singleton S0 charge.
    upgrade=(tier, low_cut, high_cut), probe=(key, paid_readout_to_order),
    group=(key, gate) selects one frozen initial group with same-tier fallback.
    """
    cap, q, k = p.q.budget.caps.exec, p.q, p.k
    per_tier = tuple(count(x) for x in fees)
    singles = dict(p.singles)

    def prefix(ids):
        ids = tuple(ids)
        if len(set(ids)) != len(ids) or any(count(i) >= p.n for i in ids):
            raise ValueError("invalid public order")
        return ids

    default = prefix(order)
    if probe and group:
        raise ValueError("choose one fixed opening")
    if upgrade:
        high, lo, hi = upgrade
        if not 0 <= exact(lo) <= exact(hi) <= 1 or count(high) <= tier:
            raise ValueError("invalid confidence band or tier")
    if probe:
        key, table = probe
        if p.spec[key].kind != "S4":
            raise ValueError("this recipe uses an execution probe")
        ranks = {raw: prefix(ids) for raw, ids in table.items()}
    if group:
        key, gate = group
        req = p.spec[key]
        if not req.grouped or req.tier != tier or gate not in req.gates:
            raise ValueError("incompatible group")
    if any(
        p.spec[name].anchor_for
        for (t, i), name in singles.items()
        if t == tier or (upgrade and t == high)
    ):
        raise ValueError("this recipe only initiates execution requests")

    def step(history):
        paid = {a.keys[0]: z.reads[0] for a, z in history}
        left = cap - sum(z.bill.exec for _, z in history)
        order = default
        if probe:
            if key not in paid:
                return Wave((key,))
            order = ranks.get(paid[key], default)
        if group:
            if key not in paid:
                return Wave((key,), (gate,))
            # Never silently waive mandatory work when K is full or funds run out.
            for i in gate.expand(req.kind, req.ids, paid[key]):
                direct = singles.get((tier, i))
                if direct is None:
                    raise Illegal("missing mandatory confirmation")
                if direct not in paid:
                    return Wave((direct,))
            order = tuple(i for i in order if i not in req.ids)
        scans, upgrades = [], []
        for i in order:
            name = singles.get((tier, i))
            if name is None:
                raise Illegal("missing requested direct action")
            if name not in paid:
                scans.append(name)
            elif upgrade and paid[name] and lo <= paid[name][0] <= hi:
                target = singles.get((high, i))
                if target is None:
                    raise Illegal("missing upgrade action")
                if target not in paid:
                    upgrades.append(target)
        if upgrades and (interleave or not scans) and per_tier[high] <= left:
            return Wave((upgrades[0],))
        if scans and per_tier[tier] <= left:
            return Wave((scans[0],))
        top = {}
        for (t, i), name in sorted(singles.items()):
            if paid.get(name):
                top[i] = t, paid[name][0]
        eligible = [
            (score, i) for i, (t, score) in top.items() if t >= q.min_tier and score >= q.min_score
        ]
        return tuple(i for _, i in sorted(eligible, key=lambda z: (-z[0], z[1]))[:k])

    return step


@dataclass(frozen=True)
class Bound:
    status: str
    plan: Lottery | None
    lower: F | None
    upper: F | None


def _rows(p, goal):
    if len(goal.levels) != 1:
        raise ValueError("compare one priority at a time")
    return tuple(r.check(p.h) for r in goal.levels[0]), tuple(r.check(p.h) for r in goal.promises)


def register(p, recipes):
    """Keep physically admissible plans even when individual expected promises fail."""
    points, rejected = {}, {}
    for name, candidate in recipes.items():
        try:
            points[name] = evaluate(p, candidate)
        except Illegal as err:
            rejected[name] = str(err)
    return points, rejected


def portfolio(p, goal, points):
    """Best pre-execution choice among the named entries. Recheck on this same query."""
    obj, must = _rows(p, goal)
    plans = tuple(evaluate(p, x.policy) for x in points.values())
    if not plans:
        return Bound("EMPTY_LIST", None, None, None)

    def feasible(mix):
        return all(mix.value(r) >= 0 for r in must)

    def answer(mix):
        value = mix.score(obj)
        return Bound("OPTIMAL", mix, value, value)

    conflict = Bound("LIST_CONFLICT", None, None, None)
    if not goal.randomize:
        singles = (Lottery(((F(1), x),)) for x in plans)
        best = max(filter(feasible, singles), key=lambda mix: mix.score(obj), default=None)
        return answer(best) if best else conflict

    def game(vectors):
        cols = dict(zip(vectors, plans, strict=True))
        _, parts, _ = _master((F(0),) * len(next(iter(cols))), cols)
        return Lottery(parts)

    if must and not feasible(game(tuple(r.value(x) for r in must) for x in plans)):
        return conflict
    penalty = 1
    while True:
        opt = game(
            tuple(r.value(x) + penalty * v for r in obj for v in (0, *(c.value(x) for c in must)))
            for x in plans
        )
        if feasible(opt):
            return answer(opt)
        penalty *= 2


def mechanism(p, goal, *, forbid=(), baselines=(), calls=None, expansions=None):
    """Solve all feedback policies on a subset of the exact original waves."""
    if type(p) is not Space:
        raise TypeError("custom spaces need their own restriction proof")
    _rows(p, goal)
    blocked = frozenset(ordered(forbid))
    if not blocked <= p.spec.keys():
        raise ValueError("unknown exclusion")

    def shape(batch):
        return all(a.key not in blocked for a in batch) and p.device.shape(batch)

    smaller = Space(p.q, replace(p.device, shape=shape), p.spec.values(), p.worlds)
    x = goal.plan(smaller, baselines=baselines, calls=calls, expansions=expansions)
    if x.plan:
        for _, part in x.plan.parts:
            chk = evaluate(p, part.policy)
            if any(
                getattr(chk, k) != getattr(part, k) for k in ("value", "cost", "covered", "uses")
            ):
                raise AssertionError("changed physical problem")
    if x.fixed:
        return Bound(x.status, x.plan, x.fixed[0], x.fixed[0])
    return Bound(x.status, x.plan, x.lower, x.upper)


def increment(full, small):
    """Requires nested classes, identical scalar target and promises."""
    conflicts = {"HARD_INFEASIBLE", "PROMISE_CONFLICT", "LIST_CONFLICT", "EMPTY_LIST"}
    if full.status in conflicts:
        return "CONFLICT", None, None
    if small.status in conflicts:
        return ("REQUIRED" if full.plan else "OPEN"), None, None
    lo = F(0)
    if full.lower is not None and small.upper is not None:
        lo = max(lo, full.lower - small.upper)
    if small.plan is None:
        return ("EXCLUDED" if lo > 0 else "OPEN"), None, None
    hi = None if small.lower is None or full.upper is None else full.upper - small.lower
    if hi is not None and hi < lo:
        raise ValueError("incompatible bounds")
    return ("STRICT" if lo > 0 else "TIE" if hi == 0 else "OPEN"), lo, hi


def _twins(budget=3):
    specs = [Request(f"{i}/{t}", "S0", (i,), tier=t) for i, t in product((0, 1), repeat=2)]
    specs += [Request("P", "S4", (0, 1)), Request("G", "S1", (0, 1)), Request("W", "S2", (0, 1), 1)]
    worlds = []
    for i in (0, 1):
        y = (1 - i, i)
        raw = {f"{j}/{t}": (y[j] if t else F(1, 2),) for j, t in product((0, 1), repeat=2)}
        raw.update(P=(i,), G=(1,), W=(0, *y, 0))
        worlds.append(World(y, y, raw))

    def price(batch, raw, mode):
        return Bill(exec=1 + int(batch[0].kind == "S0" and batch[0].tier == 1))

    q = Query(Budget(Bill(exec=budget)), k=1, min_score=1, fn=0)
    return Space(q, Device(1, price=price, complete=True), specs, worlds)


def _menu(p):
    def recipe(t, order=(0, 1), **opts):
        return fixed(p, order, t, (1, 2), **opts)

    band = (1, F(1, 3), F(2, 3))
    lex = tuple(sorted(range(2), key=(1, 0).__getitem__))
    return {
        "low": recipe(0),
        "high": recipe(1),
        "lex": recipe(1, lex),
        "serial": recipe(0, upgrade=band),
        "interleaved": recipe(0, upgrade=band, interleave=True),
        "freeze": recipe(1, probe=("P", {(0,): (0, 1), (1,): (1, 0)})),
        "S1": recipe(0, group=("G", Gate())),
        "S2": recipe(1, group=("W", Gate())),
    }


def _test():
    p = _twins()
    points, rejected = register(p, _menu(p))
    assert not rejected
    goal = Intent((each(p),), (), True)
    for name, x in points.items():
        print(name, *x.value, "exec", *x.cost)
        for i in range(2):
            receipt = run(
                p,
                goal,
                Lottery(((F(1), x),)),
                observe=lambda a, i=i: p.predict(a.keys, i),
                randbelow=None,
            )
            assert receipt.status == "FROZEN" and receipt.spent.exec == x.cost[i]
    assert points["serial"].value == (0, 0) and points["interleaved"].value == (1, 0)
    assert points["S2"].value == points["freeze"].value == (1, 1)
    small = {k: points[k] for k in ("low", "high", "lex", "serial", "interleaved", "S1")}
    pure = portfolio(p, replace(goal, randomize=False), small)
    mixed = portfolio(p, goal, small)
    assert pure.lower == 0 and mixed.lower == F(1, 2)
    assert portfolio(p, goal, points).lower == 1
    base = mechanism(p, goal, forbid=("W", "P"), baselines=[x.policy for x in small.values()])
    full = mechanism(p, goal)
    assert mixed.lower == base.lower and full.lower == 1
    assert all(increment(full, mechanism(p, goal, forbid=(k,)))[0] == "TIE" for k in ("W", "P"))
    assert increment(full, base) == ("STRICT", F(1, 2), F(1, 2))
    incumbent = mechanism(p, goal, baselines=[x.policy for x in small.values()], calls=0)
    assert incumbent.lower == mixed.lower and increment(incumbent, base)[0] == "OPEN"
    biased = Intent(((each(p)[0],),), (each(p, (0, F(3, 4)))[1],), True)
    assert portfolio(p, biased, small).lower == F(1, 4)
    print("substitutes pure, mixture, class, full", pure.lower, mixed.lower, base.lower, full.lower)
    protected = replace(goal, promises=each(p, (F(3, 4),) * 2))
    assert portfolio(p, protected, small).status == "LIST_CONFLICT"
    assert portfolio(p, protected, points).lower == 1
    assert (
        increment(mechanism(p, protected), mechanism(p, protected, forbid=("W", "P")))[0]
        == "REQUIRED"
    )
    # A paid signal with no budget left for confirmation cannot earn a slot.
    tight = _twins(2)
    tight_goal = Intent((each(tight),), (), True)
    entries, bad = register(tight, _menu(tight))
    assert set(bad) == {"S1", "S2"} and entries["freeze"].value == (0, 0)
    assert (
        increment(mechanism(tight, tight_goal), mechanism(tight, tight_goal, forbid=("W", "P")))[0]
        == "TIE"
    )
    print("floor 3/4 requires W or P, budget 2 rejects", *sorted(bad))


def _xor():
    specs = [Request(str(i), "S0", (i,)) for i in range(2)]
    specs += [Request(k, "S4", (0, 1)) for k in ("a", "b")]
    worlds = []
    for a, b in product((0, 1), repeat=2):
        y = (1 - (a ^ b), a ^ b)
        worlds.append(World((F(1, 4),), y, {"0": (y[0],), "1": (y[1],), "a": (a,), "b": (b,)}))

    def price(batch, raw, mode):
        return Bill(exec=3 if batch[0].kind == "S0" else 1)

    p = Space(
        Query(Budget(Bill(exec=5)), k=1, min_score=1, fn=0),
        Device(0, price=price, complete=True),
        specs,
        worlds,
    )
    goal = Intent(((expected(p, (1,)),),), (), False)

    def preset(i):
        def play(history):
            if len(history) < 3:
                return Wave((("a", "b", str(i))[len(history)],))
            return (i,) if history[-1][1].reads[0][0] else ()

        return play

    frozen, bad = register(p, {i: preset(i) for i in (0, 1)})
    assert not bad and portfolio(p, replace(goal, randomize=True), frozen).lower == F(1, 2)
    vals = [mechanism(p, goal, forbid=keys).lower for keys in (("a", "b"), ("a",), ("b",), ())]
    assert vals == [F(1, 2)] * 3 + [1]
    print("complements", *vals)


def _check():
    from enumerate_exact import all_points
    from search_check import tiny

    checked = 0
    for i in range(30):
        p = tiny(i)
        pts = dict(enumerate(all_points(p)))
        if not pts:
            continue
        floor = expected(p, (F(1, 2), F(1, 2)), floor=F(i % 4 - 1, 4))
        for coin in (False, True):
            goal = Intent((each(p),), (floor,), coin)
            a, b = portfolio(p, goal, pts), mechanism(p, goal)
            assert (a.lower, a.upper) == (b.lower, b.upper)
            assert (a.status == "LIST_CONFLICT") == (b.status == "PROMISE_CONFLICT")
            checked += 1
    print("complete-list comparisons", checked)


if __name__ == "__main__":
    _test()
    _xor()
    _check()
