"""T97. Joint selection on public histories, with a separate bound for omissions."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import combinations

from decide import Choice, Lottery, Row, _insert, _separate, each
from optimizer import Demand
from physical import Missing, count
from pure import frontier, pure
from runtime import Intent
from search import Interval, Price

from .contract import Denied
from .graph import Graph


def _solve(g, goal, *, calls=None):
    """Exact pure Pareto or T74 master, both on the same verified graph."""
    if calls is not None:
        count(calls)
    levels = tuple(tuple(r.check(g.h) for r in group) for group in goal.levels)
    claims = tuple(r.check(g.h) for r in goal.promises)
    if not goal.randomize and (claims or len(levels) > 1 or len(levels[0]) > 1):
        result = pure(g, levels, promises=claims)
        ticket = Lottery(((F(1), result.point),)) if result.point else None
        return Choice(
            result.status,
            ticket,
            result.fixed,
            result.lower,
            result.upper,
            0,
            result.stats.states,
            0,
        )

    def resolve(rule, seed, remaining):
        x = g.scalar(rule)
        # The response is exact for this graph. Outside it the bounds are separate.
        return Interval(x.point, x.lower, x.lower), len(g.nodes)

    columns = {}
    for point in g.programs.values():
        _insert(columns, point)
    return _separate(levels, claims, goal.randomize, columns, calls, None, resolve)


def _score(plan, goal):
    return tuple(plan.score(group) for group in goal.levels)


def _target(goal, scores):
    return goal.promises + tuple(
        Row(row.price, row.target + value)
        for group, value in zip(goal.levels, scores, strict=True)
        for row in group
    )


def _best(g, goal):
    named = []
    for name, x in g.programs.items():
        if all(r.value(x) >= 0 for r in goal.promises):
            named.append((name, _score(Lottery(((F(1), x),)), goal)))
    return max(named, key=lambda pair: pair[1], default=None)


@dataclass(frozen=True)
class Decision:
    graph: Graph
    status: str
    basis: str
    goal: Intent | None
    plan: Lottery | None
    # Safe remains diagnostic if preferences or a common optimum are missing.
    safe: Lottery | None
    best_named: tuple
    proof: tuple
    lower: F | None = None
    upper: F | None = None
    conflict: object = None
    per_law: tuple = ()  # Original lexicographic goals for common-optimum diagnostics.

    @property
    def scope(self):
        return self.graph.scope

    def execute(self, observe, *, randbelow=None, propose=None, auditable=()):
        from .deploy import dispatch

        return dispatch(self, observe, randbelow=randbelow, propose=propose, auditable=auditable)


def _outer(g, group):
    """Min of upper bounds, still valid if one policy must meet every row."""
    limits = []
    for r in group:
        u = g.scalar(r.price).upper
        if u is None:
            return None
        limits.append(u - r.target)
    return min(limits)


def _single(g, goal, basis, calls):
    reply = _solve(g, goal, calls=calls)
    status = reply.status
    lo = _score(reply.plan, goal)[0] if reply.plan else None
    if g.complete and reply.status == "OPTIMAL":
        hi = lo
    else:
        hi = _outer(g, goal.levels[0])
        if g.complete and not reply.fixed and reply.upper is not None:
            hi = reply.upper if hi is None else min(reply.upper, hi)
        if hi is None:
            status = "HARD_INFEASIBLE"
        elif any(_outer(g, (r,)) < 0 for r in goal.promises):
            status = "PROMISE_CONFLICT"
        elif reply.plan and lo == hi and len(goal.levels) == 1:
            status = "OPTIMAL"
        elif not g.complete:
            status = "FEASIBLE" if reply.plan else "UNRESOLVED"
    if lo is not None:
        assert hi is not None and lo <= hi
    return Decision(
        g, status, basis, goal, reply.plan, reply.plan, (_best(g, goal),), (reply,), lo, hi
    )


def _counterexample(g, goals, subject):
    """T92 simplex test for a graph with one varying quality promise.

    Inspect every edge of model weights. An improving comparator on an edge
    is pure or a mixture of two pure plans with opposite quality slack.
    """
    from hull import _at, _Data, _stationary, _weights, _zeros

    groups = tuple(tuple(goal.levels[k][0] for goal in goals) for k in range(len(goals[0].levels)))
    floors = tuple(goal.promises[0] for goal in goals)
    points = frontier(g, tuple(r for group in groups for r in group) + floors)
    gains = tuple(
        tuple(tuple(r.value(x) - subject.value(r) for r in group) for group in groups)
        for x in points
    )
    slack = tuple(tuple(r.value(x) for r in floors) for x in points)
    data = _Data(points, gains, slack, (), True)

    def improves(t, mix, i, j):
        for k in range(len(groups)):
            delta = sum(w * _at(gains[a][k], i, j, t) for w, a in mix)
            if delta < 0:
                break
            if delta > 0:
                return (
                    k,
                    delta,
                    _weights(g.h, i, j, t),
                    Lottery(tuple((w, points[a]) for w, a in mix)),
                )
        return None

    for i, j in combinations(range(g.h), 2):
        for a, q in enumerate(slack):
            for t in _zeros(q, i, j):
                if _at(q, i, j, t) >= 0 and (hit := improves(t, ((F(1), a),), i, j)):
                    return hit
            if goals[0].randomize:
                for b, r in enumerate(slack):
                    for t in _stationary(data, i, j, a, b):
                        x, y = _at(q, i, j, t), _at(r, i, j, t)
                        if x > 0 > y and (
                            hit := improves(t, ((-y / (x - y), a), (x / (x - y), b)), i, j)
                        ):
                            return hit
    return None


def _common(g, goals, *, hull, calls):
    personal = []
    remaining = calls

    def solve(goal):
        nonlocal remaining
        result = _solve(g, goal, calls=remaining)
        if remaining is not None:
            remaining -= result.calls
        personal.append(result)
        return result

    zero = Row(Price((0,) * g.h))
    named = tuple(_best(g, goal) for goal in goals)

    def done(status, *, goal=None, plan=None, safe=None, conflict=None):
        return Decision(
            g,
            status,
            "A2" if plan else "B1" if conflict else "UNSET",
            goal,
            plan,
            safe,
            named,
            tuple(personal),
            conflict=conflict,
            per_law=goals,
        )

    demands = []
    for goal in goals:
        reply = solve(goal)
        if reply.status != "OPTIMAL":
            if not g.complete or reply.status in ("FEASIBLE", "UNRESOLVED"):
                return done("UNRESOLVED")
            return done(
                "INDIVIDUAL_CONFLICT" if reply.status == "PROMISE_CONFLICT" else reply.status
            )
        demands += _target(goal, reply.fixed)
    coin = goals[0].randomize
    proof = Intent(((zero,),), tuple(dict.fromkeys(demands)), coin)
    reply = solve(proof)
    if reply.plan:
        conflict = None
        if hull and g.h > 1 and goals[0].promises:
            conflict = _counterexample(g, goals, reply.plan)
        if conflict:
            if not g.complete:
                return done("UNRESOLVED", safe=reply.plan)
            return done("NEED_PREFERENCE_OR_SIGNAL", safe=reply.plan, conflict=conflict)
        # A partial graph certifies a global common optimum only if each
        # profile has a matching global upper bound at every needed priority.
        global_match = g.complete or all(
            len(goal.levels) == 1 and _outer(g, goal.levels[0]) == x.fixed[0]
            for x, goal in zip(personal[: g.h], goals, strict=True)
        )
        if not global_match:
            return done("UNRESOLVED", safe=reply.plan)
        return done("COMMON_OPTIMUM", goal=proof, plan=reply.plan, safe=reply.plan)
    safe = solve(Intent(((zero,),), tuple(r for z in goals for r in z.promises), coin))
    if not g.complete or reply.status != "PROMISE_CONFLICT":
        return done("UNRESOLVED", safe=safe.plan)
    if safe.status == "PROMISE_CONFLICT":
        return done("JOINT_CONFLICT")
    if safe.plan:
        return done(
            "NEED_PREFERENCE_OR_SIGNAL",
            safe=safe.plan,
            conflict=tuple(p.fixed for p in personal[: g.h]),
        )
    return done("UNRESOLVED")


def choose(g, demand, *, calls=None):
    """Bind explicit user priorities to a sealed prefix graph."""
    if not g._sealed:
        raise ValueError("call grow even for the program-only graph")
    if type(demand) is Demand:
        if g.model.catalog.source.kind == "envelope" and demand.risk == "common":
            raise Missing("use hull to include the interior of the ambiguity set")
        goals = g.compile_goal(demand)
        if type(goals) is tuple:
            return _common(g, goals, hull=demand.risk == "hull", calls=calls)
        return _single(g, goals, "A1" if demand.risk == "weighted" else "A3", calls)
    if type(demand) is Intent:
        return _single(g, demand, "A3", calls)
    raise Missing("B2 specify the objective, risk convention and permission for lotteries")


def protect_baseline(g, name, goal):
    """Require no expected utility loss in ANY law versus one verified program."""
    if not isinstance(goal, Intent):
        raise TypeError("compile one risk contract first")
    return Intent(goal.levels, goal.promises + each(g, g.programs[name].value), goal.randomize)


def regret(g, *, randomize):
    """Maximize negative worst regret versus informed, hard-feasible utility optima."""
    if not g.complete:
        raise Missing("complete comparator space or certified external targets required")
    values = tuple(g.scalar(r.price).lower for r in each(g))
    if None in values:
        raise Denied("NO_HARD_COMPARATOR")
    return Intent((each(g, values),), (), randomize)


def difference(enabled, disabled):
    """Same scalar, same comparator and constraints. Nestedness is checked explicitly."""
    a, b = enabled.graph, disabled.graph
    if (
        a.board != b.board
        or a.model != b.model
        or enabled.goal is None
        or enabled.goal != disabled.goal
        or a.language.permit is not b.language.permit
        or a.language.ordered_batch != b.language.ordered_batch
        or not a.language.disabled <= b.language.disabled
        or not a.language.disabled_keys <= b.language.disabled_keys
    ):
        raise ValueError("require a common criterion and nested action classes")
    if any(x is None for x in (enabled.lower, disabled.upper, enabled.upper, disabled.lower)):
        return None
    return max(F(0), enabled.lower - disabled.upper), enabled.upper - disabled.lower
