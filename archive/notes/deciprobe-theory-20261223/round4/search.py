"""T73. Anytime weighted optimization with a physical and information upper bound."""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from math import floor

from physical import LEVELS, Feedback, Missing, Wave, dot, exact


class Illegal(Exception):
    """The proposed plan violates the physical contract."""


@dataclass(frozen=True)
class Price:
    # Utility, savings, coverage weights are nonnegative. Event weights may have either sign.
    gain: tuple
    spend: tuple = ()
    coverage: tuple = ()  # optional reward for logical coverage
    uses: tuple = ()  # signed, stacked vector for monitored first and deferred use

    def __post_init__(self):
        gains = tuple(map(exact, self.gain))
        if not gains:
            raise ValueError("at least one model")
        for key, raw in (("gain", gains), ("spend", self.spend), ("coverage", self.coverage)):
            values = (F(0),) * len(gains) if raw == () else tuple(map(exact, raw))
            if len(values) != len(gains) or min(values) < 0:
                raise ValueError("expected one nonnegative exact weight per model")
            object.__setattr__(self, key, values)
        uses = (F(0),) * (2 * len(gains)) if self.uses == () else tuple(map(exact, self.uses))
        if len(uses) != 2 * len(gains):
            raise ValueError("one weight for each model and first/deferred use")
        object.__setattr__(self, "uses", uses)

    def checked(self, h):
        if len(self.gain) != h:
            raise ValueError("wrong number of models")
        return self

    def score(self, p):
        return (
            dot(self.gain, p.value)
            - dot(self.spend, p.cost)
            + dot(self.coverage, p.covered)
            + dot(self.uses, p.uses)
        )

    def vectors(self, worlds):
        return tuple(
            (
                dot(w.mass, self.gain),
                dot(w.mass, self.spend),
                dot(w.mass, self.coverage),
                dot(w.mass, self.uses[: len(self.gain)]),
                dot(w.mass, self.uses[len(self.gain) :]),
            )
            for w in worlds
        )


@dataclass(frozen=True, eq=False)
class Policy:
    move: Wave | tuple[int, ...]
    children: dict[Feedback, "Policy"]

    def run(self, observe):
        plan = self
        while isinstance(plan.move, Wave):
            z = observe(plan.move)
            if z not in plan.children:
                raise Missing("feedback out of support, certificate suspended")
            plan = plan.children[z]
        return plan.move


@dataclass(frozen=True, eq=False)
class Point:
    value: tuple
    cost: tuple
    covered: tuple
    policy: Policy
    uses: tuple


def combine(a, children):
    def row(name):
        return tuple(
            sum(vs, F(0)) for vs in zip(*(getattr(p, name) for p in children.values()), strict=True)
        )

    return Point(
        row("value"),
        row("cost"),
        row("covered"),
        Policy(a, {z: p.policy for z, p in children.items()}),
        row("uses"),
    )


def gains(p, ids, weights, eligible, slots):
    q = p.q

    def gain(i):
        return sum(weights[j][0] * (q.tp + q.fn if p.worlds[j].truth[i] else -q.fp) for j in ids)

    candidates = sorted(((gain(i), i) for i in eligible), key=lambda t: (-t[0], t[1]))
    return tuple((x, i) for x, i in candidates[:slots] if x > 0)


def terminal(p, s, answer):
    (logical, _, _), allowed = p.evidence(s.log)
    if (
        not p.stop(s)
        or not isinstance(answer, tuple)
        or len(set(answer)) != len(answer)
        or len(answer) > p.k
        or any(type(i) is not int for i in answer)
        or not allowed.issuperset(answer)
    ):
        raise Illegal("illegal stopping decision")
    spent = p.q.budget.cost(s.log.spent)
    worlds = [p.worlds[j] for j in s.possible]
    mass = [sum(w.mass[h] for w in worlds) for h in range(p.h)]
    u = [p.q.utility(w.truth, answer) for w in worlds]
    return Point(
        tuple(sum(w.mass[h] * v for w, v in zip(worlds, u, strict=True)) for h in range(p.h)),
        tuple(m * spent for m in mass),
        tuple(m * len(logical) for m in mass),
        Policy(answer, {}),
        tuple(m * int(s.log.activation == k) for k in (1, 2) for m in mass),
    )


def _drive(visit, root):
    """Depth-first evaluation of an acyclic generator recurrence without Python recursion."""
    done = {}
    stack = [(root, visit(root))]
    value = None
    while stack:
        key, task = stack[-1]
        try:
            child = task.send(value)
        except StopIteration as stop:
            stack.pop()
            value = done[key] = stop.value
        else:
            if child in done:
                value = done[child]
            else:
                stack.append((child, visit(child)))
                value = None
    return value


def evaluate(p, baseline, start=None):
    """Validate either a compiled policy or a public-history callback on all branches."""

    def visit(key):
        s, history, plan = key
        a = plan.move if plan is not None else baseline(history)
        if not isinstance(a, Wave):
            return terminal(p, s, a)
        if a not in p.waves(s) or not (cells := p.children(s, a)):
            raise Illegal("illegal or unaffordable wave")
        if plan is not None and cells.keys() != plan.children.keys():
            raise Illegal("policy and physical support disagree")
        pieces = {}
        for z, t in cells.items():
            task = (t, history + ((a, z),), None) if plan is None else (t, (), plan.children[z])
            pieces[z] = yield task
        return combine(a, pieces)

    return _drive(visit, (start or p.start, (), baseline if isinstance(baseline, Policy) else None))


def capacity(items, budget):
    """(cost, yield) pairs. Optimistic divisible upper capacity under one account row."""
    value = F(0)
    for cost, amount in sorted(items, key=lambda item: F(item[0], item[1])):
        if cost > budget:
            value += F(budget * amount, cost)
            break
        value += amount
        budget -= cost
    return floor(value)


def minimum(items, need):
    """Divisible lower cost for an integer target, rounded up to ledger units."""
    spent = 0
    for cost, amount in sorted(items, key=lambda item: F(item[0], item[1])):
        if need <= amount:
            return spent + (need * cost + amount - 1) // amount
        spent += cost
        need -= amount
    raise AssertionError("check capacity first")


def relaxation(p, s, weights):
    """None certifies impossibility. Otherwise return an upper bound on weighted contribution."""
    budget = p.q.budget
    levels, allowed = p.evidence(s.log)
    paid = dict(s.log.paid)
    pending = tuple(keys for keys in p.batches if paid.keys().isdisjoint(keys))
    spent = budget.cost(s.log.spent)
    committed = s.log.spent._replace(audit=budget.hold)
    rows = tuple((names, cap - budget.charge(committed, names)) for names, cap in budget.rows())
    # Targets concern future increments. Increments can overcount, never undercount.
    requirements = []
    for clause in p.needs:
        idx = LEVELS.index(clause.kind)
        need = clause.need - len(levels[idx].intersection(clause.scope))
        if need > 0:
            requirements.append((idx, set(clause.scope) - levels[idx], need))
    if s.log.owed:
        requirements.append((3, s.log.owed, len(s.log.owed)))
    total = F(0)
    cells = {}
    for j in s.possible:
        signature = []
        choices = []
        for keys in pending:
            z = p.predict(keys, j)
            if not budget.fits(s.log.spent.add(z.bill)):
                signature.append(None)
                continue
            signature.append(z)
            logical, direct, ref, slots, admit = set(), set(), set(), set(), set()
            for k, v in zip(keys, z.reads, strict=True):
                a = p.spec[k]
                logical.update(p.extra_logical(a, v))
                if not v:
                    continue
                if a.grouped:
                    for g in a.gates:
                        logical.update(set(a.ids) - set(g.expand(a.kind, a.ids, v)))
                if a.kind == "S0":
                    i = a.ids[0]
                    slots.add((a.tier, i))
                    logical.add(i)
                    direct.add(i)
                    if a.tier == p.device.ref:
                        ref.add(i)
                    if a.tier >= p.q.min_tier and v[0] >= p.q.min_score:
                        admit.add(i)
            choices.append((z.bill, (logical, direct, ref, slots, admit)))

        def limits(idx, relevant, need=0, choices=choices):
            supplies = [(b, sets[idx].intersection(relevant)) for b, sets in choices if sets[idx]]
            supplies = [(b, ids) for b, ids in supplies if ids]
            distinct = set().union(*(ids for b, ids in supplies))
            top = len(distinct)
            if top < need or not top:
                return distinct, top, 0
            for names, balance in rows:
                items = [(budget.charge(b, names), len(ids)) for b, ids in supplies]
                if any(x for x, _ in items):
                    top = min(top, capacity(items, balance))
                    if top < need:
                        return distinct, top, 0
            low = 0
            if need:
                low = minimum([(budget.cost(b), len(ids)) for b, ids in supplies], need)
            return distinct, top, low

        min_extra = 0
        for idx, scope, need in requirements:
            _, top, low = limits(idx, scope, need)
            if top < need:
                return None
            min_extra = max(min_extra, low)
        gain_weight, cost_weight, cover_weight, now, later = weights[j]
        if s.log.activation:
            total += now if s.log.activation == 1 else later
        elif p.q.monitor:
            total += max(0, now if not paid else 0, later)
        if cover_weight:
            _, extra, _ = limits(0, set(range(p.n)) - levels[0])
            total += cover_weight * (len(levels[0]) + extra)
        total -= cost_weight * (spent + min_extra)
        total -= gain_weight * p.q.fn * min(p.k, sum(p.worlds[j].truth))
        new, more, _ = limits(4, set(range(p.n)) - allowed)
        cells.setdefault(tuple(signature), []).append((j, allowed | new, len(allowed) + more))
    for cell in cells.values():
        ids, sets, caps = zip(*cell, strict=True)
        candidates = set.intersection(*sets)
        total += sum(x for x, _ in gains(p, ids, weights, candidates, min(p.k, min(caps))))
    return total


@dataclass(frozen=True)
class Interval:
    point: Point | None  # feasible policy witness
    lower: F | None  # None denotes minus infinity
    upper: F | None

    @property
    def status(self):
        if self.upper is None:
            return "INFEASIBLE"
        if self.point is None:
            return "UNRESOLVED"
        return "OPTIMAL" if self.upper == self.lower else "FEASIBLE"

    @property
    def gap(self):
        return None if self.lower is None else self.upper - self.lower


@dataclass
class Stats:
    expanded: int = 0
    bounded: int = 0
    refused: int = 0
    trimmed: int = 0


def search(
    p, price, *, limit=None, baseline=None, first=None, start=None, stats=None, restrict=None
):
    """Maximize a nonnegative combination of utility, savings and coverage.

    The limit counts expanded nonterminal states, not elapsed time. restrict
    defines a smaller action language using public Evidence and a proposed Wave.
    """
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("nonnegative integer expansion limit required")
    start = start or p.start
    rule = price.checked(p.h)
    weights = rule.vectors(p.worlds)
    ops = Stats() if stats is None else stats
    start_count = ops.expanded
    seed = evaluate(p, baseline, start) if baseline is not None else None
    if seed and first is not None and seed.policy.move != first:
        raise ValueError("baseline conflicts with forced root")
    if seed and restrict is not None:
        raise ValueError("baseline must be validated in the restricted language separately")

    @cache
    def estimate(s):
        ops.bounded += 1
        return relaxation(p, s, weights)

    def visit(s):
        forced = first if s == start else None
        point = seed if s == start else None
        lo = rule.score(point) if point is not None else None
        if p.stop(s) and not isinstance(forced, Wave):
            if forced is None:
                allowed = p.evidence(s.log)[1]
                answer = tuple(i for _, i in gains(p, s.possible, weights, allowed, p.k))
            else:
                answer = forced
            stop = terminal(p, s, answer)
            if lo is None or rule.score(stop) > lo:
                point, lo = stop, rule.score(stop)
        if forced is not None and not isinstance(forced, Wave):
            return Interval(point, lo, lo)
        ceiling = estimate(s)
        if lo is not None and (ceiling is None or lo > ceiling):
            raise AssertionError("feasible policy exceeded bound")
        if (
            ceiling is None
            or ceiling == lo
            or (limit is not None and ops.expanded - start_count >= limit)
        ):
            return Interval(point, lo, ceiling)
        ops.expanded += 1
        options = []
        for a in p.waves(s, reduce_gates=forced is None and restrict is None):
            if (
                forced is not None
                and a != forced
                or restrict is not None
                and not restrict(s.log, a)
            ):
                continue
            children = p.children(s, a)
            if not children:
                ops.refused += 1
                continue
            upper = F(0)
            for child in children.values():
                ub = estimate(child)
                if ub is None:
                    ops.refused += 1
                    break
                upper += ub
            else:
                options.append((upper, a, children))
        hi = lo
        for ub, a, children in sorted(options, key=lambda v: -v[0]):
            if lo is not None and ub <= lo:
                ops.trimmed += 1
                continue
            pieces = {}
            total = F(0)
            for z, t in children.items():
                sub = yield t
                if sub.upper is None:
                    ops.refused += 1
                    break
                total += sub.upper
                if sub.point is not None:
                    pieces[z] = sub.point
            else:
                if hi is None or total > hi:
                    hi = total
                if len(pieces) == len(children):
                    cand = combine(a, pieces)
                    if lo is None or rule.score(cand) > lo:
                        point, lo = cand, rule.score(cand)
        hi = min(hi, ceiling) if hi is not None else None
        if lo is not None and (hi is None or hi < lo):
            raise AssertionError("invalid interval")
        return Interval(point, lo, hi)

    result = _drive(visit, start)
    estimate.cache_clear()
    return result
