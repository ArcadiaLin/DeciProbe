"""Finite, exact controller for paid DM observations. Standard library only."""

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import pairwise


class Infeasible(Exception):
    """No legal completion in the specified action set."""


class Missing(Exception):
    """A physical guarantee or statistical input is absent."""


def exact(x):
    if not isinstance(x, (int, F)):
        raise TypeError("supply integer units or Fraction")
    return F(x)


@dataclass(frozen=True)
class Seen:
    # All fields, including actual charges and qualification, must be visible.
    signal: str
    bill: tuple[int, ...]
    admit: tuple[int, ...] = ()
    cover: tuple[int, ...] = ()
    facts: tuple[str, ...] = ()
    owe: tuple[str, ...] = ()


@dataclass(frozen=True)
class Wave:
    key: str
    needs: tuple[str, ...] = ()
    bans: tuple[str, ...] = ()


@dataclass(frozen=True)
class Atom:
    # Conditional masses by model. An all-zero atom is a hard-only scenario.
    mass: tuple[F, ...]
    truth: tuple[int, ...]
    outcomes: dict[str, Seen]


@dataclass(frozen=True)
class Query:
    k: int
    caps: tuple[int, ...]
    tp: F = F(1)
    fp: F = F(1)
    fn: F = F(0)
    required: tuple[int, ...] = ()
    cost_axis: int = 0


@dataclass(frozen=True, eq=False)
class Plan:
    # A leaf contains a tuple of candidate IDs. Dispatch uses paid outcomes only.
    move: str | tuple[int, ...]
    children: dict[Seen, "Plan"]


@dataclass(frozen=True)
class Result:
    value: tuple[F, ...]
    cost: tuple[F, ...]
    policy: Plan

    def point(self, prior=None):
        if prior is None:
            if len(self.value) != 2:
                raise ValueError("expected two models")
            return self.value
        return dot(prior, self.value), -dot(prior, self.cost)


def dot(a, b):
    return sum((x * y for x, y in zip(a, b, strict=True)), F(0))


@dataclass(frozen=True)
class State:
    ids: tuple[int, ...]
    left: tuple[int, ...]
    used: frozenset[str] = frozenset()
    facts: frozenset[str] = frozenset()
    owed: frozenset[str] = frozenset()
    eligible: frozenset[int] = frozenset()
    covered: frozenset[int] = frozenset()


Baseline = Callable[[tuple[tuple[str, Seen], ...]], str | tuple[int, ...]]


class Controller:
    def __init__(self, q: Query, waves, atoms, *, complete_support: bool):
        if not complete_support:
            raise Missing("no certified hard outcome support")
        self.q, self.waves, self.atoms = q, tuple(waves), tuple(atoms)
        if not self.atoms or not self.atoms[0].mass:
            raise Missing("supply compatible model(s)")
        self.h = len(self.atoms[0].mass)
        self.n = len(self.atoms[0].truth)
        if (
            type(q.cost_axis) is not int
            or not 0 <= q.cost_axis < len(q.caps)
            or type(q.k) is not int
            or q.k < 0
            or any(type(c) is not int or c < 0 for c in q.caps)
            or exact(q.tp) <= 0
            or min(exact(q.fp), exact(q.fn)) < 0
        ):
            raise ValueError("bad contract")
        keys = {a.key for a in self.waves}
        if len(keys) != len(self.waves) or any(not isinstance(k, str) for k in keys):
            raise ValueError("wave keys must be unique strings")
        if not self.valid_ids(q.required):
            raise ValueError("unknown required candidate")
        for w in self.atoms:
            if (
                len(w.mass) != self.h
                or min(map(exact, w.mass)) < 0
                or len(w.truth) != self.n
                or any(type(y) not in (int, bool) or y not in (0, 1) for y in w.truth)
            ):
                raise ValueError("bad model")
            if not keys <= w.outcomes.keys():
                raise Missing("incomplete wave support")
            for k in keys:
                z = w.outcomes[k]
                if len(z.bill) != len(q.caps) or any(type(c) is not int or c < 0 for c in z.bill):
                    raise ValueError("bad physical charges")
                if not self.valid_ids(z.admit + z.cover):
                    raise ValueError("unknown candidate")
        if any(sum(w.mass[h] for w in self.atoms) != 1 for h in range(self.h)):
            raise ValueError("each model needs total mass one")
        self.start = State(tuple(range(len(self.atoms))), q.caps)

    def valid_ids(self, ids):
        return all(type(i) is int and 0 <= i < self.n for i in ids)

    def prior(self, weights):
        mu = tuple(map(exact, weights))
        if len(mu) != self.h or min(mu) < 0 or sum(mu) != 1:
            raise ValueError("a prior must be a distribution")
        return mu

    def branches(self, s, a):
        if a.key in s.used or not s.facts.issuperset(a.needs) or not s.facts.isdisjoint(a.bans):
            return {}
        cells = {}
        for j in s.ids:
            z = self.atoms[j].outcomes[a.key]
            if any(c > b for c, b in zip(z.bill, s.left)):
                return {}
            cells.setdefault(z, []).append(j)
        children = {}
        for z, ids in cells.items():
            facts = s.facts.union(z.facts)
            children[z] = State(
                tuple(ids),
                tuple(b - c for b, c in zip(s.left, z.bill)),
                s.used | {a.key},
                facts,
                s.owed.union(z.owe) - facts,
                s.eligible.union(z.admit),
                s.covered.union(z.cover),
            )
        return children

    def solve(
        self, weights, *, price=0, secondary=None, first=None, baseline: Baseline | None = None
    ):
        """Maximize weighted E[U - price*C]. Optional lexicographic tie break."""
        mu = self.prior(weights)
        price = exact(price)
        if (
            price < 0
            or secondary not in (None, "cost", "utility")
            and not (isinstance(secondary, int) and 0 <= secondary < self.h)
        ):
            raise ValueError("bad objective")
        if first is not None and baseline is not None:
            raise ValueError("choose only one restriction")
        q = self.q

        def score(r):
            u, c = r.point(mu)
            tie = (
                c
                if secondary == "cost"
                else u
                if secondary == "utility"
                else r.value[secondary]
                if secondary is not None
                else 0
            )
            return u + price * c, tie

        def visit(s, path=()):
            obs = [self.atoms[j] for j in s.ids]
            forced = (
                baseline(path) if baseline is not None else (first if s == self.start else None)
            )
            if baseline is not None and not isinstance(forced, (str, tuple)):
                raise ValueError("baseline did not supply a move")
            best = None
            if not s.owed and s.covered.issuperset(q.required) and not isinstance(forced, str):
                if forced is None:
                    rank = []
                    for i in sorted(s.eligible):
                        g = tuple(
                            sum(
                                (w.mass[h] * ((q.tp + q.fn) if w.truth[i] else -q.fp) for w in obs),
                                F(0),
                            )
                            for h in range(self.h)
                        )
                        key = dot(mu, g), g[secondary] if isinstance(secondary, int) else 0
                        if key > (0, 0):
                            rank.append((key, i))
                    answer = tuple(i for _, i in sorted(rank, reverse=True)[: q.k])
                else:
                    answer = forced
                if (
                    self.valid_ids(answer)
                    and len(set(answer)) == len(answer) <= q.k
                    and s.eligible.issuperset(answer)
                ):
                    v = [F(0)] * self.h
                    cost = [F(0)] * self.h
                    spent = q.caps[q.cost_axis] - s.left[q.cost_axis]
                    for w in obs:
                        hits = sum(w.truth[i] for i in answer)
                        shortfall = min(q.k, sum(w.truth)) - hits
                        utility = q.tp * hits - q.fp * (len(answer) - hits) - q.fn * shortfall
                        for h, m in enumerate(w.mass):
                            v[h] += m * utility
                            cost[h] += m * spent
                    best = Result(tuple(v), tuple(cost), Plan(answer, {}))
            for a in self.waves:
                if forced is not None and a.key != forced:
                    continue
                cells = self.branches(s, a)
                if not cells:
                    continue
                children = {}
                for z, t in cells.items():
                    r = visit(t, path + ((a.key, z),)) if baseline is not None else memo(t)
                    if r is None:
                        break
                    children[z] = r
                else:
                    value, cost = (
                        tuple(
                            sum(getattr(r, field)[h] for r in children.values())
                            for h in range(self.h)
                        )
                        for field in ("value", "cost")
                    )
                    result = Result(
                        value, cost, Plan(a.key, {z: r.policy for z, r in children.items()})
                    )
                    if best is None or score(result) > score(best):
                        best = result
            return best

        memo = cache(visit)
        r = memo(self.start)
        memo.cache_clear()
        if r is None:
            raise Infeasible("no complete policy under these restrictions")
        return r

    def diagnose(self):
        """No choice of prior is required for the simultaneous optimality test."""
        ideal = tuple(
            self.solve(tuple(int(i == j) for i in range(self.h))).value[j] for j in range(self.h)
        )
        witness = self.solve((F(1, self.h),) * self.h)
        return ideal, witness if witness.value == ideal else None


def replay(plan, observe):
    """Online executor. No model identity, candidate truth or latent index."""
    while isinstance(plan.move, str):
        z = observe(plan.move)
        if z not in plan.children:
            raise Missing("unexpected observation, suspend the certificate")
        plan = plan.children[z]
    return plan.move


@dataclass(frozen=True)
class Lottery:
    # Draw once at query start, then preserve the chosen continuation.
    parts: tuple[tuple[F, Result], ...]

    def execute(self, randbelow, observe):
        """Draw once with a caller-supplied unbiased randbelow and run the plan."""
        from math import lcm

        den = lcm(*(t.denominator for t, _ in self.parts))
        i = randbelow(den) if den > 1 else 0
        if type(i) is not int or not 0 <= i < den:
            raise ValueError("invalid ticket")
        for t, r in self.parts:
            i -= int(t * den)
            if i < 0:
                return replay(r.policy, observe)
        raise ValueError("invalid lottery")

    def values(self):
        return tuple(
            sum(t * r.value[j] for t, r in self.parts) for j in range(len(self.parts[0][1].value))
        )

    def point(self, prior=None):
        if prior is None:
            return self.values()
        return tuple(sum(t * r.point(prior)[j] for t, r in self.parts) for j in range(2))


def frontier(ctrl, prior=None):
    """Supported upper hull. Coordinates (U1,U2) or (mean utility,-mean charge)."""
    if prior is None:
        if ctrl.h != 2:
            raise ValueError("expected two models")

        def support(a, b):
            return ctrl.solve((a / (a + b), b / (a + b)), secondary=0 if b else 1)
    else:
        from math import lcm

        prior = ctrl.prior(prior)
        # Positive expected cost gaps are >= 1/den as costs are integral.
        den = lcm(*(dot(prior, w.mass).denominator for w in ctrl.atoms))
        q = ctrl.q
        big = 1 + ctrl.n * (q.tp + q.fp + q.fn) * den

        def support(a, b):
            return ctrl.solve(prior, price=b / a if a else big, secondary="cost")

    lo, hi = support(F(0), F(1)), support(F(1), F(0))
    points = {p.point(prior): p for p in (lo, hi)}
    stack = [(lo.point(prior), hi.point(prior))]
    while stack:
        l, r = stack.pop()
        if l == r:
            continue
        a, b = l[1] - r[1], r[0] - l[0]
        assert min(a, b) > 0
        p = support(a, b)
        z = p.point(prior)
        if dot((a, b), z) > dot((a, b), l):
            assert l[0] < z[0] < r[0]
            points[z] = p
            stack.extend(((l, z), (z, r)))
    return [points[z] for z in sorted(points)]


def minimax(ctrl, target=None):
    """Minimize worst shortfall to two supplied benchmarks or individual optima."""
    hull = frontier(ctrl)
    if target is None:
        target = hull[-1].value[0], hull[0].value[1]
    a, b = map(exact, target)
    options = [Lottery(((F(1), p),)) for p in hull]
    for l, r in pairwise(hull):

        def diff(p):
            return a - p.value[0] - b + p.value[1]

        if diff(l) > 0 > diff(r):
            t = -diff(r) / (diff(l) - diff(r))
            options.append(Lottery(((t, l), (1 - t, r))))

    def worst(x):
        u, v = x.point()
        return max(a - u, b - v)

    return min(options, key=worst)


def cheapest(ctrl, prior, floor):
    """Minimize one declared expected charge at a specified mean utility floor."""
    prior = ctrl.prior(prior)
    floor = exact(floor)
    hull = frontier(ctrl, prior)
    x = hull[0].point(prior)[0]
    if floor <= x:
        return Lottery(((F(1), hull[0]),))
    for l, r in pairwise(hull):
        y = r.point(prior)[0]
        if floor <= y:
            t = (y - floor) / (y - x)
            return Lottery(tuple((w, p) for w, p in [(t, l), (1 - t, r)] if w))
        x = y
    raise Infeasible("expected utility floor is unreachable")


def menu(ctrl):
    """Minimal interval menu for two models. Point ties go to either neighbor."""
    hull = frontier(ctrl)
    left = F(0)
    for l, r in pairwise(hull):
        dx = r.value[0] - l.value[0]
        dy = l.value[1] - r.value[1]
        right = dy / (dy + dx)
        if left < right:
            yield left, right, l
        left = right
    yield left, F(1), hull[-1]


@dataclass(frozen=True)
class Decision:
    status: str
    plan: Lottery | None
    shortfall: F | None = None


def choose(ctrl, *, prior=None, floor=None, protect=(), regret=False):
    """Require explicit preferences when no simultaneous optimum exists.

    'protect' accepts deterministic policy callbacks. Never silently relax their
    targets. Two-model minimax and expected floors permit root randomization.
    """
    if sum((prior is not None, bool(protect), regret)) > 1 or (prior is None and floor is not None):
        raise ValueError("unsupported combination of query objectives")
    if prior is not None:
        if floor is not None:
            return Decision("MIN_COST", cheapest(ctrl, prior, floor))
        return Decision("EXPECTED", Lottery(((F(1), ctrl.solve(prior)),)))
    if protect or regret:
        if ctrl.h != 2:
            raise ValueError("this implementation supports two-model protection")
        if protect:
            base = [ctrl.solve((F(1, 2), F(1, 2)), baseline=policy).value for policy in protect]
            target = tuple(max(v[j] for v in base) for j in range(2))
        else:
            target, _ = ctrl.diagnose()
        lot = minimax(ctrl, target)
        loss = max(t - v for t, v in zip(target, lot.point()))
        if protect and loss > 0:
            return Decision("PROTECTION_CONFLICT", None, loss)
        return Decision("PROTECTED" if protect else "MINIMAX", lot, loss)
    _, common = ctrl.diagnose()
    if common is None:
        return Decision("NEED_OBJECTIVE_OR_INFORMATION", None)
    return Decision("COMMON", Lottery(((F(1), common),)))
