"""T74. Compile linear promises and lexicographic objectives into scalar DM solves."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import lcm

from physical import dist, dot, exact
from robust import robust
from search import Point, Price, Stats, evaluate, search


@dataclass(frozen=True)
class Row:
    """Residual price.score minus target. A promise requires residual >= 0."""

    price: Price
    target: F = F(0)

    def check(self, h):
        return Row(self.price.checked(h), exact(self.target))

    def value(self, point):
        return self.price.score(point) - self.target


def _sum(coefficients, rows):
    def mix(field):
        vectors = (getattr(r.price, field) for r in rows)
        return tuple(dot(coefficients, x) for x in zip(*vectors, strict=True))

    return Row(
        Price(mix("gain"), mix("spend"), mix("coverage"), mix("uses")),
        dot(coefficients, tuple(r.target for r in rows)),
    )


def expected(p, prior, *, floor=None, epsilon=None):
    """A prior utility row, optionally a promise relative to ideal capped reference."""
    mu = dist(prior, p.h)
    if floor is not None and epsilon is not None:
        raise ValueError("specify only one quality standard per row")
    if epsilon is not None:
        if exact(epsilon) < 0:
            raise ValueError("negative reference tolerance")
        floor = dot(mu, p.reference_utility()) - epsilon
    return Row(Price(mu), 0 if floor is None else exact(floor))


def saving(p, prior):
    """Maximize the negative expected cost on the declared cost axes."""
    return Row(Price((0,) * p.h, dist(prior, p.h)))


def each(p, targets=None):
    if targets is None:
        targets = (0,) * p.h
    if len(targets) != p.h:
        raise ValueError("one threshold per model")
    return tuple(Row(Price(tuple(int(i == j) for j in range(p.h))), targets[i]) for i in range(p.h))


@dataclass(frozen=True)
class Lottery:
    parts: tuple[tuple[F, Point], ...]

    def __post_init__(self):
        object.__setattr__(self, "parts", tuple((a, x) for a, x in self.parts))
        weights = tuple(a for a, _ in self.parts)
        dist(weights, len(weights))

    def value(self, row):
        return sum((a * row.value(x) for a, x in self.parts), F(0))

    def score(self, rows):
        return min(self.value(r) for r in rows)

    def draw(self, randbelow):
        """Draw once before observing the hidden world, never at a later history."""
        den = lcm(*(a.denominator for a, _ in self.parts))
        k = randbelow(den) if den > 1 else 0
        if type(k) is not int or not 0 <= k < den:
            raise ValueError("invalid random draw")
        for a, x in self.parts:
            k -= int(a * den)
            if k < 0:
                return x.policy
        raise AssertionError("bad lottery")


@dataclass(frozen=True)
class Choice:
    status: str
    plan: Lottery | None
    # Completed optimal objectives; lower,upper refer to the active next priority.
    fixed: tuple
    lower: F | None
    upper: F | None
    calls: int
    expansions: int
    penalty_rounds: int

    @property
    def gap(self):
        return None if self.lower is None or self.upper is None else self.upper - self.lower


def _single(x):
    return Lottery(((F(1), x),))


class _NoWitness(Exception):
    pass


def decide(p, levels, *, promises=(), randomize, baselines=(), calls=None, expansions=None):
    """A level maximizes its minimum row residual, with earlier levels fixed.

    Pass an explicit choice about randomization. Unlimited deterministic,
    non-scalar problems use Pareto continuation tables.
    Work caps apply after building the instance and validating seed callbacks.
    """
    if type(randomize) is not bool:
        raise TypeError("supply a Boolean randomization preference")
    for v in (calls, expansions):
        if v is not None and (type(v) is not int or v < 0):
            raise ValueError("work caps must be nonnegative integers")
    levels = tuple(tuple(r.check(p.h) for r in group) for group in levels)
    constraints = tuple(r.check(p.h) for r in promises)
    if not levels or any(not group for group in levels):
        raise ValueError("at least one nonempty level required")
    columns = {}

    for callback in baselines:
        _insert(columns, evaluate(p, callback))

    if (
        not randomize
        and calls is None
        and expansions is None
        and (constraints or len(levels) > 1 or len(levels[0]) > 1)
    ):
        from pure import pure

        decision = pure(
            p, levels, promises=constraints, baselines=tuple(x.policy for x in columns.values())
        )
        witness = _single(decision.point) if decision.point else None
        return Choice(
            decision.status,
            witness,
            decision.fixed,
            decision.lower,
            decision.upper,
            0,
            decision.stats.states,
            0,
        )

    def resolve(rule, seed, remaining):
        ops = Stats()
        response = search(
            p, rule, stats=ops, limit=remaining, baseline=seed.policy if seed else None
        )
        return response, ops.expanded

    return _separate(levels, constraints, randomize, columns, calls, expansions, resolve)


def _insert(columns, x):
    columns.setdefault((x.value, x.cost, x.covered, x.uses), x)


def _separate(levels, constraints, randomize, columns, calls, expansions, resolve):
    """Shared master for validated finite and compressed scalar optimizers."""
    expanded = 0
    used = 0
    penalties = 0
    fixed = ()
    incumbents = []
    hard_unknown = False

    def retain(mix):
        if not randomize and len(mix.parts) > 1:
            return
        if all(mix.value(r) >= 0 for r in constraints):
            incumbents.append(mix)

    def incumbent(group):
        for x in columns.values():
            retain(_single(x))
        return max(incumbents, key=lambda d: d.score(group), default=None)

    def finish(status, policy=None, lo=None, hi=None):
        return Choice(status, policy, fixed, lo, hi, used, expanded, penalties)

    def game(rows):
        def vector(x):
            return tuple(r.price.score(x) for r in rows)

        def oracle(w):
            nonlocal used, hard_unknown, expanded
            rule = _sum(w, rows).price
            seed = max(columns.values(), key=rule.score, default=None)
            remaining = None if expansions is None else expansions - expanded
            response, count = resolve(rule, seed, remaining)
            expanded += count
            used += 1
            if response.point is None:
                hard_unknown = response.upper is not None
                raise _NoWitness
            _insert(columns, response.point)
            return vector(response.point), response.point, response.gap

        left = None if calls is None else calls - used
        if not columns and left == 0:
            return None
        return robust(
            tuple(r.target for r in rows),
            oracle,
            max_calls=left,
            seed=tuple((vector(x), x) for x in columns.values()),
        )

    try:
        if constraints and not incumbent(levels[0]):
            cert = game(constraints)
            if cert is None:
                return finish("UNRESOLVED")
            if cert.status == "PROTECTION_CONFLICT":
                return finish("PROMISE_CONFLICT")
            retain(Lottery(cert.parts))
            if not incumbent(levels[0]) and randomize:
                return finish("UNRESOLVED")

        for group in levels:
            upper = None
            penalty = 1
            while True:
                # min_j objective_j + penalty*min(0,min_i slack_i)
                rows = group + tuple(
                    _sum((1, penalty), (o, c)) for o, c in product(group, constraints)
                )
                cert = game(rows)
                penalties += 1
                if cert is not None:
                    retain(Lottery(cert.parts))
                    if cert.lower is not None:
                        upper = -cert.lower if upper is None else min(upper, -cert.lower)
                best = incumbent(group)
                lo = best.score(group) if best is not None else None
                if lo is not None and upper is not None and lo > upper:
                    raise AssertionError("invalid constrained bound")
                if lo is not None and upper == lo:
                    fixed += (lo,)
                    constraints += tuple(Row(r.price, r.target + lo) for r in group)
                    incumbents = [best]
                    break
                if (
                    cert is None
                    or cert.gap != 0
                    or not randomize
                    or used == calls
                    or expansions is not None
                    and expanded >= expansions
                ):
                    return finish("FEASIBLE" if best else "UNRESOLVED", best, lo, upper)
                # Cut out this violating optimum in a single jump. The
                # next exact game cannot again prefer it to the incumbent.
                rejected = Lottery(cert.parts)
                deficit = -rejected.score(constraints)
                if deficit <= 0 or lo is None:
                    raise AssertionError("missing feasible lower bound or violation")
                crossing = (rejected.score(group) - lo) / deficit
                penalty = max(2 * penalty, crossing)
        return finish("OPTIMAL", incumbents[0])
    except _NoWitness:
        return finish("UNRESOLVED" if hard_unknown else "HARD_INFEASIBLE")
