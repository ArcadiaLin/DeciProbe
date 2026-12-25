"""T97. Gate certificates with a fixed comparator and an explicit scope."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import cache

from activation import at_least, at_most, rate
from common import _attain, _feasibility
from optimizer import Demand
from physical import Missing
from runtime import Intent

from .graph import Graph
from .solve import Decision, _score, _solve, _target, choose, difference


@dataclass(frozen=True)
class Timing:
    now: tuple[F, F]
    later: tuple[F, F]
    ever: tuple[F, F]
    forbidden: Decision
    face: Decision
    delta: tuple[F, F] | None

    @property
    def necessary(self):
        """Some eligible history on every optimal policy, even a null-mass one."""
        if self.face.status in ("HARD_INFEASIBLE", "PROMISE_CONFLICT"):
            return True
        if self.face.status != "OPTIMAL":
            return None
        return False


def timing(d: Decision, *, prior=None):
    """T79 endpoints and a second solve with no activation, including hard rows."""
    g = d.graph
    if not g.complete or d.status not in ("OPTIMAL", "COMMON_OPTIMUM") or not d.plan:
        raise Missing("require a complete action class and an optimal face")
    if not g.q.monitor or not set(g.q.monitor) <= g.spec:
        raise Missing("register reachable monitored identities")
    rows = _target(d.goal, _score(d.plan, d.goal))

    def endpoints(phase):
        event = rate(g, phase, prior)

        def solve(row):
            one = _solve(g, Intent(((row,),), rows, d.goal.randomize))
            if one.status != "OPTIMAL":
                raise ArithmeticError("inconsistent face")
            return one.fixed[0]

        return -solve(at_most(event, 0)), solve(at_least(event, 0))

    block = replace(g.language, disabled_keys=g.language.disabled_keys.union(g.q.monitor))
    ban = Graph(g.board, g.model, block).grow(states=None)
    # A2 has all personal optima already encoded in d.goal.promises.
    no = choose(ban, d.goal)
    # Equality of the primary value need not preserve later priorities.
    proof = choose(ban, _feasibility(ban, d.goal.randomize, rows))
    delta = None if d.basis == "A2" else difference(d, no)
    return Timing(endpoints("now"), endpoints("late"), endpoints("ever"), no, proof, delta)


@dataclass(frozen=True)
class Advice:
    profiles: tuple[int, ...]
    decision: Decision


def messages(g: Graph, demand: Demand):
    """Minimum deterministic pre-query messages for the T84 finite-profile problem.

    Each covering cell is accompanied by an executable decision, conditional
    on an external, correct label. A paid signal has to go through Graph.
    """
    if not g.complete or demand.risk != "common" or g.model.catalog.source.kind == "envelope":
        raise Missing("finite complete profiles only")
    goals = demand.compile(g)
    personal = tuple(_solve(g, goal) for goal in goals)
    if any(x.status != "OPTIMAL" for x in personal):
        raise Missing("individual optima required")
    rows = tuple(_attain(goal, x.fixed) for goal, x in zip(goals, personal, strict=True))

    @cache
    def cell(mask):
        ids = tuple(i for i in range(g.h) if mask & (1 << i))
        goal = _feasibility(g, demand.randomize, (r for i in ids for r in rows[i]))
        d = choose(g, goal)
        if d.status == "PROMISE_CONFLICT":
            return None
        if d.status != "OPTIMAL":
            raise ArithmeticError("incomplete feasibility oracle")
        return Advice(ids, replace(d, basis="A2", status="COMMON_OPTIMUM"))

    @cache
    def split(mask):
        if not mask:
            return ()
        if all_in := cell(mask):
            return (all_in,)
        first = mask & -mask
        rest = mask ^ first
        result = None
        sub = rest
        while sub:
            sub = (sub - 1) & rest
            if group := cell(first | sub):
                parts = (group,) + split(rest ^ sub)
                if result is None or len(parts) < len(result):
                    result = parts
                    if len(parts) == 2:
                        break
        if result is None:
            raise ArithmeticError("inconsistent singleton")
        return result

    return split((1 << g.h) - 1)
