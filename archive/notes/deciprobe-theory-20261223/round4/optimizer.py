"""T92. Public inputs to an executable choice or a scoped reason for uncertainty.

No data access, implicit model probabilities, or selection using realized worlds.
Statistical inputs describe query-wide hypothetical tables frozen before dispatch.
"""

import sys
from dataclasses import dataclass, replace
from fractions import Fraction as F
from pathlib import Path

from catalogue import Menu, bind, widths
from common import Verdict, common
from compile_space import compile_space
from decide import Choice, Lottery, Row, expected, saving
from generate import Domain
from mosaic import Mosaic
from omissions import Bound, bracket
from physical import Missing, Space, World, dist, dot, exact, ordered
from runtime import Intent, run
from search import Illegal, Price


@dataclass(frozen=True)
class Prepared:
    domain: Domain
    menu: Menu
    # Each vertex is a set of weights on the input columns, or on rows
    # when the input supplied hard possibilities with no masses at all.
    vertices: tuple | None
    unweighted: bool

    @property
    def problem(self):
        return self.menu.problem


def _extremes(n, summaries):
    # Reuse T64 on the complete generator laws, retaining all hard rows.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round3"))
    try:
        from moments import vertices
    finally:
        sys.path.pop(0)
    rows = []
    for entry in ordered(summaries):
        v, lo, hi = ordered(entry)
        rows.append((tuple(map(exact, ordered(v))), exact(lo), exact(hi)))
    return tuple(vertices(n, rows))


def _laws(rows, summaries):
    rows = ordered(rows)
    if not rows or any(type(w) is not World for w in rows):
        raise Missing("a nonempty hypothetical support table is required")
    n = len(rows[0].mass)
    if any(len(w.mass) != n for w in rows):
        raise ValueError("inconsistent model counts")
    if n:
        # Check the original laws even if an extreme point gives one of them zero weight.
        for j in range(n):
            dist(tuple(w.mass[j] for w in rows), len(rows))
    if summaries is None:
        if not n:
            raise Missing("unweighted support requires an explicit ambiguity set")
        return rows, None, False
    vertices = _extremes(n or len(rows), summaries)
    return (
        tuple(
            replace(w, mass=tuple(dot(v, w.mass) if n else v[i] for v in vertices))
            for i, w in enumerate(rows)
        ),
        vertices,
        not n,
    )


def prepare(
    domain,
    query,
    device,
    tiers,
    families,
    *,
    admit,
    hypotheses,
    extra=(),
    anchors=(),
    permit=None,
    staircase=False,
    summaries=None,
):
    """Compile public templates, then obtain hypotheses about admitted keys only.

    summaries=None keeps the finite supplied models. summaries=() explicitly
    admits every convex combination, without assigning an average probability.
    """
    if device.complete is not True:
        raise Missing("certify hard support for the admitted sublanguage first")
    registry = widths(domain, tiers, families, admit=admit, extra=extra, anchors=anchors)
    if hypotheses is None:
        raise Missing("no licensed statistical or hard possibility table")
    rows, vertices, unweighted = _laws(hypotheses(registry), summaries)
    menu = bind(registry, query, device, rows, permit=permit, staircase=staircase)
    return Prepared(domain, menu, vertices, unweighted)


@dataclass(frozen=True)
class Demand:
    # All entries are mandatory unless a quality constraint or prior is inapplicable.
    priorities: tuple[str, ...]
    risk: str
    randomize: bool
    prior: tuple = ()
    floor: F | None = None
    epsilon: F | None = None

    def __post_init__(self):
        object.__setattr__(self, "prior", ordered(self.prior))
        object.__setattr__(self, "priorities", ordered(self.priorities))
        if not self.priorities or any(
            k not in ("utility", "cost", "coverage") for k in self.priorities
        ):
            raise ValueError("supply lexicographic utility, cost, or logical coverage levels")
        if (
            self.risk not in ("weighted", "worst", "common", "hull")
            or type(self.randomize) is not bool
        ):
            raise ValueError("explicit risk and randomization terms required")
        if (self.risk == "weighted") != bool(self.prior):
            raise ValueError("provide weights exactly for the weighted objective")
        if self.floor is not None and self.epsilon is not None:
            raise ValueError("use Intent for simultaneous or heterogeneous quality promises")
        if self.floor is not None:
            exact(self.floor)
        if self.epsilon is not None and exact(self.epsilon) < 0:
            raise ValueError("negative tolerance")

    def compile(self, p):
        """One Intent, or one per candidate law for the common-optimum test."""
        if self.risk == "weighted":
            weights = (dist(self.prior, p.h),)
        else:
            weights = tuple(tuple(int(i == j) for j in range(p.h)) for i in range(p.h))

        def objective(k, w):
            if k == "utility":
                return expected(p, w)
            if k == "cost":
                return saving(p, w)
            return Row(Price((0,) * p.h, coverage=w))

        def build(group):
            levels = tuple(tuple(objective(k, w) for w in group) for k in self.priorities)
            promises = ()
            if self.floor is not None or self.epsilon is not None:
                promises = tuple(
                    expected(p, w, floor=self.floor, epsilon=self.epsilon) for w in group
                )
            return Intent(levels, promises, self.randomize)

        if self.risk in ("common", "hull"):
            return tuple(build((w,)) for w in weights)
        return build(weights)


@dataclass(frozen=True)
class Decision:
    # 'status' never silently extends the conclusion beyond 'scope'.
    problem: Space | Mosaic
    engine: str
    scope: str
    missing: tuple
    status: str
    proof: Choice | Verdict | Bound
    intent: Intent | None
    plan: Lottery | None
    interior: object = None

    def execute(self, *, observe, randbelow, **options):
        if self.plan is None or self.intent is None:
            raise Illegal("the decision provides no executable plan")
        if type(self.problem) is Mosaic:
            if options:
                raise ValueError("native T87 execution takes orders and a seed only")
            return self.problem.run(self.intent, self.plan, observe=observe, randbelow=randbelow)
        return run(
            self.problem, self.intent, self.plan, observe=observe, randbelow=randbelow, **options
        )


def _recover(compiler, answer):
    """Lift every exposed witness, including diagnostics. Never lift a mere bound."""
    cache = {}

    def lift(ticket):
        if ticket is None:
            return None

        def point(x):
            if x.policy not in cache:
                cache[x.policy] = compiler.lift(x.policy)
            return cache[x.policy]

        return Lottery(tuple((w, point(x)) for w, x in ticket.parts))

    def result(x):
        return replace(x, plan=lift(x.plan))

    if type(answer) is Choice:
        return result(answer)
    return replace(
        answer,
        personal=tuple(map(result, answer.personal)),
        plan=lift(answer.plan),
        feasible=lift(answer.feasible),
    )


def _engine(p, baselines):
    if type(p) is Mosaic:
        return p, "T87", None
    if type(p) is not Space:
        raise TypeError("expected a native physical problem")
    if baselines:
        # Public identity callbacks cannot be silently reinterpreted as block policies.
        return p, "T66.BASELINE", None
    c = compile_space(p)
    if c.engine is None:
        return p, "T66." + c.reason, None
    return c.engine, "T91", c


def choose(
    prepared,
    demand,
    *,
    baselines=(),
    calls=None,
    expansions=None,
    projection=None,
):
    """Select within the declared language. No unmodeled action is dispatched.

    Common and hull seek a plan attaining each informed optimum. A feasible
    compromise after a conflict requires an explicit new risk preference.
    """
    menu = prepared.menu if type(prepared) is Prepared else prepared
    p = menu.problem if type(menu) is Menu else menu
    if type(p) not in (Space, Mosaic):
        raise TypeError("use prepare, a bound Menu, native Space or Mosaic")
    missing = (
        tuple(k for k, reason in menu.rejected if reason == "UNOBSERVED")
        if type(menu) is Menu
        else ()
    )
    scope = "KNOWN_ONLY" if missing else "DECLARED"
    baselines = tuple(baselines)
    options = {"baselines": baselines, "calls": calls, "expansions": expansions}
    if type(demand) is Demand:
        if demand.risk == "common" and type(prepared) is Prepared and prepared.vertices is not None:
            raise ValueError("choose hull for common optimality over a continuous ambiguity set")
        goal = demand.compile(p)
    elif type(demand) is Intent:
        goal = demand
    else:
        raise TypeError("supply Demand or Intent")

    if projection is not None:
        if type(p) is not Space or type(goal) is not Intent or len(goal.levels) != 1:
            raise ValueError("T80 requires one explicit priority and a native finite table")
        proof = bracket(
            p,
            projection,
            goal.levels[0],
            promises=goal.promises,
            randomize=goal.randomize,
            shared=True,
            **options,
        )
        return Decision(p, "T80", "PROJECTED", missing, proof.status, proof, goal, proof.known.plan)

    model, engine, compiler = _engine(p, baselines)
    if type(goal) is Intent:
        reply = goal.plan(model, **options)
        if compiler is not None:
            reply = _recover(compiler, reply)
        return Decision(p, engine, scope, missing, reply.status, reply, goal, reply.plan)

    verdict = common(model, goal, **options)
    if compiler is not None:
        verdict = _recover(compiler, verdict)
    status = verdict.status
    plan, intent = verdict.plan, verdict.intent
    witness = None
    # With fixed feasibility (or utility first and the floor on that same
    # coordinate), vertexwise lex optimality extends to the entire hull.
    if (
        demand.risk == "hull"
        and plan
        and p.h > 1
        and goal[0].promises
        and demand.priorities[0] != "utility"
    ):
        if calls is not None or expansions is not None:
            # This additional exact Pareto table is outside the bounded oracle.
            status = "UNRESOLVED_HULL"
            intent = plan = None
        else:
            levels = tuple(tuple(g.levels[k][0] for g in goal) for k in range(len(goal[0].levels)))
            quality = tuple(g.promises[0] for g in goal)
            if len(levels) == 1:
                from hull import check_hull

                witness = check_hull(p, levels[0], quality, plan, randomize=demand.randomize)
                defeated = witness.regret > 0
            else:
                from hull import find_violation

                witness = find_violation(p, levels, quality, plan, randomize=demand.randomize)
                defeated = witness is not None
            if defeated:
                status = "NEED_PREFERENCE_OR_SIGNAL"
                intent = plan = None
    return Decision(p, engine, scope, missing, status, verdict, intent, plan, witness)


if __name__ == "__main__":
    from optimizer_check import demo

    demo()
