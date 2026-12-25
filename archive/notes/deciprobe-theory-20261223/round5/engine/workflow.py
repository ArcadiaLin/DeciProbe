"""Round 5 entry point. No dispatch, private table or gold data during planning."""

import signal
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from fractions import Fraction as F
from itertools import islice
from threading import current_thread, main_thread
from time import process_time_ns

from decide import Lottery
from optimizer import Demand
from physical import Missing, Query, count, dist, exact, ordered
from review import Goal, Terms
from runtime import Intent

from . import (
    assembly,
    blindfold,
    certified,
    direct_risk,
    exchange,
    issuance,
    linked,
    menu_regret,
    reference,
    scaling,
    uniform,
)
from .assembly import Serial
from .certified import Certified
from .compile_query import Hypotheses
from .contract import Denied
from .direct_risk import DirectRegret
from .graph import Graph, Language, Model
from .guards import Board
from .linked import Linked
from .menu_regret import MenuRegret
from .plans import fixed, menu, v2_queue
from .running import run
from .solve import Decision, _best, choose, difference, protect_baseline, regret
from .stats import Source


@dataclass(frozen=True)
class Work:
    """A zero limit allows preprocessing and constructive baselines only on that axis."""

    states: int | None
    offers: int | None = None
    calls: int | None = None
    cpu_ms: int | None = None
    templates: int | None = None
    profiles: int | None = None

    def __post_init__(self):
        for n in (self.states, self.offers, self.calls, self.cpu_ms, self.templates, self.profiles):
            if n is not None:
                count(n)


@dataclass(frozen=True)
class Library:
    # Public alternative orders and confidence bands, no hidden numeric defaults.
    orders: tuple = ()
    bands: tuple = ()
    programs: tuple = ()
    generate: bool = True

    def __post_init__(self):
        object.__setattr__(
            self, "orders", tuple((key, ordered(ids)) for key, ids in ordered(self.orders))
        )
        object.__setattr__(
            self, "bands", tuple((a, b, ordered(band)) for a, b, band in ordered(self.bands))
        )
        object.__setattr__(self, "programs", ordered(self.programs))
        if type(self.generate) is not bool:
            raise ValueError("explicit menu switch required")

    def entries(self, board):
        yield from self.programs
        if not self.generate:
            return
        f = board.frame()
        for name, program in menu(f, orders=self.orders, bands=self.bands):
            yield name, program
            if program.name in ("fixed", "cascade", "interleaved"):
                yield "queue/" + name, v2_queue(board, program)
        if f.contract.needs and f.contract.query.k is not None:
            for t in sorted({t for t, _ in f.singles}):
                yield "cover/" + str(t), fixed(t, range(f.contract.n), stop_when_full=False)


@dataclass(frozen=True)
class Universal:
    """Worst execution cost under zero regret on every binary reference layout."""

    fixed_width_prices: bool


@dataclass(frozen=True)
class Regret:
    """Worst regret relative to each informed utility optimum in this very language."""

    randomize: bool


@dataclass(frozen=True)
class Issuance:
    """Joint execution and one independent, frozen review look per terminal history."""

    terms: Terms
    goal: Goal
    law: issuance.Law
    objective: str
    restricted: bool = False

    def __post_init__(self):
        if self.objective not in ("cost", "issued", "valid") or type(self.restricted) is not bool:
            raise ValueError("declare a supported certificate objective and scope")


@dataclass(frozen=True)
class Task:
    board: Board
    target: (
        Demand
        | Intent
        | Universal
        | Regret
        | Issuance
        | DirectRegret
        | MenuRegret
        | Certified
        | None
    )
    model: Model | Hypotheses | None = None
    library: Library = field(default_factory=Library)
    language: Language = field(default_factory=Language)
    protect: str | None = None

    def __post_init__(self):
        if self.protect is not None and (type(self.protect) is not str or not self.protect.strip()):
            raise ValueError("supply the name of the protected baseline")

    def bind(self):
        if type(self.model) is Hypotheses:
            return replace(self, model=self.model.bind(self.board))
        return self


@dataclass(frozen=True)
class Beta:
    source: Source
    signs: tuple[int, ...]
    alpha: int
    beta: int

    def __post_init__(self):
        object.__setattr__(self, "signs", ordered(self.signs))


@dataclass(frozen=True)
class Blocks:
    """Explicitly restricted S0+panel device with original IDs (partition, offset)."""

    scope: str
    protocol: str
    query: Query
    target: Demand
    sizes: tuple[int, ...]
    batches: tuple[scaling.Batch, ...]
    panels: tuple[scaling.Probe, ...]
    reliable: bool
    symmetry: str | None = None
    law: Beta | None = None

    def __post_init__(self):
        if not all(type(x) is str and x.strip() for x in (self.scope, self.protocol)):
            raise ValueError("bind the block identities and protocol")
        for name in ("sizes", "batches", "panels"):
            object.__setattr__(self, name, ordered(getattr(self, name)))


@dataclass(frozen=True)
class Blind:
    """All fixed truth/failure layouts. Only success can return a confirmed positive."""

    scope: str
    protocol: str
    query: Query
    size: int
    prices: tuple
    failures: int | None
    complete: bool
    comparator: str
    randomize: bool
    tolerance: F | None = None  # loss in utility, relative to the specified comparator

    def __post_init__(self):
        if not all(type(x) is str and x.strip() for x in (self.scope, self.protocol)):
            raise ValueError("supply a frozen direct scope and protocol")
        object.__setattr__(self, "prices", tuple(ordered(p) for p in ordered(self.prices)))


@dataclass(frozen=True)
class Report:
    status: str
    basis: str
    method: str
    metric: str
    lower: object = None
    upper: object = None
    baseline: object = None
    result: object = None
    board: Board | None = None
    reason: str = ""
    cpu_ns: int = 0
    interrupted: bool = False
    domain: str | None = None
    protocol: str | None = None
    selected_named: str | None = None
    demand: Demand | None = None
    work: Work | None = None
    classes: tuple = ()
    protected: str | None = None

    @property
    def ready(self):
        if self.result is None:
            return False
        if isinstance(self.result, (Decision, reference.Answer, blindfold.Decision)):
            return self.result.plan is not None
        if isinstance(self.result, certified.Answer):
            return bool(self.result.choice.parts)
        if isinstance(self.result, linked.Answer):
            return self.result.plan is not None
        if isinstance(self.result, assembly.Answer):
            return bool(self.result.choice.parts)
        if isinstance(self.result, issuance.Plan):
            return bool(self.result.parts)
        return True

    @property
    def scope(self):
        if isinstance(
            self.result, (Decision, issuance.Plan, assembly.Answer, linked.Answer, certified.Answer)
        ):
            return self.result.scope
        if self.board:
            return self.board.contract.domain.identity
        return self.domain

    @property
    def can_stream(self):
        from .static_run import streamable

        return self.ready and streamable(self.result) and self.result.board is self.board

    def execute_static(self, observe, *, randbelow=None, compact=False):
        from .static_run import dispatch

        if not self.can_stream:
            raise Denied("STATIC_TABLE_REQUIRED")
        return dispatch(self.result, observe, randbelow=randbelow, compact=compact)

    def execute_session(self, session, *, randbelow=None):
        if not self.ready or session.board is not self.board:
            raise Denied("FOREIGN_OR_UNAPPROVED_SESSION")
        if isinstance(self.result, (direct_risk.Answer, menu_regret.Answer, certified.Answer)):
            return self.result.session(session, randbelow=randbelow)
        if isinstance(self.result, reference.Answer):
            return session.run(self.result.plan)
        raise Denied("FIXED_DIRECT_PLAN_REQUIRED")

    def execute_projected(self, session, projection, *, randbelow=None):
        from .projected import dispatch

        if not self.ready or not isinstance(self.result, Decision):
            raise Denied("FINITE_DECISION_REQUIRED")
        return dispatch(session, self.result, projection, randbelow=randbelow)

    def execute(self, observe, **options):
        if not self.ready:
            raise Denied("NO_DECISION", self.reason or self.status)
        if isinstance(
            self.result,
            (
                Decision,
                issuance.Plan,
                direct_risk.Answer,
                menu_regret.Answer,
                assembly.Answer,
                linked.Answer,
                certified.Answer,
            ),
        ):
            return self.result.execute(observe, **options)
        if isinstance(self.result, blindfold.Decision):
            return self.result.plan.execute(observe, **options)
        if isinstance(self.result, reference.Answer):
            if options:
                raise ValueError("reference plans have a fixed verified suffix")
            return run(self.board, self.result.plan, observe)
        if options:
            raise ValueError("the binary stream takes a synchronous order backend only")
        return self.result.execute(observe)


class _Expired(BaseException):
    pass


@contextmanager
def _planning_cpu(ms):
    """Process CPU alarm for a single-threaded planning worker. Never covers dispatch."""
    if ms is None:
        yield
        return
    if not ms:
        raise _Expired
    if (
        not hasattr(signal, "ITIMER_PROF")
        or current_thread() is not main_thread()
        or signal.getitimer(signal.ITIMER_PROF) != (0.0, 0.0)
        or signal.getsignal(signal.SIGPROF) != signal.SIG_DFL
    ):
        raise Missing("B2 need a dedicated main thread with a free process CPU timer")

    def stop(*args):
        raise _Expired

    old = signal.signal(signal.SIGPROF, stop)
    try:
        try:
            signal.setitimer(signal.ITIMER_PROF, ms / 1000.0)
        except (ArithmeticError, OSError) as error:
            raise ValueError("unsupported planning CPU timer range") from error
        yield
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0.0)
        signal.signal(signal.SIGPROF, old)


def _finite_report(d, metric, reason="", *, work=None):
    selected = None
    if d.plan is not None:
        goal = d.goal
        best = _best(d.graph, goal)
        # Keep an original named program for a full lexicographic tie.
        if best and best[1] == tuple(d.plan.score(group) for group in goal.levels):
            selected = best[0]
            original = Lottery(((F(1), d.graph.programs[selected]),))
            d = replace(d, plan=original, safe=original)
    if d.graph.missing_replay:
        reason += " replay keys unavailable " + repr(d.graph.missing_replay)
    if d.graph.unmodeled:
        reason += " unsupported joint outcomes " + repr(sorted(d.graph.unmodeled))
    if d.graph.unpriced:
        reason += " missing guaranteed wave prices " + repr(sorted(d.graph.unpriced))
    if d.graph.rejected:
        reason += " see rejected entries with --details."
    if d.status == "NEED_PREFERENCE_OR_SIGNAL":
        reason += " incompatible optima, supply a preference or an identifiable signal"
    if d.status == "JOINT_CONFLICT":
        reason += " individually feasible promises cannot be met by any common policy"
    if d.status == "INDIVIDUAL_CONFLICT":
        reason += " promises fail even with advance knowledge of law " + str(len(d.proof) - 1)
    if work and d.status in ("UNRESOLVED", "FEASIBLE"):
        g = d.graph
        if not all(s.listed for s in g.nodes):
            if work.states is not None and g.scanned >= work.states:
                reason += " STATE_LIMIT"
            if work.offers is not None and g.checks >= work.offers:
                reason += " OFFER_LIMIT"
        if (
            work.calls is not None
            and sum(x.calls for x in d.proof) >= work.calls
            and any(x.status in ("UNRESOLVED", "FEASIBLE") for x in d.proof)
        ):
            reason += " CALL_LIMIT"
    if d.status == "UNRESOLVED" and not d.graph.complete:
        reason += " partial search or missing action model"
    if d.status == "UNRESOLVED" and not reason.strip():
        reason = "no complete choice or infeasibility proof within the declared work"
    missing = (
        d.status == "UNRESOLVED" and not d.graph.complete and all(n.listed for n in d.graph.nodes)
    )
    return Report(
        "MISSING" if missing else d.status,
        "B2" if missing else d.basis,
        "finite",
        metric,
        d.lower,
        d.upper,
        d.best_named,
        d,
        d.graph.board,
        reason.strip(),
        selected_named=selected,
    )


def _safe(g, target, metric):
    """One pure baseline, only for an explicit, executable objective."""
    goal = g.compile_goal(target) if type(target) is Demand else target
    if type(goal) is not Intent:
        return None
    goal.rows(g)
    best = _best(g, goal)
    if not best:
        return None
    name, levels = best
    g = g.checkpoint()
    upper = min(g._free(g.start, r.price.vectors(g.worlds)) - r.target for r in goal.levels[0])
    plan = Lottery(((F(1), g.programs[name]),))
    basis = "A1" if type(target) is Demand and target.risk == "weighted" else "A3"
    return _finite_report(
        Decision(g, "FEASIBLE", basis, goal, plan, plan, (best,), (), levels[0], upper),
        metric,
        "verified named fallback",
    )


def _issuance(g, target):
    t = target
    metric = {
        "cost": "total_cost_min",
        "issued": "issue_probability",
        "valid": "valid_probability",
    }[t.objective]
    basis = "A3" if t.goal.weights == "worst" else "A1"
    limited = not g.complete or bool(g.missing)
    if limited and not t.restricted:
        return Report(
            "MISSING" if g.missing else "UNRESOLVED",
            "B2" if g.missing else basis,
            "issuance",
            metric,
            board=g.board,
            reason="incomplete audit search or support " + repr(g.scope),
        )
    x = issuance.solve(
        g, t.terms, t.goal, law=t.law, restricted=t.restricted, objective=t.objective
    )
    status = x.status
    lo = hi = x.score
    reason = ""
    if limited:
        status = "FEASIBLE" if x.parts else "UNRESOLVED"
        reason = "prefix class only: " + x.status
        if t.objective == "cost":
            lo = F(0)
        else:
            hi = F(1)
    return Report(status, basis, "issuance", metric, lo, hi, result=x, board=g.board, reason=reason)


def _finite(task, work, save):
    b, target = task.board, task.target
    if type(target) is Certified:
        if task.protect or task.model is not None or task.library != Library():
            raise Missing("B2 certified placement uses its own reference class and calibration")

        def report(a):
            return Report(
                a.choice.status,
                "A3",
                "certified",
                "certified_cost_min",
                a.choice.lower,
                a.choice.upper,
                a.direct,
                a,
                b,
                reason="optimize the additive confidence bound within " + a.scope[1],
            )

        return report(certified.solve(b, target, task.language, work, lambda a: save(report(a))))
    if type(target) in (DirectRegret, MenuRegret):
        if (
            task.protect
            or task.model is not None
            or task.language != Language()
            or task.library != Library()
        ):
            raise Missing("B2 a fixed regret class cannot absorb restrictions or model promises")

        def direct(answer):
            result = answer
            scale = exact(b.contract.query.tp) + b.contract.query.fn
            return Report(
                result.status,
                "A3",
                "menu-regret" if type(target) is MenuRegret else "direct-regret",
                "worst_regret_min",
                result.lower * scale,
                result.upper * scale,
                result=answer,
                board=b,
                reason=(
                    "fixed reference outcomes, informed feasible menu comparator"
                    if type(target) is MenuRegret
                    else "fixed outcomes, informed feasible direct comparator"
                ),
            )

        if type(target) is MenuRegret:
            return direct(menu_regret.solve(b, target, work, lambda a: save(direct(a))))

        if (
            work.cpu_ms is not None
            and work.states != 0
            and b.contract.query.k == 1
            and target.width_prices
        ):
            save(direct(direct_risk.solve(b, target, limit=0)))
        answer = direct_risk.solve(
            b,
            target,
            limit=work.states,
            offers=work.offers,
            profiles=work.profiles,
            calls=work.calls,
            save=lambda x: save(direct(x)),
        )
        return direct(answer)
    if type(target) is Universal:
        if (
            task.protect
            or task.language != Language()
            or task.model is not None
            or task.library.programs
        ):
            raise Missing("B2 universal matching needs its stated scope and no extra promises")
        table = reference.prices(b, certified=target.fixed_width_prices)

        def solve(n):
            r = reference.universal(b, table, checks=n)
            return Report(
                r.status,
                "A2",
                "reference",
                "worst_exec_min",
                r.cost.lower,
                r.cost.upper,
                r.cost.fixed,
                r,
                b,
            )

        if work.cpu_ms is not None and work.states != 0:
            save(solve(0))
        return solve(work.states)
    if type(target) not in (Demand, Intent, Regret, Issuance):
        raise Missing("B2 supply objectives, priorities, risk and lottery permission")
    model = task.bind().model
    g = Graph(b, model, task.language)
    lib = task.library.entries(b)
    entries = lib if work.templates is None else islice(lib, work.templates)
    if type(target) is Issuance:
        issuance.check_inputs(g, target.terms, target.law)
        g.seed(entries)
        if task.protect:
            raise Missing("B2 supply T100 per-law utility requirements in the audit contract")
        return _issuance(g.grow(states=work.states, offers=work.offers), target)
    if type(target) is Demand:
        metric = (
            "per_law"
            if target.risk in ("common", "hull")
            else {"utility": "utility", "cost": "negative_cost", "coverage": "logical_coverage"}[
                target.priorities[0]
            ]
        )
    else:
        metric = "negative_regret" if type(target) is Regret else "primary_residual"
    if task.protect:
        metric = "primary_residual"
        goal = g.compile_goal(target) if type(target) is Demand else target
        if type(goal) is not Intent:
            raise Missing("B2 protected utility needs one explicit risk objective")
    protected = None
    saved = False
    for name, op in entries:
        g.seed(((name, op),))
        if name == task.protect and name in g.programs:
            protected = protect_baseline(g, name, goal)
        if work.cpu_ms is None or saved or (task.protect and protected is None):
            continue
        incumbent = _safe(g, protected or target, metric)
        if incumbent:
            save(incumbent)
            saved = True
    if task.protect and protected is None:
        name = task.protect
        if name in g.rejected:
            raise Missing("B2 protected baseline rejected " + name + " / " + g.rejected[name])
        # islice intentionally does not generate the next proposal. Once the cap
        # binds, absence in the prefix says nothing about the rest of the menu.
        attempted = len(g.programs) + len(g.rejected)
        more_possible = task.library.generate or attempted < len(task.library.programs)
        if more_possible and work.templates is not None and attempted >= work.templates:
            return Report(
                "UNRESOLVED",
                "UNSET",
                "finite",
                metric,
                board=b,
                reason="TEMPLATE_LIMIT protected baseline not checked " + name,
            )
        raise Missing("B2 protected baseline absent from the supplied library " + name)
    target = protected or target
    if work.cpu_ms is not None and (incumbent := _safe(g, target, metric)):
        save(incumbent)
    g.grow(states=work.states, offers=work.offers)
    if type(target) is Regret:
        if type(target.randomize) is not bool:
            raise ValueError("explicit lottery convention required")
        if not g.complete:
            missing = bool(g.missing)
            return Report(
                "MISSING" if missing else "UNRESOLVED",
                "B2" if missing else "A3",
                "finite",
                metric,
                board=b,
                reason="need a full informed comparator in this physical class " + repr(g.scope),
            )
        try:
            target = regret(g, randomize=target.randomize)
        except Denied as exc:
            if exc.code != "NO_HARD_COMPARATOR":
                raise
            return Report("HARD_INFEASIBLE", "A3", "finite", metric, board=b, reason=str(exc))
    d = choose(g, target, calls=work.calls)
    return _finite_report(d, metric, work=work)


def _blocks(task, work, save):
    q, objective = task.query, task.target
    b = q.budget
    if (
        type(objective) is not Demand
        or objective.priorities != ("utility",)
        or objective.floor is not None
        or objective.epsilon is not None
        or q.tp != 1
        or q.fn
        or q.min_tier
        or q.coverage
        or q.monitor
        or b.hold
        or b.caps.audit
        or b.earmark is not None
    ):
        raise Missing("B2 blocks support confirmed hit count only, no extra clauses or audit")
    cap = min(value for axes, value in b.rows() if "exec" in axes)
    k = q.k if q.k is not None else sum(task.sizes)
    if task.symmetry is not None and task.law is not None:
        raise Missing("B2 specify one family for the block objective")
    if task.symmetry is not None:
        if type(task.symmetry) is not str or not task.symmetry.strip():
            raise Missing("B2 give the source of cross-partition conditional exchangeability")
        if objective.risk not in ("common", "hull"):
            raise Missing("B2 use an explicit common target for an unweighted symmetric family")
        job = exchange.Job(task.sizes, task.batches, cap, k, task.panels, task.reliable, True)

        def solve(n):
            x = exchange.solve(job, limit=n)
            return Report(
                x.status,
                "A2",
                "exchange",
                "direct_capacity",
                x.lower,
                x.upper,
                x.baseline,
                x,
                reason="expected hit loss <= " + str(x.gap),
            )
    elif task.law:
        law = task.law
        if (
            type(law.source) is not Source
            or law.source.scope != task.scope
            or law.source.kind != "declared"
            or objective.risk != "weighted"
            or dist(objective.prior, 1) != (1,)
        ):
            raise Missing("B2 specify a scoped, trusted single beta law with weight one")
        job = scaling.Job(
            task.sizes,
            law.signs,
            task.batches,
            task.panels,
            cap,
            k,
            law.alpha,
            law.beta,
            task.reliable,
        )

        def solve(n):
            if len(set(job.signs)) == 1:
                x = uniform.solve(job, limit=n)
                return Report(
                    "OPTIMAL" if x.optimal else "FEASIBLE",
                    "A1",
                    "beta-uniform",
                    "confirmed_hits",
                    x.lower,
                    x.upper,
                    x.fixed_interval[0],
                    x,
                    reason="" if x.complete else "see chosen_upper for the selected plan",
                )
            x = scaling.solve(job, limit=n)
            return Report(
                "OPTIMAL" if x.complete else "FEASIBLE",
                "A1",
                "beta",
                "confirmed_hits",
                x.lower,
                x.upper,
                x.baseline,
                x,
            )
    else:
        raise Missing("B2 need a joint law or warranted symmetry after every paid history")
    if work.cpu_ms is not None and work.states != 0:
        save(solve(0))
    return solve(work.states)


def _blind(task, work, save):
    q = task.query
    b = q.budget
    if (
        q.min_tier
        or q.monitor
        or b.earmark is not None
        or b.hold
        or b.caps.audit
        or b.minimize != ("exec",)
    ):
        raise Missing("B2 need a single reference tier, exec cost and no extra obligations")
    coverage = 0
    for c in q.coverage:
        if c.scope is not None and len(c.normalize(task.size).scope) != task.size:
            raise Missing("B2 direct failure model needs global coverage")
        if c.kind not in ("logical", "direct", "reference") or count(c.need) > task.size:
            raise ValueError("invalid global coverage")
        coverage = max(coverage, c.need)
    cap = min(v for axes, v in b.rows() if "exec" in axes)
    job = blindfold.Job(
        task.scope, task.size, q.k, cap, task.prices, task.failures, coverage, task.complete
    )
    factor = exact(q.tp) + q.fn
    bound = None if task.tolerance is None else exact(task.tolerance) / factor
    try:
        x = blindfold.solve(
            job,
            comparator=task.comparator,
            randomize=task.randomize,
            tolerance=bound,
            limit=work.states,
        )
    except blindfold.CapacityLimit as e:
        return Report("UNRESOLVED", "A3", "blind", "none", reason=str(e))
    metric = "worst_regret_min" if bound is None else "worst_exec_min"
    value = None
    if x.plan is not None:
        value = factor * x.plan.regret if bound is None else x.plan.fee
    reason = "no prior, " + x.comparator + " comparator"
    if x.minimum is not None:
        reason += "; minimum utility regret " + str(factor * x.minimum)
    return Report(x.status, "A3", "blind", metric, value, value, result=x, reason=reason)


def _serial(task, work, save):
    def report(x):
        return Report(
            x.status,
            "B2" if x.status == "MISSING" else "A1",
            "serial",
            "expected_exec_min",
            x.lower,
            x.choice.upper,
            x.named.upper,
            x,
            reason=x.note,
        )

    return report(assembly.solve(task, work, lambda x: save(report(x))))


def _linked(task, work, save):
    metric = {"utility": "utility", "cost": "negative_cost", "coverage": "logical_coverage"}[
        task.target.priorities[0]
    ]

    def report(x):
        return Report(
            x.status,
            "B2" if x.status == "MISSING" else ("A1" if task.target.risk == "weighted" else "A3"),
            "linked",
            metric,
            x.scores[0] if x.scores else None,
            x.upper,
            (x.baseline,) if x.baseline else (),
            x,
            reason=x.note,
        )

    return report(linked.solve(task, work, lambda x: save(report(x))))


def optimize(task, *, work: Work):
    """Plan one query. No backend enters this function. CPU is recorded even on cutoff."""
    if type(work) is not Work or type(task) not in (Blocks, Task, Blind, Serial, Linked):
        raise TypeError("supply Task, Blocks, Blind, Serial or Linked, and an explicit Work budget")
    start = process_time_ns()
    last = None

    def save(report):
        nonlocal last
        last = report

    try:
        with _planning_cpu(work.cpu_ms):
            report = {
                Task: _finite,
                Blocks: _blocks,
                Blind: _blind,
                Serial: _serial,
                Linked: _linked,
            }[type(task)](task, work, save)
    except _Expired:
        report = last or Report("UNRESOLVED", "UNSET", "pending", "none")
        report = replace(report, interrupted=True, reason=("CPU_LIMIT " + report.reason).strip())
    except (Missing, scaling.Missing, blindfold.Missing) as error:
        report = Report("MISSING", "B2", "pending", "none", reason=str(error))
    domain = task.scope if type(task) is not Task else task.board.contract.domain.identity
    protocol = task.protocol if type(task) is not Task else task.board.contract.protocol
    demand = task.target if type(task) is Task and type(task.target) is Demand else None
    classes = ()
    if type(task) is Task:
        classes = ((domain, task.language),)
    elif type(task) in (Serial, Linked):
        classes = tuple((s.identity, s.language) for s in task.sections)
    return replace(
        report,
        cpu_ns=process_time_ns() - start,
        domain=domain,
        protocol=protocol,
        demand=demand,
        work=work,
        classes=classes,
        protected=task.protect if type(task) is Task else None,
    )


@dataclass(frozen=True)
class Contrast:
    enabled: Report
    disabled: Report
    gain: tuple | None
    selected_gain: F | None


def compare(task: Task | Serial | Linked, *, work: Work, kinds=(), keys=()):
    """Re-solve two nested languages. Both sides have their own Work budget."""
    additions = Language(disabled=kinds, disabled_keys=keys)

    def restrict(language):
        return replace(
            language,
            name=language.name + "/restricted",
            disabled=language.disabled.union(additions.disabled),
            disabled_keys=language.disabled_keys.union(additions.disabled_keys),
        )

    if type(task) in (Serial, Linked):
        full = optimize(task, work=work)
        parts = tuple(replace(s, language=restrict(s.language)) for s in task.sections)
        without = optimize(replace(task, sections=parts), work=work)
        if not full.ready or not without.ready:
            return Contrast(full, without, None, None)
        if type(task) is Linked:
            return Contrast(
                full,
                without,
                (max(F(), full.lower - without.upper), full.upper - without.lower),
                full.lower - without.lower,
            )
        return Contrast(
            full,
            without,
            (max(F(), without.lower - full.upper), without.upper - full.lower),
            without.upper - full.upper,
        )
    if type(task) is Task and type(task.target) is Certified:
        full = optimize(task, work=work)
        without = optimize(replace(task, language=restrict(task.language)), work=work)
        if not full.ready or not without.ready:
            return Contrast(full, without, None, None)
        return Contrast(
            full,
            without,
            (max(F(), without.lower - full.upper), without.upper - full.lower),
            without.upper - full.upper,
        )
    if type(task) is not Task or type(task.target) not in (Demand, Intent):
        raise ValueError("same finite scalar objective required")
    restricted = restrict(task.language)
    full = optimize(task, work=work)
    if type(full.result) is Decision:
        task = replace(task, model=full.result.graph.model)
    without = optimize(replace(task, language=restricted), work=work)
    gain = delta = None
    if (
        type(full.result) is Decision
        and type(without.result) is Decision
        and full.result.goal is not None
        and without.result.goal is not None
        and full.metric != "per_law"
    ):
        gain = difference(full.result, without.result)
        if full.ready and without.ready:
            delta = full.lower - without.lower
    return Contrast(full, without, gain, delta)
