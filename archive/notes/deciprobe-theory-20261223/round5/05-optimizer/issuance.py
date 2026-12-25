"""T100 integration. T90 one-look selection, T97 hard histories, T95 actual settlement."""

import sys
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from weakref import WeakKeyDictionary

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(1, str(Path(__file__).resolve().parents[2] / "round4"))

from certification import Frozen, Look
from engine.contract import Denied
from engine.graph import Graph
from engine.guards import release_for
from engine.plans import Program
from engine.running import Outcome, Permit, Send, Stop, _play
from engine.stats import Catalog
from physical import Bill, Missing, Request, Wave, count, dot, ordered
from review import Goal, Option, Planner, Terms, _best
from search import Illegal, evaluate


@dataclass(frozen=True)
class Law:
    """Additional potential audit results in the *same* hypothetical row order as Graph."""

    catalog: Catalog
    protocol: str
    version: str
    ids: tuple
    rows: tuple

    def __post_init__(self):
        if type(self.catalog) is not Catalog:
            raise TypeError("bind the exact hypothetical Catalog")
        object.__setattr__(self, "ids", tuple(map(count, ordered(self.ids))))
        rows = tuple(ordered(row) for row in ordered(self.rows))
        if any(len(row) != len(self.ids) or any(not _label(v) for v in row) for row in rows):
            raise ValueError("one reference bit or None per permitted item")
        object.__setattr__(self, "rows", rows)


def _label(v):
    return v is None or (type(v) is int and v in (0, 1))


def _keys(frame, terms):
    if type(terms) is not Terms:
        raise TypeError("explicit review.Terms required")
    keys = {}
    for i in terms.ids:
        key = frame.singles.get((frame.contract.ref, i))
        if key is None:
            raise Missing("B2 audit needs a public reference request")
        r = frame.spec[key]
        if r.needs or r.when or r.anchor_for is not None or r.exclude:
            raise Missing("B2 audit requires an independent reference source")
        keys[i] = key
    return keys


def check_inputs(g, t, law):
    """Check potential labels before generating or pricing any policy."""
    if type(g) is not Graph or type(law) is not Law:
        raise TypeError("expected a T97 Graph and aligned hypothetical audit Law")
    c, start = g.board.contract, g.start.frame
    if not c.tie_positive:
        raise Missing("B2 T90 requires reference threshold ties positive")
    keys = _keys(start, t)
    if (law.catalog, law.protocol, law.version, law.ids) != (
        g.model.catalog,
        c.protocol,
        g.board.version,
        t.ids,
    ) or len(law.rows) != len(g.worlds):
        raise Missing("B2 audit scope, protocol, key order or joint support changed")
    worlds = []
    for position, (row, w) in enumerate(zip(law.rows, g.worlds, strict=True)):
        known = dict(g.model.declared_reference[position]) if g.model.declared_reference else {}
        labels = dict(zip(t.ids, row, strict=True))
        for i, y in labels.items():
            if keys[i] in known and known[keys[i]] != y:
                raise Missing("B2 static audit and execution disagree on the same reference key")
            if (y is not None and y != w.truth[i]) or (y is None and keys[i] in start.good):
                raise Missing("B2 audit potential conflicts with reference support")
        worlds.append(SimpleNamespace(truth=w.truth, mass=w.mass, labels=labels))
    return keys, worlds


class _Kernel:
    """Bind only T90's pure planning methods to compatible graph operations."""

    _menu = Planner._menu

    def __init__(self, g, t, law):
        c, start = g.board.contract, g.start.frame
        keys, worlds = check_inputs(g, t, law)
        singles = {slot: k for slot, k in start.singles.items() if slot[0] == c.ref}
        for s in g.nodes:
            f = s.frame
            if {slot: k for slot, k in f.singles.items() if slot[0] == c.ref} != singles:
                raise Missing("B2 changing reference registry")
            paid = f.state.paid
            for i, key in keys.items():
                if key in paid:
                    raw = paid[key]
                    bit = int(raw[0] >= c.threshold) if raw else None
                    if any(worlds[j].labels[i] != bit for j in s.possible):
                        raise Missing("B2 modeled reference failure or bit changed")
                if key in f.good and any(worlds[j].labels[i] is None for j in s.possible):
                    raise Missing("B2 modeled failure of a guaranteed request")
        self.p = SimpleNamespace(
            worlds=worlds,
            device=c,
            singles=singles,
            h=g.h,
            n=g.n,
            k=g.k,
            q=g.q,
            start=g.start,
            stop=g.stop,
            evidence=g.evidence,
            waves=g.waves,
            children=g.children,
        )
        self.terms = t

    @staticmethod
    def _bit(w, i):
        return w.labels[i]


@dataclass(frozen=True, eq=False)
class Plan:
    status: str
    scope: tuple
    cost: F | None
    utility: tuple
    issued: tuple
    valid: tuple
    prices: tuple
    parts: tuple  # (probability, public conditional Program)
    states: int
    frontier: int
    objective: str
    score: F | None

    def execute(self, observe, *, review=None, randbelow=None):
        return dispatch(self, observe, review=review, randbelow=randbelow)


@dataclass(frozen=True)
class _Leaf:
    snapshot: Frozen
    sizes: tuple
    support: tuple


@dataclass(frozen=True)
class _Route:
    program: Program
    permits: object
    leaves: object


def _compile(g, t, law, opt):
    """Remove the hypothetical row index from the program. Retain support for audit checks."""
    evaluate(g, opt.route.policy)
    budget = g.q.budget
    axes = tuple(names for names, _ in budget.rows())
    steps, permits, leaves, bounds = {}, {}, {}, {}
    stack = [(g.start, opt.route, False)]
    while stack:
        node, route, back = stack.pop()
        f = node.frame
        history = f.state.history
        a = route.policy.move
        if type(a) is not Wave:
            if a != route.frozen.returned or node.possible != route.possible:
                raise Denied("STALE_FREEZE")
            sizes = route.audit_size
            due = sum(n * p for n, p in zip(sizes, t.fees, strict=True))
            extra = max(0, due - budget.hold)
            bounds[route] = tuple(extra if "audit" in names else 0 for names in axes)
            steps[history] = (f, Stop(f.finish(a), "ISSUANCE_FREEZE"))
            leaves[history] = _Leaf(route.frozen, sizes, tuple(law.rows[i] for i in node.possible))
            continue
        cells = g.children(node, a)
        if not back:
            if not cells or cells.keys() != route.children.keys():
                raise Denied("STALE_SUPPORT")
            stack.append((node, route, True))
            stack.extend((child, route.children[z], False) for z, child in cells.items())
            continue
        bounds[route] = tuple(
            max(budget.charge(z.bill, names) + bounds[ch][i] for z, ch in route.children.items())
            for i, names in enumerate(axes)
        )
        first = g.board.quote(f, a)
        steps[history] = (f, Send(a, "ISSUANCE"))
        permits[history] = Permit(first, bounds[route], release_for(f, first), frozenset(cells))
    visible = MappingProxyType(steps)

    def choose(frame):
        here = visible.get(frame.state.history)
        if here is None or here[0] != frame:
            raise Denied("STALE_FRAME")
        return here[1]

    return _Route(Program("T100", choose), MappingProxyType(permits), MappingProxyType(leaves))


# Keep the authorized audit schedule and support private to this execution API.
_LIVE = WeakKeyDictionary()


def solve(graph, terms, goal, *, law, restricted=False, objective="cost"):
    """Exactly optimize over a full graph or an explicitly requested prefix sublanguage."""
    if type(restricted) is not bool or type(goal) is not Goal:
        raise ValueError("supply review.Goal and a boolean scope choice")
    if type(graph) is not Graph:
        raise TypeError("use engine.graph.Graph")
    if not restricted and (not graph.complete or graph.missing):
        raise Missing("B2 disclose incomplete search or missing actions with restricted=True")
    h = graph.h
    if objective not in ("cost", "issued", "valid"):
        raise ValueError("choose cost, issued or valid")
    if (goal.weights != "worst" and len(goal.weights) != h) or any(
        v and len(v) != h for v in (goal.utility, goal.issued, goal.valid)
    ):
        raise ValueError("one threshold per model")
    kernel = _Kernel(graph, terms, law)
    menu, stats = kernel._menu(goal.mandatory)

    def empty(status):
        return Plan(
            status, graph.scope, None, (), (), (), (), (), stats.states, len(menu), objective, None
        )

    if not menu:
        if goal.mandatory and kernel._menu(False)[0]:
            return empty("CERTIFICATE_CONFLICT")
        return empty("HARD_INFEASIBLE")
    # T90's final block is a benefit. Reuse the very same master with the desired
    # positive probability block instead of savings. All promises stay in place.
    j = {"cost": 3, "issued": 1, "valid": 2}[objective] * h
    projected = {Option(o.values[: 3 * h] + o.values[j : j + h], o.route): o for o in menu}
    negative, winning = _best(goal, projected, h)
    if not winning:
        return empty("PROMISE_CONFLICT")
    chosen = tuple((w, projected[o]) for w, o in winning)
    routes = tuple(_compile(graph, terms, law, opt) for w, opt in chosen)
    parts = tuple((w, r.program) for (w, opt), r in zip(chosen, routes, strict=True))
    values = tuple(sum(w * opt.values[j] for w, opt in chosen) for j in range(4 * h))
    prices = tuple(-v for v in values[3 * h :])
    cost = max(prices) if goal.weights == "worst" else dot(goal.weights, prices)
    plan = Plan(
        "OPTIMAL",
        graph.scope,
        cost,
        values[:h],
        values[h : 2 * h],
        values[2 * h : 3 * h],
        prices,
        parts,
        stats.states,
        len(menu),
        objective,
        negative if objective == "cost" else -negative,
    )
    _LIVE[plan] = (graph.board, terms, routes)
    return plan


@dataclass(frozen=True)
class AuditTicket:
    scope: str
    protocol: str
    version: str
    turn: int
    request: Request
    inside: bool
    reserve: int
    frozen: Frozen


@dataclass(frozen=True)
class AuditReceipt:
    ticket: AuditTicket
    bit: int | None
    fee: int


@dataclass(frozen=True)
class Result:
    status: str
    reason: str
    outcome: Outcome
    report: object
    records: tuple
    spent: Bill | None

    @property
    def overspent(self):
        if self.spent is None:
            return None
        b = self.outcome.frame.contract.query.budget
        return self.outcome.probe_excess or any(
            b.charge(self.spent, names) > cap for names, cap in b.rows()
        )


def _needs_rng(n):
    raise Denied("INDEPENDENT_UNIFORM_DRAW_REQUIRED")


def _review(board, x, t, sizes, review, randbelow, support):
    if type(x) is not Outcome or x.status != "FROZEN" or x.final is None:
        raise Denied("FREEZE_REQUIRED")
    f = x.frame
    if board.contract != f.contract or any(r.ticket.version != board.version for r in x.records):
        raise Denied("FOREIGN_SCOPE")
    keys = _keys(f, t)
    frozen = x.final
    inside = set(frozen.returned)
    denied = set(frozen.blocked) | {i for i, _ in frozen.known}
    pool = set(range(frozen.size)) - denied
    if pool != {i for i, k in keys.items() if k not in f.state.paid}:
        raise Denied("AUDIT_ELIGIBILITY_CHANGED")
    sizes = tuple(map(count, ordered(sizes)))
    if len(sizes) != 2 or any(
        n > layer[2] for n, layer in zip(sizes, frozen.strata(), strict=True)
    ):
        raise ValueError("ineligible audit sizes")
    strata = frozen.strata()
    if (
        frozen.loss(*(row[0] for row in strata)) > t.epsilon
        or frozen.loss(*(sum(row) for row in strata)) <= t.epsilon
    ):
        sizes = (0, 0)
    looks = (Look(*sizes, t.delta),) if sum(sizes) else ()
    budget = f.contract.query.budget
    due = sum(n * p for n, p in zip(sizes, t.fees, strict=True))
    after = x.spent.add(Bill(audit=due))
    if any(budget.charge(after, names) > cap for names, cap in budget.rows()):
        raise Denied("AUDIT_CAP")
    if looks and (not callable(review) or not callable(randbelow)):
        raise Denied("AUDIT_BACKEND_AND_UNIFORM_DRAWS_REQUIRED")
    compatible = support
    positions = {i: j for j, i in enumerate(t.ids)}
    records = []
    fault = None

    def quote(i):
        if fault:
            raise Denied(fault)
        return t.fees[int(i not in inside)]

    def read(i):
        nonlocal compatible, fault
        req = f.spec[keys[i]]
        ticket = AuditTicket(
            f.contract.domain.identity,
            f.contract.protocol,
            board.version,
            len(records),
            req,
            i in inside,
            quote(i),
            frozen,
        )
        try:
            z = review(ticket)
        except (RuntimeError, OSError, ValueError, Denied, EOFError, StopIteration) as e:
            z = ("TRANSPORT_ERROR", type(e).__name__)
        records.append((ticket, z))
        if type(getattr(z, "fee", None)) is not int or z.fee < 0:
            raise Denied("UNKNOWN_AUDIT_CHARGE")
        if type(z) is not AuditReceipt or z.ticket is not ticket or not _label(z.bit):
            fault = "BAD_AUDIT_RECEIPT"
        elif z.fee != ticket.reserve:
            fault = "AUDIT_PRICE_CHANGED"
        elif compatible is not None:
            compatible = tuple(row for row in compatible if row[positions[i]] == z.bit)
            if not compatible:
                fault = "UNSUPPORTED_AUDIT_TRAJECTORY"
        # T81 records any typed payment before validating its amount and outcome.
        # A marked fault blocks the next purchase and invalidates the entire report.
        return getattr(z, "bit", None), z.fee

    def draw(n):
        if fault:
            raise Denied(fault)
        try:
            return randbelow(n)
        except (RuntimeError, OSError, EOFError, StopIteration) as error:
            raise Denied("BAD_AUDIT_DRAW") from error

    try:
        audit = x.audit(
            looks,
            epsilon=t.epsilon,
            delta=t.delta,
            reserve=quote,
            observe=read,
            randbelow=draw,
        )
    except (Denied, ValueError) as error:
        fault = fault or str(error) or "INVALID_AUDIT_RESPONSE"
    if fault:
        spent = None if fault == "UNKNOWN_AUDIT_CHARGE" else x.spent.add(Bill(audit=x.audit_spent))
        return Result("SUPPORT_FAILURE", fault, x, None, tuple(records), spent)
    return Result(
        audit.status, audit.reason, x, audit, tuple(records), x.spent.add(Bill(audit=x.audit_spent))
    )


def report(board, outcome, terms, sizes, *, review=None, randbelow=None):
    """Separate frozen report only. No model, no ex ante issue-rate assertion."""
    return _review(board, outcome, terms, sizes, review, randbelow, None)


def dispatch(plan, observe, *, review=None, randbelow=None):
    """Draw the approved conditional program, run T95, then use its single audit account."""
    if type(plan) is not Plan or plan not in _LIVE:
        raise Illegal("no approved issuance plan")
    board, terms, routes = _LIVE[plan]
    if any(sum(leaf.sizes) for r in routes for leaf in r.leaves.values()) and (
        not callable(review) or not callable(randbelow)
    ):
        raise Denied("AUDIT_BACKEND_AND_UNIFORM_DRAWS_REQUIRED")
    den = lcm(*(w.denominator for w, p in plan.parts))
    draw = 0 if den == 1 else count((randbelow or _needs_rng)(den))
    if draw >= den:
        raise ValueError("invalid program draw")
    for (w, p), route in zip(plan.parts, routes, strict=True):
        draw -= int(w * den)
        if draw < 0:
            selected = route
            break
    else:
        raise Illegal("invalid program weights")

    def decide(f):
        return selected.program(f), selected.permits.get(f.state.history)

    outcome = _play(board, decide, observe, terms.ids)
    if outcome.status != "FROZEN":
        return Result(outcome.status, outcome.reason, outcome, None, (), outcome.spent)
    leaf = selected.leaves[outcome.frame.state.history]
    if leaf.snapshot != outcome.final:
        raise Denied("CHANGED_FREEZE")
    return _review(board, outcome, terms, leaf.sizes, review, randbelow, leaf.support)
