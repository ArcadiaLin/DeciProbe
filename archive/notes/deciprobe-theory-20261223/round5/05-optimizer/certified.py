"""T115. Direct batches and ordered disjoint gates with simultaneous upper bounds."""

from dataclasses import dataclass
from fractions import Fraction as F
from types import MappingProxyType

from physical import Bill, Missing, Wave, exact

from . import gate_data, tiling, trigger
from .cohorts import Pooled
from .contract import Denied
from .graph import unrestricted


@dataclass(frozen=True)
class Certified:
    """Minimize a conservative expected charge certificate with ex ante placement.

    stationary=True guarantees one potential reference verdict per item across
    batch shapes, singleton confirmations and every history, including a gate on
    that same group. Each wave keeps its quoted tariff after any allowed prefix.
    Disjoint waves preserve potential gate responses. This requires external
    evidence since an execution observes only the selected route.
    """

    epsilon: F
    randomize: bool
    stationary: bool
    calibration: gate_data.Calibration | Pooled | None
    feedback: bool = False  # paired neighboring segments, in either visit order

    def __post_init__(self):
        if (
            exact(self.epsilon) < 0
            or type(self.randomize) is not bool
            or type(self.stationary) is not bool
            or type(self.feedback) is not bool
            or self.calibration is not None
            and type(self.calibration) not in (gate_data.Calibration, Pooled)
        ):
            raise ValueError(
                "declare a nonnegative loss budget, lottery, stationarity and calibration"
            )


@dataclass(frozen=True)
class Action:
    wave: Wave
    price: int


@dataclass(frozen=True)
class Segment:
    edge: tiling.Edge
    first: Action
    full: tuple[Action, ...]  # reference completion, or the batch itself for S0
    singles: tuple[tuple[int, Action], ...]  # at most one of these for an S2 witness
    bound: gate_data.Bound | None
    switch: "Switch | None" = None

    def branch(self, frame, raw):
        req = frame.spec[self.first.wave.keys[0]]
        owed = self.first.wave.gates[0].expand(req.kind, req.ids, raw)
        if not owed:
            return ()
        if owed == req.ids:
            return self.full
        return (dict(self.singles)[owed[0]],)


@dataclass(frozen=True)
class Switch:
    lead: Segment
    follow: Segment
    rule: trigger.Threshold


def _pair(lead, follow, tag):
    if (
        lead.bound is None
        or follow.bound is None
        or not (lead.edge.end == follow.edge.start or follow.edge.end == lead.edge.start)
    ):
        raise Denied("NOT_ADJACENT_GATES")
    first = min(lead.edge.start, follow.edge.start)
    end = max(lead.edge.end, follow.edge.end)
    fees = (0, sum(a.price for a in lead.full), *(a.price for _, a in lead.singles))
    loss = lead.edge.loss + follow.edge.loss
    for rule in trigger.thresholds(
        lead.first.price,
        fees,
        lead.bound.fallback,
        follow.first.price,
        sum(a.price for a in follow.full),
        follow.edge.hold - follow.first.price,
        follow.bound.fallback,
    ):
        e = tiling.Edge(first, end, tag(rule.cutoff), rule.hold, rule.cost, loss)
        yield Segment(e, lead.first, lead.full + follow.full, (), None, Switch(lead, follow, rule))


def _conditional(items, cap):
    starts = {}
    stops = {}
    for s in items:
        if s.bound is not None:
            starts.setdefault(s.edge.start, []).append(s)
            stops.setdefault(s.edge.end, []).append(s)
    serial = 0
    for boundary, left in stops.items():
        for a in left:
            for b in starts.get(boundary, ()):
                for lead, follow in ((a, b), (b, a)):
                    serial += 1

                    def name(cutoff, i=serial):
                        return f"pair/{i}/{cutoff}"

                    for step in _pair(lead, follow, name):
                        if step.edge.hold <= cap:
                            yield step


@dataclass(frozen=True)
class Answer:
    board: object
    target: Certified
    language: object
    capacity: int
    choice: tiling.Answer
    direct: int | None
    segments: object
    omitted: tuple
    unavailable: tuple
    snapshot: bool = False

    @property
    def scope(self):
        return (
            self.board.contract.domain.identity,
            "adjacent gate feedback"
            if self.target.feedback
            else "fixed contiguous reference programs",
            self.language.name,
            "direct checkpoint" if self.snapshot else "simultaneous cost and loss certificates",
        )

    @property
    def loss(self):
        c = self.board.contract
        if self.choice.loss is None:
            return None
        return min(self.choice.loss, c.k * (c.query.tp + c.query.fn))

    def execute(self, observe, *, randbelow=None):
        from .certified_run import choose
        from .running import run

        return run(self.board, choose(self, randbelow), observe)

    def session(self, session, randbelow=None):
        from .certified_run import choose
        from .portable import Session

        if type(session) is not Session or session.board is not self.board:
            raise Denied("FOREIGN_SESSION")
        return session.run(choose(self, randbelow))


def _charge(board, frame, wave):
    try:
        return Action(wave, board.quote(frame, wave).exec)
    except Denied as error:
        if error.code == "WAVE_CAP":
            return None
        raise Missing("B2 exact stable prices and registered wave shape required") from error


def _domain(board, target, language):
    c = board.contract
    q = c.query
    b = q.budget
    if not target.stationary:
        raise Missing(
            "B2 need stable gate responses, exact wave prices and reference verdicts "
            "invariant across batch widths and same-group fallback histories"
        )
    if (
        not board.hard
        or not board.closed_menu
        or board.probes
        or b.minimize != ("exec",)
        or b.earmark is not None
        or b.hold
        or q.monitor
        or not c.n
        or q.min_tier > c.ref
        or q.min_score > c.threshold
        or not language.ordered_batch
        or language.permit is not unrestricted
    ):
        raise Missing("B2 need a closed, stationary reference service and eligible reference hits")
    compulsory = set()
    covered = set()
    for clause in c.needs:
        if clause.need != len(clause.scope):
            raise Missing("B2 use finite or linked planning for partial coverage")
        covered.update(clause.scope)
        if clause.kind != "logical":
            compulsory.update(clause.scope)
    if len(covered) != c.n:
        raise Missing("B2 require full logical or stronger coverage")
    f = board.frame()
    keys = tuple(f.singles.get((c.ref, i)) for i in range(c.n))
    if not set(keys) <= f.good.intersection(f.ready):
        raise Missing("B2 guarantee every reference direct request before calibration is useful")
    if "S0" in language.disabled or set(keys).intersection(language.disabled_keys):
        raise Missing("B2 all reference keys must be enabled")
    for k in keys:
        r = f.spec[k]
        if r.account != "exec" or r.needs or r.when or r.exclude:
            raise Missing("B2 reference calls must remain free of dependencies")
    return f, keys, compulsory, min(cap for names, cap in b.rows() if "exec" in names)


def _direct(board, f, keys):
    batches = [[] for _ in keys]
    for start in range(len(keys)):
        for end in range(start + 1, min(len(keys), start + board.width) + 1):
            wave = Wave(keys[start:end])
            if not board.shape(tuple(f.spec[k] for k in wave.keys)):
                continue
            action = _charge(board, f, wave)
            if action:
                edge = tiling.Edge(
                    start, end, f"batch/{start}/{end}", action.price, action.price, 0
                )
                batches[start].append(Segment(edge, action, (action,), (), None))
    return batches


def _partition(batches, start, end):
    """Cheapest direct contiguous tiling. Tie-break by fewer waves, then shorter first."""
    table = {end: (0, 0, None)}
    for i in range(end - 1, start - 1, -1):
        for segment in batches[i]:
            j = segment.edge.end
            if j > end:
                break
            if j not in table:
                continue
            proposal = (table[j][0] + segment.first.price, table[j][1] + 1)
            if i not in table or proposal < table[i][:2]:
                table[i] = (*proposal, segment)
    if start not in table:
        return None, ()
    route = []
    i = start
    while i < end:
        s = table[i][2]
        route.append(s)
        i = s.edge.end
    return table[start][0], tuple(route)


def _group(board, f, keys, compulsory, language, data, hist, batches, request, gate, tag):
    r = request
    first, end = min(r.ids), max(r.ids) + 1
    if r.tier != f.contract.ref or end - first != len(r.ids):
        return "NOT_CONTIGUOUS_REFERENCE"
    if compulsory.intersection(r.ids):
        return "DIRECT_REQUIRED"
    if not set(r.exclude).issubset(keys[first:end]) or r.needs or r.when:
        return "CROSS_DEPENDENCY"
    wave = Wave((r.key,), (gate,))
    if not language.accepts(f, wave):
        return "DISABLED"
    if not board.shape((r,)):
        return "SHAPE"
    head = _charge(board, f, wave)
    if head is None:
        return "GATE_OVER_CAP"
    full, route = _partition(batches, first, end)
    if full is None:
        return "NO_FULL_FALLBACK"
    singles = []
    if r.kind == "S2":
        # Do not assume the singleton costs less than a fully packed wave.
        for i in r.ids:
            if not batches[i] or batches[i][0].edge.end != i + 1:
                return "NO_SINGLE_CONFIRMATION"
            singles.append((i, batches[i][0].first))
    fees = tuple(a.price for i, a in singles)
    hold = head.price + max((full, *fees))
    if not f.contract.query.budget.fits(Bill(exec=hold)):
        return "HARD_RESERVE"
    if head.price >= full:
        return "DIRECT_DOMINATES"
    c = board.contract
    source = hist.get((r.key, gate))
    k = min(c.k, len(r.ids))
    bound = (
        source.bound(full, fees, k)
        if type(data) is Pooled and source is not None
        else gate_data.bound(data, source, full, fees, k)
    )
    edge = tiling.Edge(
        first, end, tag, hold, head.price + bound.fallback, (c.query.tp + c.query.fn) * bound.missed
    )
    return Segment(edge, head, tuple(p.first for p in route), tuple(singles), bound)


def solve(board, target, language, work, save=lambda x: None):
    f, keys, compulsory, cap = _domain(board, target, language)
    data = target.calibration
    hist = data.bind(board, f) if data is not None else {}
    batches = _direct(board, f, keys)
    n = f.contract.n
    direct, route = _partition(batches, 0, n)
    if direct is None or direct > cap:
        # Replacing every gate by its mandatory all-expand fallback costs no more.
        x = tiling.Answer("HARD_INFEASIBLE", None, None, None, (), 0)
        return Answer(
            board, target, language, cap, x, direct, MappingProxyType({}), (), f.missing_kinds
        )
    if work.cpu_ms is not None:
        parts = ((F(1), tuple(s.edge for s in route)),)
        x = tiling.Answer("FEASIBLE", F(), F(direct), F(), parts, 0)
        safe = MappingProxyType({s.edge.tag: s for s in route})
        save(Answer(board, target, language, cap, x, direct, safe, (), f.missing_kinds, True))

    segments = {s.edge.tag: s for row in batches for s in row}
    omitted = []
    for r in f.spec.values():
        if not r.grouped:
            continue
        for k, gate in enumerate(r.gates):
            tag = f"gate/{k}/{r.key}"
            item = _group(board, f, keys, compulsory, language, data, hist, batches, r, gate, tag)
            if type(item) is str:
                omitted.append((tag, item))
            else:
                segments[tag] = item
    if target.feedback:
        for step in _conditional(tuple(segments.values()), cap):
            segments[step.edge.tag] = step
    q = f.contract.query
    gain = q.tp + q.fn
    eps = target.epsilon if target.epsilon < f.contract.k * gain else n * gain
    x = tiling.solve(
        n,
        tuple(s.edge for s in segments.values()),
        cap,
        eps,
        randomize=target.randomize,
        limit=work.states,
    )
    if not x.parts or x.upper > direct:
        raise ArithmeticError("lost the guaranteed reference path")
    return Answer(
        board,
        target,
        language,
        cap,
        x,
        direct,
        MappingProxyType(segments),
        tuple(omitted),
        f.missing_kinds,
    )
