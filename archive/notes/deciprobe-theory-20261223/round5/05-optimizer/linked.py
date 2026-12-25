"""T112. Disjoint local decision graphs with a shared quota, budget and hidden regime."""

from dataclasses import dataclass
from fractions import Fraction as F
from types import MappingProxyType

from decide import Lottery, _insert, _separate
from optimizer import Demand
from physical import Missing, Wave, count, ordered
from search import Interval, Point

from . import candidates
from .assembly import Serial
from .contract import Contract


@dataclass(frozen=True)
class Linked:
    contract: Contract
    sections: tuple
    independence: str
    labels: tuple
    order: str
    target: Demand
    bins: int | None = None

    def __post_init__(self):
        if type(self.target) is not Demand or self.order not in ("fixed", "free"):
            raise ValueError("declare a finite demand and a section visiting convention")
        labels = ordered(self.labels)
        if (
            not labels
            or any(type(v) is not str or not v.strip() for v in labels)
            or len(set(labels)) != len(labels)
        ):
            raise ValueError("declare distinct, aligned regime names")
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "sections", self.serial().sections)
        if self.bins is not None and not count(self.bins):
            raise ValueError("positive probability grid or exact scores required")

    def serial(self):
        return Serial(self.contract, self.sections, self.independence, F(), self.target.randomize)

    @property
    def capacity(self):
        return self.serial().capacity

    @property
    def scope(self):
        return self.contract.domain.identity

    @property
    def protocol(self):
        return self.contract.protocol


@dataclass(frozen=True, eq=False)
class Route:
    # Enter a stage (int), dispatch a wave, leave a stage (None), select ranks (tuple)
    # or collect confirmed reference hits only ("reference", fixed baseline).
    move: object
    children: object
    hold: int


def _route(move, next_plan=None):
    return Route(
        move,
        MappingProxyType({} if next_plan is None else {None: next_plan}),
        next_plan.hold if next_plan else 0,
    )


def _wave(a, branches):
    hold = max(z.bill.exec + p.hold for z, p in branches.items())
    return Route(a, MappingProxyType(dict(branches)), hold)


def _count_mean(tables, k, h):
    """Convolve local per-law count distributions, clipping the count at K only."""
    means = []
    for j in range(h):
        dist = {0: F(1)}
        for table in tables:
            nxt = {}
            for local, v in table.items():
                if not v[j]:
                    continue
                for total, p in dist.items():
                    key = min(k, total + local)
                    nxt[key] = nxt.get(key, 0) + p * v[j]
            dist = nxt
        if sum(dist.values()) != 1:
            raise ValueError("incomplete section distribution")
        means.append(sum(x * p for x, p in dist.items()))
    return tuple(means)


def _add(v, w):
    return tuple(a + b for a, b in zip(v, w, strict=True))


def _increment(table, index, row):
    table[index] = _add(table[index], row) if index in table else row


class Context:
    def __init__(self, task, work, graphs=None):
        self.task = task
        self.q = task.contract.query
        self.h = len(task.labels)
        self.k = task.contract.k
        self.n = task.contract.n
        self.work = work
        self.graphs = tuple(task.serial()._graphs(work, linked=True)) if graphs is None else graphs
        if any(g.h != self.h for g in self.graphs):
            raise Missing("B2 regime axes must coincide in every section")
        self.offsets = (0,) + tuple(s.end for s in task.sections[:-1])
        self.deficits, self.clauses = candidates.partial(task.contract)
        self.zero = (F(),) * self.h
        tables = []
        for g in self.graphs:
            counts = {}
            for row in g.worlds:
                _increment(counts, sum(row.truth), row.mass)
            tables.append(counts)
        self.mean = _count_mean(tables, self.k, self.h)
        self.goal = task.target.compile(self)
        if type(self.goal) is tuple:
            raise Missing("B2 linked optimization requires explicit weighted or worst criterion")
        self.cap = task.capacity
        self.fast = self.h == 1 and not self.goal.promises
        axes = set(task.target.priorities)
        if self.goal.promises:
            axes.add("utility")
        self.keep = tuple(
            j * self.h + i
            for j, a in enumerate(("utility", "cost", "coverage"))
            if a in axes
            for i in range(self.h)
        )
        self.ordered = tuple(
            ("utility", "cost", "coverage").index(k) for k in task.target.priorities
        )

    def reference_utility(self):
        return tuple(self.q.tp * x for x in self.mean)

    def point(self, v, p):
        # Costs are negated in the DP. Reference false negatives are charged once.
        h = self.h
        return Point(
            tuple(a - self.q.fn * b for a, b in zip(v[:h], self.mean, strict=True)),
            tuple(-x for x in v[h : 2 * h]),
            v[2 * h :],
            p,
            self.zero * 2,
        )

    def optimistic(self):
        ideal = Point(self.reference_utility(), self.zero, (self.n,) * self.h, None, self.zero * 2)
        return tuple(min(row.value(ideal) for row in group) for group in self.goal.levels)

    @property
    def complete(self):
        return all(g.complete for g in self.graphs)


@dataclass(frozen=True)
class _Starter:
    policy: object
    reserve: int
    gains: tuple
    hist: dict
    covered: tuple


def _starter(c, j, p):
    """Prove a local policy feasible and collect the law of eligible reference hits."""
    g = c.graphs[j]
    pending = [(g.start, p)]
    reserve = 0
    counts = {}
    cost = covered = c.zero
    minimum = None
    for s, a in pending:
        if type(a.move) is Wave:
            choices = s.edges[a.move]
            if choices.keys() != a.children.keys():
                raise ValueError("missing continuation on a hard path")
            pending.extend((child, a.children[z]) for z, child in choices.items())
            continue
        f = s.frame
        f.finish(())
        h = sum(f.top[i] == (f.contract.ref, 1) for i in f.eligible)
        _increment(counts, h, s.evidence.mass)
        amount = f.log.spent.exec
        reserve = max(reserve, amount)
        cost = _add(cost, tuple(v * amount for v in s.evidence.mass))
        covered = _add(covered, tuple(v * len(f.coverage[0]) for v in s.evidence.mass))
        left = candidates.update(c.deficits, c.clauses, c.offsets[j], f)
        minimum = left if minimum is None else tuple(map(max, minimum, left))
    earned = tuple(a - b for a, b in zip(c.deficits, minimum, strict=True))
    return _Starter(p, reserve, earned, counts, cost + covered)


def _concatenate(p, after):
    queue = [p]
    for a in queue:
        if type(a.move) is Wave:
            queue.extend(a.children.values())
    mapped = {}
    exit_stage = _route(None, after)
    for a in reversed(queue):
        mapped[a] = (
            _wave(a.move, {z: mapped[x] for z, x in a.children.items()})
            if type(a.move) is Wave
            else exit_stage
        )
    return mapped[p]


def _baseline(c, selected):
    # A single predetermined order with one shared cap and one final reference queue.
    if sum(s.reserve for s in selected) > c.cap:
        return None
    for j, d in enumerate(c.deficits):
        if sum(s.gains[j] for s in selected) < d:
            return None
    mean = _count_mean([s.hist for s in selected], c.k, c.h)
    v = tuple((c.q.tp + c.q.fn) * x for x in mean)
    fees = c.zero * 2
    route = _route("reference")
    for i in reversed(range(len(selected))):
        s = selected[i]
        fees = _add(fees, s.covered)
        route = _route(i, _concatenate(s.policy, route))
    return c.point(v + tuple(-x for x in fees[: c.h]) + fees[c.h :], route)


def baselines(c):
    """Global schedules using installed local programs. Never fill K separately."""
    from search import Policy

    menus = []
    for j, g in enumerate(c.graphs):
        options = {name: _starter(c, j, p.policy) for name, p in g.programs.items()}
        if g.start.frame.can_stop:
            options["/skip"] = _starter(c, j, Policy((), {}))
        if not options:
            return {}
        menus.append(options)
    minimal = tuple(min(m.values(), key=lambda a: a.reserve) for m in menus)
    room = c.cap - sum(s.reserve for s in minimal)
    if room < 0:
        return {}
    out = {}
    simple = _baseline(c, minimal)
    if simple:
        out["least-reserve"] = simple
    labels = dict.fromkeys(name for m in menus for name in m if name != "/skip")
    for name in labels:
        debit = room
        seq = []
        for default, menu in zip(minimal, menus, strict=True):
            x = menu.get(name, default)
            extra = x.reserve - default.reserve
            if extra > debit:
                x = default
            else:
                debit -= extra
            seq.append(x)
        selected = _baseline(c, seq)
        if selected:
            out["reference-prefix/" + name] = selected
    return out


class Cut(Exception):
    pass


@dataclass(frozen=True)
class Key:
    remaining: int
    stage: int
    node: object
    cash: int
    need: tuple
    pool: tuple


@dataclass(frozen=True)
class Arc:
    move: object
    children: tuple


@dataclass(frozen=True)
class V:
    scores: tuple
    plan: object


class Frontier:
    """Keep concrete witnesses, including separate continuations for distinct prefixes."""

    def __init__(self, dp):
        self.dp = dp
        self.options = []

    def insert(self, v):
        dp = self.dp
        dp.generated += 1
        if dp.c.work.profiles is not None and dp.generated > dp.c.work.profiles:
            raise Cut
        if dp.c.fast:

            def order(value):
                return tuple(value.scores[i] for i in dp.c.ordered)

            if not self.options or order(v) > order(self.options[0]):
                self.options = [v]
            dp.peak = max(dp.peak, 1)
            return

        def dominates(a, b):
            return all(a.scores[i] >= b.scores[i] for i in dp.c.keep)

        if any(dominates(w, v) for w in self.options):
            return
        self.options = [w for w in self.options if not dominates(v, w)]
        self.options.append(v)
        dp.peak = max(dp.peak, len(self.options))


class DP:
    def __init__(self, c):
        self.c = c
        self.generated = self.peak = self.queue = self.edges = 0
        self.arcs = {}
        self.root = Key((1 << len(c.graphs)) - 1, -1, None, c.cap, c.deficits, ())
        self.zero = c.zero * 3
        self.minimum = []
        for graph in c.graphs:
            need = {}
            for s in reversed(graph.nodes):
                low = 0 if s.frame.can_stop else None
                for outcomes in s.edges.values():
                    if all(need[t] is not None for t in outcomes.values()):
                        reserve = max(z.bill.exec + need[t] for z, t in outcomes.items())
                        if low is None or reserve < low:
                            low = reserve
                need[s] = low
            self.minimum.append(need)

    def possible(self, k):
        # Relax partial clauses. The hard support admits successive worst outcomes.
        cap = 0
        possible = [0] * len(k.need)
        todo = k.remaining
        while todo:
            j = (todo & -todo).bit_length() - 1
            todo ^= 1 << j
            graph = self.c.graphs[j]
            h = self.minimum[j][k.node if j == k.stage else graph.start]
            if h is None:
                return False
            cap += h
            for i, (_, scope) in enumerate(self.c.clauses):
                if k.need[i]:
                    start = self.c.offsets[j]
                    possible[i] += sum(x + start in scope for x in range(graph.n))
        return cap <= k.cash and all(a >= b for a, b in zip(possible, k.need, strict=True))

    def actions(self, k):
        if not self.possible(k):
            return
        if k.stage < 0:
            todo = k.remaining
            while todo:
                j = (todo & -todo).bit_length() - 1
                todo ^= 1 << j
                yield Arc(
                    j,
                    ((None, Key(k.remaining, j, self.c.graphs[j].start, k.cash, k.need, k.pool)),),
                )
                if self.c.task.order == "fixed":
                    break
            return
        j = k.stage
        s = k.node
        if s.frame.can_stop:
            offset = self.c.offsets[j]
            need = candidates.update(k.need, self.c.clauses, offset, s.frame)
            added = candidates.entries(self.c.graphs[j], s, offset, self.c.task.bins)
            retained = candidates.retain(tuple((v, None) for v in k.pool) + added, self.c.k)
            pool = tuple(v for v, i in retained)
            self.queue = max(self.queue, len(pool))
            yield Arc(None, ((None, Key(k.remaining ^ (1 << j), -1, None, k.cash, need, pool)),))
        for a, children in s.edges.items():
            if any(z.bill.exec > k.cash for z in children):
                continue
            cells = tuple(
                (z, Key(k.remaining, j, t, k.cash - z.bill.exec, k.need, k.pool))
                for z, t in children.items()
            )
            yield Arc(a, cells)

    def build(self):
        order = [self.root]
        done = {self.root}
        for key in order:
            if self.c.work.states is not None and len(done) > self.c.work.states:
                raise Cut
            arcs = []
            for arc in self.actions(key):
                for _, child in arc.children:
                    if child not in done:
                        if self.c.work.states is not None and len(done) >= self.c.work.states:
                            raise Cut
                        done.add(child)
                        order.append(child)
                    self.edges += 1
                arcs.append(arc)
            self.arcs[key] = tuple(arcs)
        self.order = sorted(
            order,
            key=lambda k: (
                -k.remaining.bit_count(),
                -1 if k.stage < 0 else len(k.node.frame.state.history),
            ),
        )

    def final(self, k):
        if any(k.need):
            return ()
        if self.c.h == 1:
            take = tuple(range(min(self.c.k, len(k.pool))))
            val = sum((k.pool[i][0] for i in take), F())
            return (V((val, F(), F()), _route(take)),)
        lists = [Frontier(self)]
        lists[0].insert(V(self.zero, ()))
        for i, vector in enumerate(k.pool):
            if len(lists) <= self.c.k:
                lists.append(Frontier(self))
            for a in range(len(lists) - 1, 0, -1):
                for v in lists[a - 1].options:
                    lists[a].insert(V(_add(v.scores, vector + self.c.zero * 2), v.plan + (i,)))
        out = Frontier(self)
        for ls in lists:
            for v in ls.options:
                out.insert(V(v.scores, _route(v.plan)))
        return out.options

    def wave(self, key, arc, table, out):
        if any(not table[t] for z, t in arc.children):
            return
        # A zero-mass outcome requires an executable continuation too.
        current = [V(self.zero, ())]
        h = self.c.h
        for z, child in arc.children:
            mass = key.node.evidence.mass
            intensity = tuple(
                m / a if a else F() for m, a in zip(child.node.evidence.mass, mass, strict=True)
            )
            nxt = Frontier(self)
            for v in table[child]:
                costs = (
                    v.scores[:h]
                    + tuple(b - z.bill.exec for b in v.scores[h : 2 * h])
                    + v.scores[2 * h :]
                )
                gain = tuple(b * y for b, y in zip(costs, intensity * 3, strict=True))
                for x in current:
                    nxt.insert(V(_add(x.scores, gain), x.plan + ((z, v.plan),)))
            current = nxt.options
        for v in current:
            out.insert(V(v.scores, _wave(arc.move, dict(v.plan))))

    def solve(self):
        self.build()
        table = {}
        for key in reversed(self.order):
            if not key.remaining:
                table[key] = self.final(key)
                continue
            frontier = Frontier(self)
            for arc in self.arcs[key]:
                if type(arc.move) is Wave:
                    self.wave(key, arc, table, frontier)
                else:
                    child = arc.children[0][1]
                    count_here = len(key.node.frame.coverage[0]) if arc.move is None else 0
                    delta = self.c.zero * 2 + (count_here,) * self.c.h
                    for v in table[child]:
                        frontier.insert(V(_add(v.scores, delta), _route(arc.move, v.plan)))
            table[key] = frontier.options
        return tuple(self.c.point(v.scores, v.plan) for v in table[self.root])


@dataclass(frozen=True)
class Answer:
    context: Context
    status: str
    plan: Lottery | None
    scores: tuple
    upper: object
    baseline: tuple | None
    stats: tuple
    complete: bool
    error: F
    note: str

    @property
    def task(self):
        return self.context.task

    @property
    def scope(self):
        return (
            self.context.task.scope,
            self.context.task.order,
            tuple(
                (s.identity, g.scope)
                for s, g in zip(self.context.task.sections, self.context.graphs, strict=True)
            ),
            "ALL" if self.complete else "BOUNDED",
        )

    def execute(self, observe, *, randbelow=None):
        from .linked_run import execute

        return execute(self, observe, randbelow=randbelow)


def _scores(plan, goal):
    return tuple(plan.score(group) for group in goal.levels) if plan else ()


def _best(c, named):
    candidates = []
    for name, x in named.items():
        plan = Lottery(((F(1), x),))
        if all(plan.value(r) >= 0 for r in c.goal.promises):
            candidates.append((name, _scores(plan, c.goal)))
    return max(candidates, key=lambda y: y[1], default=None)


def _opt(c, points, remaining, *, slack=None):
    """Optimize over a feasible finite frontier. Only relax the primary for an upper bound."""
    from decide import Row

    levels = c.goal.levels
    promises = c.goal.promises
    if slack is not None:
        promises = tuple(Row(r.price, r.target - slack * sum(r.price.gain)) for r in promises)
        levels = levels[:1]
    if not points:
        return "HARD_INFEASIBLE", None, 0
    if (
        not c.goal.randomize
        or c.fast
        or (not promises and len(levels) == 1 and len(levels[0]) == 1)
    ):
        eligible = (p for p in points if all(r.value(p) >= 0 for r in promises))
        best = max(
            eligible,
            key=lambda p: tuple(min(r.value(p) for r in group) for group in levels),
            default=None,
        )
        if best is None:
            return "PROMISE_CONFLICT", None, 0
        return "OPTIMAL", Lottery(((F(1), best),)), 0

    def pricing(rule, seed, remaining):
        best = max(points, key=rule.score)
        val = rule.score(best)
        return Interval(best, val, val), len(points)

    # Start with up to one feasible column and one cheap candidate.
    columns = {}
    _insert(columns, points[0])
    for p in points:
        if all(r.value(p) >= 0 for r in promises):
            _insert(columns, p)
            break
    x = _separate(levels, promises, True, columns, remaining, None, pricing)
    return x.status, x.plan, x.calls


def _answer(c, named, baseline, dp=None, front=None, *, checkpoint=False):
    complete = front is not None and c.complete
    q = c.q
    error = c.k * (F(q.tp) + q.fp + q.fn) / c.task.bins if c.task.bins else F()
    hi = c.optimistic()[0]
    points = tuple(named.values()) + (front or ())
    limit = 0 if checkpoint else c.work.calls
    status, plan, calls = _opt(c, points, limit)
    scores = _scores(plan, c.goal)
    if baseline and (not scores or baseline[1] >= scores):
        plan = Lottery(((F(1), named[baseline[0]]),))
        scores = baseline[1]

    reason = (
        "exact registered section language" if complete else "partial stages or planning cutoff"
    )
    if not complete:
        if plan:
            status = "FEASIBLE"
        else:
            status = "MISSING" if any(g.missing for g in c.graphs) else "UNRESOLVED"
    elif status == "HARD_INFEASIBLE":
        hi = None
    elif error:
        available = None if limit is None else limit - calls
        relaxed, optimistic, extra = _opt(c, points, available, slack=error)
        calls += extra
        reason = "conservative terminal scores and relaxed utility promises"
        if relaxed == "OPTIMAL":
            allowance = error if c.task.target.priorities[0] == "utility" else F()
            hi = min(hi, _scores(optimistic, c.goal)[0] + allowance)
        if relaxed == "PROMISE_CONFLICT":
            if plan:
                raise ArithmeticError("relaxed problem cannot exclude a feasible plan")
            status = "PROMISE_CONFLICT"
        else:
            status = "FEASIBLE" if plan else "UNRESOLVED"
    elif status == "OPTIMAL":
        hi = scores[0]
    if plan and scores[0] > hi:
        raise ArithmeticError("linked value exceeds the relaxation")
    if plan and len(c.goal.levels) == 1 and scores[0] == hi:
        status = "OPTIMAL"
    if plan and status not in ("OPTIMAL", "FEASIBLE"):
        status = "FEASIBLE"
    stats = (len(dp.arcs), dp.edges, dp.generated, dp.peak, dp.queue) if dp else (0,) * 5
    stats += (calls, len(front or ()), len(named))
    return Answer(c, status, plan, scores, hi, baseline, stats, complete, error, reason)


def solve(task, work, save=lambda x: None):
    c = Context(task, work)
    named = baselines(c)
    best = _best(c, named)
    if work.states == 0 or work.profiles == 0:
        return _answer(c, named, best)
    if work.cpu_ms is not None and best:
        saved = Context(task, work, tuple(g.checkpoint() for g in c.graphs))
        # A checkpoint retains the already verified pure program. It consumes
        # no additional pricing calls and never depends on the growing graphs.
        save(_answer(saved, {best[0]: named[best[0]]}, best, checkpoint=True))
    for g in c.graphs:
        g.grow(states=work.states, offers=work.offers)
    dp = DP(c)
    try:
        front = dp.solve()
    except Cut:
        front = None
    return _answer(c, named, best, dp, front)
