"""T93. Minimal linear statistical inputs for evaluating a fixed physical language.

The rank computation uses all hard paths. Unknown frequencies may be on these
paths' underlying world rows, or on explicitly supplied generator laws.
"""

from dataclasses import dataclass, field, replace
from fractions import Fraction as F
from math import lcm

from physical import Missing, Query, Space, dot, exact, ordered
from robust import _master
from search import Policy, _drive, evaluate

_METRICS = ("utility", "loss", "cost", "coverage", "now", "late")


def _vector(v, n):
    xs = tuple(map(exact, ordered(v)))
    if len(xs) != n:
        raise ValueError("one coefficient per coordinate required")
    return xs


def _sub(x, y):
    return tuple(a - b for a, b in zip(x, y, strict=True))


def _eye(n, i):
    return tuple(F(i == j) for j in range(n))


class _Span:
    """Ordered pivot elimination, keeping the original economic witnesses separately."""

    def __init__(self):
        self.rows = []

    def add(self, values):
        row = tuple(map(F, values))
        for j, u in self.rows:
            if a := row[j]:
                row = tuple(b - a * c for b, c in zip(row, u, strict=True))
        for j, x in enumerate(row):
            if x:
                self.rows.append((j, tuple(v / x for v in row)))
                return True
        return False


@dataclass(frozen=True)
class Source:
    metric: str
    vector: tuple
    left: Policy
    right: Policy | None


@dataclass(frozen=True)
class _Frame:
    vector: tuple
    plan: Policy
    differences: tuple


def _scan(p, metrics, components):
    size = p.h if components else len(p.worlds)
    visited = branches = peak = 0

    def value(s, answer):
        logical = len(p.evidence(s.log)[0][0])
        amount = p.q.budget.cost(s.log.spent)
        out = [[F(0)] * size for metric in metrics]
        for i in s.possible:
            w = p.worlds[i]
            u = p.q.utility(w.truth, answer)
            available = p.q.tp * min(p.k, sum(w.truth))
            scalars = dict(
                zip(
                    _METRICS,
                    (
                        u,
                        available - u,
                        amount,
                        logical,
                        int(s.log.activation == 1),
                        int(s.log.activation == 2),
                    ),
                    strict=True,
                )
            )
            for row, k in zip(out, metrics, strict=True):
                if components:
                    for j, m in enumerate(w.mass):
                        row[j] += m * scalars[k]
                else:
                    row[i] = F(scalars[k])
        return tuple(map(tuple, out))

    def visit(s):
        nonlocal visited, branches, peak
        visited += 1
        basis = _Span()
        sources = []
        origin = plan = None

        def add(metric, v, left, right):
            if len(sources) < size and basis.add(v):
                sources.append(Source(metric, v, left, right))

        def include(candidate, z):
            nonlocal origin, plan
            if origin is None:
                origin, plan = z, candidate
                return
            for metric, a, b in zip(metrics, z, origin, strict=True):
                add(metric, _sub(a, b), candidate, plan)

        if p.stop(s):
            include(Policy((), {}), value(s, ()))
            if p.k:
                for i in sorted(p.evidence(s.log)[1]):
                    include(Policy((i,), {}), value(s, (i,)))
        for wave in p.waves(s):
            if len(sources) == size:
                break
            cells = p.children(s, wave)
            if not cells:
                continue
            children = {}
            for receipt, t in cells.items():
                branches += 1
                child = yield t
                if child is None:
                    break
                children[receipt] = child
            else:
                default = {z: c.plan for z, c in children.items()}
                v = tuple(
                    tuple(map(sum, zip(*vs, strict=True)))
                    for vs in zip(*(c.vector for c in children.values()), strict=True)
                )
                include(Policy(wave, default), v)
                for z, c in children.items():
                    for item in c.differences:
                        if len(sources) == size:
                            break
                        add(
                            item.metric,
                            item.vector,
                            Policy(wave, {**default, z: item.left}),
                            Policy(wave, {**default, z: item.right}),
                        )
        if origin is None:
            return None
        peak = max(peak, len(sources))
        return _Frame(origin, plan, tuple(sources))

    frame = _drive(visit, p.start)
    return frame, visited, branches, peak


def _fit(n, features, values, lower=None):
    """Any simplex solution. Positive lower bounds are optional, only for face detection."""
    columns = {}
    if not features and not lower:
        return _eye(n, 0)
    targets = values + tuple(-x for x in values)
    if lower:
        j, bound = lower
        targets += (bound,)
    for i in range(n):
        a = tuple(row[i] for row in features)
        x = a + tuple(-v for v in a)
        if lower:
            x += (F(i == j),)
        columns.setdefault(x, i)
    attained, parts, _ = _master(targets, columns)
    if any(u < v for u, v in zip(attained, targets, strict=True)):
        return None
    mu = [F(0)] * n
    for w, i in parts:
        mu[i] += w
    assert sum(mu) == 1 and min(mu) >= 0 and tuple(dot(row, mu) for row in features) == values
    return tuple(mu)


def _support(n, features, values):
    """Every coordinate positive at any feasible vertex is at least 1/bound."""
    first = _fit(n, features, values)
    if first is None:
        raise ValueError("inconsistent empirical constraints")
    bound = n
    for row, b in zip(features, values, strict=True):
        den = lcm(b.denominator, *(x.denominator for x in row))
        bound *= max(1, sum(abs(int(x * den)) for x in row))
    return tuple(
        i
        for i, m in enumerate(first)
        if m or _fit(n, features, values, (i, F(1, bound))) is not None
    )


@dataclass(frozen=True)
class Analysis:
    problem: Space = field(repr=False)
    metrics: tuple
    mode: str
    components: bool
    known: tuple
    measured: tuple | None
    support: tuple
    anchor: Policy
    sources: tuple
    states: int
    branches: int
    peak: int

    @property
    def required(self):
        return len(self.sources)

    @property
    def extra(self):
        return tuple(x.vector for x in self.sources)

    def representative(self, *, measured=None, additions=()):
        """A computational completion only. Never identify it with the actual unknown law."""
        values = self.measured if measured is None else _vector(measured, len(self.known))
        if values is None:
            if self.known:
                raise Missing("supply known feature expectations")
            values = ()
        if self.measured is not None and values != self.measured:
            raise ValueError("changed known values can change the feasible support")
        extra = _vector(additions, self.required)
        p = self.problem
        n = p.h if self.components else len(p.worlds)
        v = _fit(n, self.known + self.extra, values + extra)
        if v is None:
            raise ValueError("contradictory moments")
        return v


def analyze(p, metrics=("utility",), *, mode="contrast", known=(), measured=None, components=False):
    """Compute a basis and original policies witnessing its coordinates.

    If measured is omitted, rank is minimal for any compatible mean vector
    admitting a strictly positive solution. Otherwise detect the active face.
    """
    if type(p) is not Space or type(p.q) is not Query or type(components) is not bool:
        raise TypeError("expected T66 and a Boolean coordinate choice")
    metrics = ordered(metrics)
    if mode not in ("contrast", "absolute") or not metrics or not set(metrics) <= set(_METRICS):
        raise ValueError("unrecognized metrics or mode")
    n = p.h if components else len(p.worlds)
    features = tuple(_vector(a, n) for a in ordered(known))
    measured = None if measured is None else _vector(measured, len(features))
    support = tuple(range(n)) if measured is None else _support(n, features, measured)
    frame, visited, branches, peak = _scan(p, metrics, components)
    if frame is None:
        return None
    basis = _Span()
    basis.add((1,) * n)
    for a in features:
        basis.add(a)
    active = set(support)
    for i in range(n):
        if i not in active:
            basis.add(_eye(n, i))
    candidates = list(frame.differences)
    if mode == "absolute":
        candidates.extend(
            Source(m, z, frame.plan, None) for m, z in zip(metrics, frame.vector, strict=True)
        )
    sources = tuple(item for item in candidates if basis.add(item.vector))
    return Analysis(
        p,
        metrics,
        mode,
        components,
        features,
        measured,
        support,
        frame.plan,
        sources,
        visited,
        branches,
        peak,
    )


@dataclass(frozen=True)
class Identified:
    """Report only objective levels invariant across compatible distributions."""

    status: str
    names: tuple
    fixed: tuple
    lower: F | None
    upper: F | None
    _decision: object = field(repr=False)

    @property
    def ready(self):
        return self._decision.plan is not None

    def execute(self, *, observe, randbelow, propose=None, auditable=()):
        # A computational completion is not a law for hypothesis testing.
        return self._decision.execute(
            observe=observe, randbelow=randbelow, propose=propose, auditable=auditable
        )


def select(
    analysis, demand, *, measured=None, additions=(), baselines=(), calls=None, expansions=None
):
    """Solve for a plan common to all laws fitting the supplied equalities.

    In contrast mode, values are differences from one legal anchor policy.
    The representative is not an estimate of conditional probabilities.
    """
    from decide import Row
    from optimizer import Demand, choose
    from runtime import Intent

    if type(demand) is not Demand or demand.risk != "hull":
        raise ValueError("explicit common optimality over all compatible laws required")
    a = analysis
    metrics = set(a.metrics)
    if not set(demand.priorities) <= metrics:
        raise Missing("include all objective metrics in analyze")
    if demand.floor is not None and (a.mode != "absolute" or "utility" not in metrics):
        raise Missing("an absolute floor needs utility levels")
    if demand.epsilon is not None and (a.mode != "absolute" or "loss" not in metrics):
        raise Missing("a relative promise needs loss levels")
    mu = a.representative(measured=measured, additions=additions)
    p = a.problem
    worlds = tuple(
        replace(w, mass=(dot(w.mass, mu) if a.components else mu[i],))
        for i, w in enumerate(p.worlds)
    )
    model = Space(p.q, p.device, p.spec.values(), worlds)
    (goal,) = demand.compile(model)
    labels = tuple("negative_cost" if k == "cost" else k for k in demand.priorities)
    origin = evaluate(model, a.anchor)
    if a.mode == "contrast":
        levels = tuple(
            tuple(Row(r.price, r.price.score(origin)) for r in group) for group in goal.levels
        )
        goal = Intent(levels, goal.promises, demand.randomize)
        labels = tuple("change_in_" + name for name in labels)
    # A hard-legal seed already exists. A quality promise may disqualify it.
    seeds = tuple(baselines)
    if calls is not None or expansions is not None:
        seeds += (origin.policy,)
    answer = choose(model, goal, baselines=seeds, calls=calls, expansions=expansions)
    proof = answer.proof
    return Identified(answer.status, labels, proof.fixed, proof.lower, proof.upper, answer)


def _bits(n, cap):
    from itertools import product

    from physical import Bill, Budget, Device, Request, World

    requests = [Request(str(i), "S0", (i,)) for i in range(n)]
    rows = [
        World((F(1, 2**n),), y, {a.key: (y[a.ids[0]],) for a in requests})
        for y in product((0, 1), repeat=n)
    ]
    # Test masses are unused in hard-row coordinates.
    return Space(
        Query(Budget(Bill(exec=cap)), 1, min_score=1, fn=1),
        Device(0, complete=True),
        requests,
        rows,
    )


def _check():
    from itertools import product
    from math import comb

    from optimizer import Demand
    from physical_check import requires

    for n in range(1, 6):
        ranks = []
        for budget in range(n + 1):
            problem = _bits(n, budget)
            a = analyze(problem)
            c = analyze(problem, mode="absolute")
            rank = sum(comb(n, k) for k in range(1, budget + 1))
            assert a.required == rank and c.required == rank + int(budget < n)
            cost_rank = sum(comb(n, k) for k in range(1, budget))
            assert analyze(problem, ("cost",), mode="absolute").required == cost_rank
            if n <= 4:
                for slots in range(n + 1):
                    q = replace(problem.q, k=slots)
                    x = Space(q, problem.device, problem.spec.values(), problem.worlds)
                    extra = int(budget < (n if slots < n else 1))
                    z = analyze(x, mode="absolute")
                    assert z.required == (rank + extra if slots else 0)
            ranks.append(rank)
        print("scan", n, *ranks)
    p = _bits(3, 2)
    marginals = tuple(tuple(w.truth[j] for w in p.worlds) for j in range(3))
    ref = tuple(max(w.truth) for w in p.worlds)
    a = analyze(p, known=marginals)
    assert a.required == 3
    b = analyze(p, mode="absolute", known=marginals)
    assert b.required == 4
    zero = analyze(p, known=marginals, measured=(0, 0, 0))
    assert zero.support == (0,) and zero.required == 0
    known = analyze(p, known=marginals, measured=(0, F(1, 2), F(1, 2)))
    assert known.support == (0, 1, 2, 3) and known.required == 1
    requires(ValueError, lambda: analyze(p, known=marginals, measured=(2, 0, 0)))
    print("after marginals", a.required, b.required, "faces", zero.required, known.required)
    # Parities have identical pair marginals but different E[min(K,M)].
    even = tuple(F(sum(w.truth) % 2 == 0, 4) for w in p.worlds)
    odd = tuple(F(sum(w.truth) % 2 == 1, 4) for w in p.worlds)
    assert dot(even, ref) == F(3, 4) and dot(odd, ref) == 1
    assert all(dot(even, r) == dot(odd, r) for r in a.known + a.extra)
    demand = Demand(("utility",), "hull", False)
    args = {
        "measured": tuple(dot(even, r) for r in a.known),
        "additions": tuple(dot(even, r) for r in a.extra),
    }
    solution = select(a, demand, **args)
    assert solution.fixed == (F(3, 2),) and solution.ready
    visits = []
    for j in range(8):
        trace = solution.execute(observe=lambda wave, j=j: p.predict(wave.keys, j), randbelow=None)
        assert trace.status == "FROZEN"
        visits.append(p.q.utility(p.worlds[j].truth, trace.final.returned))
    assert dot(even, visits) == F(3, 4) and dot(odd, visits) == F(1, 2)
    assert select(a, demand, calls=0, **args).ready
    requires(Missing, lambda: select(a, replace(demand, floor=F(2, 3)), **args))
    yes = replace(demand, floor=F(2, 3))
    for weights, expected in ((even, "OPTIMAL"), (odd, "PROMISE_CONFLICT")):
        result = select(
            b,
            yes,
            measured=tuple(dot(weights, r) for r in b.known),
            additions=tuple(dot(weights, r) for r in b.extra),
        )
        assert result.status == expected
    print(
        "same contrasts",
        *solution.fixed,
        "actual",
        dot(even, visits),
        dot(odd, visits),
        "floor",
        yes.floor,
    )
    r = Space(
        p.q,
        p.device,
        p.spec.values(),
        [replace(w, mass=(even[j], odd[j])) for j, w in enumerate(p.worlds)],
    )
    a = analyze(r, components=True)
    b = analyze(r, components=True, mode="absolute")
    assert (a.required, b.required) == (0, 1)
    assert select(a, demand).fixed == (F(3, 2),)
    assert select(b, yes, additions=(b.extra[0][0],)).status == "OPTIMAL"
    print("column laws", a.required, b.required)
    certified = analyze(r, ("cost", "loss"), components=True, mode="absolute")
    quality = Demand(("cost",), "hull", True, epsilon=F(1, 2))
    fees = []
    for i in range(2):
        opt = select(certified, quality, additions=tuple(x[i] for x in certified.extra))
        assert opt.status == "OPTIMAL"
        fees.append(-opt.fixed[0])
    assert fees == [1, F(3, 2)]
    print("cost under reference tolerance", quality.epsilon, *fees)
    requires(TypeError, lambda: analyze(r, components=True, known=({0: 1, 1: 0},)))
    from optimizer import _extremes

    tests = 0
    for x in product((-1, 0, 1), repeat=3):
        features = (x, (0, 1, 1))
        for target in ((x[0], 0), (x[2], 1), (sum(x) / F(3), F(2, 3))):
            data = tuple((v, t, t) for v, t in zip(features, target, strict=True))
            vertices = _extremes(3, data)
            allowed = tuple(i for i in range(3) if any(v[i] for v in vertices))
            assert _support(3, features, tuple(map(F, target))) == allowed
            tests += 1
    print("active faces", tests)


if __name__ == "__main__":
    _check()
