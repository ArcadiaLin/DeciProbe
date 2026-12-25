"""T90. Optimize execution and a one-look post-freeze certificate together.

The planner sees hypothetical laws. Its execution uses only paid receipts.
No audit observation is available to the pre-freeze policy.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
from itertools import combinations, product
from math import comb, lcm
from types import MappingProxyType
from weakref import WeakSet

from certification import Frozen, Look, _look_upper
from decide import Lottery, Row
from physical import Bill, Missing, Space, count, dist, dot, exact, ordered
from pure import PureStats, _front, _insert, _Label, _plus
from robust import _master
from runtime import Intent, _snapshot, audit, run
from search import Illegal, Policy, Price, _drive, evaluate


@dataclass(frozen=True)
class Terms:
    ids: tuple
    fees: tuple
    epsilon: F
    delta: F
    complete: bool = False

    def __post_init__(self):
        object.__setattr__(self, "ids", tuple(count(i) for i in ordered(self.ids)))
        object.__setattr__(self, "fees", tuple(count(x) for x in ordered(self.fees)))
        if len(self.fees) != 2 or len(self.ids) != len(set(self.ids)):
            raise ValueError("one frozen frame of unique ids, two fixed stratum prices")
        if exact(self.epsilon) < 0 or not 0 <= exact(self.delta) < 1:
            raise ValueError("invalid audit tolerance or risk")
        if self.complete is not True:
            raise Missing("need certified review eligibility, outcomes and prices")


@dataclass(frozen=True)
class Goal:
    weights: tuple | str
    utility: tuple
    issued: tuple
    valid: tuple
    randomize: bool
    mandatory: bool = False

    def __post_init__(self):
        if self.weights != "worst":
            w = ordered(self.weights)
            object.__setattr__(self, "weights", dist(w, len(w)))
        for field in ("utility", "issued", "valid"):
            row = tuple(exact(v) for v in ordered(getattr(self, field)))
            if field != "utility" and any(not 0 <= v <= 1 for v in row):
                raise ValueError("invalid probability target")
            object.__setattr__(self, field, row)
        if type(self.randomize) is not bool or type(self.mandatory) is not bool:
            raise ValueError("make permissions and hard promises explicit")


def _decided(f):
    fixed, blocked, sizes = tuple(zip(*f.strata()))
    return f.loss(*fixed), f.loss(
        *(x + y + z for x, y, z in zip(fixed, blocked, sizes, strict=True))
    )


def _samples(N, draws, events, failures):
    good = N - events - failures
    for e in range(min(draws, events) + 1):
        for f in range(max(0, draws - e - good), min(draws - e, failures) + 1):
            yield e, f, comb(events, e) * comb(failures, f) * comb(good, draws - e - f)


def likelihood(frozen, sizes, population, epsilon, delta):
    """Exact issue probability for one fixed population and one cumulative look."""
    if type(frozen) is not Frozen or not 0 <= exact(delta) < 1 or exact(epsilon) < 0:
        raise ValueError("invalid certificate")
    sizes = tuple(map(count, sizes))
    population = tuple((count(a), count(b)) for a, b in population)
    N = tuple(s[2] for s in frozen.strata())
    if (
        len(sizes) != 2
        or len(population) != 2
        or any(max(k, a + b) > n for k, (a, b), n in zip(sizes, population, N, strict=True))
    ):
        raise ValueError("bad stratum totals")
    low, high = _decided(frozen)
    if high <= epsilon:
        return F(1)
    if low > epsilon or not sum(sizes):
        return F(0)
    laws = [_samples(n, k, *totals) for n, k, totals in zip(N, sizes, population, strict=True)]
    issued = 0
    for (a, b, x), (c, d, y) in product(*laws):
        if _look_upper(frozen, sizes, (a, c), (b, d), delta) <= epsilon:
            issued += x * y
    return F(issued, comb(N[0], sizes[0]) * comb(N[1], sizes[1]))


@dataclass(frozen=True, eq=False)
class Route:
    policy: Policy
    children: object
    audit_size: tuple = ()
    frozen: Frozen | None = None
    possible: tuple = ()


@dataclass(frozen=True, eq=False)
class Option:
    values: tuple
    route: Route


@dataclass(frozen=True, eq=False)
class Decision:
    status: str
    cost: F | None
    parts: tuple
    states: int
    frontier: int


def _best(goal, menu, h):
    """One worst-cost or prior-cost criterion under all declared promises."""

    def scores(opt):
        v = opt.values
        margin = tuple(
            v[r * h + i] - t
            for r, targets in enumerate((goal.utility, goal.issued, goal.valid))
            for i, t in enumerate(targets)
        )
        prices = v[3 * h :]
        obj = prices if goal.weights == "worst" else (dot(goal.weights, prices),)
        return obj, margin

    table = {x: scores(x) for x in menu}

    def assess(parts):
        values = tuple(
            sum(w * v for w, v in zip((w for w, x in parts), vs, strict=True))
            for vs in zip(*(x.values for w, x in parts), strict=True)
        )
        obj, margin = scores(Option(values, None))
        return min(obj), all(x >= 0 for x in margin)

    if not goal.randomize:
        options = [(min(f), opt) for opt, (f, g) in table.items() if all(v >= 0 for v in g)]
        if not options:
            return None, ()
        value, pick = max(options, key=lambda x: x[0])
        return -value, ((F(1), pick),)

    def master(rule):
        cols = {rule(*entry): x for x, entry in table.items()}
        _, parts, _ = _master((F(0),) * len(next(iter(cols))), cols)
        return parts

    if any((goal.utility, goal.issued, goal.valid)):
        feasible = master(lambda obj, g: g)
        if not assess(feasible)[1]:
            return None, ()
    penalty = F(1)
    while True:
        parts = master(lambda f, g, p=penalty: tuple(x + p * y for x in f for y in (0, *g)))
        cost, ok = assess(parts)
        if ok:
            return -cost, parts
        penalty *= 2


class Planner:
    def __init__(self, p, terms):
        if type(p) is not Space or type(terms) is not Terms:
            raise TypeError("a frozen physical space and an audit protocol are required")
        if any((p.device.ref, i) not in p.singles for i in terms.ids):
            raise Missing("missing same-protocol hypothetical audit receipt")
        self.p, self.terms = p, terms
        self._issued = WeakSet()

    def _bit(self, w, i):
        key = self.p.singles[self.p.device.ref, i]
        return w.truth[i] if w.reads[key] else None

    def _menu(self, mandatory):
        p, t = self.p, self.terms
        widths = (F(0),) * (4 * p.h)
        stats = PureStats()

        def trim(stream):
            groups = {}
            _insert(groups, stream, widths, stats)
            return _front(groups, widths, stats)

        prediction = cache(likelihood)

        def leaves(s, answer):
            frozen = _snapshot(p, s, answer, t.ids)
            low, high = _decided(frozen)
            n = tuple(x[2] for x in frozen.strata())
            inside = set(answer)
            audit_pool = set(t.ids) - set(frozen.blocked) - {i for i, _ in frozen.known}
            scenarios = []
            for j in s.possible:
                w = p.worlds[j]
                events = [[0, 0], [0, 0]]
                for i in audit_pool:
                    layer = int(i not in inside)
                    y = self._bit(w, i)
                    events[layer][0] += y == layer
                    events[layer][1] += y is None
                pop = tuple(map(tuple, events))
                u = p.q.utility(w.truth, answer)
                correct = p.q.tp * min(p.k, sum(w.truth)) - u <= t.epsilon
                scenarios.append((w.mass, pop, u, correct))
            budget = p.q.budget
            options = (
                ((0, 0),)
                if high <= t.epsilon or low > t.epsilon
                else product(range(n[0] + 1), range(n[1] + 1))
            )
            for sizes in options:
                spent = s.log.spent.add(
                    Bill(audit=sum(a * b for a, b in zip(sizes, t.fees, strict=True)))
                )
                if any(budget.charge(spent, names) > cap for names, cap in budget.rows()):
                    continue
                if sum(sizes) and _look_upper(frozen, sizes, (0, 0), (0, 0), t.delta) > t.epsilon:
                    # Even the most favorable receipt cannot pass. No audit
                    # is weakly cheaper under this particular contract.
                    continue
                vector = [F(0)] * (4 * p.h)
                for weights, pop, u, correct in scenarios:
                    pr = prediction(frozen, sizes, pop, t.epsilon, t.delta)
                    if not correct and pr > t.delta:
                        raise AssertionError("T75 conditional guarantee broken")
                    if mandatory and pr != 1:
                        break
                    for r, v in enumerate((u, pr, pr * correct, -budget.cost(spent))):
                        for i, w in enumerate(weights):
                            vector[r * p.h + i] += v * w
                else:
                    route = Route(
                        Policy(answer, {}), MappingProxyType({}), sizes, frozen, s.possible
                    )
                    yield _Label(tuple(vector), tuple(vector), route)

        def visit(s):
            stats.states += 1
            pool = {}
            if p.stop(s):
                allowed = sorted(p.evidence(s.log)[1])
                for r in range(min(len(allowed), p.k) + 1):
                    for answer in combinations(allowed, r):
                        _insert(pool, leaves(s, answer), widths, stats)
            for wave in p.waves(s):
                cells = p.children(s, wave)
                if not cells:
                    continue
                partial = [_Label(widths, widths, ())]
                for z, child in cells.items():
                    front = yield child
                    if not front:
                        break
                    partial = trim(
                        _Label(_plus(x.v, y.v), _plus(x.v, y.v), (*x.plan, (z, y.plan)))
                        for x, y in product(partial, front)
                    )
                else:
                    for x in partial:
                        children = MappingProxyType(dict(x.plan))
                        policy = Policy(
                            wave, MappingProxyType({z: a.policy for z, a in children.items()})
                        )
                        _insert(pool, (_Label(x.v, x.v, Route(policy, children)),), widths, stats)
            return _front(pool, widths, stats)

        labels = _drive(visit, p.start)
        prediction.cache_clear()
        return tuple(Option(x.v, x.plan) for x in labels), stats

    def solve(self, goal):
        p = self.p
        if (
            type(goal) is not Goal
            or (goal.weights != "worst" and len(goal.weights) != p.h)
            or any(v and len(v) != p.h for v in (goal.issued, goal.valid, goal.utility))
        ):
            raise ValueError("one threshold per model required")
        menu, stats = self._menu(goal.mandatory)
        if not menu:
            status = "HARD_INFEASIBLE"
            if goal.mandatory and self._menu(False)[0]:
                status = "CERTIFICATE_CONFLICT"
            return Decision(status, None, (), stats.states, 0)
        value, parts = _best(goal, menu, p.h)
        if not parts:
            return Decision("PROMISE_CONFLICT", None, (), stats.states, len(menu))
        decision = Decision("OPTIMAL", value, parts, stats.states, len(menu))
        self._issued.add(decision)
        return decision

    def execute(self, decision, *, observe, review, randbelow):
        """Executable decision including the frozen audit checkpoint, never a second pass."""
        if decision not in self._issued:
            raise Illegal("unverified decision or different query")
        t, p = self.terms, self.p
        den = lcm(*(w.denominator for w, _ in decision.parts))
        ticket = randbelow(den) if den > 1 else 0
        if count(ticket) >= den:
            raise ValueError("bad random draw")
        for w, option in decision.parts:
            ticket -= int(w * den)
            if ticket < 0:
                route = option.route
                break
        else:
            raise AssertionError("incomplete distribution")
        x = evaluate(p, route.policy)
        goal = Intent(((Row(Price((0,) * p.h)),),), (), False)
        receipt = run(
            p, goal, Lottery(((F(1), x),)), observe=observe, randbelow=randbelow, auditable=t.ids
        )
        if receipt.final is None:
            return receipt, None
        for step in receipt.records:
            route = route.children[step.receipt]
        if receipt.final != route.frozen:
            raise Missing("audit contract changed after planning")
        inside = set(receipt.final.returned)
        compatible = set(route.possible)

        def quote(i):
            return t.fees[int(i not in inside)]

        def read(i):
            outcome = review(i, receipt.final)
            if type(outcome) is not tuple or len(outcome) != 2:
                raise Missing("untyped audit response", receipt, i, outcome)
            bit, amount = outcome
            if (bit is not None and (type(bit) is not int or bit not in (0, 1))) or (
                type(amount) is not int or amount != quote(i)
            ):
                raise Missing("changed audit price or protocol", receipt, i, outcome)
            compatible.intersection_update(
                {j for j in compatible if self._bit(p.worlds[j], i) == bit}
            )
            if not compatible:
                raise Missing("unsupported audit response", receipt, i, outcome)
            return outcome

        sizes = route.audit_size
        looks = (Look(*sizes, t.delta),) if sum(sizes) else ()
        return receipt, audit(
            receipt,
            looks,
            epsilon=t.epsilon,
            delta=t.delta,
            reserve=quote,
            observe=read,
            randbelow=randbelow,
        )


def guarantee(issued, delta):
    """Lower valid probability, upper conditional error (None if no issuance promised)."""
    a = exact(issued)
    d = exact(delta)
    if not 0 <= a <= 1 or not 0 <= d < 1:
        raise ValueError("invalid probabilities")
    v = max(F(0), (a - d) / (1 - d))
    return v, None if not a else 1 - v / a


def _demo():
    from physical import Budget, Count, Device, Query, Request, World

    q = Query(
        Budget(Bill(exec=4, audit=1), minimize=("exec", "audit")),
        1,
        (Count("direct", 1),),
        min_score=1,
    )
    specs = (Request("l", "S0", (0,)), Request("h", "S0", (0,), tier=1))
    table = tuple(
        World((mass,), (y,), {"l": (1,), "h": (y,)}) for y, mass in enumerate((F(1, 5), F(4, 5)))
    )

    def price(batch, raw, mode):
        return Bill(exec=1 if batch[0].key == "l" else 4)

    p = Space(q, Device(1, price=price, complete=True), specs, table)
    planner = Planner(p, Terms((0,), (1, 1), 0, 0, True))
    for coin, target, answer in (
        (False, 0, 1),
        (False, F(4, 5), 2),
        (False, F(9, 10), 4),
        (True, F(9, 10), 3),
        (True, 1, 4),
    ):
        decision = planner.solve(Goal("worst", (F(3, 5),), (), (target,), coin))
        assert decision.cost == answer and decision.status == "OPTIMAL"
        print("lottery", coin, "valid >=", target, "minimum cost", decision.cost)
        valid = F(0)
        for ticket in range(len(decision.parts)):
            weight, option = decision.parts[ticket]
            if len(decision.parts) > 1:
                assert weight == F(1, 2)
            for j, w in enumerate(table):
                frozen, report = planner.execute(
                    decision,
                    observe=lambda wave, j=j: p.predict(wave.keys, j),
                    review=lambda i, f, w=w: (w.truth[i], 1),
                    randbelow=lambda n, k=ticket: k if n > 1 else 0,
                )
                if report.status == "CERTIFIED":
                    assert frozen.final.returned == ((0,) if j == 1 else ())
                    valid += weight * w.mass[0]
                if not j and option.route.policy.move.keys == ("l",):
                    assert frozen.final.returned == (0,)  # even a negative audit cannot repair it
        assert valid >= target
    total = 0
    for n in range(1, 10):
        f = Frozen(n, (), None)
        for k in range(n):
            delta = F(k, n)
            for p0 in (F(0), F(1, 3), F(1)):
                good = likelihood(f, (0, n - k), ((0, 0), (0, 0)), 0, delta)
                bad = likelihood(f, (0, n - k), ((0, 0), (1, 0)), 0, delta)
                assert good == 1 and bad == delta
                s = p0 + (1 - p0) * bad
                v, u = guarantee(s, delta)
                assert v == p0 and u == (None if not s else (1 - p0) * bad / s)
                total += 1
    print("sharp joint and conditional bounds", total)


if __name__ == "__main__":
    _demo()
