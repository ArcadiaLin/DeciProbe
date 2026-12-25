"""T87. Conditional block counts for mixed grouped and tiered DM decisions.

Local tables use physical.Space. Billing, wave layout, coverage, output competition
and posterior weighting operate across all blocks. No expansion of physical copies.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction as F
from functools import cache
from itertools import combinations_with_replacement, product
from types import MappingProxyType
from typing import NamedTuple
from weakref import WeakSet

from physical import (
    LEVELS,
    Bill,
    Budget,
    Evidence,
    Feedback,
    Missing,
    Query,
    Space,
    Wave,
    count,
    dot,
)
from search import Interval, Point, _drive


class Order(NamedTuple):
    t: int
    block: int
    key: str
    gates: tuple = ()


class Role(NamedTuple):
    t: int
    log: Evidence
    key: str


class End(NamedTuple):
    returned: tuple[tuple[int, int, int], ...]
    spent: Bill


class Node(NamedTuple):
    # Each entry is (type, local state number, physical multiplicity).
    stock: tuple[tuple[int, int, int], ...]
    spent: Bill
    released: bool
    activation: int


class Pick(NamedTuple):
    t: int
    before: int
    wave: Wave


@dataclass(frozen=True, eq=False)
class _Tree:
    wave: tuple[Pick, ...]
    # For each receipt, new state number for each selected copy and the next policy.
    branches: object
    # At a leaf, (type, state, member, number of copies).
    output: tuple
    spent: Bill


class _Vector(NamedTuple):
    # Unnormalized contributions at one labeled history, before subtracting the root FN.
    value: tuple
    cost: tuple
    covered: tuple
    uses: tuple


class _Step(NamedTuple):
    vector: _Vector
    tree: _Tree


@dataclass
class Stats:
    states: int = 0
    expanded: int = 0
    waves: int = 0
    pruned: int = 0
    local_states: int = 0


@dataclass(frozen=True, eq=False)
class Plan:
    value: tuple
    cost: tuple
    covered: tuple
    uses: tuple
    score: F
    stats: Stats
    root: _Tree

    def execute(self, observe):
        # Fresh copies are numbered on first use. No N-sized initial identity array.
        fresh = Counter()
        groups = defaultdict(list)
        tree = self.root
        while tree.wave:
            orders = []
            for t, sid, wave in tree.wave:
                if sid == 0:
                    i = fresh[t]
                    fresh[t] += 1
                else:
                    i = groups[t, sid].pop()
                orders.append(Order(t, i, wave.keys[0], wave.gates))
            z = observe(tuple(orders))
            if (
                type(z) is not Feedback
                or type(z.bill) is not Bill
                or not all(type(x) is int and x >= 0 for x in z.bill)
                or type(z.reads) is not tuple
                or not all(
                    type(v) is tuple and all(type(x) in (F, int) for x in v) for v in z.reads
                )
                or z not in tree.branches
            ):
                raise Missing("receipt outside support, suspend certificate", tuple(orders), z)
            states, tree = tree.branches[z]
            for o, dest in zip(orders, states, strict=True):
                groups[o.t, dest].append(o.block)
        output = []
        for t, sid, member, take in tree.output:
            assert sid and len(groups[t, sid]) >= take
            output.extend((t, i, member) for i in groups[t, sid][:take])
        return End(tuple(sorted(output)), tree.spent)


def _convolve(x, y, k):
    out = [F(0)] * min(k + 1, len(x) + len(y) - 1)
    for i, a in enumerate(x):
        if a:
            for j, b in enumerate(y):
                if b:
                    out[min(k, i + j)] += a * b
    return tuple(out)


def _capped(blocks, n, h, k):
    """E[min(k,sum of positives)], separately in each component."""
    if not k:
        return (F(0),) * h
    if k == n:
        return tuple(
            sum(m * sum(w.mass[j] * sum(w.truth) for w in b.worlds) for m, b in blocks)
            for j in range(h)
        )
    # Use the smaller tail. For T positives and d=N-K, min(T,K)
    # equals T-d+min(d,N-T). This avoids a large K near full coverage.
    count_negatives = n - k < k
    correction = (F(0),) * h
    if count_negatives:
        k = n - k
        correction = tuple(x - k for x in _capped(blocks, n, h, n))
    mean = []
    for j in range(h):
        all_types = (F(1),)
        for m, b in blocks:
            if not m:
                continue
            law = [F(0)] * (min(k, b.n) + 1)
            for w in b.worlds:
                hits = sum(w.truth)
                law[min(k, b.n - hits if count_negatives else hits)] += w.mass[j]
            while m:
                if m & 1:
                    all_types = _convolve(all_types, law, k)
                m //= 2
                if m:
                    law = _convolve(law, law, k)
        mean.append(correction[j] + sum(i * x for i, x in enumerate(all_types)))
    return tuple(mean)


def _local_bill(batch, raw, mode):
    # Global price below is the sole charge.
    return Bill()


class Local:
    def __init__(self, base, query):
        if type(base) is not Space:
            raise TypeError("use a physical.Space template")
        rules = Query(Budget(Bill()), min_tier=query.min_tier, min_score=query.min_score)
        device = replace(base.device, width=1, price=_local_bill)
        self.p = Space(rules, device, base.spec.values(), base.worlds)
        self._ids = {}
        self.states = []
        self.mass = []
        self.gains = []
        self.coverage = []
        self._moves = {}
        self.dbad = []
        self._record(self.p.start, query)
        self.q = query

    def _record(self, s, q):
        if s in self._ids:
            return self._ids[s]
        p = self.p
        idx = len(self.states)
        self._ids[s] = idx
        self.states.append(s)
        rows = [p.worlds[j] for j in s.possible]
        m = tuple(sum((w.mass[j] for w in rows), F(0)) for j in range(p.h))
        self.mass.append(m)
        levels, allowed = p.evidence(s.log)
        self.coverage.append(tuple(map(len, levels)))
        gain = []
        for i in sorted(allowed):

            def marginal(j, i=i):
                if not m[j]:
                    return F(0)
                hit = sum(w.mass[j] for w in rows if w.truth[i]) / m[j]
                return hit * (q.tp + q.fn + q.fp) - q.fp

            gain.append((i, tuple(marginal(j) for j in range(p.h))))
        self.gains.append(tuple(gain))
        # An unpaid same-tier obligation cannot be skipped even on zero-mass rows.
        paid = dict(s.log.paid)
        self.dbad.append(
            any(
                (key := p.singles.get(slot)) is None
                or key in paid
                or p.spec[key].anchor_for is not None
                or any(not w.reads[key] for w in rows)
                for slot in s.log.owed
            )
        )
        return idx

    def moves(self, i):
        if i not in self._moves:
            s = self.states[i]
            self._moves[i] = {
                wave: tuple(
                    (z.reads[0], self._record(child, self.q))
                    for z, child in self.p.children(s, wave).items()
                )
                for wave in self.p.waves(s)
            }
        return self._moves[i]


def _add(parts):
    return _Vector(
        *(
            tuple(sum(values, F(0)) for values in zip(*field, strict=True))
            for field in zip(*parts, strict=True)
        )
    )


class Mosaic:
    """The template supplies local observations and legality. The global price is explicit.

    Complete attests conditional independence by column, product hard support,
    anonymous copies, pure stable callbacks, and a positive integer charge per wave.
    """

    def __init__(self, q, blocks, *, width, shape, price, complete=False):
        if complete is not True:
            raise Missing("need product support, physical and conditional-law guarantees")
        self.q = q
        self._issued = WeakSet()
        blocks = tuple((count(n), b) for n, b in blocks)
        if not blocks or not count(width):
            raise ValueError("need type and wave shape")
        self.width, self.shape, self.price = width, shape, price
        self.locals = tuple(Local(b, q) for _, b in blocks)
        if len({(b.device.ref, b.device.threshold) for _, b in blocks}) != 1:
            raise ValueError("one reference protocol required")
        self._templates = tuple((m, s.p) for (m, _), s in zip(blocks, self.locals, strict=True))
        self.n = sum(m * b.n for m, b in blocks)
        self.h = blocks[0][1].h
        if any(b.h != self.h for _, b in blocks):
            raise ValueError("same law columns required")
        self.k = min(self.n, q.k) if q.k is not None else self.n
        self.needs = [0, 0, 0]
        for c in q.coverage:
            if c.scope is not None or c.kind not in LEVELS or count(c.need) > self.n:
                raise ValueError("only population-wide coverage counts")
            i = LEVELS.index(c.kind)
            self.needs[i] = max(c.need, self.needs[i])
        keys = {key for _, b in blocks for key in b.spec}
        if not set(q.monitor) <= keys:
            raise ValueError("unknown monitored request")
        self.fanout = max((len(a.ids) for _, b in blocks for a in b.spec.values()), default=1)
        self._positive = None
        self.offset = tuple(v * q.fn for v in self._hits()) if q.fn else (F(0),) * self.h
        self.start = Node(
            tuple((i, 0, m) for i, (m, _) in enumerate(blocks) if m), Bill(), False, 0
        )

    def _hits(self):
        if self._positive is None:
            self._positive = _capped(self._templates, self.n, self.h, self.k)
        return self._positive

    def reference_utility(self):
        return tuple(self.q.tp * v for v in self._hits())

    def _role(self, pick):
        t, sid, wave = pick
        return Role(t, self.locals[t].states[sid].log, wave.keys[0])

    def _order(self, pick):
        t, log, k = self._role(pick)
        return (t, k, log.paid, tuple(sorted(log.closed)), tuple(sorted(log.owed)), pick.wave.gates)

    def _waves(self, node):
        stock = {(t, s): m for t, s, m in node.stock}
        groups = defaultdict(list)
        for t, s in stock:
            site = self.locals[t]
            for wave in site.moves(s):
                account = site.p.spec[wave.keys[0]].account
                if account != "tune" or not node.released:
                    groups[account].append(Pick(t, s, wave))
        for axis, options in groups.items():
            options.sort(key=self._order)
            for size in range(1, min(self.width, sum(stock.values())) + 1):
                for wave in combinations_with_replacement(options, size):
                    used = Counter((x.t, x.before) for x in wave)
                    if any(stock[k] < m for k, m in used.items()):
                        continue
                    roles = tuple(map(self._role, wave))
                    if self.shape(roles):
                        yield wave, roles, axis, used

    def _children(self, node, wave, roles, axis, used):
        budget = self.q.budget
        activated = node.activation
        if not activated and any(x.key in self.q.monitor for x in roles):
            activated = 1 if node == self.start else 2
        stock = Counter({(t, s): m for t, s, m in node.stock})
        stock.subtract(used)
        released = node.released
        out = []
        branches = [self.locals[t].moves(s)[a] for t, s, a in wave]
        for branch in product(*branches):
            reads, after = zip(*branch, strict=True)
            bill = self.price(roles, reads)
            if (
                type(bill) is not Bill
                or any(count(v) and k != axis for k, v in bill._asdict().items())
                or not sum(bill)
            ):
                raise ValueError("positive integral wave fee on its initiating account required")
            spent = node.spent.add(bill)
            if not budget.fits(spent):
                return ()
            if budget.earmark is not None:
                total, reserve = budget.earmark
                released |= spent.exec > total - reserve
            copies = stock.copy()
            copies.update((x.t, j) for x, j in zip(wave, after, strict=True))
            inventory = tuple((t, s, m) for (t, s), m in sorted(copies.items()) if m)
            out.append((Feedback(reads, bill), after, inventory, spent))
        return tuple(
            (z, after, Node(inv, spent, released, activated)) for z, after, inv, spent in out
        )

    def _summary(self, stock):
        h = self.h
        mass = [F(1)] * h
        cover = [0, 0, 0]
        eligible = owed = 0
        for t, i, m in stock:
            site = self.locals[t]
            if site.dbad[i]:
                return None
            if not i:
                continue
            for j, x in enumerate(site.mass[i]):
                mass[j] *= x**m
            for j, x in enumerate(site.coverage[i]):
                cover[j] += x * m
            eligible += m * len(site.gains[i])
            owed += m * len(site.states[i].log.owed)
        return tuple(mass), tuple(cover), eligible, owed

    def solve(self, rule):
        result = self.interval(rule)
        assert result.lower == result.upper
        return result.point.policy if result.point else None

    def interval(self, rule, *, limit=None, baseline=None):
        return self._solve(rule, limit, baseline)[0]

    def _solve(self, rule, limit, baseline):
        if limit is not None:
            count(limit)
        if baseline is not None and baseline not in self._issued:
            raise ValueError("need a certified plan from this same frozen instance")
        weights = rule.checked(self.h)
        ops = Stats()
        q, h = self.q, self.h

        summary = cache(self._summary)

        def bound(node):
            counts = summary(node.stock)
            if counts is None:
                return None
            prob, cover, eligible, owed = counts
            room = self.width * sum(
                cap - spent for cap, spent in zip(q.budget.caps[:3], node.spent[:3], strict=True)
            )
            if owed > room or any(
                have + increase * room < target
                for have, increase, target in zip(
                    cover, (self.fanout, 1, 1), self.needs, strict=True
                )
            ):
                return None
            up = (q.tp + q.fn) * min(self.k, eligible + room) * dot(prob, weights.gain)
            up += min(self.n, cover[0] + self.fanout * room) * dot(prob, weights.coverage)
            up -= q.budget.cost(node.spent) * dot(prob, weights.spend)
            first = dot(prob, weights.uses[:h])
            later = dot(prob, weights.uses[h:])
            if node.activation:
                up += (first, later)[node.activation - 1]
            elif q.monitor and room:
                # Later activation can depend on newly purchased information.
                # Dropping the negative part only after averaging is unsafe.
                optional = dot(prob, tuple(max(0, x) for x in weights.uses[h:]))
                up += max(optional, first if node == self.start else F(0))
            return up

        def stop(node):
            prob, cover, _, owed = summary(node.stock)
            if owed or any(c < need for c, need in zip(cover, self.needs, strict=True)):
                return None
            choices = []
            for t, i, m in node.stock:
                for member, v in self.locals[t].gains[i]:
                    gain = tuple(a * b for a, b in zip(prob, v, strict=True))
                    score = dot(weights.gain, gain)
                    if score > 0:
                        choices.append((-score, t, i, member, m, gain))
            take = []
            result = [F(0)] * h
            left = self.k
            for _, t, i, member, m, gain in sorted(choices):
                if not left:
                    break
                n = min(left, m)
                take.append((t, i, member, n))
                for j, v in enumerate(gain):
                    result[j] += n * v
                left -= n
            v = _Vector(
                tuple(result),
                tuple(q.budget.cost(node.spent) * x for x in prob),
                tuple(cover[0] * x for x in prob),
                tuple(x * int(node.activation == i) for i in (1, 2) for x in prob),
            )
            return _Step(v, _Tree((), MappingProxyType({}), tuple(take), node.spent))

        def visit(node):
            ops.states += 1
            cap = bound(node)
            if cap is None:
                return None, None
            best = stop(node)
            lo = weights.score(best.vector) if best else None
            if node == self.start and baseline is not None:
                seed = _Vector(
                    tuple(v + c for v, c in zip(baseline.value, self.offset, strict=True)),
                    baseline.cost,
                    baseline.covered,
                    baseline.uses,
                )
                if lo is None or weights.score(seed) > lo:
                    best = _Step(seed, baseline.root)
                    lo = weights.score(seed)
            assert lo is None or lo <= cap
            if lo == cap or limit is not None and ops.expanded >= limit:
                return best, cap
            ops.expanded += 1
            upper = lo
            proposals = []
            for wave, roles, axis, used in self._waves(node):
                ops.waves += 1
                outcomes = self._children(node, wave, roles, axis, used)
                if not outcomes:
                    ops.pruned += 1
                    continue
                ceilings = [bound(child) for _, _, child in outcomes]
                if None in ceilings:
                    ops.pruned += 1
                    continue
                proposals.append((sum(ceilings), wave, outcomes))
            for hi, wave, outcomes in sorted(proposals, key=lambda x: -x[0]):
                if lo is not None and lo >= hi:
                    ops.pruned += 1
                    continue
                vectors = []
                tails = {}
                wave_upper = F(0)
                for z, dest, child in outcomes:
                    chosen, ceiling = yield child
                    if ceiling is None:
                        break
                    wave_upper += ceiling
                    if chosen is not None:
                        vectors.append(chosen.vector)
                        tails[z] = (dest, chosen.tree)
                else:
                    upper = wave_upper if upper is None else max(upper, wave_upper)
                    if len(vectors) != len(outcomes):
                        continue
                    vector = _add(vectors)
                    value = weights.score(vector)
                    assert value <= hi and value <= cap
                    if lo is None or value > lo:
                        lo = value
                        best = _Step(vector, _Tree(wave, MappingProxyType(tails), (), node.spent))
                        if lo == cap:
                            break
            return best, min(upper, cap) if upper is not None else None

        ans, hi = _drive(visit, self.start)
        summary.cache_clear()
        ops.local_states = sum(len(site.states) for site in self.locals)
        if hi is not None:
            hi -= dot(self.offset, weights.gain)
        if ans is None:
            return Interval(None, None, hi), ops.expanded
        vector = ans.vector._replace(
            value=tuple(v - c for v, c in zip(ans.vector.value, self.offset, strict=True))
        )
        plan = Plan(*vector, weights.score(vector), ops, ans.tree)
        self._issued.add(plan)
        assert hi is not None and plan.score <= hi
        return Interval(self._point(plan), plan.score, hi), ops.expanded

    def certified(self, plan):
        if plan not in self._issued:
            raise ValueError("need a certified plan from this same frozen instance")
        return self._point(plan)

    def run(self, intent, lottery, *, observe, randbelow):
        from decide import Lottery
        from search import Illegal

        if lottery is None or not intent.randomize and len(lottery.parts) != 1:
            raise Illegal("invalid permission for this choice")
        validated = Lottery(tuple((w, self.certified(x.policy)) for w, x in lottery.parts))
        if any(validated.value(r.check(self.h)) < 0 for r in intent.promises):
            raise Illegal("the start distribution breaks a promise")
        return validated.draw(randbelow).execute(observe)

    @staticmethod
    def _point(plan):
        return Point(plan.value, plan.cost, plan.covered, plan, plan.uses)

    def optimize(self, intent, *, calls=None, expansions=None, baselines=()):
        """T74 using the anonymous block oracle. Draw once, then execute the chosen Plan."""
        from decide import Choice, Lottery, _insert, _separate

        for limit in (calls, expansions):
            if limit is not None:
                count(limit)
        if type(intent.randomize) is not bool:
            raise TypeError("supply a randomization preference")
        levels = tuple(tuple(r.check(self.h) for r in group) for group in intent.levels)
        promises = tuple(r.check(self.h) for r in intent.promises)
        if not levels or not all(levels):
            raise ValueError("nonempty levels required")
        columns = {}
        for b in baselines:
            if b not in self._issued:
                raise ValueError("use only plans certified on the same frozen instance")
            _insert(columns, self._point(b))

        if (
            not intent.randomize
            and calls is None
            and expansions is None
            and (promises or len(levels) > 1 or len(levels[0]) > 1)
        ):
            d = self.pure(intent, baselines=tuple(x.policy for x in columns.values()))
            result = Lottery(((F(1), d.point),)) if d.point else None
            return Choice(d.status, result, d.fixed, d.lower, d.upper, 0, d.stats.states, 0)

        def resolve(rule, seed, remaining):
            return self._solve(rule, remaining, seed.policy if seed else None)

        return _separate(levels, promises, intent.randomize, columns, calls, expansions, resolve)

    def pure(self, intent, *, step=0, baselines=()):
        from mosaic_pure import solve_pure

        return solve_pure(self, intent, step=step, baselines=baselines)
