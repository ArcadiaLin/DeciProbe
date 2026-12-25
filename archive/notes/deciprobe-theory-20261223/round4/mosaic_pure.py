"""T88. Deterministic Pareto plans on the quotient, preserving labeled receipts."""

from fractions import Fraction as F
from functools import cache
from itertools import chain, product
from types import MappingProxyType

from mosaic import Plan, Stats, _add, _Step, _Tree, _Vector
from physical import dot
from pure import PureStats, _choose, _front, _insert, _Label, _parameters, _plus
from search import _drive


def solve_pure(p, intent, *, step=0, baselines=()):
    return _solve(p, intent, step=step, baselines=baselines, export=False)


def frontier(p, rows):
    """Full exact nondominated T88 witnesses in the requested coordinates."""
    from runtime import Intent

    return _solve(p, Intent((tuple(rows),), (), False), step=0, baselines=(), export=True)


def _solve(p, intent, *, step, baselines, export):
    if intent.randomize is not False:
        raise ValueError("need a deterministic intent")
    prices, rows, levels, widths, required = _parameters(p, intent.levels, intent.promises, step)
    seeds = []
    q, h = p.q, p.h
    for b in baselines:
        if b not in p._issued:
            raise ValueError("incompatible baseline")
        v = tuple(r.score(b) for r in prices)
        seeds.append(_Label(v, v, _Step(_Vector(b.value, b.cost, b.covered, b.uses), b.root)))
    stats, work = PureStats(), Stats()
    summary = cache(p._summary)
    largest = 1

    def grid(mass):
        return tuple(w * mass for w in widths)

    def trim(stream, mass):
        cells = {}
        local = grid(mass)
        _insert(cells, stream, local, stats)
        return _front(cells, local, stats)

    def leaves(node, prob, cover, unit):
        base = _Vector(
            (F(0),) * h,
            tuple(x * q.budget.cost(node.spent) for x in prob),
            tuple(x * cover[0] for x in prob),
            tuple(x * int(i == node.activation) for i in (1, 2) for x in prob),
        )
        v = tuple(r.score(base) for r in prices)
        by_count = [[_Label(v, v, (base.value, ()))]]
        groups = 0
        if p.k:
            for t, i, m in node.stock:
                for member, conditional in p.locals[t].gains[i]:
                    value = tuple(x * y for x, y in zip(prob, conditional, strict=True))
                    marginal = tuple(dot(r.gain, value) for r in prices)
                    if max(marginal) <= 0:
                        continue
                    groups += 1
                    bins = [[] for _ in range(min(len(by_count) + m, p.k + 1))]
                    for n in range(min(m, p.k) + 1):
                        add = tuple(n * x for x in marginal)
                        change = tuple(n * x for x in value)
                        take = ((t, i, member, n),) if n else ()
                        for k, front in enumerate(by_count):
                            if k + n > p.k:
                                break
                            for candidate in front:
                                earned, old = candidate.plan
                                bins[n + k].append(
                                    _Label(
                                        _plus(candidate.v, add),
                                        _plus(candidate.u, add),
                                        (_plus(earned, change), old + take),
                                    )
                                )
                    by_count = [trim(b, unit) for b in bins]
        stats.classes = max(stats.classes, groups)
        for x in chain.from_iterable(by_count):
            gain, take = x.plan
            plan = _Step(
                base._replace(value=gain), _Tree((), MappingProxyType({}), take, node.spent)
            )
            yield _Label(x.v, x.u, plan)

    def merge(left, right):
        for x, y in product(left, right):
            a, tail = x.plan
            b, other = y.plan
            yield _Label(_plus(x.v, y.v), _plus(x.u, y.u), (_add((a, b)), tail + other))

    def assemble(parts, wave, spent):
        # Each pair of disjoint feedback events is merged at its actual combined
        # likelihood. Reusing a continuation table never forces equal decisions.
        while len(parts) > 1:
            row = []
            for i in range(0, len(parts) - 1, 2):
                a, left = parts[i]
                b, right = parts[i + 1]
                row.append((a + b, trim(merge(left, right), a + b)))
            if len(parts) % 2:
                row.append(parts[-1])
            parts = row
        for x in parts[0][1]:
            vector, children = x.plan
            tree = _Tree(wave, MappingProxyType(dict(children)), (), spent)
            yield _Label(x.v, x.u, _Step(vector, tree))

    def visit(node):
        nonlocal largest
        stats.states += 1
        work.states += 1
        info = summary(node.stock)
        if info is None:
            return []
        prob, cover, _, owed = info
        mass = sum(prob, F(0)) / h
        room = p.width * sum(
            cap - used for cap, used in zip(q.budget.caps[:3], node.spent[:3], strict=True)
        )
        if owed > room or any(
            have + add * room < need
            for have, add, need in zip(cover, (p.fanout, 1, 1), p.needs, strict=True)
        ):
            return []
        grouped = {}
        local = grid(mass)
        if not owed and all(have >= need for have, need in zip(cover, p.needs, strict=True)):
            _insert(grouped, leaves(node, prob, cover, mass), local, stats)
        if room:
            work.expanded += 1
            for wave, roles, axis, used in p._waves(node):
                work.waves += 1
                outcomes = p._children(node, wave, roles, axis, used)
                if not outcomes:
                    work.pruned += 1
                    continue
                parts = []
                for z, dest, child in outcomes:
                    front = yield child
                    if not front:
                        break
                    rate = sum(summary(child.stock)[0], F(0)) / h
                    sub = [
                        _Label(x.v, x.u, (x.plan.vector, ((z, (dest, x.plan.tree)),)))
                        for x in front
                    ]
                    parts.append((rate, sub))
                else:
                    assert sum(r for r, _ in parts) == mass
                    largest = max(largest, len(parts))
                    _insert(grouped, assemble(parts, wave, node.spent), local, stats)
        return _front(grouped, local, stats)

    root = _drive(visit, p.start)
    summary.cache_clear()
    work.local_states = sum(len(site.states) for site in p.locals)
    stats.root = len(root)
    depth = min(sum(q.budget.caps[:3]), sum(n * len(b.spec) for n, b in p._templates))
    factor = 1 + min(p.n, p.width * depth) + depth * (1 + (largest - 1).bit_length())
    stats.guarantee = tuple(w * factor for w in widths)
    stats.error = tuple(max((x.u[j] - x.v[j] for x in root), default=0) for j in range(len(widths)))
    assert all(0 <= e <= b for e, b in zip(stats.error, stats.guarantee, strict=True))
    if seeds and not root:
        raise AssertionError("lost legal baseline")
    delta = tuple(-dot(r.gain, p.offset) for r in prices)
    pool = seeds[:]
    for x in root:
        v = x.plan.vector
        adj = v._replace(value=tuple(a - b for a, b in zip(v.value, p.offset, strict=True)))
        pool.append(_Label(_plus(x.v, delta), _plus(x.u, delta), _Step(adj, x.plan.tree)))

    def assess(candidate):
        objective = min(r.value(candidate.vector) for r in intent.levels[0])
        plan = Plan(*candidate.vector, objective, work, candidate.tree)
        p._issued.add(plan)
        return p._point(plan)

    if export:
        results = tuple(assess(x.plan) for x in pool)
        assert all(
            x.v == tuple(rule.score(result) for rule in prices)
            for x, result in zip(pool, results, strict=True)
        )
        return results
    return _choose(p, pool, rows, required, levels, stats, assess=assess)
