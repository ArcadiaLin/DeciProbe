"""T91. Certify when a finite T66 instance can use conditional block optimization."""

from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction as F
from types import MappingProxyType

from decide import Lottery
from mosaic import Mosaic
from physical import Bill, Budget, Count, Device, Feedback, Gate, Query, Request, Space, Wave, World
from search import evaluate


class _UseOriginal(Exception):
    """This exact reduction is not applicable. The source language remains available."""


def _units(p):
    """Every syntactic dependency must live inside one block."""
    parent = list(range(p.n))

    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a in p.spec.values():
        links = a.needs + a.exclude + tuple(k for k, v in a.when)
        if a.anchor_for is not None:
            links += (a.anchor_for,)
        ids = (*a.ids, *(p.spec[k].ids[0] for k in links))
        for i in ids[1:]:
            parent[root(i)] = root(ids[0])
    members = defaultdict(list)
    keys = defaultdict(list)
    for i in range(p.n):
        members[root(i)].append(i)
    for k, r in p.spec.items():
        keys[root(r.ids[0])].append(k)
    return tuple((tuple(v), tuple(keys[j])) for j, v in members.items())


def _projection(w, ids, keys):
    return tuple(w.truth[i] for i in ids), tuple(w.reads[k] for k in keys)


def _factor(p):
    from factor import finest

    units = _units(p)
    table = tuple((tuple(_projection(w, *unit) for unit in units), w.mass) for w in p.worlds)
    return tuple(tuple(sorted(i for j in block for i in units[j][0])) for block in finest(table))


def _rename(req, ids, keys):
    return replace(
        req,
        key=keys[req.key],
        ids=tuple(ids[i] for i in req.ids),
        needs=tuple(keys[k] for k in req.needs),
        exclude=tuple(keys[k] for k in req.exclude),
        when=tuple((keys[k], raw) for k, raw in req.when),
        anchor_for=keys[req.anchor_for] if req.anchor_for is not None else None,
    )


def _template(p, ids):
    table = {v: i for i, v in enumerate(ids)}

    def order(a):
        return (a.kind, a.tier, tuple(table[i] for i in a.ids), a.key)

    specs = sorted((a for a in p.spec.values() if a.ids[0] in table), key=order)
    names = {a.key: str(i) for i, a in enumerate(specs)}
    requests = tuple(_rename(a, table, names) for a in specs)
    monitor = tuple(names[k] for k in names if k in p.q.monitor)
    mass = defaultdict(lambda: [F(0)] * p.h)
    for w in p.worlds:
        projected = mass[_projection(w, ids, names)]
        for j, x in enumerate(w.mass):
            projected[j] += x
    laws = tuple((truth, raw, tuple(weights)) for (truth, raw), weights in sorted(mass.items()))
    return tuple(names), (requests, monitor, laws)


def _partition(p):
    blocks = _factor(p)
    templates = []
    names = []
    locations = {}
    for i, ids in enumerate(blocks):
        keys, template = _template(p, ids)
        names.append(keys)
        templates.append(template)
        locations.update({k: (i, j) for j, k in enumerate(keys)})
    bills = {}
    for batch in p.batches:
        if len({locations[k][0] for k in batch}) < len(batch):
            raise _UseOriginal("MULTIPLE_KEYS_IN_ONE_BLOCK")
        for j in range(len(p.worlds)):
            z = p.predict(batch, j)
            if not sum(z.bill):
                raise _UseOriginal("ZERO_WAVE_PRICE")
            signal = tuple(sorted((locations[k], v) for k, v in zip(batch, z.reads, strict=True)))
            if bills.setdefault(signal, z.bill) != z.bill:
                raise _UseOriginal("PRICE_REVEALS_EXTRA_INFORMATION")

    def interchangeable(i, j):
        # Tables are compared after swapping the two physical blocks, including
        # receipt slots and inactive identities, before labels are removed.
        change = {i: j, j: i}
        for signal, fee in bills.items():
            dst = tuple(sorted(((change.get(t, t), k), v) for (t, k), v in signal))
            if bills.get(dst) != fee:
                return False
        return True

    classes = []
    for i, template in enumerate(templates):
        for copies in classes:
            first = copies[0]
            if templates[first] == template and interchangeable(first, i):
                copies.append(i)
                break
        else:
            classes.append([i])
    shapes = set()
    price = {}
    members = {}
    keys = {}
    atlas = {}
    monitor = []
    types = []
    for t, copies in enumerate(classes):
        first = copies[0]
        spec, marked, law = templates[first]
        renamed = {a.key: f"b{t}.{a.key}" for a in spec}
        loc = tuple(_rename(a, range(len(blocks[first])), renamed) for a in spec)
        monitor.extend(renamed[k] for k in marked)
        for i, copy in enumerate(copies):
            members[t, i] = blocks[copy]
            for j, k in enumerate(names[copy]):
                keys[t, i, renamed[str(j)]] = k
                atlas[copy, j] = (t, renamed[str(j)])
        worlds = tuple(
            World(m, y, {a.key: v for a, v in zip(loc, z, strict=True)}) for y, z, m in law
        )
        # Local syntax was already compiled. Width and billing belong to the global table.
        device = Device(p.device.ref, threshold=p.device.threshold, complete=True)
        local = Space(Query(Budget(Bill())), device, loc, worlds)
        types.append((len(copies), local))

    for signal, fee in bills.items():
        shape = tuple(sorted(atlas[slot] for slot, _ in signal))
        shapes.add(shape)
        label = tuple(sorted((atlas[slot], v) for slot, v in signal))
        if price.setdefault(label, fee) != fee:
            raise AssertionError("inconsistent permutation certificate")

    def allowed(roles):
        return tuple(sorted((r.t, r.key) for r in roles)) in shapes

    def tariff(roles, reads):
        return price[tuple(sorted(((r.t, r.key), v) for r, v in zip(roles, reads, strict=True)))]

    clauses = tuple(replace(c, scope=None) for c in p.needs)
    q = replace(p.q, monitor=tuple(monitor), coverage=clauses)
    engine = Mosaic(q, types, width=p.device.width, shape=allowed, price=tariff, complete=True)
    if p.reference_utility() != engine.reference_utility():
        raise AssertionError("wrong product law or quota")
    layout = tuple(tuple(blocks[i] for i in copies) for copies in classes)
    return engine, layout, MappingProxyType(members), MappingProxyType(keys)


class _Next(Exception):
    pass


@dataclass(frozen=True)
class Compilation:
    source: Space
    engine: Mosaic | None
    reason: str
    layout: tuple = ()
    members: object = None
    keys: object = None

    def lift(self, plan):
        """Recover a native verified T66 policy from a compact T87 witness."""
        if self.engine is None:
            raise ValueError("no quotient")
        self.engine.certified(plan)

        def callback(history):
            position = 0

            def observe(orders):
                nonlocal position
                slot = tuple(self.keys[o.t, o.block, o.key] for o in orders)
                order = sorted(range(len(slot)), key=slot.__getitem__)
                wave = Wave(
                    tuple(slot[i] for i in order), tuple(g for i in order for g in orders[i].gates)
                )
                if position == len(history):
                    raise _Next(wave)
                prior, z = history[position]
                position += 1
                if wave != prior:
                    raise AssertionError("not a common visible prefix")
                reads = [None] * len(order)
                for i, raw in zip(order, z.reads, strict=True):
                    reads[i] = raw
                return Feedback(tuple(reads), z.bill)

            try:
                end = plan.execute(observe)
            except _Next as e:
                return e.args[0]
            if position != len(history) or end.spent != sum_bills(history):
                raise AssertionError("changed execution or accounting")
            return tuple(sorted(self.members[t, i][j] for t, i, j in end.returned))

        actual = evaluate(self.source, callback)
        if any(
            getattr(actual, k) != getattr(plan, k) for k in ("value", "cost", "covered", "uses")
        ):
            raise AssertionError("lift changed a certified vector")
        return actual

    def solve(self, intent, *, calls=None, expansions=None, baselines=()):
        """Identity callbacks stay in the original language. Return a native Choice either way."""
        baselines = tuple(baselines)
        if self.engine is None or baselines:
            return intent.plan(self.source, calls=calls, expansions=expansions, baselines=baselines)
        result = intent.plan(self.engine, calls=calls, expansions=expansions)
        if not result.plan:
            return result
        return replace(
            result, plan=Lottery(tuple((w, self.lift(x.policy)) for w, x in result.plan.parts))
        )


def sum_bills(history):
    total = Bill()
    for _, z in history:
        total = total.add(z.bill)
    return total


def compile_space(p):
    if type(p) is not Space:
        raise TypeError("only the standard T66 language has this compiler")
    # Custom rule implementations can observe the original identities. In
    # particular a gate can change the mandatory verification set on renaming.
    if (
        type(p.q) is not Query
        or type(p.q.budget) is not Budget
        or type(p.device) is not Device
        or any(type(c) is not Count for c in p.q.coverage)
        or any(type(w) is not World for w in p.worlds)
        or any(
            type(a) is not Request or any(type(g) is not Gate for g in a.gates)
            for a in p.spec.values()
        )
    ):
        return Compilation(p, None, "CUSTOM_RULE")
    if not p.n:
        return Compilation(p, None, "EMPTY_DOMAIN")
    if any(len(c.scope) != p.n for c in p.needs):
        return Compilation(p, None, "NON_GLOBAL_COVERAGE")
    try:
        return Compilation(p, *_pack(p))
    except _UseOriginal as reason:
        return Compilation(p, None, str(reason))


def _pack(p):
    engine, layout, members, keys = _partition(p)
    if sum(map(len, layout)) == 1:
        raise _UseOriginal("SINGLE_BLOCK")
    return engine, "CERTIFIED", layout, members, keys
