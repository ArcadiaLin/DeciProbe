"""Independent T87 check by expanding labeled blocks into an ordinary T66 Space.

The flattened fixtures use a common reference protocol and order-invariant prices.
The extra dynamic example conditions billing on an outstanding obligation.
No compressed state or posterior is shared.
"""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import product
from math import prod

from enumerate_exact import all_points
from physical import Bill, Budget, Count, Device, Feedback, Gate, Query, Request, Space, Wave, World
from search import Price, search

HALF = F(1, 2)


@dataclass(frozen=True)
class Trial:
    name: str
    q: Query
    blocks: tuple
    width: int


@dataclass(frozen=True)
class Slot:
    t: int
    block: int
    key: str


def shape(roles):
    # These fixtures only use publicly known type and request key.
    return not ({"g", "w"} <= {r.key for r in roles})


def price(roles, reads):
    """Deliberately non-additive. A mixed-result wave can cost more than all-open."""
    if roles[0].key == "view":
        return Bill(part=1)
    if roles[0].key == "anchor":
        return Bill(tune=1)
    rates = {"a": 2, "b": 2, "hi": 3}
    bill = sum(rates.get(r.key, 1) for r in roles) - (len(roles) - 1)
    if len(roles) > 1 and sum(bool(raw and raw[0] == 1) for raw in reads) == 1:
        bill += 1
    return Bill(exec=bill)


def flatten(case):
    """Enumerate labeled request names and product worlds, including all hard rows."""
    scopes = []
    agents = {}
    members = {}
    requests = []
    worlds = []
    offset = 0
    for t, (n, local) in enumerate(case.blocks):
        assert local.device.ref == 1 and local.device.threshold == HALF
        for b in range(n):
            scopes.append((t, b, local))
            names = {k: f"{t}.{b}.{k}" for k in local.spec}
            for i in range(local.n):
                members[t, b, i] = offset + i
            for k, a in local.spec.items():
                agents[names[k]] = Slot(t, b, k)
                requests.append(
                    replace(
                        a,
                        key=names[k],
                        ids=tuple(offset + i for i in a.ids),
                        needs=tuple(names[j] for j in a.needs),
                        when=tuple((names[j], raw) for j, raw in a.when),
                        anchor_for=None if a.anchor_for is None else names[a.anchor_for],
                        exclude=tuple(names[j] for j in a.exclude),
                    )
                )
            offset += local.n
    for selected in product(*(s.worlds for _, _, s in scopes)):
        truth = tuple(y for w in selected for y in w.truth)
        mass = tuple(prod(F(w.mass[h]) for w in selected) for h in range(2))
        reads = {}
        for (t, b, _), w in zip(scopes, selected, strict=True):
            reads.update({f"{t}.{b}.{k}": z for k, z in w.reads.items()})
        worlds.append(World(mass, truth, reads))

    def allowed(batch):
        roles = tuple(agents[r.key] for r in batch)
        if len({(r.t, r.block) for r in roles}) != len(roles) or not shape(roles):
            return False
        for r in roles:
            local = case.blocks[r.t][1]
            if not local.device.shape((local.spec[r.key],)):
                return False
        return True

    def charge(batch, reads, mode):
        return price(tuple(agents[r.key] for r in batch), reads)

    monitor = tuple(k for k, slot in agents.items() if slot.key in case.q.monitor)
    q = replace(case.q, monitor=monitor)
    dev = Device(1, width=case.width, shape=allowed, price=charge, complete=True)
    return Space(q, dev, requests, worlds), members


def _local(actions, rows, *, disabled=()):
    dev = Device(1, shape=lambda batch: all(a.key not in disabled for a in batch), complete=True)
    return Space(Query(Budget(Bill())), dev, actions, [World(*w) for w in rows])


def _bit():
    return _local(
        [Request("bit", "S0", (0,), tier=1)],
        [
            ((F(2, 3), F(1, 3)), (0,), {"bit": (0,)}),
            ((F(1, 3), F(2, 3)), (1,), {"bit": (1,)}),
        ],
    )


def _target():
    # The two laws agree on lo. The other block can expose the hidden law.
    return _local(
        [Request("lo", "S0", (0,)), Request("hi", "S0", (0,), tier=1)],
        [((1 - y, y), (y,), {"lo": (HALF,), "hi": (y,)}) for y in (0, 1)],
        disabled=("hi",),
    )


def _signal():
    return _local(
        [Request("view", "view", (0,))],
        [((1 - y, y), (0,), {"view": (y,)}) for y in (0, 1)],
    )


def _tier(*, hard=False, anchor=False):
    key = "anchor" if anchor else "hi"
    actions = [
        Request("lo", "S0", (0,)),
        Request(key, "S0", (0,), tier=1, anchor_for="lo" if anchor else None),
    ]
    rows = [
        ((F(1, 2), F(1, 4)), (0,), {"lo": (HALF,), key: (0,)}),
        ((F(1, 4), F(1, 2)), (1,), {"lo": (HALF,), key: (1,)}),
        ((F(1, 4), F(1, 4)), (1,), {"lo": (1,), key: ()}),
    ]
    if hard:
        rows.append(((0, 0), (0,), {"lo": (), key: ()}))
    return _local(actions, rows)


def _pair(kind):
    k = "g" if kind == "S1" else "w"
    actions = [
        Request(k, kind, (0, 1), tier=1),
        Request("a", "S0", (0,), tier=1),
        Request("b", "S0", (1,), tier=1),
    ]
    close = (0,) if k == "g" else (1, 0, 0, 0)
    active = (1,) if k == "g" else (0, 1, 0, 0)
    return _local(
        actions,
        [
            ((F(3, 4), F(1, 3)), (0, 0), {"a": (0,), "b": (0,), k: close}),
            ((F(1, 4), F(2, 3)), (1, 0), {"a": (1,), "b": (0,), k: active}),
        ],
    )


def _unlocked():
    return _local(
        [
            Request("view", "view", (0,)),
            Request("lo", "S0", (0,), needs=("view",), exclude=("hi",)),
            Request("hi", "S0", (0,), tier=1, when=(("view", (1,)),), exclude=("lo",)),
        ],
        [
            ((F(1, 3), F(1, 2)), (1,), {"view": (1,), "lo": (0,), "hi": (1,)}),
            ((F(2, 3), F(1, 2)), (0,), {"view": (0,), "lo": (0,), "hi": (0,)}),
        ],
    )


def _opposite(h):
    # Every model has a successful S0. The Cartesian hard support still has double failure.
    return _local(
        [Request("bit", "S0", (0,), tier=1)],
        [((1 - y, y), (y,), {"bit": (y,) if h == y else ()}) for y in (0, 1)],
    )


def _obligatory(kind):
    # A failed group must verify both items. Here a valid group response closes the group.
    group = "g" if kind == "S1" else "w"
    close = (0,) if group == "g" else (1, 0, 0, 0)
    return _local(
        [
            Request(group, kind, (0, 1), tier=1),
            Request("a", "S0", (0,), tier=1, when=((group, ()),)),
            Request("b", "S0", (1,), tier=1, when=((group, ()),)),
        ],
        [
            ((HALF, F(1, 3)), (0, 0), {"a": (0,), "b": (0,), group: close}),
            ((HALF, F(2, 3)), (1, 1), {"a": (1,), "b": (1,), group: ()}),
        ],
    )


def trials():
    bit, target, beacon = _bit(), _target(), _signal()
    tier, hard, anchor = _tier(), _tier(hard=True), _tier(anchor=True)
    g, w = _pair("S1"), _pair("S2")
    for n in range(4):
        # Includes zero quota and a shared partial quota.
        q = Query(Budget(Bill(exec=n + 1)), n, min_score=1, monitor=("bit",))
        yield Trial(f"batch-{n}", q, ((3, bit),), 2)
        limits = (Count("direct", int(n > 1)),)
        q = Query(
            Budget(
                Bill(exec=1 + n // 2, part=1),
                pools=((("part", "exec"), 1 + n),),
                minimize=("part", "exec"),
            ),
            1 + n // 2,
            limits,
            fp=2,
            monitor=("view",),
        )
        yield Trial(f"signal-{n}", q, ((2, target), (1, beacon)), 2)
        q = Query(
            Budget(Bill(exec=n + 1)),
            1,
            (Count("direct", n // 2),),
            min_score=HALF,
            tp=2,
            fp=1,
            fn=F(1, 3),
            monitor=("hi",),
        )
        yield Trial(f"tier-{n}", q, ((2, tier),), 2)
        q = Query(
            Budget(Bill(exec=n + 1)),
            1,
            (Count("reference" if n % 2 else "direct", min(n, 2)),),
            monitor=("hi",),
        )
        yield Trial(f"failure-{n}", q, ((2, hard),), 2)
        q = Query(
            Budget(
                Bill(exec=3, tune=1),
                minimize=("exec", "tune"),
                earmark=(n + 1, 1),
            ),
            None,
            (Count("direct", 1),),
            min_score=HALF,
            monitor=("anchor",),
        )
        yield Trial(f"tune-{n}", q, ((2, anchor),), 2)
        for name, blocks, monitor in [
            ("s1", ((2, g),), ("g",)),
            ("s2", ((2, w),), ("w",)),
            ("both", ((1, g), (1, w)), ("g", "w")),
        ]:
            cover = (Count("logical", 2 if n == 2 else 0),)
            q = Query(Budget(Bill(exec=n + 2)), 1 + n % 2, cover, min_score=1, monitor=monitor)
            yield Trial(f"{name}-{n}", q, blocks, 2)
    q = Query(Budget(Bill(part=1, exec=1)), 1, monitor=("lo",))
    yield Trial("signed-trigger", q, ((1, target), (1, beacon)), 2)
    q = Query(Budget(Bill(exec=2)), 1, (Count("direct", 1),))
    yield Trial("joint-hard", q, ((1, _opposite(0)), (1, _opposite(1))), 2)
    q = Query(Budget(Bill(part=1, exec=3)), 1, (Count("direct", 1),), monitor=("hi",))
    yield Trial("unlock", q, ((2, _unlocked()),), 2)
    for key, kind in (("g", "S1"), ("w", "S2")):
        for cap in (4, 5):
            q = Query(Budget(Bill(exec=cap)), 1, (Count("logical", 2),), monitor=(key,))
            yield Trial(f"debt-{kind}-{cap}", q, ((1, _obligatory(kind)),), 1)


def objectives(case):
    yield Price((1, 1))
    yield Price((0, 2), (F(1, 4), 0), (F(1, 3), 0), (1, 0, 0, -1))
    yield Price((2, 1), (0, F(1, 5)), (0, F(1, 4)), (-1, 0, 2, 0))
    if case.name == "signed-trigger":
        yield Price((0, 0), uses=(0, 0, 1, -1))


def _vector(point):
    return tuple(point.value) + tuple(point.cost) + tuple(point.covered) + tuple(point.uses)


def _receipt(plan, flat, members):
    """Replay only chosen orders. T66 checks the full physical support before a wave."""
    totals = [F(0)] * 10
    count = 0
    for j, world in enumerate(flat.worlds):
        state = flat.start
        rounds = 0
        activation = None

        def observe(orders, j=j, world=world):
            nonlocal state, rounds, activation
            names = tuple(f"{o.t}.{o.block}.{o.key}" for o in orders)
            keys = tuple(sorted(names))
            sent = dict(zip(names, orders, strict=True))
            wave = Wave(keys, tuple(g for k in keys for g in sent[k].gates))
            assert wave in flat.waves(state)
            response = flat.predict(keys, j)
            children = flat.children(state, wave)
            assert response in children, ("unfunded wave", wave, response)
            state = children[response]
            assert j in state.possible
            if activation is None and set(names).intersection(flat.q.monitor):
                activation = rounds
            rounds += 1
            return Feedback(tuple(world.reads[k] for k in names), response.bill)

        run = plan.execute(observe)
        assert flat.stop(state) and state.log.spent == run.spent
        returned = tuple(members[item] for item in run.returned)
        (logical, _, _), eligible = flat.evidence(state.log)
        assert len(returned) == len(set(returned)) <= flat.k
        assert eligible.issuperset(returned)
        raw = (
            flat.q.utility(world.truth, returned),
            flat.q.budget.cost(run.spent),
            len(logical),
            int(activation == 0),
            int(activation is not None and activation != 0),
        )
        for i, metric in enumerate(raw):
            for h, mass in enumerate(world.mass):
                totals[2 * i + h] += mass * metric
        count += 1
    assert tuple(totals) == _vector(plan), (totals, _vector(plan))
    return count


def _gate_charge():
    """One group can clear or force checks. Only force-check has the required discount."""
    from mosaic import Mosaic

    close, force = Gate(F(3, 4)), Gate(F(1, 4))
    local = _local(
        [
            Request("g", "S1", (0, 1), tier=1, gates=(close, force)),
            Request("a", "S0", (0,), tier=1),
            Request("b", "S0", (1,), tier=1),
        ],
        [((1, 1), (1, 0), {"a": (1,), "b": (0,), "g": (HALF,)})],
    )
    q = Query(Budget(Bill(exec=3)), 1, (Count("direct", 2),), min_score=1)

    def discounted(roles, reads):
        (r,) = roles
        if r.key == "g":
            return Bill(exec=1)
        return Bill(exec=1 if (1, int(r.key == "b")) in r.log.owed else 4)

    p = Mosaic(q, ((1, local),), width=1, shape=shape, price=discounted, complete=True)
    plan = p.solve(Price((1, 1)))
    assert plan.score == 2 and plan.cost == (3, 3)
    sent = set()

    def observe(orders):
        (o,) = orders
        if not sent:
            assert o.key == "g" and o.gates == (force,)
        else:
            assert o.key in ("a", "b") and not o.gates
        assert o.key not in sent
        sent.add(o.key)
        return Feedback((local.worlds[0].reads[o.key],), Bill(exec=1))

    run = plan.execute(observe)
    assert run.returned == ((0, 0, 0),) and run.spent == Bill(exec=3)
    assert sent == {"g", "a", "b"}
    print("obligation discount", plan.score, run.spent.exec)


def verify():
    from mosaic import Mosaic

    queries = tests = infeasible = traces = point_count = 0
    limited = interim = 0
    for case in trials():
        flat, members = flatten(case)
        rows = all_points(flat)
        vectors = {_vector(p) for p in rows}
        point_count += len(rows)
        compressed = Mosaic(
            case.q,
            case.blocks,
            width=case.width,
            shape=shape,
            price=price,
            complete=True,
        )
        queries += 1
        for objective in objectives(case):
            target = max((objective.score(p) for p in rows), default=None)
            direct = search(flat, objective)
            assert direct.lower == direct.upper == target, case.name
            if case.name in {
                "signal-2",
                "batch-2",
                "tier-2",
                "both-2",
                "signed-trigger",
                "joint-hard",
                "debt-S1-4",
                "tune-3",
            }:
                for limit in (0, 1, 3):
                    bounds = compressed.interval(objective, limit=limit)
                    limited += 1
                    if target is not None:
                        assert bounds.upper is not None and bounds.upper >= target
                    if bounds.point is None:
                        assert bounds.lower is None
                    else:
                        assert target is not None and bounds.lower <= target
                        candidate = bounds.point.policy
                        assert objective.score(bounds.point) == bounds.lower == candidate.score
                        assert _vector(candidate) == _vector(bounds.point)
                        assert _vector(candidate) in vectors
                        interim += _receipt(candidate, flat, members)
            plan = compressed.solve(objective)
            tests += 1
            if target is None:
                assert plan is None, case.name
                infeasible += 1
                continue
            assert plan is not None and plan.stats.states >= 1, case.name
            assert plan.score == target == objective.score(plan), (case.name, target, plan.score)
            assert _vector(plan) in vectors, case.name
            traces += _receipt(plan, flat, members)
            if case.name == "signal-1" and objective == Price((1, 1)):
                assert target == 1 and tuple(plan.value) == (0, 1)
            if case.name == "signed-trigger" and not any(objective.gain):
                assert target == 1 and tuple(plan.uses) == (0, 0, 1, 0)
        if case.name == "joint-hard" or case.name.startswith("debt-"):
            assert bool(rows) == case.name.endswith("-5")
    print("queries", queries, "labeled points", point_count)
    print("weighted comparisons", tests, "infeasible", infeasible, "world replays", traces)
    print("bounded solves", limited, "interim replays", interim)
    _gate_charge()


if __name__ == "__main__":
    verify()
