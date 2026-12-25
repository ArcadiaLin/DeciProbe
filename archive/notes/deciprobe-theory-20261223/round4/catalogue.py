"""T89. All structural widths, exact threshold cells and monotone gate frontiers."""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import product
from math import prod

from decide import expected, saving
from generate import Domain, Layout, generate
from physical import Bill, Budget, Count, Device, Gate, Missing, Query, Request, Space, Wave, World
from runtime import Intent, run


@dataclass(frozen=True)
class Family:
    """One ordered family. Width and gate are internal placeholders until binding."""

    template: Layout

    def __init__(self, kind, tier, *, mode="all", **options):
        template = Layout(kind, tier, 2, (Gate(),), mode=mode, **options)
        object.__setattr__(self, "template", template)

    def layouts(self, domain):
        for size in range(2, max(2, len(domain.items)) + 1):
            layout = replace(self.template, width=size)
            # Structural emptiness is hereditary for these three modes.
            # A negative admission decision about one request is not.
            if next(layout.groups(domain), None) is None:
                break
            yield layout


def widths(domain, tiers, families, *, admit, extra=(), anchors=()):
    """Public pass. Structural membership does not inspect any hypothetical or actual receipt."""
    templates = (layout for f in families for layout in f.layouts(domain))
    return generate(domain, tiers, templates, admit=admit, extra=extra, anchors=anchors)


def axes(kind, signals):
    """Threshold representatives in order of increasing compulsory expansion."""
    if kind == "S1":
        return tuple(sorted({F(1)} | {v[0] for v in signals if v}, reverse=True)), (F(0),)
    if kind != "S2":
        raise ValueError("expected S1 or S2")
    cuts = {F(0)}
    levels = {F(1)}
    for v in signals:
        if v:
            first = v.index(max(v))
            if not first:
                cuts.add(v[0])
            elif first < len(v) - 1:
                levels.add(v[0] + v[first])
    return tuple(sorted(cuts)), tuple(sorted(levels))


def _staircase(n, m, yes):
    """Minimal elements of an upward-closed subset of two chains."""
    if n == 1 or m == 1:
        length = max(n, m)
        lo, hi = 0, length
        while lo < hi:
            mid = (lo + hi) // 2
            if yes(*divmod(mid, m)):
                hi = mid
            else:
                lo = mid + 1
        if lo < length:
            yield divmod(lo, m)
        return
    j = m
    for i in range(n):
        previous = j
        while j and yes(i, j - 1):
            j -= 1
        if j < previous:
            yield i, j
        if not j:
            break


def _mask(a, signals, gate):
    return frozenset((v, i) for v in signals for i in gate.expand(a.kind, a.ids, v))


@dataclass(frozen=True)
class Menu:
    problem: Space
    # key, dimensions, kept gates, explicit permit queries
    counts: tuple
    rejected: tuple


def bind(registry, query, device, worlds, *, permit=None, staircase=False):
    """Bind a complete model for admitted keys, then compile permitted thresholds.

    permit(request, forced_pairs) is a static function of the hypothetical mask.
    staircase=True additionally attests upward closure and keeps only its T67 frontier.
    """
    if type(staircase) is not bool:
        raise TypeError("explicit gate monotonicity declaration required")
    base = registry.bind(query, device, worlds)
    counts, banned, requests = [], set(), []
    for a in registry.requests:
        if not a.grouped:
            requests.append(a)
            continue
        signals = frozenset(w.reads[a.key] for w in base.worlds)
        cuts, levels = axes(a.kind, signals)
        n, m = len(cuts), len(levels)
        tests = 0

        def yes(i, j, a=a, signals=signals, cuts=cuts, levels=levels):
            nonlocal tests
            if permit is None:
                return True
            tests += 1
            allowed = permit(a, _mask(a, signals, Gate(cuts[i], levels[j])))
            if type(allowed) is not bool:
                raise Missing("explicit gate permission required")
            return allowed

        if staircase:
            retained = _staircase(n, m, yes) if permit is not None else ((0, 0),)
        else:
            retained = ((i, j) for i in range(n) for j in range(m) if yes(i, j))
        gates = tuple(Gate(cuts[i], levels[j]) for i, j in retained)
        if not gates:
            banned.add(a.key)
        counts.append((a.key, (n, m), len(gates), tests))
        requests.append(replace(a, gates=gates) if gates else a)

    # Registration is retained for dependencies and monitor identity. No banned
    # request may be issued, even in a wider batch. Price on the original descriptor.
    def original(batch):
        return tuple(base.spec[a.key] for a in batch)

    def shape(batch):
        return all(a.key not in banned for a in batch) and device.shape(original(batch))

    def price(batch, raw, mode):
        return device.price(original(batch), raw, mode)

    ready = Space(query, replace(device, shape=shape, price=price), requests, base.worlds)
    excluded = registry.excluded + tuple((k, "NO_GATE") for k in sorted(banned))
    return Menu(ready, tuple(counts), excluded)


def _cells():
    grid = tuple(F(i, 8) for i in range(9))
    counts = []
    for kind in ("S1", "S2"):
        r = Request("g", kind, (0, 1))
        signals = (
            [(F(i, 4),) for i in range(5)]
            if kind == "S1"
            else [
                tuple(F(i, 4) for i in row) for row in product(range(5), repeat=4) if sum(row) == 4
            ]
        )
        signals.append(())

        def outcomes(vectors, r=r, signals=signals):
            return {_mask(r, signals, Gate(*x)) for x in vectors}

        dims = axes(kind, signals)
        actual = outcomes(product(*dims))
        assert actual == outcomes(product(grid, repeat=2))
        assert len(actual) == prod(map(len, dims))
        counts.append(len(actual))
    print("dense-grid signatures S1 S2", *counts)

    checked = 0
    for n, m in product(range(1, 5), repeat=2):
        for thresholds in product(range(m + 1), repeat=n):
            if tuple(sorted(thresholds, reverse=True)) != thresholds:
                continue
            legal = {(i, j) for i, j in product(range(n), range(m)) if j >= thresholds[i]}
            minimum = {
                (i, j)
                for i, j in legal
                if not any(u <= i and v <= j and (u, v) != (i, j) for u, v in legal)
            }
            calls = []

            def allowed(i, j, legal=legal, calls=calls):
                calls.append((i, j))
                return (i, j) in legal

            assert set(_staircase(n, m, allowed)) == minimum and len(calls) <= n + m
            checked += 1
    print("monotone screens", checked)


def _structure():
    d = Domain("ordered", "join", tuple(("x" if i < 4 else "y", str(i)) for i in range(6)))
    extra = (
        Request("paid", "view", (0, 1, 2, 3, 4, 5)),
        Request("old", "view", (0,)),
        Request("child", "S4", (1,), needs=("old",)),
    )

    def admit(a):
        if a.key == "old" or (a.grouped and a.ids == (0, 1)):
            return "UNOBSERVED"
        return "TOO_LONG" if a.grouped and len(a.ids) == 4 else "AVAILABLE"

    reg = widths(
        d, (0,), [Family("S1", 0, side="L", when=(("paid", (1,)),))], admit=admit, extra=extra
    )
    assert len(reg.missing) == 2 and dict(reg.excluded)["child"] == "DEPENDENCY"
    raw = {a.key: (0,) for a in reg.requests}
    w = World((1,), (0,) * 6, raw)
    q = Query(Budget(Bill(part=1, exec=1)))
    device = Device(0, complete=True)
    p = bind(reg, q, device, (w,)).problem
    groups = [a for a in reg.requests if a.grouped]
    assert len(groups) == 10 and not any(p.spec[a.keys[0]].grouped for a in p.waves(p.start))
    assert any(len(a.ids) == 3 and a.ids[:2] == (0, 1) for a in groups)
    try:
        bind(reg, q, device, (replace(w, reads={}),))
    except Missing:
        pass
    else:
        raise AssertionError("an admitted key lacks model support")
    print("join pending", len(groups), "unavailable", reg.excluded)


def _example():
    d = Domain("fees", "filter", tuple((str(i),) for i in range(4)))
    reg = widths(
        d,
        (0,),
        [Family("S1", 0, mode="packed", when=(("v", (1,)),), fresh=True)],
        extra=(Request("v", "view", (0, 1, 2, 3)),),
        admit=lambda a: "AVAILABLE",
    )
    truth = (0, 0, 0, 1)
    raw = {a.key: (max(truth[i] for i in a.ids),) for a in reg.requests}
    worlds = [World((F(1, 2),), truth, {**raw, "v": (i,)}) for i in (0, 1)]
    budget = Budget(Bill(part=1, exec=8), minimize=("part", "exec"))
    q = Query(budget, k=1, coverage=(Count("logical", 4),), min_score=1, fn=0)

    def price(batch, z, mode):
        a = batch[0]
        return Bill(**{a.account: 2 if a.kind == "S0" else 1})

    dev = Device(0, complete=True, price=price)
    p = bind(reg, q, dev, worlds, staircase=True).problem
    goal = Intent(((saving(p, (1,)),),), (expected(p, (1,), floor=1),), False)
    solution = goal.plan(p)
    assert solution.fixed == (-F(13, 2),)
    obs = []
    for i in (0, 1):
        log = run(
            p, goal, solution.plan, observe=lambda a, i=i: p.predict(a.keys, i), randbelow=None
        )
        assert log.final.returned == (3,)
        calls = [p.spec[r.action.keys[0]] for r in log.records]
        groups = [a for a in calls if a.grouped]
        assert [len(a.ids) for a in groups] == ([3] if i else [])
        obs.append(budget.cost(log.spent))
    assert obs == [9, 4]

    def other(batch):
        return all(not a.grouped or len(a.ids) != 3 for a in batch)

    no_three = bind(reg, q, replace(dev, shape=other), worlds, staircase=True).problem
    restricted = goal.plan(no_three)
    assert restricted.fixed == (-F(15, 2),)
    print(
        "selected width 3, paid bills",
        *obs,
        "mean",
        -solution.fixed[0],
        "without 3",
        -restricted.fixed[0],
    )


def _witness():
    d = Domain("witness", "filter", (("a",), ("b",)))
    reg = widths(d, (0,), [Family("S2", 0, fresh=True)], admit=lambda a: "AVAILABLE")
    key = next(a.key for a in reg.requests if a.grouped)
    laws = (
        ((1, 0), (4, 2, 2, 2)),
        ((0, 1), (6, 2, 2, 0)),
        ((1, 1), (1, 5, 2, 2)),
        ((1, 1), (2, 1, 6, 1)),
    )
    worlds = []
    for truth, raw in laws:
        scores = tuple(F(x, 10) for x in raw)
        table = {a.key: scores if a.grouped else (truth[a.ids[0]],) for a in reg.requests}
        worlds.append(World((F(1, 4),), truth, table))

    def permit(a, mask):
        missed = sum(
            w.mass[0] * sum(w.truth[i] for i in a.ids if (w.reads[a.key], i) not in mask)
            for w in worlds
        )
        return missed <= F(1, 2)

    q = Query(Budget(Bill(exec=7)), k=2, coverage=(Count("logical", 2),), min_score=1, fn=0)
    device = Device(
        0, complete=True, price=lambda batch, z, m: Bill(exec=1 if batch[0].grouped else 3)
    )
    args = (reg, q, device, worlds)
    all_gates = bind(*args, permit=permit)
    short = bind(*args, permit=permit, staircase=True)
    p = short.problem
    assert short.counts[0][1:3] == ((3, 3), 3)
    assert all_gates.counts[0][2:] == (6, 9)
    assert set(p.spec[key].gates) == set(
        all_gates.problem._gates(all_gates.problem.start, all_gates.problem.spec[key])
    )
    goal = Intent(((saving(p, (1,)),),), (expected(p, (1,), floor=1),), False)
    sol = goal.plan(p)
    root = sol.plan.parts[0][1].policy.move
    assert root == Wave((key,), (Gate(0, 1),)) and sol.fixed == (-4,)
    assert goal.plan(all_gates.problem).fixed == sol.fixed
    banned = bind(*args, permit=lambda a, m: False, staircase=True)
    assert banned.rejected == ((key, "NO_GATE"),)
    assert goal.plan(banned.problem).fixed == (-6,)
    print(
        "S2 classes 9 legal 6 frontier 3 tests",
        short.counts[0][3],
        "chosen",
        root.gates[0].cut,
        root.gates[0].witness,
        "fee",
        -sol.fixed[0],
    )


def _hard_only():
    d = Domain("hard", "filter", (("a",), ("b",)))
    reg = widths(d, (0,), [Family("S1", 0)], admit=lambda a: "AVAILABLE")
    q = Query(Budget(Bill(exec=1)), coverage=(Count("logical", 2),))
    device = Device(0, complete=True)
    good = World((1,), (0, 0), {a.key: (0,) for a in reg.requests})
    bad = World((0,), (0, 0), {a.key: (int(a.grouped),) for a in reg.requests})
    p = bind(reg, q, device, (good, bad), staircase=True).problem
    goal = Intent(((saving(p, (1,)),),), (), False)
    assert goal.plan(p).status == "HARD_INFEASIBLE"
    assert goal.plan(bind(reg, q, device, (good,), staircase=True).problem).fixed == (-1,)
    print("hard-only score 1 forces expansion even at cut 1")


if __name__ == "__main__":
    _cells()
    _structure()
    _example()
    _witness()
    _hard_only()
