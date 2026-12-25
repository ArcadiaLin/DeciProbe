"""T67–T68. Sufficient local pruning for the finite language of round3/control.py.

Only inspect declared scenarios, never the actual hidden world. A trace is a
tuple of paid (key, Seen) pairs. Callback routes MUST be pure observed-history
maps. Tests at the end use round3 as the controller under test.
"""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product


def _run(ctrl, state, route):
    """Partition all scenarios by paid trace. Reject a single unaffordable branch."""
    wave = {a.key: a for a in ctrl.waves}
    frontier = [((), state)]
    exits = {}
    while frontier:
        trace, s = frontier.pop()
        key = (None if trace else route) if isinstance(route, str) else route(trace)
        if key is None:
            if not trace:
                raise ValueError("empty route")
            exits[trace] = s
            continue
        if key not in wave:
            raise ValueError("unknown wave")
        cells = ctrl.branches(s, wave[key])
        if not cells:
            return {}
        for observation, child in cells.items():
            frontier.append((trace + ((key, observation),), child))
    return exits


def _room(b, c):
    return all(x >= y for x, y in zip(b, c, strict=True))


def _future(ctrl, v):
    """Overapproximate virtual future keys; respect permanent bans and balance."""
    return tuple(
        a
        for a in ctrl.waves
        if a.key not in v.used
        and v.facts.isdisjoint(a.bans)
        and any(_room(v.left, ctrl.atoms[i].outcomes[a.key].bill) for i in v.ids)
    )


def _physical(ctrl, a, v, future):
    """Sufficient invariant, including future payment of verification debts."""
    if not (
        _room(a.left, v.left)
        and a.eligible >= v.eligible
        and a.covered >= v.covered.intersection(ctrl.q.required)
        and a.owed <= v.owed
    ):
        return False
    missing = v.facts - a.facts
    for wave in future:
        if wave.key in a.used:
            # The exact Seen for this key can be replayed from the replacement trace.
            continue
        if not a.facts.isdisjoint(wave.bans) or not missing.isdisjoint(wave.needs):
            return False
        if missing and any(
            not missing.isdisjoint(ctrl.atoms[i].outcomes[wave.key].owe) for i in v.ids
        ):
            return False
    return True


def _coordinates(ctrl, ids, future):
    def signature(i):
        w = ctrl.atoms[i]
        return w.truth, tuple(w.outcomes[a.key] for a in future)

    return {i: signature(i) for i in ids}


def _mass(ctrl, ids, y, signatures):
    c = Counter()
    for i in ids:
        for h, m in enumerate(ctrl.atoms[i].mass):
            if m:
                c[y, signatures[i], h] += F(m)
    return c


def _deterministic(rows, rhs):
    """Sparse assignment with integer/Fraction capacities. Each row sums to one."""
    fixed = {}
    for x, options in rows.items():
        if len(options) == 1:
            y, contribution = next(iter(options.items()))
            fixed[x] = {y: F(1)}
            rhs = rhs - contribution if contribution <= rhs else None
            if rhs is None:
                return None
    stack = [(fixed, rhs)]
    free = sorted((x for x in rows if x not in fixed), key=lambda x: len(rows[x]))
    while stack:
        result, remaining = stack.pop()
        if len(result) == len(rows):
            if not remaining:
                return result
            continue
        x = free[len(result) - len(fixed)]
        for y, contribution in rows[x].items():
            if contribution <= remaining:
                stack.append(({**result, x: {y: F(1)}}, remaining - contribution))
    return None


def _nonnegative(columns, rhs):
    """Find a nonnegative rational solution by enumeration of column bases."""
    keys = tuple(dict.fromkeys(k for row in [rhs, *columns] for k in row))
    n = len(columns)
    equations = [[F(c.get(k, 0)) for c in [*columns, rhs]] for k in keys]

    def reduce(matrix):
        rank = 0
        for j in range(len(matrix[0]) - 1):
            pivot = next((i for i in range(rank, len(matrix)) if matrix[i][j]), None)
            if pivot is None:
                continue
            matrix[rank], matrix[pivot] = matrix[pivot], matrix[rank]
            base = [v / matrix[rank][j] for v in matrix[rank]]
            for i, row in enumerate(matrix):
                if i != rank and row[j]:
                    matrix[i] = [x - row[j] * y for x, y in zip(row, base, strict=True)]
            matrix[rank] = base
            rank += 1
        return rank

    rank = reduce(equations)
    if any(row[-1] for row in equations[rank:]):
        return None
    if not rank:
        return [F(0)] * n
    for chosen in combinations(range(n), rank):
        minor = [[row[i] for i in (*chosen, -1)] for row in equations[:rank]]
        if reduce(minor) == rank and all(row[-1] >= 0 for row in minor):
            answer = [F(0)] * n
            for j, row in zip(chosen, minor, strict=True):
                answer[j] = row[-1]
            return answer
    return None


def _common(rows, rhs, randomized):
    result = _deterministic(rows, rhs)
    if result is not None or not randomized:
        return result
    pairs = [(x, y) for x in rows for y in rows[x]]
    # Tuples (x,) are distinct from every (y, signature, environment) coordinate.
    columns = [{**rows[x][y], (x,): F(1)} for x, y in pairs]
    weights = _nonnegative(columns, {**rhs, **{(x,): F(1) for x in rows}})
    if weights is None:
        return None
    result = {x: {} for x in rows}
    for weight, (x, y) in zip(weights, pairs, strict=True):
        if weight:
            result[x][y] = weight
    return result


def _certificate(ctrl, state, actual, virtual, randomized, pathwise):
    if not actual or not virtual:
        return None
    future = {y: _future(ctrl, v) for y, v in virtual.items()}
    # The cheap case needs no probability computation or future signatures.
    owner = {i: y for y, v in virtual.items() for i in v.ids}
    simple = {}
    for x, a in actual.items():
        y = owner[a.ids[0]]
        if not all(owner[i] == y for i in a.ids) or not _physical(ctrl, a, virtual[y], future[y]):
            break
        simple[x] = {y: F(1)}
    else:
        return simple
    if pathwise:
        return None
    rhs = Counter()
    rows = {x: {} for x in actual}
    for y, v in virtual.items():
        signatures = _coordinates(ctrl, state.ids, future[y])
        supported = {signatures[i] for i in v.ids}
        rhs.update(_mass(ctrl, v.ids, y, signatures))
        for x, a in actual.items():
            if _physical(ctrl, a, v, future[y]) and all(signatures[i] in supported for i in a.ids):
                rows[x][y] = _mass(ctrl, a.ids, y, signatures)
    if not all(rows.values()):
        return None
    return _common(rows, rhs, randomized)


def certify(ctrl, state, replacement, target, *, randomized=False, pathwise=False):
    """Return {actual_trace: {virtual_trace: probability}} or None.

    Each route is a wave key or a callback trace -> next key or None to exit.
    Debt is allowed at exit. A certificate preserves every legal continuation,
    but cannot create a continuation when the original route has none.
    """
    return _certificate(
        ctrl,
        state,
        _run(ctrl, state, replacement),
        _run(ctrl, state, target),
        randomized,
        pathwise,
    )


def residual(ctrl, state, replacement, target, kernel):
    """Verify all legal edges and measure unnormalized TV per model.

    The caller supplies exact rows keyed by paid traces, as in certify().
    A positive residual is NOT an exact pruning certificate.
    """
    actual, virtual = _run(ctrl, state, replacement), _run(ctrl, state, target)
    if not actual or not virtual or kernel.keys() != actual.keys():
        raise ValueError("missing route or kernel row")
    future = {y: _future(ctrl, v) for y, v in virtual.items()}
    signatures = {y: _coordinates(ctrl, state.ids, future[y]) for y in virtual}
    support = {y: {signatures[y][i] for i in v.ids} for y, v in virtual.items()}
    delta = [Counter() for _ in range(ctrl.h)]
    for y, v in virtual.items():
        for i in v.ids:
            for h, m in enumerate(ctrl.atoms[i].mass):
                delta[h][y, signatures[y][i]] -= F(m)
    for x, a in actual.items():
        row = kernel[x]
        if (
            not row.keys() <= virtual.keys()
            or any(type(p) not in (int, F) or p < 0 for p in row.values())
            or sum(row.values()) != 1
        ):
            raise ValueError("invalid stochastic row")
        for y, p in row.items():
            if not p:
                continue
            if not _physical(ctrl, a, virtual[y], future[y]):
                raise ValueError("incompatible physical states")
            for i in a.ids:
                sig = signatures[y][i]
                if sig not in support[y]:
                    raise ValueError("unmatched hard scenario")
                for h, m in enumerate(ctrl.atoms[i].mass):
                    delta[h][y, sig] += F(p) * m
    return tuple(sum(map(abs, d.values()), F(0)) / 2 for d in delta)


def prune(ctrl, state=None, *, randomized=False, routes=(), pathwise=False, allowed=None):
    """Return dropped key -> retained first key for this state only.

    Never call on a forced or baseline step. All future waves follow ctrl.waves.
    Optional replacement routes may contain further keys after the retained key.
    """
    s = ctrl.start if state is None else state
    permitted = None if allowed is None else frozenset(allowed)
    available = {}
    for a in ctrl.waves:
        if permitted is not None and a.key not in permitted:
            continue
        exits = _run(ctrl, s, a.key)
        if exits:
            available[a.key] = exits
    choices = list(available.items())
    for route in routes:
        exits = _run(ctrl, s, route)
        if exits:
            first = next(iter(exits))[0][0]
            if first in available:
                choices.append((first, exits))
    dropped = {}
    protected = set()
    for key, virtual in reversed(tuple(available.items())):
        if key in protected:
            continue
        for first, actual in choices:
            if first == key or first in dropped:
                continue
            if _certificate(ctrl, s, actual, virtual, randomized, pathwise) is not None:
                dropped[key] = first
                protected.add(first)
                break
    return dropped


def check():
    """Tests use the frozen local controller; the pruner itself has no imports from it."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "round3"))
    from control import Atom, Controller, Infeasible, Query, Seen, Wave, minimax

    def build(waves, table, caps=(1,), **kwargs):
        return Controller(Query(1, caps, **kwargs), waves, table, complete_support=True)

    def value(ctrl, key):
        return ctrl.solve((1,), first=key).value[0]

    class Cut(Controller):
        def __init__(self, ctrl, **options):
            super().__init__(ctrl.q, ctrl.waves, ctrl.atoms, complete_support=True)
            self.original, self.options, self.local = ctrl, options, {}

        def branches(self, s, a):
            if s not in self.local:
                self.local[s] = prune(self.original, s, **self.options)
            return {} if a.key in self.local[s] else super().branches(s, a)

    h, q = F(1, 2), F(1, 4)
    coin = (0, 1)
    channels = random_only = 0
    for u0, u1, v0, v1 in product((0, q, h, 1 - q, 1), repeat=4):
        rows = []
        for i, (u, v) in enumerate(((u0, v0), (u1, v1))):
            for x, y in product(coin, repeat=2):
                p = (u if x else 1 - u) * (v if y else 1 - v)
                if p:
                    z = {
                        "a": Seen(str(x), (1,), (0,)),
                        "b": Seen(str(y), (1,), (0,)),
                    }
                    rows.append(Atom((p, 0) if not i else (0, p), (i,), z))
        ctrl = build([Wave("a"), Wave("b")], rows)
        det = certify(ctrl, ctrl.start, "a", "b")
        ran = certify(ctrl, ctrl.start, "a", "b", randomized=True)
        # Closed-form two-input channel test independent of any matrix routine.
        expected = (v0, v1) in {(0, 0), (1, 1), (u0, u1), (1 - u0, 1 - u1)}
        assert (det is not None) == expected
        possible = v0 == v1
        if u0 != u1:
            gap = F(v1 - v0) / (u1 - u0)
            r = v0 - u0 * gap
            possible = 0 <= r <= 1 and 0 <= r + gap <= 1
        assert (ran is not None) == possible
        if ran is not None:
            assert residual(ctrl, ctrl.start, "a", "b", ran) == (0, 0)
            assert all(sum(dist.values()) == 1 and min(dist.values()) >= 0 for dist in ran.values())
            for i, v in enumerate((v0, v1)):
                prob = sum(
                    atom.mass[i] * p
                    for atom in rows
                    for trace, p in ran[(("a", atom.outcomes["a"]),)].items()
                    if trace[0][1].signal == "1"
                )
                assert prob == v
        channels += 1
        random_only += int(possible and not expected)
    print("binary kernels", channels, "random only", random_only)

    # Same true Y in both environments; no common kernel can switch a constant by model.
    rows = [
        Atom(m, (1,), {"a": Seen("?", (1,)), "b": Seen(str(i), (1,))})
        for i, m in enumerate(((1, 0), (0, 1)))
    ]
    ctrl = build([Wave("a"), Wave("b")], rows)
    assert certify(ctrl, ctrl.start, "a", "b", randomized=True) is None
    # A paid independent coin is useful under deterministic simultaneous protection.
    rows = []
    for i, bit in product(coin, repeat=2):
        z = {"a": Seen("?", (1,), coin), "b": Seen(str(bit), (2,), coin)}
        rows.append(Atom((h, 0) if not i else (0, h), (i, 1 - i), z))
    ctrl = build([Wave("a"), Wave("b")], rows, (2,), fp=0)
    assert not prune(ctrl)
    assert prune(ctrl, randomized=True) == {"b": "a"}
    assert minimax(ctrl).point() == minimax(Cut(ctrl, randomized=True)).point() == (h, h)
    fixed = max(min(i, 1 - i) for i in coin)
    mixed = max(min(i + j, 2 - i - j) * h for i, j in product(coin, repeat=2))
    print("simultaneous deterministic floor", fixed, mixed)

    # Better stand-alone accuracy and lower fees do not replace joint information.
    rows = []
    for y, err, pad in product(coin, repeat=3):
        z = {
            "high": Seen(str(y ^ err), (1,), (0,), facts=("done",)),
            "low": Seen(str(y ^ pad), (2,), (0,), facts=("done",)),
            "side": Seen(str(pad), (1,)),
        }
        rows.append(Atom(((q if err else 1 - q) * q,), (y,), z))
    tiers = [Wave(k, bans=("done",)) for k in ("high", "low")]
    ctrl = build(tiers + [Wave("side", ("done",))], rows, (3,))
    assert value(ctrl, "high") == q < value(ctrl, "low") == h
    assert certify(ctrl, ctrl.start, "high", "low", randomized=True) is None
    without = build(tiers, rows, (3,))
    assert certify(without, without.start, "high", "low", randomized=True)
    print("correlated continuation", value(ctrl, "high"), value(ctrl, "low"))

    # Cache a consumed key, retaining other actions. "fine" refines the noisy vote.
    table = []
    for y, err in product(coin, repeat=2):
        z = {
            "fine": Seen(str((y ^ err, err)), (2, 1), (0,), (0,), ("paid",)),
            "coarse": Seen(str(y ^ err), (2, 1), (0,), (0,), ("paid",)),
        }
        table.append(Atom(((q if err else 1 - q) * h,), (y,), z))
    ctrl = build([Wave("fine"), Wave("coarse")], table, (4, 2), required=(0,))
    assert prune(ctrl, pathwise=True) == {"coarse": "fine"}
    assert not prune(ctrl, allowed={"coarse"})
    assert value(ctrl, "coarse") == value(ctrl, "fine") == h
    assert Cut(ctrl).solve((1,), secondary="cost").cost == (2,)
    assert ctrl.solve((1,), first="coarse").cost == (4,)

    # Missing precondition, extra ban, missing prior discharge, or new obligations.
    def obstacle(a, b, follow=None, effect=None, required=()):
        z = {"a": a, "b": b}
        waves = [Wave("a"), Wave("b")]
        if follow:
            waves.append(follow)
            z["f"] = effect
        c = build(waves, [Atom((1,), (1,), z)], (2,), required=required)
        assert certify(c, c.start, "a", "b", randomized=True) is None

    plain = Seen(".", (1,))
    feature = Seen(".", (1,), facts=("view",))
    debt = Seen(".", (1,), owe=("view",))
    obstacle(plain, feature, Wave("f", needs=("view",)), plain)
    obstacle(feature, plain, Wave("f", bans=("view",)), plain)
    obstacle(plain, feature, Wave("f"), debt)
    obstacle(debt, plain)
    obstacle(plain, Seen(".", (1,), (0,)))
    obstacle(plain, Seen(".", (1,), cover=(0,)), required=(0,))
    print("cache and physical obstacles", 6)

    # An opaque two-wave direct macro and a gate with a conditional batched fallback.
    def route(trace):
        if not trace:
            return "gate"
        if len(trace) == 1 and trace[-1][1].signal == "open":
            return "verify"
        return None

    waves = [
        Wave("gate", bans=("done",)),
        Wave("verify", needs=("open",)),
        Wave("direct", bans=("done",)),
    ]
    rows = []
    for y in product(coin, repeat=2):
        hits = tuple(i for i, bit in enumerate(y) if bit)
        z = {
            "gate": Seen(
                "open" if hits else "closed",
                (1, 1),
                facts=("done", "open") if hits else ("done",),
                owe=("d0", "d1") if hits else (),
            ),
            "verify": Seen(str(y), (4, 1), hits, coin, ("d0", "d1")),
            "direct": Seen(str(y), (6, 2), hits, coin, ("done", "d0", "d1")),
        }
        rows.append(Atom((q,), y, z))
    ctrl = build(waves, rows, (6, 2))
    full = build(waves, rows, (6, 2), required=coin)
    assert certify(ctrl, ctrl.start, "gate", "direct") is None
    assert certify(ctrl, ctrl.start, route, "direct", pathwise=True)
    assert not certify(full, full.start, route, "direct", randomized=True)
    assert prune(ctrl, routes=(route,))["direct"] == "gate"
    assert "direct" not in prune(full, routes=(route,))
    assert value(ctrl, "gate") == value(ctrl, "direct") == 1 - q
    assert Cut(ctrl, routes=(route,)).solve((1,)).value == (1 - q,)
    assert Cut(full, routes=(route,)).solve((1,)).cost == (6,)
    print(
        "batch direct/gate costs",
        ctrl.solve((1,), first="direct").cost[0],
        ctrl.solve((1,), first="gate").cost[0],
    )

    # Reserve the remaining wave even when an adverse charge has zero nominal mass.
    for rare in (q, 0):
        table = []
        for price, probability in ((1, 1 - rare), (3, rare)):
            z = {
                "a": Seen("ok", (price,), (0,), facts=("begin",), owe=("done",)),
                "b": Seen("ok", (2,), (0,), facts=("begin",), owe=("done",)),
                "f": Seen("ok", (1,), facts=("done",)),
            }
            table.append(Atom((probability,), (1,), z))
        ctrl = build(
            [Wave("a", bans=("begin",)), Wave("b", bans=("begin",)), Wave("f", ("begin",))],
            table,
            (3,),
        )
        assert value(ctrl, "b") == 1
        assert not certify(ctrl, ctrl.start, "a", "b", randomized=True)
        try:
            value(ctrl, "a")
        except Infeasible:
            pass
        else:
            raise AssertionError("unpayable fallback")
    print("conditional charges and hard-only support OK")

    rows = []
    for i, x, y in product(coin, repeat=3):
        mass = h * (1 - q if x == i else q) * (1 - q / 2 if y == i else q / 2)
        observations = {"a": Seen(str(x), (1,), coin), "b": Seen(str(y), (1,), coin)}
        rows.append(Atom((mass,), (1 - i, i), observations))
    ctrl = build([Wave("a"), Wave("b")], rows, fp=0)
    assert not certify(ctrl, ctrl.start, "a", "b", randomized=True)
    kernel = {
        (("a", Seen(str(i), (1,), coin)),): {(("b", Seen(str(i), (1,), coin)),): 1} for i in coin
    }
    (gap,) = residual(ctrl, ctrl.start, "a", "b", kernel)
    assert gap == value(ctrl, "b") - value(ctrl, "a") == q / 2
    print("sharp TV loss", gap)

    # Generate structures only. Evaluation itself is exact and enumerates all support.
    from random import Random

    rng = Random(72)

    def subset(n, domain=("f", "g", "h")):
        return tuple(k for k in domain if rng.randrange(20) < n)

    def outcome(signal, cost):
        return Seen(signal, (cost, 1), subset(10, coin), subset(6, coin), subset(5), subset(2))

    def objective(c, p):
        try:
            return c.solve(p, price=F(1, 8), secondary="cost").point(p)
        except Infeasible:
            return None

    tests = drops = 0
    for _ in range(150):
        waves = [Wave(str(i), subset(1), subset(2)) for i in range(4)]
        rows = []
        common = [outcome(".", rng.choice([1, 2])) for _ in waves]
        for i in range(7):
            z = {}
            for action, obs in zip(waves, common, strict=True):
                if rng.randrange(20) < 3:
                    obs = outcome("!", 1)
                if rng.randrange(20) < 6:
                    obs = Seen("?", obs.bill, obs.admit, obs.cover, obs.facts, obs.owe)
                z[action.key] = obs
            masses = (q * (i < 4), q * (2 <= i < 6))
            rows.append(Atom(masses, (rng.randrange(2), rng.randrange(2)), z))
        ctrl = build(waves, rows, (4, 3), required=subset(5, coin))
        cut = Cut(ctrl, randomized=True)
        for p in ((1, 0), (0, 1), (F(1, 3), F(2, 3))):
            assert objective(ctrl, p) == objective(cut, p)
            tests += 1
        drops += sum(map(len, cut.local.values()))
    print("controller comparisons", tests, "local cuts", drops)


if __name__ == "__main__":
    check()
