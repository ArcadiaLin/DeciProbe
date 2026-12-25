"""T76. Sequential tests on purchased receipts and safe conditional policy comparisons.

No external dependencies. Uses the adjacent T66 / T73 data formats and policy verifier.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import comb

from physical import (
    Bill,
    Budget,
    Device,
    Feedback,
    Missing,
    Query,
    Request,
    Space,
    State,
    Wave,
    World,
    dist,
    dot,
    exact,
)
from search import Illegal, Policy, evaluate


@dataclass(frozen=True)
class Prefix:
    state: State
    likelihood: tuple[F, ...]
    active: tuple[int, ...]


def paid(p, history, *, alpha, weights=None):
    """Replay the actual prefix, never renormalizing the reference test mixture."""
    alpha = exact(alpha)
    if not 0 <= alpha < 1:
        raise ValueError("test risk must be in [0,1)")
    w = dist(weights, p.h) if weights is not None else (F(1, p.h),) * p.h
    s = p.start
    active = tuple(range(p.h))
    mass = (F(1),) * p.h
    for a, z in history:
        if a not in p.waves(s) or not (cells := p.children(s, a)):
            raise Illegal("invalid dispatch history")
        if z not in cells:
            raise Missing("receipt outside the physical guarantee")
        s = cells[z]
        mass = tuple(sum(F(p.worlds[j].mass[i]) for j in s.possible) for i in range(p.h))
        threshold = alpha * dot(w, mass)
        active = tuple(i for i in active if mass[i] and mass[i] >= threshold)
    return Prefix(s, mass, active)


def conditional_bounds(mass, values, tv):
    """Project a total-variation ball to a positive-mass event and optimize inside."""
    m = tuple(map(exact, mass))
    x = tuple(map(exact, values))
    tv = exact(tv)
    p = sum(m)
    if not (0 <= tv <= 1 and 0 < p <= 1 and min(m) >= 0 and len(m) == len(x)):
        raise ValueError("invalid event or radius")
    order = sorted(range(len(x)), key=x.__getitem__)
    center = dot(m, x)

    def extreme(order):
        left = min(p, tv)
        result = center
        target = x[order[0]]
        for j in reversed(order):
            move = min(m[j], left)
            result += move * (target - x[j])
            left -= move
            if not left:
                break
        return result / p

    return extreme(order), extreme(order[::-1])


@dataclass(frozen=True)
class Comparison:
    prefix: Prefix
    lower: F
    upper: F
    status: str
    selected: Policy


def compare(p, history, baseline, candidate, *, alpha, tv=0, weights=None):
    """Evaluate two complete continuations after a common purchased history.

    Both policies / callbacks start at that prefix, with local continuation traces.
    Only strict gains switch. The selected policy includes every hard-support branch.
    """
    tv = exact(tv)
    if not 0 <= tv <= 1:
        raise ValueError("bad transfer radius")
    a = paid(p, history, alpha=alpha, weights=weights)
    s = a.state
    old = evaluate(p, baseline, start=s)
    new = evaluate(p, candidate, start=s)

    def hypothetical(plan, j):
        answer = plan.run(lambda move: p.predict(move.keys, j))
        return p.q.utility(p.worlds[j].truth, answer)

    delta = tuple(hypothetical(new.policy, j) - hypothetical(old.policy, j) for j in s.possible)
    if not a.active:
        return Comparison(a, min(delta), max(delta), "NO_MODEL", old.policy)
    intervals = []
    for i in a.active:
        m = tuple(p.worlds[j].mass[i] for j in s.possible)
        assert dot(m, delta) == new.value[i] - old.value[i]
        intervals.append(conditional_bounds(m, delta, tv))
    low = min(x for x, _ in intervals)
    high = max(y for _, y in intervals)
    if low > 0:
        return Comparison(a, low, high, "SWITCH", new.policy)
    return Comparison(a, low, high, "KEEP" if high <= 0 else "UNRESOLVED", old.policy)


def likelihood(n, t, hits, total):
    """Probability of a specified ordered binary prefix, not an unordered count."""
    remaining = total - hits
    return F(comb(n - t, remaining), comb(n, total)) if 0 <= remaining <= n - t else F(0)


def crossing(n, alpha):
    """Independent first-crossing count under each possible population total."""
    risks = []
    for total in range(n + 1):
        safe = {0: 1}
        for t in range(1, n + 1):
            nxt = {}
            for hits in range(t + 1):
                count = safe.get(hits, 0) + safe.get(hits - 1, 0)
                # Uniform mixture over all n+1 totals.
                threshold = alpha / ((t + 1) * comb(t, hits))
                if count and likelihood(n, t, hits, total) >= threshold:
                    nxt[hits] = count
            safe = nxt
        risks.append(1 - F(safe.get(total, 0), comb(n, total)))
    return tuple(risks)


def pilot():
    n, alpha = 8, F(1, 10)
    requests = [Request(str(i), "S0", (i,)) for i in range(n + 1)]
    worlds = []
    for y in product((0, 1), repeat=n + 1):
        total = sum(y[:n])
        prob = (F(1, 8) if y[n] else F(7, 8)) / comb(n, total)
        worlds.append(
            World(
                tuple(prob if j == total else 0 for j in range(n + 1)),
                y,
                {str(i): (bit,) for i, bit in enumerate(y)},
            )
        )
    p = Space(
        Query(Budget(Bill(exec=5)), k=5, min_score=1, fn=0),
        Device(0, complete=True),
        requests,
        worlds,
    )

    def proposal(i, retained):
        def run(steps):
            if not steps:
                return Wave((str(i),))
            return retained + ((i,) if steps[-1][1].reads[0][0] else ())

        return run

    def receipt(i, bit):
        return Wave((str(i),)), Feedback(((bit,),), Bill(exec=1))

    # Enumerate the actual adaptive comparison on every paid sample of length four.
    gains = [F(0)] * (n + 1)
    for bits in product((0, 1), repeat=4):
        h = tuple(receipt(i, bit) for i, bit in enumerate(bits))
        kept = tuple(i for i, bit in enumerate(bits) if bit)
        a = compare(p, h, proposal(n, kept), proposal(4, kept), alpha=alpha)
        masses = tuple(likelihood(n, 4, sum(bits), j) for j in range(n + 1))
        assert a.prefix.likelihood == masses
        if a.status == "SWITCH":
            assert bits[:3] == (1,) * 3
            assert a.prefix.active == tuple(range(sum(bits) + 1, sum(bits) + 5))
            assert (a.lower, a.upper) == (F(1, 8), F(7, 8))
            print("paid", bits, a.status, a.prefix.active, a.lower, a.upper)
            for j, mass in enumerate(masses):
                gains[j] += mass * (F(j - sum(bits), 4) - F(1, 8))
        else:
            assert bits[:3] != (1,) * 3
    assert min(gains) == -F(1, 448) and max(gains) == F(7, 8)
    print("actual gain across totals", min(gains), max(gains))
    # Order-biased pilot: the only four positives are all sampled, never the next item.
    assert likelihood(n, 4, 4, 4) == F(1, 70) < alpha / 5
    print("ordered instead of uniform", -F(1, 8))
    risks = crossing(40, alpha)
    assert 0 < max(risks) <= alpha
    print("first crossing N=40", max(risks))


def batch_case(shock=False):
    def price(batch, reads, mode):
        keys = tuple(a.key for a in batch)
        extra = (keys == ("x", "y") and mode != "common") or (keys == ("r",) and mode == "over")
        return Bill(exec=1 + int(extra))

    def world(mass, positive, mode):
        bits = (positive, 1 - positive)
        return World(mass, bits, {"x": (0,), "y": (0,), "r": (bits[0],), "b": (bits[1],)}, mode)

    rare = F(1, 50)
    rows = [
        world((1 - rare,), 0, "common"),
        world((rare,), 1, "good"),
        world((0,), 0, "bad"),
    ]
    if shock:
        rows = [
            world((1 - rare, F(9999, 10000)), 0, "common"),
            world((rare, 0), 1, "good"),
            world((0, 0), 0, "bad"),
            world((0, F(1, 10000)), 0, "over"),
        ]
    p = Space(
        Query(Budget(Bill(exec=3)), k=1, min_score=1, fn=0),
        Device(0, 2, price, complete=True),
        [
            Request("x", "S4", (0,)),
            Request("y", "S4", (1,)),
            Request("r", "S0", (0,)),
            Request("b", "S0", (1,)),
        ],
        rows,
    )
    pair = Wave(("x", "y"))
    assert all(len(p.children(p.start, Wave((k,)))) == 1 for k in ("x", "y"))
    h = ((pair, Feedback(((0,), (0,)), Bill(exec=2))),)

    def plan(key, item):
        return lambda steps: (
            Wave((key,)) if not steps else (item,) if steps[-1][1].reads[0][0] else ()
        )

    args = (p, h, plan("b", 1), plan("r", 0))
    alpha = F(1, 10)
    if shock:
        assert paid(p, h, alpha=alpha).active == (0,)
        try:
            compare(*args, alpha=alpha)
        except Illegal:
            print("excluded model still blocks an unaffordable dispatch")
            return
        raise AssertionError("hard path incorrectly discarded")
    lower = [compare(*args, alpha=alpha, tv=r).lower for r in (0, rare / 4, rare)]
    assert lower == [1, F(1, 2), -1]
    print("conditional lower, paid joint bill=2", *lower)


def repeated():
    specs = [Request(str(i), "S0", (i,)) for i in range(4)]
    specs.extend(Request(key, "S4", (0, 1, 2, 3)) for key in ("a", "b"))
    worlds = []
    for j in range(4):
        y = tuple(int(i == j) for i in range(4))
        table = {str(i): (bit,) for i, bit in enumerate(y)}
        table.update(a=(j // 2,), b=(j % 2,))
        worlds.append(World((F(1, 4),), y, table))
    p = Space(
        Query(Budget(Bill(exec=3)), k=1, min_score=1, fn=0),
        Device(0, complete=True),
        specs,
        worlds,
    )

    def sequence(keys):
        def plan(steps):
            if len(steps) < len(keys):
                return Wave((keys[len(steps)],))
            hits = [int(a.keys[0]) for a, z in steps if a.keys[0].isdigit() and z.reads[0][0]]
            return tuple(hits[:1])

        return plan

    def informed(steps):
        if len(steps) < 2:
            return Wave(("ab"[len(steps)],))
        i = 2 * steps[0][1].reads[0][0] + steps[1][1].reads[0][0]
        return Wave((str(i),)) if len(steps) == 2 else (i,)

    direct = sequence("012")
    root = compare(p, (), direct, informed, alpha=0)
    assert root.lower == root.upper == F(1, 4)
    # Separately start from an already committed two-probe plan with a fixed last ID.
    base = evaluate(p, sequence("ab0"))
    assert base.value == (F(1, 4),)
    switches = []
    for j in range(4):
        incumbent = base.policy
        history = []
        count = 0
        for t in (1, 2):
            a = incumbent.move
            z = p.predict(a.keys, j)  # simulated device only
            history.append((a, z))
            old = incumbent.children[z]
            first = 2 * history[0][1].reads[0][0]
            keys = "b" + str(first) if t == 1 else str(first + z.reads[0][0])
            result = compare(p, history, old, sequence(keys), alpha=0)
            incumbent = result.selected
            count += int(result.status == "SWITCH")
        assert incumbent.run(lambda a, j=j: p.predict(a.keys, j)) == (j,)
        switches.append(count)
    assert switches == [0, 1, 1, 2]
    print("two paid probes vs direct", root.lower, "revisions", switches)


def fixed_weights():
    # Select a component with hindsight after the first paid read.
    # This deliberate misuse rejects the true law on all eleven receipts.
    n = 11
    specs = [Request("s", "S4", (0,)), Request("a", "S0", (0,)), Request("b", "S0", (1,))]
    worlds = []
    for j in range(n):
        x = (F(j, n),)
        worlds.append(World((F(1, n),) + (0,) * n, (1, 0), {"s": x, "a": (1,), "b": (0,)}))
        mass = (0,) + tuple(int(k == j) for k in range(n))
        worlds.append(World(mass, (0, 1), {"s": x, "a": (0,), "b": (1,)}))
    p = Space(
        Query(Budget(Bill(exec=2)), k=1, min_score=1, fn=0), Device(0, complete=True), specs, worlds
    )

    def trial(i):
        def plan(history):
            if not history:
                return Wave(("ab"[i],))
            return (i,) if history[-1][1].reads[0][0] else ()

        return plan

    for j in range(n):
        hist = ((Wave(("s",)), Feedback(((F(j, n),),), Bill(exec=1))),)
        args = (p, hist, trial(0), trial(1))
        fixed = compare(*args, alpha=F(1, 10))
        changed = compare(*args, alpha=F(1, 10), weights=worlds[2 * j + 1].mass)
        assert fixed.prefix.active == (0, j + 1) and fixed.status == "UNRESOLVED"
        assert changed.prefix.active == (j + 1,) and changed.status == "SWITCH"
    print("false switches after reweighting", n, "of", n, "vs fixed 0")


def grid():
    # Independent brute force on four atoms. The event contains the first three.
    count = 0
    for den in range(1, 6):
        laws = [
            tuple(F(x, den) for x in nums)
            for nums in product(range(den + 1), repeat=4)
            if sum(nums) == den and nums[-1] < den
        ]
        d = (-1, 0, 1)
        for q in laws:
            for radius in range(den + 1):
                r = F(radius, den)
                choices = [
                    dot(p[:3], d) / (1 - p[3])
                    for p in laws
                    if sum(abs(x - y) for x, y in zip(p, q, strict=True)) <= 2 * r
                ]
                assert conditional_bounds(q[:3], d, r) == (min(choices), max(choices))
                count += 1
    print("conditional extrema", count)


if __name__ == "__main__":
    grid()
    pilot()
    batch_case()
    batch_case(True)
    repeated()
    fixed_weights()
