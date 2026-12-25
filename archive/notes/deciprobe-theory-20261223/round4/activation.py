"""T79. Sharp use rates on the feasible or lexicographically optimal set."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product

from decide import Choice, Row, decide, each, expected, saving
from physical import Bill, Budget, Device, Query, Request, Space, World, dist, exact
from search import Price


def rate(p, phase, prior=None):
    if not p.q.monitor:
        raise ValueError("register the monitored family before optimization")
    if prior is None:
        if p.h > 1 and phase != "now":
            raise ValueError("report a model-specific rate or declare a reporting distribution")
        # The very first action is independent of the latent model.
        prior = (1,) + (0,) * (p.h - 1)
    theta = dist(prior, p.h)
    if phase not in ("now", "late", "ever"):
        raise ValueError("phase must be now, late or ever")
    zero = (0,) * p.h
    return Price(
        zero, uses=(zero if phase == "late" else theta) + (zero if phase == "now" else theta)
    )


def at_least(price, floor):
    return Row(price, exact(floor))


def at_most(price, cap):
    if any((*price.gain, *price.spend, *price.coverage)):
        raise ValueError("this upper cap only applies to activation rates")
    return Row(Price(price.gain, uses=tuple(-x for x in price.uses)), -exact(cap))


@dataclass(frozen=True)
class Range:
    minimum: Choice
    maximum: Choice

    @property
    def endpoints(self):
        if self.minimum.status != self.maximum.status or self.minimum.status != "OPTIMAL":
            return None
        return -self.minimum.fixed[-1], self.maximum.fixed[-1]


def extrema(p, price, *, promises=(), levels=(), randomize, baselines=()):
    # Optimize on precisely the same feasible set / face in both directions.
    levels = tuple(tuple(rows) for rows in levels)
    baselines = tuple(baselines)
    promises = tuple(promises)

    def optimize(row):
        return decide(
            p, (*levels, (row,)), promises=promises, randomize=randomize, baselines=baselines
        )

    return Range(optimize(at_most(price, 0)), optimize(at_least(price, 0)))


def _four():
    # One group g=(0,1), two outside items; one positive in each world.
    actions = [Request(str(i), "S0", (i,)) for i in range(4)]
    actions.append(Request("g", "S1", (0, 1), exclude=("0", "1")))
    worlds = []
    for mode in (0, 1):
        for hit in range(2 * mode, 4):
            truth = tuple(int(hit == i) for i in range(4))
            reads = {str(i): (y,) for i, y in enumerate(truth)}
            reads["g"] = (int(hit < 2 or mode),)
            worlds.append(World((0, F(1, 2)) if mode else (F(1, 4), 0), truth, reads))
    q = Query(Budget(Bill(exec=3)), 1, min_score=1, fn=0, monitor=("g",))
    return Space(q, Device(0, complete=True), actions, worlds)


def homogeneous(B, K, n=5):
    actions = [Request(str(i), "S0", (i,)) for i in range(n)]
    actions.append(Request("g", "S1", (0, 1), exclude=("0", "1")))
    worlds = []
    for y in product((0, 1), repeat=n):
        reads = {str(i): (bit,) for i, bit in enumerate(y)}
        reads["g"] = (max(y[:2]),)
        prob = F(3, 5) ** sum(y) * F(2, 5) ** (n - sum(y))
        worlds.append(World((prob,), y, reads))
    q = Query(Budget(Bill(exec=B)), K, min_score=1, fn=0, monitor=("g",))
    return Space(q, Device(0, complete=True), actions, worlds)


def _check_four():
    from enumerate_exact import all_points

    p = _four()
    points = all_points(p)
    assert len(points) == 148
    for point in points:
        a, b, d, e = point.uses
        assert a == b and d == e == 0
        assert point.value[0] <= F(3, 4) + a / 4 and point.value[1] <= 1 - a

    now = rate(p, "now")
    endpoints = extrema(p, now, promises=each(p, (F(79, 100),) * 2), randomize=True)
    assert endpoints.endpoints == (F(4, 25), F(21, 100))
    exact = extrema(p, now, levels=(each(p),), randomize=True)
    assert exact.minimum.fixed[0] == exact.maximum.fixed[0] == F(4, 5)
    assert exact.endpoints == (F(1, 5),) * 2
    for d in (exact.minimum, exact.maximum):
        assert d.plan.value(Row(now)) == F(1, 5)
        assert all(d.plan.value(r) == F(4, 5) for r in each(p))
    pure = decide(p, (each(p),), randomize=False)
    assert pure.fixed == (F(3, 4),)
    must = each(p, (F(4, 5),) * 2)
    assert decide(p, (each(p),), promises=must, randomize=False).status == "PROMISE_CONFLICT"
    for r in (at_most(now, 0), at_least(now, 1)):
        assert (
            decide(p, (each(p),), promises=(*must, r), randomize=True).status == "PROMISE_CONFLICT"
        )
    print(
        "four: floor 79/100 now",
        *(str(x) for x in endpoints.endpoints),
        "optimal 4/5 requires",
        exact.endpoints[0],
        "pure",
        pure.fixed[0],
    )


def _check_delayed():
    from search import search

    for b, k in ((3, 1), (4, 2), (3, 2)):
        p = homogeneous(b, k)
        u = expected(p, (1,))
        c = saving(p, (1,))
        win = decide(p, ((u,), (c,)), randomize=False)
        direct = search(p, u.price, restrict=lambda log, a: "g" not in a.keys)
        now = extrema(p, rate(p, "now"), levels=((u,), (c,)), randomize=False)
        late = extrema(p, rate(p, "late"), levels=((u,), (c,)), randomize=False)
        print(
            "iid",
            b,
            k,
            "gain",
            win.fixed[0] - direct.lower,
            "now",
            *now.endpoints,
            "late",
            *late.endpoints,
        )
        assert (
            win.fixed[0] - direct.lower
            == {(3, 1): F(24, 625), (4, 2): F(72, 3125), (3, 2): 0}[b, k]
        )
        assert now.endpoints == (int(k == 1),) * 2
        assert late.endpoints == ((F(3, 5) if b == 4 else 0),) * 2


def _check_bounds():
    from dataclasses import replace

    from enumerate_exact import all_points
    from search import evaluate, search
    from search_check import tiny

    trials = 0
    for i in range(40):
        src = tiny(i)
        p = Space(replace(src.q, monitor=("g", "z")), src.device, src.spec.values(), src.worlds)
        points = all_points(p)
        for uses in ((-3, 1, 0, -1), (0, 3, -2, 1), (1, 0, 0, 2)):
            score = Price((1, 2), (0, 1), (1, 0), uses)
            best = max(map(score.score, points), default=None)
            sol = search(p, score)
            assert sol.lower == sol.upper == best
            if best is not None:
                x = sol.point
                assert evaluate(p, x.policy).uses == x.uses
                assert (x.value, x.cost, x.covered, x.uses) in {
                    (y.value, y.cost, y.covered, y.uses) for y in points
                }
                approx = search(p, score, limit=1)
                assert best <= approx.upper
            trials += 1
    print("signed rate support", trials, "independent checks")


if __name__ == "__main__":
    _check_four()
    _check_delayed()
    _check_bounds()
