"""T80. Bound the value of omitted mechanisms, without executing an idealized action."""

from dataclasses import dataclass, replace
from fractions import Fraction as F

from decide import Choice, decide, expected, saving
from physical import (
    Bill,
    Budget,
    Count,
    Device,
    Missing,
    Query,
    Request,
    Space,
    World,
    count,
    ordered,
)


@dataclass(frozen=True)
class Projection:
    # Lower bounds for the first omitted wave, *net* of its known projection.
    # Only one row has to hold, with the choice made before its receipt.
    floors: tuple[tuple[str, int], ...]
    grant_logical: bool
    attested: bool = False  # never inferred from averages

    def __post_init__(self):
        # A certificate may be used several times. Capture even one-shot offers.
        object.__setattr__(self, "floors", tuple((k, c) for k, c in ordered(self.floors)))


@dataclass(frozen=True)
class Bound:
    status: str
    known: Choice  # only this side can ever be deployed
    lower: F | None
    upper: F | None
    calls: int = 0
    expansions: int = 0

    @property
    def gap(self):
        return None if self.lower is None or self.upper is None else self.upper - self.lower


class _Outer(Space):
    """Relaxation only. These synthetic receipts never reach an execution callback."""

    def __init__(self, base, projection):
        if (
            projection.attested is not True
            or not projection.floors
            or type(projection.grant_logical) is not bool
        ):
            raise Missing("need a witnessed projection and a list of residual price floors")
        if type(base) is not Space:
            raise TypeError("extended physical rules need a separate projection adapter")
        if not base.n:
            raise ValueError("empty domain needs no additional actions of this kind")
        self.logical = projection.grant_logical
        self.offers = {
            f"__bound_{i}": (axis, count(c)) for i, (axis, c) in enumerate(projection.floors)
        }
        if not self.offers:
            raise Missing("an empty offer set cannot upper-bound unmodeled actions")
        if self.offers.keys() & base.spec.keys():
            raise ValueError("reserved internal key collision")
        if any(axis not in ("part", "exec") for axis, c in self.offers.values()):
            raise ValueError("only view or execution information here")
        requests = tuple(base.spec.values()) + tuple(
            Request(
                k,
                "view" if axis == "part" else "S4",
                (0,),
                exclude=tuple(key for key in self.offers if key != k),
            )
            for k, (axis, _) in self.offers.items()
        )

        def shape(batch):
            if any(a.key in self.offers for a in batch):
                return len(batch) == 1
            return base.device.shape(batch)

        def price(batch, raw, mode):
            if batch[0].key in self.offers:
                axis, c = self.offers[batch[0].key]
                return Bill(**{axis: c})
            return base.device.price(batch, raw, mode)

        clones = []
        for j, w in enumerate(base.worlds):
            # Split by latent model. Nominally impossible hard-only rows survive.
            hs = [h for h, m in enumerate(w.mass) if m] or [0]
            for h in hs:
                masses = tuple(m if k == h else 0 for k, m in enumerate(w.mass))
                reads = {**w.reads, **{k: (j, h) for k in self.offers}}
                clones.append(World(masses, w.truth, reads, w.mode))
        super().__init__(base.q, replace(base.device, price=price, shape=shape), requests, clones)

    def extra_logical(self, request, raw):
        return range(self.n) if self.logical and request.key in self.offers else ()


def bracket(
    p,
    projection,
    objectives,
    *,
    promises=(),
    randomize,
    baselines=(),
    calls=None,
    expansions=None,
    shared=False,
):
    """One max-min priority with simultaneous promises. By default caps are per side."""
    if type(shared) is not bool:
        raise TypeError("choose independent or shared work limits")
    rows = tuple(objectives)
    promises = tuple(promises)
    if any(any(r.price.uses) for r in rows + promises):
        raise ValueError("timing comparisons need a timing-preserving projection")
    relaxed = _Outer(p, projection)
    known = decide(
        p,
        (rows,),
        promises=promises,
        randomize=randomize,
        baselines=baselines,
        calls=calls,
        expansions=expansions,
    )
    upper = decide(
        relaxed,
        (rows,),
        promises=promises,
        randomize=True,
        calls=calls - known.calls if shared and calls is not None else calls,
        expansions=expansions - known.expansions
        if shared and expansions is not None
        else expansions,
    )
    work = known.calls + upper.calls, known.expansions + upper.expansions
    if upper.status in ("HARD_INFEASIBLE", "PROMISE_CONFLICT"):
        if known.plan:
            raise AssertionError("projection contradicted a known feasible policy")
        return Bound(upper.status, known, None, None, *work)
    lo = known.fixed[0] if known.fixed else known.lower
    hi = upper.fixed[0] if upper.fixed else upper.upper
    if lo is not None and hi is not None and lo > hi:
        raise AssertionError("invalid projection bound")
    return Bound("CLOSED" if lo is not None and lo == hi else "OPEN", known, lo, hi, *work)


def _fixture(b, *, qneeds=(), channel=None, fee=1, extra=False):
    items = tuple(Request(str(i), "S0", (i,)) for i in range(4))
    if channel is not None:
        items += (Request("signal", "S4", (0, 1, 2, 3)),)
    worlds = []
    for j in range(4):
        y = tuple(int(i == j) for i in range(4))
        raw = {str(i): (v,) for i, v in enumerate(y)}
        if channel is not None:
            raw["signal"] = (channel[j],)
        m = (F(7, 10) if j == 0 else F(1, 10),)
        if extra:
            m += (F(1, 4),)
        worlds.append(World(m, y, raw))
    q = Query(Budget(Bill(exec=b)), 1, coverage=qneeds, min_score=1, fn=0)

    def bill(r, z, mode):
        return Bill(exec=fee if r[0].key == "signal" else 1)

    return Space(q, Device(0, price=bill, complete=True), items, worlds)


def _test():
    from decide import each
    from physical_check import requires

    info = Projection((("exec", 1),), False, True)
    group = replace(info, grant_logical=True)
    p = _fixture(3)
    objective = (expected(p, (1,)),)
    requires(Missing, lambda: bracket(p, replace(info, attested=False), objective, randomize=True))
    gap = bracket(p, info, objective, randomize=True)
    assert gap.lower == F(9, 10) and gap.upper == 1
    offers = Projection(iter([("exec", 1)]), False, True)
    for _ in range(2):
        check = bracket(p, offers, objective, randomize=False)
        assert (check.status, check.lower, check.upper) == ("OPEN", F(9, 10), 1)
    requires(
        Missing, lambda: bracket(p, replace(offers, floors=iter(())), objective, randomize=False)
    )
    cost = bracket(
        p, info, (saving(p, (1,)),), promises=(expected(p, (1,), floor=1),), randomize=True
    )
    assert (
        cost.known.status == "PROMISE_CONFLICT" and cost.status == "OPEN" and cost.upper == F(-8, 5)
    )
    assert cost.known.plan is None
    inf = bracket(p, replace(info, floors=(("exec", 3),)), objective, randomize=False)
    assert inf.status == "CLOSED" and inf.lower == F(9, 10)
    print("best effort unknown information", gap.lower, gap.upper, "price 3 closes at", inf.lower)
    print("floor 1 known conflict, outside open; optimistic minimum cost", -cost.upper)
    for n in (3, 4):
        d = _fixture(n, qneeds=(Count("direct", 4),))
        out = bracket(d, group, (saving(d, (1,)),), randomize=False)
        assert out.status == ("HARD_INFEASIBLE" if n == 3 else "CLOSED")
    l = _fixture(4, qneeds=(Count("logical", 4),))
    out = bracket(l, group, (saving(l, (1,)),), randomize=False)
    assert out.lower == -4 and out.upper == -1
    print(
        "four direct traces: cap 3 impossible, cap 4 closed; logical cost", -out.upper, -out.lower
    )

    m = _fixture(2, extra=True)
    b = bracket(m, info, each(m), randomize=True)
    assert b.lower == F(1, 2) and b.upper == 1
    print("two-model worst utility", b.lower, b.upper)

    # All partitions by a binary signal, zero to three units of information price.
    from itertools import product

    from search import Price, search

    cases = 0
    for budget in (1, 2, 3):
        base = _fixture(budget)
        for fee in range(4):
            bound = bracket(base, replace(info, floors=(("exec", fee),)), objective, randomize=True)
            for channel in product(range(2), repeat=4):
                q = _fixture(budget, channel=channel, fee=fee)
                optimum = search(q, Price((1,))).lower
                assert bound.lower <= optimum <= bound.upper
                cases += 1
            for channel, side in (((0,) * 4, bound.lower), (range(4), bound.upper)):
                q = _fixture(budget, channel=channel, fee=fee)
                assert search(q, Price((1,))).lower == side
    print("binary channels", cases, "constant and fully informative endpoints attained")


def _discount():
    from search import Price, search

    base = _fixture(2)
    channel = _fixture(2, channel=range(4), fee=2)

    def tariff(batch, raw, mode):
        if len(batch) == 2:
            return Bill(exec=1)
        return channel.device.price(batch, raw, mode)

    device = replace(
        channel.device,
        width=2,
        price=tariff,
        shape=lambda batch: len(batch) == 1 or "signal" in {r.key for r in batch},
    )
    full = Space(base.q, device, channel.spec.values(), channel.worlds)
    # An intentionally false attestation illustrates the failure of using standalone fee.
    wrong = bracket(
        base, Projection((("exec", 2),), False, True), (expected(base, (1,)),), randomize=False
    )
    right = bracket(
        base, Projection((("exec", 0),), False, True), (expected(base, (1,)),), randomize=False
    )
    optimum = search(full, Price((1,))).lower
    assert wrong.upper == F(4, 5) < optimum == right.upper == 1
    print(
        "invalid standalone fee",
        wrong.upper,
        "actual mixed batch",
        optimum,
        "valid outer",
        right.upper,
    )


def _minimal():
    from itertools import product

    from enumerate_exact import all_points

    # Enumerate the 15 unlabeled partitions, including three- and four-way signals.
    count_ok = 0
    total = 0
    probs = (F(7, 10), F(1, 10), F(1, 10), F(1, 10))
    for ch in product(range(4), repeat=4):
        if any(x > 1 + max(ch[:i], default=-1) for i, x in enumerate(ch)):
            continue
        total += 1
        p = _fixture(3, channel=ch)
        pts = all_points(p)
        cost = min((z.cost[0] for z in pts if z.value[0] >= 1), default=None)
        parts = [[j for j, t in enumerate(ch) if t == k] for k in set(ch)]
        assert (cost is not None) == (max(map(len, parts)) <= 2)
        if cost is not None:
            first = 3 - sum(max(probs[j] for j in ids) for ids in parts)
            delayed = [3 - 2 * probs[j] for j in range(4) if len(set(ch[:j] + ch[j + 1 :])) == 3]
            assert min([first, *delayed]) == cost
            count_ok += 1
    print("partitions", total, "full-recall feasible", count_ok)


if __name__ == "__main__":
    _test()
    _discount()
    _minimal()
