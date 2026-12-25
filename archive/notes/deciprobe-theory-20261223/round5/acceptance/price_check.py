"""T99. Exhaustive labeled set partitions and independent finite-policy comparison."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from random import Random

from engine.contract import Contract
from engine.graph import Graph, Language, Model
from engine.guards import Board, Stock
from engine.reference import Tariff, pack, prices, universal
from engine.running import Receipt, run
from engine.solve import Demand, choose
from engine.stats import Catalog, Source
from generate import Domain, Registry
from physical import Bill, Budget, Feedback, Missing, Query, Request

from .select_check import rejects


def layouts(n, w):
    # Insert n-1 into a labeled partition of the first n-1 entries.
    if not n:
        yield ()
        return
    for groups in layouts(n - 1, w):
        yield groups + ((n - 1,),)
        for j, block in enumerate(groups):
            if len(block) < w:
                yield groups[:j] + (block + (n - 1,),) + groups[j + 1 :]


def partitions():
    rng = Random(891)
    jobs = counts = gaps = improvements = exact_cuts = 0
    for n in range(1, 8):
        for w in range(1, n + 1):
            all_routes = tuple(layouts(n, w))
            for _ in range(9):
                p = tuple(tuple(rng.randint(1, 23) for j in range(w)) for i in range(n))

                def cost(blocks, p=p):
                    return sum(p[i][len(block) - 1] for block in blocks for i in block)

                target = min(map(cost, all_routes))
                proper = min((cost(x) for x in all_routes if len(x) > 1), default=None)
                previous = sum(row[0] for row in p)
                for cap in (0, 1, 9, None):
                    result = pack(Tariff(p, True), checks=cap)
                    assert result.lower <= target <= result.upper <= previous
                    assert result.upper <= result.fixed
                    assert sorted(i for block in result.schedule for i in block) == list(range(n))
                    assert cost(result.schedule) == result.upper
                    if proper is None:
                        assert result.alternative is None
                    else:
                        assert result.alternative <= proper
                    if cap is None:
                        assert result.upper == result.lower
                    else:
                        assert result.checks <= cap
                    if cap == 0:
                        gaps += result.lower < result.upper
                        exact_cuts += result.lower == result.upper
                    previous = result.upper
                improvements += result.upper < result.fixed
                counts += len(all_routes)
                jobs += 1
    print(
        "tariffs",
        jobs,
        "partitions",
        counts,
        "closed at zero",
        exact_cuts,
        "gaps",
        gaps,
        "strictly better than fixed width",
        improvements,
    )


def instance(p, cap):
    n, w = len(p), len(p[0])
    d = Domain("virtual", "filter", tuple((str(i),) for i in range(n)))
    q = Query(Budget(Bill(exec=cap)), 1, min_score=F(1, 2))
    c = Contract(d, q, 0, "binary")
    singles = tuple(Request(str(i), "S0", (i,)) for i in range(n))
    orders = tuple(range(n))
    specs = singles + (Request("g", "S1", orders),)
    stock = Stock(Registry(d, specs, ()), frozenset(r.key for r in singles))

    def price(s, batch):
        return tuple(p[r.ids[0]][len(batch) - 1] if r.kind == "S0" else 1 for r in batch)

    b = Board(c, "curve", w, lambda s: stock, price, True, closed_menu=True)
    truth = tuple(product((0, 1), repeat=n))
    mass = tuple(tuple(int(a == y) for a in truth) for y in truth)
    source = Source("indistinguishable", "v1", d.identity, "query", "synthetic", "declared")

    def predict(i, f, wave):
        batch = tuple(f.spec[k] for k in wave.keys)
        reads = tuple((truth[i][r.ids[0]],) if r.kind == "S0" else (0,) for r in batch)
        return Feedback(reads, Bill(exec=sum(price(f.state, batch))))

    m = Model(Catalog(source, mass), truth, predict, c.protocol, b.version, True)
    return b, m


def costs():
    cases = paths = 0
    for p in (
        ((4, 2), (4, 2)),
        ((3, 2), (1, 5)),
        ((3, 2), (2, 4), (2, 2)),
        ((8, 3, 4), (9, 4, 3), (8, 3, 4)),
        ((8, 3, 2), (9, 4, 2), (8, 3, 2)),
    ):
        expected = pack(Tariff(p, True), checks=None).lower
        for cap in (expected - 1, expected, expected + 4):
            b, m = instance(p, cap)
            tariff = prices(b, certified=True)
            assert tariff.prices == p
            result = universal(b, tariff, checks=None)
            language = Language(ordered_batch=False)
            g = Graph(b, m, language).grow(states=None)
            ans = choose(g, Demand(("cost",), "worst", False, epsilon=0))
            assert ans.status == result.status
            if cap < expected:
                assert result.status == "PROMISE_CONFLICT" and not result.plan
            else:
                assert result.status == "OPTIMAL" and ans.lower == ans.upper == -expected
                for i, truth in enumerate(m.truths):
                    seen = []

                    def observe(t, i=i, b=b, m=m, seen=seen):
                        z = m.predict(i, b.frame(), t.wave)
                        seen.append(t)
                        return Receipt(t, z)

                    out = run(b, result.plan, observe)
                    assert out.status == "FROZEN" and out.spent.exec <= expected
                    assert len(out.final.returned) == min(1, sum(truth))
                    assert all(truth[j] for j in out.final.returned)
                    assert out.records[0].reserve[1] == expected
                    if result.must_start_full:
                        assert len(seen) == 1 and len(seen[0].requests) == len(p)
                    paths += 1
            cases += 1
    print("point-mass worst-cost graph comparisons", cases, "executed paths", paths)


def boundary():
    b, _ = instance(((8,), (8,)), 16)
    tariff = prices(b, certified=True)
    rejects(Missing, lambda: prices(b))
    rejects(Missing, lambda: universal(b, Tariff(((10,), (10,)), True)))
    stock = b.offers(None)
    bad = replace(b, offers=lambda s: replace(stock, guaranteed=frozenset()))
    rejects(Missing, lambda: universal(bad, tariff))
    # A disjoint auxiliary call can lower the direct price via same-tier batching.
    # Refuse this shortcut even if the adapter exposes every independent S0 price.
    padded = replace(
        stock,
        registry=replace(
            stock.registry, requests=stock.registry.requests + (Request("aux", "S4", (1,)),)
        ),
    )
    other = replace(b, offers=lambda s: padded)
    rejects(Missing, lambda: universal(other, tariff))
    print("missing or changed support, auxiliary padding and price mismatches rejected")


if __name__ == "__main__":
    partitions()
    costs()
    boundary()
