"""Independent synthetic checks for T103, using the same physical profiles as T95."""

import sys
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, product
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.ancillary import screen, split
from engine.contract import Contract
from engine.graph import Graph, Model
from engine.guards import Board, Stock
from engine.scenarios import cold
from engine.solve import choose
from engine.stats import Catalog, Source
from engine.workflow import Work, optimize
from generate import Domain, Registry, direct
from optimizer import Demand
from physical import Bill, Budget, Count, Feedback, Query, Request


def _subsets():
    trials = short = 0
    for n in range(1, 5):
        for m in product(range(3), repeat=n):
            if not sum(m):
                continue
            weights = tuple(F(x, sum(m)) for x in m)
            for allowed in product((1, 2, 3), repeat=n):
                rows = tuple(tuple(i for i in (1, 2) if i & mask) for mask in allowed)
                scores = []
                for pick in product(*rows):
                    # A has net payoffs (5,1), B reverses them.
                    scores.append(
                        tuple(
                            sum(
                                w * (5 if a == j else 1) for a, w in zip(pick, weights, strict=True)
                            )
                            for j in (1, 2)
                        )
                    )
                truth = max(map(min, scores))
                ans = split(weights, allowed, (6, 2), (5, 1), max_units=10)
                assert ans.value == ans.upper == truth
                assert all((1 if i in ans.take_a else 2) in row for i, row in enumerate(rows))
                chosen = sum(w for i, w in enumerate(weights) if i in ans.take_a)
                assert min(1 + 4 * chosen, 5 - 4 * chosen) == truth
                limited = split(weights, allowed, (6, 2), (5, 1), max_units=1)
                assert limited.value <= truth <= limited.upper <= ans.randomized_blind
                short += limited.status == "BOUNDED"
                trials += 1
    assert split((1, 0), (3, 0), (6, 2), (5, 1), max_units=1).status == "HARD_INFEASIBLE"
    example = split((F(2, 5), F(3, 10), F(3, 10)), (3, 3, 3), (6, 2), (5, 1), max_units=10)
    assert example.value == F(13, 5) and example.randomized_paid == 3
    print(
        "response assignments",
        trials,
        "limited",
        short,
        "pure",
        example.value,
        "paid mixture",
        example.randomized_paid,
    )


def _policies(g, s):
    # Independent enumeration of every stopping subset and unpruned branch assignment.
    if g.stop(s):
        for size in range(min(g.k, len(s.frame.eligible)) + 1):
            for answer in combinations(sorted(s.frame.eligible), size):
                yield None, answer
    for wave, cells in s.edges.items():
        for parts in product(*(_policies(g, child) for child in cells.values())):
            yield wave, dict(zip(cells, parts, strict=True))


def _play(g, root, policy):
    totals = [0] * (3 * g.h)
    for i in root.possible:
        p = policy
        s = root
        while p[0] is not None:
            wave, choices = p
            ((z, s),) = tuple((z, t) for z, t in s.edges[wave].items() if i in t.possible)
            p = choices[z]
        answer = p[1]
        assert s.frame.finish(answer) == answer
        world = g.worlds[i]
        hits = sum(world.truth[j] for j in answer)
        gain = (
            g.q.tp * hits
            - g.q.fp * (len(answer) - hits)
            - g.q.fn * (min(g.k, sum(world.truth)) - hits)
        )
        full = -g.q.budget.cost(s.log.spent)
        for j, w in enumerate(world.mass):
            totals[j] += w * gain
            totals[g.h + j] += w * full
            totals[2 * g.h + j] += w * len(s.frame.coverage[0])
    return tuple(totals)


def _verify(g, cert):
    cases = 0
    for record in cert.tests:
        if not record.weights:
            continue
        (s,) = tuple(n for n in g.nodes if n.frame.state.history == record.history)
        cells = s.edges[record.action]
        options = [tuple(_policies(g, cells[z])) for z, w in record.weights]
        diffs = []
        for choices in product(*options):
            original = _play(g, s, (record.action, dict(zip(cells, choices, strict=True))))
            after = [0] * len(original)
            for (z, w), suffix in zip(record.weights, choices, strict=True):
                if w:
                    replay = _play(g, s, suffix)
                    after = [a + w * b for a, b in zip(after, replay, strict=True)]
            diffs.append(tuple(a - b for a, b in zip(after, original, strict=True)))
            cases += 1
        assert (
            tuple(map(min, zip(*diffs, strict=True)))
            == record.utility + record.savings + record.coverage
        )
    return cases


def _cold():
    key = direct(0, 0)
    paths = 0
    for randomize in (False, True):
        e = cold("none", risk="worst", randomize=randomize)
        t = e.task.bind()
        g = Graph(t.board, t.model, t.language).grow(states=None)
        cert = screen(g, key, t.target)
        assert cert.status == ("DROP" if randomize else "KEEP")
        if randomize:
            assert cert.tests[0].utility == (0, 0) and cert.tests[0].savings == (1, 1)
            assert screen(g, key, t.target, max_pairs=cert.pairs - 1).reason == "PAIR_LIMIT"
            assert (
                screen(g, key, replace(t.target, priorities=("utility", "coverage"))).reason
                == "COVERAGE_LOSS"
            )
            head = cert.tests[0].action
            single = screen(g, key, t.target, at=(g.start, head))
            assert single.reason == "ONE_OCCURRENCE"
            one = Graph(t.board, t.model, single.language).grow(states=None)
            assert head not in one.start.edges and any(head in v.edges for v in one.nodes)
            assert choose(one, t.target).lower == F(1, 2)
            blind = cert.language
            assert (
                screen(
                    g, key, Demand(("utility", "cost"), "weighted", False, (F(1, 2), F(1, 2)))
                ).status
                == "DROP"
            )
        else:
            assert cert.reason == "NEEDS_RANDOMIZATION"
            blind = replace(t.language, disabled_keys=frozenset({key}))
        active = optimize(t, work=Work(None))
        reduced = optimize(replace(t, language=blind), work=Work(None))
        assert active.lower == F(1, 2) and reduced.lower == (F(1, 2) if randomize else F(1, 4))
        for report in (active, reduced):
            den = 2 if randomize else 1
            scores = [0, 0]
            for i, position in product(range(4), range(den)):
                r = e.play(report, i, randbelow=lambda n, k=position: k)
                assert r.status == "FROZEN"
                paid = report is active and not randomize
                assert r.spent == Bill(exec=2 + int(paid))
                assert (key in r.frame.state.paid) == paid
                assert len(r.records) == 1 + int(paid)
                for j, w in enumerate(e.rows[i].mass):
                    scores[j] += w * len(r.final.returned) / den
                paths += 1
            assert min(scores) == report.lower
        print(
            "cold randomize",
            randomize,
            cert.status,
            "allowed",
            active.lower,
            "disabled",
            reduced.lower,
            "pairs",
            cert.pairs,
        )
    counts = _verify(g, cert)
    print("paid T95 paths", paths, "cold complete suffixes", counts)
    assert screen(Graph(t.board, t.model), key, t.target).reason == "PARTIAL_GRAPH"
    other = cold("extra", risk="worst", randomize=True).task.bind()
    full = Graph(other.board, other.model).grow(states=None)
    assert screen(full, key, other.target).reason == "LOST_ACTION"


def _toy(mode):
    d = Domain(mode, "filter", (("A",), ("B",)))
    clauses = (Count("direct", 1),) if mode == "hard" else ()
    q = Query(
        Budget(Bill(exec=2 if mode == "tight" else 3)), 1, clauses, min_score=1, fp=1, fn=F(1, 2)
    )
    tier = 0 if mode == "terminal" else 1
    c = Contract(d, q, 1, "toy")
    req = (
        Request("z", "S4", (0, 1)),
        Request("A", "S0", (0,), tier, needs=("z",) if mode == "unlock" else ()),
        Request("B", "S0", (1,), tier),
    )
    stock = Stock(Registry(d, req, ()))

    def charge(s, batch):
        key = batch[0].key
        if key == "z":
            return (1,)
        if mode == "discount":
            return (1 if "z" in s.paid else 3,)
        return (2,)

    board = Board(c, "fees", 1, lambda s: stock, charge, hard=True)
    if mode in ("dependent", "terminal"):
        truth = ((1, 0), (0, 1))
        signs = (0, 1)
        mass = (
            ((F(3, 4), F(1, 4)), (F(1, 4), F(3, 4)))
            if mode == "dependent"
            else ((F(1, 2),) * 2,) * 2
        )
    elif mode == "hard":
        truth = ((1, 0), (0, 1))
        signs = (0, 1)
        mass = ((1, 1), (0, 0))
    elif mode in ("unlock", "discount"):
        truth = ((1, 0),)
        signs = (0,)
        mass = ((1, 1),)
    else:
        truth = ((1, 0), (1, 0), (0, 1), (0, 1))
        signs = (0, 1, 0, 1)
        mass = tuple(
            (F(a, 8), F(b, 8))
            for a, b in (
                ((4, 2), (2, 0), (0, 2), (2, 4))
                if mode == "informative"
                else ((3, 1), (3, 1), (1, 3), (1, 3))
            )
        )
    src = Source("T103", "v1", d.identity, "query", "synthetic", "declared")

    def predict(i, f, w):
        (key,) = w.keys
        (fee,) = charge(f.state, (f.spec[key],))
        if key == "z":
            result = (signs[i],)
        else:
            y = truth[i][int(key == "B")]
            result = () if mode == "hard" and not y else (1 if mode == "terminal" else y,)
        return Feedback((result,), Bill(exec=fee))

    m = Model(Catalog(src, mass), truth, predict, c.protocol, board.version, True)
    return Graph(board, m).grow(states=None)


def _bounds():
    demand = Demand(("utility", "cost"), "worst", True)
    for mode, reason in (
        ("independent", "ALL_OCCURRENCES"),
        ("tight", "ALL_OCCURRENCES"),
        ("dependent", "MODEL_DEPENDENT_LAW"),
        ("informative", "UTILITY_LOSS"),
        ("terminal", "UTILITY_LOSS"),
        ("hard", "FEEDBACK_SUPPORT"),
        ("unlock", "LOST_ACTION"),
        ("discount", "FEEDBACK_SUPPORT"),
    ):
        g = _toy(mode)
        cert = screen(g, "z", demand)
        assert cert.reason == reason, (mode, cert)
        if cert.status == "DROP" or reason == "UTILITY_LOSS":
            _verify(g, cert)
        language = replace(g.language, disabled_keys=frozenset(("z",)))
        blind = Graph(g.board, g.model, language).grow(states=None)
        full = choose(g, demand)
        old = choose(blind, demand)
        if mode == "hard":
            assert old.status == "HARD_INFEASIBLE" and full.lower == 1
        elif mode == "discount":
            assert (
                full.lower == old.lower == 1
                and full.plan.parts[0][1].cost == (2, 2)
                and old.plan.parts[0][1].cost == (3, 3)
            )
        elif cert.status == "KEEP":
            assert full.lower > old.lower
        else:
            assert full.lower == old.lower
        print(mode, reason, full.lower, old.lower)


if __name__ == "__main__":
    _subsets()
    _cold()
    _bounds()
