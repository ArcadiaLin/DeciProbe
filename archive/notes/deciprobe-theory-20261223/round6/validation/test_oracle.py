"""Cross-check sixth-round pricing and paid branching against the fifth-round controller.

Only finite synthetic laws. R5 receives exact physical requests and all hypothetical
responses. R6 dispatches through its usual single-use endpoint on each synthetic path.
"""

from dataclasses import dataclass, replace
from fractions import Fraction as F
from itertools import product
from math import prod
from types import SimpleNamespace

import numpy as np
import pytest
from round5.engine.contract import Contract
from round5.engine.graph import Graph, Language, Model
from round5.engine.guards import Board, Stock
from round5.engine.running import Receipt, Stop
from round5.engine.solve import choose
from round5.engine.stats import Catalog, Source

from round6.adapters.synthetic import TIERS, Endpoint, make_domain
from round6.contracts.query import Controls, Job, Requirements
from round6.optimizer.portfolio import Strategy, World, compare, dispatch
from round6.optimizer.quota import Boundary, collapse, top_value
from round6.runtime.session import run
from round6.statistics.behavior import Behavior
from system.v2.contract import Budgets, QueryContract
from system.v2.layer1 import seeded_permutation
from system.v2.utility import AdmissionIndex, g

# isort: split
# round5.engine installs its sibling round4 imports. Keep the same exact types.
from generate import Domain, Registry
from optimizer import Demand
from physical import Bill, Budget, Feedback, Query, Request, Wave
from search import Price

NS = 10**9
REF = len(TIERS) - 1


def _oracle(q, requests, rows, width, charge, permit=lambda frame, wave: True):
    """Each row declares (truth, law masses, hypothetical key -> exact raw score)."""
    assert q.op == "filter" and not q.has_floor and q.reference.tier == TIERS[REF]
    assert not q.budgets.pools and not (q.budgets.part or q.budgets.tune or q.budgets.audit)
    n = len(rows[0][0])
    domain = Domain("oracle-v1", "filter", tuple((str(i),) for i in range(n)))
    cap = F(str(q.budgets.exec)) * NS
    assert cap.denominator == 1
    query = Query(
        Budget(Bill(exec=int(cap)), units=("gpu_ns",) * 4),
        q.limit,
        tp=F(str(q.r_tp)),
        fp=F(str(q.l_fp)),
        fn=F(str(q.l_fn)),
    )
    contract = Contract(
        domain,
        query,
        REF,
        q.reference.protocol,
        F(str(q.reference.threshold)),
        q.reference.tie_rule == "ge",
        tie_ids=tuple(str(i) for i in range(n)),
    )
    specs = tuple(Request(key, "S0", (i,), tier) for key, i, tier in requests)
    stock = Stock(Registry(domain, specs, ()), frozenset(r.key for r in specs))

    def fees(state, batch):
        return tuple(charge(r.tier, len(batch)) for r in batch)

    board = Board(contract, "fixture-ns", width, lambda state: stock, fees, hard=True)
    src = Source("constructed", "v1", domain.identity, "query", "synthetic", "declared")

    def predict(i, frame, wave):
        reads = tuple((rows[i][2][k],) for k in wave.keys)
        return Feedback(reads, board.quote(frame, wave))

    model = Model(
        Catalog(src, tuple(r[1] for r in rows)),
        tuple(r[0] for r in rows),
        predict,
        contract.protocol,
        board.version,
        complete=True,
        at_quote=True,
    )
    graph = Graph(board, model, Language(ordered_batch=False, permit=permit)).grow(states=None)
    assert graph.complete and not graph.missing
    return graph


def _bits(ps):
    for y in product((0, 1), repeat=len(ps)):
        yield y, prod(p if bit else 1 - p for bit, p in zip(y, ps, strict=True))


def test_reference_wave_with_replacements():
    """Compare the two *conditional* branches, including sunk fees and backfill."""
    model = Behavior(make_domain(5, groups=False)[1])
    ps = (F(3, 4), F(1, 2), F(1, 4), F(1, 4), F(1, 4))
    low = ("l0", "l1", "l2")
    cases = product(((1, 1), (1, 5), (2, 1)), (0, 1, 2, 3, 4, None), ((0,), (0, 1), (2,), (3, 4)))
    for (fn, fp), k, touched in cases:
        q = QueryContract(limit=k, l_fn=fn, l_fp=fp, budgets=Budgets(exec=3 + len(touched)))
        follow = tuple(f"r{i}" for i in touched)
        specs = tuple((key, i, 0) for i, key in enumerate(low)) + tuple(
            (f"r{i}", i, REF) for i in touched
        )
        paid = dict(zip(low, ps[:3], strict=True))
        rows = [(y, (w,), paid | {f"r{i}": y[i] for i in touched}) for y, w in _bits(ps)]

        def permit(frame, wave, follow=follow):
            return wave.keys == (follow if frame.log.paid else low)

        graph = _oracle(q, specs, rows, 3, lambda t, w: NS, permit)
        (state,) = graph.children(graph.start, Wave(low)).values()
        before = graph.compile(lambda frame: Stop(), start=state)
        solved = graph.scalar(Price((1,)), start=state, explain=True)
        lo, hi = solved.branches[Wave(follow)]
        assert lo == hi == solved.lower == solved.upper
        assert before.cost == (3 * NS,)

        index = AdmissionIndex(q.K)
        for i, p in enumerate(ps[:3]):
            index.update(str(i), g(float(p), q.A, q.F))
        boundary = Boundary(SimpleNamespace(index=index), q.K, [str(i) for i in touched])
        hits = []
        for i in touched:
            mu, ties = boundary.threshold(str(i))
            p = float(ps[i])
            estimate = (
                model.upgrade(TIERS[0], TIERS[REF], p, p, q.A, q.F, mu, win_ties=ties)
                if i < 3
                else model.scan(TIERS[REF], p, q.A, q.F, mu, win_ties=ties)
            )
            hits.append(collapse(str(i), estimate, q.A, q.F, mu))
        assert boundary.delta(hits) == lo - before.value[0]


def test_same_reference_marginals_allow_opposite_errors():
    model = Behavior(make_domain(2, groups=False)[1])
    estimate = model.scan(TIERS[REF], 0.25, 2, 1)
    independent = top_value([collapse(i, estimate, 2, 1, 0) for i in "ab"], 1)
    q = QueryContract(limit=1, budgets=Budgets(exec=2))
    specs = (("a", 0, REF), ("b", 1, REF))
    errors = []
    for r in (F(), F(1, 16), F(1, 4)):
        masses = (F(1, 2) + r, F(1, 4) - r, F(1, 4) - r, r)
        rows = [
            (y, (w,), dict(zip("ab", y, strict=True)))
            for y, w in zip(product((0, 1), repeat=2), masses, strict=True)
            if w
        ]
        graph = _oracle(q, specs, rows, 2, lambda t, w: NS)
        branches = graph.scalar(Price((1,)), explain=True).branches
        actual = branches[Wave(("a", "b"))][0] - branches[()][0]
        assert actual == 1 - 2 * r
        errors.append(actual - F(independent))
    assert errors == [F(1, 8), 0, F(-3, 8)]


@dataclass(frozen=True)
class _Prices:
    pair: int

    @property
    def version(self):
        return f"oracle-width-{self.pair}"

    def call_cost(self, tier, kind, tokens, wave_size=32):
        return 8.0 if wave_size == 1 else self.pair / 2


def _two_widths(tier, pair, rows, catalog, price=None, *, terminal=False, ranked=False):
    """Independent R5 Bellman values and the actual R6 controller on every atom."""
    q = QueryContract(limit=1, budgets=Budgets(exec=pair))
    specs = (("a", 0, tier), ("b", 1, tier))
    # Offer the same two prefixes as R6. The budget also rules out a second purchase.
    graph = _oracle(
        q,
        specs,
        rows,
        2,
        lambda t, w: NS * (16 if w == 1 else pair) // 2,
        lambda f, wave: bool(f.log.paid) or wave.keys[0] == "a",
    )
    solved = graph.scalar(Price((1,)), explain=True)
    assert solved.lower == solved.upper
    assert solved.point.policy.move == Wave(("a", "b"))
    bundle, _, costs = make_domain(2, groups=False, prices=_Prices(pair))
    cfg = Controls(
        widths=(1, 2),
        tiers=(TIERS[tier],),
        groups=(),
        price=price,
        detail=True,
        terminal=terminal,
        ranked=ranked,
    )
    job = Job(Requirements(q), cfg)
    ids = seeded_permutation([c.candidate_id for c in bundle.candidates], cfg.seed)
    realized = F()
    first = None
    for y, (mass,), raw in rows:
        scores = dict(zip(ids, (float(raw["a"]), float(raw["b"])), strict=True))
        endpoint = Endpoint(costs, lambda a, scores=scores: scores[a.members[0]])
        result = run(job, bundle, catalog, costs, endpoint)
        assert result.valid and len(result.waves) == 1
        assert result.waves[0]["keys"] == tuple(
            f"{i}/{TIERS[tier]}" for i in ids[: result.stats["calls"]]
        )
        assert result.cost == (8 if result.stats["calls"] == 1 else pair)
        if first is None:
            first = result.routes[0]
        assert first == result.routes[0]
        realized += mass * graph.q.utility(y, tuple(ids.index(i) for i in result.returned))
    both = solved.branches[Wave(("a", "b"))][0]
    single = solved.branches[Wave(("a",))][0]
    assert solved.lower == both and both > single
    return first, realized, single, both, solved.branches[()][0]


@pytest.mark.parametrize("pair", (13, 14, 15))
def test_shadow_price_can_discard_the_only_affordable_pair(pair):
    """The two exact marginal gains do not certify an indivisible allocation."""
    rows = [(y, (w,), dict(zip("ab", y, strict=True))) for y, w in _bits((F(1, 4),) * 2)]
    catalog = make_domain(2, groups=False)[1]
    head, achieved, single, both, stop = _two_widths(REF, pair, rows, catalog)
    assert (stop, single, both) == (F(-7, 16), F(1, 16), F(7, 16))
    assert {x["expected_s"]: x["value"] for x in head["menu"]} == {
        8: single - stop,
        pair: both - stop,
    }
    assert achieved == (single if pair == 15 else both)
    if pair == 15:
        assert head["lambda"] == F(1, 16) and both - achieved == F(3, 8)
        assert _two_widths(REF, pair, rows, catalog, price=0)[1] == both
    latest, corrected, *_ = _two_widths(REF, pair, rows, catalog, terminal=True)
    assert latest["terminal"] and latest["lambda"] == 0 and corrected == both


def test_collapsing_two_surviving_scores_loses_rank_information():
    """Independent, perfectly calibrated scores. The loss persists at zero price."""
    catalog = make_domain(2, groups=False)[1]
    signals = {0: np.array([0.5, 0.5, 0.75]), 1: np.array([0.5, 0.5, 0.75, 0.75, 0.75])}
    catalog = replace(
        catalog,
        selectivity_prior=5 / 8,
        selectivity_n=8,
        version="",
        signal={TIERS[0]: signals},
        transitions={},
        structures={},
    )
    rows = []
    for ps in product((F(1, 2), F(3, 4)), repeat=2):
        for y, w in _bits(ps):
            rows.append((y, (w / 4,), dict(zip("ab", ps, strict=True))))
    head, achieved, single, both, stop = _two_widths(0, 15, rows, catalog, price=0)
    assert [x["value"] for x in head["menu"]] == pytest.approx([7 / 8, 7 / 8])
    assert single == achieved and single - stop == F(7, 8)
    corrected, value, *_ = _two_widths(0, 15, rows, catalog, price=0, ranked=True)
    assert corrected["winner"]["facts"]["ranked"]["exact"] and value == both
    assert both - stop == F(17, 16) and both - achieved == F(3, 16)
    # Keep one Bernoulli per candidate *at each threshold*, never one per possible
    # score in the same ranking. A layer survives if either candidate reaches it.
    assert both - stop == F(1, 2) + F(3, 4) * (1 - F(1, 2) ** 2)


def test_calibrated_compression_bound_with_rejections():
    """Three scores, one rejected. Check the one-sided interval against R5."""
    signals = {
        0: np.repeat([0.125, 0.5, 0.75], [7, 4, 4]),
        1: np.repeat([0.125, 0.5, 0.75], [1, 4, 12]),
    }
    catalog = replace(
        make_domain(3, groups=False)[1],
        selectivity_prior=17 / 32,
        selectivity_n=32,
        version="",
        signal={TIERS[0]: signals},
        transitions={},
        structures={},
    )
    quote = Behavior(catalog).scan(TIERS[0], 17 / 32, 2, 1)
    hits = [collapse(i, quote, 2, 1, 0) for i in "abc"]
    assert (hits[0].probability, hits[0].payoff) == pytest.approx((3 / 4, 1))
    distribution = {F(1, 8): F(1, 4), F(1, 2): F(1, 4), F(3, 4): F(1, 2)}
    rows = []
    for ps in product(distribution, repeat=3):
        mass = prod(distribution[p] for p in ps)
        for y, w in _bits(ps):
            rows.append((y, (w * mass,), dict(zip("abc", ps, strict=True))))
    specs = tuple((key, i, 0) for i, key in enumerate("abc"))
    low, high, mean = F(1, 2), F(5, 4), F(1)
    error = 3 * F(3, 4) * (mean - low) * (high - mean) / (high - low)
    assert error == F(3, 8)
    for k in (1, 2, 3):
        q = QueryContract(limit=k, budgets=Budgets(exec=3))
        graph = _oracle(q, specs, rows, 3, lambda t, w: NS, lambda f, w: len(w.keys) == 3)
        branches = graph.scalar(Price((1,)), explain=True).branches
        actual = branches[Wave(tuple("abc"))][0] - branches[()][0]
        # Use exact masses and means for the rational comparison at equality.
        compressed = sum(min(k, sum(y)) * w for y, w in _bits((F(3, 4),) * 3))
        assert top_value(hits, k) == pytest.approx(float(compressed))
        assert 0 <= actual - compressed <= error
        assert actual - compressed == (F(21, 128), F(15, 128), 0)[k - 1]


@pytest.mark.parametrize("p", (F(1, 4), F(1, 2), F(3, 4)))
def test_informative_pilot_and_two_continuations(p):
    """R5 expands histories. R6 selects complete fixed and paid conditional plans."""
    bundle, catalog, costs = make_domain(2, groups=False)
    cfg = Controls(widths=(1,), groups=(), upgrades=False, probe=1, probe_tier=TIERS[0])
    first, second = seeded_permutation([c.candidate_id for c in bundle.candidates], cfg.seed)
    q = QueryContract(budgets=Budgets(exec=6.1))
    job = Job(Requirements(q), cfg)
    plans = tuple(Strategy(k, replace(cfg, route_tiers=(TIERS[t],))) for t, k in enumerate("AB", 1))
    rows, panel, weights = [], [], []
    for j, ((x, y), w) in enumerate(_bits((p, F(1, 4)))):
        mass = tuple(int(i == j) for i in range(4))
        rows.append(((x, y), mass, {"pilot": x, "A": (1 - x) * y, "B": x * y}))
        weights.append(w)

        def answer(a, x=x, y=y):
            if a.members == (first,):
                return x
            return y if a.tier in (TIERS[1 + x], TIERS[REF]) else 0

        panel.append(
            World(
                str(j),
                ((first, x), (second, y)),
                tuple((a.key, answer(a)) for a in bundle.actions),
                "pilot-law",
            )
        )

    def permit(frame, wave):
        return len(frame.log.paid) < 2 and (wave.keys == ("pilot",)) == (not frame.log.paid)

    # Independently reproduce per-call upward rounding of the synthetic width-one tariff.
    specs = (("pilot", 0, 0), ("A", 1, 1), ("B", 1, 2))
    fees = (1_600_000_000, 2_560_000_001, 4_480_000_000)
    graph = _oracle(q, specs, rows, 1, lambda t, w: fees[t], permit)
    exact = choose(graph, Demand(("utility",), "weighted", False, prior=tuple(weights)))
    assert exact.status == "OPTIMAL" and exact.upper == exact.lower == p + F(1, 4)
    ((_, optimum),) = exact.plan.parts
    assert optimum.policy.move == Wave(("pilot",))
    assert {f.reads[0][0]: step.move for f, step in optimum.policy.children.items()} == {
        0: Wave(("A",)),
        1: Wave(("B",)),
    }
    args = (job, bundle, catalog, costs, plans, panel)
    fixed = compare(*args, mode="expected", probabilities=weights)
    adaptive = compare(*args, mode="expected", probabilities=weights, adapt=("A", "B"))
    assert adaptive.result.name == "conditional" and adaptive.result.value == exact.lower
    assert adaptive.result.value - fixed.result.value == min(p, 1 - p) / 2
    assert F(adaptive.information["information"]) == adaptive.result.value - fixed.result.value
    for plan in adaptive.result.plans:
        if plan.name == "conditional":
            point = optimum
        else:
            schedule = (Wave(("pilot",)), Wave((plan.name,)), Stop())
            point = graph.compile(lambda f, schedule=schedule: schedule[len(f.log.paid)])
        assert tuple(r.utility for r in plan.rows) == point.value
        assert tuple(r.cost * NS for r in plan.rows) == point.cost
        assert tuple(r.paired for r in plan.rows) == tuple(
            a - b for a, b in zip(point.value, graph.reference_utility(), strict=True)
        )
    for world, (_, _, raw) in zip(panel, rows, strict=True):

        def observe(ticket, raw=raw):
            (req,) = ticket.requests
            return Receipt(ticket, Feedback(((raw[req.key],),), Bill(exec=fees[req.tier])))

        old = exact.execute(observe)
        assert old.status == "FROZEN" and not old.overspent
        backend = Endpoint(costs, lambda a, scores=dict(world.answers): scores[a.key])
        result = dispatch(adaptive, bundle, catalog, costs, backend)
        assert result.valid and result.stats["calls"] == 2
        assert result.spent_ns["exec"] == old.spent.exec
        assert set(result.returned) == {(first, second)[i] for i in old.final.returned}
        assert set(result.returned) == {k for k, v in world.reference if v}
    assert compare(*args).result.status == "NEED_PREFERENCE_OR_SIGNAL"
    joint = compare(*args, adapt=("A", "B"))
    common = choose(graph, Demand(("utility",), "common", False))
    assert common.status == joint.result.status == "COMMON_OPTIMUM"
    assert joint.result.name == "conditional"
