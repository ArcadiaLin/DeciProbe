"""Independent enumeration of fixed cuts, whole assignments, and the fractional dual."""

import random
from dataclasses import replace
from fractions import Fraction
from itertools import combinations, product

import pytest

from system.contract.compiler import Cardinality, Contract, UnsupportedContract, compile_contract
from system.contract.query import Budgets, Pool, QueryContract
from system.physical.allocation import Offer, price_replacements
from system.physical.batching import ordered_batches
from system.physical.plans import FullQueue
from system.physical.quality import minimize_cost
from system.physical.waves import Prices

from .test_allocation import group, point


def problem(coverage="logical_full", eps=2, cap=100, **kwargs):
    q = QueryContract(budgets=Budgets(exec=cap), epsilon_ref=eps, **kwargs)
    objective = "min_cost_under_quality" if eps is not None else "max_utility_under_budget"
    return compile_contract(Contract(q, coverage=coverage, objective=objective))


def test_counts_coverage_guarantees_and_evidence_compose_independently():
    q = QueryContract(
        limit=1, budgets=Budgets(exec=8, pools=(Pool("shared", ("exec", "part"), 4),))
    )
    p = compile_contract(Contract(q, coverage="direct_full", evidence="reference_only"))
    assert p.cap == 4
    assert p.cardinality == Cardinality("at_most", 1)
    assert p.admit({"a": ("lo", 1), "b": ("tdec_9b", 1), "c": ("tdec_9b", 1)}) == ("b",)
    assert p.may_finish("ab", {"a": "lo", "b": "lo"})
    assert not p.may_finish("ab", {"a": "lo"}, "b")
    assert not p.may_finish("ab", {"a": "lo", "b": "lo"}, pending=True)
    with pytest.raises(UnsupportedContract, match="slots"):
        p.require_additive()
    for kind in ("exact", "at_least"):
        with pytest.raises(UnsupportedContract, match="minimum"):
            compile_contract(Contract(q, cardinality=Cardinality(kind, 1)))
    with pytest.raises(ValueError, match="conflicting"):
        compile_contract(Contract(q, cardinality=Cardinality("at_most", 2)))
    with pytest.raises(ValueError, match="epsilon"):
        compile_contract(Contract(q, objective="min_cost_under_quality"))
    assert not problem("reference_full").may_finish("a", {"a": "lo"}, expected_loss=0)
    logical = problem(eps=0)
    assert not logical.may_finish("a", {}, "a")
    assert not logical.may_finish("a", {}, "a", expected_loss=0.01)
    assert logical.may_finish("a", {}, "a", expected_loss=0)
    assert not logical.may_finish("a", {}, "a", failed=True, expected_loss=0)
    evidence = {"x": ("lo", Fraction(1, 2))}
    assert problem().admit(evidence) == ("x",)
    assert problem(l_fp=5).admit(evidence) == ()
    assert problem(l_fn=5).threshold == pytest.approx(1 / 7)
    assert problem(l_fp=5).threshold == pytest.approx(5 / 7)
    assert problem(limit=0).admit(evidence) == ()


def test_fixed_order_matches_every_partition_even_when_larger_batches_cost_less():
    rng = random.Random(717)
    for n in range(1, 10):
        rows = [[rng.randint(1, 20) for _ in range(4)] for _ in range(n)]
        prices = Prices(lambda _tier, _kind, token, w, rows=rows: rows[token - 1][w - 1])
        queue = [replace(point(str(i)), tokens=i + 1) for i in range(n)]
        bills = {0: 0}
        for edges in product([False, True], repeat=n):
            start = bill = 0
            for end, cut in enumerate(edges, 1):
                if cut:
                    w = end - start
                    if w > 4:
                        break
                    bill += sum(row[w - 1] for row in rows[start:end])
                    bills[end] = min(bill, bills.get(end, bill))
                    start = end
        for cap in range(0, 95, 3):
            dp = ordered_batches(queue, prices, cap, width=4)
            assert dp.count == max(k for k, v in bills.items() if v <= cap)
            assert sum(dp.widths) == dp.count
            assert dp.cost == bills[dp.count]
            at = total = 0
            for w in dp.widths:
                total += sum(row[w - 1] for row in rows[at : at + w])
                at += w
            assert total == dp.cost


def test_same_local_group_changes_sign_with_outside_competition():
    p = problem("best_effort", None, cap=3)
    direct = [Offer(point(c), 1, 1) for c in "xy"]
    g = Offer(group(), 1.5, 1, tuple((point(c), 0) for c in "xy"))
    # Free slots in the budget: both direct calls dominate.
    assert price_replacements(p, (*direct, g))[1].retained == 0
    # Expensive displacement makes the cheaper group attractive.
    menu = (*direct, g, Offer(point("z"), 2.4, 2))
    _, diagnostic = price_replacements(p, menu)
    assert diagnostic.price == 1
    assert diagnostic.retained == 1 and diagnostic.best_margin == 0.5


def test_quality_dual_against_all_mixtures_and_integral_plans():
    rng = random.Random(536)
    for _ in range(24):
        offers, whole = [], [(0, 0)]
        for ids in (("x", "y"), ("a", "b")):
            ds = []
            for c in ids:
                ds.append([])
                for t in ("lo", "mid", "hi"):
                    cost = rng.randint(1, 9)
                    loss = 0 if t == "hi" else rng.randint(0, 8)
                    offers.append(Offer(point(c, t), 0, cost, loss=loss))
                    ds[-1].append((cost, loss))
            choices = [(x + y, u + v) for (x, u), (y, v) in product(*ds)]
            fee, loss = rng.randint(1, 9), rng.randint(0, 9)
            checks = tuple((point(c), 0.5) for c in ids)
            offers.append(Offer(group(ids), 0, fee, checks, loss))
            choices.append((fee, loss))
            whole = list({(x + y, u + v) for (x, u), (y, v) in product(whole, choices)})
        for eps in (0, 1, 5, 10, 35):
            result = minimize_cost(problem(eps=eps), "xyab", offers, lambda a: a.cost)
            plan = result.plan
            exact = min(c for c, loss in whole if loss <= eps)
            fractional = min(
                [exact]
                + [
                    Fraction(c * (y - eps) + d * (eps - x), y - x)
                    for (c, x), (d, y) in combinations(sorted(whole, key=lambda p: p[1]), 2)
                    if x < eps < y
                ]
            )
            assert result.lower_bound == pytest.approx(float(fractional))
            assert result.lower_bound <= exact + 1e-9 and exact <= plan.cost
            assert (plan.cost, plan.loss) in whole and plan.loss <= eps
            assert sorted(c for a in plan.offers for c in a.action.members) == sorted("xyab")


def test_rounding_gap_reserve_fallback_and_no_false_infeasibility():
    offers = [
        Offer(point("x", t), 0, cost, loss=loss)
        for t, cost, loss in (("lo", 1, 2), ("mid", 3, 1), ("hi", 4, 0))
    ]
    result = minimize_cost(problem(eps=1), "x", offers, lambda o: o.cost)
    assert result.lower_bound == 2.5 and result.plan.cost == 4  # integer optimum 3
    result = minimize_cost(problem(eps=1, cap=3), "x", offers, lambda o: o.cost)
    assert result.plan is None and result.status == "reserve_unresolved"
    result = minimize_cost(problem(eps=0), "x", offers[:2], lambda o: o.cost)
    assert result.plan is None and result.status == "loss_infeasible_in_menu"
    result = minimize_cost(
        problem(eps=2, cap=5), "x", offers, lambda o: 10 if o.cost == 1 else o.cost
    )
    assert result.plan and result.plan.reserve <= 5
    assert result.lower_bound <= result.plan.cost


def test_full_coverage_inherits_budget_and_cannot_release_pending_checks():
    prices = Prices(lambda _t, kind, _n, w: 5 if w == 3 else (2 if kind == "S0" else 1))
    verify = tuple((point(c), 0.0) for c in "xy")
    offers = [prices.offer(point(c), 0, loss=0) for c in "xyz"]
    offers.append(prices.offer(group(), 0, verify, loss=0))
    logical = problem(eps=0)
    direct = problem("direct_full", eps=0)
    a = minimize_cost(logical, "xyz", offers, prices.hold).plan
    b = minimize_cost(direct, "xyz", offers, prices.hold).plan
    assert len(a.offers) == 2 and len(b.offers) == 3
    assert a.reserve == 20  # all 4 calls held even at the intermediate width spike
    queue = FullQueue(logical, a, prices, dict(zip("xyz", range(3))))
    wave, hold = queue.take(100)
    assert wave.reserve == 2 and hold == 13
    with pytest.raises(ValueError, match="completion reserve"):
        queue.take(10)


def test_rounding_cannot_hide_an_overrun_or_an_unpriced_fallback_width():
    tiny = 2**-55
    assert 1.0 + tiny == 1.0
    offers = [Offer(point("x"), 0, 1, loss=1), Offer(point("y"), 0, tiny, loss=tiny)]
    result = minimize_cost(problem(eps=1), "xy", offers, lambda a: a.cost)
    assert result.status == "loss_infeasible_in_menu" and result.plan is None
    result = minimize_cost(problem(eps=2, cap=1), "xy", offers, lambda a: a.cost)
    assert result.status == "reserve_unresolved" and result.plan is None
    prices = Prices(lambda _t, _k, _n, w: float("nan") if w == 13 else 1)
    with pytest.raises(ValueError, match="unpriced"):
        prices.upper(point("x"))
