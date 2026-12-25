"""Small exact checks of fixed menus, independent of any external files."""

from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from experiments.v3_unified.metrics import score
from experiments.v3_unified.protocol import POOLS, SURFACES
from experiments.v3_unified.surfaces import choose, dispatch, nondominated, plan
from system.v2.contract import Budgets, QueryContract
from system.v2.utility import utility
from system.v3.contract import Contract
from system.v3.unified.domain import Mapping, Menu, admission, compile_query, ns
from system.v3.unified.queues import ordered_menu


def fixture():
    n = 6
    r = np.random.default_rng(33)
    menu = Menu(
        tuple("fcdaeb"),
        np.array([0, 0, 4, 2, 2, 1]),
        {1: np.arange(n)},
        ("low", "tdec_9b"),
        {i: r.integers(1, 30, (n, 64)) for i in range(2)},
    )
    return menu, Mapping(1, {0: (1.0, 0.0)})


def test_total_prefix_across_tiers():
    menu, _ = fixture()

    def brute(prices):
        if not len(prices):
            return 0
        return min(
            int(prices[:i, i - 1].sum()) + brute(prices[i:]) for i in range(1, len(prices) + 1)
        )

    for tiers, arm in ordered_menu(menu, 1, "lexical"):
        order = menu.order(1, "lexical")
        costs = [
            sum(brute(menu.costs[t][order[:k][j :: len(tiers)]]) for j, t in enumerate(tiers))
            for k in range(menu.n + 1)
        ]
        for cap in range(95):
            pack = plan(arm, cap)
            pack.verify(menu, cap)
            assert pack.count == max(i for i, c in enumerate(costs) if c <= cap)
            assert pack.cost == costs[pack.count]


def test_same_outputs_as_original_projector_and_scorer():
    m, mapping = fixture()
    t = np.array([-1, 0, 1, 0, 0, 1])
    p = np.array([0, 0.75, 1, 0.75, 0.45, 1])
    for k, e, fp in product([None, 0, 1, 2, 3, 6], ["any_direct", "reference_only"], [1, 5]):
        q = QueryContract(limit=k, budgets=Budgets(exec=0.0001), l_fp=fp)
        prob = compile_query(Contract(q, evidence=e))
        mapping.validate(prob, m)
        ids = admission(prob, m, t, p)
        assert tuple(m.keys[i] for i in ids) == prob.admit(
            {m.keys[i]: (m.tier_names[t[i]], p[i]) for i in range(m.n) if t[i] >= 0}
        )
        y = np.array([1, 0, 1, 1, 0, 1])
        assert score(q, ids, y)["u"] == utility(
            ids, dict(enumerate(y)), q.K, q.r_tp, q.l_fp, q.l_fn
        )


def test_no_dispatch_on_disabled_tier_or_unfunded_complete_scan():
    m, fit = fixture()
    p = compile_query(Contract(QueryContract(budgets=Budgets(exec=1))))
    _, lane = next(ordered_menu(m, 1, "random"))
    batch = plan(lane, 100)

    def never(*args):
        raise AssertionError("unpaid observation")

    with pytest.raises(ValueError):
        dispatch(m.restrict([1]), p, fit, batch, never)
    with pytest.raises(ValueError):
        dispatch(m, replace(p, cap=0), fit, batch, never)
    with pytest.raises(ValueError):
        dispatch(
            m,
            replace(p, contract=replace(p.contract, coverage="direct_full")),
            fit,
            plan(lane, 0),
            never,
        )


def test_mask_is_not_rebaselined():
    for c in SURFACES:
        p = compile_query(c.contract({"op": "join", "task": "movie_same"}, 6, (100, 200, 300, 500)))
        assert ns(p.cap) == (5 if p.full else 1) * c.percent
    rows = [
        {"program": a, "qualified": True, "tiers": a, "mean_ns": c, "ref_u": u}
        for a, c, u in (("03", 5, 9), ("0", 3, 1), ("1", 2, 3), ("2", 4, 2))
    ]
    assert [r["program"] for r in nondominated(rows)] == ["1", "03"]
    assert choose(rows, POOLS["08_4"], False)["program"] == "2"
    assert choose(rows, POOLS["08_4"], True)["program"] == "0"
