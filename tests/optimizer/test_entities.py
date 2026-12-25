"""Synthetic, self-contained tests of paid entity updates and the limits of moments."""

from dataclasses import replace
from fractions import Fraction as Q
from itertools import combinations, product

import pytest

from system.dm.records import ActionSpec
from system.execution.slot_routing import Inventory, Mode, Router
from system.physical.waves import Prices
from system.statistics.entities import Example, Features, Feedback, fit, target

from .test_contract_slice import problem

P = problem("best_effort", None, cap=2)
REF = P.query.reference.tier


def training(outcomes):
    return [
        Example(
            Features(f"{i}:{j}", (str(i),), 0),
            i,
            {REF: y, "lo": 0.25 + y / 2, "bad": 1 - y},
        )
        for i, group in enumerate(outcomes)
        for j, y in enumerate(group)
    ]


def test_fit_uses_training_entities_only_and_projects_negative_covariance_to_zero():
    rows = training([(0, 0), (1, 1), (0, 1)])
    table = fit(P, rows, split="cal", excluded=2)
    altered = [replace(r, scores={}) if r.fold == 2 else r for r in rows]
    assert fit(P, altered, split="cal", excluded=2) == table
    assert table.entity_variance == table.covariance == table.residual_variance == 0.25
    assert table.noise["lo"].slope == 0.5
    assert table.noise["lo"].weight == table.noise[REF].weight == 4
    assert table.noise["bad"].weight == 0
    with pytest.raises(ValueError, match="entity"):
        fit(P, [replace(rows[0], fold=2), *rows[1:]], split="cal", excluded=2)
    with pytest.raises(ValueError, match="calibration"):
        fit(P, rows, split="test", excluded=None)
    with pytest.raises(ValueError, match="incomplete"):
        fit(P, altered, split="cal", excluded=None)
    neg = fit(P, training([(0, 1), (1, 0)]), split="cal", excluded=None)
    assert neg.covariance < 0 and neg.entity_variance == neg.noise[REF].weight == 0
    singletons = fit(P, training([(0,), (1,)]), split="cal", excluded=None)
    assert singletons.incident_pairs == singletons.entity_variance == 0


def test_paid_rollup_removes_the_old_observation_and_leaves_own_signal_out():
    table = fit(P, training([(0, 0), (1, 1)]), split="cal", excluded=None)
    edges = {"ab": ("a", "b"), "bc": ("b", "c"), "da": ("d", "a"), "xz": ("x", "z")}
    targets = {k: target(Features(k, ends, 0), table) for k, ends in edges.items()}
    f = Feedback(targets, REF)
    assert all(f.prior(c) == 0.5 for c in targets)
    f.observe("ab", "lo", 0.75)
    assert f.prior("ab") == f.prior("xz") == 0.5
    assert f.prior("bc") == f.prior("da") == 0.9
    f.observe("ab", REF, 0)
    expected = Feedback(targets, REF)
    expected.observe("ab", REF, 0)
    assert f.effects == expected.effects
    assert f.prior("da") == pytest.approx(0.1)
    assert f.prior("ab") == 0.5
    with pytest.raises(ValueError):
        f.observe("ab", "lo", 0.75)
    with pytest.raises(ValueError):
        f.observe("bc", REF, 0.2)
    with pytest.raises(ValueError):
        Features("aa", ("a", "a"), 0)


def router(table, mode):
    # Widths >1 cannot be paid. Use two one-slot production waves.
    prices = Prices(lambda _t, _op, _n, w: 1.0 if w == 1 else 3.0)
    rows = [Features(cid, (cid[0],), 0) for cid in ("a1", "b1", "a2", "b2")]
    targets = {r.cid: target(r, table) for r in rows}
    points = [ActionSpec(r.cid, "S0", REF, (r.cid,), 1, 1) for r in rows]
    menu = Inventory.build(targets, points, prices)
    rank = {r.cid: i for i, r in enumerate(rows)}
    return Router(P, menu, prices, rank, mode)


def run(table, labels, online):
    r = router(table, Mode(feedback=online))
    path, balance = [], 2
    while True:
        stage, reason = r.propose(balance)
        if reason:
            assert reason == "no_funded_prefix" and balance == 0
            break
        assert stage.charge == 1 and stage.source == "scan"
        (a,) = stage.calls
        path.append(a.key)
        balance -= stage.charge
        y = labels[a.key]
        r.settle([(a.key, y, y)])
    assert r.slots.leaders() == tuple(sorted(c for c in path if labels[c]))
    return path, sum(labels[c] for c in path)


def test_two_calls_no_probe_can_strictly_beat_every_fixed_order():
    table = fit(P, training([(0, 0), (1, 1)]), split="cal", excluded=None)
    worlds = [{"a1": y, "b1": 1 - y, "a2": y, "b2": 1 - y} for y in (0, 1)]
    assert max(sum(w[c] for w in worlds for c in pair) for pair in combinations(worlds[0], 2)) == 2
    assert [run(table, w, True) for w in worlds] == [(["a1", "b1"], 1), (["a1", "a2"], 2)]
    assert [run(table, w, False) for w in worlds] == [(["a1", "b1"], 1)] * 2
    # The same fitted rule can also lose if deployment reverses the dependence.
    adversary = {"a1": 1, "a2": 0, "b1": 1, "b2": 0}
    assert run(table, adversary, True)[1] < run(table, adversary, False)[1]


def test_independence_returns_to_the_same_path_for_all_sixteen_worlds():
    table = fit(P, training(product((0, 1), repeat=2)), split="cal", excluded=None)
    assert table.covariance == 0 and table.noise[REF].weight == 0
    for outcomes in product((0, 1), repeat=4):
        w = dict(zip(("a1", "b1", "a2", "b2"), outcomes, strict=True))
        assert run(table, w, True) == run(table, w, False)


def test_same_pairwise_laws_reverse_the_preferred_quota_one_plan():
    worlds = [[x for x in product((0, 1), repeat=3) if sum(x) % 2 == parity] for parity in (0, 1)]
    for i, j in combinations(range(3), 2):
        for law in worlds:
            assert sorted((x[i], x[j]) for x in law) == list(product((0, 1), repeat=2))
    success = [Q(sum(map(any, law)), len(law)) for law in worlds]
    # Pay for either this triple or a disjoint alternative with chance 7/8.
    assert success[0] == Q(3, 4) < Q(7, 8) < success[1] == 1


def test_nonpayment_partial_payment_and_replanning_inside_a_wave_are_rejected():
    table = fit(P, training([(0, 0), (1, 1)]), split="cal", excluded=None)
    r = router(table, Mode(feedback=True))
    with pytest.raises(ValueError):
        r.settle([])
    stage, _ = r.propose(2)
    with pytest.raises(ValueError):
        r.propose(1)
    for rows in ([], [("b1", 1, 1)], [("a1", 0, 1)], [("a1", 1, 1), ("b1", 1, 1)]):
        with pytest.raises(ValueError):
            r.settle(rows)
        assert not r.slots.paid and not r.feedback.paid
    assert r.waiting == stage
    r.settle([("a1", 1, 1)])
    assert r.propose(1)[0].calls[0].key == "a2"
