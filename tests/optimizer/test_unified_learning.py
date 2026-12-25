"""Synthetic paid waves and explicit enumeration for the local learning interface."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest
from scipy.special import expit, logit

from system.contract.compiler import Contract, UnsupportedContract
from system.contract.query import Budgets, Pool, QueryContract
from system.execution.learning import Learner, World, _prefix, cold_worlds, world_from_cal
from system.execution.session import Session
from system.physical.menu import Groups, Mapping, Menu, compile_query


def menu(n, tiers=(1, 2, 3), *, lexical=None, reference=1, ranks=None):
    prices = {t: np.ones((n, 64), dtype=np.int64) for t in tiers}
    if 3 in tiers:
        prices[3][:] = np.broadcast_to(np.asarray(reference), (n,))[:, None]
    return Menu(
        tuple(str(i) for i in range(n)),
        np.zeros(n) if lexical is None else np.array(lexical),
        {0: np.arange(n) if ranks is None else np.array(ranks)},
        ("other", "low", "medium", "tdec_9b"),
        prices,
    )


def session(m, raw, *, total=4, tune=1, limit=None, epsilon=None, evidence="any_direct"):
    budgets = Budgets(
        exec=total / 1e9,
        tune=tune / 1e9,
        pools=(Pool("local", ("exec", "tune"), total / 1e9),),
    )
    q = QueryContract(budgets=budgets, l_fn=0, limit=limit, epsilon_ref=epsilon)
    problem = compile_query(Contract(q, evidence=evidence))
    mapping = Mapping(3, {t: (1.0, 0.0) for t in m.tiers if t != 3})

    def read(t, kind, ids):
        if kind == "S1":
            return (0.9,) * len(ids)
        # Missing keys deliberately fail on any access to a future observation.
        return np.array([raw[t, i] for i in ids])

    return Session(problem, m, mapping, 0, read)


def worlds(m, *, weight=1):
    # Under the first model low is perfect and medium inverted. Under the second
    # model the two swap. Both models predict identical marginal score laws.
    output = []
    for i in (0, 1):
        tables = {}
        for t in m.tiers:
            accuracy = {0: 0.99, 1: 1 - i, 2: i, 3: 1}[t]
            table = np.array([[accuracy, 1 - accuracy], [1 - accuracy, accuracy]])
            tables[t] = np.stack([table, table])
        output.append(World(str(i), weight if i == 0 else 1, tables))
    return tuple(output)


@pytest.mark.parametrize("label,chosen", [(0, 2), (1, 1)])
@pytest.mark.parametrize("limit", [None, 3])
def test_first_paid_wave_and_one_anchor_switch_tier_without_unpaid_scores(label, chosen, limit):
    m = menu(5, reference=[1, 20, 20, 20, 20])
    raw = {(1, 0): 0.9}
    s = session(m, raw, limit=limit)
    learner = Learner(s, worlds(m))
    s.dispatch(1, [0])
    learner.observe()
    advice = learner.propose()
    assert advice.anchor == 0 and s.spent == 1 and not s.tune
    assert advice.decision.action_value == 0
    assert advice.information_gain == 1
    # Independent oracle. Condition on the paid positive score, enumerate
    # the reference of each of two future rows and both hidden models.
    by_plan = []
    for policy in product((1, 2), repeat=2):
        value = F()
        for perfect, a, b in product((1, 2), (0, 1), (0, 1)):
            bit = int(perfect == 1)
            value += F(1 - bit, 8)
            for y in (a, b):
                admitted = y if policy[bit] == perfect else 1 - y
                value += F(admitted * (2 * y - 1), 8)
        by_plan.append(value)
    assert advice.decision.value == max(by_plan) == F(3, 2)
    assert learner.propose().decision == advice.decision
    assert learner.propose(allow_anchor=False).anchor is None
    assert learner.propose(hold=s.available).stop
    raw[3, 0] = label
    s.dispatch(3, [advice.anchor], purpose="anchor")
    following = learner.propose()
    assert following.tier == chosen and following.anchor is None
    assert following.weights[0] == (label, 1 - label)
    assert s.spent == 2 and s.tune == 1
    assert following.decision.value == 1
    assert np.allclose(following.gain[chosen], 0.5)
    assert np.allclose(following.accept[chosen], 0.5)
    assert np.allclose(following.positive, 0.5)
    assert learner.propose().decision == following.decision


def test_paid_anchor_can_displace_a_stronger_scan_or_be_unavailable():
    m = menu(6, (0, 1, 2, 3), reference=[2, 20, 20, 20, 20, 20])
    for case, tune in ((m, 2), (m, 1), (m.restrict((1, 2)), 2)):
        s = session(case, {(1, 0): 0.9}, tune=tune)
        s.dispatch(1, [0])
        d = Learner(s, worlds(case)).propose()
        assert d.anchor is None and set(d.gain) == set(case.tiers)
        if case is m and tune == 2:
            assert d.tier == 0 and d.information_gain > 0
            assert d.decision.probes[0].value == 1
            assert float(d.decision.action_value) == pytest.approx(1.47)
        else:
            assert not d.decision.probes
    s = session(m, {(1, 0): 0.9}, tune=2)
    s.dispatch(1, [0])
    assert not Learner(s, worlds(m), max_anchors=0).propose().decision.probes


def test_sorted_head_does_not_move_unseen_half_and_repeated_visits_are_idempotent():
    m = menu(6, (3,), lexical=[0, 0, 0, 1, 1, 1], ranks=[0, 3, 4, 2, 1, 5])
    hypotheses = []
    for p, weight in ((0.75, 2), (0.25, 1)):
        table = np.stack([np.diag([0.5, 0.5]), np.diag([1 - p, p])])
        hypotheses.append(World(str(p), weight, {3: table}))
    s = session(m, {(3, 3): 0.1}, total=3)
    learner = Learner(s, hypotheses)
    first = learner.propose()
    assert first.direction == "lexical" and first.tier == 3
    s.dispatch(3, [3])
    changed = learner.propose()
    assert changed.direction == "reverse"
    assert changed.weights[0] == first.weights[0]
    assert changed.weights[1] == pytest.approx((0.4, 0.6))
    assert np.allclose(changed.positive[:3], 0.5)
    assert np.allclose(changed.positive[3:], 0.45)
    assert learner.propose().weights == changed.weights


def test_hidden_reference_never_used_in_calibration_free_deployment():
    m = menu(6, (1, 2), lexical=[0, 0, 0, 1, 1, 1])
    s = session(m, {(1, 5): 0.99})
    learner = Learner(s, cold_worlds(m, s.mapping))
    initial = learner.propose()
    assert initial.tier in m.tiers and initial.anchor is None
    s.dispatch(1, [5])
    updated = learner.propose()
    assert updated.anchor is None and updated.positive[5] > initial.positive[5]
    assert updated.positive[0] == initial.positive[0]
    assert s.tune == 0 and len(s.waves) == 1
    zero = session(m, {}, total=0, tune=0)
    assert Learner(zero, worlds(m)).propose().stop
    only = session(m, {}, evidence="reference_only")
    assert Learner(only, worlds(m)).propose().stop


def test_calibration_adapter_masks_other_tiers_and_rejects_non_calibration():
    m = menu(4, (1,), lexical=[0, 0, 1, 1])
    s = session(m, {(1, 0): 0.4})
    # Only one authorized tier plus the offline reference, no deployment ref.
    raw = {1: np.array([0.1, 0.8, 0.9, 0.3]), 3: np.array([0.1, 0.5, 0.4, 0.7])}
    with pytest.raises(ValueError, match="calibration"):
        world_from_cal("x", 1, m, s.mapping, {}, split="test")
    w = world_from_cal("x", 1, m, s.mapping, raw, split="cal", bins=2)
    assert set(w.joint) == {1}
    assert np.array_equal(w.joint[1][0], np.eye(2))
    assert np.array_equal(w.joint[1][1], np.fliplr(np.eye(2)))
    raw[1][:] = 0
    assert np.array_equal(w.joint[1][0], np.eye(2))
    advice = Learner(s, (w,)).propose()
    assert np.allclose(advice.gain[1], [0.5, 0.5, -0.5, -0.5])
    assert advice.direction == "reverse" and advice.decision.value == 1
    with pytest.raises(ValueError, match="incompatible"):
        Learner(s, (replace(w, scope=("other",)),))


def test_three_paid_tiers_on_one_item_update_one_joint_likelihood():
    m = menu(4)
    s = session(m, {(1, 0): 0.9, (2, 0): 0.2, (3, 0): 0.75})
    hypotheses = []
    for i, (low, mid) in enumerate(((8, 9), (3, 6))):
        tables = {}
        for t, a in ((1, low), (2, mid), (3, 10)):
            table = np.array([[a, 10 - a], [10 - a, a]])
            tables[t] = np.stack([table, table])
        hypotheses.append(World(str(i), 1, tables))
    learner = Learner(s, hypotheses)
    for t in (1, 2, 3):
        s.dispatch(t, [0], "scan" if t == 1 else "upgrade")
        learner.observe()
        learner.observe()
    # Y=1,low=1,mid=0 has likelihood .5*.8*.1 or .5*.3*.4. Independent
    # multiplication of the marginal score frequencies would tie the models.
    assert learner.propose().weights[0] == pytest.approx((0.4, 0.6))
    assert s.spent == 3 and s.tune == 0


def test_unobserved_source_cell_does_not_artificially_remove_a_hypothesis():
    m = menu(4, (1,), lexical=[0, 0, 1, 1])
    s = session(m, {})
    missing = np.stack([np.eye(2), np.zeros((2, 2))])
    assert not Learner(s, (*worlds(m), World("gap", 1, {1: missing}))).propose().supported


def test_missing_prior_or_impossible_receipt_stops_without_inventing_a_law():
    m = menu(2, (1,))
    s = session(m, {(1, 0): 0.9})
    assert not Learner(s, ()).propose().supported
    w = world_from_cal("absent", 1, m, s.mapping, {1: [0, 0], 3: [0, 0]}, split="cal")
    s.dispatch(1, [0])
    d = Learner(s, (w,)).propose()
    assert not d.supported and d.stop and d.anchor is None
    assert d.gain == {} and d.positive is None and d.mapping == s.mapping
    smoothed = world_from_cal(
        "smooth", 1, m, s.mapping, {1: [0, 0], 3: [0, 0]}, split="cal", smoothing=1
    )
    assert Learner(s, (smoothed,)).propose().supported


def test_a_pure_correction_is_not_a_tuning_purchase():
    m = menu(2, (1, 3))
    s = session(m, {(1, 0): 0.8})
    s.dispatch(1, [0])
    d = Learner(s, (worlds(m)[1],)).propose()
    assert d.information_gain == 0 and not d.map_ready and d.anchor is None
    assert d.decision.probes[0].reason == "execution_review_only"


def test_limit_reopens_a_slot_but_the_posterior_has_no_routing_value():
    m = menu(3, (1, 3), reference=[1, 20, 20])
    s = session(m, {(1, 0): 0.9}, total=3, limit=1)
    prior = cold_worlds(m, s.mapping, prevalences=(0.5,), accuracies=(0.8, 0.9))
    s.dispatch(1, [0])
    d = Learner(s, prior).propose()
    # Both laws say to scan when the reference frees the slot, otherwise stop.
    # The posterior moves. The same decisions follow just from slot occupancy.
    a, b = d.decision.probes[0].outcomes
    assert a.posterior != b.posterior and a.action == "1/random" and b.action == "stop"
    assert d.information_gain == 0 and d.anchor is None
    assert d.decision.probes[0].reason == "execution_review_only"


def test_summing_six_positive_bins_does_not_give_a_negative_bit_support():
    m = menu(6, (1, 3))
    s = session(m, {(3, 0): 0.1})
    raw = {1: (np.arange(6) + 0.5) / 6, 3: np.ones(6)}
    w = world_from_cal("positive", 1, m, s.mapping, raw, split="cal", bins=6)
    learner = Learner(s, (w,))
    assert np.all(learner.propose().positive == 1)
    s.dispatch(3, [0])
    assert not learner.propose().supported


def test_map_refits_once_from_paid_pairs_and_requires_covered_score_bands():
    m = menu(5, (1, 3), lexical=[0, 0, 0, 1, 1], reference=[1, 1, 1, 1, 30])
    low = np.array([0.1, 0.9, 0.2, 0.8, 0.4])
    raw = {(1, i): x for i, x in enumerate(low)}
    raw.update({(3, i): 1 for i in range(4)})
    s = session(m, raw, total=9)
    prior = cold_worlds(m, s.mapping, prevalences=(0.5,), accuracies=(0.5,))
    learner = Learner(s, prior)
    s.dispatch(1, np.arange(5))
    learner.observe()
    s.dispatch(3, [0, 1, 3], "upgrade")
    proposal = learner.propose()
    assert proposal.mapping == s.mapping and proposal.map_ready and proposal.anchor == 2
    s.dispatch(3, [2], "anchor")
    final = learner.propose()
    a, shift = final.mapping.coefficients[1]
    assert a == 1 and shift > 0
    assert shift == pytest.approx((1 - expit(logit(low[:4]) + shift)).sum())
    assert s.scores[4] < 0.5
    s.recalibrate(final.mapping)
    assert s.scores[4] > 0.5 and learner.propose().mapping == final.mapping
    assert s.spent == 9 and s.tune == 1
    assert s.finish("done").result == (0, 1, 2, 3, 4)


def test_group_selected_verification_is_excluded_and_overwritten_history_rejected():
    groups = Groups(((0, 1),), (77,), {(1, "S1"): np.ones((1, 64), dtype=np.int64)})
    m = replace(menu(4), groups=groups)
    s = session(m, {(1, 0): 0.9, (1, 1): 0.9})
    learner = Learner(s, cold_worlds(m, s.mapping))
    weights = learner.propose().weights
    s.check_groups("S1", 1, [0])
    d = learner.propose()
    assert d.weights == weights and not d.decision.probes and s.spent == 3
    s = session(m, {(1, 0): 0.9, (3, 0): 1})
    learner = Learner(s, worlds(m))
    s.dispatch(1, [0])
    s.dispatch(3, [0], "upgrade")
    with pytest.raises(ValueError, match="before upgrading"):
        learner.propose()


def test_quota_and_policy_floor_do_not_grant_quality_or_free_slots():
    m = menu(5)
    s = session(m, {(3, 0): 1}, limit=1)
    s.dispatch(3, [0])
    assert Learner(s, worlds(m)).propose().stop
    floor = session(m, {}, epsilon=0.1)
    with pytest.raises(UnsupportedContract):
        Learner(floor, worlds(m))
    assert Learner(floor, worlds(m), allow_policy_floor=True).propose().supported
    with pytest.raises(ValueError, match="qualification"):
        floor.finish("missing")


def test_prefix_against_every_integer_cut_with_nonmonotone_tail_prices():
    rng = np.random.default_rng(127)
    prices = rng.integers(1, 10, size=(137, 64))
    ids = rng.permutation(len(prices))
    bills = [
        sum(int(prices[ids[i : min(i + 64, n)], min(64, n - i) - 1].sum()) for i in range(0, n, 64))
        for n in range(len(prices) + 1)
    ]
    for room in range(max(bills) + 2):
        best = max(i for i, c in enumerate(bills) if c <= room)
        assert _prefix(prices, ids, room) == (best, bills[best])
