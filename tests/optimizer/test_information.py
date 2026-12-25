"""Finite Bayesian decisions checked against explicit contingent-policy enumeration."""

from dataclasses import replace
from fractions import Fraction as F
from itertools import product
from math import inf, nan
from random import Random

import pytest

from system.statistics.information import Action, Outcome, Probe, choose_information, posterior

STOP = Action("stop", (0, 0))
LEFT = Action("low/left", (1, 0), 3)
RIGHT = Action("high/right", (0, 1), 3)
MENU = (STOP, LEFT, RIGHT)
ANCHOR = Probe(
    "review",
    1,
    (
        Outcome("positive", (F(3, 4), F(1, 4)), MENU),
        Outcome("negative", (F(1, 4), F(3, 4)), MENU),
    ),
)


def test_paid_bin_update_switches_tier_and_direction_or_stops():
    weights = (1, 2)
    assert choose_information(weights, MENU, budget=3).action == RIGHT.name
    updated = posterior(weights, (F(3, 4), F(1, 4)))
    assert updated == (F(3, 5), F(2, 5))
    assert choose_information(updated, MENU, budget=3).action == LEFT.name
    # Re-reading this same bin contributes no further evidence.
    assert posterior(updated, (1, 1)) == updated
    assert posterior(updated, (1, F(1, 2))) == (F(3, 4), F(1, 4))
    risky = Action("admit", (2, -5))
    assert choose_information(updated, (STOP, risky), budget=0).action == STOP.name
    assert choose_information(updated, (risky,), budget=0).value == F(-4, 5)
    assert posterior((1e-300, 1), (1e-300, 0)) == (1, 0)


def test_reoptimize_both_menus_and_buy_only_for_strict_net_gain():
    fallback = Action("another tier", (F(7, 10),) * 2, 4)
    now = (*MENU, fallback)
    result = choose_information((1, 1), now, (ANCHOR,), budget=4)
    assert result.action == fallback.name and result.action_value == F(7, 10)
    assert result.purchase == ANCHOR.name and result.value == F(3, 4)
    assert result.gain == F(1, 20)
    for z, action, branch in zip(
        ANCHOR.outcomes, (LEFT, RIGHT), result.probes[0].outcomes, strict=True
    ):
        assert branch.action == action.name
        assert branch.posterior == posterior((1, 1), z.likelihood)
        assert (branch.name, branch.probability, branch.value) == (z.name, F(1, 2), F(3, 4))

    # With a separately declared objective charge the same acquisition now ties.
    tied = replace(ANCHOR, penalty=F(1, 20))
    decision = choose_information((1, 1), now, (tied,), budget=4)
    assert decision.purchase is None and decision.gain == 0
    # Conditional adaptation gains 1/4 over either fixed post-purchase route,
    # yet the displaced immediate program makes the purchase lose 1/8 overall.
    better = Action("strong", (F(7, 8),) * 2, 4)
    d = choose_information((1, 1), (*MENU, better), (ANCHOR,), budget=4)
    assert d.probes[0].value - d.action_value == -F(1, 8)
    assert d.purchase is None and d.action == better.name


def test_unchanged_posterior_can_still_have_direct_confirmation_value():
    # The reference both verifies an item and reveals a symbol. It conveys
    # no information about the latent distribution in this example.
    known = Action("return confirmed", (2, 2))
    review = Probe(
        "confirm",
        1,
        (Outcome("yes", (0.5, 0.5), (known,)), Outcome("no", (0.5, 0.5), (STOP,))),
    )
    d = choose_information((1, 3), (STOP,), (review,), budget=1)
    assert d.purchase == review.name and d.gain == 1
    assert all(z.posterior == (F(1, 4), F(3, 4)) for z in d.probes[0].outcomes)
    # If merely informative and the menus stay identical, a common optimal
    # action makes this purchase worthless despite its informative signal.
    d = choose_information((4, 1), MENU, (ANCHOR,), budget=4)
    assert d.purchase is None and d.value == d.probes[0].value == F(4, 5)
    assert all(z.action == LEFT.name for z in d.probes[0].outcomes)


def test_shared_budget_and_independent_account_caps_all_bind():
    def decide(budget, **caps):
        return choose_information((1, 1), MENU, (ANCHOR,), budget=budget, **caps)

    assert decide(4, tune_cap=1, exec_cap=3).purchase == ANCHOR.name
    assert decide(3, tune_cap=1, exec_cap=3).probes[0].value == 0
    assert decide(4, exec_cap=2).action == STOP.name
    assert decide(4, exec_cap=2).purchase is None
    assert decide(4, tune_cap=0).probes[0].reason == "tune_cap"
    assert decide(0).probes[0].reason == "budget"
    assert decide(0).value == 0
    # Nanosecond charges must not round through a float.
    huge = replace(ANCHOR, cost=2**55)
    assert choose_information((1, 1), MENU, (huge,), budget=2**55 + 3).purchase
    assert not choose_information((1, 1), MENU, (huge,), budget=2**55 + 2).purchase


def test_missing_evidence_and_even_zero_probability_branches_need_legal_handling():
    assert posterior((1, 0), (0, 1)) is None
    for missing in (None, (), (0, 0)):
        d = choose_information(missing, MENU, (ANCHOR,), budget=9)
        assert d.reason == "no_support"
        assert d.purchase is d.action is d.value is d.gain is None
    failure = Outcome("failure", (0, 0), (Action("repair", (0, 0), 4),))
    probe = replace(ANCHOR, outcomes=(*ANCHOR.outcomes, failure))
    d = choose_information((1, 1), MENU, (probe,), budget=4)
    assert d.purchase is None and d.probes[0].reason == "no_completion"
    d = choose_information((1, 1), MENU, (probe,), budget=5)
    last = d.probes[0].outcomes[-1]
    assert d.purchase == probe.name and last.probability == 0 and last.action == "repair"
    assert last.posterior is last.value is None
    # No implicit zero-valued stop when the host could not provide one.
    d = choose_information((1, 1), (LEFT,), budget=2)
    assert d.reason == "no_completion" and d.value is None
    d = choose_information((1, 1), (), (ANCHOR,), budget=4)
    assert d.action is d.action_value is d.gain is None and d.purchase == ANCHOR.name


def test_float_kernel_is_explicitly_normalized_but_exact_mismatch_rejected():
    def noisy(x):
        pos, neg = ANCHOR.outcomes
        return replace(ANCHOR, outcomes=(replace(pos, likelihood=(x, F(1, 4))), neg))

    x = 0.75 + 1e-10
    d = choose_information((1, 1), MENU, (noisy(x),), budget=4)
    a, b = d.probes[0].outcomes
    q = F(x) / (F(x) + F(1, 4))
    assert a.probability == (q + F(1, 4)) / 2
    assert a.probability + b.probability == 1
    assert a.posterior == posterior((1, 1), (q, F(1, 4)))
    for p, tolerance in ((noisy(x), 0), (noisy(F(x)), 1e-9), (noisy(0.8), 1e-9)):
        with pytest.raises(ValueError, match="sum to one"):
            choose_information((1, 1), MENU, (p,), budget=4, likelihood_tolerance=tolerance)


def test_unidentified_direction_and_paid_failure_are_not_free():
    # Same feedback laws, opposite optimal tiers. A deterministic policy incurs
    # loss 1 in one of the two states, despite a valid Bayesian tie break.
    failure = Outcome("failure", (1, 1), (Action("recovery", (-1, -1)),))
    d = choose_information((1, 1), MENU, (Probe("fail", 1, (failure,)),), budget=4)
    assert d.action == LEFT.name and d.value == F(1, 2)
    assert d.probes[0].value == -1 and d.purchase is None
    # Ties between strictly improving purchases retain the registered order.
    other = replace(ANCHOR, name="similar")
    assert choose_information((1, 1), MENU, (other, ANCHOR), budget=4).purchase == other.name


def test_two_complementary_anchors_must_be_offered_as_a_joint_policy():
    # In each of four equally weighted hypotheses the correct direction is
    # determined by parity. Neither bit alone changes either direction's value.
    weights = (1, 1, 1, 1)
    routes = (Action("even", (1, 0, 0, 1), 1), Action("odd", (0, 1, 1, 0), 1))
    hidden = tuple(product((0, 1), repeat=2))

    def offer(key, cost, signal):
        symbols = tuple(
            Outcome(str(z), tuple(int(signal(h) == z) for h in hidden), routes)
            for z in sorted(set(map(signal, hidden)))
        )
        return Probe(key, cost, symbols)

    singles = (offer("x", 1, lambda h: h[0]), offer("y", 1, lambda h: h[1]))
    one = choose_information(weights, routes, singles, budget=3)
    assert one.value == F(1, 2) and one.purchase is None
    probes = (*singles, offer("xy", 2, lambda h: h))
    two = choose_information(weights, routes, probes, budget=3)
    assert two.purchase == "xy" and two.value == 1
    assert choose_information(weights, routes, probes, budget=2).purchase is None


@pytest.mark.parametrize("bad", [-1, True, nan, inf, 1.5])
def test_invalid_inputs_and_duplicate_or_misaligned_routes(bad):
    with pytest.raises((TypeError, ValueError)):
        posterior((1, 1), (bad, 1))
    with pytest.raises(ValueError):
        choose_information((1, 1), MENU, budget=bad)


def test_menu_validation():
    with pytest.raises(ValueError):
        posterior((1, 1), (1,))
    with pytest.raises(ValueError):
        posterior((-1, 1), (1, 1))
    with pytest.raises(ValueError):
        choose_information((1, 1), MENU, budget=4, likelihood_tolerance=1)
    for actions in ((LEFT, LEFT), (Action("bad", (1,)),), (Action("bad", (inf, 0)),)):
        with pytest.raises(ValueError):
            choose_information((1, 1), actions, budget=4)
    for probes in (
        (ANCHOR, ANCHOR),
        (replace(ANCHOR, outcomes=()),),
        (replace(ANCHOR, penalty=-1),),
        (replace(ANCHOR, outcomes=ANCHOR.outcomes * 2),),
    ):
        with pytest.raises(ValueError):
            choose_information((1, 1), MENU, probes, budget=4)


def _menu(rng, n):
    return tuple(
        Action(str(j), tuple(F(rng.randrange(-3, 6), 3) for _ in range(n)), rng.randrange(5))
        for j in range(3)
    )


def _probe(rng, n, j):
    counts = []
    for _ in range(n):
        a, b = sorted(rng.choices(range(5), k=2))
        counts.append((a, b - a, 4 - b))
    symbols = tuple(
        Outcome(str(z), tuple(F(row[z], 4) for row in counts), _menu(rng, n)) for z in range(3)
    )
    return Probe(str(j), rng.randrange(4), symbols, F(rng.randrange(3), 4))


def test_independent_enumeration_of_all_contingent_actions():
    """Enumerate policies before taking expectations. Never condition on a hidden state."""
    rng = Random(718)
    for _ in range(96):
        n = rng.randrange(2, 5)
        w = (1, *(rng.randrange(4) for _ in range(n - 1)))
        budget, execution, tuning = (rng.randrange(7) for _ in range(3))

        actions = _menu(rng, n)
        probes = (_probe(rng, n, 0), _probe(rng, n, 1))
        result = choose_information(
            w, actions, probes, budget=budget, exec_cap=execution, tune_cap=tuning
        )
        candidates = []
        for a in actions:
            if a.cost <= min(execution, budget):
                candidates.append((sum(w[h] * a.values[h] for h in range(n)) / sum(w), None))
        assert result.action_value == max((v for v, _ in candidates), default=None)
        for p, report in zip(probes, result.probes, strict=True):
            legal = []
            for policy in product(*(z.actions for z in p.outcomes)):
                reserve = max(a.cost for a in policy)
                if p.cost > tuning or reserve > execution or p.cost + reserve > budget:
                    continue
                gross = sum(
                    w[h] * z.likelihood[h] * a.values[h]
                    for h in range(n)
                    for z, a in zip(p.outcomes, policy, strict=True)
                )
                legal.append(gross / sum(w) - p.penalty)
            assert report.value == max(legal, default=None)
            candidates.extend((v, p.name) for v in legal)
        optimum = max(candidates, key=lambda pair: pair[0], default=(None, None))
        assert (result.value, result.purchase) == optimum
