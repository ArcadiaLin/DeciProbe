"""Synthetic dispatch and settlement checks for the rolling optimizer.

optimize() tests entry selection. run() isolates the registered online policy
when the prior-only projection is inapplicable or another arm may win.
"""

from dataclasses import replace

import numpy as np
import pytest

from system.contract.compiler import Contract
from system.contract.query import Budgets, Pool, QueryContract, ReferenceProtocol
from system.execution.learning import World, cold_worlds, world_from_cal
from system.optimizer.planner import Knowledge, Optimizer
from system.optimizer.prior import prior_estimates
from system.physical.menu import Mapping, Menu


def menu(n, tiers, *, lexical=None, ranks=None):
    return Menu(
        tuple(f"{i:03d}" for i in range(n)),
        np.zeros(n) if lexical is None else np.asarray(lexical),
        {0: np.arange(n) if ranks is None else np.asarray(ranks)},
        ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"),
        {t: np.ones((n, 64), np.int64) for t in tiers},
    )


def mapping(m, ref=3, threshold=0.5, ge=True):
    return Mapping(ref, {t: (1.0, 0.0) for t in m.tiers if t != ref}, threshold, ge)


def optimizer(m, worlds, cap, *, tune=0, limit=None, evidence="any_direct", fitted=None, fp=1):
    budgets = Budgets(
        exec=cap / 1e9,
        tune=tune / 1e9,
        pools=(Pool("local", ("exec", "tune"), cap / 1e9),),
    )
    fitted = fitted or mapping(m)
    ref = ReferenceProtocol(
        tier=m.tier_names[fitted.ref],
        threshold=fitted.threshold,
        tie_rule="ge" if fitted.ge else "gt",
    )
    q = QueryContract(budgets=budgets, l_fn=0, l_fp=fp, limit=limit, reference=ref)
    return Optimizer(Contract(q, evidence=evidence), m, Knowledge(fitted, worlds=tuple(worlds)))


class Receipts:
    """Only explicitly priced calls have readouts. A second read fails."""

    def __init__(self, raw):
        self.raw = dict(raw)
        self.calls = []

    def __call__(self, tier, kind, ids):
        assert kind == "S0"
        self.calls.append((tier, tuple(ids.tolist())))
        assert all((tier, i) in self.raw for i in ids), (
            f"unexpected or repeated call {self.calls[-1]}"
        )
        return np.array([self.raw.pop((tier, i)) for i in ids])

    def check(self, opt, frozen):
        assert self.calls == [(w.tier, w.ids) for w in frozen.waves]
        spent = tune = 0
        paid = {}
        for wave in frozen.waves:
            price = opt.menu.costs[wave.tier]
            fee = sum(int(price[i, len(wave.ids) - 1]) for i in wave.ids)
            assert wave.fee == fee and wave.hold == 0
            spent += fee
            if wave.purpose == "anchor":
                assert wave.tier == opt.knowledge.mapping.ref and len(wave.ids) == 1
                tune += fee
            for i in wave.ids:
                if wave.purpose == "scan":
                    assert i not in paid
                else:
                    assert paid[i] < wave.tier
                paid[i] = wave.tier
        assert frozen.judged == len(paid) and set(frozen.result) <= paid.keys()
        assert frozen.spent == spent <= opt.cap
        assert frozen.tune == tune <= opt.problem.query.budgets.tune * 1e9


def events(frozen, kind="information"):
    return [event for event in frozen.events if event["kind"] == kind]


def anchor_problem(*, tune=5, weights=(5, 3), ref=3):
    # Two deployed non-reference tiers swap roles. Both give a positive half
    # the time under either hypothesis. Only a paired reference identifies it.
    m = menu(72, (1, 2, 3))
    alternatives = [t for t in m.tiers if t != ref]
    fees = {t: np.full((m.n, 64), 2, np.int64) for t in alternatives}
    for c in fees.values():
        c[:, 63] = 1
    fees[ref] = np.full((m.n, 64), 1000, np.int64)
    fees[ref][0] = 5
    m = replace(m, costs=fees)
    worlds = []
    for t, weight in zip(alternatives, weights, strict=True):
        joint = {}
        for u in m.tiers:
            a = np.eye(2) if u in (t, ref) else np.fliplr(np.eye(2))
            joint[u] = np.stack([a, a])
        worlds.append(World(str(t), weight, joint))
    return optimizer(m, worlds, 72, tune=tune, fitted=mapping(m, ref))


@pytest.mark.parametrize("bit,next_tier", [(0, 2), (1, 1)])
def test_automatic_selection_pays_one_anchor_and_dispatches_the_contingent_tier(bit, next_tier):
    opt = anchor_problem()
    # The actual W64 first bid has density 1/8 > (1/2)/5 for the reference.
    # The entry projection and the router therefore agree on this prefix.
    estimates = prior_estimates(opt, (0,))
    assert estimates["Adaptive/value"].utility == pytest.approx(8 + 7 / 8)
    raw = {(1, i): 0.9 if i == 0 else 0.1 for i in range(64)}
    raw[3, 0] = bit
    raw[next_tier, 64] = 0.9
    backend = Receipts(raw)
    decision, f = opt.optimize(0, backend)
    assert decision.selected == "Adaptive/value" and decision.baseline is not None
    assert estimates[decision.baseline].utility == pytest.approx(8 + 1 / 2)
    backend.check(opt, f)
    assert backend.calls == [(1, tuple(range(64))), (3, (0,)), (next_tier, (64,))]
    assert [w.purpose for w in f.waves] == ["scan", "anchor", "scan"]
    assert (f.spent, f.tune, f.judged) == (64 + 5 + 2, 5, 65)
    assert f.result == ((0, 64) if bit else (64,))
    purchase, revision = events(f)[1:3]
    # Eight ns remain. Four blind scans yield 4*(5/8-3/8)/2 = 1/2.
    # Buying leaves one perfect scan and a 3/8 chance of correcting row 0.
    assert purchase["after"] == 1 and purchase["anchor"] == 0
    assert purchase["expected"] == pytest.approx(1 / 2)
    assert purchase["probes"][0][1] == pytest.approx(7 / 8)
    assert purchase["gain"] == pytest.approx(3 / 8)
    assert purchase["information_gain"] == pytest.approx(3 / 8)
    assert revision["after"] == 2 and revision["weights"][0] == (bit, 1 - bit)
    assert events(f, "routing")[0]["tier_changes"] == 1 - bit


def test_symmetric_worlds_cannot_credit_a_zero_bid_first_wave_and_its_anchor():
    opt = anchor_problem(weights=(1, 1))
    # With identical marginal signals and opposite quality, the two cheap
    # tiers have zero immediate value. The only positive bid is the reference
    # itself. Projecting the cheap W64 wave would invent a 1.0-valued plan.
    estimates = prior_estimates(opt, (0,))
    for arm in ("Adaptive/reuse", "Adaptive/value"):
        assert estimates[arm].utility == pytest.approx(1 / 2)
        backend = Receipts({(3, 0): 1})
        f = opt.run(arm, 0, backend)
        backend.check(opt, f)
        assert backend.calls == [(3, (0,))]
        assert f.tune == 0 and f.spent == 5 and f.result == (0,)


@pytest.mark.parametrize("scale", [1, 10, 100])
def test_rescaling_tied_prior_weights_cannot_trigger_a_real_payment(scale):
    # At p=7/10 both suffixes are worth 4*(p-1/2) = 3/2-p = 4/5.
    # Rounding after 64 equal-likelihood receipts must not break this tie.
    opt = anchor_problem(weights=(7 * scale, 3 * scale))
    backend = Receipts({(1, i): 0.9 if i == 0 else 0.1 for i in range(68)})
    f = opt.run("Adaptive/value", 0, backend)
    backend.check(opt, f)
    quote = events(f)[1]
    assert quote["expected"] == pytest.approx(4 / 5)
    assert quote["information_gain"] == pytest.approx(3 / 10)
    assert quote["anchor"] is None and quote["gain"] == 0
    assert f.tune == 0 and f.judged == 68


@pytest.mark.parametrize("bit", [0, 1])
def test_anchor_under_limit_can_saturate_or_release_the_last_slot_and_switch_tier(bit):
    source = anchor_problem()
    m = menu(5, (1, 2, 3))
    m = replace(m, costs={**m.costs, 3: source.menu.costs[3][:5]})
    opt = optimizer(m, source.knowledge.worlds, 7, tune=5, limit=1)
    backend = Receipts({(1, 0): 0.9, (3, 0): bit, (2, 1): 0.9})
    f = opt.run("Adaptive/value", 0, backend)
    backend.check(opt, f)
    quote = events(f)[1]
    # A negative reference (3/8) corrects one false admission and switches
    # the final fresh judgment to the perfect alternative (1/2).
    assert quote["gain"] == pytest.approx(9 / 16)
    assert quote["information_gain"] == pytest.approx(3 / 16)
    assert f.tune == 5 and f.waves[1].purpose == "anchor"
    if bit:
        assert f.stop == "reference_saturated" and f.spent == 6 and f.result == (0,)
        assert len(backend.calls) == 2
    else:
        assert backend.calls[-1] == (2, (1,)) and f.spent == 7 and f.result == (1,)
        assert events(f, "routing")[0]["removals"] == 1


@pytest.mark.parametrize("tune,weights", [(4.9, (5, 3)), (5, (23, 9))])
def test_fractional_cap_or_lost_scan_opportunity_blocks_the_purchase(tune, weights):
    opt = anchor_problem(tune=tune, weights=weights)
    estimates = prior_estimates(opt, (0,))
    assert estimates["Adaptive/value"] == estimates["Adaptive/reuse"]
    backend = Receipts({(1, i): 0.9 if i == 0 else 0.1 for i in range(68)})
    f = opt.run("Adaptive/value", 0, backend)
    backend.check(opt, f)
    assert f.tune == 0 and f.judged == 68 and f.spent == 72
    choice = events(f)[1]
    assert choice["anchor"] is None
    if tune < 5:
        assert choice["probes"] == []
    else:
        assert choice["information_gain"] == pytest.approx(9 / 32)
        assert choice["probes"][0][1] == pytest.approx(25 / 32)
        assert choice["expected"] == pytest.approx(28 / 32)


def test_reference_below_both_alternatives_cannot_be_bought_as_a_backward_upgrade():
    opt = anchor_problem(ref=1)
    estimates = prior_estimates(opt, (0,))
    assert estimates["Adaptive/value"] == estimates["Adaptive/reuse"]
    backend = Receipts({(2, i): 0.9 if i == 0 else 0.1 for i in range(68)})
    f = opt.run("Adaptive/value", 0, backend)
    backend.check(opt, f)
    assert f.tune == 0 and all(w.tier == 2 and w.purpose == "scan" for w in f.waves)


@pytest.mark.parametrize("first,tier,posterior", [(0.1, 2, 5 / 14), (0.9, 1, 5 / 6)])
def test_transfer_uses_first_production_response_to_route_a_different_item(first, tier, posterior):
    m = menu(4, (1, 2))
    # Synthetic source panels have different signal frequencies but identical
    # reference prevalence. The deployment mask excludes reference calls.
    y = np.array([0.1, 0.9, 0.9, 0.9])
    worlds = [
        world_from_cal(
            str(t), weight, m, mapping(m), {t: y, 3 - t: 1 - y, 3: y}, split="cal", bins=2
        )
        for t, weight in ((1, 5), (2, 3))
    ]
    opt = optimizer(m, worlds, 2, tune=1)
    assert "Adaptive/value" not in opt.programs
    backend = Receipts({(1, 0): first, (tier, 1): 0.9})
    f = opt.run("Adaptive/reuse", 0, backend)
    backend.check(opt, f)
    assert backend.calls == [(1, (0,)), (tier, (1,))]
    assert events(f)[1]["weights"][0][0] == pytest.approx(posterior)
    assert f.tune == 0 and f.spent == 2


@pytest.mark.parametrize("fp,tier,count", [(1, 1, 2), (5, 2, 1)])
def test_false_positive_cost_changes_entry_and_rolling_tier_on_the_same_panel(fp, tier, count):
    m = menu(8, (1, 2))
    m = replace(m, costs={1: m.costs[1], 2: 2 * m.costs[2]})
    y = np.array([0.95] * 4 + [0.05] * 4)
    source = {1: np.array([0.95] * 5 + [0.05] * 3), 2: y, 3: y}
    w = world_from_cal("source", 1, m, mapping(m), source, split="cal")
    opt = optimizer(m, (w,), 2, fp=fp)
    # At fixed cost 2, compare two 2B scans worth 2*(4-fp)/8 to one 4B
    # scan worth 4/8. A fixed-tier comparator wins the entry tie in both.
    for arm in (None, "Adaptive/reuse"):
        backend = Receipts({(tier, i): 0.95 for i in range(count)})
        if arm is None:
            decision, f = opt.optimize(0, backend)
            assert decision.selected == decision.baseline
        else:
            f = opt.run(arm, 0, backend)
        backend.check(opt, f)
        assert f.spent == 2 and f.result == tuple(range(count))
        assert {w.tier for w in f.waves} == {tier}


@pytest.mark.parametrize("bit,order,suffix", [(0, "reverse", (0, 1)), (1, "lexical", (3, 5))])
def test_paid_head_reorders_lexical_halves_without_moving_unseen_half(bit, order, suffix):
    m = menu(6, (3,), lexical=[0, 0, 0, 1, 1, 1], ranks=[0, 3, 4, 2, 1, 5])
    worlds = [
        World(str(p), weight, {3: np.stack([np.diag([0.5, 0.5]), np.diag([1 - p, p])])})
        for p, weight in ((0.75, 2), (0.25, 1))
    ]
    opt = optimizer(m, worlds, 3)
    backend = Receipts({(3, i): bit for i in (4, *suffix)})
    f = opt.run("Adaptive/reuse", 0, backend)
    backend.check(opt, f)
    assert backend.calls == [(3, (i,)) for i in (4, *suffix)]
    before, after = events(f)[:2]
    assert before["direction"] == "lexical" and after["direction"] == order
    assert before["weights"][0] == after["weights"][0]
    assert before["weights"][1] != after["weights"][1]


def test_prior_uses_reference_bits_and_only_needs_target_occupied_cells():
    m = menu(4, (3,))
    fitted = mapping(m, threshold=0.92, ge=False)
    panel = {3: np.array([0.91, 0.92, 0.96, 0.99])}
    w = world_from_cal("source", 1, m, fitted, panel, split="cal", bins=2)
    opt = optimizer(m, (w,), 4, fitted=fitted)
    # Both bin centers are below .92. Their encoded reference bits still count.
    assert prior_estimates(opt, (0,))["Adaptive/reuse"].utility == 2
    backend = Receipts({(3, i): x for i, x in enumerate([0.1, 0.92, 0.93, 1.0])})
    _, f = opt.optimize(0, backend)
    backend.check(opt, f)
    assert f.result == (2, 3)
    shifted = optimizer(replace(m, lexical=np.arange(4)), (w,), 4, fitted=fitted)
    d, run = shifted.optimize(0, Receipts({}))
    assert d.status == "unresolved" and run is None


def test_cold_limit_saturation_stops_without_draining_the_pool():
    m = menu(5, (1, 3))
    opt = optimizer(m, cold_worlds(m, mapping(m)), 5, tune=2, limit=1, evidence="reference_only")
    backend = Receipts({(3, 0): 1})
    f = opt.run("Adaptive/value", 0, backend)
    backend.check(opt, f)
    assert f.stop == "reference_saturated" and f.result == (0,)
    assert f.spent == 1 and f.tune == 0


@pytest.mark.parametrize("impossible", [0, 2])
def test_zero_support_stops_before_next_scan_even_between_scheduled_refreshes(impossible):
    m = menu(10, (1,))
    worlds = cold_worlds(m, mapping(m), prevalences=(1,), accuracies=(1,))
    opt = optimizer(m, worlds, 10)
    backend = Receipts({(1, i): 0.9 if i < impossible else 0.1 for i in range(impossible + 1)})
    f = opt.run("Adaptive/reuse", 0, backend)
    backend.check(opt, f)
    assert f.stop == "missing_policy_support" and f.spent == impossible + 1
    (loss,) = events(f, "support_lost")
    assert loss["after"] == impossible + 1 and loss["fallback"] == "stop"
    assert f.result == tuple(range(impossible))


@pytest.mark.parametrize("tune,both_sides", [(0, True), (5, True), (5, False)])
def test_final_reference_pair_can_fit_map_and_readmit_a_different_row(tune, both_sides):
    m = menu(5, (1, 3))
    low = np.full((5, 64), 2, np.int64)
    low[:, 4] = 1
    ref = np.repeat(np.array([4, 4, 4, 5, 99], np.int64)[:, None], 64, axis=1)
    ref[:3, 2] = 3
    m = replace(m, costs={1: low, 3: ref})
    worlds = cold_worlds(m, mapping(m), prevalences=(0.5,), accuracies=(0.75,))
    opt = optimizer(m, worlds, 19, tune=tune)
    panel = [0.35, 0.65, 0.35, 0.65] if both_sides else [0.65] * 4
    raw = {(1, i): x for i, x in enumerate([*panel, 0.4])}
    backend = Receipts({**raw, **{(3, i): 1 for i in range(4)}})
    f = opt.run("Adaptive/value" if tune else "Adaptive/reuse", 0, backend)
    backend.check(opt, f)
    assert backend.calls == [(1, (0, 1, 2, 3, 4)), (3, (0, 1, 2)), (3, (3,))]
    assert f.spent == 19 and f.waves[1].purpose == "upgrade"
    if tune:
        assert events(f)[1]["probes"][0][-1] == "execution_review_only"
    assert f.tune == (tune if both_sides else 0)
    if tune and both_sides:
        assert events(f)[2]["map_ready"]
    if both_sides:
        (fit,) = events(f, "mapping")
        assert fit["after"] == 3 and fit["coefficients"]["1"][1] > np.log(1.5)
        assert f.result == (0, 1, 2, 3, 4)
    else:
        assert not events(f, "mapping") and f.result == (0, 1, 2, 3)
