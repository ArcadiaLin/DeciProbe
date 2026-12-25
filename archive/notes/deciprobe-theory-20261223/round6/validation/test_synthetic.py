"""Independent checks for synthetic probabilities, gate semantics and billing."""

from collections import Counter
from itertools import product
from math import fsum

import pytest

from round6.adapters.synthetic import TIERS, Endpoint, make_domain, response
from round6.statistics.behavior import Behavior
from system.v2.gates import existence, witness_gate
from system.v2.layer1 import schemes_from_specs

RATES = ((0.75, 0.19), (0.82, 0.12), (0.94, 0.08), (1, 0))


def test_public_domain():
    bundle, cat, costs = make_domain(10)
    assert bundle.observations == ()
    assert len(bundle.candidates) == 10
    assert len({a.key for a in bundle.actions}) == len(bundle.actions) == 56
    assert all(
        c.features == (("bm25", float(i % 4)),) and c.prior is None
        for i, c in enumerate(bundle.candidates)
    )
    _, scheme = schemes_from_specs(cat.bucket_specs, ["bm25__zero_bucket_then_quantile__k4"])
    assert len({scheme.bucket_of(i) for i in range(4)}) == 4
    for a in bundle.actions:
        if a.kind == "S0":
            assert a.tokens == 100 and a.key == f"{a.members[0]}/{a.tier}"
        else:
            assert a.tokens == 128 and a.k == len(a.members) == 4
            assert a.bucket == "synthetic::single::all"
        unit = (1, 1.6, 2.8, 5)[TIERS.index(a.tier)]
        assert (
            a.cost
            == costs.call(a)
            == unit * (a.tokens / 100 + 0.6 / 32) * (1.12 if a.kind == "S2" else 1)
        )
    for tier in TIERS:
        for kind in ("S1", "S2"):
            merged = tuple(
                i for a in bundle.actions if (a.tier, a.kind) == (tier, kind) for i in a.members
            )
            assert merged == tuple(f"i{i:06d}" for i in range(8))
    direct, _, _ = make_domain(10, groups=False)
    assert direct.actions == tuple(a for a in bundle.actions if a.kind == "S0")
    assert len(make_domain(3)[0].actions) == 12


def test_conditional_histograms():
    _, cat, _ = make_domain()
    model = Behavior(cat)
    assert cat.selectivity_prior == 0.25
    assert len(cat.transitions) == 3
    for index, (tier, (h, f)) in enumerate(zip(TIERS, RATES, strict=True)):
        assert cat.platt[tier] == (1, 0)
        assert cat.h1f1(tier, 0.5) == pytest.approx((h, f))
        pos, neg = h / (h + 3 * f), (1 - h) / (1 - h + 3 * (1 - f))
        support = set(cat.signal[tier][1]) | set(cat.signal[tier][0])
        assert sorted(support) == pytest.approx([neg, pos])
        gain = model.scan(tier, 0.25, 1, 1)
        assert gain.gain == pytest.approx(0.25 * h - 0.75 * f)
        for high, (tp, fp) in zip(TIERS[index + 1 :], RATES[index + 1 :], strict=True):
            for low in support:
                update = model.upgrade(tier, high, low, low, 1, 1)
                assert (update.accept_y1, update.accept_y0) == pytest.approx((tp, fp))
                assert update.gain == pytest.approx(low * tp - (1 - low) * fp - max(0, 2 * low - 1))


@pytest.mark.parametrize("kind", ["S1", "S2"])
def test_structure_against_every_label_assignment(kind):
    _, cat, _ = make_domain()
    branches, sizes, skipped, classes = Counter(), Counter(), Counter(), Counter()
    for y in product((0, 1), repeat=4):
        n = sum(y)
        c, weight = min(2, n), 3 ** (4 - n)
        if kind == "S1":
            result = existence(float(n > 0), tuple(range(4)), 0.5)
        else:
            probs = [0.0] * 6
            probs[0 if n == 0 else (1 + y.index(1) if n == 1 else 5)] = 1.0
            result = witness_gate(tuple(probs), tuple(range(4)), 0.9, 0.95)
        classes[c] += weight
        branches[result.branch] += weight
        for i, label in enumerate(y):
            sizes[c, label] += weight
            if i not in result.verify:
                skipped[c, label] += weight
    assert sum(classes.values()) == 256
    for tier, (_, f) in zip(TIERS, RATES, strict=True):
        gate = cat.structure(kind, tier, 4)
        assert gate.n_groups == tuple(classes[c] for c in range(3))
        assert gate.branch_probs(0.25) == pytest.approx({k: v / 256 for k, v in branches.items()})
        assert Counter(gate.n_members) == sizes
        assert Counter(gate.n_skip) == skipped
        assert gate.skip_rates(0.25, 1, None) == 0
        expected = sum(skipped.values()) / sum(v for (_, label), v in sizes.items() if label == 0)
        assert gate.skip_rates(0.25, 0, None) == pytest.approx(expected)
        assert gate.skip_rates(0.25, 0, 0.5) == pytest.approx(expected * f)


def test_order_independence_and_true_witness():
    bundle, _, costs = make_domain(128)
    ep = Endpoint(costs, response(124))
    paid = {o.key: o.probabilities for o in ep.execute(bundle.actions)}
    other = Endpoint(costs, response(124))
    for wave in (bundle.actions[1::2], bundle.actions[::2]):
        assert all(o.probabilities == paid[o.key] for o in other.execute(wave))
    seen = set()
    for a in bundle.actions:
        if a.kind == "S0":
            continue
        hits = [i for i, c in enumerate(a.members) if paid[f"{c}/{TIERS[-1]}"][1] == 1]
        seen.add(min(2, len(hits)))
        p = paid[a.key]
        if a.kind == "S1":
            assert p[1] == float(bool(hits))
        else:
            assert len(p) == 6 and sum(p) == 1
            assert p.index(1.0) == (0 if not hits else hits[0] + 1 if len(hits) == 1 else 5)
    assert seen == {0, 1, 2}


def test_bucket_drift_is_private_and_reversible():
    bundle, cat, costs = make_domain(4096, groups=False)
    reference = [a for a in bundle.actions if a.tier == TIERS[-1]]
    means = []
    for reverse in (False, True):
        private = Endpoint(costs, response(982, drift=True, reverse=reverse))
        values = [o.probabilities[1] for o in private.execute(reference)]
        means.append([sum(values[b::4]) / 1024 for b in range(4)])
    assert means[0] == pytest.approx([0.05, 0.15, 0.30, 0.50], abs=0.06)
    assert means[1][::-1] == pytest.approx([0.05, 0.15, 0.30, 0.50], abs=0.06)
    assert not bundle.observations and cat.selectivity_prior == 0.25


def test_accounting_and_single_use():
    class Price:
        version = "custom"

        @staticmethod
        def call_cost(tier, kind, tokens, wave_size):
            return tokens / wave_size

    bundle, _, costs = make_domain(4, prices=Price())
    a, b = bundle.actions[:2]
    c = next(x for x in bundle.actions if x.kind == "S2" and x.tier == a.tier)
    keys = (a.key, b.key, c.key)

    def answer(x):
        assert ep.log == [keys] and ep.spent > 0
        return {a.key: 0.7, b.key: None, c.key: (0, 1, 0, 0, 0, 0)}[x.key]

    ep = Endpoint(costs, answer, ratio=1.25)
    assert ep.surface is costs.surface and dict(ep.provenance())["surface_version"] == "custom"
    ep.claim()
    with pytest.raises(PermissionError):
        ep.claim()
    with pytest.raises(PermissionError):
        ep.execute((a, b, b))
    assert not ep.log and not ep.used
    result = ep.execute((a, b, c))
    assert [o.card_seconds for o in result] == [50 * 1.25, 100 * 1.25, 64 * 1.25]
    assert ep.spent == fsum(o.card_seconds for o in result)
    assert result[1].invalid and result[1].probabilities == ()
    with pytest.raises(PermissionError):
        ep.execute((bundle.actions[2], c))
    assert ep.log == [keys] and ep.used == set(keys)


def test_invalid_readouts_cost_money():
    domain, _, costs = make_domain()
    ep = Endpoint(costs, lambda a: float("nan"))
    obs = ep.execute(domain.actions[:2])
    assert len(obs) == 2 and all(o.invalid and o.card_seconds > 0 for o in obs)
    with pytest.raises(PermissionError):
        ep.claim()
    for bad in [0, -1, float("inf"), float("nan")]:
        with pytest.raises(ValueError):
            Endpoint(costs, response(0), ratio=bad)


def test_emitted_scores_against_each_conditional_histogram(monkeypatch):
    from round6.adapters import synthetic

    bundle, cat, _ = make_domain(1)
    model = Behavior(cat)
    seen = set()

    def percentile(channel):
        seen.add(channel)
        return (0 if y else 99) if "/Y/" in channel else draw

    monkeypatch.setattr(synthetic, "_percentile", percentile)
    for y in (0, 1):
        for a in bundle.actions:
            samples = []
            for draw in range(100):
                raw = response(7)(a)
                samples.append(model.posterior(a.tier, raw))
            assert sorted(samples * (1 if y else 3)) == pytest.approx(cat.signal[a.tier][y])
    assert len(seen) == 5  # one Y draw shared across tiers and four independent signal channels
