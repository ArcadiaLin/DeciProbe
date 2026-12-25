"""Independent terminal enumeration. The real smoke test reads only cal metadata."""

from dataclasses import asdict
from fractions import Fraction as Q
from itertools import pairwise, product
from math import inf, nan
from pathlib import Path
from random import Random

import numpy as np
import pytest

from round6.statistics.behavior import (
    Behavior,
    MissingEvidence,
    RateBand,
    Stability,
    compressed_rate,
    price_intervals,
    stable_prices,
)
from system.v2.catalog import Catalog, TransitionTable
from system.v2.contract import QueryContract, ReferenceProtocol
from system.v2.state import EvidenceStore
from system.v2.utility import G_first


def _row(yes, no):
    return {1: np.array(yes), 0: np.array(no)}


def _catalog(tie_rule="ge"):
    ref = asdict(ReferenceProtocol(tier="ref", threshold=0.625, tie_rule=tie_rule))
    cat = Catalog.cold_start(("small", "medium", "ref"), ref)
    cat.platt["small"] = (0.8, -0.2)
    cat.platt["medium"] = (1.5, 1.0)
    cat.signal = {
        "small": _row([0.25, 0.5, 0.5, 1.0], [0.0, 0.125, 0.5]),
        "medium": _row([0.25, 1.0], [0.0, 0.125]),
    }
    low = _row([0.0, 0.5, 0.5, 1.0], [0.0, 0.25, 0.25])
    high = _row([0.0, 0.125], [0.0, 0.75, 1.0])
    pooled = {y: np.sort(np.concatenate([low[y], high[y]])) for y in (0, 1)}
    cat.transitions["small", "medium"] = TransitionTable((0.0, 0.5, 1.0), [low, high], pooled)
    cat.version = cat.digest()
    return cat


def _enumerate(row, p, a, f, price, before, win_ties):
    """Enumerate Y and every valid score, charging the displaced slot at each terminal."""
    tp = fp = total = mass = accepted_positive = Q(0)
    for y, weight in [(0, 1 - p), (1, p)]:
        k = Q(weight) / len(row[y])
        for score in row[y]:
            margin = a * Q(score) - f * (1 - Q(score))
            after = int(margin > price or (win_ties and margin == price))
            mass += k * after
            accepted_positive += k * after * y
            tp += k * (after - before) * y
            fp += k * (after - before) * (1 - y)
            value_before = before * (a if y else -f) + (1 - before) * price
            value_after = after * (a if y else -f) + (1 - after) * price
            total += k * (value_after - value_before)
    return total, tp, fp, tp + fp, mass, accepted_positive / mass if mass else Q(0)


def test_exact_terminal_values_and_refinement():
    cat = _catalog()
    model = Behavior(cat)
    priors = (0.0, 0.125, 0.5, 0.75, 1.0)
    weights = ((2, 1), (2, 5), (6, 1), (1, 0), (1, 1))
    for p, (a, f), ties in product(priors, weights, (False, True)):
        for mu in (0, Q(1, 2), a):
            margin = a * Q(p) - f * (1 - Q(p))
            before = margin > mu or (ties and margin == mu)
            pair = cat.transitions["small", "medium"]
            cases = [
                (model.scan("small", p, a, f, mu, win_ties=ties), cat.signal["small"], False),
                (
                    model.upgrade("small", "medium", 0.25, p, a, f, mu, win_ties=ties),
                    pair.hi[0],
                    before,
                ),
                (
                    model.upgrade("small", "medium", 0.5, p, a, f, mu, win_ties=ties),
                    pair.hi[1],
                    before,
                ),
                (
                    model.upgrade("small", "ref", 0.8, p, a, f, mu, win_ties=ties),
                    {0: [0], 1: [1]},
                    before,
                ),
            ]
            for got, row, old in cases:
                expected = _enumerate(row, p, a, f, mu, old, ties)
                assert got.was_in == old
                assert (
                    got.gain,
                    got.delta_tp,
                    got.delta_fp,
                    got.delta_slots,
                    got.accept_mass,
                    got.admit_p,
                ) == pytest.approx(tuple(map(float, expected)), abs=1e-14, rel=1e-14)
                assert got.bayes_binary_gain + 1e-14 >= got.gain
            r = cases[0][0]
            assert r.bayes_binary_gain == pytest.approx(
                G_first(p, r.accept_y1, r.accept_y0, float(mu), a, f)
            )


def test_signed_flips_and_ties():
    model = Behavior(_catalog())
    bad = model.upgrade("small", "medium", 0.5, 0.75, 2, 1)
    good = model.upgrade("small", "medium", 0.125, 0.25, 2, 1)
    assert bad.delta_tp < 0 and bad.delta_fp < 0 and bad.gain < 0
    assert good.delta_tp > 0 and good.delta_fp == 0 and good.gain > 0
    assert model.upgrade("small", "ref", 0.75, 0.75, 2, 1, eligible=False).gain == 1.5
    assert model.upgrade("small", "ref", 0.75, 0.75, 2, 1).gain == 0.25
    tie = model.upgrade("small", "medium", 0.125, 0.5, 1, 1, was_in=False)
    assert not tie.was_in and tie.accept_y1 == 0.75
    # 1/3 has a negative binary64 margin under g(p)=2p-(1-p).
    cat = _catalog()
    cat.signal["small"] = _row([1 / 3], [0.0])
    assert Behavior(cat).scan("small", 0.5, 2, 1).accept_y1 == 0.0


def test_no_signal_inversion_for_an_executor_obeying_score_order():
    cat = _catalog()
    cat.signal["small"] = _row([0.0], [1.0])
    s = Behavior(cat).scan("small", 0.5, 2, 1)
    assert s.bayes_binary_gain == 1.0 and s.gain == -0.5


def test_excluding_self_prices_agree_with_single_item_quota_replacement():
    from round6.optimizer.quota import Boundary, collapse

    cat = _catalog()
    model = Behavior(cat)
    for k, rival, initial in product((1, 2, None), ("a", "z"), (None, 0.5, 0.75)):
        query = QueryContract(limit=k, reference=ReferenceProtocol(**cat.reference))
        store = EvidenceStore(["x", rival], cat.tiers, cat, query)
        store.index.update(rival, 0.5)
        if initial is not None:
            store.index.update("x", 3 * initial - 1)
        boundary = Boundary(store, query.K, ["x"])
        mu, win = boundary.threshold("x")
        assert mu == store.index.mu_minus("x")
        if initial is None:
            gain = model.scan("small", 0.25, 2, 1, mu, win_ties=win)
        else:
            gain = model.upgrade("small", "medium", 0.25, initial, 2, 1, mu, win_ties=win)
        assert gain.was_in == ("x" in store.index.returned())
        assert boundary.delta([collapse("x", gain, 2, 1, mu)]) == pytest.approx(gain.gain)


def test_paid_posterior_matches_original_store():
    for tie in ("ge", "gt"):
        cat = _catalog(tie)
        model = Behavior(cat)
        contract = QueryContract(reference=ReferenceProtocol(**cat.reference))
        for tier in cat.tiers:
            for raw in (0.0, 1e-7, 0.1, 0.625, 0.95, 1.0):
                store = EvidenceStore(["x"], cat.tiers, cat, contract)
                store.record_s0("x", tier, raw, "k", 1)
                assert model.posterior(tier, raw) == store.items["x"].p
                if tier == "ref":
                    continue
                for version, offset in enumerate(((0.0, 0.0), (-0.75, 1.5), (2.0, -3.0)), 1):
                    store.set_map("all", tier, *offset, version)
                    assert model.posterior(tier, raw, theta=offset) == store.items["x"].p


def test_destination_map_and_frozen_pair_bin_do_not_interchange():
    model = Behavior(_catalog())
    got = model.upgrade("small", "medium", 0.25, 0.75, 2, 1)
    assert got.was_in and got.source == "pair:0" and got.accept_y0 == 0.0
    mapped = model.upgrade("small", "medium", 0.25, 0.75, 2, 1, theta=(0.5, 2.0))
    assert mapped.source == "pair:0" and mapped.accept_y0 == 2 / 3
    assert mapped.accept_y1 == got.accept_y1 and mapped.gain < got.gain
    frozen = model.upgrade("small", "medium", 1.0, 0.25, 2, 1)
    assert not frozen.was_in and frozen.source == "pair:1"


def test_absence_pooling_and_immutable_projection():
    cat = _catalog()
    saved = Behavior(cat)
    cat.transitions["small", "medium"].hi[1].pop(1)
    got = Behavior(cat)
    with pytest.raises(MissingEvidence, match="y=1"):
        got.upgrade("small", "medium", 0.9, 0.2, 2, 1)
    assert saved.upgrade("small", "medium", 0.9, 0.2, 2, 1).n1 == 2
    assert got.upgrade("small", "medium", 0.9, 0, 2, 1).n1 == 0
    pooled = Behavior(cat, min_n=3, allow_pool=True).upgrade("small", "medium", 0.9, 0.2, 2, 1)
    assert pooled.source == "pair:1+pool_y1" and pooled.n1 == 6 and pooled.n0 == 3
    with pytest.raises(MissingEvidence):
        Behavior(cat, min_n=8, allow_pool=True).upgrade("small", "medium", 0, 0.2, 2, 1)
    cat.transitions.clear()
    with pytest.raises(MissingEvidence):
        Behavior(cat, allow_pool=True).upgrade("small", "medium", 0.1, 0.1, 2, 1)
    cat.signal.clear()
    with pytest.raises(MissingEvidence):
        Behavior(cat).scan("small", 0.5, 2, 1)
    assert Behavior(cat).scan("ref", 0.5, 2, 1).gain == 1.0
    cat.platt.pop("medium")
    with pytest.raises(MissingEvidence):
        Behavior(cat).posterior("medium", 0.5)


def test_reject_invalid_inputs():
    cat = _catalog()
    model = Behavior(cat)
    for bad in (-1, 1.1, nan, inf, True, None):
        with pytest.raises(ValueError):
            model.scan("small", bad, 2, 1)
        with pytest.raises(ValueError):
            model.posterior("small", bad)
    with pytest.raises(ValueError):
        model.scan("small", 0.3, 2, 1, theta=(-1, 0))
    with pytest.raises(ValueError):
        model.posterior("ref", 0.3, theta=(0, 0.1))
    with pytest.raises(ValueError):
        model.upgrade("medium", "small", 0.2, 0.3, 2, 1)
    with pytest.raises(ValueError):
        model.upgrade("small", "medium", 0.2, 0.3, 2, 1, eligible=False, was_in=True)
    with pytest.raises(ValueError):
        model.upgrade("small", "medium", 0.2, 0.3, 2, 1, mu=3)
    cat.reference["tie_rule"] = "unknown"
    with pytest.raises(ValueError):
        Behavior(cat)
    cat = _catalog()
    cat.transitions["small", "medium"].edges = (0, 0, 1)
    with pytest.raises(ValueError):
        Behavior(cat)
    cat = _catalog()
    cat.notes["split"] = "test"
    with pytest.raises(ValueError):
        Behavior(cat)


def _probes(knots):
    points = sorted({Q(0), *knots})
    return points + [points[-1] + 1] + [(x + y) / 2 for x, y in pairwise(points)]


def _contains(interval, lam):
    if interval is None:
        return False
    lo, hi = interval
    return lo <= lam and (hi is None or lam <= hi)


def test_price_intervals_against_all_pair_crossings():
    rng = Random(12373)
    for _ in range(240):
        plans = {str(i): (Q(rng.randrange(-3, 7), 3), rng.randrange(5)) for i in range(8)}
        intervals = price_intervals(plans)
        knots = {
            (g - h) / (c - d)
            for (g, c), (h, d) in product(plans.values(), repeat=2)
            if c != d and (g - h) / (c - d) >= 0
        }
        for lam in _probes(knots):
            scores = {name: gain - lam * cost for name, (gain, cost) in plans.items()}
            top = max(scores.values())
            expected = {name for name in scores if scores[name] == top}
            assert {k for k, r in intervals.items() if _contains(r, lam)} == expected
    plans = {"a": (1, 1), "b": (2, 2), "c": (0, 0), "d": (1, 1)}
    assert price_intervals(plans) == {"a": (1, 1), "d": (1, 1), "b": (0, 1), "c": (1, None)}
    assert price_intervals({}) == {}
    for invalid in [(0, -1), (nan, 1.0), (0.0, inf)]:
        with pytest.raises(ValueError):
            price_intervals({"bad": invalid})


def test_pairwise_possibility_is_not_joint_possibility():
    # All prices cancel. A and B yield increments 0 and 2p-1.
    rivals = {
        "A": RateBand(1, (0, 0), (0, 0)),
        "B": RateBand(1, (1, 1), (1, 1)),
    }
    weak = {"C": RateBand(1, (0.25, 0.25), (0.75, 0.75))}
    for name, rival in rivals.items():
        assert stable_prices(weak | {name: rival}, (0, 1), 1, 1)["C"].possible == (0, None)
    # C beats A iff p>=.75 and B iff p<=.25. Their witnesses cannot coincide.
    assert stable_prices(weak | rivals, (0, 1), 1, 1)["C"] == Stability(None, None)
    # This stronger C wins in the interior only, invalidating an endpoint-only search.
    strong = {"C": RateBand(1, (0.75, 0.75), (0.25, 0.25))}
    assert stable_prices(strong | rivals, (0, 1), 1, 1)["C"] == Stability(None, (0, None))
    assert stable_prices(strong | rivals, (0.25, 0.75), 1, 1)["C"].always == (0, None)


def _enumerate_prices(plans, p0, p1, a, f, mu, lam):
    """Check all joint corners. Sweep all prevalence crossings at a fixed price."""
    always, possible = set(plans), set()
    corners = [set(product(row.accept_y1, row.accept_y0)) for row in plans.values()]
    for vertex in product(*corners):
        lines = {}
        for (name, row), (h, q) in zip(plans.items(), vertex, strict=True):
            g_false = -(f + mu) * (q - row.was_in)
            g_true = (a - mu) * (h - row.was_in)
            lines[name] = g_true - g_false, g_false - lam * row.cost
        knots = {p0, p1}
        for (m, b), (n, c) in product(lines.values(), repeat=2):
            if m != n and p0 <= (c - b) / (m - n) <= p1:
                knots.add((c - b) / (m - n))
        for p in knots:
            scores = {name: m * p + b for name, (m, b) in lines.items()}
            top = max(scores.values())
            winners = {name for name in scores if scores[name] == top}
            always &= winners
            possible |= winners
    return always, possible


def test_stability_against_grid_of_corners_and_independent_prevalence_crossings():
    rng = Random(94019)

    def band():
        return tuple(sorted(Q(rng.randrange(5), 4) for _ in range(2)))

    for _ in range(24):
        a, f, mu = 2, rng.randrange(3), Q(rng.randrange(5), 2)
        p0, p1 = band()
        plans = {str(i): RateBand(rng.randrange(4), band(), band(), bool(i % 2)) for i in range(3)}
        regions = stable_prices(plans, (p0, p1), a, f, mu)
        knots = {
            x
            for region in regions.values()
            for interval in (region.possible, region.always)
            if interval is not None
            for x in interval
            if x is not None
        }
        for lam in _probes(knots | {Q(1, 3), Q(1)}):
            expected = _enumerate_prices(plans, p0, p1, a, f, mu, lam)
            got = (
                {name for name, region in regions.items() if _contains(region.always, lam)},
                {name for name, region in regions.items() if _contains(region.possible, lam)},
            )
            assert expected == got
    unknown = {"skip": RateBand(0, (0, 0), (0, 0)), "scan": RateBand(1)}
    regions = stable_prices(unknown, (0.25, 0.75), 2, 1)
    assert regions["scan"] == Stability(None, (0, Q(3, 2)))
    assert regions["skip"] == Stability((Q(3, 2), None), (0, None))
    for bad in [(1, 0), (-0.1, 0.1), (0, 2)]:
        with pytest.raises(ValueError):
            stable_prices(unknown, bad, 2, 1)


def test_compression_error_band_encloses_original_empirical_rate():
    from system.v2.catalog_build import compress
    from system.v2.utility import logit, sigmoid

    rng = Random(12375)
    assert compressed_rate([], 3, 2, 1, score_error=0) == (0, 1)
    with pytest.raises(ValueError):
        compressed_rate([0.1, 0.2, 0.3], 2, 2, 1, score_error=0.1)
    for cap, theta, ties in product((1, 2, 7, 13), (None, (0.5, 1.1)), (False, True)):
        for n in range(1, 43):
            raw = [rng.choice([rng.random(), 0.5, 0.5000004, 0.4999996]) for _ in range(n)]
            compact = [round(float(x), 6) for x in compress(raw, cap)]
            adjusted = [sigmoid(1.5 * logit(x) + 1.1) for x in raw] if theta else raw
            true_rate = Q(sum(x >= 0.5 if ties else x > 0.5 for x in adjusted), n)
            lo, hi = compressed_rate(
                compact, cap, 1, 1, score_error=1e-6, theta=theta, win_ties=ties
            )
            assert lo <= true_rate <= hi
            assert 0 <= lo <= hi <= 1


def test_optional_frozen_catalog_and_tariff():
    from system.hardware_cost import HardwareCostSurface

    root = Path("runs/main4/portable-a-v1/bundle/metadata")
    path = root / "catalog/biodex_reaction.json"
    if not path.exists() or not (root / "surface").exists():
        pytest.skip("the local Main4 cal metadata is unavailable")
    catalog = Catalog.load(path)
    assert catalog.version == "e26120ac835acf7a5d22c52358e887cdf15ea0a85502eb3b62e660bd2cc7da20"
    catalog.validate_sources(require_sources=True, task="biodex_reaction")
    model = Behavior(catalog)
    tariff = HardwareCostSurface.load(root / "surface")
    assert tariff.version == "2f2df19ab4402e744603d873e4ddf3d6fd8f14581954447a491c24601c42e2d9"
    for a, f, tier in [
        (2, 1, "tdec_2b"),
        (2, 5, "tdec_9b"),
        (6, 1, "tdec_0p8b"),
        (4, 1, "tdec_2b"),
    ]:
        points = {
            t: (
                model.scan(t, catalog.selectivity_prior, a, f).gain,
                tariff.call_cost(t, "S0", 2211, 32),
            )
            for t in model.tiers
        }
        assert max(points, key=lambda name: points[name][0] / points[name][1]) == tier
        intervals = price_intervals(points | {"stop": (0, 0)})
        if a == 2 and f == 1:
            assert set(intervals) == {"tdec_2b", "tdec_9b", "stop"}
            assert tuple(map(float, intervals["tdec_2b"])) == pytest.approx(
                (0.482150644, 1.422195961)
            )
        bands = {"stop": RateBand(0, (0, 0), (0, 0))}
        for name, (_, cost) in points.items():
            if name == catalog.ref_tier:
                bands[name] = RateBand(cost, (1, 1), (0, 0))
            else:
                rates = [
                    compressed_rate(catalog.signal[name][y], 1000, a, f, score_error=1e-6)
                    for y in (1, 0)
                ]
                bands[name] = RateBand(cost, *rates)
        regions = stable_prices(bands, (catalog.selectivity_prior,) * 2, a, f)
        if a == 2 and f == 1:
            assert tuple(map(float, regions["tdec_2b"].always)) == pytest.approx(
                (0.497171169, 1.116214048)
            )
            assert regions["tdec_0p8b"].always is None
            assert tuple(map(float, regions["tdec_0p8b"].possible)) == pytest.approx(
                (1.116214048, 1.436452798)
            )
            gain, cost = points["tdec_2b"]
            gain0, cost0 = points["tdec_0p8b"]
            assert gain * cost0 / (gain0 * cost) - 1 == pytest.approx(0.0115397334)
            narrow = {
                t: RateBand(
                    tariff.call_cost(t, "S0", 2211, 4), bands[t].accept_y1, bands[t].accept_y0
                )
                for t in model.tiers
            }
            narrow["stop"] = bands["stop"]
            w4 = stable_prices(narrow, (catalog.selectivity_prior,) * 2, a, f)
            assert tuple(map(float, w4["tdec_0p8b"].always)) == pytest.approx(
                (0.889257257, 1.571163087)
            )
        if a == 2 and f == 5:
            assert regions["tdec_9b"].always == regions["tdec_9b"].possible
        assert regions["tdec_4b"].possible is None
    for lo, hi in catalog.transitions:
        result = model.upgrade(lo, hi, 0.15, 0.2, 2, 1)
        assert result.source == "pair:3" and result.n1 > 0 and result.n0 > 0
