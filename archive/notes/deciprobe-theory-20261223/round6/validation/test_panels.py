"""Hypothetical S0 panels only. Even the frozen-summary check uses invented IDs."""

import json
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations, product
from math import prod

import numpy as np
import pytest

from round6.adapters.portable import ROOT, SNAPSHOT, load_catalog
from round6.adapters.synthetic import TIERS, make_domain
from round6.contracts.query import Job, Requirements
from round6.operators.board import Board
from round6.statistics.panels import MissingEvidence, catalog_world
from system.contracts import Observation
from system.v2.catalog import TransitionTable
from system.v2.contract import Budgets, QueryContract
from system.v2.utility import XI, platt

LOW, MID, HIGH, REF = TIERS
LAWS = ("paired_star", "paired_chain", "independent", "comonotone")


def _both(*values):
    return {y: np.array(values) for y in (0, 1)}


def _point_mass(left, right):
    return TransitionTable((0.0, 0.5, 1.0), [_both(left), _both(right)], _both(left, right))


def _freeze(cat):
    cat.version = cat.digest()
    return cat


def _fixture(n=8):
    b, c, costs = make_domain(n, groups=False)
    c.signal = {LOW: _both(0.25, 0.75), MID: _both(0.1, 0.4, 0.9), HIGH: _both(0.1, 0.2, 0.7, 0.9)}
    c.transitions = {
        (LOW, MID): _point_mass(0.75, 0.25),
        (LOW, HIGH): _point_mass(0.2, 0.8),
        (MID, HIGH): _point_mass(0.2, 0.8),
    }
    return b, _freeze(c), costs


def _calibrated(b, c, world):
    answers = dict(world.answers)
    return {
        (a.members[0], a.tier): platt(answers[a.key], *c.platt[a.tier])
        for a in b.actions
        if a.tier != REF
    }


def test_explicit_factors_and_world_contract():
    b, c, costs = _fixture()
    board = Board(Job(Requirements(QueryContract(budgets=Budgets(exec=10)))), b, c, costs)
    worlds = [catalog_world(b, c, seed=7, coupling=k) for k in LAWS]
    assert len({w.name for w in worlds}) == 4
    assert len({w.reference for w in worlds}) == 1
    scores = []
    for w, mode in zip(worlds, LAWS, strict=True):
        y, raw = w.validate(board, b.actions)
        meta = json.loads(w.model_id)
        assert meta["catalog"] == c.version and meta["seed"] == 7 and meta["coupling"] == mode
        assert meta["stress"] == (mode in LAWS[2:])
        assert meta["iid_pi"] == c.selectivity_prior and meta["reference"] == c.reference
        assert set(y.values()) == {0, 1} and w.view == () and w.ratio == 1
        assert all(raw[a.key] == y[a.members[0]] for a in b.actions if a.tier == REF)
        scores.append(_calibrated(b, c, w))
    star, chain, independent, common = scores
    assert {round(star[cid, LOW], 2) for cid in y} == {0.25, 0.75}
    for cid in y:
        low = star[cid, LOW]
        assert all(row[cid, LOW] == low for row in scores)
        assert star[cid, MID] == chain[cid, MID] == pytest.approx(1 - low)
        assert star[cid, HIGH] == pytest.approx(0.2 if low < 0.5 else 0.8)
        assert chain[cid, HIGH] == pytest.approx(0.8 if low < 0.5 else 0.2)
        assert round(independent[cid, MID], 2) in {0.1, 0.4, 0.9}
        # Discrete common quantiles, including different support lengths.
        assert (common[cid, HIGH] < 0.5) == (low < 0.5)
        assert common[cid, MID] <= 0.41 if low < 0.5 else common[cid, MID] >= 0.39


def test_plan_independent_potential_responses():
    b, c, _ = _fixture()
    w = catalog_world(b, c, seed=21, coupling="paired_chain")
    rev = replace(b, candidates=b.candidates[::-1], actions=b.actions[::-1])
    assert catalog_world(rev, c, seed=21, coupling="paired_chain") == w
    small = replace(b, candidates=b.candidates[:1], actions=b.actions[:4])
    subset = catalog_world(small, c, seed=21, coupling="paired_chain")
    assert subset.answers == w.answers[:4] and subset.reference == w.reference[:1]
    assert subset.model_id != w.model_id
    changed = replace(b, actions=(replace(b.actions[0], fingerprint="changed"), *b.actions[1:]))
    assert catalog_world(changed, c, seed=21, coupling="paired_chain").model_id != w.model_id
    assert catalog_world(b, c, seed=22, coupling="paired_chain").name != w.name


def test_no_invented_transitions_or_hidden_sources():
    b, c, _ = _fixture(1)
    # All reachable bins are required even if this specific seed never visits one.
    c.transitions[LOW, MID].hi[1][1] = np.array([])
    with pytest.raises(MissingEvidence, match="bin=1 Y=1"):
        catalog_world(b, _freeze(c), seed=99, coupling="paired_star")
    c.selectivity_prior = 0
    w = catalog_world(b, _freeze(c), seed=99, coupling="paired_star")
    assert w.reference[0][1] == 0
    del c.transitions[MID, HIGH]
    with pytest.raises(MissingEvidence, match="missing paired table"):
        catalog_world(b, _freeze(c), seed=99, coupling="paired_chain")
    # No unused table is needed, and a stress assumption has to be explicit.
    catalog_world(b, c, seed=99, coupling="paired_star")
    catalog_world(b, c, seed=99, coupling="independent")
    del c.signal[HIGH]
    with pytest.raises(MissingEvidence, match="signal"):
        catalog_world(b, _freeze(c), seed=99, coupling="comonotone")
    c.selectivity_n = 100
    with pytest.raises(ValueError, match="changed after freeze"):
        catalog_world(b, c, seed=99, coupling="paired_star")


def test_no_paid_observations_or_group_generation():
    b, c, _ = _fixture(1)
    leak = replace(b.candidates[0], features=(("bge_m3_cos", 0.9),))
    for bad in (
        replace(b, observations=(Observation("x", (0.2, 0.8)),)),
        replace(b, candidates=(leak,)),
        replace(b, candidates=(replace(b.candidates[0], prior=0.9),)),
        replace(b, provenance=tuple((k, "test" if k == "split" else v) for k, v in b.provenance)),
        replace(b, feature_costs=(("bm25", 1.0),)),
        replace(b, calibration=(("S0", LOW, "any", 1.0, 0.0),)),
    ):
        with pytest.raises(PermissionError):
            catalog_world(bad, c, seed=12, coupling="paired_chain")
    with pytest.raises(ValueError, match="duplicate direct"):
        catalog_world(
            replace(b, actions=b.actions + b.actions[:1]), c, seed=1, coupling="paired_star"
        )
    with pytest.raises(MissingEvidence, match="incomplete"):
        catalog_world(replace(b, actions=b.actions[1:]), c, seed=1, coupling="paired_star")
    group, cg, _ = make_domain(n=4)
    with pytest.raises(MissingEvidence, match="S0 only"):
        catalog_world(group, cg, seed=1, coupling="paired_star")
    for seed, mode in ((True, "independent"), (3, "default"), (None, "paired_chain")):
        with pytest.raises(ValueError):
            catalog_world(b, c, seed=seed, coupling=mode)


def test_inverse_platt_precision_clipping_and_reference_support():
    b, c, _ = _fixture(1)
    c.selectivity_prior = 1.0
    c.reference.update(threshold=1.0, tie_rule="ge")
    c.platt.update({LOW: (-1.0, 0.1), MID: (0.0, 0.0), HIGH: (2.0, 0.0)})
    c.signal = {LOW: _both(0.3), MID: _both(0.5), HIGH: _both(1.0)}
    w = catalog_world(b, _freeze(c), seed=0, coupling="independent")
    raw = dict(w.answers)
    for a in b.actions:
        v = raw[a.key]
        if a.tier == REF:
            assert v == 1.0
        else:
            p = platt(v, *c.platt[a.tier])
            want = c.signal[a.tier][1][0]
            assert round(p, 6) == want and abs(p - want) < 5e-7
    assert raw[b.actions[0].key] > 0.5
    assert raw[b.actions[1].key] == 0.5
    assert raw[b.actions[2].key] == 1 - XI
    c.reference.update(tie_rule="gt")
    with pytest.raises(MissingEvidence, match="threshold"):
        catalog_world(b, _freeze(c), seed=0, coupling="independent")
    c.reference.update(threshold=0.5)
    c.platt[HIGH] = (1.0, 0.0)
    with pytest.raises(MissingEvidence, match="verified raw"):
        catalog_world(b, _freeze(c), seed=0, coupling="independent")
    c.platt[HIGH] = (-2.0, 0.0)
    c.signal[MID] = _both(0.500001)
    with pytest.raises(MissingEvidence, match="verified raw"):
        catalog_world(b, _freeze(c), seed=0, coupling="independent")


@pytest.mark.skipif(not (ROOT / "SHA256SUMS").exists(), reason="optional Main4 frozen summaries")
def test_one_frozen_calibration_summary_without_replay():
    b, _, _ = _fixture()
    c = load_catalog("biodex_reaction")
    pv = {
        "task": c.task,
        "split": "synthetic",
        "catalog": c.version,
        "snapshot": SNAPSHOT,
        "protocol": c.reference["protocol"],
        "models": json.dumps(c.notes["models"]),
    }
    b = replace(b, provenance=tuple(pv.items()))
    assert c.version == "e26120ac835acf7a5d22c52358e887cdf15ea0a85502eb3b62e660bd2cc7da20"
    cases = []
    for law in LAWS[:2]:
        w = catalog_world(b, c, seed=7, coupling=law)
        calibrated = _calibrated(b, c, w)
        cases.append(calibrated)
        for cid, y in w.reference:
            lo = calibrated[cid, LOW]
            assert round(lo, 6) in c.signal[LOW][y]
            parent4 = LOW if law == "paired_star" else MID
            for parent, tier in ((LOW, MID), (parent4, HIGH)):
                pair = c.transitions[parent, tier]
                bin_id = pair.bin(calibrated[cid, parent])
                assert round(calibrated[cid, tier], 6) in pair.hi[bin_id][y]
    assert cases[0] != cases[1]
    wrong = pv | {"models": json.dumps(c.notes["models"] | {HIGH: "unexpected"})}
    with pytest.raises(ValueError, match="model identity mismatch"):
        catalog_world(
            replace(b, provenance=tuple(wrong.items())), c, seed=7, coupling="paired_star"
        )


def test_three_way_counterexample_and_sharp_bounds():
    # Construct the full joint on Y and three scores, then independently
    # marginalize. Both conditional perturbations preserve every pair table.
    def law(t0, t1):
        mass = {}
        for y, xs in product((0, 1), product((0, 1), repeat=3)):
            base = prod(F(3 if x == y else 2, 5) for x in xs)
            mass[y, xs] = (base + (t0, t1)[y] * (-1) ** sum(xs)) / 2
        assert min(mass.values()) >= 0 and sum(mass.values()) == 1
        return mass

    def tables(mass):
        result = {}
        for (y, xs), p in mass.items():
            for i, j in combinations(range(3), 2):
                key = y, i, j, xs[i], xs[j]
                result[key] = result.get(key, F()) + p
        return result

    def gain(mass):
        return sum(p * (1 - 2 * y) for (y, xs), p in mass.items() if xs == (1, 1, 0))

    independent = law(0, 0)
    for i, bit in product(range(3), (0, 1)):
        p = sum(m for (y, xs), m in independent.items() if xs[i] == bit and y == 1)
        denom = sum(m for (_, xs), m in independent.items() if xs[i] == bit)
        assert p / denom == F(2 + bit, 5)
    for t0, t1, expected in [
        (F(1, 20), -F(1, 20), F(13, 500)),
        (-F(1, 20), F(1, 20), -F(37, 500)),
        (0, 0, -F(3, 125)),
        (-F(12, 125), F(12, 125), -F(3, 25)),
        (F(8, 125), -F(8, 125), F(1, 25)),
    ]:
        mass = law(t0, t1)
        assert tables(mass) == tables(independent) and gain(mass) == expected


def test_pairwise_identifiability_and_bounds_against_full_three_bit_tables():
    """Enumerate compatible count tables without parameterizing the parity term."""
    bits = tuple(product((0, 1), repeat=3))
    edges = tuple(
        (i, j)
        for i, x in enumerate(bits)
        for j, z in enumerate(bits)
        if i < j and sum(a != b for a, b in zip(x, z, strict=True)) == 1
    )
    sign = tuple((-1) ** sum(x) for x in bits)
    witnesses = [
        tuple(1 for _ in bits),
        (0, 2, 2, 3, 3, 1, 2, 1),
        (0, 0, 1, 2, 1, 0, 0, 1),
        (2, 1, 1, 1, 1, 2, 2, 2),
    ]
    for base in witnesses:
        pairs = {(i, j): base[i] + base[j] for i, j in edges}
        # Enumerate all integral possibilities for the first cell. Recover
        # the other seven from their adjacent two-dimensional marginals.
        feasible = []
        for first in range(sum(base) + 1):
            xs = [first]
            for j in range(1, 8):
                i = next(i for i in range(j) if (i, j) in pairs)
                xs.append(pairs[i, j] - xs[i])
            if min(xs) >= 0 and all(xs[i] + xs[j] == pairs[i, j] for i, j in edges):
                feasible.append(xs)
        lo = -min(n for s, n in zip(sign, base, strict=True) if s > 0)
        hi = min(n for s, n in zip(sign, base, strict=True) if s < 0)
        assert len(feasible) == hi - lo + 1
        # All 256 terminal acceptance events, including plans that use all
        # three signals yet have an identifiable value given pairwise tables.
        for d in product((0, 1), repeat=8):
            v = sum(x * a for x, a in zip(base, d, strict=True))
            c = sum(s * a for s, a in zip(sign, d, strict=True))
            values = {sum(x * a for x, a in zip(row, d, strict=True)) for row in feasible}
            assert (min(values), max(values)) == (v + min(lo * c, hi * c), v + max(lo * c, hi * c))
            assert (len(values) == 1) == (c == 0 or lo == hi)
