"""Differential tests on synthetic, fully paid traces. No local dataset needed."""

from dataclasses import replace
from functools import lru_cache
from itertools import groupby

import numpy as np
import pytest

from experiments.main4 import adaptive_pointwise, grid
from experiments.v3_slice3_host import PrefixPolicy, StopAtFill
from system.contracts import ActionSpec, Candidate, Observation, ReplayBundle
from system.layer2.backends.wave_replay import WaveSurfaceReplayBackend
from system.v2.api import make_policy
from system.v2.config import Mechanisms, Params
from system.v2.controller import Engine
from system.v2.costs import CostModel
from system.v2.layer1 import seeded_permutation
from system.v2.policies import fit_band
from system.v3.contract import Contract, UnsupportedContract
from system.v3.unified.domain import Mapping, Menu, admission, compile_query, ns
from system.v3.unified.pointwise import (
    Settings,
    reserve_pointwise,
    run_pointwise,
    settings_from_catalog,
    specs,
)
from system.v3.waves import Prices
from tests.v2.v2_synth import LO, MID, REF, akey, contract, make_catalog

NAMES = (LO, "tdec_2b", MID, REF)
SEED = 20261211
NS = 10**9


@lru_cache
def catalog():
    cat = make_catalog(pi=0.075)
    snap = "f" * 64
    return replace(
        cat,
        tiers=NAMES,
        signal=cat.signal | {NAMES[1]: cat.signal[MID]},
        platt={t: (1.0, 0.0) for t in NAMES},
        sources=(snap[:12] + ":synth:cal",),
        notes={"snapshot_version": snap, "split": "cal"},
        version="synthetic",
    )


class MockSession:
    """Public policy interface. Raw evidence is delivered at settlement only."""

    def __init__(self, problem, menu, data):
        self.problem, self.menu, self.seed = problem, menu, SEED
        self.mapping = Mapping(3, {i: (1.0, 0.0) for i in range(3)})
        self.available = ns(problem.cap)
        self.scores = np.zeros(menu.n)
        self.tiers = np.full(menu.n, -1)
        self.raw = np.full(menu.n, np.nan)
        self.trace = []
        self.__data = data

    def admitted(self):
        return admission(self.problem, self.menu, self.tiers, self.scores)

    def dispatch(self, tier, ids, purpose="scan"):
        assert tier in self.menu.tiers and 1 <= len(ids) <= 64
        assert len(set(ids)) == len(ids) and ids.dtype.kind in "iu"
        if purpose == "upgrade":
            assert ((self.tiers[ids] >= 0) & (self.tiers[ids] < tier)).all()
        else:
            assert purpose == "scan" and (self.tiers[ids] < 0).all()
        cost = sum(map(int, self.menu.costs[tier][ids, len(ids) - 1]))
        assert cost <= self.available
        self.available -= cost
        self.trace.append((tier, tuple(self.menu.keys[i] for i in ids), purpose, cost))
        raw = self.__data[tier, ids]
        self.tiers[ids] = tier
        self.raw[ids] = raw
        self.scores[ids] = self.mapping.apply(tier, raw)
        return raw


def example(n=143, cap=8_000, k=None, fp=1, coverage="best_effort", evidence="any_direct"):
    rng = np.random.default_rng(375)
    # Deliberately disagree with the lexical candidate-id order.
    keys = tuple(f"row-{i}" for i in rng.permutation(n))
    rank = {c: i for i, c in enumerate(seeded_permutation(keys, SEED))}
    ranks = {SEED: np.asarray([rank[c] for c in keys])}
    lexical = rng.integers(0, 5, size=n).astype(float)
    raw = rng.choice([0.07, 0.16, 0.26, 0.37, 0.5, 0.59, 0.72, 0.84, 0.99], size=(4, n))
    width = np.arange(1, 65)
    costs = {t: (1 + t) * (18 + rng.integers(0, 17, (n, 1)) + 260 // width) * NS for t in range(4)}
    menu = Menu(keys, lexical, ranks, NAMES, costs)
    p = compile_query(Contract(contract(exec=cap, limit=k, l_fp=fp), coverage, evidence))
    return p, menu, raw


def native(p, menu, raw, spec, settings):
    """Run the registered V2 policy, retaining mixed-wave queue boundaries."""

    class Surface:
        version = "synthetic"

        @staticmethod
        def call_cost(tier, kind, tokens, wave_size=32):
            assert kind == "S0"
            return int(menu.costs[NAMES.index(tier)][tokens - 1, wave_size - 1]) / NS

    candidates, actions, obs = [], [], []
    for i, c in enumerate(menu.keys):
        candidates.append(Candidate(c, None, (("bm25", menu.lexical[i]),)))
        for t in menu.tiers:
            key = akey(NAMES[t], "S0", 0, c)
            actions.append(ActionSpec(key, "S0", NAMES[t], (c,), i + 1, 1.0, fingerprint=key))
            obs.append(Observation(key, (1 - raw[t, i], raw[t, i])))
    bundle = ReplayBundle(tuple(candidates), tuple(actions), tuple(obs))
    source = grid.SPECS[spec.name.split("/")[1]]["strategy"]
    args = dict(source["args"])
    if spec.cascade:
        args["band"] = settings.bands[spec.tiers[0]]
    if not spec.adaptive:
        args["w"] = 64
    policy, mech, params = make_policy(
        source["name"], args, catalog(), p.query, Mechanisms(), Params(seed=SEED)
    )
    if spec.adaptive:
        policy = adaptive_pointwise.AdaptivePointwise(policy)
        params = replace(params, batch=replace(params.batch, adaptive=True))
    if spec.family == "B_opt_batch":
        policy = PrefixPolicy(policy, Prices(Surface.call_cost))
    if spec.family.startswith("Fill") or spec.family == "B_opt_batch":
        policy = StopAtFill(policy)
    result = Engine(
        p.query,
        catalog(),
        replace(bundle, observations=()),
        WaveSurfaceReplayBackend(bundle, Surface()),
        policy=policy,
        mechanisms=mech,
        params=params,
        cost_model=CostModel(surface=Surface()),
    ).run()
    assert not result.unfulfilled and not result.overruns
    trace = []
    mixed = False
    for wave in result.waves:
        pairs = list(zip(wave.get("requests", ()), wave.get("results", ()), strict=True))
        mixed |= len({r["tier"] for r, _ in pairs}) > 1
        for (tier, purpose), rows in groupby(
            pairs, key=lambda row: (row[0]["tier"], row[0]["purpose"])
        ):
            rows = list(rows)
            trace.append(
                (
                    NAMES.index(tier),
                    tuple(x["members"][0] for x, _ in rows),
                    purpose,
                    sum(round(x["charge"] * NS) for _, x in rows),
                )
            )
    return result, trace, mixed


@pytest.mark.parametrize(
    "k,cap,fp", [(None, 80_000, 1), (None, 2_897, 5), (7, 40_000, 1), (23, 3_921, 5)]
)
def test_registered_native_queues_match_every_paid_sub_batch(k, cap, fp):
    p, menu, raw = example(k=k, cap=cap, fp=fp)
    settings = Settings(0.075, {0: (0.21, 0.73), 1: (0.33, 0.76)})
    mixed = False
    for spec in specs(p, menu):
        m = MockSession(p, menu, raw)
        reason = run_pointwise(m, spec, settings)
        result, trace, any_mixed = native(p, menu, raw, spec, settings)
        mixed |= any_mixed
        assert m.trace == trace, spec.name
        assert reason == result.stop_reason, spec.name
        assert ns(p.cap) - m.available == round(result.exec_cost * NS)
        assert tuple(menu.keys[i] for i in m.admitted()) == result.returned
    if cap >= 40_000:
        assert mixed


def test_nonmonotone_bills_match_native_tail_repricing():
    rng = np.random.default_rng(854)
    p, menu, raw = example(n=77, cap=5_620, k=13, fp=5)
    menu = replace(
        menu,
        costs={t: (1 + t) * rng.integers(1, 200, size=(menu.n, 64)) * NS for t in menu.tiers},
    )
    settings = Settings(0.075, {0: (0.21, 0.73), 1: (0.33, 0.76)})
    for spec in specs(p, menu):
        if not spec.interleave:
            continue
        m = MockSession(p, menu, raw)
        reason = run_pointwise(m, spec, settings)
        result, trace, _ = native(p, menu, raw, spec, settings)
        assert m.trace == trace, spec.name
        assert reason == result.stop_reason, spec.name
        assert tuple(menu.keys[i] for i in m.admitted()) == result.returned


def test_pools_and_registered_tie_order():
    p, menu, _ = example()
    for tiers, n in (((0, 1, 2, 3), 13), ((0, 3), 8), ((1, 3), 5), ((0, 2), 4), ((0, 1, 3), 11)):
        programs = specs(p, menu.restrict(tiers))
        assert all(set(s.tiers) <= set(tiers) for s in programs)
        assert len({s.name for s in programs}) == len(programs)
        for family in ("B", "B64"):
            members = [s.name.split("/")[1] for s in programs if s.family == family]
            assert len(members) == n
            if n == 13:
                assert tuple(members) == adaptive_pointwise.POOL
        assert not any(s.interleave and s.family == "B_opt_batch" for s in programs)
    assert len(specs(p, menu)) == 37
    assert len(specs(example(k=10)[0], menu)) == 47


def test_settings_fit_only_authorized_bands_and_fail_closed_without_catalog():
    p, menu, raw = example(fp=5)
    masked = menu.restrict((0, 3))
    cat = replace(catalog(), signal={LO: catalog().signal[LO]})
    settings = settings_from_catalog(p, masked, cat)
    assert settings.bands == {0: fit_band(cat, LO, target=0.95, A=2, F=5)}
    assert settings.prior == cat.selectivity_prior
    assert not settings_from_catalog(p, menu.restrict((0, 2)), cat).bands
    with pytest.raises(ValueError, match="cal provenance"):
        settings_from_catalog(p, menu, replace(cat, notes={"split": "test"}))
    with pytest.raises(ValueError, match="signal"):
        settings_from_catalog(p, menu, cat)
    products = {s.name: s for s in specs(p, menu)}
    for name in ("B/fixed_9b", "B64/band_cascade_0p8b_9b_t95"):
        m = MockSession(p, menu, raw)
        with pytest.raises(ValueError):
            run_pointwise(m, products[name], Settings())
        assert not m.trace
    m = MockSession(p, masked, raw)
    with pytest.raises(ValueError):
        run_pointwise(m, products["B64/fixed_4b"], Settings())
    assert not m.trace
    run_pointwise(m, products["B64/fixed_0p8b"], Settings())
    assert m.trace
    with pytest.raises(ValueError, match="fresh"):
        run_pointwise(m, products["B64/fixed_0p8b"], Settings())


def test_full_scan_reserves_every_feedback_path_before_reading_and_cold_dp_cut():
    p, menu, raw = example(n=71, coverage="direct_full")
    settings = Settings(0.075, {0: (0.1, 0.9), 1: (0.0, 1.0)})
    for spec in specs(p, menu):
        hold = reserve_pointwise(menu, SEED, spec)
        denied = MockSession(replace(p, cap=(hold - 1) / NS), menu, raw)
        assert run_pointwise(denied, spec, settings) == "insufficient_full_reserve"
        assert not denied.trace
        for outcomes in (raw, np.full_like(raw, 0.01), np.full_like(raw, 0.7)):
            m = MockSession(replace(p, cap=hold / NS), menu, outcomes)
            run_pointwise(m, spec, settings)
            assert m.available >= 0 and (m.tiers >= 0).all(), spec
    ref = example(coverage="reference_full")[0]
    assert all(s.tiers == (3,) for s in specs(ref, menu))
    assert not specs(ref, menu.restrict((0, 2)))
    with pytest.raises(UnsupportedContract):
        specs(example(coverage="direct_full", k=1)[0], menu)


def test_dp_fixed_prefix_is_longest_even_if_a_shorter_prefix_is_unaffordable():
    p, menu, raw = example(n=5, cap=5)
    prices = np.full((5, 64), 12 * NS, dtype=np.int64)
    prices[:, 3] = NS
    menu = replace(menu, costs={0: prices})
    m = MockSession(p, menu, raw)
    spec = next(s for s in specs(p, menu) if s.name == "B_opt_batch/lexical_0p8b")
    assert run_pointwise(m, spec, Settings()) == "prefix_cap"
    expected = tuple(menu.keys[i] for i in menu.order(SEED, "lexical")[:4])
    assert m.trace == [(0, expected, "scan", 4 * NS)]


def test_reference_qualification_and_stop_at_fill_cannot_use_a_future_high_score():
    p, menu, raw = example(n=68, k=1, cap=80_000, evidence="reference_only")
    raw[:] = 0.5
    settings = Settings(bands={0: (0.5, 0.6)})
    pool = {s.name: s for s in specs(p, menu)}
    name = "FillB64/interleaved_0p8b_9b_t95"
    assert "B64/fixed_0p8b" not in pool
    m = MockSession(p, menu, raw)
    assert run_pointwise(m, pool[name], settings) == "quota_filled"
    assert [t for t, *_ in m.trace] == [0, 3]
    assert m.tiers[m.admitted()[0]] == 3
    changed = raw.copy()
    changed[3] = 0.01
    other = MockSession(p, menu, changed)
    assert run_pointwise(other, pool[name], settings) == "domain_exhausted"
    assert other.trace[:2] == m.trace and len(other.admitted()) == 0


def test_mixed_width_is_committed_before_first_sub_batch_can_fill_quota():
    p, menu, raw = example(n=93, k=1, cap=80_000, evidence="reference_only")
    raw[0] = 0.9
    low = menu.order(SEED, "random")
    raw[0, low[:3]] = 0.5
    raw[3] = 0.9
    settings = Settings(bands={0: (0.5, 0.6)})
    spec = next(s for s in specs(p, menu) if s.name == "FillB64/interleaved_0p8b_9b_t95")
    m = MockSession(p, menu, raw)
    assert run_pointwise(m, spec, settings) == "quota_filled"
    assert [(t, len(rows)) for t, rows, *_ in m.trace] == [(0, 64), (3, 3), (0, 29)]
    assert m.trace[1][1] == tuple(sorted(menu.keys[i] for i in low[:3]))


def test_zero_limit_and_unavailable_budget_do_not_buy_any_observation():
    for k, cap in ((0, 5000), (None, 0)):
        p, menu, raw = example(n=80, k=k, cap=cap)
        for spec in specs(p, menu):
            settings = Settings(0.075, {0: (0.1, 0.9), 1: (0.0, 1.0)})
            m = MockSession(p, menu, raw)
            reason = run_pointwise(m, spec, settings)
            assert not m.trace
            assert reason == (
                "limit_zero"
                if k == 0
                else "prefix_cap"
                if spec.family == "B_opt_batch"
                else "no_affordable_action"
            )


def test_dp_two_stage_replaces_low_admissions_and_never_materializes_an_unpaid_band():
    p, menu, raw = example(n=69, k=2, cap=10_000_000)
    spec = next(s for s in specs(p, menu) if s.name == "B_opt_batch/band_cascade_0p8b_9b_t95")
    settings = Settings(bands={0: (0.16, 0.9)})
    raw[0] = 0.26
    raw[0, 0] = 0.37  # First review revokes this admission.
    raw[3] = 0.05
    raw[3, 1] = 0.95
    low_bill = reserve_pointwise(menu, SEED, spec)
    m = MockSession(replace(p, cap=(low_bill - 1) / NS), menu, raw)
    assert run_pointwise(m, spec, settings) == "prefix_cap"
    assert m.trace and {t for t, *_ in m.trace} == {0}
    m = MockSession(p, menu, raw)
    assert run_pointwise(m, spec, settings) == "domain_exhausted"
    assert m.admitted().tolist() == [1]
    assert (m.tiers == 3).all()
    # Change only this row's place in the band. A later revocation cannot
    # affect first fill if that review was not yet purchased.
    raw[0, 0] = 0.5
    m = MockSession(p, menu, raw)
    assert run_pointwise(m, spec, settings) == "quota_filled"
    assert m.admitted().tolist() == [1, 0]
    assert m.tiers[0] == 0
