"""Contract unit tests for Main 3 vNext infrastructure and Stage A1 S0 scheduling."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest

from eval.loaders import load_external_natural_bundle
from experiments.main3.priors import feature_costs_for_task, load_config
from experiments.main3.run_a1 import build_a1_arm, fit_external_s0_priors
from system.catalog import Catalog
from system.contracts import Proposal, QueryContract
from system.hardware_cost import DEFAULT_SURFACE_DIR, HardwareCostSurface
from system.layer3.vnext import fit_boundary_escalation_profile
from system.layer3.voi import ActionFeasibility
from system.runner import audit_trace, export_trace, run, verify_trace


def test_hardware_cost_surface_monotonicity_and_physics():
    if not (DEFAULT_SURFACE_DIR / "manifest.json").exists():
        pytest.skip("hardware cost surface artifact not present")
    surf = HardwareCostSurface.load()
    for tier in ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"):
        assert surf.call_cost(tier, "S0", 0, wave_size=32) == 0.0
        assert surf.call_cost(tier, "S0", 32768, wave_size=32) == 0.0
        for w in (1, 8, 32, 64):
            prev = 0.0
            for tok in (64, 96, 160, 320, 640, 1280, 2560, 5120, 10240, 18432, 28672, 31000):
                c = surf.call_cost(tier, "S0", tok, wave_size=w)
                assert c >= prev - 1e-12, f"non-monotone cost on {tier} W={w} at L={tok}"
                prev = c
        # Short prompt W=32 amortizes fixed launch/HTTP overhead vs W=1
        assert surf.call_cost(tier, "S0", 160, wave_size=32) < surf.call_cost(
            tier, "S0", 160, wave_size=1
        )
        # Long prompt O(L^2) attention makes 20k s/Mtok strictly higher than 2k s/Mtok at W=32
        rate_2k = surf.call_cost(tier, "S1", 2000, wave_size=32) / 2000.0
        rate_20k = surf.call_cost(tier, "S1", 20000, wave_size=32) / 20000.0
        assert rate_20k > 1.35 * rate_2k


def test_bge_paid_group_causal_visibility_and_audit_rejection():
    snap = Path("runs/acquisition/external-natural-v1")
    if not snap.exists():
        pytest.skip("external-natural-v1 snapshot not present")

    # 1. Paid BGE groups (movie_negative) must be hidden until full materialization
    b_mov, _ = load_external_natural_bundle(
        "movie_negative",
        tiers=("tdec_0p8b",),
        feature_costs={"bge_m3_cos": 1.3115, "bm25": 0.0},
    )
    cat_mov = Catalog(b_mov.actions, rates=b_mov.rates, feature_costs=b_mov.feature_costs)
    assert len(cat_mov.groups) == 0
    raw_grp = next(a for a in b_mov.actions if a.kind == "S1" and len(a.members) > 1)
    assert not cat_mov.is_action_unlocked(raw_grp)

    # Attempting to bypass catalog.groups in a custom policy must be rejected by feasibility/reserve
    class _RogueGroupPolicy:
        def propose_wave(self, state, catalog, contract):
            return Proposal((raw_grp,), "rogue unpaid bge group")

    out_rogue = run(QueryContract(budget=10.0, wave_size=32), _RogueGroupPolicy(), b_mov)
    assert sum(len(w.dispatched) for w in out_rogue.traces) == 0

    # Unlocking full feature reveals all frozen groups deterministically
    cat_mov.mark_materialized("bge_m3_cos", 1.3115)
    assert cat_mov.is_action_unlocked(raw_grp)
    assert len(cat_mov.groups["tdec_0p8b", "S1", 4]) > 0
    assert len(cat_mov.groups["tdec_0p8b", "S1", 8]) > 0

    # Tampered trace that dispatches a paid-feature group without `feature:bge_m3_cos` must fail audit
    b_unpaid, _ = load_external_natural_bundle(
        "movie_negative",
        tiers=("tdec_0p8b",),
        feature_costs=(),
    )

    class _OneGroupPolicy:
        def propose_wave(self, state, catalog, contract):
            if state.wave == 0:
                g = catalog.groups["tdec_0p8b", "S1", 4][0]
                return Proposal((g,), "one group")
            return Proposal(reason="no positive gain")

    out_ok = run(QueryContract(budget=10.0, wave_size=32), _OneGroupPolicy(), b_unpaid)
    audit_trace(out_ok, b_unpaid)
    with pytest.raises(ValueError, match="before materializing paid feature"):
        audit_trace(asdict(out_ok), b_mov)

    # 2. Free lexical groups (enron_entity bm25) are unlocked at Wave 0
    b_en, _ = load_external_natural_bundle(
        "enron_entity",
        tiers=("tdec_0p8b",),
        feature_costs={"bge_m3_cos": 2.2745, "bm25": 0.0},
    )
    cat_en = Catalog(b_en.actions, rates=b_en.rates, feature_costs=b_en.feature_costs)
    assert len(cat_en.groups["tdec_0p8b", "S1", 4]) > 0


def test_prediction_vs_settlement_ledger_isolation():
    snap = Path("runs/acquisition/external-natural-v1")
    if not snap.exists():
        pytest.skip("external-natural-v1 snapshot not present")

    b_hw, _ = load_external_natural_bundle("enron_entity", tiers=("tdec_0p8b",), cost_mode="hardware_surface")
    rates = dict(b_hw.rates)
    linear_curves = {
        ("tdec_0p8b", kind): (lambda tok, r=rates["tdec_0p8b"]: 0.0 if tok <= 0 else tok * r / 1e6)
        for kind in ("S0", "S1", "S2", "S4")
    }
    from system.layer3.policies import StaticS0

    q = QueryContract(budget=2.0, wave_size=32)
    out = run(q, StaticS0("tdec_0p8b"), b_hw, curves=linear_curves)
    rep = audit_trace(out, b_hw, curves=linear_curves)
    assert rep.dispatched_calls > 0
    assert abs(rep.predicted_reserved_total - rep.actual_settled_total) > 1e-4


def test_boundary_escalation_never_crosses_admission_threshold():
    with pytest.raises(ValueError, match="expected external human-gold task in EXT8"):
        load_external_natural_bundle("semceb_Q068")
    with pytest.raises(ValueError, match="SemCEB or non-EXT8"):
        fit_external_s0_priors("semceb_Q068", load_config())

    # Synthetic sparse 2% positive records resembling BioDEX
    recs = [(0.005 * (i % 4), 0.004 * (i % 4), 0.0) for i in range(1000)]
    recs += [(0.12, 0.45, 1.0) for _ in range(12)] + [(0.14, 0.10, 0.0) for _ in range(12)]
    recs += [(0.42, 0.15, 0.0) for _ in range(10)] + [(0.48, 0.55, 1.0) for _ in range(10)]
    bins = fit_boundary_escalation_profile(recs, weights=(1.0, 1.0, 1.0), min_bin_samples=16)
    tau0 = 1.0 / 3.0
    for b in bins:
        assert not (b.low < tau0 - 1e-9 and b.high > tau0 + 1e-9), f"bin crossed tau0: {b}"
    q = QueryContract(weights=(1.0, 1.0, 1.0))
    near_below = next(b for b in bins if b.contains(0.13) and b.high <= tau0 + 1e-9)
    assert near_below.expected_delta(0.13, q, 0.0) > 0.0


def test_vnext_a1_probe_cap_direction_and_deterministic_replay(tmp_path):
    snap = Path("runs/acquisition/external-natural-v1")
    if not snap.exists():
        pytest.skip("external-natural-v1 snapshot not present")

    cfg = load_config()
    # 1. Tight-budget probe cap on enron_entity (0.15x -> 8 probes instead of 16, 0 sample BGE fee)
    fc_en = feature_costs_for_task(cfg, "enron_entity")
    b_en, _ = load_external_natural_bundle("enron_entity", feature_costs=fc_en)
    pri_en = fit_external_s0_priors("enron_entity", cfg)
    c08_en = sum(a.cost for a in b_en.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    q_tight = QueryContract(budget=0.15 * c08_en, limit=11, wave_size=32)

    pol_v, kw_v = build_a1_arm(
        "vnext_s0_only", "enron_entity", len(b_en.candidates), pri_en, cfg, limit=11, seed=20261211
    )
    out_en = run(q_tight, pol_v, b_en, **kw_v)
    audit_trace(out_en, b_en)
    trace_file = tmp_path / "vnext_enron.json"
    export_trace(out_en, trace_file)
    verify_trace(trace_file, pol_v, b_en, **kw_v)

    from experiments.main3.assembly import parse_partition_selection

    sel_en = parse_partition_selection(out_en)
    assert sel_en is not None
    assert sel_en["observed_count"] == 16
    assert sel_en["sample_feature_fee"] == 0.0

    # 2. Reversed predicate direction detection & tight-budget probe cap (< 64) on fever_refutes
    fc_fr = feature_costs_for_task(cfg, "fever_refutes")
    b_fr, _ = load_external_natural_bundle("fever_refutes", feature_costs=fc_fr)
    pri_fr = fit_external_s0_priors("fever_refutes", cfg)
    c08_fr = sum(a.cost for a in b_fr.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    pol_fr, kw_fr = build_a1_arm(
        "vnext_s0_only", "fever_refutes", len(b_fr.candidates), pri_fr, cfg, limit=None, seed=20261211
    )
    out_fr = run(QueryContract(budget=0.15 * c08_fr, wave_size=32), pol_fr, b_fr, **kw_fr)
    audit_trace(out_fr, b_fr)
    sel_fr = parse_partition_selection(out_fr)
    assert sel_fr is not None and 16 <= sel_fr["observed_count"] < 64
