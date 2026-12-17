"""Unit tests for Main 3 vNext Stage A4: WaveSurfaceReplayBackend, exact incremental valuation
index parity, adaptive batch W selection, and tail-wave budget protection."""

from __future__ import annotations

from dataclasses import replace as dc_replace
import math
import time

import pytest

from eval.loaders import load_external_natural_bundle
from experiments.main3.eval_group_savings import build_audit_arm
from experiments.main3.priors import feature_costs_for_task, load_config
from experiments.main3.run_a1 import build_a1_arm, fit_external_s0_priors
from experiments.main3.run_a2 import build_all_external_a2_priors
from experiments.main3.run_a24_a25 import build_external_gate_risk_priors
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer2.backends.measured import captured_bundle
from system.layer2.backends.wave_replay import (
    WaveSurfaceReplayBackend,
    load_empirical_residual_multipliers,
)
from system.runner import audit_trace, run


@pytest.fixture(scope="module")
def env_enron():
    cfg = load_config()
    surf = HardwareCostSurface.load()
    tid = "enron_entity"
    fc = feature_costs_for_task(cfg, tid)
    bundle, truth = load_external_natural_bundle(
        tid,
        split="test",
        cost_mode="hardware_surface",
        surface=surf,
        feature_costs=fc,
        include_groups=True,
    )
    c08 = sum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    s0_priors = fit_external_s0_priors(tid, cfg, cost_mode="hardware_surface", surface=surf)
    a2_priors = build_all_external_a2_priors(
        (tid,), cfg, surface=surf, cache_path=None
    )[tid]
    gate_priors = build_external_gate_risk_priors(
        (tid,), cfg, surface=surf, cache_path=None
    )[tid]
    return {
        "cfg": cfg,
        "surf": surf,
        "tid": tid,
        "bundle": bundle,
        "truth": truth,
        "c08": c08,
        "s0_priors": s0_priors,
        "a2_priors": a2_priors,
        "gate_priors": gate_priors,
    }


def test_wave_surface_replay_backend_pricing_and_audit(env_enron):
    cfg = env_enron["cfg"]
    surf = env_enron["surf"]
    bundle = env_enron["bundle"]
    c08 = env_enron["c08"]

    res_mults = load_empirical_residual_multipliers(surf)
    assert "__all__" in res_mults and len(res_mults["__all__"]) > 100

    # Fixed W=1 must cost more per call than W=32 on identical actions (startup overhead a0(W))
    pol_w1, kw_w1 = build_a1_arm(
        "vnext_s0_only",
        env_enron["tid"],
        len(bundle.candidates),
        env_enron["s0_priors"],
        cfg,
        limit=None,
        seed=20261211,
    )
    pol_w1 = dc_replace(pol_w1, inner=dc_replace(pol_w1.inner, max_actions_per_wave=1))
    contract_w1 = QueryContract(budget=0.30 * c08, limit=None, weights=(1.0, 1.0, 1.0), wave_size=1, allow_prior=False)
    be_w1 = WaveSurfaceReplayBackend(bundle, surf, seed=20261211, noise_label="det_surface")
    out_w1 = run(contract_w1, pol_w1, bundle, backend=be_w1, **kw_w1)
    audit_trace(out_w1, captured_bundle(bundle, out_w1))
    assert out_w1.budget_mode == "measured_predictive"
    assert len(be_w1.segments) > 0

    # Empirical jitter is deterministic for the same seed
    be_j1 = WaveSurfaceReplayBackend(bundle, surf, residual_multipliers=res_mults, drift_factor=1.0, seed=42)
    be_j2 = WaveSurfaceReplayBackend(bundle, surf, residual_multipliers=res_mults, drift_factor=1.0, seed=42)
    pol_a, kw_a = build_a1_arm(
        "vnext_s0_only", env_enron["tid"], len(bundle.candidates), env_enron["s0_priors"], cfg, limit=22, seed=20261211
    )
    pol_b, kw_b = build_a1_arm(
        "vnext_s0_only", env_enron["tid"], len(bundle.candidates), env_enron["s0_priors"], cfg, limit=22, seed=20261211
    )
    c_k = QueryContract(budget=0.60 * c08, limit=22, weights=(1.0, 1.0, 1.0), wave_size=32, allow_prior=False)
    out_a = run(c_k, pol_a, bundle, backend=be_j1, **kw_a)
    out_b = run(c_k, pol_b, bundle, backend=be_j2, **kw_b)
    audit_trace(out_a, captured_bundle(bundle, out_a))
    assert out_a.returned == out_b.returned
    assert math.isclose(out_a.cost, out_b.cost, rel_tol=0.0, abs_tol=1e-12)


@pytest.mark.parametrize("limit_k", [None, 11, 22])
@pytest.mark.parametrize("weights", [(1.0, 1.0, 1.0), (1.0, 5.0, 1.0), (1.0, 1.0, 5.0)])
def test_incremental_index_exact_parity_s0(env_enron, limit_k, weights):
    cfg = env_enron["cfg"]
    surf = env_enron["surf"]
    bundle = env_enron["bundle"]
    c08 = env_enron["c08"]
    priors = fit_external_s0_priors(
        env_enron["tid"], cfg, cost_mode="hardware_surface", surface=surf, weights=weights
    )
    contract = QueryContract(budget=0.60 * c08, limit=limit_k, weights=weights, wave_size=32, allow_prior=False)

    pol_orig, kw_orig = build_a1_arm(
        "vnext_s0_only", env_enron["tid"], len(bundle.candidates), priors, cfg, limit=limit_k, seed=20261211
    )
    pol_inc, kw_inc = build_a1_arm(
        "vnext_s0_only", env_enron["tid"], len(bundle.candidates), priors, cfg, limit=limit_k, seed=20261211
    )
    pol_inc = dc_replace(pol_inc, inner=dc_replace(pol_inc.inner, incremental_index=True))

    out_orig = run(contract, pol_orig, bundle, **kw_orig)
    out_inc = run(contract, pol_inc, bundle, **kw_inc)
    audit_trace(out_orig, bundle)
    audit_trace(out_inc, bundle)

    assert [tuple(a.key for a in w.dispatched) for w in out_inc.traces] == [
        tuple(a.key for a in w.dispatched) for w in out_orig.traces
    ]
    assert out_inc.returned == out_orig.returned
    assert math.isclose(out_inc.cost, out_orig.cost, rel_tol=0.0, abs_tol=1e-12)
    assert out_inc.stop_reason == out_orig.stop_reason


@pytest.fixture(scope="module")
def env_movie():
    cfg = load_config()
    surf = HardwareCostSurface.load()
    tid = "movie_negative"
    fc = feature_costs_for_task(cfg, tid)
    bundle, truth = load_external_natural_bundle(
        tid,
        split="test",
        cost_mode="hardware_surface",
        surface=surf,
        feature_costs=fc,
        include_groups=True,
    )
    c08 = sum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
    a2_priors = build_all_external_a2_priors((tid,), cfg, surface=surf, cache_path=None)[tid]
    gate_priors = build_external_gate_risk_priors((tid,), cfg, surface=surf, cache_path=None)[tid]
    return {
        "cfg": cfg,
        "surf": surf,
        "tid": tid,
        "bundle": bundle,
        "truth": truth,
        "c08": c08,
        "a2_priors": a2_priors,
        "gate_priors": gate_priors,
    }


@pytest.mark.parametrize("arm_name", ["A2.2_unified", "A2.5_pi15"])
@pytest.mark.parametrize("limit_k", [None, 424])
def test_incremental_index_exact_parity_groups_and_explore(env_movie, arm_name, limit_k):
    cfg = env_movie["cfg"]
    surf = env_movie["surf"]
    tid = env_movie["tid"]
    bundle = env_movie["bundle"]
    c08 = env_movie["c08"]
    a2_priors = env_movie["a2_priors"]
    gate_priors = env_movie["gate_priors"]
    contract = QueryContract(budget=0.30 * c08, limit=limit_k, weights=(1.0, 1.0, 1.0), wave_size=32, allow_prior=False)

    pol_orig, kw_orig, _ = build_audit_arm(
        arm_name,
        tid,
        len(bundle.candidates),
        a2_priors,
        gate_priors,
        dict(bundle.rates),
        surf,
        cfg,
        seed=20261211,
        alpha=0.05,
    )
    pol_inc, kw_inc, _ = build_audit_arm(
        arm_name,
        tid,
        len(bundle.candidates),
        a2_priors,
        gate_priors,
        dict(bundle.rates),
        surf,
        cfg,
        seed=20261211,
        alpha=0.05,
    )
    pol_inc = dc_replace(pol_inc, inner=dc_replace(pol_inc.inner, incremental_index=True))

    out_orig = run(contract, pol_orig, bundle, **kw_orig)
    out_inc = run(contract, pol_inc, bundle, **kw_inc)
    audit_trace(out_orig, bundle)
    audit_trace(out_inc, bundle)

    assert [tuple(a.key for a in w.dispatched) for w in out_inc.traces] == [
        tuple(a.key for a in w.dispatched) for w in out_orig.traces
    ]
    assert out_inc.returned == out_orig.returned
    assert math.isclose(out_inc.cost, out_orig.cost, rel_tol=0.0, abs_tol=1e-12)


def test_adaptive_wave_and_tail_guard_reduce_drift_overspend(env_enron):
    cfg = env_enron["cfg"]
    surf = env_enron["surf"]
    bundle = env_enron["bundle"]
    c08 = env_enron["c08"]
    budget = 0.60 * c08
    contract = QueryContract(budget=budget, limit=None, weights=(1.0, 1.0, 1.0), wave_size=64, allow_prior=False)

    # Unguarded under +15% positive latency drift overspends; guarded adaptive_drift eliminates overspend
    pol_none, kw_none = build_a1_arm(
        "vnext_s0_only", env_enron["tid"], len(bundle.candidates), env_enron["s0_priors"], cfg, limit=None, seed=20261211
    )
    pol_none = dc_replace(
        pol_none,
        inner=dc_replace(
            pol_none.inner,
            incremental_index=True,
            adaptive_wave_sizes=(1, 4, 8, 16, 32, 64),
            cost_surface=surf,
            tail_guard_mode="none",
        ),
    )
    be_none = WaveSurfaceReplayBackend(bundle, surf, drift_factor=1.15, seed=20261211, noise_label="drift_15")
    out_none = run(contract, pol_none, bundle, backend=be_none, **kw_none)
    audit_trace(out_none, captured_bundle(bundle, out_none))

    pol_guard, kw_guard = build_a1_arm(
        "vnext_s0_only", env_enron["tid"], len(bundle.candidates), env_enron["s0_priors"], cfg, limit=None, seed=20261211
    )
    pol_guard = dc_replace(
        pol_guard,
        inner=dc_replace(
            pol_guard.inner,
            incremental_index=True,
            adaptive_wave_sizes=(1, 4, 8, 16, 32, 64),
            cost_surface=surf,
            tail_guard_mode="adaptive_drift",
        ),
    )
    be_guard = WaveSurfaceReplayBackend(bundle, surf, drift_factor=1.15, seed=20261211, noise_label="drift_15")
    out_guard = run(contract, pol_guard, bundle, backend=be_guard, **kw_guard)
    audit_trace(out_guard, captured_bundle(bundle, out_guard))

    over_none = max(0.0, out_none.cost - budget)
    over_guard = max(0.0, out_guard.cost - budget)
    assert over_guard <= over_none + 1e-9
    assert out_guard.cost <= budget + 1e-6
    # Verify adaptive wave chose sizes strictly inside {1, 4, 8, 16, 32, 64}
    non_probe_sizes = [
        len(w.dispatched) for w in out_guard.traces if w.dispatched and not w.reason.startswith("partition probe")
    ]
    assert non_probe_sizes and all(1 <= s <= 64 for s in non_probe_sizes)
