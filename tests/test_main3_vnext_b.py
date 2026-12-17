"""Unit tests for Main 3 vNext Stage B regression pipeline, three-lens accounting, and statistics."""

from __future__ import annotations

from dataclasses import replace as dc_replace
import math

import pandas as pd
import pytest

from eval.loaders import load_external_natural_bundle
from experiments.main3.eval_group_savings import (
    compute_cost_to_target,
    compute_group_saving_ledger,
    extract_wave_utility_curve,
    precompute_offline_s0_cal,
)
from experiments.main3.priors import feature_costs_for_task, load_config
from experiments.main3.run_a1 import fit_external_s0_priors
from experiments.main3.run_a2 import build_all_external_a2_priors
from experiments.main3.run_a24_a25 import build_external_gate_risk_priors
from experiments.main3.run_b import (
    B1_ARMS,
    B2_ARMS,
    EXT8_TASKS,
    LENS2_FRACTIONS,
    STAGE_B_BUDGETS,
    STAGE_B_LIMITS,
    STAGE_B_OBJECTIVES,
    STAGE_B_SEEDS,
    _compute_paired_contrasts,
    _init_shard_worker,
    _resolve_limit_b,
    _run_b1_cell,
    _run_b2_cell,
    build_b1_arm,
)
from system.contracts import QueryContract
from system.hardware_cost import HardwareCostSurface
from system.layer2.backends.measured import captured_bundle
from system.layer2.backends.wave_replay import WaveSurfaceReplayBackend
from system.runner import audit_trace, run


def test_stage_b_matrix_dimensions():
    assert len(EXT8_TASKS) == 8
    assert all(not t.startswith("semceb_") for t in EXT8_TASKS)
    assert len(STAGE_B_OBJECTIVES) == 4
    assert len(STAGE_B_BUDGETS) == 6
    assert len(STAGE_B_LIMITS) == 6
    assert len(STAGE_B_SEEDS) == 5
    assert len(B1_ARMS) == 8
    assert len(B2_ARMS) == 3
    cells = len(EXT8_TASKS) * len(STAGE_B_OBJECTIVES) * len(STAGE_B_BUDGETS) * len(STAGE_B_LIMITS) * len(STAGE_B_SEEDS)
    assert cells == 5760
    assert cells * len(B1_ARMS) == 46080
    assert cells * len(B2_ARMS) == 17280


def test_stage_b1_all_8_arms_run_audit_and_three_lenses_on_enron():
    cfg = load_config()
    surf = HardwareCostSurface.load()
    tid = "enron_entity"
    weights = tuple(map(float, cfg["objectives"]["U_hp"]))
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
    m_star = sum(1 for y in truth.labels.values() if y == 1)
    lim_k, lim_lbl = _resolve_limit_b(0.25, m_star)
    assert lim_k == 11 and lim_lbl == "0.25"

    s0_p = fit_external_s0_priors(tid, cfg, cost_mode="hardware_surface", surface=surf, weights=weights)
    a2_base = build_all_external_a2_priors((tid,), cfg, surface=surf, cache_path=None)[tid]
    a2_p = dc_replace(a2_base, s0_priors=s0_p)
    gate_p = build_external_gate_risk_priors((tid,), cfg, surface=surf, cache_path=None)[tid]
    s0_cal = precompute_offline_s0_cal(bundle, weights)

    contract = QueryContract(budget=0.60 * c08, limit=lim_k, weights=weights, wave_size=32, allow_prior=False)
    curves = {}
    u_v0 = None
    for arm in B1_ARMS:
        pol, kw = build_b1_arm(
            arm, tid, len(bundle.candidates), s0_p, a2_p, gate_p, dict(bundle.rates), surf, cfg, limit_k=lim_k, seed=20261211
        )
        out = run(contract, pol, bundle, **kw)
        audit_trace(out, bundle)
        assert out.cost <= contract.budget + 1e-6
        wc = extract_wave_utility_curve(out, bundle, truth, contract)
        curves[arm] = wc
        if arm == "V0_vnext_s0_w32":
            u_v0 = wc[-1][2]
        if arm in ("V2_a22_unified_groups", "V3_a25_pi15_explore"):
            led = compute_group_saving_ledger(out, bundle, truth, s0_cal, contract)
            assert "all_net_saving_sec" in led
            assert "s1_n_groups" in led
            assert "s2_n_groups" in led

    assert u_v0 is not None
    # On zero-group enron_entity, V0b_vnext_s0_same_part and V2_a22_unified_groups must match exactly
    assert math.isclose(curves["V0b_vnext_s0_same_part"][-1][2], curves["V2_a22_unified_groups"][-1][2], abs_tol=1e-9)
    l2 = compute_cost_to_target(curves["V0_vnext_s0_w32"], u_v0, fractions=LENS2_FRACTIONS)
    assert len(l2) == len(LENS2_FRACTIONS)

    # Also exercise the exact production shard worker functions for B.1 and B.2
    _init_shard_worker(tid, "U_hp", cfg, s0_p, a2_p, gate_p, True)
    r_rows, l2_rows, l3_rows = _run_b1_cell((0.60, 0.25, 20261211))
    assert len(r_rows) == len(B1_ARMS)
    assert len(l2_rows) == len(B1_ARMS) * len(LENS2_FRACTIONS)
    assert len(l3_rows) == 2 * 3  # 2 group arms × (S1, S2, S1+S2)
    assert {r["structure_slice"] for r in l3_rows} == {"S1", "S2", "S1+S2"}
    assert all("net_saving_sec" in r and "k_closed" in r for r in l3_rows)

    b2_rows = _run_b2_cell((0.60, 0.25, 20261211))
    assert len(b2_rows) == len(B2_ARMS)
    assert all(bool(r["audit_ok"]) for r in b2_rows)


def test_paired_contrasts_bootstrap_and_bh():
    rows = []
    for t_idx in range(8):
        for sd in STAGE_B_SEEDS:
            rows.append(
                {
                    "task_id": f"t{t_idx}",
                    "objective": "U_bal",
                    "budget_mult": 0.60,
                    "limit_ratio": "exhaustive",
                    "limit_k": -1,
                    "seed": sd,
                    "arm": "V0",
                    "u_norm": 0.50 + 0.01 * t_idx,
                    "u_per_item": 0.10,
                    "utility": 100.0,
                    "cost": 10.0,
                    "quota_recall": 0.70,
                }
            )
            rows.append(
                {
                    "task_id": f"t{t_idx}",
                    "objective": "U_bal",
                    "budget_mult": 0.60,
                    "limit_ratio": "exhaustive",
                    "limit_k": -1,
                    "seed": sd,
                    "arm": "B0",
                    "u_norm": 0.10 + 0.01 * t_idx,
                    "u_per_item": 0.02,
                    "utility": 20.0,
                    "cost": 10.0,
                    "quota_recall": 0.30,
                }
            )
    df = pd.DataFrame(rows)
    res = _compute_paired_contrasts(
        df,
        baseline_arm="V0",
        compare_arms=["B0"],
        group_cols=["objective", "budget_mult"],
        pair_keys=["task_id", "objective", "budget_mult", "limit_ratio", "limit_k", "seed"],
        n_boot=200,
    )
    assert len(res) == 1
    assert math.isclose(float(res.iloc[0]["delta_u_norm"]), -0.40, abs_tol=1e-6)
    assert bool(res.iloc[0]["bh_sig_within_table"]) is True
