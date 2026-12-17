"""Synthetic unit and regression tests for Main 3 vNext Stage A2.4 / A2.5
(S0-first paired structure exploration, ledger accounting, counterfactual gate replay, and audit).
"""

from __future__ import annotations

from dataclasses import replace
from math import isclose

import pytest

from eval.loaders import load_custom_bundle
from eval.metrics import evaluate
from system.contracts import Decision, QueryContract
from system.layer1.partitions import SinglePartition, ZeroBucketPartition
from system.layer3.vnext import (
    DEFAULT_S1_FIXED_GATE,
    DEFAULT_S2_FIXED_GATE,
    VNextExplorationGroupPolicy,
    VNextGroupPolicy,
    VNextS0Policy,
    _counterfactual_missed_utility,
)
from system.layer3.voi import GroupRiskStats
from system.runner import Catalog, ControllerState, OnlinePartitionSelector, audit_trace, run
from experiments.main3.eval_group_savings import (
    compute_cost_to_target,
    compute_group_saving_ledger,
    precompute_offline_s0_cal,
)


def _make_sparse_s2_calibration_bundle(
    *,
    n_groups: int = 24,
    group_size: int = 4,
    pos_group_indices: tuple[int, ...] = (2, 7, 13, 19),
    dense_all_positive: bool = False,
    false_close_trap: bool = False,
):
    """Build a synthetic k=4 bundle with S0, S1, and S2 actions.

    By default (sparse calibrated-gate regime):
    - Each S0 call costs `0.10s`; each S1/S2 group call costs `0.12s` (`rho_phys = 0.30 < 0.95`).
    - Empty groups have S2 native probs `[0.72, 0.06, 0.06, 0.06, 0.06, 0.04]` (`s_0 = 0.72`).
      Under fixed default S2 gate `(0.90, 0.95)`, `0.72 <= 0.90` and `0.72 + 0.06 < 0.95`,
      so fixed gate EXPANDS 100% of empty groups (`f = 1.0`).
      Under calibrated gate `(0.60, 0.70)` or `(0.50, 0.60)`, `0.72 > theta_0`, so S2 CLOSES empty groups!
    - Single-positive groups (witness at member index 1) have S2 native probs
      `[0.14, 0.03, 0.72, 0.03, 0.03, 0.05]` (`s_0 = 0.14`, `s_0 + s_best = 0.86`).
      Under `(0.60, 0.70)`, `0.14 <= 0.60` and `0.86 >= 0.70`, so S2 SINGLE-VERIFIES witness index 1!
    """
    n_items = n_groups * group_size
    pos_cids: set[str] = set()
    if dense_all_positive:
        for g_idx in range(n_groups):
            pos_cids.add(f"c{group_size * g_idx + 0:03d}")
            pos_cids.add(f"c{group_size * g_idx + 1:03d}")
    else:
        for g_idx in pos_group_indices:
            if g_idx < n_groups:
                pos_cids.add(f"c{group_size * g_idx + 1:03d}")

    candidates = [
        {
            "candidate_id": f"c{i:03d}",
            "label": 1 if f"c{i:03d}" in pos_cids else 0,
            "bm25": float(n_items - i),
        }
        for i in range(n_items)
    ]

    s0_rows = []
    for i in range(n_items):
        cid = f"c{i:03d}"
        is_pos = cid in pos_cids
        s0_rows.append(
            {
                "tier": "tdec_4b",
                "task_id": "syn_a25",
                "candidate_id": cid,
                "prompt_tokens": 500,
                "prob_true": 0.92 if is_pos else 0.03,
                "invalid": False,
                "overflow": False,
                "protocol": "p1",
            }
        )

    group_rows = []
    for g_idx in range(n_groups):
        mems = [f"c{group_size * g_idx + j:03d}" for j in range(group_size)]
        pos_j = [j for j, m in enumerate(mems) if m in pos_cids]
        n_pos_g = len(pos_j)

        if false_close_trap:
            p_s1 = 0.05
            c_probs = [0.96, 0.008, 0.008, 0.008, 0.008, 0.008]
        elif n_pos_g == 0:
            # S1 uninformative (`0.85 >= 0.80`, opens empty groups across S1 grid); S2 informative at `(0.60, 0.70)`
            p_s1 = 0.85
            c_probs = [0.72, 0.06, 0.06, 0.06, 0.06, 0.04]
        elif n_pos_g == 1:
            p_s1 = 0.88
            only_vec = [0.03] * group_size
            only_vec[pos_j[0]] = 0.72
            c_probs = [0.14, *only_vec, 0.05]
        else:
            p_s1 = 0.96
            c_probs = [0.02, 0.12, 0.12, 0.04, 0.04, 0.66]

        group_rows.append(
            {
                "tier": "tdec_4b",
                "structure": "S1",
                "structure_template_hash": "h_s1",
                "task_id": "syn_a25",
                "base_protocol": "p1",
                "group_key": f"g_s1_{g_idx:03d}",
                "member_item_ids": mems,
                "group_size": group_size,
                "bucket_id": "single",
                "requested_k": group_size,
                "p_group_positive": p_s1,
                "prompt_tokens": 600,
                "invalid": False,
                "overflow": False,
            }
        )
        group_rows.append(
            {
                "tier": "tdec_4b",
                "structure": "S2",
                "structure_template_hash": "h_s2",
                "task_id": "syn_a25",
                "base_protocol": "p1",
                "group_key": f"g_s2_{g_idx:03d}",
                "member_item_ids": mems,
                "group_size": group_size,
                "bucket_id": "single",
                "requested_k": group_size,
                "option_keys": ("none", *[f"only_{j}" for j in range(group_size)], "multi"),
                "choice_probs": tuple(c_probs),
                "prompt_tokens": 600,
                "invalid": False,
                "overflow": False,
            }
        )

    bundle, truth = load_custom_bundle(
        candidates,
        s0_rows,
        group_rows,
        rates={"tdec_4b": 200.0},
        feature_columns=("bm25",),
    )
    re_acts = [
        replace(a, cost=0.10 if a.kind == "S0" else 0.12)
        for a in bundle.actions
    ]
    return replace(bundle, actions=tuple(re_acts)), truth


def _build_policy(
    *,
    alpha: float,
    calibrate: bool,
    tune_gates: bool,
    seed: int = 20261211,
    max_explore_groups: int = 3,
    knapsack_tie_mode: str = "prefer_higher",
    unified_s0_posteriors: bool = True,
    gate_tune_max_pi_post: float | None = None,
    gate_tune_max_p2plus: float | None = None,
) -> VNextExplorationGroupPolicy:
    return VNextExplorationGroupPolicy(
        tiers=("tdec_4b",),
        signal_rates={"tdec_4b": (0.92, 0.03)},
        default_prevalence=0.06,
        prior_strength=4.0,
        max_actions_per_wave=16,
        enable_groups=True,
        group_structures=("S1", "S2"),
        group_sizes=(4,),
        min_fresh=2,
        enable_prescreen=True,
        risk_stats={
            ("S1", "tdec_4b"): GroupRiskStats(0.25, 0.10, 0.0, 0.0),
            ("S2", "tdec_4b"): GroupRiskStats(0.35, 0.08, 0.45, 0.05),
        },
        witness_hit_rates={"tdec_4b": 0.85},
        knapsack_tie_mode=knapsack_tie_mode,
        unified_s0_posteriors=unified_s0_posteriors,
        explore_alpha=alpha,
        calibrate_risk_and_gates=calibrate,
        allow_gate_tuning=tune_gates,
        max_explore_groups_per_slice=max_explore_groups,
        min_groups_for_explore=4,
        min_groups_no_pilot=4,
        gate_tune_max_pi_post=gate_tune_max_pi_post,
        gate_tune_max_p2plus=gate_tune_max_p2plus,
        seed=seed,
    )


def test_alpha_zero_exact_equivalence_between_a24_and_a25():
    bundle, _truth = _make_sparse_s2_calibration_bundle()
    contract = QueryContract(budget=4.80, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16)

    pol_a24 = _build_policy(alpha=0.0, calibrate=False, tune_gates=False)
    pol_a25 = _build_policy(alpha=0.0, calibrate=True, tune_gates=True)

    out_a24 = run(contract, pol_a24, bundle, partitioner=SinglePartition())
    out_a25 = run(contract, pol_a25, bundle, partitioner=SinglePartition())

    rep_a24 = audit_trace(out_a24, bundle)
    rep_a25 = audit_trace(out_a25, bundle)
    assert rep_a24.overspend <= 1e-9
    assert rep_a25.overspend <= 1e-9

    keys_a24 = [tuple(a.key for a in w.dispatched) for w in out_a24.traces]
    keys_a25 = [tuple(a.key for a in w.dispatched) for w in out_a25.traces]
    assert keys_a24 == keys_a25
    assert out_a24.returned == out_a25.returned
    assert isclose(out_a24.cost, out_a25.cost, rel_tol=1e-12, abs_tol=1e-12)


def test_shared_exploration_prefix_and_a25_gate_calibration_gain():
    bundle, truth = _make_sparse_s2_calibration_bundle(
        n_groups=28,
        pos_group_indices=(1, 5, 9, 14, 18, 22, 26),
    )
    # Full S0 scan costs 28 * 4 * 0.10 = 11.20s; give 5.60s (`0.50x`) budget with `alpha = 0.25` (`1.40s` cap).
    # In this 1-bucket tie between budget-feasible S2 (`3.72s`) and over-budget S1 (`8.71s`), use
    # `knapsack_tie_mode="prefer_lower"` so the calibrated S2 plan wins the single-bucket Lagrangian tie.
    contract = QueryContract(budget=5.60, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16)

    pol_a24 = _build_policy(
        alpha=0.25, calibrate=False, tune_gates=False, max_explore_groups=3, knapsack_tie_mode="prefer_lower"
    )
    pol_a25 = _build_policy(
        alpha=0.25, calibrate=True, tune_gates=True, max_explore_groups=3, knapsack_tie_mode="prefer_lower"
    )

    out_a24 = run(contract, pol_a24, bundle, partitioner=SinglePartition())
    out_a25 = run(contract, pol_a25, bundle, partitioner=SinglePartition())

    rep_a24 = audit_trace(out_a24, bundle)
    rep_a25 = audit_trace(out_a25, bundle)
    assert rep_a24.overspend <= 1e-9
    assert rep_a25.overspend <= 1e-9

    import json

    se_a24 = json.loads(dict(out_a24.components)["structure_exploration"])
    se_a25 = json.loads(dict(out_a25.components)["structure_exploration"])

    # 1. Exact shared exploration prefix check (action keys, order, spend, wave, prefix returned)
    assert se_a24["completed_pairs"] == 2
    assert se_a24["explore_action_keys"] == se_a25["explore_action_keys"]
    assert se_a24["prefix_dispatched_keys"] == se_a25["prefix_dispatched_keys"]
    assert se_a24["prefix_returned"] == se_a25["prefix_returned"]
    assert se_a24["prefix_end_wave"] == se_a25["prefix_end_wave"] > 0
    assert isclose(se_a24["explore_cost_sec"], se_a25["explore_cost_sec"], abs_tol=1e-12)
    assert isclose(se_a24["prefix_total_cost_sec"], se_a25["prefix_total_cost_sec"], abs_tol=1e-12)
    assert se_a24["explore_overspend_sec"] == 0.0
    assert se_a25["explore_overspend_sec"] == 0.0

    # 2. Post-prefix divergence: A2.5 relaxes S2 gate from (0.90, 0.95) and wins higher gold utility
    assert se_a24["gate_changes_count"] == 0
    assert se_a25["gate_changes_count"] >= 1
    assert se_a25["prod_s2_calls"] > 0

    # Every returned candidate in A2.5 must still come from direct S0 confirmation (no S2 direct admit)
    dec_by_cid = {d.candidate_id: d for d in out_a25.decisions}
    for cid in out_a25.returned:
        assert dec_by_cid[cid].source == "S0"

    ev_a24 = evaluate(out_a24, truth)
    ev_a25 = evaluate(out_a25, truth)
    assert ev_a25.utility > ev_a24.utility


def test_branch_prior_retention_unpaid_s0_counterfactual_cost_and_false_close_exit():
    # Case A: All sampled groups are empty -> `n_close == 3, n_single == 0` at gate `(0.60, 0.70)`.
    # Unobserved `single` branch must strictly retain prior `l_single_0`, and open gates must have `f_pair > 0`
    # even though all members are already in `catalog.paid` with `state.fallbacks[g.key] == ()`!
    bundle_emp, _ = _make_sparse_s2_calibration_bundle(n_groups=10, pos_group_indices=(9,))
    contract = QueryContract(budget=4.00, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16)
    pol = _build_policy(alpha=0.35, calibrate=True, tune_gates=True, max_explore_groups=2)

    cat = Catalog(bundle_emp.actions, rates=bundle_emp.rates, calibration=bundle_emp.calibration)
    obs_map = {o.key: o for o in bundle_emp.observations}
    state = ControllerState(
        candidates={c.candidate_id: c for c in bundle_emp.candidates},
        partitions={"single": tuple(c.candidate_id for c in bundle_emp.candidates)},
    )
    rt = pol._explore_rt(state)
    pol._init_exploration_plan(rt, state, cat, contract)
    assert len(rt["units"]) == 1
    u = rt["units"][0]
    # Force two empty groups (`g0`, `g1`) into the completed pair state
    emp_M = (
        tuple(f"c{j:03d}" for j in range(4)),
        tuple(f"c{j:03d}" for j in range(4, 8)),
    )
    s2_by_m = {a.members: a for a in bundle_emp.actions if a.kind == "S2"}
    u["sampled_members"] = emp_M
    u["group_actions"]["S2"] = tuple(s2_by_m[M] for M in emp_M)
    for M in emp_M:
        for cid in M:
            pt = cat.point["tdec_4b", cid]
            cat.record(obs_map[pt.key])
            state.update(Decision(cid, 0.03, "S0", (pt.key,), True))
        g_s2 = s2_by_m[M]
        cat.record(obs_map[g_s2.key])
        state.fallbacks[g_s2.key] = ()  # post-pairing runner cache is empty!
        pol._record_explore_key(rt, g_s2)

    # Check default fixed gate `(0.90, 0.95)` alone (`allow_gate_tuning=False`) -> `n_close == 0, n_single == 0`
    pol_fixed_cal = replace(pol, allow_gate_tuning=False)
    rt_fixed = pol_fixed_cal._explore_rt(state)
    rt_fixed.update(rt)
    all_s2 = tuple(a for a in bundle_emp.actions if a.kind == "S2")
    ev_def = pol_fixed_cal._calibrate_slice_gate(
        rt_fixed, "single", "tdec_4b", "S2", 4, all_s2, 0.12, 0.40, 0.06, 0.0, 0.5, state, cat, contract
    )
    assert ev_def["gate"] == DEFAULT_S2_FIXED_GATE
    assert ev_def["n_close"] == 0 and ev_def["n_single"] == 0 and ev_def["n_expand"] == 2
    # Both unobserved branches MUST retain their exact offline priors:
    assert isclose(ev_def["l_close_hat"], ev_def["l_close_0"], rel_tol=1e-12, abs_tol=1e-12)
    assert isclose(ev_def["l_single_hat"], ev_def["l_single_0"], rel_tol=1e-12, abs_tol=1e-12)
    # Counterfactual fallback cost ratio from unpaid-S0 start MUST be 1.0 (NOT 0.0 from `state.fallbacks`)!
    assert isclose(ev_def["f_pair"], 1.0, rel_tol=1e-12, abs_tol=1e-12)

    # Case B: High false-close trap (`S1` and `S2` falsely close positive groups) -> A2.5 exits grouping!
    bundle_trap, _ = _make_sparse_s2_calibration_bundle(
        n_groups=16,
        pos_group_indices=tuple(range(16)),
        false_close_trap=True,
    )
    out_trap = run(
        QueryContract(budget=4.00, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16),
        _build_policy(alpha=0.30, calibrate=True, tune_gates=True, max_explore_groups=2),
        bundle_trap,
        partitioner=SinglePartition(),
    )
    import json

    se_trap = json.loads(dict(out_trap.components)["structure_exploration"])
    assert se_trap["prod_s1_calls"] == 0
    assert se_trap["prod_s2_calls"] == 0


def test_paid_s0_deduction_preplanned_s0_accounting_and_unpaid_isolation():
    bundle, _truth = _make_sparse_s2_calibration_bundle(n_groups=20, pos_group_indices=(3, 11))
    contract = QueryContract(budget=4.50, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16)

    # Wrap with `OnlinePartitionSelector` so Wave-0 scattered S0 probes happen before exploration
    inner = _build_policy(alpha=0.28, calibrate=True, tune_gates=True, max_explore_groups=2)
    sel = OnlinePartitionSelector(
        inner=inner,
        probe_tier="tdec_4b",
        sample_size=8,
        candidates=(
            ("single", SinglePartition(), ()),
            ("bm25_z2", ZeroBucketPartition(feature="bm25", bins=2), ("bm25",)),
        ),
        feature_access="free_only",
        seed=20261211,
        max_probe_budget_fraction=0.25,
        min_budget_probe=4,
    )
    out = run(contract, sel, bundle, partitioner=SinglePartition())
    rep = audit_trace(out, bundle)
    assert rep.overspend <= 1e-9

    # 1. Every action key across the entire trajectory is dispatched at most once (zero double-charge!)
    dispatched_all = [a.key for w in out.traces for a in w.dispatched]
    assert len(dispatched_all) == len(set(dispatched_all))

    import json

    se = json.loads(dict(out.components)["structure_exploration"])
    wave0_keys = {a.key for a in out.traces[0].dispatched}
    # Wave-0 partition probes must never be billed to `explore_action_keys`
    assert not (wave0_keys & set(se["explore_action_keys"]))
    # Exploration spend must stay strictly within `alpha * B`
    assert se["explore_cost_sec"] <= contract.budget * 0.28 + 1e-9

    # 2. Unpaid observation isolation: mutate ALL undispatched observations and verify bit-for-bit replay!
    paid_set = set(dispatched_all)
    mutated_obs = []
    for o in bundle.observations:
        if o.key in paid_set:
            mutated_obs.append(o)
        else:
            # Flip unpaid S0/S1/S2 probabilities dramatically
            n_p = len(o.probabilities)
            if n_p == 2:
                new_p = (0.01, 0.99) if o.probabilities[1] < 0.5 else (0.99, 0.01)
            else:
                new_p = (0.01, *([0.01] * (n_p - 2)), 0.99 - 0.01 * (n_p - 1))
            mutated_obs.append(replace(o, probabilities=new_p))
    mutated_bundle = replace(bundle, observations=tuple(mutated_obs))
    out_mut = run(contract, sel, mutated_bundle, partitioner=SinglePartition())
    assert [tuple(a.key for a in w.dispatched) for w in out_mut.traces] == [
        tuple(a.key for a in w.dispatched) for w in out.traces
    ]
    assert out_mut.returned == out.returned
    assert isclose(out_mut.cost, out.cost, rel_tol=1e-12, abs_tol=1e-12)


def test_limit_k_single_boundary_no_quota_double_counting():
    # Incumbent top-2 outside the group has gains `[1.80, 1.50]`.
    # Suppose a closed group (`ver_idx = ()`) had TWO S0-positive items with gains `[1.60, 1.55]`.
    # Jointly, only `1.60` enters top-2 (`[1.80, 1.60]`, sum `3.40` vs `[1.80, 1.50]`, sum `3.30`),
    # so exact missed utility is `0.10` — NOT `(1.60 - 1.50) + (1.55 - 1.50) = 0.15`!
    missed = _counterfactual_missed_utility(
        member_gains=[1.60, 1.55, -0.80, -0.90],
        verified_indices=(),
        other_top_gains=[1.80, 1.50],
        limit_k=2,
    )
    assert isclose(missed, 0.10, rel_tol=1e-12, abs_tol=1e-12)

    # If S2 single-verified index 0 (`1.60`), top-2 is ALREADY `[1.80, 1.60]`, so missed utility from
    # skipping index 1 (`1.55`) is `0.0`!
    missed_single_best = _counterfactual_missed_utility(
        member_gains=[1.60, 1.55, -0.80, -0.90],
        verified_indices=(0,),
        other_top_gains=[1.80, 1.50],
        limit_k=2,
    )
    assert isclose(missed_single_best, 0.0, rel_tol=1e-12, abs_tol=1e-12)


def test_tight_budget_exit_dense_s0_abort_and_audit_trace_normal_group_guard():
    import json

    # 1. Tight exploration budget (`alpha * B = 0.02 * 3.00 = 0.06s < 0.52s` needed for 1 paired k=4 group):
    # Must abort cleanly with `0.0s` wasted exploration spend and hand full budget to normal execution!
    bundle_sp, _ = _make_sparse_s2_calibration_bundle(n_groups=16)
    out_tight = run(
        QueryContract(budget=3.00, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16),
        _build_policy(alpha=0.02, calibrate=True, tune_gates=True),
        bundle_sp,
        partitioner=SinglePartition(),
    )
    assert audit_trace(out_tight, bundle_sp).overspend <= 1e-9
    se_tight = json.loads(dict(out_tight.components)["structure_exploration"])
    assert se_tight["explore_cost_sec"] == 0.0
    assert se_tight["explore_stall_stage"] == "explore_budget_too_small"
    assert out_tight.cost > 2.50  # unused explore quota immediately available for normal execution!

    # 2. Dense bucket (`dense_all_positive=True`): Step-2 S0 check aborts paired S1/S2 calls (`0` S1/S2 explore calls)!
    bundle_dense, _ = _make_sparse_s2_calibration_bundle(n_groups=16, dense_all_positive=True)
    out_dense = run(
        QueryContract(budget=4.00, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16),
        _build_policy(alpha=0.30, calibrate=True, tune_gates=True, max_explore_groups=2),
        bundle_dense,
        partitioner=SinglePartition(),
    )
    assert audit_trace(out_dense, bundle_dense).overspend <= 1e-9
    se_dense = json.loads(dict(out_dense.components)["structure_exploration"])
    assert se_dense["explore_s1_calls"] == 0
    assert se_dense["explore_s2_calls"] == 0
    assert se_dense["stall_stage"] == "aborted_after_s0_dense"

    # 3. `audit_trace` regression guard: if a `structure_cal_group/...` wave reason is relabeled as a normal
    # production wave on an already-judged group, `audit_trace` MUST reject it!
    bundle_ok, _ = _make_sparse_s2_calibration_bundle(n_groups=16)
    out_ok = run(
        QueryContract(budget=4.50, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16),
        _build_policy(alpha=0.30, calibrate=True, tune_gates=True, max_explore_groups=2),
        bundle_ok,
        partitioner=SinglePartition(),
    )
    assert audit_trace(out_ok, bundle_ok).overspend <= 1e-9
    tampered_traces = [
        replace(w, reason="single/tdec_4b/S2/k4")
        if str(w.reason).startswith(("structure_cal_group/", "batched/structure_cal_group/"))
        else w
        for w in out_ok.traces
    ]
    assert any(t.reason != w.reason for t, w in zip(tampered_traces, out_ok.traces, strict=True))
    out_tampered = replace(out_ok, traces=tuple(tampered_traces))
    with pytest.raises(ValueError, match="degenerate/already-open group"):
        audit_trace(out_tampered, bundle_ok)


def test_zero_group_unified_s0_exact_parity():
    """With `unified_s0_posteriors=True` and `rho_phys > 1.0` (0 groups run), both `VNextGroupPolicy`
    and `VNextExplorationGroupPolicy` must match `VNextS0Policy` bit-for-bit even when `N > 64`."""
    bundle_base, _truth = _make_sparse_s2_calibration_bundle(
        n_groups=30,  # 120 candidates (> 64, exercising the old `max(frontier_window, 64)` divergence!)
        pos_group_indices=(1, 4, 8, 12, 16, 20, 25),
    )
    # Make group actions physically expensive (`0.50s` vs `4 * 0.10s = 0.40s`, so `rho_phys = 1.25 > 0.95`)
    expensive_acts = [
        replace(a, cost=0.10 if a.kind == "S0" else 0.50)
        for a in bundle_base.actions
    ]
    bundle = replace(bundle_base, actions=tuple(expensive_acts))
    contract = QueryContract(budget=6.00, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16)

    pol_s0 = VNextS0Policy(
        tiers=("tdec_4b",),
        signal_rates={"tdec_4b": (0.92, 0.03)},
        default_prevalence=0.06,
        prior_strength=4.0,
        frontier_window=16,
        max_actions_per_wave=16,
    )
    pol_grp = VNextGroupPolicy(
        tiers=("tdec_4b",),
        signal_rates={"tdec_4b": (0.92, 0.03)},
        default_prevalence=0.06,
        prior_strength=4.0,
        frontier_window=16,
        max_actions_per_wave=16,
        enable_groups=True,
        group_structures=("S1", "S2"),
        group_sizes=(4,),
        enable_prescreen=True,
        unified_s0_posteriors=True,
        knapsack_tie_mode="prefer_higher",
    )
    pol_exp = _build_policy(
        alpha=0.10,
        calibrate=True,
        tune_gates=True,
        unified_s0_posteriors=True,
        knapsack_tie_mode="prefer_higher",
    )
    pol_exp = replace(pol_exp, frontier_window=16)

    out_s0 = run(contract, pol_s0, bundle, partitioner=SinglePartition())
    out_grp = run(contract, pol_grp, bundle, partitioner=SinglePartition())
    out_exp = run(contract, pol_exp, bundle, partitioner=SinglePartition())

    keys_s0 = [tuple(a.key for a in w.dispatched) for w in out_s0.traces]
    assert [tuple(a.key for a in w.dispatched) for w in out_grp.traces] == keys_s0
    assert [tuple(a.key for a in w.dispatched) for w in out_exp.traces] == keys_s0
    assert out_grp.returned == out_s0.returned
    assert out_exp.returned == out_s0.returned
    assert isclose(out_grp.cost, out_s0.cost, abs_tol=1e-12)
    assert isclose(out_exp.cost, out_s0.cost, abs_tol=1e-12)


def test_frozen_a22_non_drift_regression():
    """Verify `A2.2_orig_frozen` reproduces historical frozen `runs/main3/vnext-a2/stage_a2_natural_runs.csv`
    bit-for-bit on BioDEX and Enron Entity (`0.60x`, exhaustive, seed `20261211`), and `A2.2_unified == A2.0_orig`
    on 0-group Enron Entity."""
    import csv
    from pathlib import Path
    from eval.loaders import load_external_natural_bundle
    from experiments.main3.priors import feature_costs_for_task, load_config
    from experiments.main3.eval_group_savings import build_audit_arm
    from experiments.main3.run_a2 import build_all_external_a2_priors
    from experiments.main3.run_a24_a25 import build_external_gate_risk_priors
    from system.hardware_cost import HardwareCostSurface

    root = Path(__file__).resolve().parents[1]
    hist_csv = root / "runs/main3/vnext-a2/stage_a2_natural_runs.csv"
    if not hist_csv.exists():
        pytest.skip("historical Stage A2 CSV not present")

    hist_u: dict[str, float] = {}
    with hist_csv.open() as f:
        for row in csv.DictReader(f):
            if (
                row.get("cost_mode") == "hardware_surface"
                and row["arm"] == "A2.2_hw_prescreen"
                and row["limit_label"] == "exhaustive"
                and int(row["seed"]) == 20261211
                and isclose(float(row["budget_mult"]), 0.60, abs_tol=1e-6)
                and row["task_id"] in ("biodex_reaction", "enron_entity")
            ):
                hist_u[row["task_id"]] = float(row["u_norm"])
    if len(hist_u) < 2:
        pytest.skip("historical reference rows not present")

    cfg = load_config()
    surf = HardwareCostSurface.load()
    weights = tuple(map(float, cfg["objectives"]["U_bal"]))
    wave_size = int(cfg["runtime_defaults"]["wave_size"])
    priors_all = build_all_external_a2_priors(
        ("biodex_reaction", "enron_entity"), cfg, surface=surf, cache_path=None
    )
    gp_all = build_external_gate_risk_priors(
        ("biodex_reaction", "enron_entity"), cfg, surface=surf, cache_path=None
    )

    for tid in ("biodex_reaction", "enron_entity"):
        bundle, truth = load_external_natural_bundle(
            tid,
            split="test",
            tiers=tuple(cfg["dm_tiers"]),
            cost_mode="hardware_surface",
            surface=surf,
            wave_size=wave_size,
            feature_costs=feature_costs_for_task(cfg, tid),
            raw_s1=True,
            include_groups=True,
        )
        c08 = sum(a.cost for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_0p8b")
        m_star = sum(y for y in truth.labels.values() if y is not None)
        contract = QueryContract(budget=0.60 * c08, limit=None, weights=weights, wave_size=wave_size, allow_prior=False)

        pol_fr, kw_fr, _ = build_audit_arm(
            "A2.2_orig_frozen",
            tid,
            len(bundle.candidates),
            priors_all[tid],
            gp_all[tid],
            dict(bundle.rates),
            surf,
            cfg,
            alpha=0.0,
            seed=20261211,
            wave_size=wave_size,
        )
        out_fr = run(contract, pol_fr, bundle, **kw_fr)
        u_fr = evaluate(out_fr, truth).utility / float(m_star)
        assert isclose(u_fr, hist_u[tid], abs_tol=1e-6), f"{tid}: {u_fr} != {hist_u[tid]}"

        if tid == "enron_entity":
            pol_a20, kw_a20, _ = build_audit_arm(
                "A2.0_orig", tid, len(bundle.candidates), priors_all[tid], gp_all[tid],
                dict(bundle.rates), surf, cfg, alpha=0.0, seed=20261211, wave_size=wave_size,
            )
            pol_un, kw_un, _ = build_audit_arm(
                "A2.2_unified", tid, len(bundle.candidates), priors_all[tid], gp_all[tid],
                dict(bundle.rates), surf, cfg, alpha=0.0, seed=20261211, wave_size=wave_size,
            )
            out_a20 = run(contract, pol_a20, bundle, **kw_a20)
            out_un = run(contract, pol_un, bundle, **kw_un)
            assert out_un.returned == out_a20.returned
            assert isclose(out_un.cost, out_a20.cost, abs_tol=1e-12)


def test_group_saving_ledger_unfulfilled_prepaid_and_limit_k():
    """Verify Lens-3 `Saving(G)` ledger arithmetic across:
    1) prepaid Wave-0 member exclusion, 2) legally closed vs verified fallback vs unfulfilled pending,
    3) `NetSaving` & `NetSavingRatio`, and 4) exact single-pool `LIMIT K` counterfactual utility delta."""
    # Case 1: Exhaustive trace with 1 empty closed group (`g0`), 1 single-verified group (`g1`),
    # and 1 opened group (`g2`) whose fallback S0s are partially UNFULFILLED due to tight budget!
    bundle, truth = _make_sparse_s2_calibration_bundle(
        n_groups=4,
        pos_group_indices=(1, 2),
    )
    # Give g2 two positives so S2 outputs `multi` (expanding all 4 members) while budget runs out mid-fallback!
    new_cands = list(bundle.candidates)
    # Force g0: empty closed under S2 (0.12s vs 0.40s -> saving +0.28s)
    # Force g1: single witness index 1 (0.12s + 0.10s = 0.22s vs 0.40s -> saving +0.18s)
    # Force g2: expand all 4 members (`multi`), but budget only allows 1 of 4 fallbacks (3 unfulfilled!)
    # With budget = 0.10 (prepaid c000) + 0.12 (g0) + 0.12 (g1) + 0.10 (g1 witness) + 0.12 (g2) + 0.10 (1 fallback) = 0.66s:
    # - g0 has 1 prepaid member (`c000`) -> eligible `E_g0 = {c001, c002, c003}` (`C_S0 = 0.30s`), closed -> saving = `0.30 - 0.12 = +0.18s`!
    # - g1 has 4 eligible -> 3 closed, 1 verified (`0.10s`) -> saving = `0.40 - 0.12 - 0.10 = +0.18s`!
    # - g2 has 4 eligible -> 0 closed, 1 verified (`0.10s`), 3 UNFULFILLED (excluded from `C_S0`!)
    #   -> saving for g2 = `0.10 - 0.12 - 0.10 = -0.12s` (ZERO fake savings for the 3 unfulfilled members!).
    s2_keys_by_idx = {
        g_idx: next(
            a.key
            for a in bundle.actions
            if a.kind == "S2" and a.members == tuple(f"c{4 * g_idx + j:03d}" for j in range(4))
        )
        for g_idx in range(3)
    }
    obs_list = list(bundle.observations)
    for idx, o in enumerate(obs_list):
        if o.key == s2_keys_by_idx[2]:
            obs_list[idx] = replace(o, probabilities=(0.02, 0.05, 0.05, 0.05, 0.05, 0.78))
    bundle_t = replace(bundle, observations=tuple(obs_list))

    from system.contracts import Proposal
    from system.layer3.gates import SelectiveVerifyGate

    class _ScriptedPolicy:
        def __init__(self):
            self.step = 0

        def propose_wave(self, state, catalog, contract):
            self.step += 1
            if self.step == 1:
                return Proposal((catalog.point["tdec_4b", "c000"],), "prepay_c000")
            if self.step == 2:
                return Proposal((catalog.actions[s2_keys_by_idx[0]],), "prod_s2_g0")
            if self.step == 3:
                return Proposal((catalog.actions[s2_keys_by_idx[1]],), "prod_s2_g1")
            if self.step == 4:
                return Proposal((catalog.actions[s2_keys_by_idx[2]],), "prod_s2_g2")
            return Proposal((), "complete")

    contract = QueryContract(budget=0.66, limit=None, weights=(1.0, 1.0, 1.0), wave_size=1)
    out = run(
        contract,
        _ScriptedPolicy(),
        bundle_t,
        partitioner=SinglePartition(),
        s2_gate=SelectiveVerifyGate(theta0=0.60, theta1=0.70),
        reservation_mode="best_effort",
    )
    s0_cal = precompute_offline_s0_cal(bundle_t, contract.weights)
    led = compute_group_saving_ledger(out, bundle_t, truth, s0_cal, contract, explore_or_pilot_cost_sec=0.05)

    assert led["s2_n_groups"] == 3
    assert led["s2_n_closed"] == 6  # 3 in g0 (c000 prepaid!) + 3 in g1
    assert led["s2_n_verified"] == 2  # 1 in g1 + 1 in g2
    assert led["s2_n_unfulfilled"] == 3  # 3 unverified in g2 strictly excluded from savings!
    # S0 equiv over accounted members (`K_closed + D_verified = 8` items) = `0.80s`
    # Group direct cost (`3 * 0.12 = 0.36s`), verified fallback (`2 * 0.10 = 0.20s`)
    # GrossSaving = `0.80 - 0.36 - 0.20 = +0.24s`; NetSaving = `0.24 - 0.05 = +0.19s`
    assert isclose(led["s2_c_direct_s0_sec"], 0.80, abs_tol=1e-9)
    assert isclose(led["s2_c_group_sec"], 0.36, abs_tol=1e-9)
    assert isclose(led["s2_c_fallback_sec"], 0.20, abs_tol=1e-9)
    assert isclose(led["s2_c_unfulfilled_s0_sec"], 0.30, abs_tol=1e-9)
    assert isclose(led["s2_gross_saving_sec"], 0.24, abs_tol=1e-9)
    assert isclose(led["all_net_saving_sec"], 0.19, abs_tol=1e-9)
    assert isclose(led["all_net_saving_ratio"], 0.19 / 0.80, abs_tol=1e-9)

    # Case 2: LIMIT K=2 counterfactual utility delta (single external pool `E_other`, zero double-counting)
    # Construct 12 items: external pool `c004..c011` has 2 confirmed positives (`c004` p=0.95, `c005` p=0.80),
    # and closed group `g0 = {c000..c003}` falsely closes TWO positives (`c000` p=0.90, `c001` p=0.85; labels=1).
    # Actual Top-2 = `{c004 (1), c005 (1)}` -> gold TP=2 (`U_actual = 0` relative to `m_star=4`, i.e., `2 - 0 - 2 = 0`).
    # Counterfactual Top-2 from `{c004(0.95), c005(0.80), c000(0.90), c001(0.85)}` = `{c004(1), c000(1)}` -> gold TP=2!
    # So `cf_gold_u_delta` MUST be `0.0` (replacing a true positive with a true positive creates ZERO net gold loss),
    # NOT `-2` or `-4` as naive independent per-item counting would claim!
    bundle_k, truth_k = _make_sparse_s2_calibration_bundle(n_groups=3, pos_group_indices=())
    pos_set_k = {"c000", "c001", "c004", "c005"}
    truth_k = replace(
        truth_k,
        labels={c.candidate_id: (1 if c.candidate_id in pos_set_k else 0) for c in bundle_k.candidates},
    )
    p_by_cid = {"c004": 0.95, "c000": 0.90, "c001": 0.85, "c005": 0.80}
    s0_cid_by_key = {a.key: a.members[0] for a in bundle_k.actions if a.kind == "S0"}
    s2_k_g0_key = next(
        a.key
        for a in bundle_k.actions
        if a.kind == "S2" and a.members == ("c000", "c001", "c002", "c003")
    )
    obs_k = []
    for o in bundle_k.observations:
        if o.key in s0_cid_by_key:
            cid = s0_cid_by_key[o.key]
            p = p_by_cid.get(cid, 0.02)
            obs_k.append(replace(o, probabilities=(1.0 - p, p)))
        elif o.key == s2_k_g0_key:
            # Falsely close `g0`!
            obs_k.append(replace(o, probabilities=(0.95, 0.01, 0.01, 0.01, 0.01, 0.01)))
        else:
            obs_k.append(o)
    bundle_k = replace(bundle_k, observations=tuple(obs_k))

    class _LimitKPolicy:
        def __init__(self):
            self.step = 0

        def propose_wave(self, state, catalog, contract):
            self.step += 1
            if self.step == 1:
                return Proposal(
                    (catalog.point["tdec_4b", "c004"], catalog.point["tdec_4b", "c005"]),
                    "s0_ext",
                )
            if self.step == 2:
                return Proposal((catalog.actions[s2_k_g0_key],), "false_close_g0")
            return Proposal((), "complete")

    contract_k = QueryContract(budget=2.0, limit=2, weights=(1.0, 1.0, 1.0), wave_size=4)
    out_k = run(
        contract_k,
        _LimitKPolicy(),
        bundle_k,
        partitioner=SinglePartition(),
        s2_gate=SelectiveVerifyGate(theta0=0.60, theta1=0.70),
    )
    s0_cal_k = precompute_offline_s0_cal(bundle_k, contract_k.weights)
    led_k = compute_group_saving_ledger(out_k, bundle_k, truth_k, s0_cal_k, contract_k, explore_or_pilot_cost_sec=0.0)
    assert led_k["s2_n_closed"] == 4
    assert isclose(led_k["s2_cf_gold_u_delta"], 0.0, abs_tol=1e-12)
    # Now make `c005` a FALSE positive (label=0, p=0.80): counterfactual replaces FP `c005` with TP `c000`,
    # changing utility by `-(r + f + n) = -3.0` (actual had 1 TP, 1 FP, 2 FN -> U=-2; cf has 2 TP, 0 FP, 1 FN -> U=+1)!
    truth_k2 = replace(truth_k, labels={**truth_k.labels, "c005": 0})
    led_k2 = compute_group_saving_ledger(out_k, bundle_k, truth_k2, s0_cal_k, contract_k, explore_or_pilot_cost_sec=0.0)
    assert isclose(led_k2["s2_cf_gold_u_delta"], -3.0, abs_tol=1e-12)


def test_cost_to_target_u_empty_rollback_and_sparse_guards():
    """Verify Lens-2 `U_empty`-anchored cost-to-target (negative utilities + rollback detection)
    and pre-registered sparse gate-tuning guards (`A2.5_pi15`, `A2.5_p01`) sharing exact Phase-1 prefix."""
    import json
    from math import isnan

    # 1. Negative-utility BioDEX-like curve with rollback:
    # Wave -1 (`U_empty = -1.0`); u_ref_final = -0.80 -> improvement = +0.20; 90% target = -1.0 + 0.90*0.20 = -0.82.
    # Curve hits -0.81 at wave 2 (cost 20s), then drops to -0.85 at wave 3 (cost 30s) due to FP admission!
    curve = [(-1, 0.0, -1.0), (0, 10.0, -0.95), (1, 15.0, -0.88), (2, 20.0, -0.81), (3, 30.0, -0.85)]
    res = compute_cost_to_target(curve, u_ref_final=-0.80, fractions=(0.50, 0.90, 1.00))
    r50, r90, r100 = res[0], res[1], res[2]
    # 50% target = -0.90: hit at wave 1 (15s) and sustained through wave 3 (-0.85 >= -0.90)!
    assert r50["reached_first"] is True and r50["reached_sustained"] is True and r50["rolled_back"] is False
    assert isclose(r50["first_hit_cost_sec"], 15.0)
    assert isclose(r50["sustained_hit_cost_sec"], 15.0)
    # 90% target = -0.82: hit at wave 2 (20s), rolled back at wave 3 (-0.85 < -0.82)!
    assert r90["reached_first"] is True and r90["reached_sustained"] is False and r90["rolled_back"] is True
    assert isclose(r90["first_hit_cost_sec"], 20.0)
    assert isnan(r90["sustained_hit_cost_sec"])
    # 100% target = -0.80: never reached!
    assert r100["reached_first"] is False and r100["reached_sustained"] is False and r100["rolled_back"] is False
    assert isnan(r100["first_hit_cost_sec"])

    # 2. Pre-registered sparse guards (`A2.5_pi15`, `A2.5_p01`) on a moderately dense bundle
    # (every even group has 2 positives, every odd group is empty -> overall `pi = 0.25 < 0.35`,
    # so Step-2 S0 check passes, `pi_post > 0.15`, and `p2plus_emp >= 0.33 > 0.10`):
    # Both guards MUST preserve exact Phase-1 exploration prefix with A2.4/A2.5 while blocking gate relaxation!
    even_groups = tuple(range(0, 24, 2))
    bundle_m, _truth_m = _make_sparse_s2_calibration_bundle(
        n_groups=24,
        pos_group_indices=even_groups,
    )
    obs_m = list(bundle_m.observations)
    extra_pos = {f"c{4 * g + 2:03d}" for g in even_groups}
    extra_s0_keys = {a.key for a in bundle_m.actions if a.kind == "S0" and a.members[0] in extra_pos}
    for idx, o in enumerate(obs_m):
        if o.key in extra_s0_keys:
            obs_m[idx] = replace(o, probabilities=(0.08, 0.92))
    bundle_m = replace(bundle_m, observations=tuple(obs_m))
    contract_m = QueryContract(budget=4.80, limit=None, weights=(1.0, 1.0, 1.0), wave_size=16)

    out_a24 = run(contract_m, _build_policy(alpha=0.28, calibrate=False, tune_gates=False, max_explore_groups=3), bundle_m, partitioner=SinglePartition())
    out_a25 = run(contract_m, _build_policy(alpha=0.28, calibrate=True, tune_gates=True, max_explore_groups=3), bundle_m, partitioner=SinglePartition())
    out_pi15 = run(
        contract_m,
        _build_policy(alpha=0.28, calibrate=True, tune_gates=True, max_explore_groups=3, gate_tune_max_pi_post=0.15),
        bundle_m,
        partitioner=SinglePartition(),
    )
    out_p01 = run(
        contract_m,
        _build_policy(alpha=0.28, calibrate=True, tune_gates=True, max_explore_groups=3, gate_tune_max_p2plus=0.10),
        bundle_m,
        partitioner=SinglePartition(),
    )

    se_24 = json.loads(dict(out_a24.components)["structure_exploration"])
    se_25 = json.loads(dict(out_a25.components)["structure_exploration"])
    se_pi = json.loads(dict(out_pi15.components)["structure_exploration"])
    se_p0 = json.loads(dict(out_p01.components)["structure_exploration"])

    for se_c in (se_25, se_pi, se_p0):
        assert se_c["explore_action_keys"] == se_24["explore_action_keys"]
        assert se_c["prefix_dispatched_keys"] == se_24["prefix_dispatched_keys"]
        assert se_c["prefix_end_wave"] == se_24["prefix_end_wave"]

    # Both guards must block gate tuning on this dense/multi-positive slice
    assert se_pi["gate_changes_count"] == 0
    assert se_p0["gate_changes_count"] == 0
