"""P0 regression suite for tmps/2026-12-12-prototype-review-and-validation.md.

Covers:
1. All 5 counterexamples from §1 (plus < / == / > budget boundary transitions).
2. Independent policy-free trace invariant auditor (§4.1) on valid & tampered traces.
3. All 7 seeded property-based invariance checks from §4.2.
"""

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from eval import load_custom_bundle, load_e16_e17_bundle
from eval.loaders import ROOT
from eval.metrics import OBJECTIVES, evaluate, paired_difference
from system.contracts import Plan, QueryContract
from system.layer1.partitions import (
    LengthComplexityPartition,
    QuantilePartition,
    ZeroBucketPartition,
)
from system.layer3.admission import estimate_plan
from system.layer3.policies import AdaptiveWaveJoint, Option, StaticGroups, StaticS0, StaticScore
from system.layer3.voi import ActionFeasibility
from system.runner import audit_trace, export_trace, run


def _actions(outcome):
    return [a for w in outcome.traces for a in w.dispatched]


# ---------------------------------------------------------------------------
# §1 Five Counterexamples & Budget Boundary Transitions
# ---------------------------------------------------------------------------


def test_ce1_s2_infeasible_filtered_before_selection_and_budget_boundaries():
    """§1 CE1: S2 has C_hat=2 <= B=2 but C_min=3 > B=2; must pick executable S0 instead of 0-spend stop."""
    rows = [{"candidate_id": "0", "label": 1}, {"candidate_id": "1", "label": 0}]
    s0 = [
        {"candidate_id": "0", "tier": "t", "prob_true": 0.9, "prompt_tokens": 2},
        {"candidate_id": "1", "tier": "t", "prob_true": 0.1, "prompt_tokens": 2},
    ]
    groups = [
        {
            "tier": "t",
            "structure": "S2",
            "group_key": "g0",
            "member_item_ids": ["0", "1"],
            "choice_probs": [0.02, 0.96, 0.01, 0.01],
            "prompt_tokens": 1,
        }
    ]
    bundle, truth = load_custom_bundle(rows, s0, groups, rates={"t": 1e6})
    policy = AdaptiveWaveJoint(
        (
            Option("t", "S0", utility=1.0),
            Option("t", "S2", 2, utility=2.0, fallback_probability=0.25),
        ),
        stop_utility=0.0,
    )

    # Just below S0 C_min (1.99 < 2): nothing executable -> budget exhausted at cost 0
    below_s0 = run(QueryContract(budget=1.99), policy, bundle)
    assert below_s0.cost == 0.0 and below_s0.stop_reason == "budget exhausted"
    audit_trace(below_s0, bundle)

    # Exact CE1 (B = 2.0: S0 C_min=2 <= 2, S2 C_hat=2 <= 2 but C_min=3 > 2): executes S0!
    at_2 = run(QueryContract(budget=2.0), policy, bundle)
    assert at_2.cost == 2.0 and at_2.returned == ("0",)
    assert [a.kind for a in _actions(at_2)] == ["S0"]
    assert evaluate(at_2, truth).tp == 1
    audit_trace(at_2, bundle)

    # Just below S2 C_min (B = 2.99 < 3): still excludes S2 and executes S0
    below_s2 = run(QueryContract(budget=2.99), policy, bundle)
    assert [a.kind for a in _actions(below_s2)] == ["S0"] and below_s2.cost == 2.0
    audit_trace(below_s2, bundle)

    # Exact S2 C_min boundary (B = 3.0 >= 3): S2 becomes feasible, runs S2 (1) + S0("0") (2) = 3.0!
    at_3 = run(QueryContract(budget=3.0), policy, bundle)
    assert [a.kind for a in _actions(at_3)] == ["S2", "S0"]
    assert at_3.cost == 3.0 and at_3.returned == ("0",)
    audit_trace(at_3, bundle)


def test_ce1_skips_unaffordable_first_group_to_affordable_second_group():
    """§2.1: If the first group in an option exceeds C_min, continue to later feasible groups."""
    rows = [{"candidate_id": str(i), "label": int(i == 2)} for i in range(4)]
    tokens = (5, 5, 2, 2)
    s0 = [
        {
            "candidate_id": str(i),
            "tier": "t",
            "prob_true": 0.9 if i == 2 else 0.1,
            "prompt_tokens": tokens[i],
        }
        for i in range(4)
    ]
    groups = [
        {
            "tier": "t",
            "structure": "S2",
            "group_key": "g_exp",
            "member_item_ids": ["0", "1"],
            "choice_probs": [0.02, 0.96, 0.01, 0.01],
            "prompt_tokens": 1,
        },
        {
            "tier": "t",
            "structure": "S2",
            "group_key": "g_cheap",
            "member_item_ids": ["2", "3"],
            "choice_probs": [0.02, 0.96, 0.01, 0.01],
            "prompt_tokens": 1,
        },
    ]
    b, _ = load_custom_bundle(rows, s0, groups, rates={"t": 1e6})
    out = run(
        QueryContract(budget=3.0, wave_size=1),
        AdaptiveWaveJoint((Option("t", "S2", 2, utility=5.0),), stop_utility=0.0),
        b,
    )
    assert [a.group_key or a.members[0] for a in _actions(out)] == ["g_cheap", "2"]
    assert out.cost == 3.0 and out.returned == ("2",)
    audit_trace(out, b)


def test_ce2_pending_queue_never_blocks_committed_work_and_reservation_modes():
    """§1 CE2 & §2.2: Unaffordable head item (cost 5) must not block committed item (cost 2)."""
    rows = [{"candidate_id": "0", "label": 0}, {"candidate_id": "1", "label": 1}]
    s0 = [
        {"candidate_id": "0", "tier": "t", "prob_true": 0.1, "prompt_tokens": 5},
        {"candidate_id": "1", "tier": "t", "prob_true": 0.95, "prompt_tokens": 2},
    ]
    # Multi/low-confidence triggers full expansion: item "0" (cost 5) queued before item "1" (cost 2)
    groups = [
        {
            "tier": "t",
            "structure": "S2",
            "group_key": "g0",
            "member_item_ids": ["0", "1"],
            "choice_probs": [0.10, 0.20, 0.20, 0.50],
            "prompt_tokens": 1,
        }
    ]
    b, _ = load_custom_bundle(rows, s0, groups, rates={"t": 1e6})

    for ws in (1, 2):
        out = run(QueryContract(budget=3.0, wave_size=ws), StaticGroups("t", "S2", 2), b)
        assert out.cost == 3.0, f"wave_size={ws} failed to execute committed item"
        assert out.returned == ("1",)
        assert len(out.pending) == 1
        assert out.unverified_reasons == (("0", "insufficient balance"),)
        assert out.traces[-1].settled.committed == 0.0
        audit_trace(out, b)

    # cover_max_branch requires 1 + (5 + 2) = 8; under budget=7 it refuses to dispatch S2
    strict = run(
        QueryContract(budget=7.0),
        StaticGroups("t", "S2", 2),
        b,
        reservation_mode="cover_max_branch",
    )
    assert strict.cost == 0.0 and strict.stop_reason == "budget exhausted"
    strict_ok = run(
        QueryContract(budget=8.0),
        StaticGroups("t", "S2", 2),
        b,
        reservation_mode="cover_max_branch",
    )
    assert strict_ok.cost == 8.0 and strict_ok.returned == ("1",) and not strict_ok.pending

    # Verification order options on uncommitted best_effort items
    rows3 = [
        {"candidate_id": "0", "label": 0, "prior": 0.10},
        {"candidate_id": "1", "label": 1, "prior": 0.50},
    ]
    b3, _ = load_custom_bundle(rows3, s0, groups, rates={"t": 1e6})
    be = run(
        QueryContract(budget=3.0, wave_size=1),
        StaticGroups("t", "S2", 2),
        b3,
        reservation_mode="best_effort",
        verification_order="gain_per_cost",
    )
    assert be.cost == 3.0 and be.returned == ("1",)


def test_ce2_same_wave_groups_preserve_isolated_commitments_and_overspend_release():
    """Sibling groups in the same wave cannot steal each other's locked followup; overspend logs unfulfilled."""
    rows = [{"candidate_id": str(i), "label": int(i in (1, 2))} for i in range(4)]
    tokens = (3, 2, 1, 1)
    s0 = [
        {
            "candidate_id": str(i),
            "tier": "t",
            "prob_true": 0.9 if i in (1, 2) else 0.1,
            "prompt_tokens": tokens[i],
        }
        for i in range(4)
    ]
    groups = [
        {
            "tier": "t",
            "structure": "S2",
            "group_key": "g1",
            "member_item_ids": ["0", "1"],
            "choice_probs": [0.1, 0.2, 0.2, 0.5],
            "prompt_tokens": 1,
        },
        {
            "tier": "t",
            "structure": "S2",
            "group_key": "g2",
            "member_item_ids": ["2", "3"],
            "choice_probs": [0.02, 0.96, 0.01, 0.01],
            "prompt_tokens": 1,
        },
    ]
    b, _ = load_custom_bundle(rows, s0, groups, rates={"t": 1e6})
    # g1 reserves 1 + min(3,2)=3; g2 reserves 1 + min(1,1)=2; total = 5.
    # g1 must lock item "1" (cost 2) without stealing g2's 1 for item "0" (cost 3)!
    out = run(QueryContract(budget=5.0, wave_size=2), StaticGroups("t", "S2", 2), b)
    assert out.cost == 5.0
    assert set(out.returned) == {"1", "2"}
    audit_trace(out, b)

    # Wave 0 expands g1 (pred S0=0.4 each, both committed=0.4+0.4=0.8, spent=1.0 on budget=3.2);
    # Wave 1 executes item "0" (pred 0.4, actual 3.0 -> spent=4.0 > 3.2), making committed item "1" unfulfillable!
    b_g1, _ = load_custom_bundle(rows[:2], s0[:2], groups[:1], rates={"t": 1e6})
    over_g1 = run(
        QueryContract(budget=3.2, wave_size=1),
        StaticGroups("t", "S2", 2),
        b_g1,
        curves={("t", "S2"): lambda _tok: 1.0, ("t", "S0"): lambda _tok: 0.4},
    )
    assert len(over_g1.unfulfilled) == 1
    assert over_g1.unfulfilled[0].candidate_id == "1"
    assert over_g1.unfulfilled[0].reason == "prediction overspend"
    assert over_g1.unverified_reasons == (("1", "prediction overspend"),)
    assert over_g1.traces[-1].settled.committed == 0.0
    audit_trace(
        over_g1,
        b_g1,
        curves={("t", "S2"): lambda _tok: 1.0, ("t", "S0"): lambda _tok: 0.4},
    )


def test_ce3_incomplete_reference_rejected_and_missing_reference_not_feasible():
    """§1 CE3: Incomplete S0 reference (0 or 1 of 2 items) must be rejected; None reference -> feasible=None."""
    rows = [{"candidate_id": "0", "label": 1}, {"candidate_id": "1", "label": 1}]
    s0 = [
        {"candidate_id": "0", "tier": "t", "prob_true": 0.9, "prompt_tokens": 2},
        {"candidate_id": "1", "tier": "t", "prob_true": 0.9, "prompt_tokens": 2},
    ]
    b, y = load_custom_bundle(rows, s0, rates={"t": 1e6})
    q = QueryContract(budget=0.0, epsilon=0.0, reference="t")
    empty_trial = run(q, StaticS0("t"), b, forecast=Plan("empty", 0.0, paired_delta=0.0))
    assert empty_trial.returned == ()

    # Missing reference cannot mark an epsilon-constrained run as feasible
    m_missing = evaluate(empty_trial, y)
    assert (
        m_missing.paired_delta is None
        and m_missing.utility_gap is None
        and m_missing.feasible is None
    )

    # Reference completing 0 items or 1 item must be rejected
    ref_0 = run(QueryContract(budget=0.0), StaticS0("t"), b)
    ref_1 = run(QueryContract(budget=2.0), StaticS0("t"), b)
    ref_2 = run(QueryContract(), StaticS0("t"), b)
    with pytest.raises(ValueError, match="incomplete reference"):
        evaluate(empty_trial, y, reference=ref_0)
    with pytest.raises(ValueError, match="incomplete reference"):
        evaluate(empty_trial, y, reference=ref_1)

    # Complete reference gives exact paired_delta = -4.0 and feasible = False
    m_full = evaluate(empty_trial, y, reference=ref_2)
    assert m_full.paired_delta == -4.0
    assert m_full.utility_gap == 4.0
    assert m_full.feasible is False


def test_ce4_length_complexity_partition_ignores_unrelated_bm25_edges():
    """§1 CE4: LengthComplexityPartition must ignore bm25 bucket_specs on synthetic & real dev tasks."""
    rows = [
        {
            "candidate_id": str(i),
            "label": 0,
            "bm25": 0.1 * i,
            "total_char_len": 100 * (i + 1),
            "constraint_cnt": i % 3,
        }
        for i in range(12)
    ]
    s0 = [
        {"candidate_id": str(i), "tier": "t", "prob_true": 0.2, "prompt_tokens": 1}
        for i in range(12)
    ]
    b_clean, _ = load_custom_bundle(
        rows, s0, rates={"t": 1e6}, feature_columns=("bm25", "total_char_len", "constraint_cnt")
    )
    b_bm25, _ = load_custom_bundle(
        rows,
        s0,
        rates={"t": 1e6},
        feature_columns=("bm25", "total_char_len", "constraint_cnt"),
        bucket_specs=(("bm25", False, 4, False, (0.2, 0.5, 0.8)),),
    )
    from system.catalog import Catalog

    part = LengthComplexityPartition()
    assert part.feature == "__length_complexity__"
    p_clean = part.partition(
        b_clean.candidates,
        {c.candidate_id: dict(c.features) for c in b_clean.candidates},
        Catalog(b_clean.actions),
    )
    p_bm25 = part.partition(
        b_bm25.candidates,
        {c.candidate_id: dict(c.features) for c in b_bm25.candidates},
        Catalog(b_bm25.actions, bucket_specs=b_bm25.bucket_specs),
    )
    assert p_clean == p_bm25 and len(p_bm25) == 4

    if (ROOT / "e17-operator-structure/protocol.json").exists():
        expected_bins = {
            "biodex_reaction": [3119, 3129, 3126, 3126],
            "fever_supports": [1654, 1678, 1656, 1678],
            "enron_entity": [125, 125, 125, 125],
        }
        for task, sizes in expected_bins.items():
            dev_b, _ = load_e16_e17_bundle(task, tiers=["tdec_2b"], calibrate=False)
            cat = Catalog(dev_b.actions, bucket_specs=dev_b.bucket_specs)
            buckets = part.partition(
                dev_b.candidates, {c.candidate_id: dict(c.features) for c in dev_b.candidates}, cat
            )
            assert [len(v) for v in buckets.values()] == sizes


def test_ce5_tight_budget_translation_invariance_and_immediate_stop():
    """§1 CE5 & §3.1: Shifting plan utilities and stop_utility together keeps choice invariant."""
    rows = [{"candidate_id": str(i), "label": 1} for i in range(3)]
    s0 = [
        {"candidate_id": str(i), "tier": tier, "prob_true": 0.9, "prompt_tokens": cost}
        for tier, cost in (("low", 1), ("high", 2))
        for i in range(3)
    ]
    b, _ = load_custom_bundle(rows, s0, rates={"low": 1e6, "high": 1e6})
    q = QueryContract(budget=2.0, wave_size=1)

    for shift in (0.0, 10.0, -25.0, 1000.0):
        pol = AdaptiveWaveJoint(
            (
                Option("low", utility=1.0 + shift),
                Option("high", utility=3.0 + shift),
            ),
            stop_utility=0.0 + shift,
        )
        out = run(q, pol, b)
        assert [a.tier for a in _actions(out)] == ["high"], f"flipped at shift={shift}"
        assert out.cost == 2.0

    # Immediate stop wins when no continuation beats stop_utility
    no_gain = run(
        q,
        AdaptiveWaveJoint(
            (Option("low", utility=9.5), Option("high", utility=10.0)),
            stop_utility=10.0,
        ),
        b,
    )
    assert no_gain.cost == 0.0 and no_gain.stop_reason == "no positive gain"
    assert not _actions(no_gain)
    audit_trace(no_gain, b)


# ---------------------------------------------------------------------------
# §4.1 Policy-Independent Trace Invariant Auditor (Valid & Tampered Traces)
# ---------------------------------------------------------------------------


def test_independent_trace_auditor_catches_tampered_traces(tmp_path):
    rows = [{"candidate_id": "0", "label": 1}, {"candidate_id": "1", "label": 0}]
    s0 = [
        {"candidate_id": "0", "tier": "t", "prob_true": 0.9, "prompt_tokens": 2},
        {"candidate_id": "1", "tier": "t", "prob_true": 0.1, "prompt_tokens": 2},
    ]
    groups = [
        {
            "tier": "t",
            "structure": "S2",
            "group_key": "g0",
            "member_item_ids": ["0", "1"],
            "choice_probs": [0.02, 0.96, 0.01, 0.01],
            "prompt_tokens": 1,
        }
    ]
    b, _ = load_custom_bundle(rows, s0, groups, rates={"t": 1e6})
    valid = run(QueryContract(budget=5.0), StaticGroups("t", "S2", 2), b)
    path = tmp_path / "trace.json"
    export_trace(valid, path)
    rep = audit_trace(path, b)
    assert rep.waves == 2 and rep.dispatched_calls == 2 and rep.actual_settled_total == 3.0

    import json

    base_doc = json.loads(path.read_text())

    # Tamper 1: return an unverified S2 candidate directly in wave 0
    t1 = deepcopy(base_doc)
    t1["traces"][0]["returned"] = ["0"]
    with pytest.raises(ValueError, match="ineligible|without S0"):
        audit_trace(t1, b)

    # Tamper 2: group closure overwrites an already-paid S0 decision
    s0_run = run(QueryContract(), StaticS0("t"), b)
    export_trace(s0_run, path)
    s0_doc = json.loads(path.read_text())
    t2 = deepcopy(s0_doc)
    t2["traces"][0]["updates"].append(
        {
            "candidate_id": "0",
            "probability": 0.0,
            "source": "S2:closed",
            "dependencies": [t2["traces"][0]["dispatched"][0]["key"]],
            "eligible": False,
            "triggered_by": [],
        }
    )
    with pytest.raises(ValueError, match="overwrote direct S0"):
        audit_trace(t2, b)

    # Tamper 3: under-report final cost
    t3 = deepcopy(base_doc)
    t3["cost"] = 1.0
    with pytest.raises(ValueError, match="final outcome cost"):
        audit_trace(t3, b)

    # Tamper 4: stop with "budget exhausted" while an affordable pending action remains
    t4 = deepcopy(base_doc)
    t4["stop_reason"] = "budget exhausted"
    t4["pending"] = [b.actions[1].key]  # S0("1") costs 2 <= remaining (5 - 3 = 2)
    with pytest.raises(ValueError, match="affordable"):
        audit_trace(t4, b)

    # Tamper 5: missing required field
    t5 = deepcopy(base_doc)
    del t5["traces"][0]["reserved"]
    with pytest.raises(ValueError, match="missing required fields"):
        audit_trace(t5, b)

    if (ROOT / "e17-operator-structure/protocol.json").exists():
        b64, _ = load_e16_e17_bundle("semceb_Q064", tiers=["tdec_2b"])
        s4_out = run(QueryContract(), StaticScore("tdec_2b"), b64, admissions={"S4": "1d"})
        r64 = audit_trace(s4_out, b64)
        assert r64.distinct_s4_entities == 30


# ---------------------------------------------------------------------------
# §4.2 Seven Seeded Property-Based Invariance Checks
# ---------------------------------------------------------------------------


def _make_random_instance(seed: int, n_groups: int = 3):
    rng = np.random.default_rng(seed)
    n = 2 * n_groups
    rows = [
        {
            "candidate_id": f"c{i}",
            "label": int(rng.integers(0, 2)),
            "prior": float(rng.uniform(0.05, 0.95)),
            "f_main": float(rng.uniform(0.0, 10.0)),
            "f_noise": float(rng.uniform(0.0, 100.0)),
            "total_char_len": float(rng.integers(100, 2000)),
            "constraint_cnt": float(rng.integers(0, 4)),
        }
        for i in range(n)
    ]
    s0 = []
    groups = []
    for tier, mult in (("low", 1), ("high", 2)):
        for i in range(n):
            s0.append(
                {
                    "candidate_id": f"c{i}",
                    "tier": tier,
                    "prob_true": float(rng.uniform(0.01, 0.99)),
                    "prompt_tokens": int(rng.integers(2, 7)) * mult,
                }
            )
        for g in range(n_groups):
            raw = rng.dirichlet([2.0, 1.0, 1.0, 0.5])
            groups.append(
                {
                    "tier": tier,
                    "structure": "S2",
                    "group_key": f"g{g}",
                    "member_item_ids": [f"c{2 * g}", f"c{2 * g + 1}"],
                    "choice_probs": [float(x) for x in raw / raw.sum()],
                    "prompt_tokens": int(rng.integers(1, 4)) * mult,
                }
            )
    rates = {"low": 1e6, "high": 1.2e6}
    return rows, s0, groups, rates, rng


@pytest.mark.parametrize("seed", range(101, 113))
def test_prop1_utility_translation_invariance(seed: int):
    rows, s0, groups, rates, rng = _make_random_instance(seed)
    b, _ = load_custom_bundle(rows, s0, groups, rates=rates, feature_columns=("f_main",))
    u_low, u_high, u_s2 = rng.uniform(-5.0, 15.0, size=3)
    u_stop = float(rng.uniform(-10.0, 5.0))
    budget = float(rng.uniform(3.0, 20.0))
    shift = float(rng.uniform(-200.0, 200.0))

    def make_pol(delta):
        return AdaptiveWaveJoint(
            (
                Option("low", "S0", utility=float(u_low + delta)),
                Option("high", "S0", utility=float(u_high + delta)),
                Option("low", "S2", 2, utility=float(u_s2 + delta)),
            ),
            stop_utility=float(u_stop + delta),
        )

    q = QueryContract(budget=budget, wave_size=2)
    r0 = run(q, make_pol(0.0), b)
    r1 = run(q, make_pol(shift), b)
    assert [a.key for a in _actions(r0)] == [a.key for a in _actions(r1)], f"seed={seed}"
    assert r0.returned == r1.returned and r0.stop_reason == r1.stop_reason
    audit_trace(r0, b)


@pytest.mark.parametrize("seed", range(201, 213))
def test_prop2_cost_and_budget_unit_scaling_invariance(seed: int):
    rows, s0, groups, rates, rng = _make_random_instance(seed)
    scale = float(rng.uniform(0.05, 50.0))
    budget = float(rng.uniform(4.0, 25.0))
    b1, _ = load_custom_bundle(rows, s0, groups, rates=rates)
    b2, _ = load_custom_bundle(rows, s0, groups, rates={k: v * scale for k, v in rates.items()})
    pol = AdaptiveWaveJoint(
        (
            Option("low", "S0", utility=3.0),
            Option("low", "S2", 2, utility=5.0),
            Option("high", "S0", utility=8.0),
        ),
        stop_utility=0.0,
    )
    r1 = run(QueryContract(budget=budget, wave_size=2), pol, b1)
    r2 = run(QueryContract(budget=budget * scale, wave_size=2), pol, b2)
    assert [a.key for a in _actions(r1)] == [a.key for a in _actions(r2)], f"seed={seed}"
    assert r1.returned == r2.returned
    assert r2.cost == pytest.approx(r1.cost * scale, rel=1e-9)


@pytest.mark.parametrize("seed", range(301, 313))
def test_prop3_hidden_labels_and_undispatched_scores_invariance(seed: int):
    rows, s0, groups, rates, rng = _make_random_instance(seed)
    b1, _ = load_custom_bundle(rows, s0, groups, rates=rates)
    q = QueryContract(budget=float(rng.uniform(3.0, 12.0)), wave_size=1)
    pol = StaticGroups("low", "S2", 2)
    r1 = run(q, pol, b1)
    used_keys = {a.key for a in _actions(r1)}

    # Flip all ground-truth labels and scramble every undispatched action's probabilities
    rows_mut = [dict(r, label=1 - r["label"]) for r in rows]
    b_tmp, _ = load_custom_bundle(rows_mut, deepcopy(s0), deepcopy(groups), rates=rates)
    mut_obs = []
    for obs in b_tmp.observations:
        if obs.key in used_keys:
            mut_obs.append(obs)
        else:
            k = len(obs.probabilities)
            v = rng.dirichlet(np.ones(k))
            mut_obs.append(replace(obs, probabilities=tuple(float(x) for x in v / v.sum())))
    b2 = replace(b_tmp, observations=tuple(mut_obs))
    r2 = run(q, pol, b2)
    assert [a.key for a in _actions(r1)] == [a.key for a in _actions(r2)], f"seed={seed}"
    assert r1.returned == r2.returned and r1.cost == pytest.approx(r2.cost)


@pytest.mark.parametrize("seed", range(401, 413))
def test_prop4_unrelated_frozen_bucket_specs_invariance(seed: int):
    rows, s0, groups, rates, rng = _make_random_instance(seed, n_groups=6)
    cols = ("f_main", "f_noise", "total_char_len", "constraint_cnt")
    b1, _ = load_custom_bundle(rows, s0, groups, rates=rates, feature_columns=cols)
    noise_edges = tuple(sorted(float(x) for x in rng.uniform(0.0, 100.0, size=3)))
    b2, _ = load_custom_bundle(
        rows,
        s0,
        groups,
        rates=rates,
        feature_columns=cols,
        bucket_specs=(("f_noise", False, 4, False, noise_edges),),
    )
    from system.catalog import Catalog

    for part in (
        QuantilePartition("f_main", 4),
        ZeroBucketPartition("f_main", 4),
        LengthComplexityPartition(bins=4),
    ):
        p1 = part.partition(
            b1.candidates,
            {c.candidate_id: dict(c.features) for c in b1.candidates},
            Catalog(b1.actions),
        )
        p2 = part.partition(
            b2.candidates,
            {c.candidate_id: dict(c.features) for c in b2.candidates},
            Catalog(b2.actions, bucket_specs=b2.bucket_specs),
        )
        assert p1 == p2, f"seed={seed}, part={part}"


@pytest.mark.parametrize("seed", range(501, 513))
def test_prop5_unaffordable_head_never_starves_committed_work(seed: int):
    rng = np.random.default_rng(seed)
    # 4-member S2 group expanding all 4 members: 2 expensive (cost 20), 2 cheap (cost 2)
    costs = [20, 20, 2, 2]
    perm = list(rng.permutation(4))
    rows = [{"candidate_id": f"c{i}", "label": int(costs[perm[i]] == 2)} for i in range(4)]
    s0 = [
        {
            "candidate_id": f"c{i}",
            "tier": "t",
            "prob_true": 0.9 if costs[perm[i]] == 2 else 0.1,
            "prompt_tokens": costs[perm[i]],
        }
        for i in range(4)
    ]
    groups = [
        {
            "tier": "t",
            "structure": "S2",
            "group_key": "g0",
            "member_item_ids": [f"c{i}" for i in range(4)],
            "choice_probs": [0.05, 0.1, 0.1, 0.1, 0.1, 0.55],
            "prompt_tokens": 1,
        }
    ]
    b, _ = load_custom_bundle(rows, s0, groups, rates={"t": 1e6})
    # Budget 5 = 1 (S2) + 2 + 2 (both cheap members); expensive members (20) must never starve them
    out = run(QueryContract(budget=5.0, wave_size=1), StaticGroups("t", "S2", 4), b)
    expected_pos = tuple(sorted(f"c{i}" for i in range(4) if costs[perm[i]] == 2))
    assert out.cost == 5.0, f"seed={seed}, perm={perm}"
    assert tuple(sorted(out.returned)) == expected_pos
    audit_trace(out, b)


@pytest.mark.parametrize("seed", range(601, 613))
def test_prop6_c_min_threshold_crossing_and_non_automatic_selection(seed: int):
    rng = np.random.default_rng(seed)
    c_grp = int(rng.integers(1, 5))
    c0_a = int(rng.integers(2, 8))
    c0_b = int(rng.integers(2, 8))
    c_min = float(c_grp + min(c0_a, c0_b))
    rows = [{"candidate_id": "a", "label": 1}, {"candidate_id": "b", "label": 0}]
    s0 = [
        {"candidate_id": "a", "tier": "t", "prob_true": 0.9, "prompt_tokens": c0_a},
        {"candidate_id": "b", "tier": "t", "prob_true": 0.1, "prompt_tokens": c0_b},
    ]
    groups = [
        {
            "tier": "t",
            "structure": "S2",
            "group_key": "g",
            "member_item_ids": ["a", "b"],
            "choice_probs": [0.02, 0.96, 0.01, 0.01],
            "prompt_tokens": c_grp,
        }
    ]
    b, _ = load_custom_bundle(rows, s0, groups, rates={"t": 1e6})
    from system.catalog import Catalog
    from system.layer1.partitions import SinglePartition
    from system.layer3.state import ControllerState

    cat = Catalog(b.actions, rates=b.rates)
    s2_act = next(a for a in b.actions if a.kind == "S2")
    feas = ActionFeasibility()
    q = QueryContract()
    items = {c.candidate_id: c for c in b.candidates}
    st = ControllerState(items, SinglePartition().partition(b.candidates, {}, cat))
    assert not feas.check(s2_act, st, cat, q, available=c_min - 1e-4).feasible
    assert feas.check(s2_act, st, cat, q, available=c_min).feasible
    assert feas.check(s2_act, st, cat, q, available=c_min + 1.0).feasible

    # Passing C_min admission does NOT guarantee selection when S0 has higher predicted utility
    pol = AdaptiveWaveJoint(
        (Option("t", "S0", utility=100.0), Option("t", "S2", 2, utility=1.0)),
        stop_utility=0.0,
    )
    chosen = run(QueryContract(budget=c_min + c0_a + c0_b), pol, b)
    assert all(a.kind == "S0" for a in _actions(chosen))


@pytest.mark.parametrize("seed", range(701, 713))
def test_prop7_identical_return_sets_yield_zero_paired_delta(seed: int):
    rng = np.random.default_rng(seed)
    n = 8
    labels = {f"c{i}": (None if i == 0 else int(rng.integers(0, 2))) for i in range(n)}
    # Pick a subset containing only known- or unknown-labeled items identically on both sides
    chosen = tuple(sorted(f"c{i}" for i in range(n) if rng.uniform() < 0.4))
    for w in OBJECTIVES.values():
        limit = int(rng.integers(len(chosen), n + 1))
        q = QueryContract(limit=limit, weights=w, epsilon=0.0)
        assert paired_difference(chosen, chosen, labels, w) == 0.0
        plan = estimate_plan("same", 1.0, q, chosen, {}, reference=chosen)
        assert plan.paired_delta == 0.0 and plan.utility is None
