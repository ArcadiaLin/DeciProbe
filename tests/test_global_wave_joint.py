"""Round-2 regression tests for GlobalWaveJoint, pending bypass, valuation, and isolation."""

import json
from copy import deepcopy
from math import fsum

import pytest

from eval import load_custom_bundle
from system.contracts import Observation, Plan, QueryContract, ReplayBundle
from system.layer1.partitions import QuantilePartition, SparseClusterPartition
from system.layer3.policies import AdaptiveWaveJoint, GlobalWaveJoint, Option, StaticGroups
from system.layer3.valuation import PointwiseVOI
from system.runner import export_trace, registry, run
from system.trace_audit import audit_trace


def _dispatched_actions(outcome):
    return [a for w in outcome.traces for a in w.dispatched]


class _FixedTwoBucketPartition:
    def __init__(self, mapping: dict[str, tuple[str, ...]]):
        self.mapping = mapping

    def partition(self, _candidates, _features, _catalog):
        return dict(self.mapping)


def test_two_buckets_7_1_under_budget_2_skips_expensive_first_bucket():
    """Bucket 0 costs 7 (> budget 2), Bucket 1 costs 1 (<= budget 2): GlobalWaveJoint skips b0 and judges b1."""
    rows = [
        {"candidate_id": "0", "label": 1, "feature": 0.0},
        {"candidate_id": "1", "label": 1, "feature": 10.0},
    ]
    s0 = [
        {"candidate_id": "0", "tier": "t", "prob_true": 0.9, "prompt_tokens": 7},
        {"candidate_id": "1", "tier": "t", "prob_true": 0.9, "prompt_tokens": 1},
    ]
    b, _ = load_custom_bundle(rows, s0, rates={"t": 1e6}, feature_columns=("feature",))
    part = _FixedTwoBucketPartition({"b0": ("0",), "b1": ("1",)})
    q = QueryContract(budget=2.0, wave_size=2)

    # Local AdaptiveWaveJoint inspects only the first active bucket ("b0") and stalls at cost 0
    local_out = run(q, AdaptiveWaveJoint((Option("t"),)), b, partitioner=part)
    assert local_out.cost == 0.0 and local_out.returned == ()
    assert local_out.stop_reason == "budget exhausted"

    # GlobalWaveJoint finds feasible "b1" across all three scheduling modes
    for sched in ("sequential", "round_robin", "gain_over_cost"):
        out = run(q, GlobalWaveJoint((Option("t"),), schedule=sched), b, partitioner=part)
        assert out.cost == 1.0, f"failed under schedule={sched}"
        assert out.returned == ("1",)
        assert out.stop_reason == "budget exhausted"
        assert [a.members[0] for a in _dispatched_actions(out)] == ["1"]
        audit_trace(out, b)


def test_s2_expensive_unique_witness_uncommitted_skip_continues_and_never_reports_complete(
    tmp_path,
):
    """S2 hits unique witness '0' (cost 5) with remaining budget 2; skips uncommitted pending to judge '2' (cost 2)."""
    rows = [
        {"candidate_id": "0", "label": 1},
        {"candidate_id": "1", "label": 0},
        {"candidate_id": "2", "label": 1},
    ]
    # Group g0=("0", "1") costs 1, min followup is "1" (cost 1) -> C_min = 1 + 1 = 2 <= budget 3.
    # S2 observation selects unique witness index 0 ("0", cost 5 > remaining budget 2).
    # Candidate "2" in bucket b1 costs 2 <= remaining budget 2 and must still be judged!
    s0 = [
        {"candidate_id": "0", "tier": "t", "prob_true": 0.95, "prompt_tokens": 5},
        {"candidate_id": "1", "tier": "t", "prob_true": 0.05, "prompt_tokens": 1},
        {"candidate_id": "2", "tier": "t", "prob_true": 0.92, "prompt_tokens": 2},
    ]
    groups = [
        {
            "tier": "t",
            "structure": "S2",
            "group_key": "g0",
            "member_item_ids": ["0", "1"],
            "choice_probs": [0.01, 0.97, 0.01, 0.01],
            "prompt_tokens": 1,
        }
    ]
    b, _ = load_custom_bundle(rows, s0, groups, rates={"t": 1e6})
    part = _FixedTwoBucketPartition({"b0": ("0", "1"), "b1": ("2",)})

    for policy in (
        GlobalWaveJoint((Option("t", "S2", 2), Option("t", "S0")), schedule="sequential"),
        StaticGroups("t", "S2", 2),
    ):
        out = run(QueryContract(budget=3.0, wave_size=1), policy, b, partitioner=part)
        assert out.cost == 3.0
        assert out.returned == ("2",)
        assert "0" not in out.returned
        dec_map = {d.candidate_id: d for d in out.decisions}
        assert dec_map["0"].source == "S2:pending" and dec_map["0"].eligible is False
        assert dec_map["1"].source == "S2:closed" and dec_map["1"].eligible is False
        assert dec_map["2"].source == "S0" and dec_map["2"].eligible is True
        assert len(out.pending) == 1
        assert out.unverified_reasons == (("0", "insufficient balance"),)
        assert out.stop_reason == "budget exhausted"
        audit_trace(out, b)

    # Tampering stop_reason to 'complete' while pending remains non-empty must be rejected by audit_trace
    p_json = tmp_path / "pending_bypass.json"
    export_trace(out, p_json)
    doc = json.loads(p_json.read_text())
    tampered = deepcopy(doc)
    tampered["stop_reason"] = "complete"
    with pytest.raises(ValueError, match="unresolved pending verifications"):
        audit_trace(tampered, b)


def test_global_round_robin_rotates_across_buckets_and_records_multi_bucket_alternatives():
    """Round-robin rotates bucket-by-bucket across waves and skips unaffordable/finished buckets."""
    rows = [{"candidate_id": str(i), "label": 1} for i in range(5)]
    # b0: "0", "1" (cost 1 each); b1: "2" (cost 9, unaffordable under budget 4); b2: "3", "4" (cost 1 each)
    costs = {"0": 1, "1": 1, "2": 9, "3": 1, "4": 1}
    s0 = [
        {"candidate_id": cid, "tier": "t", "prob_true": 0.9, "prompt_tokens": costs[cid]}
        for cid in costs
    ]
    b, _ = load_custom_bundle(rows, s0, rates={"t": 1e6})
    part = _FixedTwoBucketPartition({"b0": ("0", "1"), "b1": ("2",), "b2": ("3", "4")})

    out = run(
        QueryContract(budget=4.0, wave_size=1),
        GlobalWaveJoint((Option("t"),), schedule="round_robin"),
        b,
        partitioner=part,
    )
    # Wave 0 -> b0 ("0"), Wave 1 -> skips b1, picks b2 ("3"), Wave 2 -> b0 ("1"), Wave 3 -> b2 ("4")
    assert [a.members[0] for a in _dispatched_actions(out)] == ["0", "3", "1", "4"]
    assert len(out.traces[0].alternatives) == 2
    assert {p.name.split("/")[0] for p in out.traces[0].alternatives} == {"b0", "b2"}
    assert out.cost == 4.0 and out.stop_reason == "budget exhausted"
    audit_trace(out, b)


def test_cross_bucket_gain_winner_and_pointwise_voi_single_action_dispatch():
    """Global gain/cost picks cross-bucket winner; PointwiseVOI dispatches strictly 1 action per wave & works via registry."""
    rows = [
        {"candidate_id": "0", "label": 0, "prior": 0.99},
        {"candidate_id": "1", "label": 1, "prior": 0.50},
        {"candidate_id": "2", "label": 1, "prior": 0.50},
        {"candidate_id": "3", "label": 0, "prior": 0.01},
    ]
    # Costs: "0"->1, "1"->4 (in b0), "2"->1 (in b1, highest VOI/cost!), "3"->1 (in b1, near-zero VOI)
    tokens = {"0": 1, "1": 4, "2": 1, "3": 1}
    probs = {"0": 0.99, "1": 0.90, "2": 0.95, "3": 0.01}
    s0 = [
        {
            "candidate_id": cid,
            "tier": "t",
            "prob_true": probs[cid],
            "prompt_tokens": tokens[cid],
        }
        for cid in ("0", "1", "2", "3")
    ]
    b, _ = load_custom_bundle(rows, s0, rates={"t": 1e6})
    part = _FixedTwoBucketPartition({"b0": ("0", "1"), "b1": ("2", "3")})

    # Build GlobalWaveJoint + PointwiseVOI via runner.registry dict spec, with wave_size=4 (> 1)
    policy_spec = {
        "name": "GlobalWaveJoint",
        "options": (Option("t", "S0"),),
        "schedule": "gain_over_cost",
        "valuer": {"name": "PointwiseVOI", "signal_rates": {"t": (1.0, 0.0)}},
    }
    assert isinstance(
        registry.build({"name": "PointwiseVOI", "signal_rates": {"t": (1.0, 0.0)}}), PointwiseVOI
    )

    q = QueryContract(budget=5.5, wave_size=4, allow_prior=True)
    out = run(q, policy_spec, b, partitioner=part)
    # Even with wave_size=4 and 2 items per bucket, valuer dispatches strictly 1 action per wave!
    assert all(len(w.dispatched) == 1 for w in out.traces)
    # Under U_bal (1,1,1) & perfect info (1,0), VOI(p) = min(2p, 1-p):
    # cid "2": min(1.0, 0.5)=0.5 / cost 1 = 0.50 (Wave 0 winner, in bucket b1!)
    # cid "1": min(1.0, 0.5)=0.5 / cost 4 = 0.125 (Wave 1 winner, in bucket b0!)
    # cid "0": min(1.98, 0.01)=0.01 / cost 1 = 0.01, but remaining budget after 1+4=5 is 0.5 < 1 -> budget exhausted!
    assert [a.members[0] for a in _dispatched_actions(out)] == ["2", "1"]
    assert out.cost == 5.0 and out.stop_reason == "budget exhausted"
    audit_trace(out, b)

    # When noisy signal gives 0 VOI on boundary-distant priors (0.99 and 0.01), stops with 'no positive gain'
    rows_confident = [
        {"candidate_id": "0", "label": 1, "prior": 0.99},
        {"candidate_id": "1", "label": 0, "prior": 0.01},
    ]
    b_conf, _ = load_custom_bundle(rows_confident, s0[:2], rates={"t": 1e6})
    no_voi = run(
        QueryContract(budget=10.0, wave_size=2, allow_prior=True),
        GlobalWaveJoint(
            (Option("t", "S0"),),
            valuer=PointwiseVOI({"t": (0.6, 0.4)}),
        ),
        b_conf,
        partitioner=_FixedTwoBucketPartition({"b0": ("0",), "b1": ("1",)}),
    )
    assert no_voi.cost == 0.0 and no_voi.stop_reason == "no positive gain"
    audit_trace(no_voi, b_conf)


def test_mixed_step_gain_and_utility_and_missing_valuation_handling():
    """Both AdaptiveWaveJoint and GlobalWaveJoint handle mixed step_gain + utility and missing valuations properly."""
    rows = [{"candidate_id": "0", "label": 1}, {"candidate_id": "1", "label": 1}]
    s0 = [
        {"candidate_id": cid, "tier": tier, "prob_true": 0.9, "prompt_tokens": cost}
        for tier, cost in (("t", 1), ("u", 2))
        for cid in ("0", "1")
    ]
    b, _ = load_custom_bundle(rows, s0, rates={"t": 1e6, "u": 1e6})
    q = QueryContract(budget=2.0, wave_size=1)

    for cls in (AdaptiveWaveJoint, GlobalWaveJoint):
        # 1. step_gain <= 0 on tier 't' MUST NOT trigger 'no positive gain' when tier 'u' has utility > stop_utility
        mixed_ok = run(
            q,
            cls(
                (Option("t", step_gain=0.0, step_cost=1.0), Option("u", utility=6.0)),
                stop_utility=0.0,
            ),
            b,
        )
        assert [a.tier for a in _dispatched_actions(mixed_ok)] == ["u"]
        assert mixed_ok.cost == 2.0

        # 2. Positive step_gain and positive continuation utility compete directly by gain/cost
        mixed_compete = run(
            q,
            cls(
                (
                    Option("t", step_gain=5.0, step_cost=1.0),  # ratio 5.0
                    Option("u", utility=6.0),  # total cost 4 -> ratio 6/4 = 1.5
                ),
                stop_utility=0.0,
            ),
            b,
        )
        assert _dispatched_actions(mixed_compete)[0].tier == "t"

        # 3. Missing valuation alongside a valued option MUST report 'unknown utility' (never fabricate 0 or +gain)
        for valued_opt in (Option("t", step_gain=0.0, step_cost=1.0), Option("t", utility=5.0)):
            missing = run(q, cls((valued_opt, Option("u")), stop_utility=0.0), b)
            assert missing.cost == 0.0
            assert missing.stop_reason == "unknown utility"
            assert missing.predicted_feasible is None
            assert not _dispatched_actions(missing)

    # 4. Valuer returning None (e.g. missing prior or unsupported tier) reports 'unknown utility'
    rows_no_prior = [{"candidate_id": "0", "label": 1, "prior": None}]
    b_np, _ = load_custom_bundle(rows_no_prior, s0[:1], rates={"t": 1e6})
    miss_voi = run(
        QueryContract(budget=5.0),
        GlobalWaveJoint((Option("t"),), valuer=PointwiseVOI({"t": (1.0, 0.0)})),
        b_np,
    )
    assert miss_voi.cost == 0.0 and miss_voi.stop_reason == "unknown utility"
    assert miss_voi.predicted_feasible is None


def test_multi_bucket_floor_constraints_and_explicit_estimate_global_forecaster():
    """GlobalWaveJoint defaults to unknown on multi-bucket floors unless estimate_global supplies whole-query Plan; Adaptive baseline preserved."""
    rows = [{"candidate_id": "0", "label": 1}, {"candidate_id": "1", "label": 1}]
    s0 = [
        {"candidate_id": "0", "tier": "t", "prob_true": 0.9, "prompt_tokens": 2},
        {"candidate_id": "1", "tier": "t", "prob_true": 0.9, "prompt_tokens": 2},
        {"candidate_id": "0", "tier": "u", "prob_true": 0.95, "prompt_tokens": 3},
        {"candidate_id": "1", "tier": "u", "prob_true": 0.95, "prompt_tokens": 3},
    ]
    b, _ = load_custom_bundle(rows, s0, rates={"t": 1e6, "u": 1e6})
    two_buckets = _FixedTwoBucketPartition({"b0": ("0",), "b1": ("1",)})

    # 1. Existing AdaptiveWaveJoint multi-bucket + explicit forecast baseline behavior is preserved
    adap_out = run(
        QueryContract(budget=5.0, utility_floor=2.0),
        AdaptiveWaveJoint((Option("t", utility=4.0),)),
        b,
        partitioner=two_buckets,
    )
    assert adap_out.cost == 4.0 and adap_out.returned == ("0", "1")
    assert adap_out.predicted_feasible is True

    # 2. Without estimate_global, GlobalWaveJoint refuses to sum or masquerade local bucket forecasts
    contracts = (
        QueryContract(utility_floor=2.0),
        QueryContract(epsilon=0.5, reference="u"),
        QueryContract(budget=3.0, utility_floor=2.0),
        QueryContract(budget=3.0, epsilon=0.5, reference="u"),
    )
    for qc in contracts:
        for pol in (
            GlobalWaveJoint((Option("t", utility=10.0, paired_delta=0.0),)),
            GlobalWaveJoint(
                (Option("t"),),
                valuer=PointwiseVOI({"t": (1.0, 0.0)}),
            ),
        ):
            out = run(qc, pol, b, partitioner=two_buckets)
            assert out.cost == 0.0
            assert out.stop_reason == "unknown utility"
            assert out.predicted_feasible is None
            assert not _dispatched_actions(out)

    # 3. Explicit cross-bucket global forecaster (estimate_global) enables paired (epsilon) & dual constraints
    class _WholeQueryForecaster:
        def __init__(self, metrics_by_tier: dict[str, tuple[float, float]]):
            self.metrics_by_tier = metrics_by_tier

        def estimate_global(self, plan, opt, state, catalog, _contract):
            rem_ids = [cid for cid, d in state.decisions.items() if d.source == "prior"]
            rem_total_cost = fsum(catalog.estimate(catalog.point[opt.tier, cid]) for cid in rem_ids)
            u_val, d_val = self.metrics_by_tier[opt.tier]
            return Plan(plan.name, rem_total_cost, utility=u_val, paired_delta=d_val)

    gf = _WholeQueryForecaster({"t": (3.5, -1.0), "u": (5.0, 0.0)})
    g_pol = GlobalWaveJoint((Option("t"), Option("u")), forecaster=gf)

    # Relative paired constraint (epsilon=0.5, budget=inf): tier 't' has delta=-1.0 < -0.5, so 'u' (delta=0.0) wins
    paired_ok = run(
        QueryContract(epsilon=0.5, reference="u"),
        g_pol,
        b,
        partitioner=two_buckets,
    )
    assert {a.tier for a in _dispatched_actions(paired_ok)} == {"u"}
    assert paired_ok.cost == 6.0 and paired_ok.predicted_feasible is True
    audit_trace(paired_ok, b)

    # Dual constraint (budget=5.0, epsilon=1.0):
    # Wave 0 (avail=5): 'u' remaining cost 6 > 5, so 't' (cost 4 <= 5, delta=-1 >= -1) runs on b0 (cost 2, avail->3);
    # Wave 1 (avail=3): 'u' remaining cost on b1 is 3 <= 3 with delta=0 > -1, so per-wave re-estimation upgrades to 'u'!
    dual_eps_5 = run(
        QueryContract(budget=5.0, epsilon=1.0, reference="u"),
        g_pol,
        b,
        partitioner=two_buckets,
    )
    assert [a.tier for a in _dispatched_actions(dual_eps_5)] == ["t", "u"]
    assert dual_eps_5.cost == 5.0 and dual_eps_5.predicted_feasible is True
    audit_trace(dual_eps_5, b)

    # Dual constraint (budget=4.0, epsilon=1.0): Wave 1 has avail=2 < 3, so both waves choose 't' -> ["t", "t"], cost 4.0
    dual_eps_4 = run(
        QueryContract(budget=4.0, epsilon=1.0, reference="u"),
        g_pol,
        b,
        partitioner=two_buckets,
    )
    assert [a.tier for a in _dispatched_actions(dual_eps_4)] == ["t", "t"]
    assert dual_eps_4.cost == 4.0 and dual_eps_4.predicted_feasible is True
    audit_trace(dual_eps_4, b)

    # Dual constraint (budget=3.0, utility_floor=3.0): local bucket cost is 2.0 <= 3.0,
    # but whole-query remaining cost is 4.0 > 3.0 -> must reject as 'infeasible' at Wave 0!
    dual_infeasible = run(
        QueryContract(budget=3.0, utility_floor=3.0),
        g_pol,
        b,
        partitioner=two_buckets,
    )
    assert dual_infeasible.cost == 0.0
    assert dual_infeasible.stop_reason == "infeasible"
    assert dual_infeasible.predicted_feasible is False
    assert not _dispatched_actions(dual_infeasible)

    # Returning None from estimate_global leaves global feasibility unknown rather than infeasible
    class _UnknownGlobalForecaster:
        def estimate_global(self, _plan, _opt, _state, _catalog, _contract):
            return None

    unk_global = run(
        QueryContract(budget=5.0, utility_floor=3.0),
        GlobalWaveJoint((Option("t"),), forecaster=_UnknownGlobalForecaster()),
        b,
        partitioner=two_buckets,
    )
    assert unk_global.cost == 0.0
    assert unk_global.stop_reason == "unknown utility"
    assert unk_global.predicted_feasible is None


def test_same_wave_gate_thresholds_do_not_bleed_across_options_or_buckets():
    """Thresholds are committed to state.memory['thresholds'] only after winning (bucket, option) is chosen."""
    rows = [
        {"candidate_id": "0", "label": 0, "feature": 0.0},
        {"candidate_id": "1", "label": 0, "feature": 0.0},
        {"candidate_id": "2", "label": 0, "feature": 10.0},
        {"candidate_id": "3", "label": 0, "feature": 10.0},
    ]
    s0 = [
        {"candidate_id": str(i), "tier": t, "prob_true": 0.1, "prompt_tokens": 2}
        for t in ("t", "u")
        for i in range(4)
    ]
    # Group choice_probs=[0.60, 0.30, 0.05, 0.05] -> empty_prob=0.60
    # Strict threshold (0.95, 0.95) opens all members; loose threshold (0.50, 0.90) closes the group!
    groups = [
        {
            "tier": t,
            "structure": "S2",
            "group_key": f"{t}_g{g}",
            "member_item_ids": [str(2 * g), str(2 * g + 1)],
            "choice_probs": [0.60, 0.30, 0.05, 0.05],
            "prompt_tokens": 1,
        }
        for t in ("t", "u")
        for g in (0, 1)
    ]
    b, _ = load_custom_bundle(
        rows, s0, groups, rates={"t": 1e6, "u": 1e6}, feature_columns=("feature",)
    )
    part = SparseClusterPartition("feature", threshold=1.0)

    # Winning option 't' has loose threshold (0.50, 0.90) [closes group, 0 followups];
    # losing later option 'u' has strict threshold (0.95, 0.95) [would force 2 followups if leaked!].
    pol = GlobalWaveJoint(
        (
            Option("t", "S2", 2, utility=8.0, thresholds=(0.50, 0.90)),
            Option("u", "S2", 2, utility=2.0, thresholds=(0.95, 0.95)),
        ),
        stop_utility=0.0,
    )
    out = run(QueryContract(wave_size=1), pol, b, partitioner=part)
    assert all(a.tier == "t" and a.kind == "S2" for a in _dispatched_actions(out))
    assert all(w.thresholds == (0.50, 0.90) for w in out.traces)
    assert out.cost == 2.0  # 2 S2 group calls, 0 leaked S0 followups!
    audit_trace(out, b)


def test_hidden_labels_and_undispatched_scores_are_invisible_to_global_voi():
    """Mutating ground-truth labels or undispatched paid readouts cannot alter GlobalWaveJoint + PointwiseVOI."""
    rows = [
        {"candidate_id": "0", "label": 1, "prior": 0.52, "feature": 1.0},
        {"candidate_id": "1", "label": 0, "prior": 0.15, "feature": 2.0},
        {"candidate_id": "2", "label": 1, "prior": 0.48, "feature": 8.0},
        {"candidate_id": "3", "label": 0, "prior": 0.95, "feature": 9.0},
    ]
    s0 = [
        {"candidate_id": "0", "tier": "t", "prob_true": 0.91, "prompt_tokens": 1},
        {"candidate_id": "1", "tier": "t", "prob_true": 0.12, "prompt_tokens": 2},
        {"candidate_id": "2", "tier": "t", "prob_true": 0.88, "prompt_tokens": 1},
        {"candidate_id": "3", "tier": "t", "prob_true": 0.97, "prompt_tokens": 2},
    ]
    b1, _ = load_custom_bundle(rows, s0, rates={"t": 1e6}, feature_columns=("feature",))
    part = QuantilePartition("feature", 2)
    q = QueryContract(budget=2.0, wave_size=2, allow_prior=True)
    pol = GlobalWaveJoint(
        (Option("t", "S0"),),
        schedule="gain_over_cost",
        valuer=PointwiseVOI({"t": (0.9, 0.1)}),
    )
    r1 = run(q, pol, b1, partitioner=part)
    dispatched_keys = {a.key for a in _dispatched_actions(r1)}
    assert len(dispatched_keys) == 2

    # Flip all ground-truth labels AND invert probabilities of every UNDISPATCHED observation in ReplayBundle
    flipped_rows = [dict(r, label=1 - r["label"]) for r in rows]
    b_flip, _ = load_custom_bundle(flipped_rows, s0, rates={"t": 1e6}, feature_columns=("feature",))
    altered_obs = tuple(
        o
        if o.key in dispatched_keys
        else Observation(o.key, (0.999, 0.001) if o.probabilities[1] > 0.5 else (0.001, 0.999))
        for o in b_flip.observations
    )
    b2 = ReplayBundle(
        b_flip.candidates,
        b_flip.actions,
        altered_obs,
        b_flip.rates,
        b_flip.calibration,
        b_flip.provenance,
        b_flip.bucket_specs,
    )
    r2 = run(q, pol, b2, partitioner=part)
    assert [a.key for a in _dispatched_actions(r1)] == [a.key for a in _dispatched_actions(r2)]
    assert r1.returned == r2.returned and r1.cost == r2.cost
    audit_trace(r1, b1)
    audit_trace(r2, b2)
