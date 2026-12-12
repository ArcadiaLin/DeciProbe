from dataclasses import replace

import pytest

from eval import load_custom_bundle
from eval.forecast import fit_forecast
from system.contracts import QueryContract
from system.layer1.partitions import QuantilePartition
from system.layer3.baselines import ProbeSelectFreeze, TierFirstThenStructure
from system.layer3.forecast import EmpiricalVOI
from system.layer3.policies import GlobalWaveJoint, Option
from system.runner import audit_trace, run


def data(split):
    rows = [{"candidate_id": str(i), "x": i, "label": i % 2} for i in range(6)]
    points = [
        {
            "tier": t,
            "candidate_id": str(i),
            "prompt_tokens": 1 if t == "t" else 3,
            "prob_true": p if i % 2 else 1 - p,
        }
        for t, p in (("t", 0.8), ("tdec_9b", 0.99))
        for i in range(6)
    ]
    groups = [
        {
            "tier": "t",
            "structure": "S2",
            "prompt_tokens": 1,
            "group_key": str(i),
            "choice_probs": [0.12, 0.01, 0.86, 0.01],
            "member_item_ids": [str(i), str(i + 1)],
        }
        for i in range(0, 6, 2)
    ]
    b, _ = load_custom_bundle(
        rows, points, groups, rates={"t": 1e6, "tdec_9b": 1e6}, feature_columns=["x"]
    )
    return replace(b, provenance=(("split", split),))


OPTIONS = (Option("t"), Option("tdec_9b"), Option("t", "S2", 2))


def test_multi_bucket_global_continuation_and_tight_forecast():
    b = data("test")
    with pytest.raises(ValueError, match="calibration"):
        fit_forecast([b])
    f = fit_forecast([data("cal")])
    part = QuantilePartition("x", bins=3)
    policy = GlobalWaveJoint(OPTIONS, forecaster=f)
    for q in (
        QueryContract(budget=7, epsilon=10),
        QueryContract(utility_floor=-1),
        QueryContract(budget=8),
        QueryContract(budget=6, limit=2, utility_floor=-1),
    ):
        out = run(q, policy, b, partitioner=part)
        audit_trace(out, b)
        assert out.cost <= q.budget and out.traces
        if q.has_floor:
            assert out.traces[0].estimate.cost == pytest.approx(6)
            if q.epsilon is not None:
                assert out.traces[0].estimate.paired_delta == pytest.approx(-1.71)
    for policy in (
        ProbeSelectFreeze(OPTIONS, f, sample_size=1),
        TierFirstThenStructure(OPTIONS, f),
    ):
        out = run(QueryContract(budget=15), policy, b, partitioner=part)
        audit_trace(out, b)
        assert out.traces and out.cost <= 15


@pytest.mark.parametrize("mode", ["risk", "perfect", "one_step"])
def test_same_menu_action_values_and_upgrade(mode):
    b = data("test")
    f = fit_forecast([data("cal")])
    q = QueryContract(budget=18, limit=2)
    p = GlobalWaveJoint(OPTIONS, valuer=EmpiricalVOI(f, mode), upgrade_order=("t", "tdec_9b"))
    out = run(q, p, b)
    audit_trace(out, b)
    assert out.cost <= 18 and out.traces
    assert any("upgrade" in w.reason for w in out.traces)
    assert all(len(w.dispatched) == 1 for w in out.traces if w.estimate)


def test_frozen_gate_scenarios_price_only_affordable_confirmations():
    f = fit_forecast([data("cal")])
    p = GlobalWaveJoint(
        (
            Option("t", "S2", 2, thresholds=(0.9, 0.95)),
            Option("t", "S2", 2, thresholds=(0.9, 0.995)),
        ),
        valuer=EmpiricalVOI(f),
    )
    for budget, prices in [(2, {2}), (3, {2, 3})]:
        out = run(QueryContract(budget=budget), p, data("test"))
        assert {round(a.step_cost) for a in out.traces[0].alternatives} == prices
        assert out.cost <= budget


def test_shared_score_seed_is_paid_before_value_of_completed_pairs():
    b, _ = load_custom_bundle(
        [{"candidate_id": i, "entity_keys": list(i)} for i in ["ab", "ac", "bc"]],
        [
            {"candidate_id": i, "tier": "t", "prompt_tokens": 4, "prob_true": 0.99}
            for i in ["ab", "ac", "bc"]
        ],
        entities_df=[
            {
                "tier": "t",
                "entity_key": e,
                "prompt_tokens": 1,
                "probs": [float(j == k) for j in range(5)],
            }
            for k, e in enumerate("cba", 1)
        ],
        rates={"t": 1e6},
    )
    f = fit_forecast([replace(b, provenance=(("split", "cal"),))], reference="t")
    p = GlobalWaveJoint((Option("t", "S4"),), valuer=EmpiricalVOI(f), score_seed_tier="t")
    out = run(QueryContract(budget=3), p, b, admissions={"S4": "fixture"})
    audit_trace(out, b)
    assert out.cost == 3 and out.traces[0].reason == "S4 seed pilot" and len(out.returned) == 3
    assert run(QueryContract(budget=1), p, b, admissions={"S4": "fixture"}).cost == 0


def test_closure_branch_simulation_never_pays_for_virtual_support():
    b = data("test")
    f = fit_forecast([data("cal")])
    policy = GlobalWaveJoint((Option("tdec_9b"),), valuer=EmpiricalVOI(f, simulate_closure=True))
    out = run(
        QueryContract(budget=6),
        policy,
        b,
        controls={
            "closure": {
                "kind": "equivalence",
                "basis": "fixture",
                "pair_map": {"0": ["a", "b"], "1": ["b", "a"]},
            }
        },
    )
    audit_trace(out, b)
    assert out.cost == 6 and out.decisions[1].source == "closure:equivalence"
    assert out.traces[0].estimate.step_gain > out.traces[0].alternatives[-1].step_gain
