from dataclasses import replace

import pytest

from system.catalog import Catalog
from system.contracts import ActionSpec, Candidate, QueryContract
from system.layer3.admission import MarginalAdmission
from system.layer3.state import ControllerState
from system.layer3.valuation import PointwiseVOI


def setup_state(contract, priors):
    candidates = {cid: Candidate(cid, prior) for cid, prior in priors.items()}
    state = ControllerState(candidates, {"all": tuple(candidates)})
    state.returned = MarginalAdmission().admit(state, contract)
    action = ActionSpec("lookup", "S0", "t", ("x",), 10, 5.0)
    catalog = Catalog([action], curves={("t", "S0"): lambda n: 0.2 * n})
    return action, state, catalog


def test_perfect_information_with_replacement_and_without_prior_eligibility():
    q = QueryContract(weights=(1, 1, 0), allow_prior=True)
    model = PointwiseVOI({"t": (1, 0)})
    for limit, expected in [(None, 0.10), (1, 0.18), (0, 0.0)]:
        contract = replace(q, limit=limit)
        args = setup_state(contract, {"x": 0.9, "y": 0.9})
        assert model.estimate_step(*args, contract) == pytest.approx((expected, 2))

    # A mandatory paid check can unlock admission even for a certain positive.
    q = replace(q, allow_prior=False)
    args = setup_state(q, {"x": 1.0})
    assert model.estimate_step(*args, q) == (1.0, 2.0)


@pytest.mark.parametrize("limit", [None, 1, 2])
@pytest.mark.parametrize("p", [0.05, 0.6, 0.97])
def test_binary_signal_matches_enumeration_of_posteriors(limit, p):
    q = QueryContract(limit=limit, weights=(2, 3, 1), allow_prior=True)
    action, state, catalog = setup_state(q, {"x": p, "y": 0.7, "z": 0.55})
    model = PointwiseVOI({"t": (0.8, 0.1)})
    gain, _ = model.estimate_step(action, state, catalog, q)

    def value(posterior):
        gains = [q.gain(x) for x in (posterior, 0.7, 0.55)]
        return sum(sorted((v for v in gains if v > 0), reverse=True)[:limit])

    positive = p * 0.8 + (1 - p) * 0.1
    expected = positive * value(p * 0.8 / positive)
    expected += (1 - positive) * value(p * 0.2 / (1 - positive))
    assert gain == pytest.approx(expected - value(p))


def test_missing_evidence_is_not_zero_gain():
    q = QueryContract(allow_prior=True)
    args = setup_state(q, {"x": 0.6})
    model = PointwiseVOI({"t": (0.5, 0.5)})
    assert model.estimate_step(*args, q) == pytest.approx((0, 2))
    assert model.estimate_step(*setup_state(q, {"x": None}), q) is None
    assert PointwiseVOI({}).estimate_step(*args, q) is None
    with pytest.raises(ValueError):
        PointwiseVOI({"t": (1, float("nan"))})


def test_global_pointwise_signal_pricing_and_trace(tmp_path):
    from eval import load_custom_bundle
    from system.layer1.partitions import SparseClusterPartition
    from system.runner import audit_trace, export_trace, registry, run, verify_trace

    rows = [
        {"candidate_id": "low", "prior": 0.05, "bucket": 0},
        {"candidate_id": "high", "prior": 0.65, "bucket": 1},
    ]
    points = [
        {
            "candidate_id": row["candidate_id"],
            "tier": tier,
            "prob_true": 0.99 if row["candidate_id"] == "low" else 0.85,
            "prompt_tokens": cost,
        }
        for row in rows
        for tier, cost in (("a", 1), ("b", 2))
    ]
    bundle, _ = load_custom_bundle(
        rows, points, rates={"a": 1e6, "b": 1e6}, feature_columns=("bucket",)
    )
    policy = registry.build(
        {
            "name": "GlobalWaveJoint",
            "valuer": {"name": "PointwiseVOI", "signal_rates": {"a": [0.9, 0.1], "b": [1, 0]}},
        }
    )
    # The observed scores favor low, but these are hidden before dispatch.
    part = SparseClusterPartition("bucket")
    result = run(QueryContract(budget=2, limit=1), policy, bundle, partitioner=part)
    # After high returns 0.85, even a positive signal on low at the remaining
    # affordable tier would update its prior only to 0.045 / 0.14.
    assert result.returned == ("high",)
    assert result.cost == 1
    assert result.stop_reason == "no positive gain"
    assert result.traces[0].dispatched[0].members == ("high",)
    assert result.traces[0].dispatched[0].tier == "a"
    path = tmp_path / "global.json"
    export_trace(result, path)
    audit_trace(path, bundle)
    assert verify_trace(path, policy, bundle, partitioner=part) == result
