import json

import pytest

from eval import load_custom_bundle
from system.contracts import QueryContract
from system.layer3.baselines import BandCascade, ProxyCascade, QuotaScan
from system.layer3.online import CrossPartitionPolicy, OnlineCalibrationPolicy
from system.layer3.policies import StaticS0
from system.runner import audit_trace, run


def data():
    probs = (0.96, 0.88, 0.5, 0.1, 0.05, 0.01)
    return load_custom_bundle(
        [{"candidate_id": str(i), "bm25": 5 - i, "bound": p} for i, p in enumerate(probs)],
        [
            {
                "candidate_id": str(i),
                "tier": t,
                "prompt_tokens": 1,
                "prob_true": p if t == "t" else 0.99 if i == 0 else 0.01,
            }
            for i, p in enumerate(probs)
            for t in ("t", "tdec_9b")
        ],
        feature_columns=("bm25", "bound"),
        rates={"t": 1e6, "tdec_9b": 1e6},
    )[0]


def trial(policy, **kwargs):
    b = data()
    out = run(QueryContract(limit=2, budget=12, wave_size=2), policy, b, **kwargs)
    audit_trace(out, b)
    return out


def test_cascades():
    band = trial(BandCascade("t", 0.4, 0.9))
    assert band.cost == 8 and band.returned == ("0",)
    proxy = trial(ProxyCascade("t", "bm25", 1, 4))
    assert proxy.cost == 2 and proxy.returned == ("0", "1")
    assert trial(ProxyCascade("t", "bm25", 2, 3)).cost == 0


def test_scans():
    assert trial(QuotaScan("t", "proxy")).stop_reason == "heuristic quota"
    assert trial(QuotaScan("t", "input", stopping="deterministic", upper_feature="bound")).cost == 2
    assert trial(QuotaScan("t", stopping="full")).cost == 6
    assert trial(QuotaScan("t", stopping="statistical", max_rivals=1)).cost == 6
    assert (
        trial(QuotaScan("t", stopping="statistical", max_rivals=2)).stop_reason
        == "statistical bound"
    )
    with pytest.raises(ValueError):
        QuotaScan("t", "proxy", stopping="statistical")


def test_online_prepaid_evidence_and_partition_transfer():
    p = OnlineCalibrationPolicy(StaticS0("t"), "t", sample_size=2, max_budget_fraction=0.5)
    online = trial(p)
    (rec,) = json.loads(dict(online.components)["calibration_records"])
    assert online.cost == 8 and rec["probe_cost"] == 4
    assert all(pi == pytest.approx(1 / 3) for _, pi in rec["inclusion_probs"])
    cross = trial(
        CrossPartitionPolicy(
            "t", mode="kernel", update_unjudged_priors=True, stop_when_quota_met=False
        ),
        partitioner={"name": "QuantilePartition", "bins": 2},
    )
    assert cross.cost == 6 and any(d.source == "prior" for d in cross.traces[0].updates)


def test_calibration_grid_rejects_test_and_preserves_losing_configurations():
    from dataclasses import replace

    from eval import EvalTruth
    from eval.forecast import fit_cascade

    b = data()
    y = EvalTruth({str(i): int(i == 0) for i in range(6)}, {})
    grid = [BandCascade("t", 0.4, 0.9), BandCascade("t", 0.4, 0.6), BandCascade("t", 0, 1)]
    q = QueryContract()
    with pytest.raises(ValueError, match="calibration"):
        fit_cascade(
            [(replace(b, provenance=(("split", "test"),)), y)], grid, q, epsilon=0, independent=True
        )
    chosen, rows = fit_cascade([(b, y)], grid, q, epsilon=0, independent=True)
    assert chosen == grid[0]
    assert len(rows) == 3 and not rows[1]["eligible"]
