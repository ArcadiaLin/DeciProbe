"""Independent checks for the Main 1/2 length supplement."""

import numpy as np
import pandas as pd
import pytest

from eval.stats import paired_cluster_bootstrap
from experiments.main1.length_cost import OUT as COST_OUT
from experiments.main1.length_cost import summarize
from experiments.main2.length_effects import (
    BOOT,
    OUT,
    SEED,
    extremes,
    interval,
    oof,
    sensitivity,
)


def test_cost_uses_matched_sums_and_rate_ratio():
    df = pd.DataFrame(
        {
            "m": [2, 4],
            "tokens": [10, 90],
            "s0_tokens": [100, 100],
            "group_sec": [1, 5],
            "s0_sec": [2, 2],
            "shared": [20, 30],
            "member": [7, 8],
        }
    )
    s = summarize(df)
    assert (s.members, s.tok_ratio, s.raw_ratio, s.rate_ratio) == (6, 0.5, 1.5, 3)
    assert s.tok_ratio * s.rate_ratio == s.raw_ratio


def test_interval_matches_reference_cluster_resampling():
    clusters = ["b", "a", "b", "a", "a", "c"]
    delta = np.array([1.0, 2.0, 3.0, 4.0, -1.0, -2.0])
    ci = paired_cluster_bootstrap(clusters, delta, np.zeros_like(delta), n_boot=BOOT, seed=SEED)
    np.testing.assert_allclose(interval(clusters, delta), [ci.low, ci.high])
    assert np.isnan(interval(["one"], [0.0])).all()


def test_extremes_preserve_ties_and_omit_constant_features():
    d = pd.DataFrame({"shared": [1] * 4 + [2] * 3 + [3] * 4, "member": [1] * 11})
    assert not list(extremes(d, "member"))
    tails = dict(extremes(d, "shared"))
    assert len(tails["short"]) == len(tails["long"]) == 4
    assert not set(tails["short"].index) & set(tails["long"].index)


def test_cost_flip_still_requires_utility_and_strict_saving():
    d = pd.DataFrame(
        {
            "winner": ["S1", "S0", "S0"],
            "s1_ci_lo": [-0.01, -0.03, -0.01],
            "s2_ci_lo": [0, 0, 0],
            "s1_cr": [0.8, 0.8, 1],
            "s2_cr": [1.0, 1.0, 1.0],
            "s1_cr_raw": [1.1, 0.7, 1.0],
            "s2_cr_raw": [1.0, 0.9, 1.0],
        },
        index=[1, 4, 9],
    )
    assert sensitivity(d).raw.tolist() == ["S0", "S2", "S0"]


def test_oof_no_same_entity_training_or_undispatched_scores():
    d = pd.DataFrame(
        {
            "cluster": [f"q{i // 2}" for i in range(50)],
            "bucket": ["b0"] * 50,
            "m": [4] * 50,
            "delta": np.arange(50) % 3 - 1,
            "member": np.arange(50) + 1,
            "score": np.linspace(0.01, 0.99, 50),
        }
    )
    ref = oof(d, ["member"], "delta")
    d["score"] = 1 - d.score
    d.loc[1, "delta"] = 1000
    out = oof(d, ["member"], "delta")
    for key in ref:
        # Second member of q0 is never in the training set for the first.
        assert out[key][0] == pytest.approx(ref[key][0])


def test_frozen_supplement_outputs():
    if not ((COST_OUT / "manifest.json").exists() and (OUT / "manifest.json").exists()):
        pytest.skip("local supplement not generated")
    b = pd.read_csv(COST_OUT / "batches.csv")
    assert (len(b), b.n.sum(), b.full.sum()) == (1416, 173136, 1288)
    assert b.seconds.sum() == pytest.approx(11068.2061)
    costs = pd.read_csv(COST_OUT / "group_costs.csv")
    assert len(costs) == 128
    np.testing.assert_allclose(costs.tok_ratio * costs.rate_ratio, costs.raw_ratio)
    d = pd.read_csv(OUT / "rate_sensitivity.csv")
    assert d.steady.value_counts().to_dict() == {"S0": 182, "S1": 42}
    flip = d[d.steady != d.raw]
    assert len(flip) == 6 and (flip.k == 8).all() and flip.task.str.startswith("enron_").all()
    cv = pd.read_csv(OUT / "length_cv.csv")
    assert len(cv) == 384
    np.testing.assert_allclose(cv.augmented - cv.baseline, cv["diff"], atol=1e-14)
    strata = pd.read_csv(OUT / "length_strata.csv")
    assert len(strata) == 1152
    np.testing.assert_allclose(
        strata.du, (strata.avoided_fp - 2 * strata.lost_tp) / (strata.groups * strata.k)
    )
