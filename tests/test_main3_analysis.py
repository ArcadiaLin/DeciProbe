"""Main 3 analysis: seed-paired SD and one BH family per sub-experiment."""

import numpy as np
import pandas as pd
import pytest

from experiments.main3.analyze import _family_bh, _paired_contrast_table


def _runs(effects):
    rows = []
    rng = np.random.default_rng(0)
    for t in range(8):
        for seed in range(5):
            noise = float(rng.normal(0, 0.5))  # shared by all arms of one (task, seed)
            for arm, shift in effects.items():
                u = noise + shift + 0.01 * t * (arm == "better")
                rows.append(
                    {
                        "task_id": f"t{t}",
                        "seed": seed,
                        "arm": arm,
                        "budget_mult": 1.0,
                        "limit_k": -1,
                        "utility_per_target_positive": u,
                        "utility_per_labeled_item": u,
                        "utility": u,
                        "cost": 1.0,
                        "quota_recall": 0.5,
                        "full_recall": 0.5,
                        "precision": 0.5,
                    }
                )
    return pd.DataFrame(rows)


def _table(df, arm):
    return _paired_contrast_table(
        df,
        arm_col="arm",
        baseline_arm="base",
        compare_arms=[arm],
        group_cols=[],
        pair_keys=["task_id", "budget_mult", "limit_k", "seed"],
        n_boot=200,
    )


def test_paired_seed_sd_removes_shared_seed_noise():
    t = _table(_runs({"base": 0.0, "better": 0.3}), "better")
    assert t["mean_seed_sd"].iloc[0] > 0.1
    assert t["mean_paired_seed_sd"].iloc[0] < 1e-9


def test_bh_family_spans_all_tables_of_a_subexperiment():
    df = _runs({"base": 0.0, "better": 0.3, "same": 0.0})
    strong, null = _family_bh([_table(df, "better"), _table(df, "same")])
    assert bool(strong["bh_significant"].iloc[0]) and not bool(null["bh_significant"].iloc[0])

    # A borderline contrast passes alone but not once it shares a family with 19 nulls.
    edge = strong.assign(p_value=0.04)
    nulls = [null.assign(p_value=0.9, ci_low=-1.0, ci_high=1.0)] * 19
    assert bool(_family_bh([edge])[0]["bh_significant"].iloc[0])
    assert not bool(_family_bh([edge, *nulls])[0]["bh_significant"].iloc[0])


def test_quota_ratio_is_paired_even_when_integer_k_collides():
    base = _runs({"base": 0, "other": 0})
    runs = []
    for ratio, k, gain in [(0.10, 5, 1), (0.25, 5, 2), (1.00, 14, 6)]:
        block = base.assign(limit_ratio=ratio, limit_k=k)
        block.loc[block.arm == "other", "utility_per_target_positive"] += gain
        runs.append(block)
    df = pd.concat(runs)
    result = _table(df, "other").iloc[0]
    assert result.delta_u_per_m == pytest.approx(3)
    assert result.mean_paired_seed_sd == pytest.approx(0)
    with pytest.raises(ValueError, match="Unpaired"):
        _table(df.iloc[1:], "other")
    with pytest.raises(pd.errors.MergeError):
        _table(pd.concat([df, df.iloc[:1]]), "other")


def test_paired_csv_requires_frozen_seeds_even_if_both_arms_drop_one(tmp_path):
    from experiments.main3.analyze import _read_paired_runs

    df = _runs({"base": 0, "other": 0}).assign(limit_ratio="exhaustive", objective="U_bal")
    path = tmp_path / "cell.csv"
    cfg = {"seeds": {"execution_seeds": list(range(5))}}
    df.to_csv(path, index=False)
    assert len(_read_paired_runs(path, cfg)) == len(df)
    df[df.seed != 4].to_csv(path, index=False)
    with pytest.raises(ValueError, match="seed"):
        _read_paired_runs(path, cfg)
