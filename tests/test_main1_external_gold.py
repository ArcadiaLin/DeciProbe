"""Unit and artifact-consistency tests for Main 1 external human-gold re-aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.main1.external_gold import (
    DM_TIERS,
    EXT8_TASKS,
    EXT_PARTIAL_TASKS,
    filter_external_tasks,
    summarize_calibration_delta,
    summarize_external_fallback_with_winners,
    summarize_timing_external,
)


def test_filter_external_tasks_strips_semceb_and_separates_partial():
    df = pd.DataFrame(
        {
            "task": [
                "biodex_reaction",
                "esci_exact",
                "rotowire_points20",
                "enron_nonnews",
                "semceb_Q068",
                "semceb_Q023",
            ],
            "val": [1, 2, 3, 4, 5, 6],
        }
    )
    ext8 = filter_external_tasks(df, include_partial=False)
    assert ext8["task"].tolist() == ["biodex_reaction", "esci_exact"]

    ext10 = filter_external_tasks(df, include_partial=True)
    assert ext10["task"].tolist() == [
        "biodex_reaction",
        "esci_exact",
        "rotowire_points20",
        "enron_nonnews",
    ]


def test_summarize_timing_external_splits_complete8_and_partial_s4():
    timing = pd.DataFrame(
        [
            {"task": "biodex_reaction", "kind": "S1", "batch": 1, "tokens": 1000, "actual": 10.0, "estimate": 9.5},
            {"task": "enron_entity", "kind": "S2", "batch": 2, "tokens": 2000, "actual": 20.0, "estimate": 21.0},
            {"task": "rotowire_points20", "kind": "S4", "batch": 3, "tokens": 500, "actual": 5.0, "estimate": 6.0},
            {"task": "semceb_Q068", "kind": "S1", "batch": 4, "tokens": 9000, "actual": 90.0, "estimate": 10.0},
        ]
    )
    by_struct, by_task = summarize_timing_external(timing)
    assert "semceb_Q068" not in set(by_task["task"])
    all_197 = by_struct[(by_struct["scope"] == "external_all_197") & (by_struct["kind"] == "ALL")].iloc[0]
    all_160 = by_struct[(by_struct["scope"] == "external_complete8_160") & (by_struct["kind"] == "ALL")].iloc[0]
    assert int(all_197["batches"]) == 3
    assert int(all_160["batches"]) == 2
    assert all_197["bias_pct"] == pytest.approx((36.5 - 35.0) / 35.0 * 100.0)
    assert all_160["bias_pct"] == pytest.approx((30.5 - 30.0) / 30.0 * 100.0)


def test_summarize_calibration_delta_computes_exact_deltas():
    rows = []
    for task in EXT8_TASKS:
        for tier in DM_TIERS:
            rows.append(
                {
                    "task": task,
                    "tier": tier,
                    "mode": "raw",
                    "n_total": 100,
                    "n_known": 100,
                    "card_ms_per_item": 10.0,
                    "total_card_sec": 1.0,
                    "auc": 0.90,
                    "ece": 0.06,
                    "U_bal": 0.20,
                    "U_hp": 0.10,
                    "U_hr": 0.05,
                    "U_htp": 0.80,
                }
            )
            rows.append(
                {
                    "task": task,
                    "tier": tier,
                    "mode": "calibrated",
                    "n_total": 100,
                    "n_known": 100,
                    "card_ms_per_item": 10.0,
                    "total_card_sec": 1.0,
                    "auc": 0.90,
                    "ece": 0.01,
                    "U_bal": 0.22,
                    "U_hp": 0.12,
                    "U_hr": 0.11,
                    "U_htp": 0.84,
                }
            )
    out = summarize_calibration_delta(pd.DataFrame(rows), include_partial=False)
    assert len(out) == 4
    assert np.allclose(out["ece_delta"], -0.05)
    assert np.allclose(out["U_bal_delta"], 0.02)
    assert np.allclose(out["U_hr_delta"], 0.06)


def test_fallback_distinguishes_passed_cells_from_lowest_cost_wins():
    # Two external cells for tdec_4b: cell A passes both S1 & S2 (S1 cheaper), cell B passes neither.
    th = pd.DataFrame(
        [
            {"task": "biodex_reaction", "bucket": "b0", "tier": "tdec_4b", "kind": "S1", "k": 4, "primary": True, "cr": 0.30, "break_even": 0.75, "residual_cost": 0.05, "groups": 10, "empty": 10, "empty_open": 1, "nonempty_closed": 0, "one": 0, "opened": 0.1, "point_fraction": 0.1, "false_close_items": 0, "du": 0.0},
            {"task": "biodex_reaction", "bucket": "b0", "tier": "tdec_4b", "kind": "S2", "k": 4, "primary": True, "cr": 0.70, "break_even": 0.74, "residual_cost": 0.44, "groups": 10, "empty": 10, "empty_open": 4, "nonempty_closed": 0, "one": 1, "opened": 0.4, "point_fraction": 0.35, "false_close_items": 0, "du": 0.0},
            {"task": "fever_supports", "bucket": "b3", "tier": "tdec_4b", "kind": "S1", "k": 4, "primary": True, "cr": 1.60, "break_even": 0.25, "residual_cost": 0.85, "groups": 10, "empty": 0, "empty_open": 0, "nonempty_closed": 0, "one": 0, "opened": 1.0, "point_fraction": 1.0, "false_close_items": 0, "du": 0.0},
            {"task": "fever_supports", "bucket": "b3", "tier": "tdec_4b", "kind": "S2", "k": 4, "primary": True, "cr": 1.70, "break_even": 0.20, "residual_cost": 0.90, "groups": 10, "empty": 0, "empty_open": 0, "nonempty_closed": 0, "one": 0, "opened": 1.0, "point_fraction": 1.0, "false_close_items": 0, "du": 0.0},
            # SemCEB row must be excluded
            {"task": "semceb_Q068", "bucket": "b0", "tier": "tdec_4b", "kind": "S2", "k": 4, "primary": True, "cr": 0.50, "break_even": 0.60, "residual_cost": 0.10, "groups": 10, "empty": 5, "empty_open": 1, "nonempty_closed": 0, "one": 4, "opened": 0.5, "point_fraction": 0.2, "false_close_items": 0, "du": 0.0},
        ]
    )
    outcomes = pd.DataFrame(
        [
            {"task": "biodex_reaction", "bucket": "b0", "tier": "tdec_4b", "kind": "S1", "k": 4, "mode": "forced", "goal": "U_bal", "n": 40, "prevalence": 0.0, "base_tp": 0, "base_fn": 0, "tp": 0, "fp": 0, "fn": 0, "passed": True},
            {"task": "biodex_reaction", "bucket": "b0", "tier": "tdec_4b", "kind": "S2", "k": 4, "mode": "forced", "goal": "U_bal", "n": 40, "prevalence": 0.0, "base_tp": 0, "base_fn": 0, "tp": 0, "fp": 0, "fn": 0, "passed": True},
            {"task": "fever_supports", "bucket": "b3", "tier": "tdec_4b", "kind": "S1", "k": 4, "mode": "forced", "goal": "U_bal", "n": 40, "prevalence": 0.75, "base_tp": 30, "base_fn": 0, "tp": 30, "fp": 0, "fn": 0, "passed": False},
            {"task": "fever_supports", "bucket": "b3", "tier": "tdec_4b", "kind": "S2", "k": 4, "mode": "forced", "goal": "U_bal", "n": 40, "prevalence": 0.75, "base_tp": 30, "base_fn": 0, "tp": 30, "fp": 0, "fn": 0, "passed": False},
        ]
    )
    bc = pd.DataFrame(
        [
            {"task": "biodex_reaction", "bucket": "b0", "tier": "tdec_4b", "k": 4, "choice": "S1"},
            {"task": "fever_supports", "bucket": "b3", "tier": "tdec_4b", "k": 4, "choice": "S0"},
        ]
    )
    tier_df, _ = summarize_external_fallback_with_winners(th, outcomes, bc)
    s1 = tier_df[tier_df["kind"] == "S1"].iloc[0]
    s2 = tier_df[tier_df["kind"] == "S2"].iloc[0]
    assert int(s1["passed_cells"]) == 1 and int(s1["lowest_cost_wins"]) == 1
    assert int(s2["passed_cells"]) == 1 and int(s2["lowest_cost_wins"]) == 0
    assert int(s1["valid_empty_cells"]) == 1
    assert s1["empty_open_rate"] == pytest.approx(0.1)


@pytest.mark.skipif(
    not Path("runs/main1/external-gold/manifest.json").exists(),
    reason="runs/main1/external-gold not generated yet",
)
def test_main1_external_gold_artifacts_invariants():
    out = Path("runs/main1/external-gold")
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["external_complete_tasks"] == list(EXT8_TASKS)
    assert man["external_partial_tasks"] == list(EXT_PARTIAL_TASKS)
    assert man["summary"]["ext8_total_candidates"] == 61835
    assert man["summary"]["ext8_known_candidates"] == 61835
    assert man["summary"]["ext8_degraded_9b_vs_4b_tasks"] == [
        "biodex_reaction",
        "esci_exact",
        "fever_supports",
    ]

    # Zero SemCEB tasks in any external CSV
    for csv_name in (
        "timing_external_by_task.csv",
        "noul_ext8_per_task.csv",
        "escalation_ext8_pairs.csv",
        "escalation_ext8_curves.csv",
        "escalation_ext8_cal_policy.csv",
        "fallback_ext_by_bucket.csv",
    ):
        df = pd.read_csv(out / csv_name)
        assert not df["task"].str.startswith("semceb_").any(), f"SemCEB leaked in {csv_name}"

    # Verify §1.3 cal_policy distinguishes utility > high from cost > high
    pol_sum = pd.read_csv(out / "escalation_ext8_cal_policy_summary.csv").set_index("pair")
    assert (pol_sum["cost_exceeds_high_count"] == 0).all()
    assert pol_sum.loc["tdec_0p8b->tdec_2b", "util_beats_high_count"] == 2
    assert pol_sum.loc["tdec_0p8b->tdec_4b", "util_beats_high_count"] == 1
    assert pol_sum.loc["tdec_0p8b->tdec_9b", "util_beats_high_count"] == 1
    assert pol_sum.loc["tdec_2b->tdec_4b", "util_beats_high_count"] == 0
    assert pol_sum.loc["tdec_2b->tdec_9b", "util_beats_high_count"] == 0
    assert pol_sum.loc["tdec_4b->tdec_9b", "util_beats_high_count"] == 3

    # Verify §1.4 exact denominators and pass vs win counts
    fb = pd.read_csv(out / "fallback_ext_tiers.csv")
    assert (fb["cells"] == 16).all()
    assert (fb["valid_empty_cells"] == 11).all()
    assert (fb["valid_nonempty_cells"] == 16).all()
    assert int(fb[fb["kind"] == "S1"]["passed_cells"].sum()) == 14
    assert int(fb[fb["kind"] == "S2"]["passed_cells"].sum()) == 10
    assert man["summary"]["fallback_lowest_cost_wins"] == {"S0": 48, "S1": 14, "S2": 2}

    # Verify S2 gate ablation conservation on external 64 cells
    s2 = pd.read_csv(out / "s2_gate_ablation_ext.csv")
    bio_dir = s2[(s2["scope"] == "external_64_by_task") & (s2["group_key"] == "biodex_reaction") & (s2["gate"] == "direct_same_gate")].iloc[0]
    bio_ver = s2[(s2["scope"] == "external_64_by_task") & (s2["group_key"] == "biodex_reaction") & (s2["gate"] == "verify_same_gate")].iloc[0]
    assert int(bio_dir["total_fp"]) == 528 and int(bio_ver["total_fp"]) == 14

    # Verify all 4 figures exist and are non-empty
    fig_dir = Path("docs/experiments/main1/external-gold/figures")
    for fn in ("accounting.png", "noul.png", "escalation.png", "fallback.png"):
        p = fig_dir / fn
        assert p.exists() and p.stat().st_size > 10_000
