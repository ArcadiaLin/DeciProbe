"""Unit and artifact-consistency tests for Main1 accounting, escalation, and structure fallback.

Synthetic unit tests require no local data; the audited-output consistency check runs automatically
whenever `runs/main1/audited/manifest.json` is present on disk.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval.metrics import OBJECTIVES
from experiments.main1.run import (
    MidpointBand,
    RawUtilityBand,
    admit_probs,
    align_gold_frames,
    bayes_threshold,
    classify_task_group,
    evaluate_two_stage_escalation,
    guard_sealed_paths,
    item_risk,
    rank_escalation_mask,
    roc_auc_score,
    summarize_captured_utility,
    summarize_group_fallback_frame,
    utility_transition_decomposition,
)


def test_roc_auc_exact_with_ties():
    assert roc_auc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(
        1.0
    )
    assert roc_auc_score(np.array([0, 1, 0, 1]), np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(
        0.5
    )


def test_sealed_confirmation_guard_rejects_holdout_paths():
    guard_sealed_paths(Path("runs/main1/audited"), Path("runs/acquisition/development-v1"))
    with pytest.raises(ValueError, match="sealed"):
        guard_sealed_paths(Path("runs/e10-prototype-v2/sealed_fresh_holdout_manifest.json"))
    with pytest.raises(ValueError, match="sealed"):
        guard_sealed_paths(Path("runs/operator-zoo/frozen_splits.json"))


def test_gold_alignment_joins_on_doc_pairs_and_catches_sequential_id_drift():
    g14 = pd.DataFrame(
        {
            "candidate_id": ["esci:0", "esci:1"],
            "split": ["cal", "test"],
            "left_doc_id": ["q_a", "q_b"],
            "right_doc_id": ["p_2", "p_9"],
            "label": [1, 0],
        }
    )
    g16 = pd.DataFrame(
        {
            "candidate_id": ["esci:105", "esci:0"],
            "split": ["cal", "test"],
            "left_doc_id": ["q_a", "q_b"],
            "right_doc_id": ["p_2", "p_9"],
            "label": [1, 0],
        }
    )
    aligned = align_gold_frames(g14, g16)
    assert aligned["candidate_id_16"].tolist() == ["esci:105", "esci:0"]

    with pytest.raises(ValueError, match="label mismatch"):
        align_gold_frames(g14, g16.assign(label=[0, 0]))

    with pytest.raises(ValueError, match="split mismatch"):
        align_gold_frames(g14, g16.assign(split=["test", "test"]))


def test_task_taxonomy_separates_external_entity_split_and_transfer():
    assert classify_task_group("movie_positive", True) == ("external_in_task", "natural_gold")
    assert classify_task_group("semceb_Q064", True) == (
        "semceb_entity_split",
        "e02_qwen3_27b_reference",
    )
    assert classify_task_group("semceb_Q068", False) == (
        "semceb_transfer",
        "e02_qwen3_27b_reference",
    )


def test_bayes_threshold_and_single_item_risk_peak_at_boundary():
    for weights in OBJECTIVES.values():
        tau = bayes_threshold(weights)
        grid = np.linspace(0.0, 1.0, 1001)
        risks = item_risk(grid, weights)
        peak_p = grid[int(np.argmax(risks))]
        assert abs(peak_p - tau) < 1e-3
        assert admit_probs(np.array([tau + 1e-4]), weights)[0]
        assert not admit_probs(np.array([tau - 1e-4]), weights)[0]


def test_utility_transition_conservation_and_negative_net_despite_more_corrections():
    # Under U_bal = (1, 1, 1): FP->TN gains +1, while TP->FN loses -2.
    # 3 FP->TN corrections (+3) vs 2 TP->FN introductions (-4) -> more items corrected (3 > 2),
    # yet net utility change is strictly negative (-1)! Reproduces the 4B -> 9B phenomenon.
    y = np.array([0, 0, 0, 1, 1])
    pred_old = np.array([True, True, True, True, True])
    pred_new = np.array([False, False, False, False, False])

    for weights in OBJECTIVES.values():
        dec = utility_transition_decomposition(pred_old, pred_new, y, weights)
        assert dec["utility_gained"] + dec["utility_lost"] == pytest.approx(dec["total_du"])

    bal = utility_transition_decomposition(pred_old, pred_new, y, OBJECTIVES["U_bal"])
    assert bal["corrected_items"] == 3
    assert bal["introduced_items"] == 2
    assert bal["fp_to_tn"] == 3 and bal["tp_to_fn"] == 2
    assert bal["utility_gained"] == pytest.approx(3.0)
    assert bal["utility_lost"] == pytest.approx(-4.0)
    assert bal["total_du"] == pytest.approx(-1.0)


def test_heterogeneous_token_cost_weighted_break_even_beats_item_fraction_bound():
    # 3 short items (c_L=0.6, c_H=1.0) and 2 very long items (c_L=6.6, c_H=11.0).
    # Total C_L = 15.0, Total C_H = 25.0 -> theoretical break-even alpha_cost_max = (25 - 15)/25 = 0.40.
    # Escalating 3/5 = 60% of items (all 3 short items, since risk / c_H is much larger on short items):
    # alpha_items = 0.60 > 0.40, YET alpha_cost = 3.0 / 25.0 = 0.12 < 0.40 and total cost = 18.0 < 25.0!
    p_low = np.array([0.33, 0.34, 0.32, 0.33, 0.34])
    p_high = np.array([0.90, 0.10, 0.90, 0.90, 0.10])
    c_low = np.array([0.6, 0.6, 0.6, 6.6, 6.6])
    c_high = np.array([1.0, 1.0, 1.0, 11.0, 11.0])
    y = np.array([1, 0, 1, 1, 0])

    mask60 = rank_escalation_mask(p_low, c_high, OBJECTIVES["U_bal"], 0.60)
    assert mask60.tolist() == [True, True, True, False, False]

    res = evaluate_two_stage_escalation(
        p_low, c_low, p_high, c_high, y, OBJECTIVES["U_bal"], mask60
    )
    assert res["cost_break_even_alpha"] == pytest.approx(0.40)
    assert res["alpha_items"] == pytest.approx(0.60)
    assert res["alpha_cost"] == pytest.approx(0.12)
    assert res["alpha_items"] > res["cost_break_even_alpha"]
    assert res["alpha_cost"] < res["cost_break_even_alpha"]
    assert res["total_cost"] == pytest.approx(18.0)
    assert not res["cost_exceeds_high"]


def test_captured_utility_aggregation_avoids_mean_of_ratios_distortion():
    # Task A has large positive full delta (+0.10, captured +0.08);
    # Task B has near-zero negative full delta (-0.001, captured +0.005 -> per-task ratio = -500%!).
    df = pd.DataFrame(
        [
            {
                "pair": "2b->4b",
                "requested_alpha": 0.20,
                "alpha_items": 0.20,
                "alpha_cost": 0.16,
                "cost_break_even_alpha": 0.58,
                "cost_ratio_vs_high": 0.58,
                "u_low_per_item": 0.20,
                "u_final_per_item": 0.28,
                "u_high_per_item": 0.30,
                "du_vs_low": 0.08,
                "total_du_vs_low": 80.0,
                "total_full_du_high_minus_low": 100.0,
                "utility_gained_in_band": 90.0,
                "utility_lost_in_band": -10.0,
                "incremental_high_cost": 40.0,
            },
            {
                "pair": "2b->4b",
                "requested_alpha": 0.20,
                "alpha_items": 0.20,
                "alpha_cost": 0.18,
                "cost_break_even_alpha": 0.58,
                "cost_ratio_vs_high": 0.60,
                "u_low_per_item": 0.100,
                "u_final_per_item": 0.105,
                "u_high_per_item": 0.099,
                "du_vs_low": 0.005,
                "total_du_vs_low": 5.0,
                "total_full_du_high_minus_low": -1.0,
                "utility_gained_in_band": 7.0,
                "utility_lost_in_band": -2.0,
                "incremental_high_cost": 10.0,
            },
        ]
    )
    out = summarize_captured_utility(df)
    row = out.iloc[0]
    assert row["tasks_high_not_better"] == 1
    # Equal-task share = mean([0.08, 0.005]) / mean([0.10, -0.001]) = 0.0425 / 0.0495
    assert row["equal_task_gain_share"] == pytest.approx(0.0425 / 0.0495)
    # Total-item share = (80 + 5) / (100 - 1) = 85 / 99
    assert row["total_item_gain_share"] == pytest.approx(85.0 / 99.0)


def test_group_fallback_excludes_zero_denominator_cells_from_rate_means():
    # Cell 0 has 10 empty groups (5 opened -> 50% empty_open_rate).
    # Cell 1 is dense and has 0 empty groups (undefined empty_open_rate; must NOT dilute 50% down to 25%!).
    th = pd.DataFrame(
        [
            {
                "kind": "S1",
                "tier": "tdec_2b",
                "primary": True,
                "cr": 0.80,
                "break_even": 0.50,
                "residual_cost": 0.30,
                "groups": 12,
                "empty": 10,
                "empty_open": 5,
                "nonempty_closed": 1,
                "one": 0,
                "opened": 6 / 12,
                "point_fraction": 0.50,
                "false_close_items": 1,
                "du": -0.001,
            },
            {
                "kind": "S1",
                "tier": "tdec_2b",
                "primary": True,
                "cr": 1.40,
                "break_even": 0.50,
                "residual_cost": 0.90,
                "groups": 12,
                "empty": 0,
                "empty_open": 0,
                "nonempty_closed": 0,
                "one": 0,
                "opened": 1.0,
                "point_fraction": 1.0,
                "false_close_items": 0,
                "du": 0.0,
            },
        ]
    )
    summary = summarize_group_fallback_frame(th)
    row = summary.iloc[0]
    assert row["cells"] == 2
    assert row["valid_empty_cells"] == 1
    assert row["empty_open_rate"] == pytest.approx(0.50)
    assert row["micro_empty_open_rate"] == pytest.approx(0.50)


def test_partial_labels_charge_full_candidate_cost_and_s4_windows_differ_around_tau():
    p_low = np.array([0.80, 0.60, 0.33])
    p_high = np.array([0.85, 0.20, 0.90])
    c_low = np.array([1.0, 1.0, 1.0])
    c_high = np.array([4.0, 4.0, 4.0])
    y = np.array([1, 1, -1])
    res = evaluate_two_stage_escalation(
        p_low, c_low, p_high, c_high, y, OBJECTIVES["U_bal"], np.array([False, True, True])
    )
    # Unknown-label item 2 is billed in cost, excluded from utility denominator (2 known items).
    assert res["total_cost"] == pytest.approx(3.0 + 8.0)
    assert res["introduced_in_band"] == 1
    assert res["du_vs_low"] == pytest.approx(-1.0)

    # Construct left/right 5-level distributions with non-tie modes and P(left > right) ~ 0.25:
    # near tau* = 1/3 (|0.25 - 0.333| = 0.083 <= 0.15) but far from 0.5 (|0.25 - 0.50| = 0.25 > 0.15).
    vec_l = [0.50, 0.0, 0.0, 0.0, 0.50]  # mode index 0 (or tie at 0.50 -> make unambiguous mode!)
    vec_l = [0.75, 0.0, 0.0, 0.0, 0.25]  # mode = 0
    vec_r = [0.0, 1.0, 0.0, 0.0, 0.0]  # mode = 1 (not a mode tie!), P(l > r) = 0.25 * 1.0 = 0.25
    _, fb_mid = MidpointBand(0.15).combine(vec_l, vec_r)
    _, fb_tau = RawUtilityBand(0.15, 1.0 / 3.0).combine(vec_l, vec_r)
    assert not fb_mid
    assert fb_tau


@pytest.mark.skipif(
    not Path("runs/main1/audited/manifest.json").exists(),
    reason="local runs/main1/audited artifacts not present",
)
def test_audited_main1_csv_invariants_and_scope_consistency():
    out = Path("runs/main1/audited")
    gold = pd.read_csv(out / "noul_gold_ladder.csv")
    g9 = gold[(gold["tier"] == "tdec_9b") & (gold["mode"] == "calibrated")]
    assert int(g9["n_test_total"].sum()) == 20046
    assert int(g9["n_test_known"].sum()) == 19871

    timing_kind = pd.read_csv(out / "timing_by_structure.csv")
    assert set(timing_kind["kind"]) == {"S1", "S2", "S4"}
    assert int(timing_kind["batches"].sum()) == 243

    pairs = pd.read_csv(out / "escalation_pairs.csv")
    assert np.allclose(
        pairs["utility_gained"] + pairs["utility_lost"], pairs["total_du"], atol=1e-9
    )

    curves = pd.read_csv(out / "escalation_curves.csv")
    expected_exceeds = curves["alpha_cost"] > curves["cost_break_even_alpha"] + 1e-12
    assert (curves["cost_exceeds_high"] == expected_exceeds).all()

    gf = pd.read_csv(out / "structure_fallback_tiers.csv")
    assert (gf["valid_empty_cells"] == 35).all()
    assert (gf["empty_open_rate"] > 0.33).all()

    priors = pd.read_csv(out / "layer3_offline_priors.csv")
    prior_text = " ".join(map(str, priors.to_numpy().ravel()))
    assert "0.25" not in prior_text and "default ban" not in prior_text.lower()
