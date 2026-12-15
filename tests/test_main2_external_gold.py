"""Unit and artifact-consistency tests for Main 2 external human-gold re-aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.main1.external_gold import EXT8_TASKS, EXT_PARTIAL_TASKS
from experiments.main2.external_gold import (
    classify_replayability,
    estimate_group_backfill_cost,
)


def test_classify_replayability_exact_boundaries():
    req = {"pos0": 80, "pos1": 20, "pos2": 0}
    assert classify_replayability({"pos0": 100, "pos1": 25, "pos2": 0}, req)[:2] == (
        "CPU_REPLAYABLE",
        125,
    )
    status, scale, note = classify_replayability({"pos0": 80, "pos1": 10, "pos2": 0}, req)
    assert status == "PARTIAL_SMALL_SCALE"
    assert scale == 50
    assert "pos1:10/20" in note

    status2, scale2, note2 = classify_replayability({"pos0": 90, "pos1": 1, "pos2": 0}, req)
    assert status2 == "NEEDS_BACKFILL"
    assert scale2 == 5
    assert "pos1:1/20" in note2


def test_estimate_group_backfill_cost_scales_linearly_with_rates():
    rates = {"tdec_0p8b": 10.0, "tdec_2b": 20.0, "tdec_4b": 50.0, "tdec_9b": 80.0}
    est = estimate_group_backfill_cost(100, 4000.0, 6000.0, rates)
    assert est["new_groups"] == 100
    assert est["new_requests_per_tier_s1_s2"] == 200
    assert est["new_requests_all4tiers_s1_s2"] == 800
    assert est["tokens_per_tier_m"] == pytest.approx(1.0)
    assert est["card_sec_4b"] == pytest.approx(50.0)
    assert est["card_sec_all4tiers"] == pytest.approx(160.0)
    assert est["card_min_all4tiers"] == pytest.approx(160.0 / 60.0)


@pytest.mark.skipif(
    not Path("runs/main2/external-gold/manifest.json").exists(),
    reason="runs/main2/external-gold not generated yet",
)
def test_main2_external_gold_artifacts_and_reconciliation():
    out = Path("runs/main2/external-gold")
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert man["gpu_executed"] is False
    assert man["bge_recomputed"] is False
    assert man["external_complete_tasks"] == list(EXT8_TASKS)
    assert man["external_partial_tasks"] == list(EXT_PARTIAL_TASKS)

    # Exact reconciliation against vnext-optimization-plan.md §1.2 and §2
    rec = man["reconciliation"]
    assert rec["plan_c_mean_best_v_share"] == pytest.approx(0.1645)
    assert rec["plan_c_mean_best_s1_call_saving_k8"] == pytest.approx(0.0750)
    assert rec["plan_c_mean_best_s2_call_saving_k8"] == pytest.approx(0.0629)
    assert rec["ext6_64cells_lowest_cost_wins"] == {"S0": 48, "S1": 14, "S2": 2}
    assert rec["ext6_64cells_passed"] == {"S1": 14, "S2": 10}
    assert rec["s24_ext8_full_4bucket_replayable_tasks"] == 0

    # Zero SemCEB tasks in any external CSV
    for csv_name, col in (
        ("s21_ext8_features.csv", "task_id"),
        ("s21_ext_partial_features.csv", "task_id"),
        ("s21_ext8_per_task_winners.csv", "task_id"),
        ("s21_ext8_stability.csv", "task_id"),
        ("s22_ext6_bucket_choices.csv", "task"),
        ("s23_frozen_group_supply.csv", "task"),
        ("s23_replayability_matrix.csv", "task"),
        ("s23_backfill_estimates.csv", "task"),
        ("s24_local_probe_baseline.csv", "task"),
        ("s24_routing_coverage_and_design.csv", "task"),
    ):
        df = pd.read_csv(out / csv_name)
        assert not df[col].astype(str).str.startswith("semceb_").any(), f"SemCEB leaked in {csv_name}"

    # Verify §2.2 high-density controls have 0/40 passes
    bc = pd.read_csv(out / "s22_ext6_bucket_choices.csv")
    hd = bc[bc["is_high_density_control"]]
    assert len(hd) == 40
    assert int(hd["S1_passed"].sum()) == 0
    assert int(hd["S2_passed"].sum()) == 0

    # Verify Plan D (+len) and Plan E (+tfidf) give 0.00% marginal gain over Plan C on EXT8
    ports = pd.read_csv(out / "s21_ext8_portfolios.csv").set_index("portfolio")
    for col in ("mean_best_v_share", "mean_best_s1_call_saving_k8", "mean_best_s2_call_saving_k8"):
        assert ports.loc["Plan_D_plus_len_4", col] == pytest.approx(ports.loc["Plan_C_bge_bm25_kw_4", col])
        assert ports.loc["Plan_E_all_1d_4", col] == pytest.approx(ports.loc["Plan_C_bge_bm25_kw_4", col])

    # Verify all 4 figures exist and are non-empty
    fig_dir = Path("docs/experiments/main2/external-gold/figures")
    for fn in (
        "partition-features-ext8.png",
        "partition-pruning-ext8.png",
        "groups-ext6.png",
        "supply-and-backfill-ext.png",
    ):
        p = fig_dir / fn
        assert p.exists() and p.stat().st_size > 10_000
