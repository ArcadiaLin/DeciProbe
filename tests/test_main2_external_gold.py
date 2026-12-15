"""Unit and artifact-consistency tests for Main 2 external human-gold re-aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from experiments.main1.external_gold import EXT8_TASKS, EXT_PARTIAL_TASKS
from experiments.main2.external_gold import (
    classify_replayability,
    construct_verified_controlled_pool,
    estimate_tokens_backfill_cost,
    evaluate_canonical_group_coverage,
)


def test_classify_replayability_enforces_exact_integer_blocks():
    # R4a = 80/20 -> gcd = 20 -> atomic block is 4/1 (5 groups, 5% steps)
    req = {"pos0": 80, "pos1": 20, "pos2": 0}
    status, scale, feas_g, note = classify_replayability({"pos0": 100, "pos1": 25, "pos2": 0}, req)
    assert (status, scale, feas_g, note) == ("CPU_REPLAYABLE", 125, 100, "none")

    status, scale, feas_g, note = classify_replayability({"pos0": 80, "pos1": 10, "pos2": 0}, req)
    assert status == "PARTIAL_SMALL_SCALE"
    assert scale == 50 and feas_g == 50
    assert "pos1:10/20" in note

    # R2 k=8 = 25/22/3 -> gcd = 1 -> cannot scale down with exact integer ratios!
    req_k8 = {"pos0": 25, "pos1": 22, "pos_multi": 3}
    status_irred, scale_irred, feas_irred, _ = classify_replayability(
        {"pos0": 24, "pos1": 22, "pos_multi": 3}, req_k8
    )
    assert status_irred == "NEEDS_BACKFILL"
    assert scale_irred == 0 and feas_irred == 0


def test_estimate_tokens_backfill_cost_scales_linearly_with_rates():
    rates = {"tdec_0p8b": 10.0, "tdec_2b": 20.0, "tdec_4b": 50.0, "tdec_9b": 80.0}
    est = estimate_tokens_backfill_cost(100, 400_000.0, 600_000.0, rates)
    assert est["new_groups"] == 100
    assert est["new_requests_per_tier_s1_s2"] == 200
    assert est["new_requests_all4tiers_s1_s2"] == 800
    assert est["tokens_per_tier_m"] == pytest.approx(1.0)
    assert est["card_sec_4b"] == pytest.approx(50.0)
    assert est["card_sec_all4tiers"] == pytest.approx(160.0)
    assert est["card_min_all4tiers"] == pytest.approx(160.0 / 60.0)


def test_evaluate_canonical_group_coverage_flips_true_when_ordered_members_match():
    canon = {
        4: {("c0", "c1", "c2", "c3"), ("c4", "c5", "c6", "c7")},
        8: {("c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7")},
    }
    # Partial or permuted member order must NOT count as matched!
    permuted = {
        4: {("c3", "c2", "c1", "c0"), ("c4", "c5", "c6", "c7")},
        8: {("c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7")},
    }
    ev_perm = evaluate_canonical_group_coverage(canon, permuted)
    assert ev_perm["canonical_matched_k4"] == 1
    assert ev_perm["canonical_missing_k4"] == 1
    assert ev_perm["full_query_4b_replayable"] is False

    # Exact ordered-member match flips full_query_4b_replayable to True dynamically (P1-2)
    ev_full = evaluate_canonical_group_coverage(canon, canon)
    assert ev_full["canonical_missing_k4"] == 0
    assert ev_full["canonical_missing_k8"] == 0
    assert ev_full["full_query_4b_replayable"] is True


def test_construct_verified_controlled_pool_enforces_join_shared_entity_and_disjointness():
    # Synthetic Join with 2 entities: each has 2 pos + 6 neg -> can build at most 2 disjoint 2-pos k=4 groups!
    label_map = {}
    gid_map = {}
    s0_tok = {}
    mem_chars = {}
    for e_idx in range(2):
        ent = f"ent_{e_idx}"
        for j in range(8):
            cid = f"{ent}_{j}"
            label_map[cid] = 1 if j < 2 else 0
            gid_map[cid] = ent
            s0_tok[cid] = 500
            mem_chars[cid] = 80
    pool = construct_verified_controlled_pool(
        task="synthetic_join",
        op="join",
        k=4,
        label_map=label_map,
        gid_map=gid_map,
        s0_tok=s0_tok,
        member_chars_map=mem_chars,
        frozen_full_k={0: [], 1: [], 2: [], 3: []},
        targets=(2, 0, 2, 0),
        seed=42,
    )
    assert len(pool) == 4
    seen = set()
    for r in pool:
        mems = r["member_ids"].split("|")
        assert len({gid_map[m] for m in mems}) == 1
        assert not (seen & set(mems))
        seen.update(mems)

    # Asking for 3 disjoint 2-pos groups when theoretical entity cap is 2 must raise AssertionError!
    with pytest.raises(AssertionError, match="Infeasible controlled pool"):
        construct_verified_controlled_pool(
            task="synthetic_join",
            op="join",
            k=4,
            label_map=label_map,
            gid_map=gid_map,
            s0_tok=s0_tok,
            member_chars_map=mem_chars,
            frozen_full_k={0: [], 1: [], 2: [], 3: []},
            targets=(0, 0, 3, 0),
            seed=42,
        )


def test_construct_verified_controlled_pool_round_robin_entity_diversity():
    """Verify Join group construction spreads across distinct shared entities instead of greedily exhausting one."""
    label_map: dict[str, int] = {}
    gid_map: dict[str, str] = {}
    s0_tok: dict[str, int] = {}
    mem_chars: dict[str, int] = {}
    # ent_0 has 15 positives + 30 negatives (could alone fill 5 pos3plus k=8 groups);
    # ent_1..ent_4 each have 3 positives + 5 negatives (1 pos3plus k=8 group each).
    for e_idx, (n_pos, n_neg) in enumerate([(15, 30), (3, 5), (3, 5), (3, 5), (3, 5)]):
        ent = f"ent_{e_idx}"
        for j in range(n_pos + n_neg):
            cid = f"{ent}_{j}"
            label_map[cid] = 1 if j < n_pos else 0
            gid_map[cid] = ent
            s0_tok[cid] = 1000
            mem_chars[cid] = 100

    pool = construct_verified_controlled_pool(
        task="synthetic_join_rr",
        op="join",
        k=8,
        label_map=label_map,
        gid_map=gid_map,
        s0_tok=s0_tok,
        member_chars_map=mem_chars,
        frozen_full_k={0: [], 1: [], 2: [], 3: []},
        targets=(0, 0, 0, 5),
        seed=42,
    )
    assert len(pool) == 5
    assert all(r["stratum"] == "pos3plus" for r in pool)
    entities_used = {r["shared_entity"] for r in pool}
    assert entities_used == {"ent_0", "ent_1", "ent_2", "ent_3", "ent_4"}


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
    # P0-1 exact natural full-reassembly missing request total across 4 tiers
    assert rec["s23_natural_full_reassembly_requests_all4tiers"] == 173136

    # P1-2 dynamic check matches routing audit CSV
    r24 = pd.read_csv(out / "s24_routing_coverage_and_design.csv").set_index("task")
    assert rec["s24_ext8_full_4bucket_replayable_tasks"] == int(r24["full_query_4b_replayable"].sum())
    # Verify exact E17 form_groups ordered-member match counts (P0-1)
    assert int(r24.loc["fever_supports", "canonical_4b_matched_k4"]) == 0
    assert int(r24.loc["fever_supports", "canonical_4b_missing_k4"]) == 1666
    assert int(r24.loc["movie_negative", "canonical_4b_matched_k4"]) == 0
    assert int(r24.loc["movie_negative", "canonical_4b_missing_k4"]) == 1250
    assert int(r24.loc["esci_exact", "canonical_4b_matched_k4"]) == 17
    assert int(r24.loc["esci_exact", "canonical_4b_missing_k4"]) == 6651
    assert int(r24.loc["esci_exact", "canonical_4b_matched_k8"]) == 9
    assert int(r24.loc["esci_exact", "canonical_4b_missing_k8"]) == 4325
    # Verify dual BGE-M3 feature costs (ESCI 102.183 full vs 51.09 test-prorated)
    assert r24.loc["esci_exact", "bge_feature_card_sec_e16_full"] == pytest.approx(102.183, abs=0.01)
    assert r24.loc["esci_exact", "bge_feature_card_sec_test_prorated"] == pytest.approx(51.09, abs=0.05)

    # P1-1 verify Enron Entity member-matched token ratios (94.55% / 93.01% / 97.30% / 95.30%)
    sup = pd.read_csv(out / "s23_frozen_group_supply.csv")
    e4 = sup[(sup["task"] == "enron_entity") & (sup["k"] == 4)].iloc[0]
    e8 = sup[(sup["task"] == "enron_entity") & (sup["k"] == 8)].iloc[0]
    assert e4["s1_tok_ratio_vs_member_s0"] == pytest.approx(0.9455, abs=0.001)
    assert e8["s1_tok_ratio_vs_member_s0"] == pytest.approx(0.9301, abs=0.001)
    assert e4["s2_tok_ratio_vs_member_s0"] == pytest.approx(0.9730, abs=0.001)
    assert e8["s2_tok_ratio_vs_member_s0"] == pytest.approx(0.9530, abs=0.001)

    # P0-2 & Round-2 P1 verify Join entity capacity (including negative-supply constraint)
    ecap = pd.read_csv(out / "s23_entity_capacity.csv").set_index("task")
    assert int(ecap.loc["biodex_reaction", "total_positives"]) == 255
    assert int(ecap.loc["biodex_reaction", "entities_with_pos_ge1"]) == 95
    assert int(ecap.loc["biodex_reaction", "max_disjoint_2pos_full_k4"]) == 95
    assert int(ecap.loc["biodex_reaction", "max_disjoint_2pos_full_k8"]) == 91
    assert int(ecap.loc["biodex_reaction", "max_disjoint_3pos_full_k4"]) == 53
    assert int(ecap.loc["biodex_reaction", "max_disjoint_3pos_full_k8"]) == 53
    assert int(ecap.loc["esci_exact", "max_disjoint_2pos_full_k4"]) == 3243
    assert int(ecap.loc["esci_exact", "max_disjoint_2pos_full_k8"]) == 1381
    assert rec["s23_controlled_suite_4tasks_requests_all4tiers"] == 5136

    # Verify controlled manifest integrity, pos3plus naming, real-tokenizer <= 16,384, and entity diversity
    cman = pd.read_csv(out / "s23_controlled_groups_manifest.csv")
    assert len(cman) == 4 * (195 + 97)
    assert set(cman["stratum"].unique()) == {"pos0", "pos1", "pos2", "pos3plus"}
    assert (cman["actual_s1_prompt_tokens"] <= 16384).all()
    assert (cman["actual_s2_prompt_tokens"] <= 16384).all()
    for (t, k), g in cman.groupby(["task", "k"]):
        all_mems = [m for s in g["member_ids"] for m in s.split("|")]
        assert len(all_mems) == len(set(all_mems)), f"duplicate member in controlled manifest {t} k={k}"

    cdiag = pd.read_csv(out / "s23_controlled_pool_diagnostics.csv")
    assert cdiag["real_tokenizer_checked"].all()
    assert (cdiag["max_actual_s1_tok"] <= 16384).all()
    assert (cdiag["max_actual_s2_tok"] <= 16384).all()
    bio8 = cdiag[(cdiag["task"] == "biodex_reaction") & (cdiag["k"] == 8)].set_index("stratum")
    assert int(bio8.loc["pos0", "unique_shared_entities"]) == 45
    assert int(bio8.loc["pos1", "unique_shared_entities"]) == 22
    assert int(bio8.loc["pos2", "unique_shared_entities"]) == 20
    assert int(bio8.loc["pos3plus", "unique_shared_entities"]) == 10

    # Verify RotoWire op == 'join' (not 'filter')
    pfeat = pd.read_csv(out / "s21_ext_partial_features.csv").set_index("task_id")
    assert pfeat.loc["rotowire_points20", "op"] == "join"

    # Zero SemCEB tasks in any external CSV
    for csv_name, col in (
        ("s21_ext8_features.csv", "task_id"),
        ("s21_ext_partial_features.csv", "task_id"),
        ("s21_ext8_per_task_winners.csv", "task_id"),
        ("s21_ext8_stability.csv", "task_id"),
        ("s22_ext6_bucket_choices.csv", "task"),
        ("s23_frozen_group_supply.csv", "task"),
        ("s23_entity_capacity.csv", "task"),
        ("s23_replayability_matrix.csv", "task"),
        ("s23_controlled_groups_manifest.csv", "task"),
        ("s23_controlled_pool_diagnostics.csv", "task"),
        ("s23_backfill_estimates.csv", "task"),
        ("s24_local_probe_baseline.csv", "task"),
        ("s24_routing_coverage_and_design.csv", "task"),
    ):
        df = pd.read_csv(out / csv_name)
        assert not df[col].astype(str).str.startswith("semceb_").any(), f"SemCEB leaked in {csv_name}"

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
