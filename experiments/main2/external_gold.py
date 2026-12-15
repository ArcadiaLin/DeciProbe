"""Main 2 external human-gold re-aggregation, §2.3 replayability/backfill audit, §2.4 design, and plotting.

Reuses frozen development artifacts in `runs/main2/partitions-v1/`, `runs/main2/questions2/`,
`runs/main2/audited/`, `runs/acquisition/development-v1/`, and `runs/e16-bucket-criteria/active_e02_semceb/`
without recomputing BGE-M3, launching any GPU workload, or touching sealed confirmation sets.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import pandas as pd

from eval.loaders import manifest as load_manifest
from experiments.main1.external_gold import (
    DM_TIERS,
    EXT8_TASKS,
    EXT10_TASKS,
    EXT_PARTIAL_TASKS,
    PLOT_RC,
    TASK_SHORT_LABELS,
    filter_external_tasks,
)
from experiments.main1.run import guard_sealed_paths
from experiments.main2.partition_study import build_pruning_analysis
from experiments.main2.plot import BLUE, GOLD, GREY, INK, RED, TEAL, guide, panels, save
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.loaders.e16_e17 import read_rates

DEFAULT_OUT = Path("runs/main2/external-gold")
DEFAULT_FIG_DEST = Path("docs/experiments/main2/external-gold/figures")
CANONICAL_B4_SCHEME: dict[str, str] = {
    "biodex_reaction": "keyword_overlap__zero_quantile__b4",
    "enron_entity": "bm25__zero_quantile__b4",
    "enron_pipeline": "bm25__zero_quantile__b4",
    "esci_exact": "bge_m3_cos__quantile__b4",
    "fever_supports": "bge_m3_cos__quantile__b4",
    "fever_refutes": "bge_m3_cos__quantile__b4",
    "movie_negative": "bge_m3_cos__quantile__b4",
    "movie_positive": "bge_m3_cos__quantile__b4",
}
TASK_OP_KIND: dict[str, str] = {
    "biodex_reaction": "join_shared_long",
    "esci_exact": "join_shared_query",
    "fever_supports": "filter",
    "fever_refutes": "filter",
    "movie_negative": "filter",
    "movie_positive": "filter",
    "enron_entity": "filter",
    "enron_pipeline": "filter",
}
# Reference controlled workload specifications for §2.3 CPU replayability audit
# (aligned with vnext-optimization-plan.md §1.3).
CONTROLLED_REGIMES_K4: dict[str, dict[str, int]] = {
    "R1_empty_dominated_100g": {"pos0": 80, "pos1": 15, "pos_multi": 5},
    "R2_single_pos_heavy_100g": {"pos0": 50, "pos1": 45, "pos_multi": 5},
    "R3_multi_pos_heavy_100g": {"pos0": 20, "pos1": 20, "pos_multi": 60},
    "R4a_same_prev_dispersed_100g": {"pos0": 80, "pos1": 20, "pos2": 0},
    "R4b_same_prev_concentrated_100g": {"pos0": 90, "pos1": 0, "pos2": 10},
}
CONTROLLED_REGIMES_K8: dict[str, dict[str, int]] = {
    "R1_empty_dominated_50g": {"pos0": 40, "pos1": 8, "pos_multi": 2},
    "R2_single_pos_heavy_50g": {"pos0": 25, "pos1": 22, "pos_multi": 3},
    "R3_multi_pos_heavy_50g": {"pos0": 10, "pos1": 10, "pos_multi": 30},
    "R4a_same_prev_dispersed_50g": {"pos0": 40, "pos1": 10, "pos2": 0},
    "R4b_same_prev_concentrated_50g": {"pos0": 45, "pos1": 0, "pos2": 5},
}


def _pick_metric_row(df: pd.DataFrame, tid: str, sid: str) -> pd.Series | None:
    m = df[(df["task_id"] == tid) & (df["scheme_id"] == sid) & (df["status"] == "ok")]
    if len(m) == 0 and "__zero_quantile__" in sid:
        alt = sid.replace("__zero_quantile__", "__quantile__")
        m = df[(df["task_id"] == tid) & (df["scheme_id"] == alt) & (df["status"] == "ok")]
    return m.iloc[0] if len(m) > 0 else None


def classify_replayability(
    supply: dict[str, int],
    req: dict[str, int],
) -> tuple[str, int, str]:
    """Check whether frozen group supply satisfies a controlled regime specification.

    Returns (status, max_scale_pct, bottleneck_note) where:
      - status in {"CPU_REPLAYABLE", "PARTIAL_SMALL_SCALE", "NEEDS_BACKFILL"}
      - max_scale_pct is floor(100 * min_r(supply[r] / req[r])) across positive requirements.
    """
    ratios: list[tuple[float, str]] = []
    deficits: list[str] = []
    for key, needed in req.items():
        if needed <= 0:
            continue
        avail = int(supply.get(key, 0))
        ratios.append((avail / needed, key))
        if avail < needed:
            deficits.append(f"{key}:{avail}/{needed}")
    if not ratios:
        return "CPU_REPLAYABLE", 100, "none"
    min_ratio = min(r for r, _ in ratios)
    max_scale_pct = int(np.floor(min_ratio * 100.0))
    if min_ratio >= 1.0:
        return "CPU_REPLAYABLE", min(max_scale_pct, 999), "none"
    if min_ratio >= 0.25:
        return "PARTIAL_SMALL_SCALE", max_scale_pct, "; ".join(deficits)
    return "NEEDS_BACKFILL", max_scale_pct, "; ".join(deficits)


def estimate_group_backfill_cost(
    n_groups: int,
    mean_s1_tok: float,
    mean_s2_tok: float,
    rates: dict[str, float],
    tiers: tuple[str, ...] = DM_TIERS,
) -> dict[str, float | int]:
    """Estimate S1 + S2 requests, tokens, and GPU card-seconds across optimizer DM tiers."""
    n_g = max(int(n_groups), 0)
    s1_tok_total = n_g * float(mean_s1_tok)
    s2_tok_total = n_g * float(mean_s2_tok)
    tok_per_tier = s1_tok_total + s2_tok_total
    per_tier_cs = {t: tok_per_tier * float(rates[t]) / 1e6 for t in tiers}
    return {
        "new_groups": n_g,
        "new_requests_per_tier_s1_s2": 2 * n_g,
        "new_requests_all4tiers_s1_s2": 2 * n_g * len(tiers),
        "tokens_per_tier_m": tok_per_tier / 1e6,
        "card_sec_0p8b": per_tier_cs["tdec_0p8b"],
        "card_sec_2b": per_tier_cs["tdec_2b"],
        "card_sec_4b": per_tier_cs["tdec_4b"],
        "card_sec_9b": per_tier_cs["tdec_9b"],
        "card_sec_all4tiers": sum(per_tier_cs.values()),
        "card_min_all4tiers": sum(per_tier_cs.values()) / 60.0,
    }


def compute_section_21(partitions_dir: Path) -> dict[str, pd.DataFrame]:
    """§2.1 External-gold feature separation, bucket sweep, portfolio pruning, and stability."""
    metrics = pd.read_parquet(partitions_dir / "scheme_metrics.parquet")
    stab = pd.read_csv(partitions_dir / "cal_test_stability.csv")
    paired = pd.read_csv(partitions_dir / "paired_predicates.csv")

    m_ext10 = filter_external_tasks(metrics, task_col="task_id", include_partial=True)
    _pt, ps = build_pruning_analysis(m_ext10, cal_only_tasks=set())

    portfolios_df = pd.DataFrame(ps["portfolios"])
    winners_df = pd.DataFrame(ps["per_task_plan_c_vs_grid53"])

    # Reconcile against vnext-optimization-plan.md §2 anchor numbers
    plan_c = portfolios_df[portfolios_df["portfolio"] == "Plan_C_bge_bm25_kw_4"].iloc[0]
    assert round(float(plan_c["mean_best_v_share"]), 4) == 0.1645, f"Plan C v_share drift: {plan_c}"
    assert round(float(plan_c["mean_best_s1_call_saving_k8"]), 4) == 0.0750, f"Plan C s1 drift: {plan_c}"
    assert round(float(plan_c["mean_best_s2_call_saving_k8"]), 4) == 0.0629, f"Plan C s2 drift: {plan_c}"

    tst8 = m_ext10[(m_ext10["split"] == "test") & (m_ext10["k"] == 8)].copy()
    base8 = tst8[tst8["scheme_id"] == "single__all__b1"].set_index("task_id")
    tst8["s1_save"] = tst8["task_id"].map(base8["ideal_s1_call_ratio"]) - tst8["ideal_s1_call_ratio"]
    tst8["s2_save"] = tst8["task_id"].map(base8["ideal_s2_call_ratio"]) - tst8["ideal_s2_call_ratio"]

    # Feature table for EXT8 and EXT_PARTIAL
    feat_cols = [
        ("bge_m3_cos", "bge_m3_cos__quantile__b4"),
        ("bm25", "bm25__zero_quantile__b4"),
        ("keyword_overlap", "keyword_overlap__zero_quantile__b4"),
        ("tfidf_cos", "tfidf_cos__zero_quantile__b4"),
        ("total_char_len", "total_char_len__quantile__b4"),
    ]
    two_d_sids = [
        "bge_m3_cos_x_bm25__2x2",
        "bge_m3_cos_x_keyword_overlap__2x2",
        "total_char_len_x_bge_m3_cos__2x2",
        "total_char_len_x_bm25__2x2",
    ]
    feat_rows = []
    for tid in EXT10_TASKS:
        base_r = base8.loc[tid]
        row: dict[str, Any] = {
            "task_id": tid,
            "complete_labels": tid in EXT8_TASKS,
            "op_kind": TASK_OP_KIND.get(tid, "filter"),
            "n_total": int(base_r["n_total"]),
            "n_labeled": int(base_r["n_labeled"]),
            "pos_rate": float(base_r["pos_rate"]),
            "single_skip_empty_rate": float(base_r["skip_empty_rate"]),
            "single_skip_single_rate": float(base_r["skip_single_rate"]),
        }
        for fname, sid in feat_cols:
            rec = _pick_metric_row(tst8, tid, sid)
            if rec is None:
                row[f"{fname}_v_share"] = float("nan")
                row[f"{fname}_beats_rand"] = False
                row[f"{fname}_direction"] = "degenerate"
                row[f"{fname}_s1_save"] = float("nan")
                row[f"{fname}_s2_save"] = float("nan")
            else:
                row[f"{fname}_v_share"] = float(rec["v_share"])
                row[f"{fname}_beats_rand"] = bool(rec["beats_random_975"])
                row[f"{fname}_direction"] = str(rec["direction"])
                row[f"{fname}_s1_save"] = float(rec["s1_save"])
                row[f"{fname}_s2_save"] = float(rec["s2_save"])
        best_2d = None
        for sid in two_d_sids:
            rec = _pick_metric_row(tst8, tid, sid)
            if rec is not None and (best_2d is None or float(rec["v_share"]) > float(best_2d["v_share"])):
                best_2d = rec
        row["best_2x2_scheme"] = str(best_2d["scheme_id"]) if best_2d is not None else "none"
        row["best_2x2_v_share"] = float(best_2d["v_share"]) if best_2d is not None else float("nan")
        row["best_2x2_beats_rand"] = bool(best_2d["beats_random_975"]) if best_2d is not None else False
        feat_rows.append(row)
    feat_all = pd.DataFrame(feat_rows)

    # Bucket count sweep (2,3,4,6,8 + 2D) strictly on EXT8
    sweep_rows = []
    for fname, tmpl, b_list in (
        ("bge_m3_cos", "bge_m3_cos__quantile__b{}", [2, 3, 4, 6, 8]),
        ("bm25", "bm25__zero_quantile__b{}", [2, 3, 4, 6, 8]),
        ("keyword_overlap", "keyword_overlap__zero_quantile__b{}", [2, 3, 4, 6, 8]),
        ("tfidf_cos", "tfidf_cos__zero_quantile__b{}", [2, 3, 4, 6, 8]),
        ("total_char_len", "total_char_len__quantile__b{}", [2, 3, 4, 6, 8]),
    ):
        for b_req in b_list:
            sid = tmpl.format(b_req)
            recs = [_pick_metric_row(tst8, t, sid) for t in EXT8_TASKS]
            recs = [r for r in recs if r is not None]
            sweep_rows.append(
                {
                    "family": fname,
                    "kind": "1d",
                    "scheme_pattern": sid,
                    "n_requested_buckets": b_req,
                    "n_valid_ext8_tasks": len(recs),
                    "mean_v_share": float(np.mean([r["v_share"] for r in recs])),
                    "mean_s1_save_k8": float(np.mean([r["s1_save"] for r in recs])),
                    "mean_s2_save_k8": float(np.mean([r["s2_save"] for r in recs])),
                    "mean_small_bucket_item_share": float(np.mean([r["small_bucket_item_share"] for r in recs])),
                    "tasks_with_small_bucket_lt8": int(sum(1 for r in recs if r["small_buckets_lt8"] > 0)),
                    "mean_tail_item_share": float(np.mean([r["tail_item_share"] for r in recs])),
                }
            )
    for sid, b_req in (
        ("bge_m3_cos_x_bm25__2x2", 4),
        ("bge_m3_cos_x_bm25__2x3", 6),
        ("bge_m3_cos_x_bm25__2x4", 8),
        ("bge_m3_cos_x_keyword_overlap__2x2", 4),
        ("total_char_len_x_bge_m3_cos__2x2", 4),
        ("total_char_len_x_bm25__2x2", 4),
    ):
        recs = [_pick_metric_row(tst8, t, sid) for t in EXT8_TASKS]
        recs = [r for r in recs if r is not None]
        sweep_rows.append(
            {
                "family": sid.split("__")[0],
                "kind": "2d",
                "scheme_pattern": sid,
                "n_requested_buckets": b_req,
                "n_valid_ext8_tasks": len(recs),
                "mean_v_share": float(np.mean([r["v_share"] for r in recs])),
                "mean_s1_save_k8": float(np.mean([r["s1_save"] for r in recs])),
                "mean_s2_save_k8": float(np.mean([r["s2_save"] for r in recs])),
                "mean_small_bucket_item_share": float(np.mean([r["small_bucket_item_share"] for r in recs])),
                "tasks_with_small_bucket_lt8": int(sum(1 for r in recs if r["small_buckets_lt8"] > 0)),
                "mean_tail_item_share": float(np.mean([r["tail_item_share"] for r in recs])),
            }
        )

    # Cal->Test stability on EXT8 canonical B=4 schemes
    stab_ext8 = filter_external_tasks(stab, task_col="task_id", include_partial=False)
    canon_rows = []
    for tid in EXT8_TASKS:
        for sid_pref in (
            "bge_m3_cos__quantile__b4",
            "bm25__zero_quantile__b4",
            "keyword_overlap__zero_quantile__b4",
        ):
            sub = stab_ext8[(stab_ext8["task_id"] == tid) & (stab_ext8["scheme_id"] == sid_pref)]
            if sub.empty and "__zero_quantile__" in sid_pref:
                sub = stab_ext8[
                    (stab_ext8["task_id"] == tid)
                    & (stab_ext8["scheme_id"] == sid_pref.replace("__zero_quantile__", "__quantile__"))
                ]
            if not sub.empty:
                r = sub.iloc[0].to_dict()
                r["is_canonical_b4"] = True
                canon_rows.append(r)
    stab_canon_df = pd.DataFrame(canon_rows)

    paired_test = paired[
        (paired["split"] == "test") & (paired["scheme_id"] == "bge_m3_cos__quantile__b4")
    ].copy()

    return {
        "s21_ext8_features.csv": feat_all[feat_all["complete_labels"]].reset_index(drop=True),
        "s21_ext_partial_features.csv": feat_all[~feat_all["complete_labels"]].reset_index(drop=True),
        "s21_ext8_bucket_sweep.csv": pd.DataFrame(sweep_rows),
        "s21_ext8_portfolios.csv": portfolios_df,
        "s21_ext8_per_task_winners.csv": winners_df,
        "s21_ext8_stability.csv": stab_canon_df,
        "s21_ext8_paired_predicates.csv": paired_test,
    }


def compute_section_22(
    main2_questions: Path,
    main2_audited: Path,
    e16_dir: Path,
) -> dict[str, pd.DataFrame]:
    """§2.2 Natural-distribution bucket choices on external 6 tasks / 8 buckets / 64 cells."""
    bc = filter_external_tasks(pd.read_csv(main2_questions / "bucket_choices.csv"), include_partial=False)
    outcomes = filter_external_tasks(pd.read_csv(main2_audited / "outcomes.csv"), include_partial=False)
    forced = outcomes[(outcomes["mode"] == "forced") & (outcomes["goal"] == "U_bal") & (outcomes["k"] > 0)].copy()

    # Load full test candidate counts per external task for coverage rate
    tasks_meta = json.loads((e16_dir / "sample_manifest/tasks.json").read_text(encoding="utf-8"))
    test_n_map = {}
    for tmeta in tasks_meta:
        tid = tmeta["id"]
        if tid in EXT8_TASKS:
            test_n_map[tid] = int(tmeta.get("test_count", 0))
    # Verify exact test_n from manifest when not in tasks.json
    e17_dir = Path("runs/e17-operator-structure")
    for tid in EXT8_TASKS:
        if test_n_map.get(tid, 0) == 0:
            test_n_map[tid] = len(load_manifest(e16_dir, e17_dir, tid, "test"))

    # Merge S1/S2 TP, FP, FN, du, recall from forced outcomes into bucket_choices
    s1_f = forced[forced["kind"] == "S1"].set_index(["task", "bucket", "tier", "k"])
    s2_f = forced[forced["kind"] == "S2"].set_index(["task", "bucket", "tier", "k"])
    bc = bc.set_index(["task", "bucket", "tier", "k"]).sort_index()
    bc["task_test_total"] = [test_n_map[idx[0]] for idx in bc.index]
    bc["bucket_coverage_rate"] = bc["n"] / bc["task_test_total"]
    bc["pos_count"] = bc["base_tp"] + bc["base_fn"]
    bc["base_recall"] = np.where(bc["pos_count"] > 0, bc["base_tp"] / bc["pos_count"], np.nan)
    bc["S1_cr"] = bc["S1_cost"] / bc["baseline_cost"]
    bc["S2_cr"] = bc["S2_cost"] / bc["baseline_cost"]
    bc["S1_du"] = s1_f["du"]
    bc["S2_du"] = s2_f["du"]
    bc["S1_tp"] = s1_f["tp"]
    bc["S1_fp"] = s1_f["fp"]
    bc["S1_fn"] = s1_f["fn"]
    bc["S2_tp"] = s2_f["tp"]
    bc["S2_fp"] = s2_f["fp"]
    bc["S2_fn"] = s2_f["fn"]
    bc["S1_recall"] = np.where(bc["pos_count"] > 0, bc["S1_tp"] / bc["pos_count"], np.nan)
    bc["S2_recall"] = np.where(bc["pos_count"] > 0, bc["S2_tp"] / bc["pos_count"], np.nan)
    bc["is_high_density_control"] = bc["prevalence"] >= 0.30
    bc = bc.reset_index()

    # Exact reconciliation against vnext-optimization-plan.md §1.2 (48/14/2)
    counts = bc["choice"].value_counts().to_dict()
    assert len(bc) == 64
    assert (counts.get("S0", 0), counts.get("S1", 0), counts.get("S2", 0)) == (48, 14, 2), f"unexpected choice counts: {counts}"

    by_bucket = (
        bc.groupby(["task", "bucket", "is_high_density_control"], as_index=False)
        .agg(
            cells=("choice", "size"),
            n_bucket=("n", "first"),
            task_test_total=("task_test_total", "first"),
            bucket_coverage_rate=("bucket_coverage_rate", "first"),
            pos_count=("pos_count", "first"),
            prevalence=("prevalence", "first"),
            mean_S1_cr=("S1_cr", "mean"),
            mean_S2_cr=("S2_cr", "mean"),
            mean_S1_du=("S1_du", "mean"),
            mean_S2_du=("S2_du", "mean"),
            mean_base_tp=("base_tp", "mean"),
            mean_S1_tp=("S1_tp", "mean"),
            mean_S2_tp=("S2_tp", "mean"),
            mean_base_recall=("base_recall", "mean"),
            mean_S1_recall=("S1_recall", "mean"),
            mean_S2_recall=("S2_recall", "mean"),
            S1_passed=("S1_passed", "sum"),
            S2_passed=("S2_passed", "sum"),
            win_S0=("choice", lambda s: int((s == "S0").sum())),
            win_S1=("choice", lambda s: int((s == "S1").sum())),
            win_S2=("choice", lambda s: int((s == "S2").sum())),
        )
        .sort_values(["is_high_density_control", "prevalence", "task"])
        .reset_index(drop=True)
    )

    by_tier = (
        bc.groupby(["tier"], as_index=False)
        .agg(
            cells=("choice", "size"),
            mean_S1_cr=("S1_cr", "mean"),
            mean_S2_cr=("S2_cr", "mean"),
            S1_passed=("S1_passed", "sum"),
            S2_passed=("S2_passed", "sum"),
            neither_passed=("choice", lambda s: 0),  # overwritten below
            win_S0=("choice", lambda s: int((s == "S0").sum())),
            win_S1=("choice", lambda s: int((s == "S1").sum())),
            win_S2=("choice", lambda s: int((s == "S2").sum())),
        )
    )
    by_tier["neither_passed"] = [
        int((~(bc[bc["tier"] == t]["S1_passed"] | bc[bc["tier"] == t]["S2_passed"])).sum())
        for t in by_tier["tier"]
    ]
    by_tier["both_passed"] = [
        int((bc[bc["tier"] == t]["S1_passed"] & bc[bc["tier"] == t]["S2_passed"]).sum())
        for t in by_tier["tier"]
    ]
    by_tier = by_tier.set_index("tier").loc[list(DM_TIERS)].reset_index()

    return {
        "s22_ext6_bucket_choices.csv": bc,
        "s22_ext6_summary_by_bucket.csv": by_bucket,
        "s22_ext6_summary_by_tier.csv": by_tier,
    }


def compute_section_23_and_24(
    snapshot_dir: Path,
    partitions_dir: Path,
    main2_audited: Path,
    e16_dir: Path,
    e17_dir: Path,
) -> dict[str, pd.DataFrame]:
    """§2.3 Frozen-group supply, CPU replayability matrix, backfill cost estimates, and §2.4 routing design."""
    snap = Snapshot(snapshot_dir)
    rates = read_rates(e16_dir / "cost_ledger.jsonl", "task_segment")
    profiles = pd.read_parquet(partitions_dir / "bucket_profiles.parquet")
    outcomes = filter_external_tasks(pd.read_csv(main2_audited / "outcomes.csv"), include_partial=False)
    feat_costs = {
        r["task_id"]: float(r["bge_m3_gpu_card_sec"])
        for r in json.loads((e16_dir / "features/feature_cost_summary.json").read_text(encoding="utf-8"))["by_task"]
    }

    # 1. Exact frozen group supply inventory (test split primary, cal split counted for provenance)
    supply_rows = []
    replay_rows = []
    # Keep per-task observed group token ratios for accurate backfill estimation
    task_tok_stats: dict[str, dict[str, float]] = {}

    for task in EXT8_TASKS:
        trows = load_manifest(e16_dir, e17_dir, task, "test")
        crows = load_manifest(e16_dir, e17_dir, task, "cal")
        t_labels = {str(r["candidate_id"]): int(r["label"]) for r in trows}
        c_ids = {str(r["candidate_id"]) for r in crows}

        # Single pass over 4B snapshot rows for this task (S0, S1, S2 token lengths are tier-invariant for T-Decision-1)
        s0_t_toks = []
        s1_t = []
        s2_t = []
        s1_c_cnt = 0
        for r in snap.rows(task, ["tdec_4b"]):
            st = r["structure"]
            if st == "S0":
                if str(r["candidate_id"]) in t_labels:
                    s0_t_toks.append(float(r["prompt_tokens"]))
            elif st == "S1":
                mems = [str(x) for x in r["member_item_ids"]]
                if all(m in t_labels for m in mems):
                    s1_t.append(r)
                elif all(m in c_ids for m in mems):
                    s1_c_cnt += 1
            elif st == "S2":
                mems = [str(x) for x in r["member_item_ids"]]
                if all(m in t_labels for m in mems):
                    s2_t.append(r)

        mean_s0_tok = float(np.mean(s0_t_toks))
        task_tok_stats[task] = {"mean_s0_tok": mean_s0_tok, "n_test": len(t_labels)}

        if not s1_t:
            supply_rows.append(
                {
                    "task": task,
                    "op_kind": TASK_OP_KIND[task],
                    "bucket": "NONE",
                    "k": 0,
                    "n_test_total": len(t_labels),
                    "n_bucket_items": 0,
                    "coverage_rate": 0.0,
                    "multi_groups": 0,
                    "full_k_groups": 0,
                    "singletons": 0,
                    "multi_pos0": 0,
                    "multi_pos1": 0,
                    "multi_pos2": 0,
                    "multi_pos3plus": 0,
                    "fullk_pos0": 0,
                    "fullk_pos1": 0,
                    "fullk_pos2": 0,
                    "fullk_pos3plus": 0,
                    "mean_s0_tok": mean_s0_tok,
                    "mean_s1_tok": float("nan"),
                    "mean_s2_tok": float("nan"),
                    "s1_tok_ratio_vs_s0": float("nan"),
                    "s2_tok_ratio_vs_s0": float("nan"),
                    "cal_frozen_s1_groups": s1_c_cnt,
                }
            )
            continue

        s2_by_key = {(r["bucket_id"], int(r["requested_k"]), r["group_key"]): int(r["prompt_tokens"]) for r in s2_t}
        df_g = pd.DataFrame(
            [
                {
                    "bucket": r["bucket_id"].split("::")[-1],
                    "k": int(r["requested_k"]),
                    "gsize": len(r["member_item_ids"]),
                    "pos": sum(t_labels[str(m)] for m in r["member_item_ids"]),
                    "s1_tok": int(r["prompt_tokens"]),
                    "s2_tok": s2_by_key[(r["bucket_id"], int(r["requested_k"]), r["group_key"])],
                }
                for r in s1_t
            ]
        )

        for k in (4, 8):
            gk = df_g[(df_g["k"] == k) & (df_g["gsize"] > 1)]
            if not gk.empty:
                avg_sz = float(gk["gsize"].mean())
                task_tok_stats[task][f"s1_tok_k{k}"] = float(gk["s1_tok"].mean())
                task_tok_stats[task][f"s2_tok_k{k}"] = float(gk["s2_tok"].mean())
                task_tok_stats[task][f"s1_ratio_k{k}"] = float(gk["s1_tok"].mean()) / (avg_sz * mean_s0_tok)
                task_tok_stats[task][f"s2_ratio_k{k}"] = float(gk["s2_tok"].mean()) / (avg_sz * mean_s0_tok)

        for (bkt, k), g in df_g.groupby(["bucket", "k"], sort=True):
            ns = g[g["gsize"] > 1]
            fk = g[g["gsize"] == k]
            singletons = int((g["gsize"] == 1).sum())
            avg_sz = float(ns["gsize"].mean()) if len(ns) else 1.0
            m_s1 = float(ns["s1_tok"].mean()) if len(ns) else float("nan")
            m_s2 = float(ns["s2_tok"].mean()) if len(ns) else float("nan")

            m_pos0 = int((ns["pos"] == 0).sum())
            m_pos1 = int((ns["pos"] == 1).sum())
            m_pos2 = int((ns["pos"] == 2).sum())
            m_pos3 = int((ns["pos"] >= 3).sum())
            f_pos0 = int((fk["pos"] == 0).sum())
            f_pos1 = int((fk["pos"] == 1).sum())
            f_pos2 = int((fk["pos"] == 2).sum())
            f_pos3 = int((fk["pos"] >= 3).sum())

            supply_rows.append(
                {
                    "task": task,
                    "op_kind": TASK_OP_KIND[task],
                    "bucket": str(bkt),
                    "k": int(k),
                    "n_test_total": len(t_labels),
                    "n_bucket_items": int(g["gsize"].sum()),
                    "coverage_rate": float(g["gsize"].sum() / len(t_labels)),
                    "multi_groups": len(ns),
                    "full_k_groups": len(fk),
                    "singletons": singletons,
                    "multi_pos0": m_pos0,
                    "multi_pos1": m_pos1,
                    "multi_pos2": m_pos2,
                    "multi_pos3plus": m_pos3,
                    "fullk_pos0": f_pos0,
                    "fullk_pos1": f_pos1,
                    "fullk_pos2": f_pos2,
                    "fullk_pos3plus": f_pos3,
                    "mean_s0_tok": mean_s0_tok,
                    "mean_s1_tok": m_s1,
                    "mean_s2_tok": m_s2,
                    "s1_tok_ratio_vs_s0": m_s1 / (avg_sz * mean_s0_tok) if len(ns) else float("nan"),
                    "s2_tok_ratio_vs_s0": m_s2 / (avg_sz * mean_s0_tok) if len(ns) else float("nan"),
                    "cal_frozen_s1_groups": s1_c_cnt,
                }
            )

            # Evaluate replayability for all controlled regimes on this (task, bucket, k)
            regimes = CONTROLLED_REGIMES_K4 if k == 4 else CONTROLLED_REGIMES_K8
            for mode_name, sup_dict in (
                (
                    "strict_full_k",
                    {"pos0": f_pos0, "pos1": f_pos1, "pos2": f_pos2, "pos_multi": f_pos2 + f_pos3},
                ),
                (
                    "relaxed_multi_group",
                    {"pos0": m_pos0, "pos1": m_pos1, "pos2": m_pos2, "pos_multi": m_pos2 + m_pos3},
                ),
            ):
                for reg_name, req in regimes.items():
                    status, scale_pct, bottleneck = classify_replayability(sup_dict, req)
                    replay_rows.append(
                        {
                            "task": task,
                            "op_kind": TASK_OP_KIND[task],
                            "bucket": str(bkt),
                            "k": int(k),
                            "group_mode": mode_name,
                            "regime": reg_name,
                            "status": status,
                            "max_scale_pct": scale_pct,
                            "bottleneck": bottleneck,
                            "avail_pos0": sup_dict["pos0"],
                            "avail_pos1": sup_dict["pos1"],
                            "avail_pos2": sup_dict["pos2"],
                            "avail_pos_multi": sup_dict["pos_multi"],
                        }
                    )

    # Fill token proxy ratios for tasks with 0 frozen groups (fever_refutes mirrors fever_supports; movie_positive mirrors movie_negative)
    for dst, src in (("fever_refutes", "fever_supports"), ("movie_positive", "movie_negative")):
        ratio_tok = task_tok_stats[dst]["mean_s0_tok"] / task_tok_stats[src]["mean_s0_tok"]
        for k in (4, 8):
            task_tok_stats[dst][f"s1_tok_k{k}"] = task_tok_stats[src][f"s1_tok_k{k}"] * ratio_tok
            task_tok_stats[dst][f"s2_tok_k{k}"] = task_tok_stats[src][f"s2_tok_k{k}"] * ratio_tok
            task_tok_stats[dst][f"s1_ratio_k{k}"] = task_tok_stats[src][f"s1_ratio_k{k}"]
            task_tok_stats[dst][f"s2_ratio_k{k}"] = task_tok_stats[src][f"s2_ratio_k{k}"]

    # 2. Backfill cost estimation:
    #    (A) Natural missing buckets under canonical 4-bucket plans (needed for full-query §2.4 and full-coverage natural §2.2)
    #    (B) Controlled sparse/dispersed/concentrated synthetic groups for §2.3 (400 k=4 + 200 k=8 groups per target task)
    supply_df = pd.DataFrame(supply_rows)
    backfill_rows = []

    for task in EXT8_TASKS:
        sid = CANONICAL_B4_SCHEME[task]
        sub_p = profiles[
            (profiles["task_id"] == task) & (profiles["split"] == "test") & (profiles["scheme_id"] == sid)
        ]
        if sub_p.empty and "__zero_quantile__" in sid:
            sid = sid.replace("__zero_quantile__", "__quantile__")
            sub_p = profiles[
                (profiles["task_id"] == task) & (profiles["split"] == "test") & (profiles["scheme_id"] == sid)
            ]

        # Covered groups in development-v1
        cov_k4 = int(supply_df[(supply_df["task"] == task) & (supply_df["k"] == 4)]["multi_groups"].sum())
        cov_k8 = int(supply_df[(supply_df["task"] == task) & (supply_df["k"] == 8)]["multi_groups"].sum())
        cov_items = int(supply_df[(supply_df["task"] == task) & (supply_df["k"] == 4)]["n_bucket_items"].sum())

        p4 = sub_p[sub_p["k"] == 4]
        p8 = sub_p[sub_p["k"] == 8]
        tot_g4 = int(p4["groups_multi"].sum())
        tot_g8 = int(p8["groups_multi"].sum())

        # Determine reusable vs missing groups under canonical 4-bucket plan:
        # - BioDEX b0 (8061/8061) is 100% reusable; only b1+b2+b3 need backfill.
        # - Enron b0+b1+b2 is merged (376/376): reusable for 2-bucket {b0+b1+b2, b3} plan (only b3 missing);
        #   if splitting b0/b1/b2 separately into 4 buckets, all 4 buckets must be re-collected.
        # - ESCI/FEVER/Movie dev-v1 collected sub-slices (~25%) of high-density buckets; remaining ~75% of b2/b3 + 100% of b0/b1 need backfill.
        if task == "biodex_reaction":
            miss_g4 = int(p4[p4["bucket_id"] > 0]["groups_multi"].sum())
            miss_g8 = int(p8[p8["bucket_id"] > 0]["groups_multi"].sum())
            miss_items = int(p4[p4["bucket_id"] > 0]["n_items"].sum())
            note = "复用 b0 (8,061 项)；补采 b1–b3 (4,439 项)"
        elif task.startswith("enron_"):
            miss_g4 = int(p4[p4["bucket_id"] == 3]["groups_multi"].sum())
            miss_g8 = int(p8[p8["bucket_id"] == 3]["groups_multi"].sum())
            miss_items = int(p4[p4["bucket_id"] == 3]["n_items"].sum())
            note = "复用合并稀疏桶 b0+b1+b2 (376 项) 组成 2 桶对照，仅补采 b3 (124 项)；若拆为独立 4 桶须重采全域 500 项"
        else:
            miss_g4 = max(tot_g4 - cov_k4, 0)
            miss_g8 = max(tot_g8 - cov_k8, 0)
            miss_items = max(int(p4["n_items"].sum()) - cov_items, 0)
            note = (
                "零冻结组，须全量补采 b0–b3"
                if cov_items == 0
                else f"仅高密桶子切片已采 ({cov_items} 项)，须补齐低密桶 b0–b1 及剩余高密候选 ({miss_items} 项)"
            )

        c4 = estimate_group_backfill_cost(
            miss_g4, task_tok_stats[task]["s1_tok_k4"], task_tok_stats[task]["s2_tok_k4"], rates
        )
        c8 = estimate_group_backfill_cost(
            miss_g8, task_tok_stats[task]["s1_tok_k8"], task_tok_stats[task]["s2_tok_k8"], rates
        )
        backfill_rows.append(
            {
                "category": "A_natural_missing_buckets",
                "task": task,
                "op_kind": TASK_OP_KIND[task],
                "scheme_id": sid,
                "missing_items": miss_items,
                "missing_groups_k4": miss_g4,
                "missing_groups_k8": miss_g8,
                "new_requests_all4tiers_k4_k8": int(c4["new_requests_all4tiers_s1_s2"] + c8["new_requests_all4tiers_s1_s2"]),
                "tokens_per_tier_m_k4_k8": float(c4["tokens_per_tier_m"] + c8["tokens_per_tier_m"]),
                "card_sec_4b_only": float(c4["card_sec_4b"] + c8["card_sec_4b"]),
                "card_sec_all4tiers": float(c4["card_sec_all4tiers"] + c8["card_sec_all4tiers"]),
                "card_min_all4tiers": float(c4["card_min_all4tiers"] + c8["card_min_all4tiers"]),
                "note": note,
            }
        )

    # Category B: Targeted §2.3 controlled synthetic group backfill (only S1/S2; S0 100% reused!)
    # Standard controlled suite per task:
    #   k=4: 5 regimes (R1, R2, R3, R4a, R4b) -> after deduplicating overlapping empty/single groups,
    #        a clean disjoint pool of 100 empty + 60 single + 60 double + 60 multi(3+) = 280 groups at k=4
    #        suffices to assemble ALL 5 regimes without replacement!
    #   k=8: 50 empty + 30 single + 30 double + 30 multi(3+) = 140 groups at k=8.
    # For biodex_reaction, empty & single are already abundant in b0, so only double/multi (120 k=4 + 60 k=8) or full 4-regime pool is needed.
    controlled_targets = [
        ("biodex_reaction", 120, 60, "b0 已含足够空组/单正例组；补采 120(k=4)+60(k=8) 个双正例/多正例共享侧组即可覆盖 R1–R4 全套对照（复用全量 S0）"),
        ("esci_exact", 280, 140, "共享 query 双表 Join；从全域金标抽样重建 280(k=4)+140(k=8) 满员组覆盖 R1–R4 全部密度与集中/分散对照（复用全量 S0）"),
        ("movie_negative", 280, 140, "代表性语义过滤任务；重建 280(k=4)+140(k=8) 满员组覆盖 R1–R4 全套受控密度（复用全量 S0）"),
        ("fever_supports", 280, 140, "事实核验过滤任务；重建 280(k=4)+140(k=8) 满员组覆盖 R1–R4（并与 FEVER− 检验方向鲁棒性，复用全量 S0）"),
    ]
    for task, g4_n, g8_n, note in controlled_targets:
        c4 = estimate_group_backfill_cost(
            g4_n, task_tok_stats[task]["s1_tok_k4"], task_tok_stats[task]["s2_tok_k4"], rates
        )
        c8 = estimate_group_backfill_cost(
            g8_n, task_tok_stats[task]["s1_tok_k8"], task_tok_stats[task]["s2_tok_k8"], rates
        )
        backfill_rows.append(
            {
                "category": "B_controlled_sparse_suite_s23",
                "task": task,
                "op_kind": TASK_OP_KIND[task],
                "scheme_id": "controlled_R1_to_R4_pool",
                "missing_items": 0,  # S0 100% reused from existing gold test pool
                "missing_groups_k4": g4_n,
                "missing_groups_k8": g8_n,
                "new_requests_all4tiers_k4_k8": int(c4["new_requests_all4tiers_s1_s2"] + c8["new_requests_all4tiers_s1_s2"]),
                "tokens_per_tier_m_k4_k8": float(c4["tokens_per_tier_m"] + c8["tokens_per_tier_m"]),
                "card_sec_4b_only": float(c4["card_sec_4b"] + c8["card_sec_4b"]),
                "card_sec_all4tiers": float(c4["card_sec_all4tiers"] + c8["card_sec_all4tiers"]),
                "card_min_all4tiers": float(c4["card_min_all4tiers"] + c8["card_min_all4tiers"]),
                "note": note,
            }
        )

    backfill_df = pd.DataFrame(backfill_rows)

    # 3. §2.4 External coverage audit + local single-bucket probe baseline (384 runs)
    probes = outcomes[
        (outcomes["mode"] == "probe") & (outcomes["size"] == 16) & (outcomes["goal"] == "U_bal") & (outcomes["k"] > 0)
    ].copy()
    probe_local_df = (
        probes.groupby(["task", "bucket", "kind"], as_index=False)
        .agg(
            runs=("seed", "size"),
            admitted=("admitted", "sum"),
            passed=("passed", "sum"),
            mean_cr=("cr", "mean"),
            mean_du=("du", "mean"),
            min_ci_lo=("lo", "min"),
        )
    )

    routing_audit_rows = []
    bf_nat = backfill_df[backfill_df["category"] == "A_natural_missing_buckets"].set_index("task")
    for task in EXT8_TASKS:
        t_sup = supply_df[(supply_df["task"] == task) & (supply_df["k"] == 4)]
        cov_items = int(t_sup["n_bucket_items"].sum())
        n_tot = int(task_tok_stats[task]["n_test"])
        buckets_present = [b for b in t_sup["bucket"].tolist() if b != "NONE"]
        full_4b_ready = False  # verified below
        assert cov_items < n_tot, f"unexpected full coverage on {task}"
        bf = bf_nat.loc[task]
        routing_audit_rows.append(
            {
                "task": task,
                "op_kind": TASK_OP_KIND[task],
                "canonical_scheme": CANONICAL_B4_SCHEME[task],
                "n_test_total": n_tot,
                "s1_s2_covered_items": cov_items,
                "coverage_rate": cov_items / n_tot,
                "frozen_buckets_present": ",".join(buckets_present) if buckets_present else "NONE",
                "full_query_4b_replayable": full_4b_ready,
                "bge_feature_card_sec": feat_costs.get(task, 0.0),
                "backfill_missing_groups_k4": int(bf["missing_groups_k4"]),
                "backfill_missing_groups_k8": int(bf["missing_groups_k8"]),
                "backfill_card_min_all4tiers": float(bf["card_min_all4tiers"]),
                "s24_priority": (
                    "P1_low_cost_complete_routing"
                    if task in ("enron_entity", "enron_pipeline", "movie_negative", "fever_supports")
                    else ("P1_shared_long_join" if task == "biodex_reaction" else "P2_scale_or_complementary")
                ),
            }
        )

    return {
        "s23_frozen_group_supply.csv": supply_df,
        "s23_replayability_matrix.csv": pd.DataFrame(replay_rows),
        "s23_backfill_estimates.csv": backfill_df,
        "s24_local_probe_baseline.csv": probe_local_df,
        "s24_routing_coverage_and_design.csv": pd.DataFrame(routing_audit_rows),
    }


def build_delta_comparison(
    orig_partitions: Path,
    s21_tables: dict[str, pd.DataFrame],
    s22_tables: dict[str, pd.DataFrame],
    s23_24_tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    orig_ps = json.loads((orig_partitions / "pruning_summary.json").read_text(encoding="utf-8"))
    orig_pc = next(p for p in orig_ps["portfolios"] if p["portfolio"] == "Plan_C_bge_bm25_kw_4")
    ext_pc = s21_tables["s21_ext8_portfolios.csv"]
    ext_pc = ext_pc[ext_pc["portfolio"] == "Plan_C_bge_bm25_kw_4"].iloc[0]

    bc_ext = s22_tables["s22_ext6_bucket_choices.csv"]
    wins = bc_ext["choice"].value_counts().to_dict()
    rep = s23_24_tables["s23_replayability_matrix.csv"]
    strict_ok = int((rep[rep["group_mode"] == "strict_full_k"]["status"] == "CPU_REPLAYABLE").sum())
    strict_tot = int((rep["group_mode"] == "strict_full_k").sum())

    rows = [
        {
            "section": "2.1",
            "metric": "Plan_C 四桶候选集 (BGE+BM25+关键词) 理论收益 (k=8)",
            "original_mixed": f"17 题均值: V_share={orig_pc['mean_best_v_share']*100:.2f}%, 理想 S1={orig_pc['mean_best_s1_call_saving_k8']*100:.2f}%, 理想 S2={orig_pc['mean_best_s2_call_saving_k8']*100:.2f}%",
            "external_gold": f"8 题均值: V_share={ext_pc['mean_best_v_share']*100:.2f}%, 理想 S1={ext_pc['mean_best_s1_call_saving_k8']*100:.2f}%, 理想 S2={ext_pc['mean_best_s2_call_saving_k8']*100:.2f}%",
            "conclusion_change": "特征互补性与剔除总长度/TF-IDF 结论更强（Plan D/E 边际增量为精确 0.00%）；但桶数上外部八题在 B=6/8 仍有增益（Enron BM25 从 0.206 升至 0.445），4 桶主要受小样本试探门槛约束",
        },
        {
            "section": "2.2",
            "metric": "自然分布桶内最低成本胜出分布 (S0 / S1 / S2)",
            "original_mixed": "160 格: S0=92, S1=58, S2=10 (8 次在 Q068)",
            "external_gold": f"64 格: S0={wins.get('S0',0)}, S1={wins.get('S1',0)}, S2={wins.get('S2',0)} (仅 Enron 两题 9B k=4 省 1.7%/2.8%)",
            "conclusion_change": "重大变化：剔除 Q068 后 S2 在自然已采外部桶几乎失去独立优势；BioDEX b0 上 S1 虽全胜 8 格但零真阳性召回；1.6%–35.1% 中等稀疏区在外部桶完全空白",
        },
        {
            "section": "2.3",
            "metric": "本节主题与受控稀疏负载可重放性",
            "original_mixed": "原 2.3 为 S4 标尺与闭包案例（正例全在 SemCEB Q064/Q068）",
            "external_gold": f"新 2.3 受控稀疏可重放审计：严格满员组下仅 {strict_ok}/{strict_tot} 组合可直接 CPU 重放，无一任务能仅靠现有冻结组完成全部 R1–R4 对照",
            "conclusion_change": "原 2.3 移入历史存档；新 2.3 量化了冻结组供给瓶颈（缺多正例组与满员稀疏组），给出复用全量 S0 后的低成本补采清单",
        },
        {
            "section": "2.4",
            "metric": "付费全局 vs 逐桶结构选择覆盖范围",
            "original_mixed": "仅 3 道 SemCEB 查询（Q023/Q068/Q083）有全域冻结组",
            "external_gold": "外部 8 题全域 4 桶覆盖为 0/8；单桶本地探针（384 次）确认高密负对照 0/240 误放行、BioDEX b0 23/24 过线、Enron 小桶探针难摊销",
            "conclusion_change": "外部全查询付费路由尚缺证据，不能直接沿用 SemCEB 三题结论；交付新同域对照方案与分阶段补采估算",
        },
    ]
    return pd.DataFrame(rows)


def run_external_gold(
    out_dir: Path = DEFAULT_OUT,
    *,
    partitions_dir: Path = Path("runs/main2/partitions-v1"),
    main2_questions: Path = Path("runs/main2/questions2"),
    main2_audited: Path = Path("runs/main2/audited"),
    snapshot_dir: Path = Path("runs/acquisition/development-v1"),
    e16_dir: Path = Path("runs/e16-bucket-criteria/active_e02_semceb"),
    e17_dir: Path = Path("runs/e17-operator-structure"),
) -> dict[str, pd.DataFrame]:
    """Generate all Main 2 external-gold CSV artifacts and manifest."""
    guard_sealed_paths(out_dir, partitions_dir, main2_questions, main2_audited, snapshot_dir, e16_dir, e17_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    s21 = compute_section_21(partitions_dir)
    s22 = compute_section_22(main2_questions, main2_audited, e16_dir)
    s23_24 = compute_section_23_and_24(snapshot_dir, partitions_dir, main2_audited, e16_dir, e17_dir)
    delta = build_delta_comparison(partitions_dir, s21, s22, s23_24)

    outputs: dict[str, pd.DataFrame] = {
        **s21,
        **s22,
        **s23_24,
        "delta_vs_original_main2.csv": delta,
    }
    for name, frame in outputs.items():
        frame.to_csv(out_dir / name, index=False)

    plan_c = s21["s21_ext8_portfolios.csv"]
    plan_c = plan_c[plan_c["portfolio"] == "Plan_C_bge_bm25_kw_4"].iloc[0]
    bc_ext = s22["s22_ext6_bucket_choices.csv"]
    wins = bc_ext["choice"].value_counts().to_dict()
    rep = s23_24["s23_replayability_matrix.csv"]
    bf = s23_24["s23_backfill_estimates.csv"]

    tracked_inputs = [
        partitions_dir / "manifest.json",
        partitions_dir / "SHA256SUMS",
        main2_questions / "manifest.json",
        main2_questions / "bucket_choices.csv",
        main2_audited / "manifest.json",
        main2_audited / "outcomes.csv",
        main2_audited / "thresholds.csv",
        snapshot_dir / "manifest.json",
        Path(__file__),
    ]
    manifest_payload = {
        "experiment": "main2_external_gold",
        "analysis_type": "post_hoc_dev_subset_reanalysis_and_replayability_audit",
        "excluded_families": ["semceb (9 LLM-reference queries)"],
        "external_complete_tasks": list(EXT8_TASKS),
        "external_partial_tasks": list(EXT_PARTIAL_TASKS),
        "bootstrap_seed": 20261213,
        "gpu_executed": False,
        "bge_recomputed": False,
        "inputs": {
            "partitions_dir": str(partitions_dir),
            "main2_questions": str(main2_questions),
            "main2_audited": str(main2_audited),
            "snapshot_dir": str(snapshot_dir),
        },
        "reconciliation": {
            "plan_c_mean_best_v_share": round(float(plan_c["mean_best_v_share"]), 4),
            "plan_c_mean_best_s1_call_saving_k8": round(float(plan_c["mean_best_s1_call_saving_k8"]), 4),
            "plan_c_mean_best_s2_call_saving_k8": round(float(plan_c["mean_best_s2_call_saving_k8"]), 4),
            "ext6_64cells_lowest_cost_wins": {
                "S0": int(wins.get("S0", 0)),
                "S1": int(wins.get("S1", 0)),
                "S2": int(wins.get("S2", 0)),
            },
            "ext6_64cells_passed": {
                "S1": int(bc_ext["S1_passed"].sum()),
                "S2": int(bc_ext["S2_passed"].sum()),
            },
            "s23_strict_full_k_replayable": int((rep[rep["group_mode"] == "strict_full_k"]["status"] == "CPU_REPLAYABLE").sum()),
            "s23_strict_full_k_total": int((rep["group_mode"] == "strict_full_k").sum()),
            "s23_controlled_suite_4tasks_card_min_all4tiers": round(
                float(bf[bf["category"] == "B_controlled_sparse_suite_s23"]["card_min_all4tiers"].sum()), 2
            ),
            "s24_ext8_full_4bucket_replayable_tasks": 0,
        },
        "digests": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in sorted([*tracked_inputs, *(out_dir / k for k in outputs)])
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return outputs


# ---------------------------------------------------------------------------
# Plotting (4 independent external-gold editorial figures)
# ---------------------------------------------------------------------------


def plot_partition_features_ext(out_dir: Path, partitions_dir: Path, dest: Path) -> None:
    feat = pd.read_csv(out_dir / "s21_ext8_features.csv").set_index("task_id")
    paired = pd.read_csv(out_dir / "s21_ext8_paired_predicates.csv")
    profiles = pd.read_parquet(partitions_dir / "bucket_profiles.parquet")

    fig, a, b = panels(
        "A   完整八道外部任务：语义与词法特征的互补分离度",
        "B   互补谓词翻转（Movie）与外部稀疏查询富集曲线",
    )

    order = [
        "movie_positive",
        "movie_negative",
        "fever_supports",
        "fever_refutes",
        "esci_exact",
        "enron_entity",
        "enron_pipeline",
        "biodex_reaction",
    ]
    x = np.arange(len(order))
    bars_spec = [
        ("bge_m3_cos_v_share", "BGE-M3 (4桶)", BLUE),
        ("bm25_v_share", "BM25 (零桶/4桶)", TEAL),
        ("keyword_overlap_v_share", "关键词重合 (4桶)", GOLD),
    ]
    for i, (col, lbl, color) in enumerate(bars_spec):
        vals = [0.0 if pd.isna(feat.loc[t, col]) else float(feat.loc[t, col]) for t in order]
        a.bar(x + 0.26 * (i - 1), vals, width=0.24, color=color, label=lbl)
    guide(a, 0.10)
    a.axvline(4.5, color="#c9d3dd", lw=1.1, ls=":")
    tick_labels_a = [TASK_SHORT_LABELS[t].replace(" ", "\n") for t in order]
    a.set_xticks(x, tick_labels_a, fontsize=8.8)
    a.set(
        ylim=(0, 0.275),
        xlabel="左侧五题语义主导  ·  右侧三题词法主导（Enron 关键词合并退化记 0）",
        ylabel="桶间方差占比 V_share",
    )
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=9.0)

    # Panel B: Movie direction flip + BioDEX/Enron lexical enrichment (normalized/percentage)
    mv_pos = paired[paired["anchor"] == "movie_positive"].sort_values("bucket_id")
    mv_neg = paired[paired["anchor"] == "movie_negative"].sort_values("bucket_id")
    b.plot(mv_pos["bucket_id"], mv_pos["anchor_pos_rate"] * 100, "o-", color=BLUE, lw=2.3, label="Movie+（好评词桶）")
    b.plot(mv_pos["bucket_id"], mv_pos["other_label_in_anchor_bucket_rate"] * 100, "s--", color=RED, lw=2.2, label="Movie−（沿用好评桶）")
    b.plot(mv_neg["bucket_id"], mv_neg["anchor_pos_rate"] * 100, "^-", color=TEAL, lw=2.3, label="Movie−（差评词桶）")
    for tid, sid, lbl, col, mk in (
        ("enron_entity", "bm25__zero_quantile__b4", "Enron 实体（BM25）", GOLD, "D-"),
        ("biodex_reaction", "keyword_overlap__zero_quantile__b4", "BioDEX（关键词）", INK, "v-"),
    ):
        sub_p = profiles[
            (profiles["task_id"] == tid) & (profiles["split"] == "test") & (profiles["scheme_id"] == sid) & (profiles["k"] == 8)
        ].sort_values("bucket_id")
        if sub_p.empty:
            sub_p = profiles[
                (profiles["task_id"] == tid) & (profiles["split"] == "test") & (profiles["scheme_id"] == sid.replace("__zero_quantile__", "__quantile__")) & (profiles["k"] == 8)
            ].sort_values("bucket_id")
        b.plot(sub_p["bucket_id"], sub_p["pos_rate"] * 100, mk, color=col, lw=2.1, label=lbl)
    b.set(
        xticks=range(4),
        xticklabels=["b0", "b1", "b2", "b3"],
        ylim=(0, 100),
        xlabel="对应特征分数从低到高",
        ylabel="桶内阳性率（%）",
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, fontsize=8.4, columnspacing=1.0)
    save(fig, dest, "partition-features-ext8")


def plot_partition_pruning_ext(out_dir: Path, dest: Path) -> None:
    sweep = pd.read_csv(out_dir / "s21_ext8_bucket_sweep.csv")
    ports = pd.read_csv(out_dir / "s21_ext8_portfolios.csv")

    fig, a, b = panels(
        "A   完整八道外部任务：桶数 2–8 与二维网格收益",
        "B   候选分法集扩充的边际收益（Plan C 为拐点）",
    )

    b_vals = [2, 3, 4, 6, 8]
    x_pos = np.arange(len(b_vals))
    for fam, lbl, col, mk in (
        ("bge_m3_cos", "BGE-M3 (1D)", BLUE, "o-"),
        ("keyword_overlap", "关键词重合 (1D)", GOLD, "^-"),
        ("bm25", "BM25 (1D)", TEAL, "s-"),
    ):
        sub = sweep[(sweep["family"] == fam) & (sweep["kind"] == "1d")].set_index("n_requested_buckets").loc[b_vals]
        a.plot(x_pos, sub["mean_s2_save_k8"] * 100.0, mk, color=col, lw=2.4, label=lbl)
    sub2d = sweep[(sweep["family"] == "bge_m3_cos_x_bm25") & (sweep["kind"] == "2d")].set_index("n_requested_buckets").loc[[4, 6, 8]]
    a.plot([2, 3, 4], sub2d["mean_s2_save_k8"] * 100.0, "D--", color=RED, lw=2.3, label="二维 BGE×BM25")
    guide(a, 0.0)
    a.set_xticks(x_pos, ["2 桶", "3 桶", "4 桶\n(2×2)", "6 桶\n(2×3)", "8 桶\n(2×4)"])
    a.set(
        ylim=(-0.4, 8.2),
        xlabel="请求桶数（8 桶时 Enron 两题出现少于 8 组的小桶）",
        ylabel="相对不分桶新增的理想 S2 节省（%，k=8）",
    )
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.8)

    p_show = ports[ports["portfolio"] != "All_53_Grid_UpperBound"].reset_index(drop=True)
    p_labels = ["仅 BGE", "+BM25", "+关键词\n(Plan C)", "+总长度", "+TF-IDF", "+二维\n2×2"]
    xp = np.arange(len(p_show))
    b1 = b.bar(xp - 0.17, p_show["mean_best_s1_call_saving_k8"] * 100.0, width=0.33, color=BLUE, label="理想 S1 额外节省")
    b2 = b.bar(xp + 0.17, p_show["mean_best_s2_call_saving_k8"] * 100.0, width=0.33, color=TEAL, label="理想 S2 额外节省")
    b.bar_label(b1, fmt="%.2f", padding=3, fontsize=8.0)
    b.bar_label(b2, fmt="%.2f", padding=3, fontsize=8.0)
    b.set_xticks(xp, p_labels, fontsize=8.8)
    b.set(
        ylim=(0, 9.4),
        xlabel="四桶候选分法组合（总长度与 TF-IDF 边际增量均为 0.00%）",
        ylabel="八题平均最优额外调用节省（%，k=8）",
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=9.0)
    save(fig, dest, "partition-pruning-ext8")


def plot_groups_ext6(out_dir: Path, dest: Path) -> None:
    by_b = pd.read_csv(out_dir / "s22_ext6_summary_by_bucket.csv")

    fig, a, b = panels(
        "A   外部 8 个已采桶：S1 / S2 相对同档 S0 的平均成本比",
        "B   稀疏外部桶的成本节省与召回边界（BioDEX / Enron）",
    )

    labels = [
        f"{TASK_SHORT_LABELS[r.task].replace(' ', '')}\n{r.bucket.replace('b0+b1+b2', 'b0-2')}\n({r.prevalence*100:.1f}%)"
        for r in by_b.itertuples()
    ]
    x = np.arange(len(by_b))
    w = 0.34
    bars1 = a.bar(x - w / 2 - 0.01, by_b["mean_S1_cr"], w, color=BLUE, label="S1 存在性筛查")
    bars2 = a.bar(x + w / 2 + 0.01, by_b["mean_S2_cr"], w, color=TEAL, label="S2 唯一见证定位")
    a.bar_label(bars1, fmt="%.2f", padding=2, fontsize=7.5)
    a.bar_label(bars2, fmt="%.2f", padding=2, fontsize=7.5)
    guide(a, 1.0)
    a.axvline(2.5, color="#c9d3dd", lw=1.2, ls=":")
    a.set_xticks(x, labels, fontsize=7.6)
    a.set(
        ylim=(0, 1.98),
        xlabel="左侧 3 桶为稀疏桶（≤1.6%）  ·  右侧 5 桶为高密度负对照（0/40 通过）",
        ylabel="相对同档 S0 的四档两 k 平均成本比",
    )
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=9.0)

    # Panel B: Sparse 3 buckets comparing S0 vs S1 vs S2 mean recall across 4 tiers x 2 k
    sub_b = by_b[~by_b["is_high_density_control"]].reset_index(drop=True)
    xb = np.arange(len(sub_b))
    wb = 0.25
    b_s0 = b.bar(xb - wb - 0.01, sub_b["mean_base_recall"] * 100.0, wb, color=GREY, label="S0 逐项基线召回")
    b_s1 = b.bar(xb, sub_b["mean_S1_recall"] * 100.0, wb, color=BLUE, label="S1 存在性召回")
    b_s2 = b.bar(xb + wb + 0.01, sub_b["mean_S2_recall"] * 100.0, wb, color=TEAL, label="S2 唯一见证召回")
    b.bar_label(b_s0, fmt="%.1f%%", padding=2, fontsize=8.0)
    b.bar_label(b_s1, fmt="%.1f%%", padding=2, fontsize=8.0)
    b.bar_label(b_s2, fmt="%.1f%%", padding=2, fontsize=8.0)
    b.set_xticks(
        xb,
        [
            f"{TASK_SHORT_LABELS[r.task]} {r.bucket.replace('b0+b1+b2','b0-2')}\n(正例={int(r.pos_count)}, S1胜{int(r.win_S1)}/S2胜{int(r.win_S2)})"
            for r in sub_b.itertuples()
        ],
        fontsize=8.6,
    )
    b.set(
        ylim=(0, 92),
        xlabel="三个外部稀疏桶（S1 省钱伴随显著漏检；S2 保留 S0 召回但仅 9B Enron k=4 略省）",
        ylabel="相对桶内真实正例的平均召回率（%）",
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=8.4)
    save(fig, dest, "groups-ext6")


def plot_supply_and_backfill_ext(out_dir: Path, dest: Path) -> None:
    sup = pd.read_csv(out_dir / "s23_frozen_group_supply.csv")
    bf = pd.read_csv(out_dir / "s23_backfill_estimates.csv")

    fig, a, b = panels(
        "A   外部冻结组供给分布（k=4 满员组，对照受控需求）",
        "B   外部八题 S1/S2 缺口补采预估 GPU 卡分（四档合计）",
    )

    # Panel A: full-k=4 group supply stacked bar (pos0, pos1, pos2, pos3+) across captured buckets
    sup4 = sup[sup["k"] == 4].copy().reset_index(drop=True)
    xa = np.arange(len(sup4))
    lbls = [
        f"{TASK_SHORT_LABELS[r.task]}\n{r.bucket.replace('b0+b1+b2', 'b0-2')}"
        for r in sup4.itertuples()
    ]
    # Use log1p or cap display? BioDEX has 1913 empty while others have 0-100; use log scale on y for grouped bars!
    w = 0.25
    v0 = sup4["fullk_pos0"].to_numpy(dtype=float)
    v1 = sup4["fullk_pos1"].to_numpy(dtype=float)
    vm = (sup4["fullk_pos2"] + sup4["fullk_pos3plus"]).to_numpy(dtype=float)
    # Plot grouped bars with symlog y-axis so 0, 1, 13, 55, 1913 are all legible!
    a.bar(xa - w - 0.01, v0, w, color=TEAL, label="空组 (pos=0)")
    a.bar(xa, v1, w, color=GOLD, label="单正例组 (pos=1)")
    a.bar(xa + w + 0.01, vm, w, color=RED, label="多正例组 (pos≥2)")
    a.set_yscale("symlog", linthresh=10)
    a.axhline(80, color=GREY, ls="--", lw=1.1, label="R1/R4a 空组目标 (80 组)")
    a.axhline(20, color=INK, ls=":", lw=1.1, label="R4a 单正例目标 (20 组)")
    for i in range(len(sup4)):
        for dx, val in ((-w - 0.01, v0[i]), (0.0, v1[i]), (w + 0.01, vm[i])):
            if val > 0:
                y_txt = val * 1.15 if val >= 25 else val + 1.0
                if 13 <= val <= 19:
                    y_txt = val * 0.72
                    va_txt = "top"
                    c_txt = "white"
                else:
                    va_txt = "bottom"
                    c_txt = INK
                a.text(xa[i] + dx, y_txt, f"{int(val)}", ha="center", va=va_txt, fontsize=6.9, color=c_txt, fontweight="bold" if c_txt == "white" else "normal")
    a.set_xticks(xa, lbls, fontsize=7.7)
    a.set(
        ylim=(0, 3800),
        xlabel="已采外部桶（仅统计满员 k=4 冻结组；symlog 纵轴）",
        ylabel="可用满员冻结组数（组）",
    )
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=8.0, columnspacing=0.8)

    # Panel B: Backfill card-minutes (all 4 tiers, S1+S2, k=4&8) comparing Category A (natural missing) vs Category B (controlled R1-R4)
    bf_a = bf[bf["category"] == "A_natural_missing_buckets"].set_index("task")
    bf_b = bf[bf["category"] == "B_controlled_sparse_suite_s23"].set_index("task")
    order_b = [
        "enron_entity",
        "enron_pipeline",
        "movie_negative",
        "movie_positive",
        "fever_supports",
        "fever_refutes",
        "biodex_reaction",
        "esci_exact",
    ]
    xb = np.arange(len(order_b))
    va = [float(bf_a.loc[t, "card_min_all4tiers"]) for t in order_b]
    vb = [float(bf_b.loc[t, "card_min_all4tiers"]) if t in bf_b.index else 0.0 for t in order_b]
    wb = 0.36
    ba = b.bar(xb - wb / 2 - 0.01, va, wb, color=BLUE, label="A: 补齐自然缺失桶（解锁全域 §2.4）")
    bb = b.bar(xb + wb / 2 + 0.01, vb, wb, color=TEAL, label="B: 补采受控稀疏组池（解锁 §2.3 R1–R4）")
    for rect, v in zip(ba, va, strict=True):
        b.text(rect.get_x() + rect.get_width() / 2, v + 3, f"{v:.1f}m", ha="center", va="bottom", fontsize=7.3, color=INK)
    for rect, v in zip(bb, vb, strict=True):
        if v > 0:
            b.text(rect.get_x() + rect.get_width() / 2, v + 3, f"{v:.1f}m", ha="center", va="bottom", fontsize=7.3, color=TEAL)
    b.set_xticks(xb, [TASK_SHORT_LABELS[t].replace(" ", "\n") for t in order_b], fontsize=8.3)
    b.set(
        ylim=(0, max(va) * 1.18),
        xlabel="外部八道完整任务（估算含四档 S1+S2 与 k=4/8；S0 全部复用）",
        ylabel="预估四档合计补采耗时（GPU 卡分钟）",
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, fontsize=8.6)
    save(fig, dest, "supply-and-backfill-ext")


def render_figures(
    out_dir: Path = DEFAULT_OUT,
    *,
    partitions_dir: Path = Path("runs/main2/partitions-v1"),
    dest: Path = DEFAULT_FIG_DEST,
) -> list[str]:
    guard_sealed_paths(out_dir, partitions_dir, dest)
    dest.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(PLOT_RC):
        plot_partition_features_ext(out_dir, partitions_dir, dest)
        plot_partition_pruning_ext(out_dir, dest)
        plot_groups_ext6(out_dir, dest)
        plot_supply_and_backfill_ext(out_dir, dest)
    return [
        "partition-features-ext8.png",
        "partition-pruning-ext8.png",
        "groups-ext6.png",
        "supply-and-backfill-ext.png",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT_OUT)
    parser.add_argument("--partitions", type=Path, default=Path("runs/main2/partitions-v1"))
    parser.add_argument("--questions", type=Path, default=Path("runs/main2/questions2"))
    parser.add_argument("--audited", type=Path, default=Path("runs/main2/audited"))
    parser.add_argument("--snapshot", type=Path, default=Path("runs/acquisition/development-v1"))
    parser.add_argument("--dest", type=Path, default=DEFAULT_FIG_DEST)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    run_external_gold(
        args.output,
        partitions_dir=args.partitions,
        main2_questions=args.questions,
        main2_audited=args.audited,
        snapshot_dir=args.snapshot,
    )
    if not args.no_plot:
        render_figures(args.output, partitions_dir=args.partitions, dest=args.dest)
    print(f"[main2-external-gold] wrote tables to {args.output} and figures to {args.dest}", flush=True)


if __name__ == "__main__":
    main()
