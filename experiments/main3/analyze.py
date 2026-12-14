"""Statistical analysis for Main 3 (paired seed means/SDs, cluster bootstrap CIs, and BH FDR).

Strictly computes the frozen primary metric (equal-weighted task mean of Delta U / M_target)
and all frozen secondary metrics directly from `runs/main3/part3_*.csv`.
Outputs summary CSVs under `runs/main3/summary/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eval.stats import bh_with_ci, paired_cluster_bootstrap

from .priors import load_config

RUNS_DIR = Path("runs/main3")
SUMMARY_DIR = RUNS_DIR / "summary"


def _paired_contrast_table(
    df: pd.DataFrame,
    *,
    arm_col: str,
    baseline_arm: str,
    compare_arms: list[str],
    group_cols: list[str],
    pair_keys: list[str],
    cluster_col: str = "task_id",
    metric_col: str = "utility_per_target_positive",
    n_boot: int = 1000,
    seed: int = 20261213,
) -> pd.DataFrame:
    """Compute paired contrasts (arm - baseline_arm) with cluster bootstrap CI and BH FDR."""
    rows: list[dict[str, Any]] = []
    intervals = []

    if group_cols:
        grouped = list(df.groupby(group_cols, dropna=False))
    else:
        grouped = [((), df)]

    for g_key, sub in grouped:
        g_dict = (
            dict(zip(group_cols, g_key if isinstance(g_key, tuple) else (g_key,), strict=True))
            if group_cols
            else {}
        )
        # First average across execution seeds per (task, budget, limit, objective, ...)
        seed_agg_cols = [c for c in pair_keys if c != "seed"]
        base_df = (
            sub[sub[arm_col] == baseline_arm]
            .groupby(seed_agg_cols, as_index=False)[
                [
                    metric_col,
                    "utility_per_labeled_item",
                    "utility",
                    "cost",
                    "quota_recall",
                    "full_recall",
                    "precision",
                ]
            ]
            .mean(numeric_only=True)
        )
        base_sd = (
            sub[sub[arm_col] == baseline_arm]
            .groupby(seed_agg_cols, as_index=False)[metric_col]
            .std(ddof=1)
            .rename(columns={metric_col: "base_seed_sd"})
        )
        base_df = base_df.merge(base_sd, on=seed_agg_cols, how="left")

        for arm in compare_arms:
            if arm == baseline_arm:
                continue
            a_sub = sub[sub[arm_col] == arm]
            if a_sub.empty or base_df.empty:
                continue
            arm_df = a_sub.groupby(seed_agg_cols, as_index=False)[
                [
                    metric_col,
                    "utility_per_labeled_item",
                    "utility",
                    "cost",
                    "quota_recall",
                    "full_recall",
                    "precision",
                ]
            ].mean(numeric_only=True)
            arm_sd = (
                a_sub.groupby(seed_agg_cols, as_index=False)[metric_col]
                .std(ddof=1)
                .rename(columns={metric_col: "arm_seed_sd"})
            )
            arm_df = arm_df.merge(arm_sd, on=seed_agg_cols, how="left")
            merged = arm_df.merge(base_df, on=seed_agg_cols, suffixes=("_arm", "_base"))
            if merged.empty:
                continue

            # Equal-weight across tasks by averaging per task first when multiple budget/limit cells exist
            by_task = merged.groupby(cluster_col, as_index=False)[
                [
                    f"{metric_col}_arm",
                    f"{metric_col}_base",
                    "utility_per_labeled_item_arm",
                    "utility_per_labeled_item_base",
                    "utility_arm",
                    "utility_base",
                    "cost_arm",
                    "cost_base",
                    "quota_recall_arm",
                    "quota_recall_base",
                    "arm_seed_sd",
                ]
            ].mean(numeric_only=True)
            diff_u = (
                by_task[f"{metric_col}_arm"].to_numpy() - by_task[f"{metric_col}_base"].to_numpy()
            )
            iv = paired_cluster_bootstrap(
                by_task[cluster_col].to_numpy(),
                by_task[f"{metric_col}_arm"].to_numpy(),
                by_task[f"{metric_col}_base"].to_numpy(),
                n_boot=n_boot,
                alpha=0.05,
                seed=seed,
            )
            intervals.append(iv)
            win_rate = float(np.mean(diff_u > 1e-12))
            tie_rate = float(np.mean(np.abs(diff_u) <= 1e-12))
            loss_rate = float(np.mean(diff_u < -1e-12))
            rows.append(
                {
                    **g_dict,
                    "arm": arm,
                    "baseline": baseline_arm,
                    "n_tasks": len(by_task),
                    "arm_u_per_m": float(by_task[f"{metric_col}_arm"].mean()),
                    "base_u_per_m": float(by_task[f"{metric_col}_base"].mean()),
                    "delta_u_per_m": iv.difference,
                    "ci_low": iv.low,
                    "ci_high": iv.high,
                    "p_value": iv.p,
                    "mean_seed_sd": float(by_task["arm_seed_sd"].mean()),
                    "delta_u_per_labeled": float(
                        (
                            by_task["utility_per_labeled_item_arm"]
                            - by_task["utility_per_labeled_item_base"]
                        ).mean()
                    ),
                    "mean_total_delta_u": float(
                        (by_task["utility_arm"] - by_task["utility_base"]).mean()
                    ),
                    "delta_cost": float((by_task["cost_arm"] - by_task["cost_base"]).mean()),
                    "delta_quota_recall": float(
                        (by_task["quota_recall_arm"] - by_task["quota_recall_base"]).mean()
                    ),
                    "task_win_rate": win_rate,
                    "task_tie_rate": tie_rate,
                    "task_loss_rate": loss_rate,
                }
            )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["bh_significant"] = bh_with_ci(intervals, alpha=0.05)
    return out


def analyze_all(runs_dir: Path = RUNS_DIR, out_dir: Path = SUMMARY_DIR) -> None:
    cfg = load_config()
    n_boot = int(cfg["seeds"]["bootstrap_replicates"])
    boot_seed = int(cfg["seeds"]["bootstrap_seed"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- 3.1 Online Partition ---
    p31 = runs_dir / "part3_1_online_partition.csv"
    if p31.exists():
        df31 = pd.read_csv(p31)
        primary_groups = {"external_complete", "semceb_entity_split", "semceb_transfer"}
        df31_prim = df31[df31["task_group"].isin(primary_groups)].copy()
        df31_prim["query_regime"] = np.where(df31_prim["limit_k"] < 0, "exhaustive", "finite_quota")

        # Overall paired contrasts vs unpartitioned_random (and cost vs utility)
        arms_31 = [
            "static_bm25_desc",
            "always_bge_upfront",
            "online_cost_driven",
            "online_utility_driven",
            "full_feature_info_control",
        ]
        c31 = _paired_contrast_table(
            df31_prim,
            arm_col="arm",
            baseline_arm="unpartitioned_random",
            compare_arms=arms_31,
            group_cols=["query_regime", "budget_mult"],
            pair_keys=["task_id", "budget_mult", "limit_k", "seed"],
            n_boot=n_boot,
            seed=boot_seed,
        )
        c31.to_csv(out_dir / "summary_3_1_contrasts.csv", index=False)

        c31_u_vs_c = _paired_contrast_table(
            df31_prim,
            arm_col="arm",
            baseline_arm="online_cost_driven",
            compare_arms=["online_utility_driven"],
            group_cols=["query_regime", "budget_mult"],
            pair_keys=["task_id", "budget_mult", "limit_k", "seed"],
            n_boot=n_boot,
            seed=boot_seed,
        )
        c31_u_vs_c.to_csv(out_dir / "summary_3_1_utility_vs_cost.csv", index=False)

        # Selection frequency & feature state summary
        sel_sum = (
            df31_prim[
                df31_prim["arm"].isin(
                    ["online_cost_driven", "online_utility_driven", "full_feature_info_control"]
                )
            ]
            .groupby(["arm", "query_regime", "selected_partition"], as_index=False)
            .agg(
                runs=("task_id", "count"),
                mean_sample_fee=("sample_feature_fee", "mean"),
                mean_full_fee=("full_feature_fee", "mean"),
                mean_u_per_m=("utility_per_target_positive", "mean"),
            )
        )
        sel_sum.to_csv(out_dir / "summary_3_1_selections.csv", index=False)

        # Reversed predicate pairs check (FEVER & Movie)
        rev_tasks = {"fever_supports", "fever_refutes", "movie_positive", "movie_negative"}
        rev_sum = (
            df31_prim[df31_prim["task_id"].isin(rev_tasks)]
            .groupby(["task_id", "query_regime", "arm"], as_index=False)
            .agg(
                mean_u_per_m=("utility_per_target_positive", "mean"),
                mean_quota_recall=("quota_recall", "mean"),
                mean_cost=("cost", "mean"),
            )
        )
        rev_sum.to_csv(out_dir / "summary_3_1_reversed_pairs.csv", index=False)

    # --- 3.2a Same-History Action Valuation ---
    p32a = runs_dir / "part3_2a_same_history_voi.csv"
    if p32a.exists():
        df32a = pd.read_csv(p32a)
        df32a["query_regime"] = np.where(df32a["limit_k"] < 0, "exhaustive", "finite_quota")
        cov = (
            df32a.groupby(
                ["action_scope", "query_regime", "checkpoint_frac", "checkpoint_status"],
                as_index=False,
            )
            .size()
            .rename(columns={"size": "count"})
        )
        cov.to_csv(out_dir / "summary_3_2a_checkpoint_coverage.csv", index=False)

        active = df32a[df32a["checkpoint_status"] == "active"].copy()
        s32a = active.groupby(
            ["action_scope", "query_regime", "eval_unit", "valuer"], as_index=False
        ).agg(
            n_active=("task_id", "count"),
            mean_spearman=("spearman_rho", "mean"),
            median_spearman=("spearman_rho", "median"),
            abstain_rate=("top1_abstained", "mean"),
            positive_hit_rate=("top1_positive_hit", "mean"),
            negative_harm_rate=("top1_negative_harm", "mean"),
            mean_realized_roi=("top1_realized_roi", "mean"),
            mean_regret=("top1_regret_per_cost", "mean"),
            agree_vs_global=("top1_agree_vs_global_risk", "mean"),
            agree_vs_perfect=("top1_agree_vs_perfect_voi_k", "mean"),
        )
        s32a.to_csv(out_dir / "summary_3_2a_valuers.csv", index=False)

    # --- 3.2b Five-Arm Quota Replacement Ladder ---
    p32b = runs_dir / "part3_2b_quota_escalation.csv"
    if p32b.exists():
        df32b = pd.read_csv(p32b)
        df32b["query_regime"] = np.where(df32b["limit_k"] < 0, "exhaustive", "finite_quota")

        # Adjacent ladder step contrasts (isolating each single mechanism!)
        ladder_pairs = [
            ("no_review", "global_risk"),
            ("global_risk", "perfect_voi_k"),
            ("perfect_voi_k", "paired_voi_no_guard"),
            ("paired_voi_no_guard", "paired_voi_guarded"),
            ("global_risk", "paired_voi_guarded"),
            ("no_review", "paired_voi_guarded"),
        ]
        ladder_dfs = []
        for base_a, cmp_a in ladder_pairs:
            t_df = _paired_contrast_table(
                df32b,
                arm_col="arm",
                baseline_arm=base_a,
                compare_arms=[cmp_a],
                group_cols=["query_regime", "objective"],
                pair_keys=["task_id", "budget_mult", "limit_k", "objective", "seed"],
                n_boot=n_boot,
                seed=boot_seed,
            )
            ladder_dfs.append(t_df)
        pd.concat(ladder_dfs, ignore_index=True).to_csv(
            out_dir / "summary_3_2b_ladder_contrasts.csv", index=False
        )

        by_bl = df32b.groupby(["query_regime", "budget_mult", "arm"], as_index=False).agg(
            mean_u_per_m=("utility_per_target_positive", "mean"),
            mean_quota_recall=("quota_recall", "mean"),
            mean_precision=("precision", "mean"),
            mean_cost=("cost", "mean"),
            mean_calls_4b=("calls_4b", "mean"),
            mean_calls_9b=("calls_9b", "mean"),
        )
        by_bl.to_csv(out_dir / "summary_3_2b_by_budget.csv", index=False)

    # --- 3.3 Joint Wave Adaptation & Group Funnel ---
    p33 = runs_dir / "part3_3_joint_adaptation.csv"
    if p33.exists():
        df33 = pd.read_csv(p33)
        df33["query_regime"] = np.where(df33["limit_k"] < 0, "exhaustive", "finite_quota")
        all_other_arms = [a for a in sorted(df33["arm"].unique()) if a != "static_s0_0p8b"]
        c33 = _paired_contrast_table(
            df33,
            arm_col="arm",
            baseline_arm="static_s0_0p8b",
            compare_arms=all_other_arms,
            group_cols=["query_regime", "objective", "budget_mult"],
            pair_keys=["task_id", "budget_mult", "limit_k", "objective", "seed"],
            n_boot=n_boot,
            seed=boot_seed,
        )
        c33.to_csv(out_dir / "summary_3_3_vs_static0p8b.csv", index=False)

        # Key joint ablation contrasts vs joint_s0_only and unibays_two_stage
        abl_dfs = []
        for base_a in (
            "joint_s0_only",
            "unibays_two_stage",
            "joint_tier_first",
            "joint_structure_fixed_4b",
        ):
            t_df = _paired_contrast_table(
                df33,
                arm_col="arm",
                baseline_arm=base_a,
                compare_arms=["joint_full"],
                group_cols=["query_regime", "objective"],
                pair_keys=["task_id", "budget_mult", "limit_k", "objective", "seed"],
                n_boot=n_boot,
                seed=boot_seed,
            )
            abl_dfs.append(t_df)
        pd.concat(abl_dfs, ignore_index=True).to_csv(
            out_dir / "summary_3_3_joint_ablations.csv", index=False
        )

        # Prior sensitivity summary
        ps_df = _paired_contrast_table(
            df33,
            arm_col="arm",
            baseline_arm="joint_full",
            compare_arms=["joint_full__cold_start", "joint_full__main1_pooled"],
            group_cols=["query_regime", "objective"],
            pair_keys=["task_id", "budget_mult", "limit_k", "objective", "seed"],
            n_boot=n_boot,
            seed=boot_seed,
        )
        ps_df.to_csv(out_dir / "summary_3_3_prior_sensitivity.csv", index=False)

    p33f = runs_dir / "part3_3_group_funnel.csv"
    if p33f.exists():
        df33f = pd.read_csv(p33f)
        f_sum = (
            df33f[df33f["arm"] == "joint_full"]
            .groupby(["task_id"], as_index=False)
            .agg(
                total_frozen_groups=("total_frozen_groups", "mean"),
                partition_contained_groups=("partition_contained_groups", "mean"),
                post_sample_viable_groups=("post_sample_viable_groups", "mean"),
                dispatched_groups=("dispatched_groups", "mean"),
                ungrouped_s0_share=("ungrouped_s0_fallback_item_share", "mean"),
            )
        )
        f_sum.to_csv(out_dir / "summary_3_3_group_funnel.csv", index=False)

    # --- 3.4a Paid Online Calibration ---
    p34a = runs_dir / "part3_4a_paid_calibration.csv"
    if p34a.exists():
        df34a = pd.read_csv(p34a)
        df34a["domain_split"] = np.where(
            df34a["task_group"] == "semceb_transfer", "semceb_transfer", "external_complete"
        )
        c34a_vs_frozen = _paired_contrast_table(
            df34a,
            arm_col="arm",
            baseline_arm="frozen_transfer_platt",
            compare_arms=[
                "raw_uncalibrated",
                "paid_probe_only_16",
                "paid_probe_only_32",
                "paid_ipw_platt_16",
                "paid_ipw_platt_32",
            ],
            group_cols=["domain_split", "target_tier", "objective"],
            pair_keys=["task_id", "target_tier", "budget_mult", "limit_k", "objective", "seed"],
            n_boot=n_boot,
            seed=boot_seed,
        )
        c34a_vs_frozen.to_csv(out_dir / "summary_3_4a_vs_frozen.csv", index=False)

        # Pure calibration update gain: paid_ipw_platt_m vs paid_probe_only_m
        pure_dfs = []
        for m in (16, 32):
            pure_dfs.append(
                _paired_contrast_table(
                    df34a,
                    arm_col="arm",
                    baseline_arm=f"paid_probe_only_{m}",
                    compare_arms=[f"paid_ipw_platt_{m}"],
                    group_cols=["domain_split", "target_tier", "objective"],
                    pair_keys=[
                        "task_id",
                        "target_tier",
                        "budget_mult",
                        "limit_k",
                        "objective",
                        "seed",
                    ],
                    n_boot=n_boot,
                    seed=boot_seed,
                )
            )
        pd.concat(pure_dfs, ignore_index=True).to_csv(
            out_dir / "summary_3_4a_pure_calibration_gain.csv", index=False
        )

        # Five-stage feasibility funnel
        funnel_34a = (
            df34a[df34a["arm"].str.startswith("paid_")]
            .groupby(["arm", "target_tier", "budget_mult", "cal_status"], as_index=False)
            .agg(
                runs=("task_id", "count"),
                mean_req=("cal_requested_size", "mean"),
                mean_planned=("cal_planned_size", "mean"),
                mean_paid=("cal_paid_pair_count", "mean"),
                mean_valid=("cal_valid_pair_count", "mean"),
                mean_probe_cost=("cal_probe_cost", "mean"),
            )
        )
        funnel_34a.to_csv(out_dir / "summary_3_4a_feasibility_funnel.csv", index=False)

    # --- 3.4b Selective Quality Certification ---
    p34b = runs_dir / "part3_4b_certification.csv"
    if p34b.exists():
        df34b = pd.read_csv(p34b)
        s34b = (
            df34b[df34b["epsilon_regime"] == "online_m_star_free"]
            .groupby(["query_type", "limit_k", "cell_id", "budget_mult"], as_index=False)
            .agg(
                runs=("task_id", "count"),
                certified_rate=("status", lambda s: float((s == "certified").mean())),
                violated_rate=("status", lambda s: float((s == "violated").mean())),
                uncertified_rate=("status", lambda s: float((s == "uncertified").mean())),
                false_cert_count=("false_certification", "sum"),
                mean_audit_draws=("audit_draws", "mean"),
                mean_reused_draws=("reused_draws", "mean"),
                mean_audit_cost=("audit_cost", "mean"),
                mean_total_cost=("total_cost", "mean"),
                mean_true_regret=("true_proxy_regret", "mean"),
            )
        )
        s34b.to_csv(out_dir / "summary_3_4b_certification.csv", index=False)

    # --- 3.5 Live Dual-GPU Verification ---
    p35 = runs_dir / "part3_5_live_gpu.csv"
    if p35.exists():
        df35 = pd.read_csv(p35)
        s35 = df35.groupby(["run_group", "strategy"], as_index=False).agg(
            trajectories=("task_id", "count"),
            audit_trace_valid_rate=("audit_ok", "mean"),
            predicted_budget_adherence_rate=("predicted_budget_adherent", "mean"),
            actual_wallclock_overspend_rate=("actual_wallclock_overspend", "mean"),
            mean_overspend_cs=("actual_overspend_card_sec", "mean"),
            max_overspend_cs=("actual_overspend_card_sec", "max"),
            mean_final_wave_overspend_share=("final_wave_overspend_share", "mean"),
            total_unfulfilled_commitments=("unfulfilled_commitments_count", "sum"),
            mean_pred_vs_meas_bias_pct=("pred_vs_meas_bias_pct", "mean"),
            mean_wall_clock_sec=("wall_clock_sec", "mean"),
            mean_dm_wall_sec=("dm_exclusive_wall_sec", "mean"),
            mean_scheduler_cpu_sec=("scheduler_cpu_sec", "mean"),
            mean_live_u_per_m=("utility_per_target_positive", "mean"),
            mean_replay_u_per_m=("replay_utility_per_target", "mean"),
            mean_abs_u_diff=("live_minus_replay_u_per_target", lambda s: float(np.mean(np.abs(s)))),
        )
        s35.to_csv(out_dir / "summary_3_5_live_gpu.csv", index=False)

    print(f"[analyze] summary tables written to {out_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Main 3 CSV outputs.")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--out-dir", type=Path, default=SUMMARY_DIR)
    args = parser.parse_args()
    analyze_all(args.runs_dir, args.out_dir)


if __name__ == "__main__":
    main()
