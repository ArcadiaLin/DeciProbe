"""Render the four Main 3 editorial figures strictly from frozen CSV artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.main2.plot import BLUE, GOLD, GREY, INK, RED, STYLE, TEAL, guide, panels, save

RUNS_DIR = Path("runs/main3")
DOC_FIG_DIR = Path("docs/experiments/main3/figures")


def plot_online_partition(runs_dir: Path, dest: Path) -> None:
    df = pd.read_csv(runs_dir / "part3_1_online_partition.csv")
    primary_groups = {"external_complete", "semceb_entity_split", "semceb_transfer"}
    prim = df[df["task_group"].isin(primary_groups)].copy()
    prim["query_regime"] = np.where(prim["limit_k"] < 0, "exhaustive", "finite_quota")

    fig, a, b = panels(
        "A   亚全表与定额预算下的在线选桶效用（17 道完整标签任务等权均值）",
        "B   反向谓词对（FEVER / Movie）：静态 BM25 踩空与在线效用选桶恢复",
    )

    # Panel A: mean U/M_target vs budget_mult on finite_quota (and exhaustive dashed for main arm)
    fq = prim[prim["query_regime"] == "finite_quota"]
    by_ba = (
        fq.groupby(["task_id", "budget_mult", "arm"], as_index=False)["utility_per_target_positive"]
        .mean()
        .groupby(["budget_mult", "arm"], as_index=False)["utility_per_target_positive"]
        .mean()
    )
    arm_styles = [
        ("unpartitioned_random", GREY, "--", "o", "不分桶随机扫描"),
        ("static_bm25_desc", "#7b8a97", ":", "v", "静态 BM25 降序"),
        ("always_bge_upfront", RED, "-.", "x", "始终预付 BGE-M3"),
        ("online_cost_driven", GOLD, "--", "s", "在线成本驱动选桶"),
        ("online_utility_driven", TEAL, "-", "D", "在线效用驱动选桶（主方案）"),
        ("full_feature_info_control", BLUE, ":", "^", "完整特征信息对照"),
    ]
    for arm, col, ls, mk, lab in arm_styles:
        sub = by_ba[by_ba["arm"] == arm].sort_values("budget_mult")
        if sub.empty:
            continue
        a.plot(
            sub["budget_mult"],
            sub["utility_per_target_positive"],
            linestyle=ls,
            marker=mk,
            color=col,
            lw=2.4 if arm == "online_utility_driven" else 1.7,
            ms=6.5 if arm == "online_utility_driven" else 5.5,
            label=lab,
            zorder=5 if arm == "online_utility_driven" else 3,
        )
    a.set(
        xlabel="预算倍率 B / C(0.8B)",
        ylabel="任务等权平均效用 U / M_target",
    )
    a.set_xticks([0.15, 0.30, 0.60, 1.00])
    a.grid(axis="x", color="#e3e9ef")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.8)

    # Panel B: Reversed predicate pairs (FEVER & Movie) at tight budget 0.30x
    rev_tasks = ["fever_supports", "fever_refutes", "movie_positive", "movie_negative"]
    rev_labels = ["FEVER\n支持", "FEVER\n反驳", "Movie\n正向", "Movie\n负向"]
    rev = prim[(prim["task_id"].isin(rev_tasks)) & (np.isclose(prim["budget_mult"], 0.30))]
    rev_agg = (
        rev.groupby(["task_id", "arm"], as_index=False)["utility_per_target_positive"]
        .mean()
        .pivot(index="task_id", columns="arm", values="utility_per_target_positive")
        .reindex(rev_tasks)
    )
    bar_arms = [
        ("unpartitioned_random", GREY, "随机扫描"),
        ("static_bm25_desc", RED, "静态 BM25 降序"),
        ("online_utility_driven", TEAL, "在线效用选桶"),
    ]
    x = np.arange(len(rev_tasks))
    w = 0.25
    for idx, (arm, col, lab) in enumerate(bar_arms):
        if arm not in rev_agg.columns:
            continue
        vals = rev_agg[arm].to_numpy(dtype=float)
        bars = b.bar(x + (idx - 1) * w, vals, w, color=col, label=lab)
        b.bar_label(bars, fmt="%.2f", padding=2, fontsize=8.0)
    guide(b, 0.0)
    b.set_xticks(x, rev_labels)
    b.set(ylabel="0.30× 预算下平均效用 U / M_target")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.8)

    save(fig, dest, "online_partition_quota")


def plot_quota_replacement_voi(runs_dir: Path, dest: Path) -> None:
    df32a = pd.read_csv(runs_dir / "part3_2a_same_history_voi.csv")
    df32b = pd.read_csv(runs_dir / "part3_2b_quota_escalation.csv")

    fig, a, b = panels(
        "A   3.2a 同观测历史动作估值：秩相关与有害升级比例",
        "B   3.2b 五臂闭环阶梯：全额 vs 定额（LIMIT K）效用跃升",
    )

    # Panel A: 3.2a S0 cross-tier upgrades on finite_quota vs exhaustive
    act = df32a[
        (df32a["checkpoint_status"] == "active")
        & (df32a["action_scope"] == "s0_cross_tier_upgrades")
        & (df32a["eval_unit"] == "strict_immediate_step")
    ].copy()
    act["query_regime"] = np.where(act["limit_k"] < 0, "exhaustive", "finite_quota")
    val_order = ["global_risk", "perfect_voi_k", "paired_voi"]
    val_labels = [
        "GlobalRisk\n(忽略 K 与噪声)",
        "PerfectVOI-K\n(含替补 μ)",
        "PairedVOI\n(含 μ + 相关误差)",
    ]
    fq_a = (
        act[act["query_regime"] == "finite_quota"]
        .groupby("valuer", as_index=False)[
            ["spearman_rho", "top1_positive_hit", "top1_negative_harm"]
        ]
        .mean()
    )
    fq_a = fq_a.set_index("valuer").reindex(val_order)

    x = np.arange(len(val_order))
    w = 0.25
    metrics_a = [
        ("spearman_rho", BLUE, "Spearman 秩相关 ρ"),
        ("top1_positive_hit", TEAL, "首动作正收益命中率"),
        ("top1_negative_harm", RED, "首动作有害升级比例"),
    ]
    for idx, (col_m, color, lab) in enumerate(metrics_a):
        vals = fq_a[col_m].fillna(0.0).to_numpy(dtype=float)
        bars = a.bar(x + (idx - 1) * w, vals, w, color=color, label=lab)
        a.bar_label(bars, fmt="%.2f", padding=2, fontsize=8.0)
    guide(a, 0.0)
    a.set_xticks(x, val_labels)
    a.set(ylabel="定额同历史检查点均值（17 题 × 4 权重）")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.4)

    # Panel B: 3.2b 5-arm ladder delta relative to no_review under exhaustive vs finite_quota
    df32b["query_regime"] = np.where(df32b["limit_k"] < 0, "exhaustive", "finite_quota")
    arm_order = [
        "no_review",
        "global_risk",
        "perfect_voi_k",
        "paired_voi_no_guard",
        "paired_voi_guarded",
    ]
    arm_short = ["①无复核", "②全局风险", "③完美VOI-K", "④配对无护栏", "⑤配对+护栏"]
    t_avg = (
        df32b.groupby(["query_regime", "task_id", "arm"], as_index=False)[
            "utility_per_target_positive"
        ]
        .mean()
        .groupby(["query_regime", "arm"], as_index=False)["utility_per_target_positive"]
        .mean()
        .pivot(index="arm", columns="query_regime", values="utility_per_target_positive")
        .reindex(arm_order)
    )
    x2 = np.arange(len(arm_order))
    for reg, col, offset, lab in (
        ("exhaustive", BLUE, -0.18, "全额查询（K = ∞）"),
        ("finite_quota", TEAL, 0.18, "定额查询（LIMIT K）"),
    ):
        if reg not in t_avg.columns:
            continue
        base_val = float(t_avg.loc["no_review", reg])
        deltas = t_avg[reg].to_numpy(dtype=float) - base_val
        bars = b.bar(x2 + offset, deltas, 0.34, color=col, label=lab)
        labels = ["" if abs(v) < 1e-9 else f"{v:+.3f}" for v in deltas]
        b.bar_label(bars, labels=labels, padding=2, fontsize=7.6)
    guide(b, 0.0)
    b.set_xticks(x2, arm_short)
    b.set(ylabel="相对无复核基线的效用增量 ΔU / M_target")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.8)

    save(fig, dest, "quota_replacement_voi")


def plot_joint_adaptation(runs_dir: Path, dest: Path) -> None:
    df33 = pd.read_csv(runs_dir / "part3_3_joint_adaptation.csv")
    df33["query_regime"] = np.where(df33["limit_k"] < 0, "exhaustive", "finite_quota")

    fig, a, b = panels(
        "A   多结构 × 多档位波次联合控制：6 档预算效用前沿（10 题等权）",
        "B   同框架联合消融与先验敏感性（相对 Static 0.8B 增量）",
    )

    # Panel A: budget curves for U_bal averaged over exhaustive + finite_quota
    sub_bal = df33[df33["objective"] == "U_bal"]
    curve = (
        sub_bal.groupby(["task_id", "budget_mult", "arm"], as_index=False)[
            "utility_per_target_positive"
        ]
        .mean()
        .groupby(["budget_mult", "arm"], as_index=False)["utility_per_target_positive"]
        .mean()
    )
    series_a = [
        ("static_s0_0p8b", GREY, "--", "o", "Static S0 (0.8B)"),
        ("static_s0_4b", "#94a3b8", ":", "^", "Static S0 (4B)"),
        ("unibays_two_stage", RED, "-.", "x", "UniBays 两阶段"),
        ("interleaved_band_cascade", GOLD, "--", "v", "BandCascade"),
        ("probe_select_freeze", "#8b5cf6", ":", "P", "ProbeSelectFreeze"),
        ("joint_s0_only", BLUE, "-", "s", "Joint S0-Only"),
        ("joint_full", TEAL, "-", "D", "Joint Full（主方案）"),
    ]
    for arm, col, ls, mk, lab in series_a:
        s = curve[curve["arm"] == arm].sort_values("budget_mult")
        if s.empty:
            continue
        a.plot(
            s["budget_mult"],
            s["utility_per_target_positive"],
            linestyle=ls,
            marker=mk,
            color=col,
            lw=2.5 if arm == "joint_full" else 1.6,
            ms=6.5 if arm == "joint_full" else 5.0,
            label=lab,
            zorder=5 if arm == "joint_full" else 3,
        )
    a.set_xscale("log")
    a.xaxis.set_minor_formatter(plt.NullFormatter())
    a.set_xticks(
        [0.15, 0.30, 0.60, 1.00, 2.00, 3.50], ["0.15×", "0.30×", "0.60×", "1.0×", "2.0×", "3.5×"]
    )
    a.set(
        xlabel="预算倍率 B / C(0.8B)（对数坐标）",
        ylabel="10 题等权平均效用 U / M_target（U_bal）",
    )
    a.grid(axis="x", color="#e3e9ef")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.0)

    # Panel B: Joint ablation & prior sensitivity delta vs static_s0_0p8b
    abl_arms = [
        ("unibays_two_stage", "UniBays\n两阶段", RED),
        ("joint_structure_fixed_0p8b", "固定 0.8B\n多结构", GREY),
        ("joint_structure_fixed_4b", "固定 4B\n多结构", "#64748b"),
        ("joint_tier_first", "先定档\n再选结构", GOLD),
        ("joint_s0_only", "联合多档\n仅 S0", BLUE),
        ("joint_full__cold_start", "Joint Full\n冷启动先验", "#14b8a6"),
        ("joint_full", "Joint Full\ncal_loto", TEAL),
        ("joint_full__main1_pooled", "Joint Full\nMain1 汇总", "#0f766e"),
    ]
    t_m = (
        df33.groupby(["task_id", "arm"], as_index=False)["utility_per_target_positive"]
        .mean()
        .groupby("arm", as_index=False)["utility_per_target_positive"]
        .mean()
        .set_index("arm")["utility_per_target_positive"]
    )
    base_08 = float(t_m.get("static_s0_0p8b", 0.0))
    y_pos = np.arange(len(abl_arms))
    vals = [float(t_m.get(arm, np.nan)) - base_08 for arm, _, _ in abl_arms]
    cols = [c for _, _, c in abl_arms]
    labs = [lb for _, lb, _ in abl_arms]
    bars = b.barh(y_pos, vals, color=cols, height=0.62)
    b.bar_label(bars, fmt="%+.3f", padding=3, fontsize=8.2)
    b.axvline(0.0, color=INK, lw=1.0, ls="--")
    b.set_yticks(y_pos, labs)
    b.invert_yaxis()
    b.set(xlabel="相对 Static S0 (0.8B) 的均值效用增量 ΔU / M_target")

    save(fig, dest, "joint_wave_adaptation")


def plot_calibration_and_live_gpu(runs_dir: Path, dest: Path) -> None:
    p34a = runs_dir / "part3_4a_paid_calibration.csv"
    p35 = runs_dir / "part3_5_live_gpu.csv"
    df34a = pd.read_csv(p34a)
    df35 = pd.read_csv(p35) if p35.exists() else pd.DataFrame()

    fig, a, b = panels(
        "A   3.4a 付费在线校准效应分解：纯探针 vs IPW-Platt 更新",
        "B   3.5 双卡实机核验：预测卡秒 vs 实测墙钟与 W=1/W=32 权衡",
    )

    # Panel A: delta vs frozen_transfer_platt on semceb_transfer vs external_complete
    df34a["domain_split"] = np.where(
        df34a["task_group"] == "semceb_transfer", "SemCEB 跨题迁移 (7题)", "外部同域校准 (8题)"
    )
    agg34 = (
        df34a.groupby(["domain_split", "task_id", "arm"], as_index=False)[
            "utility_per_target_positive"
        ]
        .mean()
        .groupby(["domain_split", "arm"], as_index=False)["utility_per_target_positive"]
        .mean()
        .pivot(index="arm", columns="domain_split", values="utility_per_target_positive")
    )
    arms_a = [
        ("raw_uncalibrated", "未校准"),
        ("paid_probe_only_16", "纯探针\nm=16"),
        ("paid_ipw_platt_16", "IPW-Platt\nm=16"),
        ("paid_probe_only_32", "纯探针\nm=32"),
        ("paid_ipw_platt_32", "IPW-Platt\nm=32"),
    ]
    x = np.arange(len(arms_a))
    for idx, (dom, col) in enumerate(
        [("SemCEB 跨题迁移 (7题)", TEAL), ("外部同域校准 (8题)", BLUE)]
    ):
        if dom not in agg34.columns:
            continue
        base_f = float(agg34.loc["frozen_transfer_platt", dom])
        deltas = [float(agg34.loc[arm, dom]) - base_f for arm, _ in arms_a]
        bars = a.bar(x + (idx - 0.5) * 0.36, deltas, 0.34, color=col, label=dom)
        a.bar_label(bars, fmt="%+.3f", padding=2, fontsize=7.6)
    guide(a, 0.0)
    a.set_xticks(x, [lb for _, lb in arms_a])
    a.set(ylabel="相对离线冻结 Platt 的增量 ΔU / M_target")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.6)

    # Panel B: Live GPU predicted vs measured cost scatter (primary_24 + wave_granularity_8)
    if not df35.empty:
        strat_meta = [
            ("live_static_s0_0p8b", GREY, "o", "Static 0.8B (W=32)"),
            ("live_unibays_two_stage_0p8b_4b", RED, "^", "UniBays 0.8B→4B"),
            ("live_joint_batched_w32", TEAL, "D", "Joint Full (W=32 主)"),
            ("live_joint_w32", BLUE, "P", "Joint Full (W=32 消融)"),
            ("live_joint_w1", GOLD, "s", "Joint Full (W=1 单步)"),
        ]
        lo = 2.0
        hi = max(float(df35["predicted_cost"].max()), float(df35["measured_cost"].max())) * 1.25
        b.plot([lo, hi], [lo, hi], ls="--", lw=1.2, color=GREY, zorder=1)
        for st, col, mk, lab in strat_meta:
            sub = df35[df35["strategy"] == st]
            if sub.empty:
                continue
            b.scatter(
                sub["predicted_cost"],
                sub["measured_cost"],
                s=52 if st == "live_joint_batched_w32" else 42,
                color=col,
                marker=mk,
                alpha=0.88,
                label=lab,
                zorder=4,
            )
        p24 = df35[df35["run_group"] == "primary_24"]
        bias = float(
            (p24["predicted_cost"].sum() - p24["measured_cost"].sum())
            / max(p24["measured_cost"].sum(), 1e-12)
            * 100.0
        )
        over_n = int(p24["actual_wallclock_overspend"].sum())
        audit_n = int(p24["audit_ok"].astype(bool).sum())
        b.set_xscale("log")
        b.set_yscale("log")
        b.xaxis.set_minor_formatter(plt.NullFormatter())
        b.yaxis.set_minor_formatter(plt.NullFormatter())
        ticks = [2, 5, 10, 25, 50, 100, 250]
        b.set_xticks(ticks, [str(t) for t in ticks])
        b.set_yticks(ticks, [str(t) for t in ticks])
        b.text(
            0.04,
            0.94,
            f"主轨迹通过 audit_trace = {audit_n}/{len(p24)}\n"
            f"预测/实测总偏差 = {bias:+.1f}%\n实测超支轨迹 = {over_n}/{len(p24)}",
            transform=b.transAxes,
            fontsize=8.6,
            color=INK,
            va="top",
        )
        b.set(
            xlim=(lo, hi),
            ylim=(lo, hi),
            xlabel="Catalog 预测结算卡秒（对数坐标）",
            ylabel="双卡实机独占墙钟结算卡秒（对数坐标）",
        )
        b.grid(axis="x", color="#e3e9ef")
        b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.1)
    else:
        b.text(0.5, 0.5, "待运行 3.5 双卡实机核验", ha="center", va="center", fontsize=11)

    save(fig, dest, "calibration_and_live_gpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Main 3 editorial figures from CSVs.")
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--dest", type=Path, default=DOC_FIG_DIR)
    args = parser.parse_args()

    plt.rcParams.update(
        {
            **STYLE,
            "font.family": [
                "DejaVu Sans",
                "Noto Sans CJK SC",
                "Noto Sans CJK JP",
                "WenQuanYi Micro Hei",
            ],
            "axes.unicode_minus": False,
        }
    )
    args.dest.mkdir(parents=True, exist_ok=True)
    if (args.runs_dir / "part3_1_online_partition.csv").exists():
        plot_online_partition(args.runs_dir, args.dest)
    if (args.runs_dir / "part3_2a_same_history_voi.csv").exists() and (
        args.runs_dir / "part3_2b_quota_escalation.csv"
    ).exists():
        plot_quota_replacement_voi(args.runs_dir, args.dest)
    if (args.runs_dir / "part3_3_joint_adaptation.csv").exists():
        plot_joint_adaptation(args.runs_dir, args.dest)
    if (args.runs_dir / "part3_4a_paid_calibration.csv").exists():
        plot_calibration_and_live_gpu(args.runs_dir, args.dest)
    print(f"[plot] Main 3 figures saved to {args.dest}", flush=True)


if __name__ == "__main__":
    main()
