"""Render editorial figures for Main 3 (external-gold / vNext Stages A0-A3) strictly from frozen CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.main2.plot import BLUE, GOLD, GREY, INK, PALETTE, RED, STYLE, TEAL, guide, panels, save

DEST_DEFAULT = Path("docs/experiments/main3/external-gold/figures")


def plot_s30_cost_surface(dest: Path) -> None:
    qdf = pd.read_csv("runs/calibration/hardware-cost-surface-v1/quadratic_fits.csv")
    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   双卡 A800 长度-费率 U 型曲线（W=32 满批拟合，4 档模型）",
        "B   单次调用固定启动开销 a₀(W) 随批大小 W 的摊销（4 档模型）",
    )

    lengths = np.geomspace(96, 16384, 160)
    tier_specs = [
        ("tdec_0p8b", "0.8B", BLUE),
        ("tdec_2b", "2B", TEAL),
        ("tdec_4b", "4B", GOLD),
        ("tdec_9b", "9B", RED),
    ]
    for tid, label, col in tier_specs:
        row32 = qdf[(qdf["tier"] == tid) & (qdf["wave_size"] == 32)].iloc[0]
        ktok = lengths / 1000.0
        per_call = row32["a0_sec"] + row32["a1_sec_per_ktok"] * ktok + row32["a2_sec_per_ktok2"] * (ktok**2)
        rate_mtok = per_call / (lengths / 1e6)
        a.plot(lengths, rate_mtok, color=col, lw=2.2, label=f"T-Decision-1-{label} (W=32)")

    a.set_xscale("log")
    a.set_xlabel("单次请求输入长度 L (tokens，对数刻度)")
    a.set_ylabel("等效单位 Token 墙钟费率 (卡秒 / Mtok)")
    a.set_ylim(0, 175)
    a.legend(loc="upper center", ncol=2, fontsize=9.5)

    for tid, label, col in tier_specs:
        sub = qdf[qdf["tier"] == tid].sort_values("wave_size")
        b.plot(
            sub["wave_size"],
            sub["a0_sec"] * 1000.0,
            color=col,
            lw=2.1,
            marker="o",
            ms=5.5,
            label=f"T-Decision-1-{label}",
        )
    b.set_xscale("log", base=2)
    b.set_xticks([1, 4, 8, 16, 32, 64])
    b.set_xticklabels(["1", "4", "8", "16", "32", "64"])
    b.set_xlabel("波次批大小 W")
    b.set_ylabel("均摊每请求固定开销 a₀(W) (毫秒 / 请求)")
    b.legend(loc="upper right", fontsize=9.5)
    save(fig, dest, "s30-hardware-cost-surface")


def plot_s31_stage_a1(dest: Path) -> None:
    tdf = pd.read_csv("runs/main3/vnext-a1/stage_a1_by_task.csv")
    hw = tdf[tdf["cost_mode"] == "hardware_surface"].copy()

    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   全额查询（Exhaustive）：6 道外部自然题等权效用曲线",
        "B   定额查询（LIMIT 0.25 M*）：6 道外部自然题等权效用曲线",
    )

    arm_specs = [
        ("static_s0_0p8b", GREY, "--", "o", "静态随机 S0 (0.8B)"),
        ("static_bm25_0p8b", "#5c6f84", ":", "v", "静态 BM25 降序 (0.8B)"),
        ("unibays_two_stage", GOLD, "-.", "s", "UniBays 式两阶段级联"),
        ("legacy_joint_s0_only", BLUE, "--", "^", "旧版 joint_s0_only"),
        ("vnext_s0_only", TEAL, "-", "D", "新版 vNext S0 Only"),
    ]
    for ax, lim_lbl in ((a, "exhaustive"), (b, "0.25")):
        sub = hw[hw["limit_label"] == lim_lbl].groupby(["budget_mult", "arm"], as_index=False)["u_norm"].mean()
        for arm, col, ls, mk, lab in arm_specs:
            s_a = sub[sub["arm"] == arm].sort_values("budget_mult")
            ax.plot(
                s_a["budget_mult"],
                s_a["u_norm"],
                color=col,
                ls=ls,
                marker=mk,
                lw=2.3 if arm == "vnext_s0_only" else 1.7,
                ms=6.0 if arm == "vnext_s0_only" else 5.0,
                label=lab,
            )
        guide(ax, y=0.0)
        ax.set_xticks([0.15, 0.60, 2.00])
        ax.set_xticklabels(["0.15×", "0.60×", "2.00×"])
        ax.set_xlabel("预算倍率（相对全表 0.8B S0 成本）")
        ax.set_ylabel("任务等权归一化效用 U / M_target")
    a.legend(loc="lower right", fontsize=9.2)
    save(fig, dest, "s31-stage-a1-s0")


def plot_s32_stage_a2(dest: Path) -> None:
    tdf = pd.read_csv("runs/main3/vnext-a2/stage_a2_natural_by_task.csv")
    hw = tdf[tdf["cost_mode"] == "hardware_surface"].copy()
    sw = pd.read_csv("runs/main3/vnext-a2/stage_a2_sweep_positive_summary.csv")
    sw["group_calls"] = sw["s1_calls"] + sw["s2_calls"]

    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   自然六题分组消融（0.60× 与 2.00× 全额查询 U / M*）",
        "B   受控选择率扫描（0.60×）：稀疏区放行与高密区自动退出",
    )

    arms = [
        ("A2.0_s0_only", "A2.0\nS0基线", GREY),
        ("A2.1_uniform_rate", "A2.1\n线性费率*", RED),
        ("A2.1_tok90", "A2.1_tok90\n规则预筛*", GOLD),
        ("A2.2_hw_prescreen", "A2.2\n长度曲面预筛", TEAL),
        ("A2.3_hw_length_risk", "A2.3\n+长度风险", BLUE),
    ]
    ex = hw[(hw["limit_label"] == "exhaustive") & (hw["budget_mult"].isin([0.6, 2.0]))]
    means = ex.groupby(["budget_mult", "arm"])["u_norm"].mean().unstack("arm")

    x = np.arange(len(arms))
    w = 0.35
    v06 = [means.loc[0.6, k] for k, _, _ in arms]
    v20 = [means.loc[2.0, k] for k, _, _ in arms]
    cols = [c for _, _, c in arms]
    a.bar(x - w / 2, v06, width=w, color=cols, alpha=0.68, label="0.60× 全额")
    a.bar(x + w / 2, v20, width=w, color=cols, alpha=1.0, edgecolor=INK, lw=0.7, label="2.00× 全额")
    a.set_xticks(x)
    a.set_xticklabels([lbl for _, lbl, _ in arms], fontsize=9.3)
    a.set_ylabel("6 题等权归一化效用 U / M* (*含 Enron 硬预算超支)")
    a.set_ylim(0.0, 0.60)
    a.legend(loc="upper left", fontsize=9.5)

    sw06 = sw[sw["budget_mult"] == 0.6].groupby(["target_selectivity", "arm"], as_index=False)["group_calls"].mean()
    xs_sel = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
    x_pos = np.arange(len(xs_sel))
    for arm, col, ls, mk, lab in [
        ("A2.1_uniform_rate", RED, "--", "s", "A2.1 统一线性费率"),
        ("A2.1_tok90", GOLD, "-.", "^", "A2.1 + tok≤0.90 预筛"),
        ("A2.2_hw_prescreen", TEAL, "-", "D", "A2.2 硬件曲面 + 摊销预筛"),
        ("A2.3_hw_length_risk", BLUE, ":", "o", "A2.3 + 长度条件风险"),
    ]:
        s_b = sw06[sw06["arm"] == arm].set_index("target_selectivity").reindex(xs_sel)
        b.plot(
            x_pos,
            s_b["group_calls"],
            color=col,
            ls=ls,
            marker=mk,
            lw=2.3 if arm == "A2.2_hw_prescreen" else 1.7,
            ms=6.0 if arm == "A2.2_hw_prescreen" else 5.0,
            label=lab,
        )
    b.set_xticks(x_pos)
    b.set_xticklabels(["1%", "2%", "5%", "10%", "20%", "30%"])
    b.set_xlabel("构造负载目标选择率（金标对优化器隐藏）")
    b.set_ylabel("平均派发判组次数 (S1 + S2)")
    b.legend(loc="upper right", fontsize=9.2)
    save(fig, dest, "s32-stage-a2-groups")


def plot_s33_stage_a3(dest: Path) -> None:
    cdf = pd.read_csv("runs/main3/vnext-a3/stage_a3_contrasts.csv")

    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   全额查询：直接复用 9B 锚点收益 (A3.2 − A3.1)",
        "B   全额查询：纯校准概率更新净增益 (A3.3 − A3.2)",
    )

    regs = [("in_domain", "同域校准\n(in_domain)"), ("loto", "跨任务留一\n(loto)"), ("cold_start", "零样本冷启动\n(cold_start)")]
    x = np.arange(len(regs))
    w = 0.26
    for ax, con_name in ((a, "anchor_reuse_vs_offline_beta"), (b, "pure_calibration_update_gain")):
        sub = cdf[(cdf["limit_label"] == "exhaustive") & (cdf["contrast"] == con_name)]
        for i, (bm, col, lab) in enumerate([(0.15, GREY, "0.15×"), (0.60, TEAL, "0.60×"), (2.00, GOLD, "2.00×")]):
            vals = [
                float(sub[(sub["regime"] == rk) & (sub["budget_mult"] == bm)]["delta_u_gold"].iloc[0])
                for rk, _ in regs
            ]
            ax.bar(x + (i - 1) * w, vals, width=w, color=col, label=f"{lab} 预算")
        guide(ax, y=0.0)
        ax.set_xticks(x)
        ax.set_xticklabels([rl for _, rl in regs], fontsize=9.8)
        ax.set_ylabel("6 题等权金标效用差 Δ(U / M*)")
        ax.set_ylim(-0.07, 0.13)
    a.legend(loc="upper left", fontsize=9.5)
    save(fig, dest, "s33-stage-a3-calibration")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Main 3 external-gold editorial figures.")
    ap.add_argument("--dest", type=Path, default=DEST_DEFAULT)
    args = ap.parse_args()
    plot_s30_cost_surface(args.dest)
    plot_s31_stage_a1(args.dest)
    plot_s32_stage_a2(args.dest)
    plot_s33_stage_a3(args.dest)
    print(f"Rendered 4 editorial figures -> {args.dest}")


if __name__ == "__main__":
    main()
