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


def plot_s34_pilot3(dest: Path) -> None:
    df = pd.read_csv("runs/main3/vnext-a24-a25/pilot3_runs.csv")
    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   三题冒烟（0.60× 全额）：相对 A2.0 的净效用增量与探索占比",
        "B   三题冒烟（α=0.05）：常规 S1 / S2 派发扩展与零成本拦截",
    )

    tasks = [
        ("biodex_reaction", "BioDEX（长共享）\n探索 14.2s (3.0% B)\nA2.2 试探 20.1s"),
        ("movie_negative", "Movie−（短文本）\n探索 0.46s (2.2% B)\nA2.2 试探 0.07s"),
        ("enron_entity", "Enron-E（长成员）\n探索 0.00s (0.0% B)\nA2.2 试探 0.00s"),
    ]
    tasks_b = [
        ("biodex_reaction", "BioDEX\n（长共享侧）"),
        ("movie_negative", "Movie−\n（短文本）"),
        ("enron_entity", "Enron-E\n（长成员侧）"),
    ]
    arm_specs = [
        ("A2.2_hw_prescreen", -1.0, "A2.2 基线", GREY),
        ("A2.4_fixed_gate", 0.0, "A2.4/2.5 (α=0)", "#7b8fa1"),
        ("A2.4_fixed_gate", 0.05, "A2.4 (α=0.05)", BLUE),
        ("A2.4b_risk_fixed_gate", 0.05, "A2.4b (α=0.05)", GOLD),
        ("A2.5_gate_cal", 0.05, "A2.5 (α=0.05)", TEAL),
    ]
    x = np.arange(len(tasks))
    w = 0.155
    for idx, (arm, alp, lab, col) in enumerate(arm_specs):
        vals = []
        for tid, _ in tasks:
            sub = df[df["task_id"] == tid]
            u0 = float(sub[sub["arm"] == "A2.0_s0_only"]["u_norm"].iloc[0])
            u_a = float(sub[(sub["arm"] == arm) & (np.isclose(sub["alpha"], alp))]["u_norm"].iloc[0])
            vals.append(u_a - u0)
        bars = a.bar(x + (idx - 2) * w, vals, width=w, color=col, label=lab)
        if arm == "A2.5_gate_cal" and alp == 0.05:
            for bx, v in zip(bars, vals, strict=True):
                y_off = 0.003 if v >= 0 else -0.009
                a.text(bx.get_x() + bx.get_width() / 2, v + y_off, f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.0, color=INK)
    guide(a, y=0.0)
    a.set_xticks(x)
    a.set_xticklabels([tl for _, tl in tasks], fontsize=9.5)
    a.set_ylabel("相对 A2.0 的归一化效用增量 Δ(U / M*)")
    a.set_ylim(-0.038, 0.108)
    a.legend(loc="upper center", ncol=2, fontsize=8.4)

    # Panel B: Production S1 vs S2 calls at alpha=0.05 (BioDEX & Movie− vs Enron-E zero-cost block)
    b_arms = [
        ("A2.2_hw_prescreen", -1.0, "A2.2"),
        ("A2.4_fixed_gate", 0.05, "A2.4"),
        ("A2.5_gate_cal", 0.05, "A2.5"),
    ]
    x_b = np.arange(len(tasks))
    w_b = 0.24
    for idx, (arm, alp, lab) in enumerate(b_arms):
        s1_vals = []
        s2_vals = []
        for tid, _ in tasks:
            row = df[(df["task_id"] == tid) & (df["arm"] == arm) & (np.isclose(df["alpha"], alp))].iloc[0]
            s1_vals.append(int(row["prod_s1_calls"]))
            s2_vals.append(int(row["prod_s2_calls"]))
        pos = x_b + (idx - 1) * w_b
        b.bar(pos, s1_vals, width=w_b, color=BLUE, alpha=0.80, label="常规 S1 派发" if idx == 0 else None)
        b.bar(pos, s2_vals, width=w_b, bottom=s1_vals, color=TEAL, alpha=0.95, edgecolor=INK, lw=0.6, label="常规 S2 派发（门控校准解锁）" if idx == 0 else None)
        for px, v1, v2 in zip(pos, s1_vals, s2_vals, strict=True):
            tot = v1 + v2
            tag = f"{lab}\n({v2} S2)" if v2 > 0 else f"{lab}\n({tot})"
            b.text(px, tot + 18, tag, ha="center", va="bottom", fontsize=7.5, color=INK)
    b.set_xticks(x_b)
    b.set_xticklabels([tl for _, tl in tasks_b], fontsize=9.5)
    b.set_ylabel("常规执行阶段判组次数（不含探索前缀）")
    b.set_ylim(0, 1180)
    b.legend(loc="upper right", fontsize=8.8)
    save(fig, dest, "s34-a24-a25-pilot3")


def plot_s34_alpha_sweep(dest: Path) -> None:
    df = pd.read_csv("runs/main3/vnext-a24-a25/natural_sweep_runs.csv")
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(2, 3, figsize=(14.2, 7.8), dpi=220, sharex=True)
    fig.patch.set_facecolor("white")

    alphas = [0.0, 0.01, 0.03, 0.05, 0.10, 0.20]
    x_pos = np.arange(len(alphas))
    x_lbl = ["0", "0.01", "0.03", "0.05", "0.10", "0.20"]

    panels_spec = [
        (0, 0, 0.15, "exhaustive", "0.15× 全额查询"),
        (0, 1, 0.60, "exhaustive", "0.60× 全额查询"),
        (0, 2, 2.00, "exhaustive", "2.00× 全额查询"),
        (1, 0, 0.15, "0.25", "0.15× LIMIT 0.25"),
        (1, 1, 0.60, "0.25", "0.60× LIMIT 0.25"),
        (1, 2, 2.00, "0.25", "2.00× LIMIT 0.25"),
    ]
    for r, c, bm, lim, title in panels_spec:
        ax = axes[r, c]
        sub = df[(np.isclose(df["budget_mult"], bm)) & (df["limit_label"] == lim)]
        # Task-equal mean over 6 tasks (averaging 2 seeds per task first)
        u_a20 = float(sub[sub["arm"] == "A2.0_s0_only"].groupby("task_id")["u_norm"].mean().mean())
        u_a22 = float(sub[sub["arm"] == "A2.2_hw_prescreen"].groupby("task_id")["u_norm"].mean().mean())
        ax.axhline(0.0, color=GREY, ls=":", lw=1.3, label="A2.0 (S0 基线)" if (r, c) == (0, 0) else None)
        ax.axhline(u_a22 - u_a20, color=RED, ls="--", lw=1.4, label="A2.2 (硬件曲面固定门控)" if (r, c) == (0, 0) else None)

        for arm, col, ls, mk, lab in [
            ("A2.4_fixed_gate", BLUE, "-", "o", "A2.4 (固定门控/无分歧更新)"),
            ("A2.4b_risk_fixed_gate", GOLD, "-.", "s", "A2.4b (固定门控+风险更新)"),
            ("A2.5_gate_cal", TEAL, "-", "D", "A2.5 (风险校准+门控选择)"),
        ]:
            ys = []
            for alp in alphas:
                s_a = sub[(sub["arm"] == arm) & (np.isclose(sub["alpha"], alp))]
                ys.append(float(s_a.groupby("task_id")["u_norm"].mean().mean()) - u_a20)
            ax.plot(x_pos, ys, color=col, ls=ls, marker=mk, lw=2.0 if arm == "A2.5_gate_cal" else 1.6, ms=5.0, label=lab if (r, c) == (0, 0) else None)
        ax.set_title(title, fontsize=10.8, fontweight="bold", color=INK, pad=6)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_lbl, fontsize=9.0)
        if c == 0:
            ax.set_ylabel("相对 A2.0 增益 Δ(U / M_target)", fontsize=9.5)
        if r == 1:
            ax.set_xlabel("探索预算比例 α", fontsize=9.5)
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, fontsize=9.2, frameon=True, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    save(fig, dest, "s34-a24-a25-alpha-sweep")


def plot_s34_controlled(dest: Path) -> None:
    df_sp = pd.read_csv("runs/main3/vnext-a24-a25/controlled_sparse_runs.csv")
    df_sw = pd.read_csv("runs/main3/vnext-a24-a25/selectivity_sweep_runs.csv")

    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   受控稀疏负载（0.60×，α=0.10）：五种组构型相对 A2.0 净增益",
        "B   受控选择率扫描（0.60×，α=0.10）：稀疏解锁 S2 与高密退出",
    )

    # Panel A: R1, R2, R4a, R4b, R3 at 0.60x
    regs = [
        ("R1_empty_dom", "R1\n空组主导"),
        ("R2_single_heavy", "R2\n单阳主导"),
        ("R4a_dispersed", "R4a\n分散稀疏"),
        ("R4b_clustered", "R4b\n聚集稀疏"),
        ("R3_multi_heavy", "R3\n多阳高密"),
    ]
    sp06 = df_sp[np.isclose(df_sp["budget_mult"], 0.60)]
    x_r = np.arange(len(regs))
    w_r = 0.19
    specs_a = [
        ("A2.2_hw_prescreen", -1.0, "A2.2 基线", GREY),
        ("A2.4_fixed_gate", 0.10, "A2.4 (α=0.10)", BLUE),
        ("A2.4b_risk_fixed_gate", 0.10, "A2.4b (α=0.10)", GOLD),
        ("A2.5_gate_cal", 0.10, "A2.5 (α=0.10)", TEAL),
    ]
    for idx, (arm, alp, lab, col) in enumerate(specs_a):
        vals = []
        for rk, _ in regs:
            s_r = sp06[sp06["regime"] == rk]
            u0 = float(s_r[s_r["arm"] == "A2.0_s0_only"]["u_norm"].mean())
            ua = float(s_r[(s_r["arm"] == arm) & (np.isclose(s_r["alpha"], alp))]["u_norm"].mean())
            vals.append(ua - u0)
        a.bar(x_r + (idx - 1.5) * w_r, vals, width=w_r, color=col, label=lab)
    guide(a, y=0.0)
    a.set_xticks(x_r)
    a.set_xticklabels([rl for _, rl in regs], fontsize=9.2)
    a.set_ylabel("相对 A2.0 的归一化效用增量 Δ(U / M*)")
    a.set_ylim(-0.14, 0.42)
    a.legend(loc="upper left", ncol=2, fontsize=8.8)

    # Panel B: Selectivity sweep 1%-30% at 0.60x showing S2 calls unlocked + total group calls exit
    sw06 = df_sw[(np.isclose(df_sw["budget_mult"], 0.60)) & (df_sw["target_selectivity"] > 0)]
    sels = [0.01, 0.02, 0.05, 0.10, 0.20, 0.30]
    x_s = np.arange(len(sels))
    for arm, alp, col, ls, mk, field, lab in [
        ("A2.2_hw_prescreen", -1.0, GREY, "--", "s", "prod_s2_calls", "A2.2 常规 S2 派发"),
        ("A2.4_fixed_gate", 0.10, BLUE, "-.", "^", "prod_s2_calls", "A2.4 常规 S2 派发 (α=0.10)"),
        ("A2.5_gate_cal", 0.10, TEAL, "-", "D", "prod_s2_calls", "A2.5 常规 S2 派发 (α=0.10，门控解锁)"),
        ("A2.5_gate_cal", 0.10, RED, ":", "o", "total_grp", "A2.5 总判组 S1+S2 (高密 20% 归零退出)"),
    ]:
        ys = []
        for sl in sels:
            s_l = sw06[(np.isclose(sw06["target_selectivity"], sl)) & (sw06["arm"] == arm) & (np.isclose(sw06["alpha"], alp))]
            if field == "total_grp":
                ys.append(float((s_l["prod_s1_calls"] + s_l["prod_s2_calls"]).mean()))
            else:
                ys.append(float(s_l[field].mean()))
        b.plot(x_s, ys, color=col, ls=ls, marker=mk, lw=2.2 if arm == "A2.5_gate_cal" and field == "prod_s2_calls" else 1.7, ms=5.5, label=lab)
    # Annotate the +0.750 peak gain at 2% selectivity cleanly below the legend
    b.annotate("2% 稀疏点 A2.5:\n+0.750 vs A2.0\n+0.188 vs A2.2\n+0.250 vs A2.4", xy=(1, 32.5), xytext=(2.55, 16.5),
               arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.2), fontsize=8.2, color=INK,
               bbox=dict(boxstyle="round,pad=0.3", fc="#f3faf8", ec=TEAL, lw=0.8))
    b.set_xticks(x_s)
    b.set_xticklabels(["1%", "2%", "5%", "10%", "20%", "30%"])
    b.set_xlabel("构造负载目标选择率（金标对优化器隐藏）")
    b.set_ylabel("平均每查询常规判组次数")
    b.set_ylim(-1.5, 49.0)
    b.legend(loc="upper right", fontsize=8.3)
    save(fig, dest, "s34-a24-a25-controlled")


def plot_s34_attribution_and_savings(dest: Path) -> None:
    df = pd.read_csv("runs/main3/vnext-a2-audit/natural_audit_runs.csv")

    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   自然六题 0.60× 全额归因拆解：剥离 Window64 混杂与分区耦合",
        "B   BioDEX 0.60× 逐组节省账本（Lens 3）：同档 S0 等价 vs 实际开销",
    )

    # Panel A: Orthogonal decomposition across 6 natural tasks at 0.60x exhaustive
    tasks = [
        ("biodex_reaction", "BioDEX\n(241 S1+12 S2)"),
        ("enron_entity", "Enron-E\n(0 判组)"),
        ("enron_pipeline", "Enron-P\n(0 判组)"),
        ("fever_refutes", "FEVER−\n(0 判组)"),
        ("fever_supports", "FEVER+\n(0 判组)"),
        ("movie_negative", "Movie−\n(13 S1)"),
    ]
    s60 = df[(df["structures"] == "S1+S2") & np.isclose(df["budget_mult"], 0.60) & (df["limit_label"] == "exhaustive")]
    piv = s60.pivot_table(index="task_id", columns="arm", values="u_norm", aggfunc="mean")
    x = np.arange(len(tasks))
    w = 0.20
    comp_specs = [
        ("L1_part", piv["A2.0_same_part"] - piv["A2.0_orig"], "Layer-1 分区耦合\n(A2.0_same − A2.0)", BLUE),
        ("Pure_Grp", piv["A2.2_unified"] - piv["A2.0_same_part"], "纯 S1/S2 判组\n(A2.2_unif − A2.0_same)", TEAL),
        ("Win64_Conf", piv["A2.2_orig_frozen"] - piv["A2.2_unified"], "Window64 S0 混杂\n(冻结 A2.2 − A2.2_unif)", RED),
        ("Tie_Shift", piv["A2.2_tie_lower"] - piv["A2.2_orig_frozen"], "平局规则漂移\n(tie_lower − 冻结 A2.2)", GOLD),
    ]
    for idx, (_k, ser, lab, col) in enumerate(comp_specs):
        vals = [float(ser.loc[tid]) for tid, _ in tasks]
        a.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lab)
    guide(a, y=0.0)
    a.set_xticks(x)
    a.set_xticklabels([tl for _, tl in tasks], fontsize=8.4)
    a.set_ylabel("归一化效用分解项 Δ(U / M*)")
    a.set_ylim(-0.022, 0.084)
    a.legend(loc="upper right", ncol=2, fontsize=7.8, frameon=True)
    a.annotate(
        "4 道零判组任务:\n纯判组 = 0.0000\n历史增益全来自 Window64",
        xy=(1.5, 0.052),
        xytext=(2.55, 0.028),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.1),
        fontsize=7.9,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.3", fc="#fdf4f4", ec=RED, lw=0.8),
    )

    # Panel B: BioDEX 0.60x exhaustive Lens-3 Saving(G) exact cost breakdown
    bd = df[(df["task_id"] == "biodex_reaction") & np.isclose(df["budget_mult"], 0.60) & (df["limit_label"] == "exhaustive")]
    r_685 = bd[(bd["structures"] == "S1+S2") & (bd["arm"] == "A2.5_hist_repro") & (bd["seed"] == 20261211)].iloc[0]
    r_s2_24 = bd[(bd["structures"] == "S2") & (bd["arm"] == "A2.4_hist_repro")].mean(numeric_only=True)
    r_s2_25 = bd[(bd["structures"] == "S2") & (bd["arm"] == "A2.5_hist_repro")].mean(numeric_only=True)
    r_s2_un = bd[(bd["structures"] == "S2") & (bd["arm"] == "A2.5_unified")].mean(numeric_only=True)

    bars_b = [
        (
            "原版 685 次 S2\n(S2 分账, s20261211)",
            float(r_685["s2_c_direct_s0_sec"]),
            float(r_685["s2_c_group_sec"]),
            float(r_685["s2_c_fallback_sec"]),
            0.0,
            float(r_685["s2_gross_saving_sec"]),
            float(r_685["s2_gross_saving_ratio"]),
            "毛省 +77.2%\n遗漏 ΔU=0",
        ),
        (
            "仅 S2 · 固定门控\nA2.4 (135.5 次)",
            float(r_s2_24["all_c_direct_s0_sec"]),
            float(r_s2_24["all_c_group_sec"]),
            float(r_s2_24["all_c_fallback_sec"]),
            float(r_s2_24["explore_or_pilot_cost_sec"]),
            float(r_s2_24["all_net_saving_sec"]),
            float(r_s2_24["all_net_saving_ratio"]),
            "净省 +9.6%\n遗漏 ΔU=0",
        ),
        (
            "仅 S2 · 动态门控\nA2.5_hist (611 次)",
            float(r_s2_25["all_c_direct_s0_sec"]),
            float(r_s2_25["all_c_group_sec"]),
            float(r_s2_25["all_c_fallback_sec"]),
            float(r_s2_25["explore_or_pilot_cost_sec"]),
            float(r_s2_25["all_net_saving_sec"]),
            float(r_s2_25["all_net_saving_ratio"]),
            "净省 +63.5%\n遗漏 ΔU=0",
        ),
        (
            "仅 S2 · 统一基座\nA2.5_unif (639.5 次)",
            float(r_s2_un["all_c_direct_s0_sec"]),
            float(r_s2_un["all_c_group_sec"]),
            float(r_s2_un["all_c_fallback_sec"]),
            float(r_s2_un["explore_or_pilot_cost_sec"]),
            float(r_s2_un["all_net_saving_sec"]),
            float(r_s2_un["all_net_saving_ratio"]),
            "净省 +61.1%\n遗漏 ΔU=0",
        ),
    ]
    xb = np.arange(len(bars_b))
    wb = 0.34
    s0_eq = [t[1] for t in bars_b]
    c_grp = [t[2] for t in bars_b]
    c_fb = [t[3] for t in bars_b]
    c_exp = [t[4] for t in bars_b]

    b.bar(xb - wb / 2, s0_eq, width=wb, color=GREY, alpha=0.85, label="同档直接 S0 等价开销")
    b.bar(xb + wb / 2, c_grp, width=wb, color=TEAL, label="判组直接费用")
    b.bar(xb + wb / 2, c_fb, width=wb, bottom=c_grp, color=BLUE, label="已核验回退费用")
    b.bar(
        xb + wb / 2,
        c_exp,
        width=wb,
        bottom=[g + f for g, f in zip(c_grp, c_fb)],
        color=GOLD,
        label="探索分摊费用",
    )
    for i, (_lbl, s0v, gv, fv, ev, netv, _rat, note) in enumerate(bars_b):
        tot_act = gv + fv + ev
        y_top = max(s0v, tot_act)
        b.text(i, y_top + 14.0, f"+{netv:.0f}s\n{note}", ha="center", va="bottom", fontsize=7.8, color=INK, fontweight="bold")
    b.set_xticks(xb)
    b.set_xticklabels([t[0] for t in bars_b], fontsize=8.3)
    b.set_ylabel("GPU 墙钟等价开销（秒，不含未完成核验）")
    b.set_ylim(0, 695)
    b.legend(loc="upper center", ncol=2, fontsize=8.0, frameon=True)

    save(fig, dest, "s34-attribution-and-savings")


def plot_s34_cross_seed_robustness(dest: Path) -> None:
    sw = pd.read_csv("runs/main3/vnext-a2-audit/robustness_sweep_runs.csv")
    sp = pd.read_csv("runs/main3/vnext-a2-audit/robustness_sparse_runs.csv")

    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   跨种子选择率扫描（20261222/23）：稀疏门控守卫",
        "B   受控稀疏 3 种子逐任务拆解（α=0.10）：A2.5 vs A2.5_pi15",
    )

    # Panel A: Cross-seed selectivity sweep (20261222/23) pure calibration delta vs A2.4_unified
    sc = sw[(sw["sweep_seed"].isin([20261222, 20261223])) & (sw["alpha"].isin([-1.0, 0.10]))].copy()
    sc["pi_band"] = np.where(
        sc["target_selectivity"] <= 0.02,
        "极稀疏\n≤2%",
        np.where(
            sc["target_selectivity"] <= 0.10,
            "稀疏\n5–10%",
            np.where(sc["target_selectivity"] <= 0.20, "中密\n15–20%", "高密\n30–50%"),
        ),
    )
    piv_sw = sc.pivot_table(index=["task_id", "target_selectivity", "pi_band", "sweep_seed"], columns="arm", values="u_norm")
    bands = ["极稀疏\n≤2%", "稀疏\n5–10%", "中密\n15–20%", "高密\n30–50%"]
    xa = np.arange(len(bands))
    wa = 0.27
    for idx, (arm, lab, col) in enumerate([
        ("A2.5_unified", "A2.5_unified (无稀疏守卫)", RED),
        ("A2.5_pi15", "A2.5_pi15 (π_post ≤ 15%)", TEAL),
        ("A2.5_p01", "A2.5_p01 (P₂₊ ≤ 0.10 ⇔ 零多阳)", BLUE),
    ]):
        vals = [float((piv_sw.xs(bd, level="pi_band")[arm] - piv_sw.xs(bd, level="pi_band")["A2.4_unified"]).mean()) for bd in bands]
        bars = a.bar(xa + (idx - 1) * wa, vals, width=wa * 0.92, color=col, label=lab)
        for rect, v in zip(bars, vals):
            stagger = 0.0045 if (idx == 2 and v > 0.01) else 0.0
            off = (0.0025 + stagger) if v >= 0 else -0.0035
            a.text(
                rect.get_x() + rect.get_width() / 2,
                v + off,
                f"{v:+.3f}",
                ha="center",
                va="bottom" if v >= 0 else "top",
                fontsize=6.9,
                color=INK,
            )
    guide(a, y=0.0)
    a.set_xticks(xa)
    a.set_xticklabels(bands, fontsize=9.0)
    a.set_ylabel("纯结构校准净增量 ΔU (相对同探针 A2.4)")
    a.set_ylim(-0.088, 0.056)
    a.legend(loc="lower left", fontsize=8.3, frameon=True)

    # Panel B: 3-seed controlled sparse per-task grouped bars on key regimes (R1, R2, R4b, R3)
    s10 = sp[sp["alpha"].isin([-1.0, 0.10])]
    p_sp = s10.pivot_table(index=["task_id", "k", "regime", "controller_seed"], columns="arm", values="u_norm")
    d25 = (p_sp["A2.5_unified"] - p_sp["A2.4_unified"]).groupby(["task_id", "regime"]).mean().unstack()
    dpi = (p_sp["A2.5_pi15"] - p_sp["A2.4_unified"]).groupby(["task_id", "regime"]).mean().unstack()

    regs = [
        ("R1_empty_dom", "R1 空组"),
        ("R2_single_heavy", "R2 单阳"),
        ("R4a_dispersed", "R4a 分散"),
        ("R4b_clustered", "R4b 聚集"),
        ("R3_multi_heavy", "R3 多阳高密"),
    ]
    tasks_sp = [
        ("biodex_reaction", "BioDEX", GREY),
        ("esci_exact", "ESCI", GOLD),
        ("fever_supports", "FEVER+", BLUE),
        ("movie_negative", "Movie−", TEAL),
    ]
    xb = np.arange(len(regs))
    wb = 0.19
    for idx, (tid, tlab, col) in enumerate(tasks_sp):
        v25 = [float(d25.loc[tid, rk]) for rk, _ in regs]
        vpi = [float(dpi.loc[tid, rk]) for rk, _ in regs]
        xpos = xb + (idx - 1.5) * wb
        b.bar(xpos, v25, width=wb * 0.92, color=col, alpha=0.42, edgecolor=col, lw=1.0, label=f"{tlab} (A2.5)")
        b.scatter(xpos, vpi, color=col, edgecolor=INK, s=34, zorder=5, marker="D", label=f"{tlab} (A2.5_pi15)")
    guide(b, y=0.0)
    b.set_xticks(xb)
    b.set_xticklabels([rl for _, rl in regs], fontsize=8.8)
    b.set_ylabel("纯校准净增量 ΔU (相对 A2.4，3 种子均值)")
    b.set_ylim(-0.24, 0.45)
    b.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True)
    b.annotate(
        "R3 多阳高密:\nA2.5_pi15 在全部\n4 题均归零拦截",
        xy=(4.0, 0.0),
        xytext=(2.55, -0.195),
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.0),
        fontsize=7.9,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f6f8fa", ec=GREY, lw=0.8),
    )

    save(fig, dest, "s34-cross-seed-robustness")


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Main 3 external-gold editorial figures.")
    ap.add_argument("--dest", type=Path, default=DEST_DEFAULT)
    args = ap.parse_args()
    plot_s30_cost_surface(args.dest)
    plot_s31_stage_a1(args.dest)
    plot_s32_stage_a2(args.dest)
    plot_s33_stage_a3(args.dest)
    plot_s34_pilot3(args.dest)
    plot_s34_alpha_sweep(args.dest)
    plot_s34_controlled(args.dest)
    plot_s34_attribution_and_savings(args.dest)
    plot_s34_cross_seed_robustness(args.dest)
    print(f"Rendered 9 editorial figures -> {args.dest}")


if __name__ == "__main__":
    main()
