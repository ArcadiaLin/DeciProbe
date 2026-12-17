"""Render publication-grade figures for Main 3 vNext Stage A4 (§3.5) and Stage B (§3.6)
strictly from frozen CSV artifacts under `runs/main3/vnext-a4/` and `runs/main3/vnext-b/`."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.main2.plot import BLUE, GOLD, GREY, INK, RED, STYLE, TEAL, guide, panels, save

DEST_DEFAULT = Path("docs/experiments/main3/external-gold/figures")
A4_DIR = Path("runs/main3/vnext-a4")
B_DIR = Path("runs/main3/vnext-b")
PURPLE = "#6f42c1"
ORANGE = "#d95f02"


def plot_s35_batch_delay(dest: Path) -> None:
    summ = pd.read_csv(A4_DIR / "a4_1_batch_delay_summary.csv")
    runs = pd.read_csv(A4_DIR / "a4_1_batch_delay_runs.csv")
    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   波次批量 W 对 6 题等权效用的影响（波次曲面结算）",
        "B   吞吐量与反馈延迟权衡（0.60× 全额与定额 0.25）",
    )

    fixed_ws = [1, 4, 8, 16, 32, 64]
    curves = [
        ("exhaustive", 0.15, BLUE, "--", "o", "全额 0.15×"),
        ("exhaustive", 0.60, TEAL, "-", "s", "全额 0.60×"),
        ("limit_0.25", 0.15, GOLD, "--", "^", "LIMIT 0.25 · 0.15×"),
        ("limit_0.25", 0.60, RED, "-", "D", "LIMIT 0.25 · 0.60×"),
    ]
    for lim_lbl, b_m, col, ls, mk, lab in curves:
        sub = summ[(summ["limit_label"] == lim_lbl) & (np.isclose(summ["budget_mult"], b_m))]
        ys = [float(sub[sub["arm"] == f"fixed_w{w}"]["u_norm"].iloc[0]) for w in fixed_ws]
        a.plot(fixed_ws, ys, color=col, ls=ls, marker=mk, lw=1.9, ms=5.5, label=lab)
        ad_row = sub[sub["arm"] == "adaptive_w"].iloc[0]
        a.scatter(
            [float(ad_row["mean_batch_size"])],
            [float(ad_row["u_norm"])],
            color=col,
            marker="*",
            s=170,
            edgecolors=INK,
            linewidths=0.7,
            zorder=6,
        )

    a.scatter([], [], color=GREY, marker="*", s=140, edgecolors=INK, linewidths=0.7, label="自适应 W（按实测均批标注）")
    guide(a, y=0.0)
    a.set_xscale("log", base=2)
    a.set_xticks(fixed_ws)
    a.set_xticklabels([str(w) for w in fixed_ws])
    a.set_xlabel("波次批大小 W（对数刻度）")
    a.set_ylabel("6 题等权归一化效用 U / M_target")
    a.legend(loc="lower right", fontsize=8.5, ncol=1)

    # Panel B: Throughput vs Feedback Delay (0.60x exhaustive & limit_0.25)
    sub_e = summ[(summ["limit_label"] == "exhaustive") & (np.isclose(summ["budget_mult"], 0.60))]
    sub_k = summ[(summ["limit_label"] == "limit_0.25") & (np.isclose(summ["budget_mult"], 0.60))]
    for df_s, col, mk, lbl in ((sub_e, TEAL, "o", "全额 0.60×"), (sub_k, GOLD, "s", "LIMIT 0.25 · 0.60×")):
        fx = df_s[df_s["arm"].str.startswith("fixed_w")].copy()
        fx["w_num"] = fx["arm"].str.removeprefix("fixed_w").astype(int)
        fx = fx.sort_values("w_num")
        b.plot(
            fx["feedback_delay_mean_calls"],
            fx["throughput_calls_per_sec"],
            color=col,
            lw=1.8,
            marker=mk,
            ms=5.5,
            label=lbl,
        )
        for r in fx.itertuples(index=False):
            if int(r.w_num) in (1, 8, 32, 64):
                b.annotate(
                    f"W={r.w_num}",
                    (float(r.feedback_delay_mean_calls), float(r.throughput_calls_per_sec)),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=8,
                    color=INK,
                )
        ad = df_s[df_s["arm"] == "adaptive_w"].iloc[0]
        b.scatter(
            [float(ad["feedback_delay_mean_calls"])],
            [float(ad["throughput_calls_per_sec"])],
            color=col,
            marker="*",
            s=190,
            edgecolors=INK,
            linewidths=0.8,
            zorder=6,
        )
        b.annotate(
            "Adaptive W",
            (float(ad["feedback_delay_mean_calls"]), float(ad["throughput_calls_per_sec"])),
            xytext=(5, -10),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color=col,
        )
    b.set_xlabel("平均波内反馈延迟（调用滞后步数）")
    b.set_ylabel("有效推理吞吐（调用数 / 卡秒）")
    b.legend(loc="lower right", fontsize=9)
    save(fig, dest, "s35-stage-a4-batch-delay")


def plot_s35_tail_guard_live(dest: Path) -> None:
    tg = pd.read_csv(A4_DIR / "a4_2_tail_guard_summary.csv")
    live = pd.read_csv(A4_DIR / "a4_4_live_gpu.csv")
    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   A4.2 尾波预算保护：实测超支率随噪声强度变化（S0 自适应 W）",
        "B   A4.4 双卡 A800 实机核验：实测超支率与均效用对比（34 主轨迹）",
    )

    s0_tg = tg[tg["policy_base"] == "vnext_s0_adaptive_w"]
    noises = [("det_surface", "确定性曲面"), ("empirical_jitter", "实测残差波动"), ("drift_plus10pct", "+10% 漂移压力")]
    guards = [
        ("guard_none", "无护栏", RED),
        ("guard_static_5pct", "静态 +5%", GOLD),
        ("guard_static_10pct", "静态 +10%", BLUE),
        ("guard_adaptive_drift", "自适应漂移护栏", TEAL),
    ]
    x = np.arange(len(noises))
    w_bar = 0.19
    for idx, (g_k, g_lab, col) in enumerate(guards):
        vals = [
            100.0 * float(s0_tg[(s0_tg["noise"] == nk) & (s0_tg["guard"] == g_k)]["overspend_rate"].iloc[0])
            for nk, _ in noises
        ]
        bars = a.bar(x + (idx - 1.5) * w_bar, vals, width=w_bar * 0.92, color=col, label=g_lab)
        for bar, v in zip(bars, vals):
            a.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.5,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=INK,
            )
    a.set_xticks(x)
    a.set_xticklabels([lbl for _, lbl in noises])
    a.set_ylim(0, 92)
    a.set_ylabel("实测预算超支率（%）")
    a.legend(loc="upper left", fontsize=8.5, ncol=2)

    # Panel B: Live GPU S0 strategies (overspend rate & mean utility across 6 task*limit cells)
    live_s0 = live[live["run_group"] == "a4_live_s0_30"]
    strats = [
        ("live_w1", "W=1\n无护栏", GREY),
        ("live_w32_unguarded", "W=32\n无护栏", BLUE),
        ("live_w64_unguarded", "W=64\n无护栏", PURPLE),
        ("live_adaptive_w_unguarded", "自适应 W\n无护栏", GOLD),
        ("live_adaptive_w_guarded", "自适应 W\n漂移护栏", TEAL),
    ]
    xs = np.arange(len(strats))
    u_means = [float(live_s0[live_s0["strategy"] == sk]["u_norm"].mean()) for sk, _, _ in strats]
    over_pcts = [100.0 * float(live_s0[live_s0["strategy"] == sk]["actual_wallclock_overspend"].mean()) for sk, _, _ in strats]
    cols = [c for _, _, c in strats]

    bars_u = b.bar(xs - 0.18, u_means, width=0.34, color=cols, alpha=0.88, label="实机均效用 U / M_target")
    b.set_ylabel("实机 6 单元均归一化效用 U / M_target", color=INK)
    guide(b, y=0.0)
    b2 = b.twinx()
    bars_o = b2.bar(xs + 0.18, over_pcts, width=0.34, color=RED, alpha=0.45, hatch="//", edgecolor=RED, label="实测超支率 (%)")
    b2.set_ylabel("实测硬预算超支率（%）", color=RED)
    b2.set_ylim(0, 105)
    b2.spines["top"].set_visible(False)
    for bar, ov in zip(bars_o, over_pcts):
        b2.text(
            bar.get_x() + bar.get_width() / 2.0,
            ov + 2.0,
            f"{ov:.0f}%",
            ha="center",
            va="bottom",
            fontsize=8,
            color=RED,
            fontweight="bold",
        )
    b.set_xticks(xs)
    b.set_xticklabels([lbl for _, lbl, _ in strats], fontsize=8.5)
    h1, l1 = b.get_legend_handles_labels()
    h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.2)
    save(fig, dest, "s35-stage-a4-tail-guard-live-gpu")


def plot_s35_cpu_overhead(dest: Path) -> None:
    df = pd.read_csv(A4_DIR / "a4_3_cpu_overhead.csv")
    prof = pd.read_csv(A4_DIR / "a4_3_cprofile_breakdown.csv")
    bm25 = pd.read_csv(A4_DIR / "a4_3_bm25_dedup.csv")
    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A   精确增量索引对调度器 CPU 耗时的加速（W=32 全额查询，100% 轨迹等价）",
        "B   大规模 cProfile 拆解（左）与高复用连接去重 BM25 加速（右）",
    )

    sub = df[(df["policy"] == "vnext_s0") & (df["limit_label"] == "exhaustive") & (df["w_mode"] == "w32")]
    tasks = [("enron_entity", "Enron\n(500)"), ("movie_negative", "Movie−\n(5k)"), ("biodex_reaction", "BioDEX\n(12.5k)"), ("esci_exact", "ESCI\n(25k)")]
    x = np.arange(len(tasks))
    orig_v = [float(sub[sub["task_id"] == t]["orig_sched_cpu_sec"].iloc[0]) for t, _ in tasks]
    inc_v = [float(sub[sub["task_id"] == t]["inc_sched_cpu_sec"].iloc[0]) for t, _ in tasks]
    sp_v = [float(sub[sub["task_id"] == t]["sched_speedup_x"].iloc[0]) for t, _ in tasks]

    a.bar(x - 0.19, orig_v, width=0.36, color=GREY, label="原全量扫描估值")
    bars_i = a.bar(x + 0.19, inc_v, width=0.36, color=TEAL, label="精确增量索引（逐位等价）")
    for idx, (bar, sp, iv) in enumerate(zip(bars_i, sp_v, inc_v)):
        a.text(
            bar.get_x() + bar.get_width() / 2.0,
            iv * 1.15,
            f"{sp:.1f}×",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=TEAL,
        )
    a.set_yscale("log")
    a.set_xticks(x)
    a.set_xticklabels([lbl for _, lbl in tasks])
    a.set_ylabel("调度器 CPU 总耗时（秒，对数刻度）")
    a.legend(loc="upper left", fontsize=8.8)

    # Panel B: Stacked bars for ESCI/BioDEX cProfile + BM25 dedup on BioDEX
    cats = [
        ("vnext_policy_sec", "VNext 策略逻辑", BLUE),
        ("valuation_voi_sec", "跨档估值 / VOI", RED),
        ("admission_admit_sec", "Top-K 录取", GOLD),
        ("runner_catalog_state_sec", "Runner / Catalog", TEAL),
        ("stdlib_other_sec", "其他 / Python", GREY),
    ]
    labels_b = [
        "BioDEX\n原版",
        "BioDEX\n增量",
        "ESCI\n原版",
        "ESCI\n增量",
        "BioDEX BM25\n逐对",
        "BioDEX BM25\n去重",
    ]
    xb = np.arange(len(labels_b))
    prof_rows = [
        prof[(prof["task_id"] == "biodex_reaction") & (prof["mode"] == "original_full_scan")].iloc[0],
        prof[(prof["task_id"] == "biodex_reaction") & (prof["mode"] == "incremental")].iloc[0],
        prof[(prof["task_id"] == "esci_exact") & (prof["mode"] == "original_full_scan")].iloc[0],
        prof[(prof["task_id"] == "esci_exact") & (prof["mode"] == "incremental")].iloc[0],
    ]
    bottoms = np.zeros(4)
    for col_k, lab_k, c_k in cats:
        vals = np.array([float(r[col_k]) for r in prof_rows])
        b.bar(xb[:4], vals, bottom=bottoms, width=0.52, color=c_k, label=lab_k)
        bottoms += vals
    bm_row = bm25[bm25["task_id"] == "biodex_reaction"].iloc[0]
    b.bar([4], [float(bm_row["naive_per_pair_cpu_sec"])], width=0.52, color=ORANGE, label="BM25 词法预处理")
    b.bar([5], [float(bm_row["dedup_unique_text_cpu_sec"])], width=0.52, color=ORANGE)
    b.text(5, float(bm_row["dedup_unique_text_cpu_sec"]) + 2.0, f"{bm_row['speedup_x']:.1f}×", ha="center", fontsize=8.5, fontweight="bold", color=ORANGE)
    b.axvline(3.5, color=GREY, ls="--", lw=1.0)
    b.set_xticks(xb)
    b.set_xticklabels(labels_b, fontsize=8.2)
    b.set_ylabel("单线程 CPU 耗时（秒）")
    b.legend(loc="upper right", fontsize=7.8, ncol=2)
    save(fig, dest, "s35-stage-a4-cpu-overhead")


def plot_s36_stage_b_curves(dest: Path) -> None:
    ov = pd.read_csv(B_DIR / "summary" / "b1_overall_curves.csv")
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), sharex=True)
    arm_specs = [
        ("B0_static_s0_0p8b", GREY, "--", "o", "静态随机 0.8B S0"),
        ("B1_static_bm25_0p8b", "#5c6f84", ":", "v", "静态 BM25 降序 0.8B"),
        ("B2_unibays_two_stage", GOLD, "-.", "s", "UniBays 两阶段级联"),
        ("B3_legacy_joint_s0_only", BLUE, "--", "^", "旧版 joint_s0_only"),
        ("V0_vnext_s0_w32", TEAL, "-", "D", "vNext 统一 S0 (W=32)"),
        ("V2_a22_unified_groups", PURPLE, "-", "P", "vNext A2.2 统一分组"),
        ("V3_a25_pi15_explore", RED, ":", "X", "vNext A2.5_pi15 探索"),
    ]
    panel_cfg = [
        (axes[0, 0], "U_bal", "exhaustive", "A   均衡权重 U_bal · 全额查询（8 题等权）"),
        (axes[0, 1], "U_bal", "limit_k", "B   均衡权重 U_bal · 5 档 LIMIT K 均值（8 题等权）"),
        (axes[1, 0], "U_hp", "exhaustive", "C   高精确率权重 U_hp (1,5,1) · 全额查询"),
        (axes[1, 1], "U_hr", "limit_k", "D   高召回权重 U_hr (1,1,5) · 5 档 LIMIT K 均值"),
    ]
    budgets = [0.15, 0.30, 0.60, 1.00, 2.00, 3.50]
    for ax, obj, qm, title in panel_cfg:
        sub = ov[(ov["objective"] == obj) & (ov["query_mode"] == qm)]
        for arm, col, ls, mk, lab in arm_specs:
            sa = sub[sub["arm"] == arm].sort_values("budget_mult")
            ax.plot(
                sa["budget_mult"],
                sa["u_norm"],
                color=col,
                ls=ls,
                marker=mk,
                lw=2.2 if arm == "V0_vnext_s0_w32" else 1.5,
                ms=5.2 if arm == "V0_vnext_s0_w32" else 4.2,
                label=lab,
            )
        guide(ax, y=0.0)
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.xaxis.set_minor_formatter(plt.NullFormatter())
        ax.set_xticks(budgets)
        ax.set_xticklabels([f"{b:.2f}×" for b in budgets])
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("8 题等权 U / M_target")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[1, 0].set_xlabel("预算倍率（相对全表 0.8B S0 成本）")
    axes[1, 1].set_xlabel("预算倍率（相对全表 0.8B S0 成本）")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=4, fontsize=8.8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, dest, "s36-stage-b-utility-curves")


def plot_s36_weights_limits_heatmap(dest: Path) -> None:
    bl = pd.read_csv(B_DIR / "summary" / "b1_contrasts_by_limit.csv")
    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A  vNext 统一 S0 − 静态 BM25（4×6，* 为 BH 显著）",
        "B  vNext 统一 S0 − 旧版 joint_s0_only（* 为 BH 显著）",
    )
    objs = ["U_bal", "U_hp", "U_hr", "U_htp"]
    lims = ["exhaustive", "0.10", "0.25", "0.50", "1.00", "1.50"]
    lim_labels = ["全额", "0.10", "0.25", "0.50", "1.00", "1.50"]

    for ax, ref_arm in ((a, "B1_static_bm25_0p8b"), (b, "B3_legacy_joint_s0_only")):
        mat = np.zeros((len(objs), len(lims)))
        sig = np.zeros((len(objs), len(lims)), dtype=bool)
        for i, ob in enumerate(objs):
            for j, lm in enumerate(lims):
                row = bl[(bl["objective"] == ob) & (bl["limit_ratio"].astype(str) == lm) & (bl["arm"] == ref_arm)].iloc[0]
                # Table has arm - V0, so V0 - ref_arm = -delta_u_norm
                mat[i, j] = -float(row["delta_u_norm"])
                sig[i, j] = bool(row["bh_significant"])
        vmax = max(0.10, float(np.max(np.abs(mat))))
        im = ax.imshow(mat, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(len(objs)):
            for j in range(len(lims)):
                star = "*" if sig[i, j] else ""
                txt = f"{mat[i, j]:+.3f}{star}"
                col_t = "white" if abs(mat[i, j]) > 0.55 * vmax else INK
                ax.text(j, i, txt, ha="center", va="center", fontsize=8.3, color=col_t, fontweight="bold" if star else "normal")
        ax.set_xticks(np.arange(len(lims)))
        ax.set_xticklabels(lim_labels)
        ax.set_yticks(np.arange(len(objs)))
        ax.set_yticklabels(objs)
        ax.set_xlabel("查询限额形态（全额 / LIMIT K 占 M* 比例）")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    save(fig, dest, "s36-stage-b-weights-limits-heatmap")


def plot_s36_three_lens_attribution(dest: Path) -> None:
    l3 = pd.read_csv(B_DIR / "summary" / "b1_lens3_summary.csv")
    b2 = pd.read_csv(B_DIR / "summary" / "b2_wave_safety_summary.csv")
    oa = pd.read_csv(B_DIR / "summary" / "b1_orthogonal_attribution.csv")
    plt.rcParams.update(STYLE)
    fig, a, b = panels(
        "A  Lens 3 逐组净省算率（活跃任务 S1+S2，括号为活跃格数）",
        "B  Stage B.2 波次账本实测超支率（全额，4 权重）",
    )

    sub_l3 = l3[(l3["structure_slice"] == "S1+S2") & (l3["active_cells"] > 0)].copy()
    tasks_act = sorted(sub_l3["task_id"].unique())
    if tasks_act:
        x = np.arange(len(tasks_act))
        for idx, (arm_k, lab_k, col_k) in enumerate(
            (("V2_a22_unified_groups", "V2 A2.2 统一分组", PURPLE), ("V3_a25_pi15_explore", "V3 A2.5_pi15 探索", RED))
        ):
            vals = []
            for t in tasks_act:
                r_sub = sub_l3[(sub_l3["task_id"] == t) & (sub_l3["arm"] == arm_k)]
                v = 100.0 * float(r_sub["agg_net_saving_ratio"].iloc[0]) if not r_sub.empty and pd.notna(r_sub["agg_net_saving_ratio"].iloc[0]) else 0.0
                vals.append(v)
            bars = a.bar(x + (idx - 0.5) * 0.36, vals, width=0.34, color=col_k, label=lab_k)
            for bar, v in zip(bars, vals):
                y_off = 5.0 if v >= 0 else -14.0
                a.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + y_off,
                    f"{v:+.1f}%",
                    ha="center",
                    fontsize=7.4,
                    color=INK,
                )
        guide(a, y=0.0)
        a.set_ylim(-325, 85)
        x_labels = []
        for t in tasks_act:
            ac_v2 = sub_l3[(sub_l3["task_id"] == t) & (sub_l3["arm"] == "V2_a22_unified_groups")]["active_cells"]
            ac_v3 = sub_l3[(sub_l3["task_id"] == t) & (sub_l3["arm"] == "V3_a25_pi15_explore")]["active_cells"]
            n2 = int(ac_v2.iloc[0]) if not ac_v2.empty else 0
            n3 = int(ac_v3.iloc[0]) if not ac_v3.empty else 0
            x_labels.append(f"{t.replace('_', chr(10))}\n({n2}/{n3})")
        a.set_xticks(x)
        a.set_xticklabels(x_labels, fontsize=7.8)
        a.set_ylabel("聚合净省算率 NetSavingRatio（%）")
        a.legend(loc="lower left", fontsize=8.2)

    # Panel B: B.2 wave ledger overspend rate & utility across 4 objectives (exhaustive)
    b2_ex = b2[b2["query_mode"] == "exhaustive"]
    objs = ["U_bal", "U_hp", "U_hr", "U_htp"]
    xb = np.arange(len(objs))
    for idx, (arm_k, lab_k, col_k) in enumerate(
        (
            ("W0_vnext_s0_w32", "W0 固定 W=32（无护栏）", BLUE),
            ("W1_vnext_s0_adaptive_w", "W1 自适应 W（无护栏）", GOLD),
            ("W2_vnext_s0_adaptive_w_guarded", "W2 自适应 W + 漂移护栏", TEAL),
        )
    ):
        vals = [100.0 * float(b2_ex[(b2_ex["objective"] == ob) & (b2_ex["arm"] == arm_k)]["overspend_rate"].iloc[0]) for ob in objs]
        bars = b.bar(xb + (idx - 1.0) * 0.26, vals, width=0.24, color=col_k, label=lab_k)
        for bar, v in zip(bars, vals):
            b.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.5,
                f"{v:.1f}%",
                ha="center",
                fontsize=7.8,
                color=INK,
            )
    b.set_xticks(xb)
    b.set_xticklabels(objs)
    b.set_ylim(0, 100)
    b.set_ylabel("波次账本实测超支率（%，全额查询）")
    b.legend(loc="upper right", fontsize=8.4)
    save(fig, dest, "s36-stage-b-three-lens-attribution")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Stage A4 and Stage B editorial figures.")
    parser.add_argument("--stage", choices=("a4", "b", "all"), default="all")
    parser.add_argument("--dest", type=Path, default=DEST_DEFAULT)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    if args.stage in ("a4", "all"):
        plot_s35_batch_delay(args.dest)
        plot_s35_tail_guard_live(args.dest)
        plot_s35_cpu_overhead(args.dest)
    if args.stage in ("b", "all"):
        plot_s36_stage_b_curves(args.dest)
        plot_s36_weights_limits_heatmap(args.dest)
        plot_s36_three_lens_attribution(args.dest)
    print(f"Rendered {args.stage} figures to {args.dest}")


if __name__ == "__main__":
    main()
