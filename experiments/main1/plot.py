"""Render the four Main1 editorial figures strictly from audited CSV tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.main2.plot import BLUE, GOLD, GREY, INK, RED, STYLE, TEAL, guide, mpl, panels, save

DOC = Path("docs/experiments/main1/figures")
TIER_LABELS = {
    "tdec_0p8b": "0.8B",
    "tdec_2b": "2B",
    "tdec_4b": "4B",
    "tdec_9b": "9B",
    "tdec_27b": "27B",
}


def plot_accounting(folder: Path, main2_dir: Path, dest: Path) -> None:
    timing = pd.read_csv(main2_dir / "timing.csv")
    by_kind = pd.read_csv(folder / "timing_by_structure.csv").set_index("kind")
    gold = pd.read_csv(folder / "noul_gold_ladder.csv")

    fig, a, b = panels("A   4B 结构补采批次：线性费率回测与实耗对账", "B   六道金标任务：不同损失权重下的校准效用")

    # Verify all 243 batches belong exclusively to S1, S2, S4 (0 S0 batches).
    assert set(timing["kind"].unique()) == {"S1", "S2", "S4"}
    kind_meta = [
        ("S1", TEAL, "s", f"S1 分组 noul ({int(by_kind.loc['S1', 'batches'])} 批, {by_kind.loc['S1', 'bias_pct']:+.1f}%)"),
        ("S2", GOLD, "^", f"S2 分组 choice ({int(by_kind.loc['S2', 'batches'])} 批, {by_kind.loc['S2', 'bias_pct']:+.1f}%)"),
        ("S4", RED, "D", f"S4 行级 score ({int(by_kind.loc['S4', 'batches'])} 批, {by_kind.loc['S4', 'bias_pct']:+.1f}%)"),
    ]
    lim = max(float(timing["actual"].max()), float(timing["estimate"].max())) * 1.08
    a.plot([0, lim], [0, lim], ls="--", lw=1.3, color=GREY, zorder=1)
    for kind, col, marker, label in kind_meta:
        sub = timing[timing["kind"] == kind]
        a.scatter(
            sub["estimate"],
            sub["actual"],
            s=30,
            alpha=0.84,
            color=col,
            marker=marker,
            label=label,
            zorder=3,
        )
    r_val = float(timing["actual"].corr(timing["estimate"]))
    bias = float((timing["estimate"].sum() - timing["actual"].sum()) / timing["actual"].sum() * 100.0)
    a.text(
        0.04 * lim,
        0.88 * lim,
        f"合计 243 批（不含 S0）\nPearson r = {r_val:.3f}\n总账偏差 = {bias:+.1f}%\nS4 短请求高估 +16.5%",
        fontsize=9.6,
        color=INK,
        va="top",
    )
    a.set(
        xlim=(0, lim),
        ylim=(0, lim),
        xlabel="按 E16 4B 逐项线性费率估算卡秒",
        ylabel="4B 结构采集实测结算卡秒",
    )
    a.grid(axis="x", color="#e3e9ef")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.8, columnspacing=0.9)

    summary = gold.groupby(["tier", "mode"])[["U_bal", "U_hp", "U_hr", "U_htp"]].mean()
    series = [
        (("tdec_9b", "raw"), GREY, "9B 原始分数"),
        (("tdec_9b", "calibrated"), TEAL, "9B 校准概率"),
        (("qwen4_high", "hard"), RED, "Qwen4 高档思考（硬标签）"),
    ]
    obj_cols = ["U_bal", "U_hp", "U_hr", "U_htp"]
    scales = [1.0, 1.0, 1.0, 1.0 / 3.0]
    x = np.arange(len(obj_cols))
    for i, (key, col, label) in enumerate(series):
        row = summary.loc[key]
        vals = [float(row[c]) * s for c, s in zip(obj_cols, scales, strict=True)]
        bars = b.bar(x + 0.26 * (i - 1), vals, 0.245, color=col, label=label)
        b.bar_label(bars, fmt="%.2f", padding=3, fontsize=8.8)
    guide(b, 0.0)
    b.set_xticks(
        x,
        ["均衡\n(1, 1, 1)", "重精度\n(1, 5, 1)", "重召回\n(1, 1, 5)", "重真阳性\n(3, 1, 1) ÷ 3"],
    )
    b.set(ylim=(-0.11, 0.39), ylabel="每有标评测项平均效用（19,871 项）")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9.2, columnspacing=0.9)

    save(fig, dest, "accounting")


def plot_noul(folder: Path, dest: Path) -> None:
    gold = pd.read_csv(folder / "noul_gold_ladder.csv")
    dev = pd.read_csv(folder / "noul_dev_tasks.csv")

    fig, a, b = panels("A   天然金标六任务：逐项 noul 成本–效用前沿", "B   四类任务形态下四档 noul 的效用变化")

    g_avg = gold.groupby(["tier", "mode"], as_index=False)[["card_ms_per_item", "U_bal"]].mean()
    dm_order = ["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b", "tdec_27b"]
    dm_cal = (
        g_avg[(g_avg["tier"].isin(dm_order)) & (g_avg["mode"] == "calibrated")]
        .set_index("tier")
        .loc[dm_order]
        .reset_index()
    )
    a.plot(
        dm_cal["card_ms_per_item"].iloc[:4],
        dm_cal["U_bal"].iloc[:4],
        "o-",
        color=TEAL,
        lw=2.5,
        ms=7.5,
        label="DM 闭环四档（无缓存）",
        zorder=4,
    )
    a.plot(
        dm_cal["card_ms_per_item"].iloc[3:],
        dm_cal["U_bal"].iloc[3:],
        "o--",
        color=BLUE,
        lw=1.8,
        ms=7,
        label="DM 27B 扩展界",
        zorder=3,
    )
    offsets_dm = {
        "tdec_0p8b": (4, -13),
        "tdec_2b": (5, -12),
        "tdec_4b": (-6, 9),
        "tdec_9b": (-4, 9),
        "tdec_27b": (-18, 9),
    }
    for r in dm_cal.itertuples():
        dx, dy = offsets_dm[r.tier]
        a.annotate(
            TIER_LABELS[r.tier],
            (r.card_ms_per_item, r.U_bal),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.8,
            fontweight="bold",
            color=INK,
        )

    llm_pts = [
        ("qwen4_off", "calibrated", GOLD, "D", "Qwen4 单步（含缓存）", (6, -4)),
        ("qwen4_low", "hard", RED, "s", "Qwen4 低档思考（含缓存）", (-32, 9)),
        ("qwen4_high", "hard", GREY, "^", "Qwen4 高档思考（含缓存）", (-54, -14)),
    ]
    for tier, mode, col, mk, lbl, (dx, dy) in llm_pts:
        row = g_avg[(g_avg["tier"] == tier) & (g_avg["mode"] == mode)].iloc[0]
        a.scatter(row["card_ms_per_item"], row["U_bal"], color=col, marker=mk, s=62, zorder=4, label=lbl)
        short = lbl.replace("（含缓存）", "")
        a.annotate(
            short,
            (row["card_ms_per_item"], row["U_bal"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.2,
            color=INK,
        )
    a.set(
        xlim=(-5, 290),
        ylim=(0.195, 0.282),
        xlabel="全候选计费单项均耗（GPU 卡毫秒 / 项，20,046 项）",
        ylabel="六任务等权均衡效用 U_bal",
    )
    a.grid(axis="x", color="#e3e9ef")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.8, columnspacing=0.8)

    # Panel B: Strictly disjoint regimes (only the 7 true transfer SemCEB tasks in the transfer curve!)
    cal_dev = dev[dev["mode"] == "calibrated"].copy()
    tiers4 = ["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"]
    transfer_tasks = sorted(
        cal_dev.loc[cal_dev["cal_regime"] == "semceb_transfer", "task"].unique().tolist()
    )
    assert len(transfer_tasks) == 7
    regimes = [
        (["fever_supports", "fever_refutes", "rotowire_points20"], BLUE, "o-", "早熟封顶（FEVER×2 / RotoWire）"),
        (["movie_positive", "movie_negative"], TEAL, "s-", "稳步爬升（Movie 正反两题）"),
        (["esci_exact"], GOLD, "^-", "高歧义受限（ESCI 扩样 2.5 万对）"),
        (transfer_tasks, RED, "D--", "跨查询迁移（SemCEB 7 题，E02 标签）"),
    ]
    for task_list, col, style, lbl in regimes:
        sub = cal_dev[cal_dev["task"].isin(task_list)].groupby("tier")["U_bal"].mean().loc[tiers4]
        b.plot(range(4), sub.to_numpy(), style, color=col, lw=2.3, ms=6.5, label=lbl)
    guide(b, 0.0)
    b.set_xticks(range(4), ["0.8B", "2B", "4B", "9B"])
    b.set(
        ylim=(-0.14, 0.48),
        xlabel="T-Decision-1 模型档位（统一 D2 协议）",
        ylabel="每有标候选平均均衡效用 U_bal",
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.9, columnspacing=0.9)

    save(fig, dest, "noul")


def plot_escalation(folder: Path, dest: Path) -> None:
    curves = pd.read_csv(folder / "escalation_curves.csv")
    pairs = pd.read_csv(folder / "escalation_pairs.csv")
    captured = pd.read_csv(folder / "escalation_captured_summary.csv")
    dev = pd.read_csv(folder / "noul_dev_tasks.csv")

    fig, a, b = panels(
        "A   八道外部任务：不确定带回退的成本–效用轨迹",
        "B   八道外部任务：换档与 20% 回退的单位卡秒效用",
    )

    # Strictly use the exact same 8 complete-label external tasks (61,835 candidates) in BOTH panels.
    ext8_curves = curves[(curves["cal_regime"] == "external_in_task") & curves["complete_labels"]].copy()
    assert ext8_curves["task"].nunique() == 8
    s0_ext8 = dev[
        (dev["mode"] == "calibrated")
        & (dev["cal_regime"] == "external_in_task")
        & dev["complete_labels"]
    ].copy()
    assert s0_ext8["task"].nunique() == 8
    s0_9b = s0_ext8[s0_ext8["tier"] == "tdec_9b"].set_index("task")["total_card_sec"].to_dict()

    ext8_curves["rel_cost_9b"] = ext8_curves.apply(
        lambda r: r["total_cost"] / s0_9b[r["task"]], axis=1
    )
    s0_ext8["rel_cost_9b"] = s0_ext8.apply(lambda r: r["total_card_sec"] / s0_9b[r["task"]], axis=1)
    anchors = (
        s0_ext8.groupby("tier")[["rel_cost_9b", "U_bal"]]
        .mean()
        .loc[["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"]]
    )
    a.plot(
        anchors["rel_cost_9b"],
        anchors["U_bal"],
        "o:",
        color=GREY,
        lw=1.6,
        ms=7.5,
        label="单档全表直跑（0.8B–9B）",
        zorder=2,
    )
    anchor_offsets = {
        "tdec_0p8b": (6, -10),
        "tdec_2b": (7, -12),
        "tdec_4b": (6, -11),
        "tdec_9b": (5, 7),
    }
    for tier, row in anchors.iterrows():
        dx, dy = anchor_offsets[tier]
        a.annotate(
            TIER_LABELS[tier],
            (row["rel_cost_9b"], row["U_bal"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.5,
            fontweight="bold",
            color=INK,
        )

    pair_specs = [
        ("tdec_0p8b->tdec_2b", BLUE, "0.8B → 2B"),
        ("tdec_0p8b->tdec_4b", TEAL, "0.8B → 4B"),
        ("tdec_2b->tdec_4b", GOLD, "2B → 4B"),
        ("tdec_4b->tdec_9b", RED, "4B → 9B"),
    ]
    for pkey, col, lbl in pair_specs:
        sub = (
            ext8_curves[ext8_curves["pair"] == pkey]
            .groupby("requested_alpha", as_index=False)[["rel_cost_9b", "u_final_per_item"]]
            .mean()
            .sort_values("requested_alpha")
        )
        a.plot(sub["rel_cost_9b"], sub["u_final_per_item"], "-", color=col, lw=2.3, label=lbl, zorder=3)
        pt20 = sub[np.isclose(sub["requested_alpha"], 0.20)]
        a.scatter(pt20["rel_cost_9b"], pt20["u_final_per_item"], color=col, s=38, zorder=4)

    a.set(
        xlim=(0.08, 1.72),
        ylim=(0.174, 0.244),
        xlabel="相对 9B 全表直跑的累计卡秒比（实心点为回退 20% 项）",
        ylabel="八道完整标签外部任务均值 U_bal",
    )
    a.grid(axis="x", color="#e3e9ef")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=9.0, columnspacing=0.9)

    # Panel B: Exact utility transition (+2 FN->TP + 1 FP->TN vs -2 TP->FN - 1 TN->FP) on the same 8 tasks,
    # showing BOTH direct swap denominator (C_H - C_L) and two-stage 20% escalation denominator (sum_{i in F} c_{H,i}).
    p_ext8 = pairs[
        (pairs["objective"] == "U_bal")
        & (pairs["cal_regime"] == "external_in_task")
        & pairs["complete_labels"]
    ].copy()
    assert p_ext8["task"].nunique() == 8
    order_pairs = [
        "tdec_0p8b->tdec_2b",
        "tdec_0p8b->tdec_4b",
        "tdec_2b->tdec_4b",
        "tdec_0p8b->tdec_9b",
        "tdec_2b->tdec_9b",
        "tdec_4b->tdec_9b",
    ]
    agg = (
        p_ext8.groupby("pair")[["utility_gained", "utility_lost", "total_du", "delta_direct_cost_cs"]]
        .sum()
        .loc[order_pairs]
    )
    assert np.allclose(agg["utility_gained"] + agg["utility_lost"], agg["total_du"], atol=1e-9)
    gain_rate = agg["utility_gained"] / agg["delta_direct_cost_cs"]
    loss_rate = agg["utility_lost"] / agg["delta_direct_cost_cs"]
    net_swap_rate = agg["total_du"] / agg["delta_direct_cost_cs"]

    cap20 = (
        captured[np.isclose(captured["requested_alpha"], 0.20)]
        .set_index("pair")
        .loc[order_pairs]
    )
    esc20_rate = cap20["du_per_escalation_cs"]

    x = np.arange(len(order_pairs))
    b.bar(x - 0.27, gain_rate, 0.23, color=TEAL, label="换档纠错增益 / (C_H−C_L)")
    b.bar(x - 0.27, loss_rate, 0.23, color=RED, label="换档引错损失 / (C_H−C_L)")
    bars_net = b.bar(x, net_swap_rate, 0.23, color=BLUE, label="全表换档净收益 / (C_H−C_L)")
    bars_esc = b.bar(x + 0.27, esc20_rate, 0.23, color=GOLD, label="20% 回退净收益 / Σc_H")
    for rect, val in zip(bars_net, net_swap_rate, strict=True):
        y_pos = max(float(val), 0.0) + 0.14
        b.text(rect.get_x() + rect.get_width() / 2, y_pos, f"{val:+.2f}", ha="center", va="bottom", fontsize=7.8, color=INK)
    for rect, val in zip(bars_esc, esc20_rate, strict=True):
        y_pos = (float(val) + 0.14) if val >= 0 else (float(val) - 0.18)
        va = "bottom" if val >= 0 else "top"
        b.text(rect.get_x() + rect.get_width() / 2, y_pos, f"{val:+.2f}", ha="center", va=va, fontsize=7.8, color=INK)
    guide(b, 0.0)
    b.set_xticks(
        x,
        ["0.8B→2B", "0.8B→4B", "2B→4B", "0.8B→9B", "2B→9B", "4B→9B"],
    )
    b.set(
        ylim=(-6.2, 8.8),
        xlabel="模型对（低档 → 高档，61,835 条有标外部候选）",
        ylabel="每增量 GPU 卡秒的效用变化",
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.8, columnspacing=0.9)

    save(fig, dest, "escalation")


def plot_fallback(folder: Path, dest: Path) -> None:
    gf = pd.read_csv(folder / "structure_fallback_tiers.csv")
    s4 = pd.read_csv(folder / "s4_window_ablation.csv")

    fig, a, b = panels(
        "A   S1 与 S2 朝向同档 noul 回退的费用构成",
        "B   Q064 上 S4 两种回退窗口中心的成本–效用权衡",
    )

    tiers4 = ["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"]
    x = np.arange(4)
    s1 = gf[gf["kind"] == "S1"].set_index("tier").loc[tiers4]
    s2 = gf[gf["kind"] == "S2"].set_index("tier").loc[tiers4]

    w = 0.33
    a.bar(x - w / 2 - 0.02, s1["struct_fee_ratio"], w, color="#9ab6d9", label="S1 判组沉没费")
    top_s1 = a.bar(
        x - w / 2 - 0.02,
        s1["noul_fallback_ratio"],
        w,
        bottom=s1["struct_fee_ratio"],
        color=BLUE,
        label="S1 回退 noul 费",
    )
    a.bar(x + w / 2 + 0.02, s2["struct_fee_ratio"], w, color="#9bd3cd", label="S2 判组沉没费")
    top_s2 = a.bar(
        x + w / 2 + 0.02,
        s2["noul_fallback_ratio"],
        w,
        bottom=s2["struct_fee_ratio"],
        color=TEAL,
        label="S2 回退 noul 费",
    )
    a.bar_label(top_s1, labels=[f"{v:.2f}" for v in s1["mean_cr"]], padding=3, fontsize=9.2)
    a.bar_label(top_s2, labels=[f"{v:.2f}" for v in s2["mean_cr"]], padding=3, fontsize=9.2)
    guide(a, 1.0)
    a.set_xticks(x, ["0.8B", "2B", "4B", "9B"])
    a.set(
        ylim=(0, 1.62),
        xlabel="模型档位（每档 40 个分组配对格均值）",
        ylabel="相对同档逐项 noul 的总成本比",
    )
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9.0, columnspacing=1.0)

    # Panel B: Joint cost ratio (x) vs per-item ΔU (y) across w in {0.0, 0.1, 0.2, 0.3, 0.4}
    # comparing Midpoint window |p - 0.5| < w (dashed) vs Utility-boundary window |p - tau*| <= w (solid)
    # on 2B, 4B, 9B (0.8B has +0.09..+0.12 ΔU and is reported in the text/table so y-scale stays crisp near 0).
    b.axhline(0.0, color=GREY, lw=1.0, ls=":", zorder=1)
    b.axhline(-0.01, color=RED, lw=1.1, ls="--", alpha=0.65, zorder=1)
    b.axvline(1.0, color=GREY, lw=1.1, ls="--", zorder=1)
    b.text(0.39, -0.0093, "每项效用差 −0.01 参考线", fontsize=8.8, color=RED)

    tier_styles = [
        ("tdec_2b", TEAL, "s", "2B"),
        ("tdec_4b", GOLD, "D", "4B"),
        ("tdec_9b", RED, "^", "9B"),
    ]
    for tier, col, mk, tname in tier_styles:
        sub_mid = s4[(s4["tier"] == tier) & (s4["window_kind"] == "midpoint_0p5_raw")].sort_values("width")
        sub_tau = s4[(s4["tier"] == tier) & (s4["window_kind"] == "utility_tau_raw")].sort_values("width")
        b.plot(
            sub_mid["cr"],
            sub_mid["du"],
            ls="--",
            marker=mk,
            color=col,
            lw=1.7,
            ms=5.2,
            alpha=0.72,
            label=f"{tname} 中点 0.5 窗口",
        )
        b.plot(
            sub_tau["cr"],
            sub_tau["du"],
            ls="-",
            marker=mk,
            color=col,
            lw=2.3,
            ms=6.0,
            label=f"{tname} 效用 τ* 窗口",
        )
        # Annotate w=0 and w=0.2 on 4B utility window to guide reading direction
        if tier == "tdec_4b":
            r0 = sub_tau[np.isclose(sub_tau["width"], 0.0)].iloc[0]
            r2 = sub_tau[np.isclose(sub_tau["width"], 0.2)].iloc[0]
            b.annotate("w=0", (r0["cr"], r0["du"]), xytext=(6, -4), textcoords="offset points", fontsize=8.6, color=INK)
            b.annotate("w=0.2", (r2["cr"], r2["du"]), xytext=(5, -11), textcoords="offset points", fontsize=8.6, color=INK)

    b.set(
        xlim=(0.37, 1.03),
        ylim=(-0.027, 0.013),
        xlabel="相对同档逐项 noul 的总成本比（w 从 0 增至 0.4）",
        ylabel="相对同档逐项 noul 的每项效用差 ΔU",
    )
    b.grid(axis="x", color="#e3e9ef")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.6, columnspacing=0.8)

    save(fig, dest, "fallback")


def main(folder: Path, main2_dir: Path, dest: Path = DOC) -> None:
    with mpl.rc_context(STYLE):
        plot_accounting(folder, main2_dir, dest)
        plot_noul(folder, dest)
        plot_escalation(folder, dest)
        plot_fallback(folder, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--main2", type=Path, default=Path("runs/main2/audited"))
    parser.add_argument("--dest", type=Path, default=DOC)
    args = parser.parse_args()
    main(args.folder, args.main2, args.dest)
