"""Regenerate the report figures from the frozen development tables."""

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle

from .analyze import KEY

INK, TEAL, BLUE, RED, GOLD, GREY = "#182f46", "#007e76", "#3066ac", "#bc4833", "#d6922b", "#60738a"
PALETTE = [BLUE, TEAL, GOLD, RED]
NAMES = ["0.8B", "2B", "4B", "9B"]
TIERS = ["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"]
STYLE = {
    "font.family": ["DejaVu Sans", "Noto Sans CJK JP"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#c9d3dd",
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.titleweight": "bold",
    "axes.titlepad": 12,
    "axes.titlecolor": INK,
    "axes.axisbelow": True,
    "font.size": 11,
    "axes.labelpad": 9,
    "legend.frameon": False,
    "ytick.major.size": 0,
    "xtick.major.size": 0,
}
ROOT = Path("docs/experiments/figures/main2")


def panels(left, right):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.17, top=0.84, wspace=0.28)
    for ax, title in zip(axes, [left, right]):
        ax.set_title(title, loc="left", fontsize=14)
        ax.grid(axis="y", color="#e3e9ef")
    return fig, *axes


def save(fig, dest, name):
    dest.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest / f"{name}.png", dpi=170, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def guide(ax, y=1):
    ax.axhline(y, color=GREY, lw=1.2, ls="--", zorder=1)


def matrix(g, dest):
    names = {
        "biodex_reaction": "BioDEX",
        "enron_entity": "Enron entity",
        "enron_pipeline": "Enron pipeline",
        "movie_negative": "Movie",
        "fever_supports": "FEVER",
        "esci_exact": "ESCI",
    }
    order = [
        "biodex_reaction",
        "semceb_Q023",
        "enron_entity",
        "enron_pipeline",
        "semceb_Q068",
        "semceb_Q083",
        "esci_exact",
        "fever_supports",
        "movie_negative",
    ]
    g = g.copy()
    g["rank"] = g.task.map(order.index)
    g["label"] = (
        g.task.apply(lambda t: names.get(t, t.removeprefix("semceb_")))
        + "   "
        + g.bucket.replace("b0+b1+b2", "b0–2")
    )
    rows = g.sort_values(["rank", "bucket"]).label.unique()
    fig, axes = plt.subplots(1, 4, figsize=(14.5, 8.6), sharey=True)
    fig.subplots_adjust(wspace=0.09, top=0.88, left=0.151, bottom=0.09, right=0.99)
    colors = ["#f9ded2", "#faeebf", "#cee8e3"]
    for i, (ax, (kind, k)) in enumerate(zip(axes, [("S1", 4), ("S1", 8), ("S2", 4), ("S2", 8)])):
        frame = g[(g.kind == kind) & (g.k == k)].set_index(["label", "tier"])
        for j, label in enumerate(rows):
            for m, t in enumerate(TIERS):
                x = frame.loc[(label, t)]
                col = 2 if x.passed else int(x.cr < 1 - 1e-10)
                ax.add_patch(
                    Rectangle((m - 0.5, j - 0.5), 1, 1, color=colors[col], ec="white", lw=1.5)
                )
                ax.text(
                    m,
                    j,
                    f"{x.cr:.2f}",
                    color=[RED, "#8a570a", "#005952"][col],
                    ha="center",
                    va="center",
                    fontsize=10.5,
                )
        ax.set(xlim=(-0.5, 3.5), ylim=(len(rows) - 0.5, -0.5))
        ax.set_title(f"{kind}    /    k = {k}", fontsize=14)
        ax.xaxis.tick_top()
        ax.set_xticks(range(4), NAMES)
        ax.set_yticks(range(len(rows)), rows)
        ax.spines["bottom"].set_visible(False)
    fig.legend(
        handles=[
            Patch(facecolor=c, label=l)
            for c, l in zip(
                colors, ["成本持平或更高", "节省成本，效用区间未过线", "节省成本，效用区间过线"]
            )
        ],
        ncol=3,
        loc="lower center",
    )
    save(fig, dest, "domain")


def loads(g, dest):
    fig, left, right = panels("A   分桶阳性率与分组收益", "B   输入长度与分组判断费用")
    z = g[g.kind == "S1"].copy()
    z["mean_tokens"] = z.s0_tokens / z.n
    z["struct_ratio"] = z.structure_cost / z.baseline_cost
    for tasks, color, label in [
        (["semceb_Q068", "semceb_Q083", "biodex_reaction"], TEAL, "共享侧连接"),
        (["esci_exact"], GOLD, "ESCI"),
        (
            ["semceb_Q023", "enron_pipeline", "enron_entity", "movie_negative", "fever_supports"],
            BLUE,
            "过滤",
        ),
    ]:
        u = z[z.task.isin(tasks)]
        left.scatter(
            100 * u.prevalence,
            u.cr,
            color=color,
            s=31,
            alpha=0.7,
            edgecolor="white",
            lw=0.4,
            label=label,
        )
        right.scatter(
            u.mean_tokens, u.struct_ratio, color=color, s=34, alpha=0.73, edgecolor="white", lw=0.4
        )
    for ax in (left, right):
        guide(ax)
    left.set_xscale("symlog", linthresh=0.2)
    left.set_xticks([0, 0.2, 1, 5, 20, 75], ["0", "0.2", "1", "5", "20", "75"])
    left.legend(loc="lower right", fontsize=10)
    left.set(xlabel="桶内阳性率（%，分段对数轴）", ylabel="S1 含回退成本比")
    right.set_xscale("log")
    right.set_xticks(
        [120, 250, 500, 1000, 2000, 4500], ["120", "250", "500", "1,000", "2,000", "4,500"]
    )
    right.set(
        xlabel="S0 平均输入 token 数（对数轴）",
        ylabel="仅判组费用 / 全量 S0 费用",
        ylim=(0.06, 1.24),
    )
    for x, y, text in [
        (145, 0.72, "Q023"),
        (305, 0.3, "Q068 / Q083"),
        (800, 1.1, "Enron"),
        (3450, 0.35, "BioDEX"),
    ]:
        right.text(x, y, text, color=INK, fontsize=10)
    save(fig, dest, "load")


def groups(g, s, dest):
    fig, left, right = panels("A   开组率和成本交叉点", "B   提高开组阈值的代价")
    z = s[s.primary & (s.kind == "S1")].merge(g[KEY + ["prop"]], on=KEY)
    left.plot([0, 1], [0, 1], ls="--", lw=1, color=GREY)
    left.fill_between([0, 1], [0, 1], [1, 1], color="#ebf6f4")
    for mask, color, label in [
        (z.prop.eq(True), TEAL, "稀疏"),
        (z.prop.eq(False), RED, "高密度"),
        (z.prop.isna(), BLUE, "未分型"),
    ]:
        part = z[mask]
        left.scatter(
            part.opened,
            part.break_even,
            s=33,
            color=color,
            alpha=0.8,
            edgecolor="white",
            lw=0.5,
            label=label,
        )
    left.set(
        xlabel="非单成员组的开组比例",
        ylabel="可容许的回退成本比例",
        xlim=(-0.04, 1.04),
        ylim=(-0.04, 1.04),
    )
    left.legend(loc="upper center", ncol=3, fontsize=10)
    left.text(0.06, 0.72, "较易节省", color=TEAL)
    left.text(0.53, 0.09, "较易增费", color=RED)
    a = s[s.gate == "S1"].groupby("t0").agg(cr=("cr", "mean"), miss=("nonempty_closed", "sum"))
    right.plot(a.index, a.cr, "o-", color=BLUE, lw=2.4)
    guide(right)
    right.set(xlabel="S1 开组阈值", ylabel="平均成本比", ylim=(0.8, 1.44))
    right.yaxis.label.set_color(BLUE)
    second = right.twinx()
    second.plot(a.index, a.miss, "s-", color=RED, lw=2.4)
    second.set_ylabel("误关非空组次数", color=RED)
    second.set_ylim(0, 2500)
    save(fig, dest, "opening")


def witness(s, cfg, dest):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5))
    fig.subplots_adjust(wspace=0.24)
    z = s[s.gate == "verify"].assign(skipped=s.witness_missed + s.false_close_items)
    for ax, col, title, cm, fmt in zip(
        axs,
        ["cr", "skipped"],
        ["A   S2 平均成本比", "B   关组或单核验跳过的正例次数"],
        ["GnBu", "OrRd"],
        [".2f", ".0f"],
    ):
        df = z.pivot_table(
            index="t0", columns="t1", values=col, aggfunc="mean" if col == "cr" else "sum"
        )
        values = df.to_numpy()
        im = ax.imshow(values, cmap=cm, aspect="auto")
        ax.set_xticks(range(len(df.columns)), df.columns)
        ax.set_yticks(range(len(df.index)), df.index)
        ax.set(xlabel="单见证阈值  θ₁", ylabel="关组阈值  θ₀")
        ax.set_title(title, loc="left", fontsize=14)
        for (i, j), v in np.ndenumerate(values):
            ax.text(
                j,
                i,
                format(v, fmt),
                color="white" if im.norm(v) > 0.63 else INK,
                ha="center",
                va="center",
            )
        t, u = cfg["s2_thresholds"]
        ax.add_patch(
            Rectangle(
                (df.columns.get_loc(u) - 0.47, df.index.get_loc(t) - 0.47),
                0.94,
                0.94,
                ec=GOLD,
                fc="none",
                lw=3,
            )
        )
    save(fig, dest, "witness")


def tier(g, dest):
    fig, left, right = panels("A   Q068  四桶合计成本比", "B   Q068  最终效用总量")
    sub = g[g.task == "semceb_Q068"]
    x = np.arange(4)
    base = sub[(sub.kind == "S1") & (sub.k == 4)].groupby("tier").base_utility.sum().reindex(TIERS)
    right.plot(x, base, ls="--", marker="D", color=INK, lw=1.3, label="S0")
    for i, ((kind, k), v) in enumerate(sub.groupby(["kind", "k"])):
        a = v.groupby("tier").sum(numeric_only=True).reindex(TIERS)
        color = [TEAL, BLUE, RED, GOLD][i]
        left.bar(
            x + (i - 1.5) * 0.19,
            a.cost / a.baseline_cost,
            0.17,
            color=color,
            label=f"{kind}  k={k}",
        )
        right.scatter(
            x + (i - 1.5) * 0.075, a.utility, color=color, zorder=3, s=55, edgecolor="white"
        )
    guide(left)
    left.set_ylim(0, 1.82)
    left.set_ylabel("相对同档 S0 的成本比")
    left.legend(ncol=2, fontsize=10, loc="upper right")
    right.set_ylabel("均衡效用")
    right.legend(loc="lower right")
    for ax in (left, right):
        ax.set_xticks(x, NAMES)
    save(fig, dest, "tiers")


def reuse(f, r, dest):
    fig, left, right = panels("A   Q064  同一批实体参与更多比较", "B   Q064  四档效用差和 95% 区间")
    z = f[(f.kind == "S4") & (f.task == "semceb_Q064")].set_index("tier")
    for i, (t, c, l) in enumerate(zip(TIERS, PALETTE, NAMES)):
        v = r[(r.tier == t) & (r.width == 0)].groupby("degree").cr.mean()
        left.plot(v.index, v, "o-", color=c, label=l, lw=2)
        a = z.loc[t]
        right.errorbar(
            a.du, 3 - i, xerr=[[a.du - a.lo], [a.hi - a.du]], color=c, fmt="o", capsize=5, lw=2.2
        )
    guide(left)
    left.set_xticks(v.index)
    left.set(xlabel="每实体出边数", ylabel="成本比", ylim=(0.35, 1.1))
    left.legend(ncol=2)
    right.axvline(-0.01, ls="--", color=RED, lw=1.4, label="容限下界  −0.01")
    right.axvline(0, color=GREY, lw=1)
    right.set_yticks([3, 2, 1, 0], NAMES)
    right.set(xlabel="每项效用差", ylim=(-0.65, 3.7))
    right.legend(loc="lower right", fontsize=10)
    save(fig, dest, "reuse")


def closure(d, dest):
    fig, left, right = panels("A   Q068  等价闭包", "B   Q064  严格偏序闭包")
    for ax, task in [(left, "semceb_Q068"), (right, "semceb_Q064")]:
        z = d[
            (d.task == task)
            & (d.goal == "U_bal")
            & d.kind.isin(["strict_order", "equivalence"])
            & d["mode"].isin(["forced", "wave"])
        ]
        for i, (t, c, l) in enumerate(zip(TIERS, PALETTE, NAMES)):
            v = z[z.tier == t].sort_values("wave")
            ax.plot(range(3), v.cr, "o-", color=c, label=l, lw=2.3)
            for j, halt in enumerate(v.halted):
                if halt:
                    ax.scatter(
                        j, v.iloc[j].cr, s=190, facecolor="none", edgecolor=RED, lw=2, zorder=5
                    )
        guide(ax)
        ax.set_xticks(range(3), ["32", "128", "512"])
        ax.set(xlabel="每波最多派发的动作数", ylabel="成本比", ylim=(0.1, 1.07), xlim=(-0.13, 2.13))
    right.legend(ncol=2, loc="lower left")
    save(fig, dest, "closure")


def probes(d, cfg, dest):
    fig, left, right = panels("A   已分型查询上的准入成本", "B   所有分组桶上的试探规模")
    a = d[(d.goal == "U_bal") & d.prop.notna() & d["size"].isin([0, cfg["probes"]["primary"]])]
    order = ["S1", "S2", "S4", "equivalence", "strict_order"]
    for j, (m, c, l) in enumerate(
        [("forced", GOLD, "强制"), ("declared", TEAL, "声明"), ("probe", BLUE, "探针")]
    ):
        v = a[a["mode"] == m].groupby("kind").cr.mean().reindex(order)
        left.bar(np.arange(len(v)) + (j - 1) * 0.25, v, width=0.23, color=c, label=l)
    left.set_xticks(range(5), ["S1", "S2", "S4", "等价", "偏序"])
    left.set(ylabel="平均成本比", ylim=(0, 1.53))
    left.legend(ncol=3, loc="upper right", fontsize=10)
    for kind, c in [("S1", TEAL), ("S2", BLUE)]:
        sub = d[(d.kind == kind) & (d["mode"] == "probe")]
        v = sub.groupby("size").cr.mean()
        right.plot(v.index, v, "o-", color=c, label=kind, lw=2.5)
        for x, y in v.items():
            right.annotate(
                f"{y:.3f}",
                (x, y),
                xytext=(0, 9 if kind == "S2" else -17),
                textcoords="offset points",
                ha="center",
                color=c,
            )
    right.set_xticks(v.index)
    right.set(xlabel="每桶计划探针组数", ylabel="平均成本比", ylim=(0.83, 1.2), xlim=(1.5, 34))
    right.legend(ncol=2, loc="upper left")
    for ax in (left, right):
        guide(ax)
    save(fig, dest, "probes")


def timing(d, t, dest):
    fig, left, right = panels("A   4B 补采批次的耗时预测", "B   探针估计与整桶强制执行")
    for ax in (left, right):
        ax.plot([0, 1], [0, 1], transform=ax.transAxes, c=GREY, lw=1, ls="--")
    for k, c in zip(["S1", "S2", "S4"], [TEAL, BLUE, RED]):
        v = t[t.kind == k]
        left.scatter(v.estimate, v.actual, color=c, s=26, alpha=0.78, label=k)
        z = d[(d.kind == k) & (d["mode"] == "probe") & (d["size"] == 16)]
        if len(z) and k != "S4":
            right.scatter(
                z.forecast_cr, z.cr_forced, s=18, alpha=0.5, edgecolors="none", color=c, label=k
            )
    left.set(xlabel="按 E16 费率预测的卡秒", ylabel="批次实测卡秒", xlim=(0, 84), ylim=(0, 84))
    right.set(xlabel="样本内成本比", ylabel="全桶成本比", xlim=(0, 2.2), ylim=(0, 2.2))
    right.axvline(0.95, color=RED, ls=":", lw=1.4)
    guide(right)
    for ax in (left, right):
        ax.legend(loc="upper left")
    save(fig, dest, "timing")


def plot(folder, dest):
    cfg = json.loads((folder / "manifest.json").read_text())["plan"]
    d = pd.read_csv(folder / "outcomes.csv")
    f = d[(d["mode"] == "forced") & (d.goal == "U_bal")]
    g = f[f.k > 0]
    s = pd.read_csv(folder / "thresholds.csv")
    with mpl.rc_context(STYLE):
        matrix(g, dest)
        loads(g, dest)
        groups(g, s, dest)
        witness(s, cfg, dest)
        tier(g, dest)
        reuse(f, pd.read_csv(folder / "reuse.csv"), dest)
        closure(d, dest)
        probes(d, cfg, dest)
        timing(d, pd.read_csv(folder / "timing.csv"), dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--dest", type=Path, default=ROOT)
    args = parser.parse_args()
    plot(args.folder, args.dest)
