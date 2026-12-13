"""Compare aligned alternatives and render the four development reports."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from .plot import BLUE, GREY, RED, STYLE, TEAL, guide, mpl, panels, save

DOC = Path("docs/experiments/main2/figures")
GROUP = ["task", "bucket", "tier", "k"]
PATH = ["task", "tier", "k"]
FEATURES = ["single", "bge_m3_cos", "bm25", "keyword_overlap", "total_char_len"]


def choices(fixed):
    common = ["n", "prevalence", "baseline_cost", "base_utility", "base_tp", "base_fp", "base_fn"]
    values = ["cost", "structure_cost", "n_point", "utility", "lo", "passed", "changed"]
    groups = fixed[fixed.k > 0].set_index(GROUP)
    one, two = (groups[groups.kind == kind].sort_index() for kind in ["S1", "S2"])
    pd.testing.assert_frame_equal(one[common], two[common])
    table = one[common].copy()
    costs = pd.DataFrame({"S0": one.baseline_cost})
    for name, cells in [("S1", one), ("S2", two)]:
        table = table.join(cells[values].add_prefix(name + "_"), validate="one_to_one")
        costs[name] = cells.cost.where(cells.passed)
    table["choice"] = costs.idxmin(axis=1)
    return table.reset_index()


def properties(fixed, trials):
    keys = ["kind", "task", "tier"]
    result = fixed[fixed.k == 0][
        keys + ["prop", "cr", "n", "known", "tp", "base_tp", "lo", "passed"]
    ]
    probes = (
        trials[trials.k == 0]
        .groupby(keys)
        .agg(
            admitted=("admitted", "sum"),
            runs=("seed", "size"),
            paid_ratio=("cr", "mean"),
            paid_pass=("passed", "sum"),
        )
    )
    return result.merge(probes, on=keys, how="left", validate="one_to_one")


def directions(pairs, dest):
    fig, a, b = panels("A   FEVER  ·  同分数、同一批候选", "B   Movie  ·  固定分桶与重算相似度")
    for ax, name, label, flip in [
        (a, "fever_supports", "支持", "反驳"),
        (b, "movie_positive", "好评", "差评（沿用好评桶）"),
    ]:
        t = pairs[pairs.anchor == name].sort_values("bucket")
        ax.plot(t.bucket, t.rate * 100, "o-", color=BLUE, lw=2.5, label=label)
        ax.plot(t.bucket, t.flip * 100, "s--", color=RED, lw=2.5, label=flip)
        ax.set(
            xticks=range(4),
            xticklabels=["b0", "b1", "b2", "b3"],
            ylim=(0, 100),
            xlabel="BGE-M3 余弦相似度从低到高",
            ylabel="桶内满足谓词的比例（%）",
        )
    t = pairs[pairs.anchor == "movie_negative"].sort_values("bucket")
    b.plot(t.bucket, t.rate * 100, "^-", color=TEAL, lw=2.5, label="差评（改用差评桶）")
    for ax in (a, b):
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=10, columnspacing=1
        )
    save(fig, dest, "direction")


def potential(df, dest):
    t = (
        df[df.k == 8]
        .groupby(["task", "feature"])[["skip_empty", "skip_single", "n", "tail", "pos"]]
        .sum()
    )
    assert (t.groupby(level=0)[["n", "pos"]].nunique() == 1).all().all()
    vals = t[["skip_empty", "skip_single", "tail"]].div(t.n, axis=0) * 100
    fig, a, b = panels("A   理想关空组可省的逐项调用", "B   理想定位唯一正例可再省的逐项调用")
    for ax, col in [(a, "skip_empty"), (b, "skip_single")]:
        mat = vals[col].unstack().loc[["semceb_Q023", "semceb_Q068", "semceb_Q083"], FEATURES]
        for i, (task, row) in enumerate(mat.iterrows()):
            bars = ax.bar(
                np.arange(5) + 0.265 * (i - 1),
                row,
                0.255,
                color=[BLUE, TEAL, RED][i],
                label=task[-4:],
            )
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=9)
        ax.set_xticks(range(5), ["不分桶", "BGE-M3", "BM25", "关键词", "总长度"])
        ax.set(ylabel="占全查询候选比例（%）", ylim=(0, mat.max().max() * 1.22))
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    save(fig, dest, "potential")
    return vals.reset_index()


def bucket_plot(bucket, dest):
    t = bucket.query("task=='semceb_Q068' and tier=='tdec_4b' and k==8").sort_values("bucket")
    fig, a, b = panels("A   Q068  ·  4B  ·  每桶估算卡秒", "B   同样的返回集，需要多少次逐项判断")
    assert (t[["S1_changed", "S2_changed"]] == 0).all().all()
    for i, (name, col, cost, points) in enumerate(
        [
            ("S0", GREY, "baseline_cost", "n"),
            ("S1", BLUE, "S1_cost", "S1_n_point"),
            ("S2", TEAL, "S2_cost", "S2_n_point"),
        ]
    ):
        for ax, key, fmt in [(a, cost, "%.1f"), (b, points, "%.0f")]:
            bars = ax.bar(np.arange(4) + 0.27 * (i - 1), t[key], 0.26, label=name, color=col)
            ax.bar_label(bars, fmt=fmt, padding=3, fontsize=9)
    for ax in [a, b]:
        ax.set_xticks(range(4), [f"{x.bucket}   {100 * x.prevalence:.2f}%" for x in t.itertuples()])
        ax.set_xlabel("BM25 分桶与桶内阳性率  ·  每桶 885 对  ·  k = 8")
        ax.margins(y=0.15)
        ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, dest, "buckets")


def property_plot(props, dest):
    names = [
        ("S4", "semceb_Q064"),
        ("S4", "semceb_Q063"),
        ("S4", "rotowire_points20"),
        ("equivalence", "semceb_Q068"),
        ("equivalence", "semceb_Q083"),
        ("strict_order", "semceb_Q064"),
        ("strict_order", "semceb_Q083"),
    ]
    mat = (
        props.groupby(["kind", "task"])
        .agg(
            cr=("cr", "mean"),
            admitted=("admitted", "sum"),
            runs=("runs", "sum"),
            prop=("prop", "first"),
        )
        .loc[names]
    )
    fig, a, b = panels("A   强制使用时的平均成本比", "B   付费试探放行次数（共 12 次）")
    for ax, key, fmt, limit in [(a, "cr", "%.3f", 1.18), (b, "admitted", "%.0f", 12)]:
        bars = ax.bar(
            range(len(mat)), mat[key], color=[TEAL if x else RED for x in mat.prop], width=0.72
        )
        ax.bar_label(bars, fmt=fmt, padding=4, fontsize=10)
        ax.set_xticks(
            range(len(mat)),
            [
                "S4\nQ064",
                "S4\nQ063",
                "S4\nRoto",
                "等价\nQ068",
                "等价\nQ083",
                "偏序\nQ064",
                "偏序\nQ083",
            ],
        )
        ax.set_ylim(0, limit)
    guide(a)
    fig.text(
        0.52, -0.01, "绿色为具备所需性质的查询，红色为负对照。左图虚线表示同档 S0。", ha="center"
    )
    save(fig, dest, "properties")


def routing_plot(routes, dest):
    m = routes.pivot_table(index=PATH, columns="mode", values="cr")
    fig, a, b = panels("A   已知完整结果时的节省空间", "B   看过相同付费样本后的实际节省")
    avg = m.groupby("task").mean()
    avg.loc["平均"] = m.mean()
    for ax, cols, names in [
        (a, ["best_fixed", "best_mix"], ["全查询固定", "逐桶混用"]),
        (b, ["pooled", "local"], ["合并试探结果", "逐桶单独决策"]),
    ]:
        for i, col in enumerate(cols):
            bars = ax.bar(
                np.arange(4) + 0.34 * (i - 0.5),
                100 * (1 - avg[col]),
                0.33,
                label=names[i],
                color=[BLUE, TEAL][i],
            )
            ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=10)
        guide(ax, 0)
        ax.set(ylim=(-6, 28), ylabel="相对同档 S0 节省的卡秒（%）")
        ax.set_xticks(range(4), ["Q023", "Q068", "Q083", "等权平均"])
        ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.10))
    save(fig, dest, "routing")
    return m.reset_index()


def main(folder, previous, dest):
    config = json.loads((folder / "manifest.json").read_text())
    cfg = config["base"]
    if json.loads((previous / "manifest.json").read_text())["plan"] != cfg:
        raise ValueError("different base protocols")
    old = pd.read_csv(previous / "outcomes.csv")
    fixed = old[(old["mode"] == "forced") & (old.goal == cfg["objective"])]
    probes = old[(old["mode"] == "probe") & (old["size"] == cfg["probes"]["primary"])]
    table = choices(fixed)
    props = properties(fixed, probes)
    routes = pd.read_csv(folder / "routing.csv")
    density = pd.read_csv(folder / "density.csv")
    pairs = pd.read_csv(folder / "direction.csv")
    # Two independent checks on the transition from composition to measured paths.
    thresholds = pd.read_csv(previous / "thresholds.csv")
    for task in config["plan"]["full_queries"]:
        feature = "bm25" if task == "semceb_Q068" else "bge_m3_cos"
        generated = density[(density.task == task) & (density.feature == feature)].copy()
        generated["bucket"] = "b" + generated.bucket.astype(str)
        counts = thresholds[(thresholds.task == task) & thresholds.primary]
        merged = counts.merge(
            generated, on=["bucket", "k"], validate="many_to_one", suffixes=("_dm", "_labels")
        )
        assert len(merged) == len(counts) > 0
        for name in ["empty", "groups"]:
            assert (merged[name + "_dm"] == merged[name + "_labels"]).all()
    matched = (
        table[table.task.isin(config["plan"]["full_queries"])]
        .groupby(PATH)[["baseline_cost", "S1_cost", "S2_cost"]]
        .sum()
    )
    for mode, col in zip(["S0", "S1", "S2"], matched.columns):
        actual = routes[routes["mode"] == mode].set_index(PATH)
        pd.testing.assert_series_equal(
            matched[col], (actual.cost - actual.feature).sort_index(), check_names=False
        )
    with mpl.rc_context(STYLE):
        directions(pairs, dest)
        potential(density, dest).to_csv(folder / "potential.csv", index=False)
        bucket_plot(table, dest)
        property_plot(props, dest)
        routing_plot(routes, dest).to_csv(folder / "routes_by_cell.csv", index=False)
    table.to_csv(folder / "bucket_choices.csv", index=False)
    props.to_csv(folder / "properties.csv", index=False)
    files = [
        *folder.glob("*.csv"),
        *folder.glob("*.jsonl.gz"),
        folder / "manifest.json",
        previous / "manifest.json",
        previous / "outcomes.csv",
        previous / "thresholds.csv",
        *Path(__file__).parent.glob("*.py"),
        *dest.glob("*.png"),
        Path(config["plan"]["e17"]),
        Path("experiments/e17-operator-structure/src/slices.py"),
    ]
    (folder / "outputs.json").write_text(
        json.dumps({str(f): sha256(f.read_bytes()).hexdigest() for f in sorted(files)}, indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=DOC)
    args = parser.parse_args()
    main(args.folder, args.previous, args.dest)
