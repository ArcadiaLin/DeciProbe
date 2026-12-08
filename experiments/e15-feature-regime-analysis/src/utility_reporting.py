"""Data-derived utility reports. No prose claims are hardcoded from earlier runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def table(frame: pd.DataFrame, columns: list[str]) -> str:
    if frame.empty:
        return "No completed comparisons.\n"
    rows = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame[columns].itertuples(index=False, name=None):
        fields = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                fields.append(f"{value:.5g}" if np.isfinite(value) else "N/A")
            else:
                fields.append(str(value).replace("|", "\\|").replace("\n", " "))
        rows.append("| " + " | ".join(fields) + " |")
    return "\n".join(rows) + "\n"


def write_report(out: Path) -> Path:
    meta = json.loads((out / "analysis_manifest.json").read_text())
    cfg = meta["config"]
    metrics = pd.read_csv(out / "bucket_metrics.csv")
    diffs = pd.read_csv(out / "paired_utility_differences.csv")
    hetero = pd.read_csv(out / "gain_heterogeneity.csv")
    alpha = cfg["analysis"]["alpha"]
    main = metrics[(metrics.feature == "overall") & (metrics["mode"] == "fixed")]
    contrasts = diffs[(diffs.feature == "overall") & (diffs["mode"] == "fixed")]
    reliable = diffs[(diffs.fdr_q < alpha) & ~diffs.low_sample &
                     (diffs.delta_utility_b_minus_a.abs() >= cfg["analysis"]["practical_utility_delta"])]
    text = ["# E15: utility differences across data-feature buckets\n",
            f"Source: **{meta['provenance']['source']}**. Paired labeled items: **{meta['n_items']:,}**.\n",
            meta["provenance"]["protocol_note"] + "\n",
            "## Question and comparison contracts\n",
            "Which model/readout/thinking configuration changes realized final-decision utility within the same input-feature bucket? "
            "Fixed decisions are primary. OOF-calibrated probabilities with objective-specific thresholds are a separately named secondary strategy. "
            "Model parameter counts are compared under a common v2 semantic prompt; this does not identify an architecture-only causal effect.\n",
            "In v2: off_generate vs low_generate compares thinking under a common generation protocol; "
            "off_readout vs low_readout compares thinking under a common label-probability readout. "
            "low_readout reuses the exact reasoning from low_generate, excluding its final answer. "
            "Generation vs readout comparisons measure output-protocol effects.\n",
            "Historical results retain their original prompts and repair policies; they cannot answer the matched-protocol v2 question.\n",
            "## Utility and failure handling\n",
            "U = R_TP·TP − L_FP·FP − L_FN·FN, divided by all assigned items. "
            "Invalid/truncated outputs remain in that denominator with per-item utility −max(L_FP, R_TP+L_FN). "
            "Failure count is shown separately; no failed request is replaced by another tier. "
            "FPR/FNR count explicit false decisions; invalids are a separate outcome, so FNR need not equal 1−recall.\n",
            table(pd.DataFrame([{"objective": name, **obj} for name, obj in cfg["analysis"]["objectives"].items()]), ["objective", "R_TP", "L_FP", "L_FN"]),
            "## Overall fixed-decision utility by task\n",
            table(main, ["task_id", "tier", "objective", "n", "n_groups", "utility", "ci_lo", "ci_hi", "accuracy", "fpr", "fnr", "invalid"]),
            "## Overall paired utility differences\n",
            "Positive delta means tier_b has higher utility on exactly the same samples.\n",
            table(contrasts, ["task_id", "tier_a", "tier_b", "objective", "delta_utility_b_minus_a", "ci_lo", "ci_hi", "fdr_q"]),
            "## Bucket findings supported by the configured checks\n",
            "The following table is selected mechanically: group-aware q < alpha, sufficient items/groups, "
            "and absolute utility difference above the configured practical-effect threshold. "
            "This is exploratory selection, not independent confirmation or a deployable routing rule.\n",
            table(reliable.sort_values("delta_utility_b_minus_a", key=abs, ascending=False).head(80),
                  ["task_id", "feature", "bin", "n", "n_groups", "tier_a", "tier_b", "mode", "objective", "delta_utility_b_minus_a", "ci_lo", "ci_hi", "fdr_q"]),
            "## Does the upgrade gain differ between feature buckets?\n",
            "Compare gains directly, rather than comparing whether each bucket separately has a significant upgrade. "
            "Positive values below mean the lowest feature bucket has a larger upgrade gain than the highest.\n",
            table(hetero[hetero.fdr_q < alpha].sort_values("fdr_q").head(80),
                  ["task_id", "feature", "tier_a", "tier_b", "mode", "objective", "delta_gain_lower_minus_upper", "ci_lo", "ci_hi", "fdr_q"]),
            "## Artifacts and limits\n",
            "- `bucket_metrics.csv`: every bucket/strategy/objective, including low-sample flags and failed outputs.\n"
            "- `paired_utility_differences.csv`: paired utility differences, cluster-bootstrap intervals and cluster-swap p-values.\n"
            "- `gain_heterogeneity.csv`: direct lowest-vs-highest bucket gain contrasts.\n"
            "- `bin_definitions.json`: label-blind edges, missing bins and both axes of two-dimensional buckets.\n"
            "- `analysis_manifest.json`: complete config, input hashes and analysis provenance.\n",
            "BH correction is applied within each (model pair, decision mode, utility objective) family across all reported slices; "
            "heterogeneity contrasts form separate families. Quantile edges collapse ties instead of inventing four equally sized bins. "
            "Cost, latency, economic crossovers and cost-based winner maps are outside this experiment.\n"]
    text.extend(f"- {limit}\n" for limit in meta["limitations"])
    path = out / "REPORT.md"
    path.write_text("\n".join(text))
    make_figures(out, diffs)
    return path


def make_figures(out: Path, diffs: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    chosen = diffs[(diffs["mode"] == "fixed") & (diffs.objective == "U_bal")]
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    for (ta, tb), pair in chosen.groupby(["tier_a", "tier_b"]):
        one = pair[pair.feature == "total_char_len"]
        tasks = sorted(one.task_id.unique())
        if not tasks:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), squeeze=False)
        for ax, tid in zip(axes.flat, tasks):
            sub = one[one.task_id == tid].sort_values("bin")
            point = sub.delta_utility_b_minus_a.to_numpy()
            ax.errorbar(range(len(sub)), point,
                        yerr=[np.maximum(0, point - sub.ci_lo), np.maximum(0, sub.ci_hi - point)], fmt="o", capsize=3)
            ax.set_xticks(range(len(sub)), [f"{r.bin}\nn={r.n}, g={r.n_groups}" for r in sub.itertuples()])
            ax.axhline(0, color="gray", linestyle="--")
            ax.set_title(tid)
            ax.set_ylabel("Delta U_bal (b - a)")
        for ax in list(axes.flat)[len(tasks):]:
            ax.set_visible(False)
        fig.suptitle(f"{ta} -> {tb}; data character length; cluster CI")
        fig.tight_layout()
        fig.savefig(fig_dir / f"length_{ta}_to_{tb}.png", dpi=160)
        plt.close(fig)
        heat = pair[pair.feature == "total_char_len__x__bm25"]
        fig, axes = plt.subplots(2, 3, figsize=(14, 8), squeeze=False)
        for ax, tid in zip(axes.flat, tasks):
            sub = heat[heat.task_id == tid].copy()
            if sub.empty:
                ax.set_visible(False)
                continue
            sub[["x", "y"]] = sub["bin"].str.split("/", expand=True)
            pivot = sub.pivot(index="x", columns="y", values="delta_utility_b_minus_a")
            image = ax.imshow(pivot, cmap="RdBu", vmin=-0.1, vmax=0.1)
            ax.set_xticks(range(len(pivot.columns)), pivot.columns)
            ax.set_yticks(range(len(pivot.index)), pivot.index)
            ax.set_title(tid)
            for row in sub.itertuples():
                x, y = list(pivot.index).index(row.x), list(pivot.columns).index(row.y)
                flag = "*" if row.low_sample else ""
                ax.text(y, x, f"{row.delta_utility_b_minus_a:+.3f}\nn={row.n},g={row.n_groups}{flag}", ha="center", va="center", fontsize=6)
            fig.colorbar(image, ax=ax, shrink=0.6)
        for ax in list(axes.flat)[len(tasks):]:
            ax.set_visible(False)
        fig.suptitle(f"Delta U_bal: {ta} -> {tb}; length x BM25; * = low sample")
        fig.tight_layout()
        fig.savefig(fig_dir / f"heatmap_{ta}_to_{tb}.png", dpi=160)
        plt.close(fig)
