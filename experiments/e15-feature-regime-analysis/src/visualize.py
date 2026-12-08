"""Generate publication-grade matplotlib figures for E15 Feature Regime & Crossover Analysis."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TIER_COLORS = {
    "tdec_2b": "#1f77b4",
    "tdec_4b": "#2ca02c",
    "tdec_9b": "#0b4f6c",
    "qwen4_off": "#ff7f0e",
    "qwen4_low": "#d62728",
    "qwen4_high": "#8c1d40",
}
TIER_SHORT = {
    "tdec_2b": "T-Dec 2B",
    "tdec_4b": "T-Dec 4B",
    "tdec_9b": "T-Dec 9B",
    "qwen4_off": "Qwen4 off",
    "qwen4_low": "Qwen4 low",
    "qwen4_high": "Qwen4 high",
}


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 180,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })


def generate_all_figures(run_dir: Path) -> list[str]:
    _style()
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    trans = pd.read_csv(run_dir / "single_dim_transitions.csv")
    metrics = pd.read_csv(run_dir / "single_dim_metrics.csv")
    two_dim = pd.read_csv(run_dir / "two_dim_bins.csv")
    c1_df = pd.read_csv(run_dir / "controlled" / "c1_combined.csv")
    c2_df = pd.read_csv(run_dir / "controlled" / "c2_combined.csv")

    created: list[str] = []

    # ------------------------------------------------------------------
    # Fig 1: Thinking Gain (off->low) by BM25 Q1-Q4 & DM Gain (2B->9B) by Input Length Q1-Q4
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))

    ax = axes[0]
    for tid, marker in [("esci_exact", "o"), ("rotowire_points20", "s"), ("fever_supports", "^"), ("movie_positive", "D")]:
        sub = trans[(trans["scope"] == tid) & (trans["feature"] == "bm25") & (trans["transition"] == "thinking_off_to_low")].copy()
        if sub.empty:
            continue
        sub["ord"] = sub["bin"].str.extract(r"(\d+)").astype(int)
        sub = sub.sort_values("ord")
        x = np.arange(len(sub))
        y = sub["delta_err"].to_numpy() * 100.0
        yerr_lo = (sub["delta_err"] - sub["ci_lo"]).to_numpy() * 100.0
        yerr_hi = (sub["ci_hi"] - sub["delta_err"]).to_numpy() * 100.0
        ax.errorbar(x, y, yerr=[np.maximum(0, yerr_lo), np.maximum(0, yerr_hi)], marker=marker, capsize=3, linewidth=2, label=tid)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["Q1 (Lowest BM25)", "Q2", "Q3", "Q4 (Highest BM25)"])
    ax.set_ylabel("Thinking Gain: Error Reduction off -> low (pp)")
    ax.set_title("(a) Thinking Gain vs. BM25 Overlap (95% Clustered CI)")
    ax.legend(loc="upper right")

    ax = axes[1]
    for tid, marker in [("enron_entity", "o"), ("enron_pipeline", "s"), ("fever_supports", "^"), ("esci_exact", "D"), ("movie_positive", "v")]:
        sub = trans[(trans["scope"] == tid) & (trans["feature"] == "input_tokens") & (trans["transition"] == "dm_2b_to_9b_raw")].copy()
        if sub.empty:
            continue
        sub["ord"] = sub["bin"].str.extract(r"(\d+)").astype(int)
        sub = sub.sort_values("ord")
        x = np.arange(len(sub))
        y = sub["delta_err"].to_numpy() * 100.0
        yerr_lo = (sub["delta_err"] - sub["ci_lo"]).to_numpy() * 100.0
        yerr_hi = (sub["ci_hi"] - sub["delta_err"]).to_numpy() * 100.0
        ax.errorbar(x, y, yerr=[np.maximum(0, yerr_lo), np.maximum(0, yerr_hi)], marker=marker, capsize=3, linewidth=2, label=tid)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1, alpha=0.6)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["Q1 (Shortest)", "Q2", "Q3", "Q4 (Longest)"])
    ax.set_ylabel("DM Upgrade Gain: Error Reduction 2B -> 9B (pp)")
    ax.set_title("(b) DM Parameter Upgrade Gain vs. Input Length (95% CI)")
    ax.legend(loc="upper left")

    fig.tight_layout()
    p1 = fig_dir / "fig1_single_dim_gains.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    created.append(p1.name)

    # ------------------------------------------------------------------
    # Fig 2: 2D Heatmaps (Input Tokens x BM25) on ESCI & FEVER (Thinking Gain + DM Gain)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 10.0))
    specs = [
        ("esci_exact", "thinking_gain_pp", "ESCI: Thinking Gain (off -> low, pp)", "RdYlGn", -1.0, 6.0),
        ("esci_exact", "dm_upgrade_gain_pp", "ESCI: DM Upgrade Gain (2B -> 9B, pp)", "RdYlGn", -3.0, 5.0),
        ("fever_supports", "thinking_gain_pp", "FEVER: Thinking Gain (off -> low, pp)", "RdYlGn", -1.0, 2.5),
        ("rotowire_points20", "thinking_gain_pp", "Rotowire: Thinking Gain (off -> low, pp)", "RdYlGn", -0.5, 3.5),
    ]
    for ax, (tid, col, title, cmap, vmin, vmax) in zip(axes.flat, specs):
        sub = two_dim[(two_dim["task_id"] == tid) & (two_dim["feat_x"] == "input_tokens") & (two_dim["feat_y"] == "bm25")]
        xbins = sorted(sub["bin_x"].unique(), key=lambda s: int(s[1:]))
        ybins = sorted(sub["bin_y"].unique(), key=lambda s: int(s[1:]))
        mat = np.full((len(ybins), len(xbins)), np.nan)
        nmat = np.zeros((len(ybins), len(xbins)), dtype=int)
        for r in sub.itertuples(index=False):
            xi = xbins.index(r.bin_x)
            yi = ybins.index(r.bin_y)
            mat[yi, xi] = getattr(r, col)
            nmat[yi, xi] = int(r.n)
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", origin="lower")
        ax.set_xticks(range(len(xbins)))
        ax.set_xticklabels([f"Len {b}" for b in xbins])
        ax.set_yticks(range(len(ybins)))
        ax.set_yticklabels([f"BM25 {b}" for b in ybins])
        ax.set_title(title)
        for yi in range(len(ybins)):
            for xi in range(len(xbins)):
                if not np.isnan(mat[yi, xi]):
                    flag = "*" if nmat[yi, xi] < 100 else ""
                    ax.text(xi, yi, f"{mat[yi, xi]:+.2f}pp\n(n={nmat[yi, xi]}{flag})", ha="center", va="center", fontsize=8.5, color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p2 = fig_dir / "fig2_heatmap_length_x_bm25.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    created.append(p2.name)

    # ------------------------------------------------------------------
    # Fig 3: Enron Small-Model Failure Boundary (Length x BM25) & Movie/FEVER Complexity
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for ax, (tid, col, title, vmax) in zip(
        axes,
        [
            ("enron_entity", "err_raw_tdec_2b", "Enron Entity: T-Dec 2B Error Rate (%)", 18.0),
            ("enron_entity", "dm_upgrade_gain_pp", "Enron Entity: 2B -> 9B Gain (pp)", 12.0),
            ("enron_pipeline", "dm_upgrade_gain_pp", "Enron Pipeline: 2B -> 9B Gain (pp)", 14.0),
        ],
    ):
        sub = two_dim[(two_dim["task_id"] == tid) & (two_dim["feat_x"] == "input_tokens") & (two_dim["feat_y"] == "bm25")]
        xbins = sorted(sub["bin_x"].unique(), key=lambda s: int(s[1:]))
        ybins = sorted(sub["bin_y"].unique(), key=lambda s: int(s[1:]))
        mat = np.full((len(ybins), len(xbins)), np.nan)
        nmat = np.zeros((len(ybins), len(xbins)), dtype=int)
        for r in sub.itertuples(index=False):
            xi = xbins.index(r.bin_x)
            yi = ybins.index(r.bin_y)
            val = getattr(r, col) * (100.0 if col.startswith("err_") else 1.0)
            mat[yi, xi] = val
            nmat[yi, xi] = int(r.n)
        cmap = "Reds" if col.startswith("err_") else "YlGn"
        im = ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=vmax, aspect="auto", origin="lower")
        ax.set_xticks(range(len(xbins)))
        ax.set_xticklabels([f"Len {b}" for b in xbins])
        ax.set_yticks(range(len(ybins)))
        ax.set_yticklabels([f"BM25 {b}" for b in ybins])
        ax.set_title(title)
        for yi in range(len(ybins)):
            for xi in range(len(xbins)):
                if not np.isnan(mat[yi, xi]):
                    unit = "%" if col.startswith("err_") else "pp"
                    flag = "*" if nmat[yi, xi] < 100 else ""
                    ax.text(xi, yi, f"{mat[yi, xi]:.1f}{unit}\n(n={nmat[yi, xi]}{flag})", ha="center", va="center", fontsize=8.5, color="black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    p3 = fig_dir / "fig3_enron_failure_boundary.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    created.append(p3.name)

    # ------------------------------------------------------------------
    # Fig 4: Controlled Experiment C1 (Same 160 FEVER Items x Length 280 -> 4096)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))
    tiers_c = ["tdec_2b", "tdec_4b", "tdec_9b", "qwen4_off", "qwen4_low"]
    for t in tiers_c:
        sub = c1_df[c1_df["tier"] == t].sort_values("target_len")
        x = sub["avg_in_tok"].to_numpy()
        axes[0].plot(x, sub["accuracy"].to_numpy() * 100.0, marker="o", linewidth=2.2, color=TIER_COLORS[t], label=TIER_SHORT[t])
        axes[1].plot(x, sub["gpu_ms_per_op"].to_numpy(), marker="o", linewidth=2.2, color=TIER_COLORS[t], label=TIER_SHORT[t])
        axes[2].plot(x, sub["c1_p95_ms"].to_numpy(), marker="o", linewidth=2.2, color=TIER_COLORS[t], label=TIER_SHORT[t])

    axes[0].set_title("(a) Controlled Quality vs. Context Length (Same 160 FEVER Claims)")
    axes[0].set_xlabel("Actual Input Tokens")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend(loc="lower left")

    axes[1].set_title("(b) Controlled Filter Batch Cost (GPU-ms/op, 0% Doc Cache)")
    axes[1].set_xlabel("Actual Input Tokens")
    axes[1].set_ylabel("GPU-ms / op (TP-adjusted)")
    axes[1].legend(loc="upper left")

    axes[2].set_title("(c) Interactive Single-Request p95 Latency (c=1)")
    axes[2].set_xlabel("Actual Input Tokens")
    axes[2].set_ylabel("p95 Latency (ms)")
    axes[2].set_yscale("log")
    axes[2].legend(loc="upper left")

    fig.tight_layout()
    p4 = fig_dir / "fig4_controlled_c1_filter_crossover.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    created.append(p4.name)

    # ------------------------------------------------------------------
    # Fig 5: Controlled Experiment C2 (Join Prefix-Cache Crossover: L x Fanout)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), sharey=False)
    for ax, fan in zip(axes, [1, 8, 24]):
        for t in tiers_c:
            sub = c2_df[(c2_df["tier"] == t) & (c2_df["fanout"] == fan)].sort_values("target_len")
            if sub.empty:
                continue
            ax.plot(sub["target_len"].to_numpy(), sub["gpu_ms_per_op"].to_numpy(), marker="o", linewidth=2.2, color=TIER_COLORS[t], label=TIER_SHORT[t])
        ax.set_title(f"Join Prefix Reuse: Fan-out F = {fan}")
        ax.set_xlabel("Left-Anchor Prompt Length (tokens)")
        ax.set_ylabel("GPU-ms / pair (TP-adjusted)")
        ax.legend(loc="upper left")
    fig.suptitle("Controlled Suite C2: Bidirectional DM (0% Cache) vs. Causal MoE Qwen4 (RadixCache)", y=1.02, fontsize=12)
    fig.tight_layout()
    p5 = fig_dir / "fig5_controlled_c2_join_crossover.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    created.append(p5.name)

    # ------------------------------------------------------------------
    # Fig 6: Relative Cost Ratio kappa(tier / tdec_9b) vs Length (C1 Filter vs C2 Join F=24)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6))
    for ax, (df_src, title, f_filter) in zip(
        axes,
        [
            (c1_df, "(a) Controlled Filter (0% Doc Reuse): κ = Cost(tier) / Cost(T-Dec 9B)", None),
            (c2_df[c2_df["fanout"] == 24], "(b) Controlled Join (Fan-out F=24): κ = Cost(tier) / Cost(T-Dec 9B)", 24),
        ],
    ):
        ref = df_src[df_src["tier"] == "tdec_9b"].set_index("target_len")["gpu_ms_per_op"].to_dict()
        for t in ["tdec_2b", "tdec_4b", "qwen4_off", "qwen4_low"]:
            sub = df_src[df_src["tier"] == t].sort_values("target_len")
            ks = [r.gpu_ms_per_op / ref[r.target_len] for r in sub.itertuples(index=False) if r.target_len in ref]
            xs = [r.target_len for r in sub.itertuples(index=False) if r.target_len in ref]
            ax.plot(xs, ks, marker="o", linewidth=2.2, color=TIER_COLORS[t], label=TIER_SHORT[t])
        ax.axhline(1.0, color="#0b4f6c", linestyle="--", linewidth=1.6, label="T-Dec 9B (κ = 1.0×)")
        ax.set_xlabel("Input Length (tokens)")
        ax.set_ylabel("Relative Cost Multiplier κ vs. T-Dec 9B")
        ax.set_title(title)
        ax.set_yscale("log")
        ax.legend(loc="best")
    fig.tight_layout()
    p6 = fig_dir / "fig6_kappa_crossover_curves.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    created.append(p6.name)

    return created
