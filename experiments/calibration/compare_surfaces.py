"""Compare hardware-cost-surface-v1 vs v2, run full cross-checks, and render editorial figures."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from experiments.calibration.support import BLUE, GOLD, GREY, INK, RED, STYLE, TEAL
from system.dm.acquisition.snapshot import Snapshot
from system.physical.hardware_cost import HardwareCostSurface

V1_DIR = Path("runs/calibration/hardware-cost-surface-v1")
V2_DIR = Path("runs/calibration/hardware-cost-surface-v2")
FIG_DIR = Path("docs/experiments/calibration/figures")

TIERS = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
TIER_LABELS = {
    "tdec_0p8b": "T-Decision-1-0.8B",
    "tdec_2b": "T-Decision-1-2B",
    "tdec_4b": "T-Decision-1-4B",
    "tdec_9b": "T-Decision-1-9B",
}
TIER_SHORT = {"tdec_0p8b": "0.8B", "tdec_2b": "2B", "tdec_4b": "4B", "tdec_9b": "9B"}
TIER_COLORS = {"tdec_0p8b": BLUE, "tdec_2b": TEAL, "tdec_4b": GOLD, "tdec_9b": RED}

PLOT_STYLE = {
    **STYLE,
    "font.family": ["DejaVu Sans", "Noto Sans CJK SC", "Noto Sans CJK JP"],
    "axes.unicode_minus": False,
}


def _save_fig(fig: plt.Figure, dest: Path, name: str) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    out = dest / f"{name}.png"
    fig.savefig(out, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return out


def _load_v1_audit(v1_dir: Path, surf_v1: HardwareCostSurface) -> pd.DataFrame:
    raw = pd.read_csv(v1_dir / "raw_measurements.csv")
    noul = raw[raw["primitive"] == "noul"]
    grouped = noul.groupby(["tier", "length", "wave_size"])["per_call_sec"]
    rows = []
    for tier, table in surf_v1.tables.items():
        for w in table.waves:
            for length in table.lengths:
                avail = [
                    ww for ww in table.waves if ww <= w and (tier, length, ww) in grouped.groups
                ]
                w_eff = max(avail)
                vals = grouped.get_group((tier, length, w_eff)).tolist()
                med_ms = float(np.median(vals)) * 1e3
                surf_ms = surf_v1.call_cost(tier, "S0", length, w) * 1e3
                rows.append(
                    {
                        "tier": tier,
                        "length": length,
                        "wave": w,
                        "measured_wave": w_eff,
                        "v1_n_repeats": len(vals),
                        "v1_median_ms": med_ms,
                        "v1_max_min_ratio": max(vals) / min(vals),
                        "v1_surface_ms": surf_ms,
                        "v1_rel_proj_adj": (surf_ms - med_ms) / max(med_ms, 1e-12),
                    }
                )
    return pd.DataFrame(rows)


def build_grid_diff(v1_dir: Path, v2_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    surf_v1 = HardwareCostSurface.load(v1_dir)
    df_v1 = _load_v1_audit(v1_dir, surf_v1)
    df_v2 = pd.read_csv(v2_dir / "grid_audit.csv").rename(
        columns={
            "n_repeats": "v2_n_repeats",
            "median_ms": "v2_median_ms",
            "max_min_ratio": "v2_max_min_ratio",
            "iqr_pct": "v2_iqr_pct",
            "surface_ms": "v2_surface_ms",
            "rel_projection_adj": "v2_rel_proj_adj",
        }
    )
    df = df_v1.merge(
        df_v2[
            [
                "tier",
                "length",
                "wave",
                "v2_n_repeats",
                "v2_median_ms",
                "v2_max_min_ratio",
                "v2_iqr_pct",
                "v2_surface_ms",
                "v2_rel_proj_adj",
            ]
        ],
        on=["tier", "length", "wave"],
        how="inner",
    )
    df["surf_diff_ms"] = df["v2_surface_ms"] - df["v1_surface_ms"]
    df["surf_rel_change"] = (df["v2_surface_ms"] - df["v1_surface_ms"]) / df["v1_surface_ms"]
    df["raw_rel_change"] = (df["v2_median_ms"] - df["v1_median_ms"]) / df["v1_median_ms"]

    # Build w=32 -> w=64 reduction comparison table for lengths <= 2560
    comp_rows = []
    for tier in TIERS:
        for length in (96, 160, 320, 640, 1280, 2560):
            r16 = df[(df["tier"] == tier) & (df["length"] == length) & (df["wave"] == 16)].iloc[0]
            r32 = df[(df["tier"] == tier) & (df["length"] == length) & (df["wave"] == 32)].iloc[0]
            r64 = df[(df["tier"] == tier) & (df["length"] == length) & (df["wave"] == 64)].iloc[0]
            comp_rows.append(
                {
                    "tier": tier,
                    "length": length,
                    "v1_raw_32_ms": r32["v1_median_ms"],
                    "v1_raw_64_ms": r64["v1_median_ms"],
                    "v1_surf_16_ms": r16["v1_surface_ms"],
                    "v1_surf_32_ms": r32["v1_surface_ms"],
                    "v1_surf_64_ms": r64["v1_surface_ms"],
                    "v2_raw_32_ms": r32["v2_median_ms"],
                    "v2_raw_64_ms": r64["v2_median_ms"],
                    "v2_surf_16_ms": r16["v2_surface_ms"],
                    "v2_surf_32_ms": r32["v2_surface_ms"],
                    "v2_surf_64_ms": r64["v2_surface_ms"],
                    "v1_raw_32_to_64_red": 1.0 - r64["v1_median_ms"] / r32["v1_median_ms"],
                    "v1_surf_32_to_64_red": 1.0 - r64["v1_surface_ms"] / r32["v1_surface_ms"],
                    "v2_raw_32_to_64_red": 1.0 - r64["v2_median_ms"] / r32["v2_median_ms"],
                    "v2_surf_32_to_64_red": 1.0 - r64["v2_surface_ms"] / r32["v2_surface_ms"],
                    "v1_w32_over_w16": r32["v1_surface_ms"] / r16["v1_surface_ms"],
                    "v2_w32_over_w16": r32["v2_surface_ms"] / r16["v2_surface_ms"],
                }
            )
    return df, pd.DataFrame(comp_rows)


def compute_main4_collect_crosscheck(
    surf_v1: HardwareCostSurface, surf_v2: HardwareCostSurface
) -> dict[str, Any]:
    """Compare v1 vs v2 predictions against Main4 collect-a 39,992 measured GPU batches."""
    collect_dir = Path("runs/main4/collect-a")
    res_path = collect_dir / "resources.json"
    if not res_path.exists():
        return {}
    res = json.loads(res_path.read_text(encoding="utf-8"))
    by_tier_meas = {t: float(v["measured_gpu_s"]) for t, v in res["by_tier"].items()}

    # Compute exact batch-level predictions from the 108 sqlite shard files.
    snap = Snapshot(Path("runs/main4/workload-a-v1/snapshot"))
    v1_tier: dict[str, float] = defaultdict(float)
    v2_tier: dict[str, float] = defaultdict(float)
    actual_tier: dict[str, float] = defaultdict(float)
    batch_abs_rel_v1: list[float] = []
    batch_abs_rel_v2: list[float] = []
    n_batches = 0

    for tier in TIERS:
        tier_dir = collect_dir / tier
        if not tier_dir.exists():
            continue
        for db_path in sorted(tier_dir.glob("*.sqlite")):
            task = db_path.stem
            # Map fingerprint -> (kind, tokens) from snapshot rows for this task/tier.
            tok_map: dict[str, tuple[str, int]] = {}
            for row in snap.rows(task, (tier,)):
                fp = row.get("fingerprint") or row.get("key")
                tok = row.get("prompt_tokens")
                kind = row.get("structure", "S0")
                if fp and tok:
                    tok_map[str(fp)] = (str(kind), int(tok))

            conn = sqlite3.connect(str(db_path))
            for rk_json, ex_json, sec in conn.execute(
                "SELECT request_keys, execution, seconds FROM attempts WHERE seconds IS NOT NULL"
            ):
                if not sec or sec <= 0:
                    continue
                keys = json.loads(rk_json)
                w_eff = min(64, max(1, len(keys)))
                ex = json.loads(ex_json)
                p_v1 = 0.0
                p_v2 = 0.0
                matched = 0
                for k in keys:
                    info = tok_map.get(k)
                    if info is not None:
                        kind, tok = info
                        p_v1 += surf_v1.call_cost(tier, kind, tok, wave_size=w_eff)
                        p_v2 += surf_v2.call_cost(tier, kind, tok, wave_size=w_eff)
                        matched += 1
                if matched < len(keys):
                    # Fallback using average batch token length when key mapping differs
                    mean_tok = max(1, round(float(ex.get("tokens", 0)) / max(1, len(keys))))
                    kind = str(ex.get("first_kind", "S0"))
                    p_v1 = len(keys) * surf_v1.call_cost(tier, kind, mean_tok, wave_size=w_eff)
                    p_v2 = len(keys) * surf_v2.call_cost(tier, kind, mean_tok, wave_size=w_eff)
                v1_tier[tier] += p_v1
                v2_tier[tier] += p_v2
                actual_tier[tier] += float(sec)
                batch_abs_rel_v1.append(abs(p_v1 - float(sec)) / float(sec))
                batch_abs_rel_v2.append(abs(p_v2 - float(sec)) / float(sec))
                n_batches += 1
            conn.close()

    tot_act = sum(actual_tier.values())
    tot_v1 = sum(v1_tier.values())
    tot_v2 = sum(v2_tier.values())
    per_tier = {}
    for t in TIERS:
        act = actual_tier[t]
        per_tier[t] = {
            "measured_gpu_s": round(act, 2),
            "resources_gpu_s": round(by_tier_meas.get(t, act), 2),
            "v1_pred_s": round(v1_tier[t], 2),
            "v2_pred_s": round(v2_tier[t], 2),
            "v1_total_bias": round(v1_tier[t] / act - 1.0, 5) if act else 0.0,
            "v2_total_bias": round(v2_tier[t] / act - 1.0, 5) if act else 0.0,
        }
    return {
        "n_batches": n_batches,
        "measured_total_gpu_s": round(tot_act, 2),
        "v1_pred_total_s": round(tot_v1, 2),
        "v2_pred_total_s": round(tot_v2, 2),
        "v1_total_bias": round(tot_v1 / tot_act - 1.0, 5) if tot_act else 0.0,
        "v2_total_bias": round(tot_v2 / tot_act - 1.0, 5) if tot_act else 0.0,
        "v1_batch_mape": round(float(np.mean(batch_abs_rel_v1)), 5) if batch_abs_rel_v1 else 0.0,
        "v2_batch_mape": round(float(np.mean(batch_abs_rel_v2)), 5) if batch_abs_rel_v2 else 0.0,
        "by_tier": per_tier,
    }


def compute_main4_budget_impact(
    surf_v1: HardwareCostSurface, surf_v2: HardwareCostSurface
) -> pd.DataFrame:
    """Compute how 1x budget (0.8B w=32 full scan) and w=32->64 apparent discount shift on Main4."""
    snap_dir = Path("runs/main4/workload-a-v1/snapshot")
    proto_path = Path("experiments/workloads/protocol.yaml")
    if not snap_dir.exists() or not proto_path.exists():
        return pd.DataFrame()
    import yaml

    proto = yaml.safe_load(proto_path.read_text(encoding="utf-8"))
    tasks = proto["workloads"]["workload_a"]["tasks"]
    snap = Snapshot(snap_dir)

    rows = []
    for meta in tasks:
        tid = meta["id"]
        src = meta["source"]
        bundle = snap.bundle(tid, "test")
        actions = (
            list(bundle.actions.values())
            if isinstance(bundle.actions, dict)
            else list(bundle.actions)
        )
        s0_08 = [a for a in actions if a.kind == "S0" and a.tier == "tdec_0p8b"]
        toks = np.array([a.tokens for a in s0_08], dtype=float)
        v1_w16 = sum(surf_v1.call_cost("tdec_0p8b", "S0", a.tokens, 16) for a in s0_08)
        v1_w32 = sum(surf_v1.call_cost("tdec_0p8b", "S0", a.tokens, 32) for a in s0_08)
        v1_w64 = sum(surf_v1.call_cost("tdec_0p8b", "S0", a.tokens, 64) for a in s0_08)
        v2_w16 = sum(surf_v2.call_cost("tdec_0p8b", "S0", a.tokens, 16) for a in s0_08)
        v2_w32 = sum(surf_v2.call_cost("tdec_0p8b", "S0", a.tokens, 32) for a in s0_08)
        v2_w64 = sum(surf_v2.call_cost("tdec_0p8b", "S0", a.tokens, 64) for a in s0_08)
        rows.append(
            {
                "task": tid,
                "source": src,
                "op": meta["op"],
                "n_candidates": len(s0_08),
                "mean_tokens": float(toks.mean()),
                "median_tokens": float(np.median(toks)),
                "p90_tokens": float(np.percentile(toks, 90)),
                "v1_1x_w32_s": v1_w32,
                "v2_1x_w32_s": v2_w32,
                "budget_1x_rel_change": (v2_w32 - v1_w32) / v1_w32,
                "v1_w64_discount_vs_w32": 1.0 - v1_w64 / v1_w32,
                "v2_w64_discount_vs_w32": 1.0 - v2_w64 / v2_w32,
                "v1_w16_vs_w32_ratio": v1_w16 / v1_w32,
                "v2_w16_vs_w32_ratio": v2_w16 / v2_w32,
            }
        )
    return pd.DataFrame(rows)


def compute_main3_live_check(
    surf_v1: HardwareCostSurface, surf_v2: HardwareCostSurface
) -> dict[str, Any]:
    live_csv = Path("runs/main3/vnext-a4/a4_4_live_gpu.csv")
    if not live_csv.exists():
        return {}
    rows = [
        r
        for r in csv.DictReader(live_csv.open(encoding="utf-8"))
        if r["task_id"] == "movie_negative" and r["limit_label"] == "exhaustive"
    ]
    by_s = {r["strategy"]: r for r in rows}
    if "live_w32_unguarded" not in by_s or "live_w64_unguarded" not in by_s:
        return {}
    t32 = float(by_s["live_w32_unguarded"]["throughput_calls_per_sec"])
    t64 = float(by_s["live_w64_unguarded"]["throughput_calls_per_sec"])
    # movie_negative mean prompt length ~ 280 tokens (verify from snapshot if available)
    snap = Snapshot(Path("runs/main4/workload-a-v1/snapshot"))
    bundle = snap.bundle("movie_negative", "test")
    actions = (
        list(bundle.actions.values()) if isinstance(bundle.actions, dict) else list(bundle.actions)
    )
    toks = [a.tokens for a in actions if a.kind == "S0" and a.tier == "tdec_0p8b"]
    v1_c32 = sum(surf_v1.call_cost("tdec_0p8b", "S0", tok, 32) for tok in toks)
    v1_c64 = sum(surf_v1.call_cost("tdec_0p8b", "S0", tok, 64) for tok in toks)
    v2_c32 = sum(surf_v2.call_cost("tdec_0p8b", "S0", tok, 32) for tok in toks)
    v2_c64 = sum(surf_v2.call_cost("tdec_0p8b", "S0", tok, 64) for tok in toks)
    return {
        "task": "movie_negative",
        "mean_tokens": round(float(np.mean(toks)), 1),
        "live_w32_calls_per_s": t32,
        "live_w64_calls_per_s": t64,
        "live_per_call_reduction_32_to_64": round(1.0 - t32 / t64, 5),
        "live_u_norm_w32": float(by_s["live_w32_unguarded"]["u_norm"]),
        "live_u_norm_w64": float(by_s["live_w64_unguarded"]["u_norm"]),
        "v1_replay_u_norm_w32": float(by_s["live_w32_unguarded"]["replay_u_norm"]),
        "v1_replay_u_norm_w64": float(by_s["live_w64_unguarded"]["replay_u_norm"]),
        "v1_predicted_0p8b_reduction_32_to_64": round(1.0 - v1_c64 / v1_c32, 5),
        "v2_predicted_0p8b_reduction_32_to_64": round(1.0 - v2_c64 / v2_c32, 5),
    }


def plot_fig1_heatmap(df: pd.DataFrame, dest: Path) -> Path:
    plt.rcParams.update(PLOT_STYLE)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.91, bottom=0.09, top=0.89, wspace=0.08, hspace=0.22)
    lengths = sorted(df["length"].unique())
    waves = sorted(df["wave"].unique())
    norm = TwoSlopeNorm(vmin=-65.0, vcenter=0.0, vmax=25.0)
    cmap = plt.get_cmap("RdBu_r")

    im = None
    for ax, tier in zip(axes.flat, TIERS, strict=True):
        sub = df[df["tier"] == tier]
        mat = np.zeros((len(waves), len(lengths)))
        for wi, w in enumerate(waves):
            for li, length in enumerate(lengths):
                val = sub[(sub["wave"] == w) & (sub["length"] == length)]["surf_rel_change"].iloc[0]
                mat[wi, li] = val * 100.0
        im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")
        ax.set_title(f"{TIER_LABELS[tier]}", loc="left", fontsize=13)
        ax.set_xticks(range(len(lengths)))
        ax.set_xticklabels(
            [str(x) if x < 10000 else f"{x // 1024}k" for x in lengths], fontsize=9.5
        )
        ax.set_yticks(range(len(waves)))
        ax.set_yticklabels([f"W={w}" for w in waves], fontsize=10)
        for wi in range(len(waves)):
            for li in range(len(lengths)):
                v = mat[wi, li]
                txt_col = "white" if v < -30 or v > 15 else INK
                ax.text(
                    li,
                    wi,
                    f"{v:+.0f}%" if abs(v) >= 9.5 else f"{v:+.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8.3,
                    fontweight="bold" if abs(v) >= 15 else "normal",
                    color=txt_col,
                )
        # Highlight the W=32 row border
        w32_idx = waves.index(32)
        ax.axhline(w32_idx - 0.5, color=INK, lw=1.3, ls="--", alpha=0.75)
        ax.axhline(w32_idx + 0.5, color=INK, lw=1.3, ls="--", alpha=0.75)

    for ax in axes[1]:
        ax.set_xlabel("输入长度 L (tokens)")
    for ax in axes[:, 0]:
        ax.set_ylabel("波次批量 W")
    cbar_ax = fig.add_axes([0.925, 0.14, 0.018, 0.70])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("单请求价格变化 (v2 − v1) / v1 (%)", fontsize=11)
    fig.suptitle(
        "图 1  A800 硬件成本曲面全网格变更热力图：v2 相对 v1 的单请求卡秒变化率（虚线标出 W=32 行）",
        x=0.06,
        y=0.965,
        ha="left",
        fontsize=14.5,
        fontweight="bold",
    )
    return _save_fig(fig, dest, "fig1-v1-vs-v2-heatmap")


def plot_fig2_batch_scaling(df: pd.DataFrame, dest: Path) -> Path:
    plt.rcParams.update(PLOT_STYLE)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.6), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.09, top=0.81, wspace=0.18, hspace=0.28)
    waves = [1, 4, 8, 16, 32, 64]

    for idx, (ax, tier) in enumerate(zip(axes.flat, TIERS, strict=True)):
        sub = df[(df["tier"] == tier) & (df["length"] == 160)].sort_values("wave")
        ax.plot(
            sub["wave"],
            sub["v1_surface_ms"],
            color=RED,
            ls="--",
            lw=2.2,
            marker="s",
            ms=6.0,
            label="v1 冻结曲面（W=32 被 L=96 尖峰拉高）",
            zorder=3,
        )
        ax.plot(
            sub["wave"],
            sub["v2_surface_ms"],
            color=TEAL,
            ls="-",
            lw=2.5,
            marker="o",
            ms=6.2,
            label="v2 冻结曲面（逐格热身 + 二维单调投影）",
            zorder=4,
        )
        ax.scatter(
            sub["wave"],
            sub["v1_median_ms"],
            facecolors="none",
            edgecolors=GOLD,
            s=65,
            lw=1.7,
            marker="^",
            label="v1 原始实测中位数 (L=160)",
            zorder=5,
        )
        ax.scatter(
            sub["wave"],
            sub["v2_median_ms"],
            color=INK,
            s=22,
            marker=".",
            label="v2 原始实测中位数 (5 次重复)",
            zorder=6,
        )
        # Annotate the W=32 jump in v1 vs v2
        r32 = sub[sub["wave"] == 32].iloc[0]
        v1_32, v2_32 = float(r32["v1_surface_ms"]), float(r32["v2_surface_ms"])
        ax.annotate(
            f"W=32: {v1_32:.2f}→{v2_32:.2f} ms\n({(v2_32 - v1_32) / v1_32 * 100:+.1f}%)",
            xy=(32, v1_32),
            xytext=(13, v1_32 * 1.38 if idx < 2 else v1_32 * 1.28),
            fontsize=9.2,
            fontweight="bold",
            color=RED,
            arrowprops={"arrowstyle": "->", "color": RED, "lw": 1.2},
            bbox={"boxstyle": "round,pad=0.25", "fc": "#fff6f4", "ec": RED, "lw": 0.8},
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(waves)
        ax.set_xticklabels([str(w) for w in waves])
        ax.set_title(f"{TIER_LABELS[tier]}  (L = 160 tokens)", loc="left", fontsize=12.5)
        ax.grid(axis="y", color="#e3e9ef")
        if idx % 2 == 0:
            ax.set_ylabel("单请求耗时 (ms / req)")
        if idx >= 2:
            ax.set_xlabel("波次批量 W（对数刻度）")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.065, 0.935),
        ncol=2,
        fontsize=10,
        frameon=False,
    )
    fig.suptitle(
        "图 2  短文本 (L=160) 批量缩放曲线对比：v2 彻底消除 v1 在 W=32 处的非单调高价峰",
        x=0.07,
        y=0.982,
        ha="left",
        fontsize=14.2,
        fontweight="bold",
    )
    return _save_fig(fig, dest, "fig2-batch-scaling-l160")


def plot_fig3_w32_64_and_ucurve(
    comp: pd.DataFrame, surf_v1: HardwareCostSurface, surf_v2: HardwareCostSurface, dest: Path
) -> Path:
    plt.rcParams.update(PLOT_STYLE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.16, top=0.83, wspace=0.24)

    # Panel A: W=32 -> 64 reduction at L=160 across 4 tiers
    sub160 = comp[comp["length"] == 160].set_index("tier").loc[list(TIERS)]
    x = np.arange(len(TIERS))
    bw = 0.25
    b1 = ax1.bar(
        x - bw,
        sub160["v1_surf_32_to_64_red"] * 100.0,
        width=bw,
        color=RED,
        label="v1 冻结曲面（失真）",
    )
    b2 = ax1.bar(
        x,
        sub160["v1_raw_32_to_64_red"] * 100.0,
        width=bw,
        color=GOLD,
        label="v1 原始实测 (L=160)",
    )
    b3 = ax1.bar(
        x + bw,
        sub160["v2_surf_32_to_64_red"] * 100.0,
        width=bw,
        color=TEAL,
        label="v2 冻结曲面（修正）",
    )
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.0,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.8,
                color=INK,
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels([TIER_SHORT[t] for t in TIERS], fontsize=11)
    ax1.set_ylim(0, 66)
    ax1.set_ylabel("单请求成本降幅 1 − c(64)/c(32) (%)")
    ax1.set_xlabel("决策模型档位（L = 160 tokens）")
    ax1.set_title("A  W=32 → 64 表观降幅回归真实水平", loc="left", fontsize=13)
    ax1.grid(axis="y", color="#e3e9ef")
    ax1.legend(loc="upper right", fontsize=9.5)

    # Panel B: U-shaped unit-token cost rate at W=32 across lengths
    lengths = np.geomspace(96, 28672, 180)
    for tier in TIERS:
        col = TIER_COLORS[tier]
        y_v1 = [surf_v1.call_cost(tier, "S0", round(float(lv)), 32) / (lv / 1e6) for lv in lengths]
        y_v2 = [surf_v2.call_cost(tier, "S0", round(float(lv)), 32) / (lv / 1e6) for lv in lengths]
        ax2.plot(lengths, y_v1, color=col, ls="--", lw=1.7, alpha=0.65)
        ax2.plot(
            lengths,
            y_v2,
            color=col,
            ls="-",
            lw=2.3,
            label=f"{TIER_SHORT[tier]} (v2 实线 / v1 虚线)",
        )
    ax2.set_xscale("log")
    ax2.set_xticks([96, 160, 320, 640, 1280, 2560, 5120, 10240, 28672])
    ax2.set_xticklabels(
        ["96", "160", "320", "640", "1.3k", "2.6k", "5.1k", "10k", "28k"], fontsize=9
    )
    ax2.set_ylim(0, 200)
    ax2.set_xlabel("输入长度 L (tokens，对数刻度)")
    ax2.set_ylabel("等效单位 Token 费率 (卡秒 / Mtok，W=32)")
    ax2.set_title("B  W=32 长度-费率 U 型曲线对比（短序列左壁回落）", loc="left", fontsize=13)
    ax2.grid(axis="y", color="#e3e9ef")
    ax2.legend(loc="upper center", ncol=2, fontsize=9.2)

    fig.suptitle(
        "图 3  W=32→64 真实批量收益还原与 W=32 长度-费率 U 型曲线修正",
        x=0.065,
        y=0.955,
        ha="left",
        fontsize=14.2,
        fontweight="bold",
    )
    return _save_fig(fig, dest, "fig3-w32-64-and-ucurve")


def plot_fig4_stability_and_validation(
    df: pd.DataFrame,
    df_warm: pd.DataFrame,
    cross_check: dict[str, Any],
    dest: Path,
) -> Path:
    plt.rcParams.update(PLOT_STYLE)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.17, top=0.83, wspace=0.25)

    # Panel A: Top replicate instability cells in v1 vs v2 (+ v2 warmup spike evidence)
    top_v1 = (
        df.drop_duplicates(subset=["tier", "length", "measured_wave"])
        .sort_values("v1_max_min_ratio", ascending=False)
        .head(10)
        .iloc[::-1]
    )
    labels = [
        f"{TIER_SHORT[r.tier]} L={int(r.length)} W={int(r.measured_wave)}"
        for r in top_v1.itertuples(index=False)
    ]
    y = np.arange(len(labels))
    h = 0.36
    ax1.barh(
        y + h / 2,
        top_v1["v1_max_min_ratio"],
        height=h,
        color=RED,
        label="v1 重复极值比 max/min (2 次)",
    )
    ax1.barh(
        y - h / 2,
        top_v1["v2_max_min_ratio"],
        height=h,
        color=TEAL,
        label="v2 重复极值比 max/min (热身后 5 次)",
    )
    ax1.axvline(1.0, color=GREY, ls=":", lw=1.1)
    for yi, r in zip(y, top_v1.itertuples(index=False), strict=True):
        ax1.text(
            r.v1_max_min_ratio + 0.12,
            yi + h / 2,
            f"{r.v1_max_min_ratio:.2f}×",
            va="center",
            fontsize=8.8,
            color=RED,
        )
        ax1.text(
            r.v2_max_min_ratio + 0.12,
            yi - h / 2,
            f"{r.v2_max_min_ratio:.2f}×",
            va="center",
            fontsize=8.8,
            color=TEAL,
        )
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.3)
    ax1.set_xlim(0, max(9.6, float(top_v1["v1_max_min_ratio"].max()) * 1.15))
    ax1.set_xlabel("同格重复测量 max / min 倍率（越接近 1.0 越稳定）")
    ax1.set_title("A  v1 最剧烈 10 个毛刺网格点在 v2 中的稳定性", loc="left", fontsize=12.6)
    ax1.grid(axis="x", color="#e3e9ef")
    ax1.legend(loc="lower right", fontsize=9.2)

    # Panel B: Independent held-out validation + acquisition batch cross-checks (MAPE %)
    val = cross_check["offgrid_heldout_validation"]
    m1 = cross_check["main1_1416_batches"]
    m4 = cross_check.get("main4_collect_a", {})
    cats = [
        (
            "网格外全集\n(92 实测波)",
            val["all_offgrid"]["v1_mape"] * 100,
            val["all_offgrid"]["v2_mape"] * 100,
        ),
        (
            "网格外 W=32\n(24 实测波)",
            val["wave_32_only"]["v1_mape"] * 100,
            val["wave_32_only"]["v2_mape"] * 100,
        ),
        (
            "短输入 W=32\n(L≤640, 12 波)",
            val["short_le_640_w32"]["v1_mape"] * 100,
            val["short_le_640_w32"]["v2_mape"] * 100,
        ),
        (
            "Main1 采集\n(1,416 批)",
            m1["v1_mean_abs_rel_error"] * 100,
            m1["v2_mean_abs_rel_error"] * 100,
        ),
    ]
    if m4:
        cats.append(
            ("Main4 采集\n(39,992 批)", m4["v1_batch_mape"] * 100, m4["v2_batch_mape"] * 100)
        )
    cx = np.arange(len(cats))
    bw = 0.34
    v1_vals = [c[1] for c in cats]
    v2_vals = [c[2] for c in cats]
    bars1 = ax2.bar(cx - bw / 2, v1_vals, width=bw, color=RED, label="v1 预测误差 (MAPE %)")
    bars2 = ax2.bar(cx + bw / 2, v2_vals, width=bw, color=TEAL, label="v2 预测误差 (MAPE %)")
    for bars in (bars1, bars2):
        for bar in bars:
            hv = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                hv + 1.0,
                f"{hv:.1f}%",
                ha="center",
                va="bottom",
                fontsize=9.0,
                color=INK,
            )
    ax2.set_xticks(cx)
    ax2.set_xticklabels([c[0] for c in cats], fontsize=9.3)
    ax2.set_ylim(0, max(max(v1_vals), max(v2_vals)) * 1.18)
    ax2.set_ylabel("平均绝对相对误差 MAPE (%) ↓")
    ax2.set_title("B  独立样本外实测对账：v1 vs v2 预测精度", loc="left", fontsize=12.6)
    ax2.grid(axis="y", color="#e3e9ef")
    ax2.legend(loc="upper right", fontsize=9.5)

    if not df_warm.empty:
        cw = df_warm[df_warm["phase"] == "cell_warmup"]
        if not cw.empty:
            first_w = cw[cw["warmup_idx"] == 0].merge(
                df[["tier", "length", "wave", "v2_median_ms"]],
                left_on=["tier", "length", "wave_size"],
                right_on=["tier", "length", "wave"],
                how="inner",
            )
            if not first_w.empty:
                first_w["spike"] = (first_w["per_call_sec"] * 1e3) / first_w["v2_median_ms"]
                worst = first_w.loc[first_w["spike"].idxmax()]
                ax1.text(
                    0.98,
                    0.22,
                    f"v2 剔除的最高热身尖峰:\n{TIER_SHORT[worst['tier']]} L={int(worst['length'])} W={int(worst['wave_size'])}: {worst['spike']:.2f}×",
                    transform=ax1.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=8.8,
                    color=INK,
                    bbox={"boxstyle": "round,pad=0.3", "fc": "#f4f7fa", "ec": "#c9d3dd", "lw": 0.9},
                )

    fig.suptitle(
        "图 4  重复测量稳定性与独立样本外（网格外波次 + 历史真实采集批次）验证对比",
        x=0.065,
        y=0.955,
        ha="left",
        fontsize=14.2,
        fontweight="bold",
    )
    return _save_fig(fig, dest, "fig4-stability-and-validation")


def plot_fig5_main4_impact(df_m4: pd.DataFrame, dest: Path) -> Path:
    plt.rcParams.update(PLOT_STYLE)
    sub = df_m4.sort_values("budget_1x_rel_change").reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 7.6), sharey=True)
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.10, top=0.87, wspace=0.12)

    y = np.arange(len(sub))
    # Panel A: 1x budget change (0.8B w=32 full scan)
    vals_a = sub["budget_1x_rel_change"] * 100.0
    cols_a = [BLUE if v < -15 else (TEAL if v < -5 else GREY) for v in vals_a]
    ax1.barh(y, vals_a, height=0.68, color=cols_a)
    ax1.axvline(0.0, color=INK, lw=1.0)
    for yi, r in zip(y, sub.itertuples(index=False), strict=True):
        v = r.budget_1x_rel_change * 100.0
        offset = -0.8 if v < 0 else 0.8
        ha = "right" if v < 0 else "left"
        ax1.text(v + offset, yi, f"{v:+.1f}%", va="center", ha=ha, fontsize=8.4, color=INK)
    ax1.set_yticks(y)
    ax1.set_yticklabels(
        [f"{r.task}  ({round(r.mean_tokens)} tok)" for r in sub.itertuples(index=False)],
        fontsize=9.2,
    )
    ax1.set_xlim(min(vals_a.min() * 1.22, -62), max(vals_a.max() * 1.3 + 5, 10))
    ax1.set_xlabel("Main4 1× 基准预算变化 (v2 − v1) / v1 (%)")
    ax1.set_title("A  27 题 1× 预算基准 (0.8B, W=32) 的真实修正幅度", loc="left", fontsize=12.5)
    ax1.grid(axis="x", color="#e3e9ef")

    # Panel B: Apparent W=32 -> 64 discount on 0.8B full scan (v1 vs v2)
    h = 0.36
    ax2.barh(
        y + h / 2,
        sub["v1_w64_discount_vs_w32"] * 100.0,
        height=h,
        color=RED,
        label="v1 表观 W=64 折扣（相对 W=32）",
    )
    ax2.barh(
        y - h / 2,
        sub["v2_w64_discount_vs_w32"] * 100.0,
        height=h,
        color=TEAL,
        label="v2 真实 W=64 折扣（相对 W=32）",
    )
    ax2.axvline(0.0, color=INK, lw=1.0)
    ax2.set_xlim(-3, max(float(sub["v1_w64_discount_vs_w32"].max()) * 115, 58))
    ax2.set_xlabel("0.8B 全扫从 W=32 切到 W=64 的单价降幅 (%)")
    ax2.set_title("B  v1 赋予短文本任务的虚假 W=64 折扣在 v2 中消失", loc="left", fontsize=12.5)
    ax2.grid(axis="x", color="#e3e9ef")
    ax2.legend(loc="upper right", fontsize=9.8)

    fig.suptitle(
        "图 5  成本曲面变更对 Main4 Workload A（27 题）预算基准与 W=32→64 选批折扣的影响",
        x=0.14,
        y=0.95,
        ha="left",
        fontsize=14.2,
        fontweight="bold",
    )
    return _save_fig(fig, dest, "fig5-main4-workload-impact")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v1-dir", type=Path, default=V1_DIR)
    parser.add_argument("--v2-dir", type=Path, default=V2_DIR)
    parser.add_argument("--fig-dir", type=Path, default=FIG_DIR)
    parser.add_argument("--plots-only", action="store_true")
    args = parser.parse_args()

    surf_v1 = HardwareCostSurface.load(args.v1_dir)
    surf_v2 = HardwareCostSurface.load(args.v2_dir)

    out_dir = args.v2_dir / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.plots_only:
        df_grid = pd.read_csv(out_dir / "grid_diff.csv")
        df_comp = pd.read_csv(out_dir / "w32_to_w64_comparison.csv")
        m4_path = out_dir / "main4_budget_impact.csv"
        df_m4 = pd.read_csv(m4_path) if m4_path.exists() else pd.DataFrame()
        cross_check = json.loads((out_dir / "cross_checks_full.json").read_text(encoding="utf-8"))
        df_warm = pd.read_csv(args.v2_dir / "warmup_measurements.csv")
        figs = [
            plot_fig1_heatmap(df_grid, args.fig_dir),
            plot_fig2_batch_scaling(df_grid, args.fig_dir),
            plot_fig3_w32_64_and_ucurve(df_comp, surf_v1, surf_v2, args.fig_dir),
            plot_fig4_stability_and_validation(df_grid, df_warm, cross_check, args.fig_dir),
        ]
        if not df_m4.empty:
            figs.append(plot_fig5_main4_impact(df_m4, args.fig_dir))
        print("Re-rendered figures:", [str(p) for p in figs])
        return

    df_grid, df_comp = build_grid_diff(args.v1_dir, args.v2_dir)
    df_grid.to_csv(out_dir / "grid_diff.csv", index=False)
    df_comp.to_csv(out_dir / "w32_to_w64_comparison.csv", index=False)

    df_m4 = compute_main4_budget_impact(surf_v1, surf_v2)
    if not df_m4.empty:
        df_m4.to_csv(out_dir / "main4_budget_impact.csv", index=False)

    cross_check = json.loads((args.v2_dir / "cross_check.json").read_text(encoding="utf-8"))
    cross_check["main4_collect_a"] = compute_main4_collect_crosscheck(surf_v1, surf_v2)
    cross_check["main3_live_movie_negative"] = compute_main3_live_check(surf_v1, surf_v2)
    (out_dir / "cross_checks_full.json").write_text(
        json.dumps(cross_check, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    df_warm = pd.read_csv(args.v2_dir / "warmup_measurements.csv")
    figs = [
        plot_fig1_heatmap(df_grid, args.fig_dir),
        plot_fig2_batch_scaling(df_grid, args.fig_dir),
        plot_fig3_w32_64_and_ucurve(df_comp, surf_v1, surf_v2, args.fig_dir),
        plot_fig4_stability_and_validation(df_grid, df_warm, cross_check, args.fig_dir),
    ]
    if not df_m4.empty:
        figs.append(plot_fig5_main4_impact(df_m4, args.fig_dir))

    # Build concise summary JSON
    v1_nonmono_w = 0
    v2_nonmono_w = 0
    for tier in TIERS:
        t1 = np.asarray(surf_v1.tables[tier].per_call_sec)
        t2 = np.asarray(surf_v2.tables[tier].per_call_sec)
        v1_nonmono_w += int(np.sum(np.diff(t1, axis=0) > 1e-12))
        v2_nonmono_w += int(np.sum(np.diff(t2, axis=0) > 1e-12))

    summary = {
        "v1_version": surf_v1.version,
        "v2_version": surf_v2.version,
        "n_grid_cells": len(df_grid),
        "v1_nonmonotone_W_pairs": v1_nonmono_w,
        "v2_nonmonotone_W_pairs": v2_nonmono_w,
        "v1_max_replicate_ratio": round(float(df_grid["v1_max_min_ratio"].max()), 4),
        "v2_max_replicate_ratio": round(float(df_grid["v2_max_min_ratio"].max()), 4),
        "v1_max_abs_proj_adj": round(float(df_grid["v1_rel_proj_adj"].abs().max()), 5),
        "v2_max_abs_proj_adj": round(float(df_grid["v2_rel_proj_adj"].abs().max()), 5),
        "max_price_drop_cell": df_grid.loc[df_grid["surf_rel_change"].idxmin()][
            ["tier", "length", "wave", "v1_surface_ms", "v2_surface_ms", "surf_rel_change"]
        ].to_dict(),
        "w32_to_w64_l160": df_comp[df_comp["length"] == 160][
            ["tier", "v1_surf_32_to_64_red", "v1_raw_32_to_64_red", "v2_surf_32_to_64_red"]
        ].to_dict(orient="records"),
        "main4_1x_median_change_pct": round(
            float(df_m4["budget_1x_rel_change"].median() * 100.0), 2
        )
        if not df_m4.empty
        else None,
        "main4_1x_min_change_pct": round(float(df_m4["budget_1x_rel_change"].min() * 100.0), 2)
        if not df_m4.empty
        else None,
        "cross_checks": cross_check,
        "figures": [str(p) for p in figs],
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
