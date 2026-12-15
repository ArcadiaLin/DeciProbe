"""Main 1 external human-gold re-aggregation, controlled ablations, and plotting.

Reuses frozen development artifacts in `runs/main1/audited/`, `runs/main2/audited/`,
and `runs/main2/questions2/bucket_choices.csv` without invoking any GPU workload or
touching sealed confirmation sets. Excludes all 9 SemCEB LLM-reference queries from
primary aggregates, separating the 8 complete-label external human-gold tasks from the
2 partial-label auxiliary external tasks (`rotowire_points20`, `enron_nonnews`).
"""

from __future__ import annotations

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import numpy as np
import pandas as pd
import yaml

from eval.metrics import OBJECTIVES
from experiments.main1.run import (
    guard_sealed_paths,
    summarize_captured_utility,
    summarize_group_fallback_frame,
)
from experiments.main2.analyze import admit as admit_main2
from experiments.main2.analyze import stats as stats_main2
from experiments.main2.plot import BLUE, GOLD, GREY, INK, RED, STYLE, TEAL, guide, panels, save
from experiments.main2.run import paths as main2_paths

EXT8_TASKS: tuple[str, ...] = (
    "biodex_reaction",
    "esci_exact",
    "fever_supports",
    "fever_refutes",
    "movie_negative",
    "movie_positive",
    "enron_entity",
    "enron_pipeline",
)
EXT_PARTIAL_TASKS: tuple[str, ...] = ("rotowire_points20", "enron_nonnews")
EXT10_TASKS: tuple[str, ...] = EXT8_TASKS + EXT_PARTIAL_TASKS
DM_TIERS: tuple[str, ...] = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
TIER_LABELS: dict[str, str] = {
    "tdec_0p8b": "0.8B",
    "tdec_2b": "2B",
    "tdec_4b": "4B",
    "tdec_9b": "9B",
    "tdec_27b": "27B",
}
TASK_SHORT_LABELS: dict[str, str] = {
    "biodex_reaction": "BioDEX",
    "esci_exact": "ESCI",
    "fever_supports": "FEVER+",
    "fever_refutes": "FEVER−",
    "movie_negative": "Movie−",
    "movie_positive": "Movie+",
    "enron_entity": "Enron 实体",
    "enron_pipeline": "Enron 管道",
    "rotowire_points20": "RotoWire†",
    "enron_nonnews": "Enron 非新闻†",
}
PLOT_RC: dict[str, Any] = {
    **STYLE,
    "font.family": [
        "DejaVu Sans",
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "WenQuanYi Micro Hei",
    ],
    "axes.unicode_minus": False,
}
DEFAULT_OUT = Path("runs/main1/external-gold")
DEFAULT_FIG_DEST = Path("docs/experiments/main1/external-gold/figures")


def filter_external_tasks(
    frame: pd.DataFrame,
    *,
    task_col: str = "task",
    include_partial: bool = False,
) -> pd.DataFrame:
    """Filter a table strictly to external human-gold tasks (zero SemCEB rows)."""
    allowed = set(EXT10_TASKS if include_partial else EXT8_TASKS)
    sub = frame[frame[task_col].isin(allowed)].copy()
    if any(str(t).startswith("semceb_") for t in sub[task_col].unique()):
        raise AssertionError("SemCEB task leaked into external-gold subset")
    return sub


def summarize_timing_external(timing: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute 4B structure timing backtest on external tasks (all 10 vs complete 8)."""
    t_ext10 = filter_external_tasks(timing, include_partial=True).copy()
    t_ext10["ape_pct"] = (t_ext10["estimate"] - t_ext10["actual"]).abs() / t_ext10["actual"] * 100.0
    t_ext10["complete_labels"] = t_ext10["task"].isin(EXT8_TASKS)

    by_task = (
        t_ext10.groupby(["task", "complete_labels", "kind"], as_index=False)
        .agg(
            batches=("batch", "size"),
            tokens=("tokens", "sum"),
            actual_card_sec=("actual", "sum"),
            estimated_card_sec=("estimate", "sum"),
            batch_mape_pct=("ape_pct", "mean"),
        )
        .sort_values(["complete_labels", "task", "kind"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    by_task["bias_pct"] = (
        (by_task["estimated_card_sec"] - by_task["actual_card_sec"])
        / by_task["actual_card_sec"]
        * 100.0
    )

    rows = []
    for scope, df in (
        ("external_all_197", t_ext10),
        ("external_complete8_160", t_ext10[t_ext10["complete_labels"]]),
    ):
        for kind, g in df.groupby("kind", sort=True):
            act = float(g["actual"].sum())
            est = float(g["estimate"].sum())
            rows.append(
                {
                    "scope": scope,
                    "kind": str(kind),
                    "batches": len(g),
                    "tokens": int(g["tokens"].sum()),
                    "actual_card_sec": act,
                    "estimated_card_sec": est,
                    "batch_mape_pct": float(g["ape_pct"].mean()),
                    "bias_pct": (est - act) / act * 100.0 if act > 0 else float("nan"),
                    "pearson_r": float(g["actual"].corr(g["estimate"])) if len(g) >= 2 else float("nan"),
                }
            )
        act_all = float(df["actual"].sum())
        est_all = float(df["estimate"].sum())
        rows.append(
            {
                "scope": scope,
                "kind": "ALL",
                "batches": len(df),
                "tokens": int(df["tokens"].sum()),
                "actual_card_sec": act_all,
                "estimated_card_sec": est_all,
                "batch_mape_pct": float(df["ape_pct"].mean()),
                "bias_pct": (est_all - act_all) / act_all * 100.0 if act_all > 0 else float("nan"),
                "pearson_r": float(df["actual"].corr(df["estimate"])) if len(df) >= 2 else float("nan"),
            }
        )
    return pd.DataFrame(rows), by_task


def summarize_calibration_delta(dev_tasks: pd.DataFrame, *, include_partial: bool = False) -> pd.DataFrame:
    """Summarize raw vs calibrated ECE and 4 objectives per DM tier (equal-task average)."""
    allowed = EXT_PARTIAL_TASKS if include_partial else EXT8_TASKS
    sub = dev_tasks[dev_tasks["task"].isin(allowed)].copy()
    if any(str(t).startswith("semceb_") for t in sub["task"].unique()):
        raise AssertionError("SemCEB task leaked into calibration summary")
    rows = []
    for tier in DM_TIERS:
        raw = sub[(sub["tier"] == tier) & (sub["mode"] == "raw")]
        cal = sub[(sub["tier"] == tier) & (sub["mode"] == "calibrated")]
        if len(raw) != len(allowed) or len(cal) != len(allowed):
            raise ValueError(f"incomplete calibration rows for {tier}")
        rec: dict[str, Any] = {
            "scope": "external_partial2" if include_partial else "external_complete8",
            "tier": tier,
            "n_tasks": len(allowed),
            "n_total_candidates": int(cal["n_total"].sum()),
            "n_known_candidates": int(cal["n_known"].sum()),
            "card_ms_per_item_equal_task": float(cal["card_ms_per_item"].mean()),
            "total_card_sec": float(cal["total_card_sec"].sum()),
            "auc_mean": float(cal["auc"].mean()),
            "ece_raw": float(raw["ece"].mean()),
            "ece_cal": float(cal["ece"].mean()),
            "ece_delta": float(cal["ece"].mean() - raw["ece"].mean()),
        }
        for obj in ("U_bal", "U_hp", "U_hr", "U_htp"):
            rec[f"{obj}_raw"] = float(raw[obj].mean())
            rec[f"{obj}_cal"] = float(cal[obj].mean())
            rec[f"{obj}_delta"] = float(cal[obj].mean() - raw[obj].mean())
        rows.append(rec)
    return pd.DataFrame(rows)


def compute_external_s2_gate_ablation(
    main2_dir: Path,
    *,
    config_path: Path = Path("experiments/main2/development.yaml"),
) -> pd.DataFrame:
    """Controlled fixed-gate (0.90, 0.95) S2 ablation restricted strictly to external tasks."""
    guard_sealed_paths(main2_dir, config_path)
    cfg2 = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    t0, t1 = cfg2["s2_thresholds"]
    cell_rows = []

    for f in sorted(main2_dir.glob("*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as stream:
            head = json.loads(next(stream))
            task, tier = head["task"], head["tier"]
            if task not in EXT8_TASKS:
                continue
            for raw in stream:
                c = json.loads(raw)
                kind = c["cell"]
                y = np.array(
                    [head["labels"][x] if head["labels"][x] is not None else -1 for x in c["ids"]],
                    dtype=int,
                )
                n = len(y)
                cost = np.array([s[1] for s in c["specs"][:n]], dtype=float)
                full = float(cost.sum())
                base = admit_main2(c["base"], OBJECTIVES["U_bal"])
                for mode, _size, _seed, _wave, _edge in main2_paths(cfg2, kind):
                    a = json.loads(next(stream))
                    if not (kind == "S2" and c["k"] and mode == "forced"):
                        continue
                    specs = c["specs"]
                    groups = [j for w in a["waves"] for j in w["calls"] if j >= n]
                    members = [specs[j][2] for j in groups]
                    idx = np.concatenate(members)
                    gid = np.repeat(np.arange(len(members)), list(map(len, members)))
                    tail = np.ones(n, dtype=bool)
                    tail[idx] = False
                    s_cost = float(sum(specs[j][1] for j in groups))
                    obs = a["group_obs"]
                    top = np.array([np.argmax(p) for p in obs])
                    none = np.array([p[0] for p in obs], dtype=float)
                    best = np.array([max(p) for p in obs], dtype=float)
                    single = (top > 0) & (top <= np.array(list(map(len, members))))
                    chosen = np.array(
                        [xs[j - 1] if valid else 0 for xs, j, valid in zip(members, top, single, strict=True)]
                    )
                    for gate_mode, x0, x1 in (
                        ("direct_same_gate", float(t0), float(t1)),
                        ("verify_same_gate", float(t0), float(t1)),
                        ("conservative_same_gate", float(t0), 1.0),
                    ):
                        direct = np.zeros(n, dtype=bool)
                        follow = tail.copy()
                        one = np.zeros(len(groups), dtype=bool)
                        closed = (top == 0) & (none > x0)
                        if gate_mode == "verify_same_gate":
                            one = single & (none + best >= x1)
                            follow[chosen[one]] = True
                        elif gate_mode == "direct_same_gate":
                            one = single & (none + best >= x1)
                            direct[chosen[one]] = True
                        follow[idx[(~(closed | one))[gid]]] = True
                        pred = (follow & base) | direct
                        total = s_cost + float(cost[follow].sum())
                        if gate_mode == "verify_same_gate":
                            assert np.isclose(total, a["cost"], rtol=1e-10)
                        yk = y[y >= 0]
                        pk = pred[y >= 0]
                        bk = base[y >= 0]
                        st = stats_main2(yk, pk, OBJECTIVES["U_bal"])
                        bst = stats_main2(yk, bk, OBJECTIVES["U_bal"])
                        cell_rows.append(
                            {
                                "task": task,
                                "bucket": c["bucket"],
                                "tier": tier,
                                "k": int(c["k"]),
                                "gate": gate_mode,
                                "cr": total / full,
                                "struct_fee_ratio": s_cost / full,
                                "noul_fallback_ratio": float(cost[follow].sum() / full),
                                "single_witness_rate": float(one.mean()),
                                "full_expand_rate": float((~(closed | one)).mean()),
                                "du": float(np.dot(pk.astype(int) - bk, 3 * yk - 1) / len(yk)),
                                "tp": int(st["tp"]),
                                "fp": int(st["fp"]),
                                "fn": int(st["fn"]),
                                "base_tp": int(bst["tp"]),
                                "base_fp": int(bst["fp"]),
                                "base_fn": int(bst["fn"]),
                                "extra_fp_vs_s0": int(st["fp"] - bst["fp"]),
                                "extra_fn_vs_s0": int(st["fn"] - bst["fn"]),
                            }
                        )

    cells_df = pd.DataFrame(cell_rows)
    assert len(cells_df) == 64 * 3, f"expected 192 external S2 gate rows, got {len(cells_df)}"

    summaries = []
    # Scope 1: by tier (all 64 external cells, 16 per tier)
    by_tier = (
        cells_df.groupby(["tier", "gate"], as_index=False)
        .agg(
            cells=("cr", "size"),
            mean_cr=("cr", "mean"),
            struct_fee_ratio=("struct_fee_ratio", "mean"),
            noul_fallback_ratio=("noul_fallback_ratio", "mean"),
            single_witness_rate=("single_witness_rate", "mean"),
            full_expand_rate=("full_expand_rate", "mean"),
            total_tp=("tp", "sum"),
            total_fp=("fp", "sum"),
            total_fn=("fn", "sum"),
            extra_fp_vs_s0=("extra_fp_vs_s0", "sum"),
            extra_fn_vs_s0=("extra_fn_vs_s0", "sum"),
            mean_du=("du", "mean"),
        )
    )
    by_tier.insert(0, "scope", "external_64_by_tier")
    by_tier.insert(1, "group_key", by_tier.pop("tier"))
    summaries.append(by_tier)

    # Scope 2: by task (pooled across 4 tiers and k in {4, 8})
    by_task = (
        cells_df.groupby(["task", "gate"], as_index=False)
        .agg(
            cells=("cr", "size"),
            mean_cr=("cr", "mean"),
            struct_fee_ratio=("struct_fee_ratio", "mean"),
            noul_fallback_ratio=("noul_fallback_ratio", "mean"),
            single_witness_rate=("single_witness_rate", "mean"),
            full_expand_rate=("full_expand_rate", "mean"),
            total_tp=("tp", "sum"),
            total_fp=("fp", "sum"),
            total_fn=("fn", "sum"),
            extra_fp_vs_s0=("extra_fp_vs_s0", "sum"),
            extra_fn_vs_s0=("extra_fn_vs_s0", "sum"),
            mean_du=("du", "mean"),
        )
    )
    by_task.insert(0, "scope", "external_64_by_task")
    by_task.insert(1, "group_key", by_task.pop("task"))
    summaries.append(by_task)

    # Scope 3: all 64 external cells pooled
    overall = (
        cells_df.groupby(["gate"], as_index=False)
        .agg(
            cells=("cr", "size"),
            mean_cr=("cr", "mean"),
            struct_fee_ratio=("struct_fee_ratio", "mean"),
            noul_fallback_ratio=("noul_fallback_ratio", "mean"),
            single_witness_rate=("single_witness_rate", "mean"),
            full_expand_rate=("full_expand_rate", "mean"),
            total_tp=("tp", "sum"),
            total_fp=("fp", "sum"),
            total_fn=("fn", "sum"),
            extra_fp_vs_s0=("extra_fp_vs_s0", "sum"),
            extra_fn_vs_s0=("extra_fn_vs_s0", "sum"),
            mean_du=("du", "mean"),
        )
    )
    overall.insert(0, "scope", "external_64_all")
    overall.insert(1, "group_key", "ALL")
    summaries.append(overall)

    return pd.concat(summaries, ignore_index=True)


def summarize_external_fallback_with_winners(
    th: pd.DataFrame,
    outcomes: pd.DataFrame,
    bucket_choices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recompute §1.4 group fallback strictly on external 16 cells/tier, separating pass vs win."""
    th_ext = filter_external_tasks(th, include_partial=False)
    tier_df = summarize_group_fallback_frame(th_ext)

    forced_ext = filter_external_tasks(
        outcomes[(outcomes["mode"] == "forced") & (outcomes["goal"] == "U_bal") & (outcomes["k"] > 0)],
        include_partial=False,
    )
    bc_ext = filter_external_tasks(bucket_choices, include_partial=False)

    pass_map = (
        forced_ext.groupby(["kind", "tier"])["passed"].sum().astype(int).to_dict()
    )
    win_map = {}
    for kind in ("S1", "S2"):
        for tier in DM_TIERS:
            win_map[(kind, tier)] = int(
                ((bc_ext["tier"] == tier) & (bc_ext["choice"] == kind)).sum()
            )
    s0_win_map = {
        tier: int(((bc_ext["tier"] == tier) & (bc_ext["choice"] == "S0")).sum()) for tier in DM_TIERS
    }
    tier_df["passed_cells"] = [pass_map[(r.kind, r.tier)] for r in tier_df.itertuples()]
    tier_df["lowest_cost_wins"] = [win_map[(r.kind, r.tier)] for r in tier_df.itertuples()]
    tier_df["tier_s0_wins"] = [s0_win_map[r.tier] for r in tier_df.itertuples()]

    # Per-bucket breakdown (8 external buckets x 2 structures)
    th_p = th_ext[th_ext["primary"]].copy()
    th_p["struct_fee_ratio"] = 1.0 - th_p["break_even"]
    th_p["nonempty"] = th_p["groups"] - th_p["empty"]
    th_p["empty_open_rate"] = np.where(th_p["empty"] > 0, th_p["empty_open"] / th_p["empty"], np.nan)
    th_p["nonempty_close_rate"] = np.where(
        th_p["nonempty"] > 0, th_p["nonempty_closed"] / th_p["nonempty"], np.nan
    )
    th_p["single_witness_rate"] = np.where(th_p["groups"] > 0, th_p["one"] / th_p["groups"], np.nan)
    th_p["full_expand_rate"] = np.clip(th_p["opened"] - th_p["single_witness_rate"], 0.0, 1.0)

    th_cols = [
        "task",
        "bucket",
        "tier",
        "kind",
        "k",
        "cr",
        "struct_fee_ratio",
        "residual_cost",
        "empty_open_rate",
        "nonempty_close_rate",
        "single_witness_rate",
        "full_expand_rate",
        "du",
    ]
    merged_b = th_p[th_cols].merge(
        forced_ext[["task", "bucket", "tier", "kind", "k", "n", "prevalence", "base_tp", "base_fn", "tp", "fp", "fn", "passed"]],
        on=["task", "bucket", "tier", "kind", "k"],
        validate="one_to_one",
    )
    merged_b["pos_count"] = merged_b["base_tp"] + merged_b["base_fn"]
    merged_b["base_recall"] = np.where(
        merged_b["pos_count"] > 0, merged_b["base_tp"] / merged_b["pos_count"], np.nan
    )
    merged_b["recall"] = np.where(
        merged_b["pos_count"] > 0, merged_b["tp"] / merged_b["pos_count"], np.nan
    )

    by_bucket = (
        merged_b.groupby(["task", "bucket", "kind"], as_index=False)
        .agg(
            cells=("cr", "size"),
            n_items=("n", "first"),
            pos_count=("pos_count", "first"),
            prevalence=("prevalence", "first"),
            mean_cr=("cr", "mean"),
            struct_fee_ratio=("struct_fee_ratio", "mean"),
            noul_fallback_ratio=("residual_cost", "mean"),
            empty_open_rate=("empty_open_rate", "mean"),
            nonempty_close_rate=("nonempty_close_rate", "mean"),
            single_witness_rate=("single_witness_rate", "mean"),
            full_expand_rate=("full_expand_rate", "mean"),
            mean_du=("du", "mean"),
            mean_base_tp=("base_tp", "mean"),
            mean_tp=("tp", "mean"),
            mean_base_recall=("base_recall", "mean"),
            mean_recall=("recall", "mean"),
            passed_cells=("passed", "sum"),
        )
    )
    win_b = []
    for r in by_bucket.itertuples():
        sub_bc = bc_ext[(bc_ext["task"] == r.task) & (bc_ext["bucket"] == r.bucket)]
        win_b.append(int((sub_bc["choice"] == r.kind).sum()))
    by_bucket["lowest_cost_wins"] = win_b
    return tier_df, by_bucket


def build_delta_comparison(
    orig_main1: Path,
    timing_ext: pd.DataFrame,
    esc_grid_ext8: pd.DataFrame,
    fb_ext_tiers: pd.DataFrame,
    s2_ext_ablation: pd.DataFrame,
) -> pd.DataFrame:
    """Build explicit comparison of original mixed-task vs external-gold metrics."""
    orig_manifest = json.loads((orig_main1 / "manifest.json").read_text(encoding="utf-8"))
    orig_fb = pd.read_csv(orig_main1 / "structure_fallback_tiers.csv")
    orig_curves = pd.read_csv(orig_main1 / "escalation_curves.csv")
    orig_pol = pd.read_csv(orig_main1 / "escalation_cal_policy.csv")

    t197 = timing_ext[(timing_ext["scope"] == "external_all_197") & (timing_ext["kind"] == "ALL")].iloc[0]
    t160 = timing_ext[(timing_ext["scope"] == "external_complete8_160") & (timing_ext["kind"] == "ALL")].iloc[0]
    s1_orig_cr = float(orig_fb[orig_fb["kind"] == "S1"]["mean_cr"].mean())
    s2_orig_cr = float(orig_fb[orig_fb["kind"] == "S2"]["mean_cr"].mean())
    s1_ext_cr = float(fb_ext_tiers[fb_ext_tiers["kind"] == "S1"]["mean_cr"].mean())
    s2_ext_cr = float(fb_ext_tiers[fb_ext_tiers["kind"] == "S2"]["mean_cr"].mean())
    s1_ext_pass = int(fb_ext_tiers[fb_ext_tiers["kind"] == "S1"]["passed_cells"].sum())
    s2_ext_pass = int(fb_ext_tiers[fb_ext_tiers["kind"] == "S2"]["passed_cells"].sum())
    s1_ext_win = int(fb_ext_tiers[fb_ext_tiers["kind"] == "S1"]["lowest_cost_wins"].sum())
    s2_ext_win = int(fb_ext_tiers[fb_ext_tiers["kind"] == "S2"]["lowest_cost_wins"].sum())

    orig_grid_n = len(orig_curves)
    orig_grid_below = int(
        ((orig_curves["alpha_items"] > orig_curves["cost_break_even_alpha"]) & (~orig_curves["cost_exceeds_high"])).sum()
    )
    ext_grid_n = int(esc_grid_ext8["total_grid_points"].iloc[0])
    ext_grid_below = int(esc_grid_ext8["items_gt_be_but_cost_below"].iloc[0])

    orig_pol_exceed = int(orig_pol["cost_exceeds_high"].sum())
    ext_pol_exceed = int(esc_grid_ext8["cal_policy_exceeds_count"].iloc[0])

    bio_dir = s2_ext_ablation[
        (s2_ext_ablation["scope"] == "external_64_by_task")
        & (s2_ext_ablation["group_key"] == "biodex_reaction")
        & (s2_ext_ablation["gate"] == "direct_same_gate")
    ].iloc[0]
    bio_ver = s2_ext_ablation[
        (s2_ext_ablation["scope"] == "external_64_by_task")
        & (s2_ext_ablation["group_key"] == "biodex_reaction")
        & (s2_ext_ablation["gate"] == "verify_same_gate")
    ].iloc[0]

    rows = [
        {
            "section": "1.1",
            "metric": "4B 结构批次回测总账偏差 (含 S4 / 仅完整八题 S1+S2)",
            "original_mixed": f"243 批: {orig_manifest['summary']['timing_bias_pct']:+.2f}% (r={orig_manifest['summary']['timing_pearson_r']:.3f})",
            "external_gold": f"197 批(含RotoWire S4): {t197['bias_pct']:+.2f}% (r={t197['pearson_r']:.3f}); 160 批(完整八题): {t160['bias_pct']:+.2f}% (r={t160['pearson_r']:.3f})",
            "conclusion_change": "结论延续，偏差略扩至 -2.4%/-3.0%（BioDEX 长输入负偏 -3.1%~-5.4% 权重提高；短输入任务 ESCI/FEVER/Movie/RotoWire 仍呈 +7.5%~+17.6% 正偏）",
        },
        {
            "section": "1.2",
            "metric": "开发集逐项 noul 档位阶梯（剔除跨题迁移 SemCEB）",
            "original_mixed": "19 题含 7 道 SemCEB 跨题迁移（仅 9B 均值翻正 +0.019）",
            "external_gold": "完整 8 题四档 U_bal 依次为 0.1844 / 0.2025 / 0.2249 / 0.2327；其中 3/8 题（BioDEX、ESCI、FEVER+）9B 略逊于 4B",
            "conclusion_change": "跨题迁移失校准问题从主报告剥离；外部八题上高档退化（3/8 题）成为 4B→9B 核心边界",
        },
        {
            "section": "1.3",
            "metric": "异质长度回退网格（α_items 超线但 α_C 仍省钱）",
            "original_mixed": f"{orig_grid_below} / {orig_grid_n} 网格点（19 题混合）",
            "external_gold": f"{ext_grid_below} / {ext_grid_n} 网格点（完整 8 题）；cal 静态阈值超线 {ext_pol_exceed} / 48（原混合含 SemCEB 为 {orig_pol_exceed} / {len(orig_pol)}）",
            "conclusion_change": "异质长度按 α_C 限流及 4B→9B 净效用 −3 结论完全保持；同分布 cal 静态阈值 0/48 超支，但跨分布迁移风险在外部集尚缺实证（保留 SemCEB 警示）",
        },
        {
            "section": "1.4",
            "metric": "S1 / S2 分组回退平均总成本比与通过/胜出格数",
            "original_mixed": f"每档 40 格 (35 有空组/36 有非空组): S1 均 cr={s1_orig_cr:.2f} (63/160 过线, 58 胜), S2 均 cr={s2_orig_cr:.2f} (50/160 过线, 10 胜)",
            "external_gold": f"每档 16 格 (11 有空组/16 有非空组): S1 均 cr={s1_ext_cr:.2f} ({s1_ext_pass}/64 过线, {s1_ext_win} 胜), S2 均 cr={s2_ext_cr:.2f} ({s2_ext_pass}/64 过线, {s2_ext_win} 胜)",
            "conclusion_change": "显著变化：外部已采桶中 10/16 为高密度负对照，导致平均 cr 显著抬升且 S2 胜出从 10 次骤降至 2 次（仅 Enron 9B k=4 省 1.7%/2.8%）；S1 过线数随档位上升反降（5→2）",
        },
        {
            "section": "1.4",
            "metric": "固定门控 (0.90, 0.95) 下 S2 见证核验消融",
            "original_mixed": "以 SemCEB Q068 4B 为例：多付 +0.050× 令 FP 从 154 降至 4",
            "external_gold": f"以 BioDEX b0 8 格为例：多付 {bio_ver['mean_cr'] - bio_dir['mean_cr']:+.3f}× 令 FP 从 {int(bio_dir['total_fp'])} 降至 {int(bio_ver['total_fp'])}（消除 {int(bio_dir['total_fp'] - bio_ver['total_fp'])} 个误报，ΔU 从 {bio_dir['mean_du']:+.4f} 恢复至 {bio_ver['mean_du']:+.4f}）",
            "conclusion_change": "核心设计要求（S2 正例必须经同档 S0 核验）在外部金标上以更低增量成本（+0.008×）获得更强验证",
        },
    ]
    return pd.DataFrame(rows)


def run_external_gold(
    out_dir: Path = DEFAULT_OUT,
    *,
    main1_audited: Path = Path("runs/main1/audited"),
    main2_audited: Path = Path("runs/main2/audited"),
    main2_questions: Path = Path("runs/main2/questions2"),
) -> dict[str, pd.DataFrame]:
    """Generate all Main 1 external-gold CSV artifacts and manifest."""
    guard_sealed_paths(out_dir, main1_audited, main2_audited, main2_questions)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen audited sources
    rates_df = pd.read_csv(main1_audited / "accounting_rates.csv")
    timing_raw = pd.read_csv(main2_audited / "timing.csv")
    gold_ladder = pd.read_csv(main1_audited / "noul_gold_ladder.csv")
    gold_contrasts = pd.read_csv(main1_audited / "noul_gold_contrasts.csv")
    dev_tasks = pd.read_csv(main1_audited / "noul_dev_tasks.csv")
    esc_pairs = pd.read_csv(main1_audited / "escalation_pairs.csv")
    esc_curves = pd.read_csv(main1_audited / "escalation_curves.csv")
    esc_policy = pd.read_csv(main1_audited / "escalation_cal_policy.csv")
    th = pd.read_csv(main2_audited / "thresholds.csv")
    outcomes = pd.read_csv(main2_audited / "outcomes.csv")
    bucket_choices = pd.read_csv(main2_questions / "bucket_choices.csv")

    # 1.1 Timing backtest & calibration delta
    timing_ext_struct, timing_ext_task = summarize_timing_external(timing_raw)
    cal_ext8 = summarize_calibration_delta(dev_tasks, include_partial=False)
    cal_ext_partial = summarize_calibration_delta(dev_tasks, include_partial=True)

    # 1.2 Gold-6 & External-8 + Partial-2 pointwise noul
    noul_ext8_per_task = filter_external_tasks(dev_tasks, include_partial=False).sort_values(
        ["task", "mode", "tier"]
    ).reset_index(drop=True)
    noul_ext_partial_per_task = dev_tasks[dev_tasks["task"].isin(EXT_PARTIAL_TASKS)].sort_values(
        ["task", "mode", "tier"]
    ).reset_index(drop=True)

    # Identify high-tier degradation tasks (9B < 4B under calibrated U_bal)
    c8 = noul_ext8_per_task[noul_ext8_per_task["mode"] == "calibrated"]
    piv_u = c8.pivot(index="task", columns="tier", values="U_bal")[list(DM_TIERS)]
    degraded_9b_vs_4b = sorted(piv_u.index[piv_u["tdec_9b"] < piv_u["tdec_4b"] - 1e-12].tolist())

    # 1.3 Cross-tier escalation strictly on EXT8
    esc_pairs_ext8 = filter_external_tasks(esc_pairs, include_partial=False)
    esc_curves_ext8 = filter_external_tasks(esc_curves, include_partial=False)
    esc_captured_ext8 = summarize_captured_utility(esc_curves_ext8)
    esc_policy_ext8 = filter_external_tasks(esc_policy, include_partial=False)
    esc_policy_summary = (
        esc_policy_ext8.groupby("pair", as_index=False)
        .agg(
            n_tasks=("task", "size"),
            mean_alpha_items=("alpha_items", "mean"),
            mean_alpha_cost=("alpha_cost", "mean"),
            mean_cost_ratio_vs_high=("cost_ratio_vs_high", "mean"),
            mean_du_vs_low=("du_vs_low", "mean"),
            mean_du_vs_high=("du_vs_high", "mean"),
            util_beats_high_count=("du_vs_high", lambda s: int((s > 1e-12).sum())),
            cost_exceeds_high_count=("cost_exceeds_high", lambda s: int(s.sum())),
        )
    )

    # Recompute grid check on EXT8 (item fraction vs cost fraction break-even)
    items_gt_be = int(
        ((esc_curves_ext8["alpha_items"] > esc_curves_ext8["cost_break_even_alpha"]) & (~esc_curves_ext8["cost_exceeds_high"])).sum()
    )
    esc_grid_ext8 = pd.DataFrame(
        [
            {
                "scope": "external_complete8",
                "n_tasks": 8,
                "n_pairs": 6,
                "n_fractions": int(esc_curves_ext8["requested_alpha"].nunique()),
                "total_grid_points": len(esc_curves_ext8),
                "items_gt_be_but_cost_below": items_gt_be,
                "cal_policy_total_runs": len(esc_policy_ext8),
                "cal_policy_util_beats_high_count": int((esc_policy_ext8["du_vs_high"] > 1e-12).sum()),
                "cal_policy_exceeds_count": int(esc_policy_ext8["cost_exceeds_high"].sum()),
            }
        ]
    )

    # 1.4 Structure fallback strictly on external 16 cells/tier + controlled S2 ablation
    fb_ext_tiers, fb_ext_by_bucket = summarize_external_fallback_with_winners(
        th, outcomes, bucket_choices
    )
    s2_ext_ablation = compute_external_s2_gate_ablation(main2_audited)

    # Delta comparison vs original mixed Main 1
    delta_df = build_delta_comparison(
        main1_audited, timing_ext_struct, esc_grid_ext8, fb_ext_tiers, s2_ext_ablation
    )

    outputs: dict[str, pd.DataFrame] = {
        "accounting_rates.csv": rates_df,
        "timing_external_by_structure.csv": timing_ext_struct,
        "timing_external_by_task.csv": timing_ext_task,
        "calibration_ext8_summary.csv": cal_ext8,
        "calibration_ext_partial_summary.csv": cal_ext_partial,
        "noul_gold6_ladder.csv": gold_ladder,
        "noul_gold6_contrasts.csv": gold_contrasts,
        "noul_ext8_per_task.csv": noul_ext8_per_task,
        "noul_ext_partial_per_task.csv": noul_ext_partial_per_task,
        "escalation_ext8_pairs.csv": esc_pairs_ext8,
        "escalation_ext8_curves.csv": esc_curves_ext8,
        "escalation_ext8_captured.csv": esc_captured_ext8,
        "escalation_ext8_cal_policy.csv": esc_policy_ext8,
        "escalation_ext8_cal_policy_summary.csv": esc_policy_summary,
        "escalation_ext8_grid_check.csv": esc_grid_ext8,
        "fallback_ext_tiers.csv": fb_ext_tiers,
        "fallback_ext_by_bucket.csv": fb_ext_by_bucket,
        "s2_gate_ablation_ext.csv": s2_ext_ablation,
        "delta_vs_original_main1.csv": delta_df,
    }
    for name, frame in outputs.items():
        frame.to_csv(out_dir / name, index=False)

    tracked_inputs = [
        main1_audited / "manifest.json",
        main2_audited / "manifest.json",
        main2_audited / "timing.csv",
        main2_audited / "thresholds.csv",
        main2_audited / "outcomes.csv",
        main2_questions / "manifest.json",
        main2_questions / "bucket_choices.csv",
        Path(__file__),
    ]
    manifest_payload = {
        "experiment": "main1_external_gold",
        "analysis_type": "post_hoc_dev_subset_reanalysis",
        "excluded_families": ["semceb (9 LLM-reference queries)"],
        "external_complete_tasks": list(EXT8_TASKS),
        "external_partial_tasks": list(EXT_PARTIAL_TASKS),
        "bootstrap_seed": 20261213,
        "inputs": {
            "main1_audited": str(main1_audited),
            "main2_audited": str(main2_audited),
            "main2_questions": str(main2_questions),
        },
        "summary": {
            "ext8_total_candidates": int(cal_ext8["n_total_candidates"].iloc[0]),
            "ext8_known_candidates": int(cal_ext8["n_known_candidates"].iloc[0]),
            "ext8_u_bal_calibrated_by_tier": {
                r.tier: round(float(r.U_bal_cal), 6) for r in cal_ext8.itertuples()
            },
            "ext8_degraded_9b_vs_4b_tasks": degraded_9b_vs_4b,
            "timing_external_all_batches": int(
                timing_ext_struct[(timing_ext_struct["scope"] == "external_all_197") & (timing_ext_struct["kind"] == "ALL")]["batches"].iloc[0]
            ),
            "timing_external_complete8_batches": int(
                timing_ext_struct[(timing_ext_struct["scope"] == "external_complete8_160") & (timing_ext_struct["kind"] == "ALL")]["batches"].iloc[0]
            ),
            "fallback_cells_per_tier": 16,
            "fallback_valid_empty_cells_per_tier": 11,
            "fallback_valid_nonempty_cells_per_tier": 16,
            "fallback_s1_passed_total": int(fb_ext_tiers[fb_ext_tiers["kind"] == "S1"]["passed_cells"].sum()),
            "fallback_s2_passed_total": int(fb_ext_tiers[fb_ext_tiers["kind"] == "S2"]["passed_cells"].sum()),
            "fallback_lowest_cost_wins": {
                "S0": int(fb_ext_tiers[fb_ext_tiers["kind"] == "S1"]["tier_s0_wins"].sum()),
                "S1": int(fb_ext_tiers[fb_ext_tiers["kind"] == "S1"]["lowest_cost_wins"].sum()),
                "S2": int(fb_ext_tiers[fb_ext_tiers["kind"] == "S2"]["lowest_cost_wins"].sum()),
            },
        },
        "digests": {
            str(p): sha256(p.read_bytes()).hexdigest()
            for p in sorted([*tracked_inputs, *(out_dir / k for k in outputs)])
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return outputs


# ---------------------------------------------------------------------------
# Plotting (4 independent external-gold editorial figures)
# ---------------------------------------------------------------------------


def plot_accounting_ext(out_dir: Path, main2_audited: Path, dest: Path) -> None:
    timing = filter_external_tasks(pd.read_csv(main2_audited / "timing.csv"), include_partial=True)
    by_kind = pd.read_csv(out_dir / "timing_external_by_structure.csv")
    by_kind_197 = by_kind[by_kind["scope"] == "external_all_197"].set_index("kind")
    by_kind_160 = by_kind[by_kind["scope"] == "external_complete8_160"].set_index("kind")
    cal8 = pd.read_csv(out_dir / "calibration_ext8_summary.csv").set_index("tier")

    fig, a, b = panels(
        "A   外部任务 4B 结构批次回测（197 批，含 RotoWire S4）",
        "B   完整八道外部任务：校准前后的四目标平均效用",
    )

    lim = max(float(timing["actual"].max()), float(timing["estimate"].max())) * 1.08
    a.plot([0, lim], [0, lim], ls="--", lw=1.3, color=GREY, zorder=1)
    for kind, col, mk, label in (
        ("S1", TEAL, "s", f"S1 分组 noul ({int(by_kind_197.loc['S1', 'batches'])} 批, {by_kind_197.loc['S1', 'bias_pct']:+.1f}%)"),
        ("S2", GOLD, "^", f"S2 分组 choice ({int(by_kind_197.loc['S2', 'batches'])} 批, {by_kind_197.loc['S2', 'bias_pct']:+.1f}%)"),
        ("S4", RED, "D", f"S4 RotoWire† ({int(by_kind_197.loc['S4', 'batches'])} 批, {by_kind_197.loc['S4', 'bias_pct']:+.1f}%)"),
    ):
        sub = timing[timing["kind"] == kind]
        a.scatter(sub["estimate"], sub["actual"], s=30, alpha=0.84, color=col, marker=mk, label=label, zorder=3)
    all197 = by_kind_197.loc["ALL"]
    all160 = by_kind_160.loc["ALL"]
    a.text(
        0.04 * lim,
        0.90 * lim,
        (
            f"全部外部 197 批: r = {all197['pearson_r']:.3f}, 偏差 {all197['bias_pct']:+.1f}%\n"
            f"仅完整八题 160 批 (S1/S2): 偏差 {all160['bias_pct']:+.1f}%\n"
            f"短请求任务 (ESCI/FEVER/Movie/RotoWire) 均正偏"
        ),
        fontsize=9.1,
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
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.7, columnspacing=0.9)

    obj_cols = ["U_bal", "U_hp", "U_hr", "U_htp"]
    scales = [1.0, 1.0, 1.0, 1.0 / 3.0]
    x = np.arange(len(obj_cols))
    series = [
        ("tdec_2b", "raw", "#9db4cb", "2B 原始分数"),
        ("tdec_2b", "cal", BLUE, "2B 校准概率"),
        ("tdec_9b", "raw", "#b7d8d5", "9B 原始分数"),
        ("tdec_9b", "cal", TEAL, "9B 校准概率"),
    ]
    w = 0.19
    for i, (tier, suffix, col, lbl) in enumerate(series):
        vals = [float(cal8.loc[tier, f"{c}_{suffix}"]) * s for c, s in zip(obj_cols, scales, strict=True)]
        bars = b.bar(x + (i - 1.5) * (w + 0.01), vals, w, color=col, label=lbl)
        b.bar_label(bars, fmt="%.2f", padding=2, fontsize=7.8)
    guide(b, 0.0)
    b.set_xticks(x, ["均衡\n(1, 1, 1)", "重精度\n(1, 5, 1)", "重召回\n(1, 1, 5)", "重真阳性\n(3, 1, 1) ÷ 3"])
    b.set(ylim=(-0.02, 0.34), ylabel="完整八道外部任务等权均值（61,835 项）")
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9.0, columnspacing=1.0)
    save(fig, dest, "accounting")


def plot_noul_ext(out_dir: Path, dest: Path) -> None:
    gold = pd.read_csv(out_dir / "noul_gold6_ladder.csv")
    ext8 = pd.read_csv(out_dir / "noul_ext8_per_task.csv")

    fig, a, b = panels(
        "A   天然金标六任务：DM 与 Qwen4 逐项前沿（保留原切片）",
        "B   完整八道外部任务：四档校准 U_bal 与高档退化任务",
    )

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
        ms=7.2,
        label="DM 闭环四档（无缓存）",
        zorder=4,
    )
    a.plot(
        dm_cal["card_ms_per_item"].iloc[3:],
        dm_cal["U_bal"].iloc[3:],
        "o--",
        color=BLUE,
        lw=1.8,
        ms=6.8,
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
            fontsize=9.5,
            fontweight="bold",
            color=INK,
        )
    for tier, mode, col, mk, lbl, (dx, dy) in (
        ("qwen4_off", "calibrated", GOLD, "D", "Qwen4 单步（含缓存）", (6, -4)),
        ("qwen4_low", "hard", RED, "s", "Qwen4 低档思考（含缓存）", (-34, 9)),
        ("qwen4_high", "hard", GREY, "^", "Qwen4 高档思考（含缓存）", (-54, -14)),
    ):
        row = g_avg[(g_avg["tier"] == tier) & (g_avg["mode"] == mode)].iloc[0]
        a.scatter(row["card_ms_per_item"], row["U_bal"], color=col, marker=mk, s=60, zorder=4, label=lbl)
        a.annotate(
            lbl.replace("（含缓存）", ""),
            (row["card_ms_per_item"], row["U_bal"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9.0,
            color=INK,
        )
    a.set(
        xlim=(-5, 290),
        ylim=(0.195, 0.282),
        xlabel="全候选计费单项均耗（GPU 卡毫秒 / 项，20,046 项）",
        ylabel="六任务等权均衡效用 U_bal",
    )
    a.grid(axis="x", color="#e3e9ef")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.6, columnspacing=0.8)

    # Panel B: EXT8 4-tier U_bal per task, clearly distinguishing 4B>9B degraded tasks (red/gold dashed) vs improving tasks
    cal8 = ext8[ext8["mode"] == "calibrated"]
    piv = cal8.pivot(index="task", columns="tier", values="U_bal")[list(DM_TIERS)]
    x_t = np.arange(4)
    # Highlight 3 degraded tasks (BioDEX, ESCI, FEVER+) with distinct dashed markers; 5 non-degraded with solid
    task_styles = [
        ("movie_positive", BLUE, "o-", "Movie+ (0.48→0.55)"),
        ("fever_refutes", "#5a8ec7", "s-", "FEVER− (0.40→0.45)"),
        ("movie_negative", TEAL, "^-", "Movie− (0.15→0.23)"),
        ("enron_entity", "#2ca089", "v-", "Enron 实体 (−0.00→0.07)"),
        ("enron_pipeline", "#7ab8b0", "d-", "Enron 管道 (0.01→0.06)"),
        ("fever_supports", RED, "o--", "FEVER+ (4B>9B 退化)"),
        ("esci_exact", GOLD, "s--", "ESCI 2.5万 (4B>9B 退化)"),
        ("biodex_reaction", "#8c3b2b", "^--", "BioDEX (4B>9B 退化)"),
    ]
    for tid, col, st, lbl in task_styles:
        ys = piv.loc[tid].to_numpy()
        is_deg = tid in ("fever_supports", "esci_exact", "biodex_reaction")
        b.plot(x_t, ys, st, color=col, lw=2.3 if is_deg else 1.8, ms=6.2 if is_deg else 5.4, label=lbl, zorder=4 if is_deg else 3)
    # Equal-task mean in thick ink
    mean_u = piv.mean(axis=0).to_numpy()
    b.plot(x_t, mean_u, "D-", color=INK, lw=2.7, ms=6.5, label="八题等权均值 (0.184→0.233)", zorder=5)
    guide(b, 0.0)
    b.set_xticks(x_t, ["0.8B", "2B", "4B", "9B"])
    b.set(
        ylim=(-0.06, 0.60),
        xlabel="T-Decision-1 模型档位（虚线为 9B 低于 4B 的 3 道任务）",
        ylabel="校准后每项均衡效用 U_bal",
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3, fontsize=8.1, columnspacing=0.7)
    save(fig, dest, "noul")


def plot_escalation_ext(out_dir: Path, dest: Path) -> None:
    curves = pd.read_csv(out_dir / "escalation_ext8_curves.csv")
    pairs = pd.read_csv(out_dir / "escalation_ext8_pairs.csv")
    captured = pd.read_csv(out_dir / "escalation_ext8_captured.csv")
    dev = pd.read_csv(out_dir / "noul_ext8_per_task.csv")

    fig, a, b = panels(
        "A   完整八道外部任务：不确定带回退的成本–效用轨迹",
        "B   完整八道外部任务：全表换档与 20% 回退的单位卡秒效用",
    )

    s0_ext8 = dev[dev["mode"] == "calibrated"].copy()
    s0_9b = s0_ext8[s0_ext8["tier"] == "tdec_9b"].set_index("task")["total_card_sec"].to_dict()
    curves = curves.copy()
    curves["rel_cost_9b"] = curves.apply(lambda r: r["total_cost"] / s0_9b[r["task"]], axis=1)
    s0_ext8["rel_cost_9b"] = s0_ext8.apply(lambda r: r["total_card_sec"] / s0_9b[r["task"]], axis=1)

    anchors = s0_ext8.groupby("tier")[["rel_cost_9b", "U_bal"]].mean().loc[list(DM_TIERS)]
    a.plot(anchors["rel_cost_9b"], anchors["U_bal"], "o:", color=GREY, lw=1.6, ms=7.2, label="单档全表直跑（0.8B–9B）", zorder=2)
    for tier, (dx, dy) in (
        ("tdec_0p8b", (6, -10)),
        ("tdec_2b", (7, -12)),
        ("tdec_4b", (6, -11)),
        ("tdec_9b", (5, 7)),
    ):
        row = anchors.loc[tier]
        a.annotate(TIER_LABELS[tier], (row["rel_cost_9b"], row["U_bal"]), xytext=(dx, dy), textcoords="offset points", fontsize=9.4, fontweight="bold", color=INK)

    for pkey, col, lbl in (
        ("tdec_0p8b->tdec_2b", BLUE, "0.8B → 2B"),
        ("tdec_0p8b->tdec_4b", TEAL, "0.8B → 4B"),
        ("tdec_2b->tdec_4b", GOLD, "2B → 4B"),
        ("tdec_4b->tdec_9b", RED, "4B → 9B"),
    ):
        sub = curves[curves["pair"] == pkey].groupby("requested_alpha", as_index=False)[["rel_cost_9b", "u_final_per_item"]].mean().sort_values("requested_alpha")
        a.plot(sub["rel_cost_9b"], sub["u_final_per_item"], "-", color=col, lw=2.3, label=lbl, zorder=3)
        pt20 = sub[np.isclose(sub["requested_alpha"], 0.20)]
        a.scatter(pt20["rel_cost_9b"], pt20["u_final_per_item"], color=col, s=38, zorder=4)
    a.set(
        xlim=(0.08, 1.72),
        ylim=(0.174, 0.244),
        xlabel="相对 9B 全表直跑的累计卡秒比（实心点为回退 20% 项）",
        ylabel="完整八道外部任务等权均值 U_bal",
    )
    a.grid(axis="x", color="#e3e9ef")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8.9, columnspacing=0.9)

    p_bal = pairs[pairs["objective"] == "U_bal"].copy()
    order_pairs = [
        "tdec_0p8b->tdec_2b",
        "tdec_0p8b->tdec_4b",
        "tdec_2b->tdec_4b",
        "tdec_0p8b->tdec_9b",
        "tdec_2b->tdec_9b",
        "tdec_4b->tdec_9b",
    ]
    agg = p_bal.groupby("pair")[["utility_gained", "utility_lost", "total_du", "delta_direct_cost_cs"]].sum().loc[order_pairs]
    gain_rate = agg["utility_gained"] / agg["delta_direct_cost_cs"]
    loss_rate = agg["utility_lost"] / agg["delta_direct_cost_cs"]
    net_swap_rate = agg["total_du"] / agg["delta_direct_cost_cs"]
    cap20 = captured[np.isclose(captured["requested_alpha"], 0.20)].set_index("pair").loc[order_pairs]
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
    b.set_xticks(x, ["0.8B→2B", "0.8B→4B", "2B→4B", "0.8B→9B", "2B→9B", "4B→9B"])
    b.set(
        ylim=(-6.2, 8.8),
        xlabel="模型对（低档 → 高档，61,835 条外部有标候选）",
        ylabel="每增量 GPU 卡秒的效用变化",
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.8, columnspacing=0.9)
    save(fig, dest, "escalation")


def plot_fallback_ext(out_dir: Path, dest: Path) -> None:
    gf = pd.read_csv(out_dir / "fallback_ext_tiers.csv")
    s2 = pd.read_csv(out_dir / "s2_gate_ablation_ext.csv")

    fig, a, b = panels(
        "A   外部 16 格 / 档：S1 与 S2 回退费用构成",
        "B   固定门控 (0.90, 0.95) 下 S2 见证核验的误报变化",
    )

    x = np.arange(4)
    s1 = gf[gf["kind"] == "S1"].set_index("tier").loc[list(DM_TIERS)]
    s2t = gf[gf["kind"] == "S2"].set_index("tier").loc[list(DM_TIERS)]
    w = 0.34
    a.bar(x - w / 2 - 0.02, s1["struct_fee_ratio"], w, color="#9ab6d9", label="S1 判组沉没费")
    top_s1 = a.bar(x - w / 2 - 0.02, s1["noul_fallback_ratio"], w, bottom=s1["struct_fee_ratio"], color=BLUE, label="S1 回退 noul 费")
    a.bar(x + w / 2 + 0.02, s2t["struct_fee_ratio"], w, color="#9bd3cd", label="S2 判组沉没费")
    top_s2 = a.bar(x + w / 2 + 0.02, s2t["noul_fallback_ratio"], w, bottom=s2t["struct_fee_ratio"], color=TEAL, label="S2 回退 noul 费")
    a.bar_label(top_s1, labels=[f"{r.mean_cr:.2f}\n({int(r.passed_cells)}过/{int(r.lowest_cost_wins)}胜)" for r in s1.itertuples()], padding=2, fontsize=7.6)
    a.bar_label(top_s2, labels=[f"{r.mean_cr:.2f}\n({int(r.passed_cells)}过/{int(r.lowest_cost_wins)}胜)" for r in s2t.itertuples()], padding=2, fontsize=7.6)
    guide(a, 1.0)
    a.set_xticks(x, ["0.8B", "2B", "4B", "9B"])
    a.set(
        ylim=(0, 1.92),
        xlabel="模型档位（每档 16 个外部配对格，含 10 个高密度负对照）",
        ylabel="相对同档逐项 noul 的总成本比",
    )
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.8, columnspacing=1.0)

    # Panel B: Fixed-gate S2 ablation comparing direct_same_gate vs verify_same_gate vs conservative_same_gate
    # Show extra FP vs S0 across tiers (external 64 cells) + BioDEX b0 8-cell spotlight
    t_sub = s2[s2["scope"] == "external_64_by_tier"]
    bio_sub = s2[(s2["scope"] == "external_64_by_task") & (s2["group_key"] == "biodex_reaction")]
    groups_x = ["0.8B\n(16格)", "2B\n(16格)", "4B\n(16格)", "9B\n(16格)", "BioDEX b0\n(四档8格)"]
    xb = np.arange(len(groups_x))
    gate_specs = [
        ("direct_same_gate", RED, "直接录取见证（免核验）"),
        ("verify_same_gate", TEAL, "单见证回退 S0 核验（现行）"),
        ("conservative_same_gate", BLUE, "非关组一律整组展开"),
    ]
    wb = 0.25
    for i, (gmode, col, lbl) in enumerate(gate_specs):
        vals = []
        crs = []
        for tier in DM_TIERS:
            r = t_sub[(t_sub["group_key"] == tier) & (t_sub["gate"] == gmode)].iloc[0]
            vals.append(int(r["extra_fp_vs_s0"]))
            crs.append(float(r["mean_cr"]))
        rb = bio_sub[bio_sub["gate"] == gmode].iloc[0]
        vals.append(int(rb["extra_fp_vs_s0"]))
        crs.append(float(rb["mean_cr"]))
        bars = b.bar(xb + (i - 1) * (wb + 0.015), vals, wb, color=col, label=lbl)
        for rect, v, cr in zip(bars, vals, crs, strict=True):
            y_pos = (v + 12) if v >= 0 else (v - 14)
            va = "bottom" if v >= 0 else "top"
            b.text(rect.get_x() + rect.get_width() / 2, y_pos, f"{v:+d}", ha="center", va=va, fontsize=7.8, color=INK)
    guide(b, 0.0)
    b.axvline(3.5, color="#c9d3dd", lw=1.1, ls=":")
    b.set_xticks(xb, groups_x)
    b.set(
        ylim=(-110, 610),
        xlabel="外部 64 格分档汇总  |  右侧单列 BioDEX b0（+0.008× 成本消除 514 误报）",
        ylabel="相对同档 S0 的净增误报数（ΔFP）",
    )
    b.legend(loc="upper center", bbox_to_anchor=(0.5, -0.26), ncol=3, fontsize=8.4, columnspacing=0.7)
    save(fig, dest, "fallback")


def render_figures(
    out_dir: Path = DEFAULT_OUT,
    *,
    main2_audited: Path = Path("runs/main2/audited"),
    dest: Path = DEFAULT_FIG_DEST,
) -> list[str]:
    guard_sealed_paths(out_dir, main2_audited, dest)
    dest.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(PLOT_RC):
        plot_accounting_ext(out_dir, main2_audited, dest)
        plot_noul_ext(out_dir, dest)
        plot_escalation_ext(out_dir, dest)
        plot_fallback_ext(out_dir, dest)
    return ["accounting.png", "noul.png", "escalation.png", "fallback.png"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=DEFAULT_OUT)
    parser.add_argument("--main1", type=Path, default=Path("runs/main1/audited"))
    parser.add_argument("--main2", type=Path, default=Path("runs/main2/audited"))
    parser.add_argument("--questions", type=Path, default=Path("runs/main2/questions2"))
    parser.add_argument("--dest", type=Path, default=DEFAULT_FIG_DEST)
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    run_external_gold(
        args.output,
        main1_audited=args.main1,
        main2_audited=args.main2,
        main2_questions=args.questions,
    )
    if not args.no_plot:
        render_figures(args.output, main2_audited=args.main2, dest=args.dest)
    print(f"[main1-external-gold] wrote tables to {args.output} and figures to {args.dest}", flush=True)


if __name__ == "__main__":
    main()
