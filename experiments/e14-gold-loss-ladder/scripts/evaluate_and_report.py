#!/usr/bin/env python3
"""Evaluate all 6 E14 tiers on cal/test, compute 3-layer costs, Pareto tables, CIs, and REPORT.md."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from src.cost_ledger import write_cost_summary_files  # noqa: E402
from src.dataset_builder import DEFAULT_CONFIG  # noqa: E402
from src.metrics import (  # noqa: E402
    apply_platt,
    cluster_bootstrap_ci,
    compute_classification_metrics,
    fit_platt,
    mark_pareto_frontier,
    optimal_tau,
    per_item_error_loss,
    per_item_utility,
    per_item_utility_regret,
)
from src.runners import load_tasks_and_items, repair_and_load_jsonl  # noqa: E402

TIER_ORDER = ["tdec_2b", "tdec_4b", "tdec_9b", "qwen4_off", "qwen4_low", "qwen4_high"]
TIER_LABELS = {
    "tdec_2b": "T-Decision-1-2B (D2)",
    "tdec_4b": "T-Decision-1-4B (D4)",
    "tdec_9b": "T-Decision-1-9B (D1)",
    "qwen4_off": "Qwen4-35B-A3B (off)",
    "qwen4_low": "Qwen4-35B-A3B (low)",
    "qwen4_high": "Qwen4-35B-A3B (high)",
}


def _fmt(v: float | None, digits: int = 4) -> str:
    if v is None or (isinstance(v, float) and (math.isnan(v) or math.isinf(v))):
        return "—"
    return f"{v:.{digits}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    run_dir = REPO_ROOT / cfg["paths"]["run_dir"]
    dataset_dir = REPO_ROOT / cfg["paths"]["dataset_dir"]
    pred_root = REPO_ROOT / cfg["paths"]["predictions_dir"]
    ledger_path = REPO_ROOT / cfg["paths"]["cost_ledger"]
    objectives: dict[str, dict[str, float]] = cfg["objectives"]

    tasks, dfs = load_tasks_and_items(dataset_dir)
    task_order = [t["id"] for t in cfg["tasks"]]

    # 1. Load & strictly validate all 6 tiers x 6 tasks (0 missing, 0 invalid)
    merged_frames: list[pd.DataFrame] = []
    platt_params: dict[tuple[str, str], dict[str, float]] = {}
    integrity_rows: list[dict[str, Any]] = []

    for tid in task_order:
        df = dfs[tid].copy()
        df["task_id"] = tid
        df["op"] = tasks[tid]["op"]
        base_cols = [
            "task_id",
            "op",
            "candidate_id",
            "split",
            "group_id",
            "left_doc_id",
            "right_doc_id",
            "label",
            "label_status",
            "source_label_raw",
        ]
        m = df[base_cols].copy()

        for tier in TIER_ORDER:
            p = pred_root / tier / f"{tid}.jsonl"
            if not p.exists():
                raise FileNotFoundError(f"Missing prediction file: {p}")
            recs = repair_and_load_jsonl(p)
            missing = [cid for cid in m["candidate_id"] if cid not in recs]
            invalid = [cid for cid in m["candidate_id"] if cid in recs and (recs[cid].get("invalid") or recs[cid].get("verdict") not in (0, 1))]
            integrity_rows.append({
                "task_id": tid,
                "tier": tier,
                "expected": len(m),
                "found": len(m) - len(missing),
                "missing": len(missing),
                "invalid": len(invalid),
            })
            if missing or invalid:
                raise RuntimeError(f"Integrity failed for ({tier}, {tid}): missing={len(missing)}, invalid={len(invalid)}")

            has_prob = bool(cfg["tiers"][tier]["has_prob"])
            m[f"verdict_{tier}"] = m["candidate_id"].map(lambda c: int(recs[c]["verdict"])).astype(int)
            m[f"repaired_{tier}"] = m["candidate_id"].map(lambda c: bool(recs[c].get("repaired", False)))
            m[f"in_tok_{tier}"] = m["candidate_id"].map(lambda c: int(recs[c].get("prompt_tokens", 0)))
            m[f"cache_tok_{tier}"] = m["candidate_id"].map(lambda c: int(recs[c].get("cached_tokens", 0)))
            m[f"out_tok_{tier}"] = m["candidate_id"].map(lambda c: int(recs[c].get("completion_tokens", 0)))
            if has_prob:
                m[f"prob_{tier}"] = m["candidate_id"].map(lambda c: float(recs[c]["prob_true"])).astype(float)
                m[f"mass_{tier}"] = m["candidate_id"].map(lambda c: float(recs[c].get("label_mass", float("nan")))).astype(float)
                # Fit Platt strictly on labeled cal rows (ZERO test leakage!)
                cal_mask = (m["split"] == "cal") & m["label"].notna()
                cal_p = m.loc[cal_mask, f"prob_{tier}"].to_numpy(dtype=float)
                cal_y = m.loc[cal_mask, "label"].to_numpy(dtype=int)
                platt = fit_platt(cal_p, cal_y)
                platt_params[(tid, tier)] = platt
                m[f"platt_{tier}"] = apply_platt(m[f"prob_{tier}"].to_numpy(dtype=float), platt)
            else:
                m[f"prob_{tier}"] = np.nan
                m[f"mass_{tier}"] = np.nan
                m[f"platt_{tier}"] = np.nan

        merged_frames.append(m)

    merged = pd.concat(merged_frames, ignore_index=True)
    merged.to_parquet(run_dir / "predictions_merged.parquet", index=False)

    # 2. Aggregate 3-layer cost ledger
    cost_cfg = cfg["cost"]
    cost_summary = write_cost_summary_files(
        ledger_path,
        run_dir / "cost_summary.json",
        run_dir / "cost_summary.csv",
        base_gpu_price_per_hr=float(cost_cfg["base_gpu_price_per_hr"]),
        sensitivity_prices=[float(x) for x in cost_cfg["sensitivity_gpu_prices"]],
        utilization_levels=[float(x) for x in cost_cfg["utilization_levels"]],
        reference_tier=str(cost_cfg["reference_tier"]),
    )
    cost_by_tt = {(r["tier"], r["task_id"]): r for r in cost_summary["by_tier_task"]}

    # 3. Compute full classification + utility/loss metrics on cal & test
    metric_rows: list[dict[str, Any]] = []
    pareto_rows: list[dict[str, Any]] = []

    for tid in task_order:
        sub_t = merged[(merged["task_id"] == tid) & merged["label"].notna()]
        for split in ("cal", "test"):
            sp = sub_t[sub_t["split"] == split]
            y = sp["label"].to_numpy(dtype=int)
            for tier in TIER_ORDER:
                has_prob = bool(cfg["tiers"][tier]["has_prob"])
                c_rec = cost_by_tt.get((tier, tid), {})
                modes: list[tuple[str, np.ndarray, np.ndarray | None]] = [
                    ("raw_0.5", sp[f"verdict_{tier}"].to_numpy(dtype=int), sp[f"prob_{tier}"].to_numpy(dtype=float) if has_prob else None),
                ]
                if has_prob:
                    p_cal = sp[f"platt_{tier}"].to_numpy(dtype=float)
                    modes.append(("platt_0.5", (p_cal >= 0.5).astype(int), p_cal))
                for mode_name, pred_arr, prob_arr in modes:
                    cm = compute_classification_metrics(y, pred_arr, prob_arr)
                    row: dict[str, Any] = {
                        "task_id": tid,
                        "op": tasks[tid]["op"],
                        "split": split,
                        "tier": tier,
                        "mode": mode_name,
                        **cm,
                        "gpu_ms_per_op": c_rec.get("gpu_ms_per_op", float("nan")),
                        "usd_per_1k_ops": c_rec.get("usd_per_1k_ops_base", float("nan")),
                        "kappa_workload": c_rec.get("kappa_workload", float("nan")),
                        "avg_input_tokens": c_rec.get("avg_input_tokens", float("nan")),
                        "avg_output_tokens": c_rec.get("avg_output_tokens", float("nan")),
                        "cache_hit_rate": c_rec.get("cache_hit_rate", float("nan")),
                    }
                    # Add all 4 utility regimes
                    for obj_name, obj in objectives.items():
                        if mode_name == "platt_0.5" and prob_arr is not None:
                            pred_u = (prob_arr >= optimal_tau(obj)).astype(int)
                        elif mode_name == "raw_0.5" and prob_arr is not None:
                            pred_u = (prob_arr >= optimal_tau(obj)).astype(int)
                        else:
                            pred_u = pred_arr
                        row[f"{obj_name}_util"] = float(per_item_utility(y, pred_u, obj).mean())
                        row[f"{obj_name}_err_loss"] = float(per_item_error_loss(y, pred_u, obj).mean())
                        row[f"{obj_name}_regret"] = float(per_item_utility_regret(y, pred_u, obj).mean())
                        # Also record direct hard-0.5 utility for apples-to-apples non-thresholded comparison
                        row[f"{obj_name}_util_at_0.5"] = float(per_item_utility(y, pred_arr, obj).mean())
                        row[f"{obj_name}_regret_at_0.5"] = float(per_item_utility_regret(y, pred_arr, obj).mean())
                    metric_rows.append(row)

        # Pareto rows on TEST using each tier's natural best decision rule:
        # - probabilistic tiers (DM 2B/4B/9B, Qwen4-off): Platt-calibrated tau*(obj) (and also include raw_0.5!)
        # - hard-label thinking tiers (Qwen4-low/high): hard verdict
        sp_test = sub_t[sub_t["split"] == "test"]
        y_test = sp_test["label"].to_numpy(dtype=int)
        for obj_name, obj in objectives.items():
            tau = optimal_tau(obj)
            entries = []
            for tier in TIER_ORDER:
                has_prob = bool(cfg["tiers"][tier]["has_prob"])
                c_rec = cost_by_tt[(tier, tid)]
                if has_prob:
                    p_cal = sp_test[f"platt_{tier}"].to_numpy(dtype=float)
                    pred = (p_cal >= tau).astype(int)
                    rule = f"platt_tau({tau:.3f})"
                else:
                    pred = sp_test[f"verdict_{tier}"].to_numpy(dtype=int)
                    rule = "hard_verdict"
                u = float(per_item_utility(y_test, pred, obj).mean())
                el = float(per_item_error_loss(y_test, pred, obj).mean())
                reg = float(per_item_utility_regret(y_test, pred, obj).mean())
                entries.append({
                    "task_id": tid,
                    "objective": obj_name,
                    "tier": tier,
                    "decision_rule": rule,
                    "utility": u,
                    "error_loss": el,
                    "utility_regret": reg,
                    "error_rate": float((pred != y_test).mean()),
                    "gpu_ms_per_op": float(c_rec["gpu_ms_per_op"]),
                    "usd_per_1k_ops": float(c_rec["usd_per_1k_ops_base"]),
                    "kappa_workload": float(c_rec["kappa_workload"]),
                })
            flags = mark_pareto_frontier([e["usd_per_1k_ops"] for e in entries], [e["utility"] for e in entries])
            for e, fl in zip(entries, flags):
                e["is_pareto"] = bool(fl)
                pareto_rows.append(e)

    # Macro-average Pareto across all 6 tasks on test
    pareto_df = pd.DataFrame(pareto_rows)
    macro_pareto_rows = []
    for obj_name in objectives:
        sub_p = pareto_df[pareto_df["objective"] == obj_name]
        agg = (
            sub_p.groupby("tier", as_index=False)[["utility", "error_loss", "utility_regret", "error_rate", "gpu_ms_per_op", "usd_per_1k_ops", "kappa_workload"]]
            .mean()
        )
        agg["tier"] = pd.Categorical(agg["tier"], categories=TIER_ORDER, ordered=True)
        agg = agg.sort_values("tier").reset_index(drop=True)
        flags = mark_pareto_frontier(agg["usd_per_1k_ops"].tolist(), agg["utility"].tolist())
        for idx, r in agg.iterrows():
            macro_pareto_rows.append({
                "task_id": "MACRO_6TASKS",
                "objective": obj_name,
                "tier": str(r["tier"]),
                "decision_rule": "platt_tau / hard",
                "utility": float(r["utility"]),
                "error_loss": float(r["error_loss"]),
                "utility_regret": float(r["utility_regret"]),
                "error_rate": float(r["error_rate"]),
                "gpu_ms_per_op": float(r["gpu_ms_per_op"]),
                "usd_per_1k_ops": float(r["usd_per_1k_ops"]),
                "kappa_workload": float(r["kappa_workload"]),
                "is_pareto": bool(flags[idx]),
            })
    pareto_all_df = pd.concat([pareto_df, pd.DataFrame(macro_pareto_rows)], ignore_index=True)

    metrics_df = pd.DataFrame(metric_rows)
    metrics_df.to_csv(run_dir / "metrics_by_task_tier.csv", index=False)
    pareto_all_df.to_csv(run_dir / "utility_pareto.csv", index=False)

    # 4. Hypothesis tests with group-clustered 95% bootstrap CIs on TEST
    comparisons = [
        ("qwen4_low", "qwen4_off", "LLM thinking: low - off (raw_0.5)"),
        ("qwen4_high", "qwen4_low", "LLM thinking: high - low"),
        ("qwen4_high", "qwen4_off", "LLM thinking: high - off (raw_0.5)"),
        ("tdec_4b", "tdec_2b", "DM scaling: 4B - 2B (Platt)"),
        ("tdec_9b", "tdec_4b", "DM scaling: 9B - 4B (Platt)"),
        ("tdec_9b", "tdec_2b", "DM scaling: 9B - 2B (Platt)"),
        ("qwen4_high", "tdec_9b", "Cross-axis: Qwen4-high - T-Dec-9B (Platt)"),
        ("qwen4_low", "tdec_9b", "Cross-axis: Qwen4-low - T-Dec-9B (Platt)"),
        ("qwen4_off", "tdec_9b", "Cross-axis: Qwen4-off (Platt) - T-Dec-9B (Platt)"),
    ]
    ci_rows: list[dict[str, Any]] = []
    for tid in task_order:
        sp = merged[(merged["task_id"] == tid) & (merged["split"] == "test") & merged["label"].notna()]
        y = sp["label"].to_numpy(dtype=int)
        clusters = sp["group_id"].astype(str).tolist()

        def _pred_for(tier: str, obj_name: str, use_platt: bool) -> np.ndarray:
            has_prob = bool(cfg["tiers"][tier]["has_prob"])
            if has_prob and use_platt:
                return (sp[f"platt_{tier}"].to_numpy(dtype=float) >= optimal_tau(objectives[obj_name])).astype(int)
            return sp[f"verdict_{tier}"].to_numpy(dtype=int)

        for t_hi, t_lo, desc in comparisons:
            use_platt_hi = "Platt" in desc and cfg["tiers"][t_hi]["has_prob"]
            use_platt_lo = "Platt" in desc and cfg["tiers"][t_lo]["has_prob"]
            # Error rate delta (negative = t_hi has LOWER error rate = better)
            p_hi_05 = (sp[f"platt_{t_hi}"].to_numpy(dtype=float) >= 0.5).astype(int) if use_platt_hi else sp[f"verdict_{t_hi}"].to_numpy(dtype=int)
            p_lo_05 = (sp[f"platt_{t_lo}"].to_numpy(dtype=float) >= 0.5).astype(int) if use_platt_lo else sp[f"verdict_{t_lo}"].to_numpy(dtype=int)
            err_diff = (p_hi_05 != y).astype(float) - (p_lo_05 != y).astype(float)
            pt_e, lo_e, hi_e = cluster_bootstrap_ci(lambda idx: float(err_diff[idx].mean()), clusters, n_boot=args.n_boot, seed=42)

            # Utility delta on U_bal (positive = t_hi better)
            u_hi = per_item_utility(y, _pred_for(t_hi, "U_bal", use_platt_hi), objectives["U_bal"])
            u_lo = per_item_utility(y, _pred_for(t_lo, "U_bal", use_platt_lo), objectives["U_bal"])
            u_diff = u_hi - u_lo
            pt_u, lo_u, hi_u = cluster_bootstrap_ci(lambda idx: float(u_diff[idx].mean()), clusters, n_boot=args.n_boot, seed=43)

            # Utility regret delta on U_bal (negative = t_hi has LOWER loss = better)
            r_hi = per_item_utility_regret(y, _pred_for(t_hi, "U_bal", use_platt_hi), objectives["U_bal"])
            r_lo = per_item_utility_regret(y, _pred_for(t_lo, "U_bal", use_platt_lo), objectives["U_bal"])
            r_diff = r_hi - r_lo
            pt_r, lo_r, hi_r = cluster_bootstrap_ci(lambda idx: float(r_diff[idx].mean()), clusters, n_boot=args.n_boot, seed=44)

            ci_rows.append({
                "task_id": tid,
                "comparison": desc,
                "tier_hi": t_hi,
                "tier_lo": t_lo,
                "delta_err_rate": pt_e,
                "delta_err_ci_lo": lo_e,
                "delta_err_ci_hi": hi_e,
                "err_sig_better": bool(hi_e < 0.0),
                "err_sig_worse": bool(lo_e > 0.0),
                "delta_U_bal": pt_u,
                "delta_U_bal_ci_lo": lo_u,
                "delta_U_bal_ci_hi": hi_u,
                "U_bal_sig_better": bool(lo_u > 0.0),
                "U_bal_sig_worse": bool(hi_u < 0.0),
                "delta_regret_U_bal": pt_r,
                "delta_regret_ci_lo": lo_r,
                "delta_regret_ci_hi": hi_r,
            })

    ci_df = pd.DataFrame(ci_rows)
    ci_df.to_csv(run_dir / "hypothesis_tests_ci.csv", index=False)

    # 5. Pairwise error correlation & conditional cascade rescue rate on TEST
    corr_rows: list[dict[str, Any]] = []
    rescue_rows: list[dict[str, Any]] = []
    for tid in task_order:
        sp = merged[(merged["task_id"] == tid) & (merged["split"] == "test") & merged["label"].notna()]
        y = sp["label"].to_numpy(dtype=int)
        errs: dict[str, np.ndarray] = {}
        for tier in TIER_ORDER:
            has_prob = bool(cfg["tiers"][tier]["has_prob"])
            pred = (sp[f"platt_{tier}"].to_numpy(dtype=float) >= 0.5).astype(int) if has_prob else sp[f"verdict_{tier}"].to_numpy(dtype=int)
            errs[tier] = (pred != y).astype(float)
        for t1 in TIER_ORDER:
            for t2 in TIER_ORDER:
                e1, e2 = errs[t1], errs[t2]
                if np.std(e1) > 1e-12 and np.std(e2) > 1e-12:
                    corr = float(np.corrcoef(e1, e2)[0, 1])
                else:
                    corr = float("nan")
                n_err1 = int(e1.sum())
                both_err = int(((e1 == 1) & (e2 == 1)).sum())
                rescue_rate = float(1.0 - both_err / n_err1) if n_err1 > 0 else float("nan")
                corr_rows.append({"task_id": tid, "tier_a": t1, "tier_b": t2, "error_corr": corr})
                rescue_rows.append({
                    "task_id": tid,
                    "tier_a": t1,
                    "tier_b": t2,
                    "n_errors_a": n_err1,
                    "both_wrong": both_err,
                    "p_b_correct_given_a_wrong": rescue_rate,
                })
    corr_df = pd.DataFrame(corr_rows)
    rescue_df = pd.DataFrame(rescue_rows)
    corr_df.to_csv(run_dir / "error_correlations.csv", index=False)
    rescue_df.to_csv(run_dir / "conditional_cascade_rates.csv", index=False)

    # 6. ESCI E/S/C/I breakdown on TEST
    esci_test = merged[(merged["task_id"] == "esci_exact") & (merged["split"] == "test")]
    esci_rows = []
    for sub_lbl in ["E", "S", "C", "I"]:
        sub = esci_test[esci_test["source_label_raw"] == sub_lbl]
        if sub.empty:
            continue
        row: dict[str, Any] = {"esci_label": sub_lbl, "n": len(sub), "gold_is_exact": int(sub_lbl == "E")}
        for tier in TIER_ORDER:
            has_prob = bool(cfg["tiers"][tier]["has_prob"])
            pred = (sub[f"platt_{tier}"].to_numpy(dtype=float) >= 0.5).astype(int) if has_prob else sub[f"verdict_{tier}"].to_numpy(dtype=int)
            row[f"pred_true_rate_{tier}"] = float(pred.mean())
            row[f"err_rate_{tier}"] = float((pred != sub["label"].to_numpy(dtype=int)).mean())
        esci_rows.append(row)
    esci_df = pd.DataFrame(esci_rows)
    esci_df.to_csv(run_dir / "esci_subtype_breakdown.csv", index=False)

    # 7. Write comprehensive REPORT.md
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    lines: list[str] = []
    lines.append("# E14 实验报告：天然金标上的 6 档模型（DM 参数缩放 vs LLM 思考缩放）错误损失与三层成本账本\n")
    lines.append(f"- **数据集指纹**：`{manifest['dataset_fingerprint']}`（总样本 `{manifest['total_items']:,}`：`cal` `{manifest['total_cal']:,}` / `test` `{manifest['total_test']:,}`，全部 6 任务 `cal ∩ test = ∅` 组级零重叠）")
    lines.append(f"- **完整性核验**：36 个 `(tier, task)` 单元全部 **0 缺失 / 0 非法**。")
    lines.append("- **模型阶梯**：DM 参数缩放轴（`T-Decision-1-2B / 4B / 9B`，SGLang `v0.5.22 triton`，单步连续概率 + `cal` 集 Platt 校准）vs LLM 思考缩放轴（`Qwen4-35B-A3B` 同权重 `off / low / high`，完全共享 `(system, user)` prompt）。\n")

    lines.append("## 一、数据集规模与零重叠切分摘要\n")
    lines.append("| 任务 | 算子 | `cal` 总数（有标 / 正例率） | `test` 总数（有标 / 正例率） | 组级重叠 |")
    lines.append("|---|---|---:|---:|---:|")
    for tid in task_order:
        st = manifest["tasks"][tid]
        lines.append(
            f"| `{tid}` | {tasks[tid]['op']} | {st['cal_total']:,} ({st['cal_labeled']:,} / {st['cal_pos_rate']*100:.1f}%) "
            f"| {st['test_total']:,} ({st['test_labeled']:,} / {st['test_pos_rate']*100:.1f}%) | {st['group_overlap']} |"
        )
    lines.append("")

    lines.append("## 二、Test 集主结果：6 档模型分任务准确性、错误率与校准（Platt 仅在 `cal` 拟合）\n")
    lines.append("> 概率档（DM 2B/4B/9B 与 Qwen4-off）列出 `Raw (0.5)` 与 `Platt (0.5)` 的 Accuracy / F1 / FPR / FNR / AUC / ECE；思考档（Qwen4-low/high）为硬标签输出。\n")
    for tid in task_order:
        lines.append(f"### 2.{task_order.index(tid)+1} `{tid}` (`{tasks[tid]['op']}`, `test` n={manifest['tasks'][tid]['test_labeled']:,})\n")
        lines.append("| 档位 | 模式 | Acc | Error↓ | F1 | FPR↓ | FNR↓ | AUC | ECE↓ | `U_bal` | `U_hp` | `U_hr` | `USD/1k` | `κ_work` |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        sub_m = metrics_df[(metrics_df["task_id"] == tid) & (metrics_df["split"] == "test")]
        for tier in TIER_ORDER:
            for mode in (["raw_0.5", "platt_0.5"] if cfg["tiers"][tier]["has_prob"] else ["raw_0.5"]):
                r = sub_m[(sub_m["tier"] == tier) & (sub_m["mode"] == mode)].iloc[0]
                u_bal = r["U_bal_util"] if mode == "platt_0.5" or not cfg["tiers"][tier]["has_prob"] else r["U_bal_util_at_0.5"]
                u_hp = r["U_hp_util"] if mode == "platt_0.5" or not cfg["tiers"][tier]["has_prob"] else r["U_hp_util_at_0.5"]
                u_hr = r["U_hr_util"] if mode == "platt_0.5" or not cfg["tiers"][tier]["has_prob"] else r["U_hr_util_at_0.5"]
                lines.append(
                    f"| `{tier}` | `{mode}` | {r['accuracy']*100:.2f}% | {r['error_rate']*100:.2f}% | {r['f1']:.4f} "
                    f"| {r['fpr']*100:.2f}% | {r['fnr']*100:.2f}% | {_fmt(r['auc'])} | {_fmt(r['ece'])} "
                    f"| {u_bal:+.4f} | {u_hp:+.4f} | {u_hr:+.4f} | ${r['usd_per_1k_ops']:.5f} | {r['kappa_workload']:.2f}× |"
                )
        lines.append("")

    lines.append("## 三、跨任务宏平均效用–成本帕累托前沿（Test 集，6 任务等权均值）\n")
    for obj_name in ["U_bal", "U_hp", "U_hr", "U_htp"]:
        lines.append(f"### 3.{list(objectives.keys()).index(obj_name)+1} 效用体制 `{obj_name}` (`R_TP={objectives[obj_name]['R_TP']}, L_FP={objectives[obj_name]['L_FP']}, L_FN={objectives[obj_name]['L_FN']}`)\n")
        lines.append("| 档位 | 期望效用 ↑ | 期望错误损失 ↓ | 效用遗憾 ↓ | 错误率 ↓ | 均 `GPU-ms/op` | 均 `USD/1k` ($1.50/hr) | 均 `κ_work` | 帕累托前沿 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|:---:|")
        mp = pareto_all_df[(pareto_all_df["task_id"] == "MACRO_6TASKS") & (pareto_all_df["objective"] == obj_name)]
        for _, r in mp.iterrows():
            star = "**YES**" if r["is_pareto"] else "no"
            lines.append(
                f"| `{r['tier']}` | {r['utility']:+.4f} | {r['error_loss']:.4f} | {r['utility_regret']:.4f} "
                f"| {r['error_rate']*100:.2f}% | {r['gpu_ms_per_op']:.2f} | ${r['usd_per_1k_ops']:.5f} | {r['kappa_workload']:.2f}× | {star} |"
            )
        lines.append("")

    lines.append("## 四、核心假设检验：高 Thinking Level 是否以更高成本换更低损失？（Test 集组聚簇 95% CI）\n")
    lines.append("> `ΔError < 0` 且 95% CI 上界 `< 0` 表示高档显著降错；`ΔU_bal > 0` 且下界 `> 0` 表示高档显著增效。\n")
    lines.append("| 任务 | 对比 | `ΔError` [95% CI] | 错误率显著性 | `ΔU_bal` [95% CI] | 效用显著性 |")
    lines.append("|---|---|---:|:---:|---:|:---:|")
    key_comps = [
        "LLM thinking: low - off (raw_0.5)",
        "LLM thinking: high - low",
        "LLM thinking: high - off (raw_0.5)",
        "DM scaling: 4B - 2B (Platt)",
        "DM scaling: 9B - 4B (Platt)",
        "Cross-axis: Qwen4-high - T-Dec-9B (Platt)",
    ]
    for _, r in ci_df[ci_df["comparison"].isin(key_comps)].iterrows():
        sig_e = "**显著降错**" if r["err_sig_better"] else ("显著变差" if r["err_sig_worse"] else "无显著差异")
        sig_u = "**显著增效**" if r["U_bal_sig_better"] else ("显著降效" if r["U_bal_sig_worse"] else "无显著差异")
        lines.append(
            f"| `{r['task_id']}` | {r['comparison']} "
            f"| {r['delta_err_rate']*100:+.2f}pp [{r['delta_err_ci_lo']*100:+.2f}, {r['delta_err_ci_hi']*100:+.2f}] | {sig_e} "
            f"| {r['delta_U_bal']:+.4f} [{r['delta_U_bal_ci_lo']:+.4f}, {r['delta_U_bal_ci_hi']:+.4f}] | {sig_u} |"
        )
    lines.append("")

    lines.append("## 五、ESCI 细粒度子类别（E / S / C / I）拆解（Test 集）\n")
    lines.append("| ESCI 源标签 | 样本数 | `tdec_2b` 错率 | `tdec_4b` 错率 | `tdec_9b` 错率 | `qwen4_off` 错率 | `qwen4_low` 错率 | `qwen4_high` 错率 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in esci_df.iterrows():
        lines.append(
            f"| `{r['esci_label']}` | {int(r['n']):,} "
            + "".join(f"| {r[f'err_rate_{t}']*100:.2f}% " for t in TIER_ORDER)
            + "|"
        )
    lines.append("")

    lines.append("## 六、档位间误差相关性与级联纠错潜力（Test 集宏平均）\n")
    avg_corr = corr_df.groupby(["tier_a", "tier_b"])["error_corr"].mean().unstack().loc[TIER_ORDER, TIER_ORDER]
    lines.append("### 6.1 错误指示器皮尔逊相关系数矩阵（6 任务均值）\n")
    lines.append("| `tier_a \\ tier_b` | " + " | ".join(f"`{t}`" for t in TIER_ORDER) + " |")
    lines.append("|---|" + "---:|" * len(TIER_ORDER))
    for t1 in TIER_ORDER:
        lines.append(f"| `{t1}` | " + " | ".join(_fmt(float(avg_corr.loc[t1, t2]), 3) for t2 in TIER_ORDER) + " |")
    lines.append("")

    avg_res = rescue_df.groupby(["tier_a", "tier_b"])["p_b_correct_given_a_wrong"].mean().unstack().loc[TIER_ORDER, TIER_ORDER]
    lines.append("### 6.2 条件纠错率 `P(tier_b 正确 | tier_a 判错)`（6 任务均值）\n")
    lines.append("| `tier_a 判错时 → tier_b 纠正率` | " + " | ".join(f"`{t}`" for t in TIER_ORDER) + " |")
    lines.append("|---|" + "---:|" * len(TIER_ORDER))
    for t1 in TIER_ORDER:
        lines.append(f"| `{t1}` | " + " | ".join(f"{float(avg_res.loc[t1, t2])*100:.1f}%" if not math.isnan(float(avg_res.loc[t1, t2])) else "—" for t2 in TIER_ORDER) + " |")
    lines.append("")

    lines.append("## 七、三层物理与经济成本总账（对齐 `docs/designs/model-cost-catalog.md`）\n")
    cs = cost_summary["cold_starts"]
    lines.append(f"- **冷启动单列（不计入单条推理成本）**：共 `{cs['count']}` 次启动，总墙钟 `{cs['total_wall_sec']:.1f}s`，总 GPU 卡秒 `{cs['total_gpu_card_sec']:.1f}s`。")
    for ev in cs["events"]:
        lines.append(f"  - `{ev['server']}` (`{ev['model']}`, TP={ev['tp']}): wall `{ev['wall_sec']:.1f}s`, GPU卡秒 `{ev['gpu_card_sec']:.1f}s`, VRAM `{ev.get('vram_mib')} MiB`")
    lines.append("")
    lines.append("### 7.1 全局各档物理资源与边际美元成本（全部 6 任务合计）\n")
    lines.append("| 档位 | 总样本 | 初始/修复调用 | 均输入 tok | 缓存命中 | 均输出 tok | 墙钟(s) | GPU卡秒 | `GPU-ms/op` | `$1.50/hr` 均价 (`/1k`) | 总边际成本 | `κ_work` | MTP `accept_len` |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for tier in TIER_ORDER:
        r = cost_summary["by_tier"][tier]
        sal = _fmt(r["spec_accept_length_mean"], 2) if r["spec_accept_length_mean"] is not None else "N/A"
        lines.append(
            f"| `{tier}` | {r['items_written']:,} | {r['calls_initial']:,} / {r['calls_repair']:,} "
            f"| {r['avg_input_tokens']:.0f} | {r['cache_hit_rate']*100:.1f}% | {r['avg_output_tokens']:.1f} "
            f"| {r['wall_sec']:.1f} | {r['gpu_card_sec']:.1f} | {r['gpu_ms_per_op']:.2f} "
            f"| ${r['usd_per_1k_ops_base']:.5f} | ${r['total_usd_base']:.4f} | {r['kappa_workload_global']:.2f}× | {sal} |"
        )
    lines.append("")

    lines.append("### 7.2 单价敏感性与包租机会成本表（`USD / 1k ops`，全局均值）\n")
    lines.append("| 档位 | `$1.00/hr` | `$1.50/hr` (基准) | `$2.00/hr` | `$2.50/hr` | 机会成本 `u=0.50` | 机会成本 `u=0.25` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for tier in TIER_ORDER:
        r = cost_summary["by_tier"][tier]
        s = r["sensitivity_usd_per_1k"]
        o = r["opportunity_usd_per_1k"]
        lines.append(
            f"| `{tier}` | ${s['$1.00/hr']:.5f} | ${s['$1.50/hr']:.5f} | ${s['$2.00/hr']:.5f} | ${s['$2.50/hr']:.5f} "
            f"| ${o['u=0.50']:.5f} | ${o['u=0.25']:.5f} |"
        )
    lines.append("")

    lines.append("## 八、产物清单\n")
    for fname in [
        "dataset/manifest.json",
        "predictions_merged.parquet",
        "metrics_by_task_tier.csv",
        "utility_pareto.csv",
        "hypothesis_tests_ci.csv",
        "error_correlations.csv",
        "conditional_cascade_rates.csv",
        "esci_subtype_breakdown.csv",
        "cost_ledger.jsonl",
        "cost_summary.json",
        "cost_summary.csv",
        "REPORT.md",
    ]:
        lines.append(f"- `{fname}`")

    (run_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Evaluation & REPORT.md complete! Written to {run_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
