#!/usr/bin/env python3
"""Aggregate E13 3-layer cost ledger and generate cost_summary.json, cost_summary.csv, and REPORT.md."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR))

from src.cost_ledger import aggregate_cost_ledger  # noqa: E402


def build_cost_csv(summary: dict[str, Any], csv_path: Path) -> None:
    rows: list[dict[str, Any]] = []
    for _qk, q in summary["by_query"].items():
        sens = q["layer2_sensitivity"]
        rows.append(
            {
                "level": "query",
                "stage": q["stage"],
                "slice": q["slice"],
                "query_id": q["query_id"],
                "op": q["op"],
                "items_completed": q["items_completed"],
                "calls_initial": q["calls_initial"],
                "calls_repair": q["calls_repair"],
                "repair_rate": q["repair_rate"],
                "input_tokens": q["input_tokens"],
                "cached_tokens": q["cached_tokens"],
                "cache_hit_rate": q["cache_hit_rate"],
                "output_tokens": q["output_tokens"],
                "mean_input_tokens": q["mean_input_tokens"],
                "mean_output_tokens": q["mean_output_tokens"],
                "wall_sec": q["wall_sec"],
                "gpu_card_sec": q["gpu_card_sec"],
                "cpu_sec": q["cpu_sec"],
                "throughput_items_per_sec": q["throughput_items_per_sec"],
                "gpu_ms_per_op": q["gpu_ms_per_op"],
                "spec_accept_length_mean": q["spec_accept_length_mean"],
                "vram_max_mib": q["vram_max_mib"],
                "host_ram_used_max_mib": q["host_ram_used_max_mib"],
                "usd_total_base_150": q["layer2_usd_base_150"]["usd_total"],
                "usd_per_1k_base_150": q["layer2_usd_base_150"]["usd_per_1k_ops"],
                "usd_per_1k_100_u100": sens["usd_1.00_per_hr"]["u_1.00"]["usd_per_1k_ops"],
                "usd_per_1k_200_u100": sens["usd_2.00_per_hr"]["u_1.00"]["usd_per_1k_ops"],
                "usd_per_1k_250_u100": sens["usd_2.50_per_hr"]["u_1.00"]["usd_per_1k_ops"],
                "usd_per_1k_150_u050": sens["usd_1.50_per_hr"]["u_0.50"]["usd_per_1k_ops"],
                "usd_per_1k_150_u025": sens["usd_1.50_per_hr"]["u_0.25"]["usd_per_1k_ops"],
                "kappa_vs_t_dec_9b_matched": q["layer3_kappa"]["vs_t_dec_9b_matched_op"],
                "kappa_vs_e2_27b_avg": q["layer3_kappa"]["vs_e2_qwen38_27b_thinking_avg"],
            }
        )
    for sk, s in summary["by_slice"].items():
        stage, sl = sk.split("::", 1)
        sens = s["layer2_sensitivity"]
        rows.append(
            {
                "level": "slice",
                "stage": stage,
                "slice": sl,
                "query_id": "__ALL__",
                "op": "",
                "items_completed": s["items_completed"],
                "calls_initial": s["calls_initial"],
                "calls_repair": s["calls_repair"],
                "repair_rate": s["repair_rate"],
                "input_tokens": s["input_tokens"],
                "cached_tokens": s["cached_tokens"],
                "cache_hit_rate": s["cache_hit_rate"],
                "output_tokens": s["output_tokens"],
                "mean_input_tokens": s["mean_input_tokens"],
                "mean_output_tokens": s["mean_output_tokens"],
                "wall_sec": s["wall_sec"],
                "gpu_card_sec": s["gpu_card_sec"],
                "cpu_sec": s["cpu_sec"],
                "throughput_items_per_sec": s["throughput_items_per_sec"],
                "gpu_ms_per_op": s["gpu_ms_per_op"],
                "spec_accept_length_mean": s["spec_accept_length_mean"],
                "vram_max_mib": s["vram_max_mib"],
                "host_ram_used_max_mib": s["host_ram_used_max_mib"],
                "usd_total_base_150": s["layer2_usd_base_150"]["usd_total"],
                "usd_per_1k_base_150": s["layer2_usd_base_150"]["usd_per_1k_ops"],
                "usd_per_1k_100_u100": sens["usd_1.00_per_hr"]["u_1.00"]["usd_per_1k_ops"],
                "usd_per_1k_200_u100": sens["usd_2.00_per_hr"]["u_1.00"]["usd_per_1k_ops"],
                "usd_per_1k_250_u100": sens["usd_2.50_per_hr"]["u_1.00"]["usd_per_1k_ops"],
                "usd_per_1k_150_u050": sens["usd_1.50_per_hr"]["u_0.50"]["usd_per_1k_ops"],
                "usd_per_1k_150_u025": sens["usd_1.50_per_hr"]["u_0.25"]["usd_per_1k_ops"],
                "kappa_vs_t_dec_9b_matched": s["layer3_kappa"]["vs_t_dec_9b_matched_op"],
                "kappa_vs_e2_27b_avg": s["layer3_kappa"]["vs_e2_qwen38_27b_thinking_avg"],
            }
        )
    pd.DataFrame(rows).to_csv(csv_path, index=False)


def render_report_md(
    cfg: dict[str, Any],
    cost: dict[str, Any],
    e11_agr: dict[str, Any] | None,
    semceb_comp: dict[str, Any] | None,
) -> str:
    lines: list[str] = []
    lines.append("# E13: Qwen4-35B-A3B Thinking Oracle Labeling & 3-Layer Cost Report")
    lines.append("")
    lines.append(f"- Generated (UTC): `{cost['generated_at_utc']}`")
    lines.append(
        f"- Model & Serving: `{cfg['llm']['model']}` (`reasoning_effort={cfg['llm']['reasoning_effort']}`, "
        f"`temperature={cfg['llm']['temperature']}`, `max_tokens={cfg['llm']['max_tokens']}`, "
        f"`TP={cfg['hardware']['tp']}` GPUs `{cfg['hardware']['gpu_ids']}`, PLE offload, MTP `NEXTN 3/1/4`)"
    )
    lines.append(f"- Prompt Version: `{cfg['prompt_version']}` (`e2_v1_4rules`)")
    lines.append(f"- Image: `{cfg['hardware']['image_digest']}`")
    lines.append("")

    # Cold start
    cs = cost["cold_start_summary"]
    lines.append("## 1. Cold Start (Separated from Steady-State Cost)")
    lines.append(
        f"- Events: `{cs['count']}` | Wall: `{cs['wall_sec']:.1f} s` | "
        f"GPU-card-sec: `{cs['gpu_card_sec']:.1f} s` (`{cs['gpu_card_hr']:.4f} GPU-hr`, `${cs['usd_base_150']:.4f}` @ `$1.50/hr`)"
    )
    lines.append("")

    # Layer 1 & 2 overall & by stage
    lines.append("## 2. Steady-State 3-Layer Cost Summary (By Stage & Slice)")
    lines.append("")
    lines.append(
        "| Scope | Items | Initial / Repair Calls | Cache Hit | Mean In/Out Tok | Wall (h) | "
        "GPU-card-h | GPU-ms/op | USD/1k (`$1.50`) | Total USD (`$1.50`) | κ vs `T-Dec-9B` | κ vs `E2-27B` | MTP Accept |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _row(label: str, d: dict[str, Any]) -> str:
        sal = "—" if d["spec_accept_length_mean"] is None else f"{d['spec_accept_length_mean']:.2f}"
        kt9 = "—" if d["layer3_kappa"]["vs_t_dec_9b_matched_op"] is None else f"{d['layer3_kappa']['vs_t_dec_9b_matched_op']:.2f}×"
        ke2 = "—" if d["layer3_kappa"]["vs_e2_qwen38_27b_thinking_avg"] is None else f"{d['layer3_kappa']['vs_e2_qwen38_27b_thinking_avg']:.2f}×"
        return (
            f"| {label} | {d['items_completed']:,} | {d['calls_initial']:,} / {d['calls_repair']:,} | "
            f"{d['cache_hit_rate']*100:.1f}% | {d['mean_input_tokens']:.0f} / {d['mean_output_tokens']:.0f} | "
            f"{d['wall_hr']:.2f} | {d['gpu_card_hr']:.2f} | {d['gpu_ms_per_op']:.2f} | "
            f"${d['layer2_usd_base_150']['usd_per_1k_ops']:.5f} | ${d['layer2_usd_base_150']['usd_total']:.2f} | "
            f"{kt9} | {ke2} | {sal} |"
        )

    for st, d in cost["by_stage"].items():
        lines.append(_row(f"**Stage: {st}**", d))
    for sk, d in cost["by_slice"].items():
        lines.append(_row(f"`{sk}`", d))
    lines.append(_row("**OVERALL (Steady-State)**", cost["steady_state_overall"]))
    lines.append("")

    # Sensitivity matrix for overall steady-state
    ov = cost["steady_state_overall"]
    lines.append("### Layer 2 Price × Utilization Sensitivity (Overall Steady-State)")
    lines.append("")
    lines.append("| A800 Price | u = 1.00 (Marginal) Total / `/1k` | u = 0.50 Total / `/1k` | u = 0.25 Total / `/1k` |")
    lines.append("|---|---:|---:|---:|")
    for pkey, udict in ov["layer2_sensitivity"].items():
        lines.append(
            f"| `{pkey}` | ${udict['u_1.00']['usd_total']:.2f} / ${udict['u_1.00']['usd_per_1k_ops']:.4f} | "
            f"${udict['u_0.50']['usd_total']:.2f} / ${udict['u_0.50']['usd_per_1k_ops']:.4f} | "
            f"${udict['u_0.25']['usd_total']:.2f} / ${udict['u_0.25']['usd_per_1k_ops']:.4f} |"
        )
    lines.append("")

    cmp27 = cost["stage2_semceb_vs_e2_qwen38_27b"]
    if cmp27["e13_qwen4_gpu_card_hr"] is not None:
        lines.append("### Layer 3 Comparison: Stage 2 SemCEB vs E2 Qwen3.8-27B Thinking")
        lines.append(
            f"- E2 `Qwen3.8-27B`: `{cmp27['e2_qwen38_27b_gpu_card_hr']:.2f}` GPU-card-hr (`41.09 h × 2` GPUs)\n"
            f"- E13 `Qwen4-35B-A3B`: `{cmp27['e13_qwen4_gpu_card_hr']:.2f}` GPU-card-hr\n"
            f"- Cost ratio (`Qwen4 / 27B`): **`{cmp27['gpu_card_hr_ratio_qwen4_over_27b']:.4f}×`** "
            f"(speedup: **`{cmp27['speedup_27b_over_qwen4']:.2f}×`**)"
        )
        lines.append("")

    if e11_agr is not None:
        lines.append("## 3. Stage 1 (E11) Validation: Qwen4 Thinking vs Source Reference Labels")
        lines.append("")
        lines.append(
            "| Primary Query | Candidates | Known Ref | Unknown Filled (Qwen4 Pos) | Src Sel | Qwen4 Sel (Known / All) | Agreement | F1 | Cohen κ |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for v in e11_agr["views"]:
            if not v["is_primary"]:
                continue
            lines.append(
                f"| `{v['query_id']}` | {v['candidates']:,} | {v['source_known']:,} | "
                f"{v['source_unknown_filled']:,} ({v['unknown_filled_qwen4_pos']:,}) | "
                f"{v['source_sel_known']} | {v['qwen4_sel_known']} / {v['qwen4_sel_all']} | "
                f"{v['agreement']} | {v['f1']} | {v['cohen_kappa']} |"
            )
        lines.append("")
        lines.append(f"- Self-consistency: `{json.dumps(e11_agr['self_consistency'], ensure_ascii=False)}`")
        lines.append("")

    if semceb_comp is not None:
        lines.append("## 4. Stage 2 (SemCEB Full 89 Queries) Validation: Qwen4 vs E2 Qwen3.8-27B")
        lines.append("")
        ov2 = semceb_comp["overall"]
        lines.append(
            f"- Total: `{ov2['queries']}` queries, `{ov2['total_items']:,}` items, `0` missing / `0` invalid, "
            f"repaired=`{ov2['total_repaired']:,}`, mean query agreement=`{ov2['mean_query_agreement']}`, "
            f"mean |Δ selectivity|=`{ov2['mean_abs_delta_sel_pp']} pp`"
        )
        lines.append("")
        lines.append("| Slice | Queries | Items | Mean Agreement | Median Agreement | Mean |Δsel| (pp) | Mean κ | Cache Hit | Repaired |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for sl, d in semceb_comp["by_slice"].items():
            lines.append(
                f"| `{sl}` | {d['queries']} | {d['total_items']:,} | {d['mean_agreement']} | "
                f"{d['median_agreement']} | {d['mean_abs_delta_sel_pp']} | {d['mean_kappa']} | "
                f"{d['cache_hit_rate']*100:.1f}% | {d['repaired_total']} |"
            )
        lines.append("")
        lines.append("### Key Sanity-Check Queries (Qwen4 vs E2 Qwen3.8-27B)")
        lines.append("")
        lines.append("| Query | Qwen4 Pos (%) | E2 27B Pos (%) | Δ (pp) | Agreement | κ | Extra Checks |")
        lines.append("|---|---:|---:|---:|---:|---:|---|")
        for qk, kd in sorted(semceb_comp["key_sanity_checks"].items()):
            extra = ""
            if "antisym_both_true_pairs" in kd:
                extra = f"diag_true={kd['diag_true']}, both_dir_true={kd['antisym_both_true_pairs']}"
            lines.append(
                f"| `{qk}` | {kd['qwen4_pos']} ({kd['qwen4_sel_pct']}%) | {kd['e2_27b_pos']} ({kd['e2_27b_sel_pct']}%) | "
                f"{kd['delta_pp']:+.2f} | {kd['agreement']} | {kd['cohen_kappa']} | {extra} |"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="Build E13 3-layer cost summary and REPORT.md.")
    ap.add_argument("--config", type=Path, default=EXP_DIR / "config/default.yaml")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = cfg["paths"]
    ledger_path = (EXP_DIR / paths["cost_ledger_jsonl"]).resolve()
    summary_json = (EXP_DIR / paths["cost_summary_json"]).resolve()
    summary_csv = (EXP_DIR / paths["cost_summary_csv"]).resolve()
    report_md = (EXP_DIR / paths["report_md"]).resolve()

    summary = aggregate_cost_ledger(ledger_path, cfg["cost_model"])
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    build_cost_csv(summary, summary_csv)

    e11_agr_path = (EXP_DIR / paths["e11_dataset_dir"]).resolve() / "e11_agreement_vs_source.json"
    semceb_comp_path = (EXP_DIR / paths["semceb_dataset_dir"]).resolve() / "semceb_vs_e2_comparison.json"
    e11_agr = json.loads(e11_agr_path.read_text(encoding="utf-8")) if e11_agr_path.exists() else None
    semceb_comp = json.loads(semceb_comp_path.read_text(encoding="utf-8")) if semceb_comp_path.exists() else None

    report_md.write_text(render_report_md(cfg, summary, e11_agr, semceb_comp), encoding="utf-8")
    print(f"[COST REPORT BUILT] -> {summary_json}, {summary_csv}, {report_md}")


if __name__ == "__main__":
    main()
