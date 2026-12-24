"""Export the frozen test contrasts, uncertainty and costs in paper-readable tables."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from system.layer2.acquisition.common import file_hash

from .collect import write_json
from .grid import BASELINES, GRID, MAIN, OBJECTIVES, PRIMARY, SEEDS, TASKS, WA, WAVES
from .replay import ROOT, bind


def csv_table(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def primary_rows(doc):
    required = {
        (mult, limit)
        for mult in GRID["budget_multipliers"]["primary_6"]
        for limit in GRID["limits"]["primary_3"]
    }
    rows, sources = [], []
    for block in sorted(doc["grid"], key=lambda b: (b["limit"] or 0, b["mult"])):
        key = block["mult"], block["limit"]
        if key not in required:
            raise ValueError("unexpected or duplicate budget / limit")
        required.remove(key)
        est = block["estimates"]
        iv = block["reference_primary_interval"]
        row = {"limit": key[1], "mult": key[0]}
        for target in ("reference", "gold"):
            stats = est[f"{target}_candidate_pool"]
            if (
                stats["n_tasks"] != len(TASKS)
                or stats["n_candidates"] != WA["total_test_candidates"]
            ):
                raise ValueError("incomplete primary population")
            row[target] = stats["D_macro"]
            for source, value in stats["sources"].items():
                sources.append(
                    {
                        "limit": key[1],
                        "mult": key[0],
                        "target": target,
                        "source": source,
                        "difference": value,
                    }
                )
            for field in (
                "n_sources",
                "task_macro",
                "candidate_weighted",
                "without_biodex",
                "merged_deepmatcher",
                "per_candidate",
            ):
                row[f"{target}_{field}"] = stats[field]
            for family in ("operator", "cohort"):
                for level, sub in stats["subtables"][family].items():
                    row[f"{target}_{level}"] = sub["D_macro"]
            for profile in ("design_profile", "actual_target"):
                row[f"{target}_{profile}"] = stats["subtables"][profile]["nine_cell_macro"]
            for arm in (*BASELINES, "secondary_all_deployable_pool"):
                row[f"{target}_{arm}"] = est[f"{target}_{arm}"]["D_macro"]
        row.update(low=iv["low"], high=iv["high"], bootstrap_p=iv["p"], bh_ci=block["bh_and_ci"])
        rows.append(row)
    if required:
        raise ValueError("incomplete budget / limit grid")
    return rows, sources


def markdown(objective, rows, costs, accounting, counts):
    grid = GRID["seeds"]
    lines = [
        f"# Main4 Workload A · {objective}",
        "",
        "## 默认 DeciProbe 与逐项执行的配对差",
        "",
        (
            "主对照按任务、预算、名额和效用权重在独立 cal 切分上从 13 个逐项方案中预选。"
            "表中另列随机顺序 0.8B 单档逐项扫描。1× 为同一候选域 0.8B 在批量 32 下逐项全扫的估算卡秒。"
            "两边的卡秒上限相同，实耗可不同。"
        ),
        "",
        (
            f"每题先取 {len(SEEDS)} 个配对种子的平均效用差，除以该目标的可满足名额，再按来源内正供给任务和"
            "正供给来源依次等权平均。正值有利于 DeciProbe，数值为绝对差。9B 逐项参考和外部标签分别计算。"
            "BioDEX 使用部分词表监督，CSV 另列剔除它后的差值。"
        ),
        "",
        (
            f"仅对主对照的 18 格参考差执行来源聚簇重采样（{grid['bootstrap_replicates']:,} 次）和"
            " BH 校正。通过要求 FDR ≤ 0.05 且 95% 区间排除零。其余列为描述性估计。"
        ),
        "",
        "| 名额 | 预算 | 参考差 | 95% 区间 | 通过 | 外部差 | 对 0.8B 参考差 | 对 0.8B 外部差 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['limit'] or '全量'} | {r['mult']:.2f}× | {r['reference']:+.4f} | "
            f"[{r['low']:+.4f}, {r['high']:+.4f}] | {'是' if r['bh_ci'] else '否'} | "
            f"{r['gold']:+.4f} | {r['reference_fixed_0p8b']:+.4f} | {r['gold_fixed_0p8b']:+.4f} |"
        )
    lines.extend(
        [
            "",
            "## 成本与审计",
            "",
            (
                "下表先在任务格内对种子取均值，再按名额对任务格取中位数或计数。"
                "CPU 是引擎进程时间，含初始化和回放，不含事后审计及写盘。GPU 来自批量成本曲面。"
                "这些时间不能直接解释为实机端到端延迟。支配要求参考效用、CPU 和 GPU 均不差且至少一项更好，"
                "未对计时噪声做显著性检验。"
            ),
            "",
            "| 名额 | 格数 | CPU 差中位数（秒） | GPU 差中位数（卡秒） | 省卡格 | 主方案支配 | 对照支配 |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in costs["by_limit"]:
        lines.append(
            f"| {r['limit'] or '全量'} | {r['cells']} | {r['median_delta_cpu_s']:+.4f} | "
            f"{r['median_delta_gpu_s']:+.4f} | {r['less_gpu']} | "
            f"{r['reference_main_dominates']} | {r['reference_baseline_dominates']} |"
        )
    lines.extend(
        [
            "",
            (
                f"test 共审计 {accounting['audited']:,} 条，{accounting['runs_with_overruns']} 条超支，"
                f"{counts['unfinished']} 条有未履约核验，共 {accounting['unfulfilled']} 项。全部保留。"
            ),
            "",
            (
                "完整数据见 [分格结果](primary.csv)、[来源差值](sources.csv)、[逐题成本](costs.csv)、"
                "[Movie 官方口径 F1](movie.csv) 和 [配对原始结果](paired.json)。"
            ),
        ]
    )
    return "\n".join(lines) + "\n"


def run(root=ROOT, objective=PRIMARY):
    identity = bind(root)
    out = root / "analysis" / objective
    checksums = {}

    def read(path):
        doc = json.loads(path.read_text())
        if doc["identity"] != identity or doc.get("objective", objective) != objective:
            raise ValueError(f"mismatched report input {path}")
        checksums[str(path.relative_to(root))] = file_hash(path)
        return doc

    stage = read(root / "stages" / f"primary-test-{objective}-{WAVES}.json")
    costs = read(out / "costs.json")
    if (
        costs["paired_sha256"] != file_hash(out / "paired.json")
        or costs["csv_sha256"] != file_hash(out / "costs.csv")
        or stage["completed"] != stage["accounting"]["audited"]
        or stage["completed"] != len(TASKS) * 18 * len(SEEDS) * (1 + len(BASELINES))
    ):
        raise ValueError("incomplete stage or inconsistent cost files")
    rows, sources = primary_rows(read(out / "paired.json"))
    counts = Counter()
    movie = []
    for row in rows:
        m, k = row["mult"], row["limit"]
        for task in TASKS:
            doc = read(out / f"{task}-b{m}_k{k}.json")
            selected = doc["selection"]["candidate_pool"]
            for result in doc["arms"].values():
                counts["unfinished"] += result["n_with_unfulfilled"]
                counts["overruns"] += result["n_with_overruns"]
            for q, spec in WA["sembench_official_queries"].items():
                if (task, k) == (spec["task_id"], spec["limit"]):
                    arms = doc["arms"]
                    movie.append(
                        {
                            "query": q,
                            "task": task,
                            "limit": k,
                            "mult": m,
                            "baseline": selected,
                            "main_f1": arms[MAIN][q],
                            "baseline_f1": arms[selected][q],
                        }
                    )
    if counts["overruns"] != stage["accounting"]["runs_with_overruns"]:
        raise ValueError("inconsistent overrun accounting")
    for filename, data in (("primary", rows), ("sources", sources), ("movie", movie)):
        csv_table(out / f"{filename}.csv", data)
    rendered = markdown(objective, rows, costs, stage["accounting"], counts)
    (out / "primary.md").write_text(rendered, encoding="utf-8")
    write_json(
        out / "primary-files.json",
        {
            "identity": identity,
            "implementation": file_hash(Path(__file__)),
            "inputs": checksums,
            "outputs": {
                name: file_hash(out / name)
                for name in ("primary.csv", "sources.csv", "movie.csv", "primary.md")
            },
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", choices=OBJECTIVES, default=PRIMARY)
    run(objective=ap.parse_args().objective)
