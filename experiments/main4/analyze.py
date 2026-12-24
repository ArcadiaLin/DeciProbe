"""Paired estimates for the primary Workload A comparison from audited results."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import product
from pathlib import Path
from statistics import fmean

from eval.stats import bh_with_ci, paired_cluster_bootstrap

from .collect import write_json
from .grid import BASELINES, GRID, MAIN, OBJECTIVES, PRIMARY, SEEDS, TASKS, WA, Cell
from .replay import ROOT, bind, load_record, result_path, selection

with Path("docs/designs/workload-matrix.csv").open(encoding="utf-8") as matrix:
    PROFILE = {r["id"]: (r["length_band"], r["density_band"]) for r in csv.DictReader(matrix)}


def stratify(rows):
    """Show task means within each nonempty cell and keep empty strata visible."""

    def summarize(group):
        positive = [r for r in group if r["supply"]]
        means = source_scores(group)
        return {
            "tasks": [r["task"] for r in group],
            "positive": len(positive),
            "sources": len(means),
            "candidates": sum(r["n"] for r in group),
            "D_macro": fmean(means.values()) if means else None,
            "task_macro": fmean(r["difference"] / r["supply"] for r in positive)
            if positive
            else None,
        }

    cohorts = defaultdict(list)
    ops = defaultdict(list)
    bands = list(product(("short", "medium", "long"), ("sparse", "middle", "dense")))
    grids = {name: {band: [] for band in bands} for name in ("design_profile", "actual_target")}
    for r in rows:
        task = r["task"]
        meta = TASKS[task]
        cohorts[meta["cohort"]].append(r)
        op = "self_join" if task in ("movie_same", "movie_opposite") else meta["op"]
        ops["two_table_join" if op == "join" else op].append(r)
        grids["design_profile"][PROFILE[task]].append(r)
        tokens, rate = r["median_s0_tokens"], r["M"] / r["n"]
        length = "short" if tokens < 200 else "medium" if tokens < 600 else "long"
        density = "sparse" if rate < 0.10 else "middle" if rate < 0.30 else "dense"
        grids["actual_target"][length, density].append(r)
    result = {
        "cohort": {k: summarize(v) for k, v in cohorts.items()},
        "operator": {k: summarize(v) for k, v in ops.items()},
    }
    for name, grid in grids.items():
        stats = {"_".join(k): summarize(v) for k, v in grid.items()}
        nonempty = [s["task_macro"] for s in stats.values() if s["positive"]]
        result[name] = {"cells": stats, "nine_cell_macro": fmean(nonempty) if nonempty else None}
    return result


def source_scores(rows, *, merge=False):
    by_source = defaultdict(list)
    for r in rows:
        if not r["supply"]:
            continue
        source = r["source"]
        if merge and source in ("dblp_scholar", "amazon_google"):
            source = "deepmatcher"
        by_source[source].append(r["difference"] / r["supply"])
    return {s: fmean(by_source[s]) for s in sorted(by_source)}


def paired(cell, observed, baseline, target, *, treatment=MAIN):
    scores = []
    for seed in SEEDS:
        a, b = (observed[arm][seed]["metrics"][target] for arm in (treatment, baseline))
        if (
            a["satisfiable_quota"] != b["satisfiable_quota"]
            or a["n_labeled"] != b["n_labeled"]
            or a["M"] != b["M"]
        ):
            raise ValueError("target mismatch")
        scores.append((a["utility"] - b["utility"], a["satisfiable_quota"], a["n_labeled"]))
    diffs, supply, n = zip(*scores, strict=True)
    if len(set(supply)) != 1 or len(set(n)) != 1:
        raise ValueError("target changed across seeds")
    return {
        "task": cell.task,
        "source": TASKS[cell.task]["source"],
        "baseline": baseline,
        "treatment": treatment,
        "M": a["M"],
        "median_s0_tokens": observed[treatment][seed]["median_s0_tokens"],
        "difference": fmean(diffs),
        "seed_differences": diffs,
        "supply": supply[0],
        "n": n[0],
    }


def aggregate(rows):
    src = source_scores(rows)
    merged = source_scores(rows, merge=True)
    positive = [r for r in rows if r["supply"]]
    return {
        "sources": src,
        "n_sources": len(src),
        "n_tasks": len(rows),
        "n_candidates": sum(r["n"] for r in rows),
        "candidate_weighted": sum(r["n"] * r["difference"] / r["supply"] for r in positive)
        / sum(r["n"] for r in positive)
        if positive
        else None,
        "D_macro": fmean(src.values()) if src else None,
        "task_macro": fmean(r["difference"] / r["supply"] for r in positive) if positive else None,
        "merged_deepmatcher": fmean(merged.values()) if merged else None,
        "without_biodex": fmean(v for k, v in src.items() if k != "biodex")
        if src.keys() - {"biodex"}
        else None,
        "per_candidate": sum(r["difference"] for r in rows) / sum(r["n"] for r in rows),
        "zero_supply": [r["task"] for r in rows if not r["supply"]],
        "leave_one_source_out": {
            k: fmean(v for s, v in src.items() if s != k) for k in src if len(src) > 1
        },
    }


def interval(scores):
    if not scores:
        raise ValueError("no sources with positive supply")
    return paired_cluster_bootstrap(
        list(scores),
        list(scores.values()),
        [0] * len(scores),
        n_boot=GRID["seeds"]["bootstrap_replicates"],
        seed=GRID["seeds"]["bootstrap_seed"],
    )


def f1(metrics, *, official=False):
    denominator = metrics["n_returned"] + metrics["satisfiable_quota" if official else "M"]
    return 2 * metrics["tp"] / denominator if denominator else None


def records(root, cell, identity, arms=(MAIN, *BASELINES)):
    observed = {}
    catalogs = set()
    for arm in arms:
        observed[arm] = {}
        for seed in SEEDS:
            row = load_record(result_path(root, cell, "test", arm, seed), identity)
            if (
                (row["split"], row["cell"], row["arm"], row["seed"])
                != ("test", asdict(cell), arm, seed)
                or row["metrics"]["reference_coverage"] != 1
                or not row["metrics"]["context_overflow_clean"]
                or row["metrics"]["gold"]["n_labeled"] != row["n_candidates"]
            ):
                raise ValueError("test trajectory mismatch")
            catalogs.add(row["catalog"])
            observed[arm][seed] = row
    if len(catalogs) != 1:
        raise ValueError("unpaired catalogs")
    return observed


def describe(cell, observed):
    official = next(
        (
            q
            for q, spec in WA["sembench_official_queries"].items()
            if (spec["task_id"], spec["limit"]) == (cell.task, cell.limit)
        ),
        None,
    )
    summary = {}
    for arm, results in observed.items():
        runs = list(results.values())
        metrics = [r["metrics"] for r in runs]
        scores = {
            label: {
                k: fmean(m[label][k] for m in metrics)
                for k in (
                    "M",
                    "satisfiable_quota",
                    "utility",
                    "tp",
                    "fp",
                    "shortfall",
                    "n_returned",
                )
            }
            for label in ("reference", "gold")
        }
        for label, score in scores.items():
            for k in ("precision", "recall"):
                vals = [m[label][k] for m in metrics]
                score[k] = fmean(vals) if None not in vals else None
            values = [f1(m[label]) for m in metrics]
            score["f1"] = fmean(values) if None not in values else None
        if official:
            scores[official] = fmean(f1(m["gold"], official=True) for m in metrics)

        def mean_totals(dicts):
            keys = sorted(set().union(*(d.keys() for d in dicts)))
            return {k: fmean(d.get(k, 0) for d in dicts) for k in keys}

        def structure_net(r):
            # Nominal same-tier direct equivalent for executed reductions.
            # Verification and extra probe costs are both charged.
            equiv = sum(v["direct_equiv"] for v in r["stats"]["structs"].values())
            charges = sum(
                r["by_purpose"].get(k, 0) for k in ("group", "verify", "probe_group", "probe_pair")
            )
            return equiv - charges

        summary[arm] = {
            **scores,
            "stop_reasons": dict(Counter(r["stop_reason"] for r in runs)),
            "n_with_overruns": sum(bool(r["overruns"]) for r in runs),
            "n_with_unfulfilled": sum(bool(r["unfulfilled"]) for r in runs),
            "n_with_unverified": sum(r["n_unverified"] > 0 for r in runs),
            "mean_exec_gpu_s": fmean(m["exec_cost"] for m in metrics),
            "mean_cpu_s": fmean(r["cpu_seconds"] for r in runs),
            "mean_wall_s": fmean(r["wall_seconds_including_audit"] for r in runs),
            "mean_cost_by_unit": mean_totals([m["cost_by_unit"] for m in metrics]),
            "units": dict(runs[0]["budgets"]["units"]),
            "mean_ledger": mean_totals(
                [{k: v["settled"] for k, v in r["ledger"].items()} for r in runs]
            ),
            "mean_by_purpose": mean_totals([r["by_purpose"] for r in runs]),
            "mean_structure_net_vs_nominal_gpu_s": fmean(structure_net(r) for r in runs),
            "mean_unfulfilled": fmean(len(r["unfulfilled"]) for r in runs),
            "mean_required_verifications": fmean(
                r["audit"]["checks"]["required_verifications"] for r in runs
            ),
            "n_with_audit_warnings": sum(bool(r["audit"]["warnings"]) for r in runs),
            "n_with_upgrades": sum(r["by_purpose"].get("upgrade", 0) > 0 for r in runs),
            "n_with_groups": sum(r["by_purpose"].get("group", 0) > 0 for r in runs),
            "n_with_full_paid_view": sum(
                any(m["scope"] == "full" for m in r["stats"]["materializations"]) for r in runs
            ),
            "chosen_schemes": dict(Counter(r["stats"]["scheme"] for r in runs)),
            "predicted_floor_met": [m["predicted_floor_met"] for m in metrics],
            "realized_floor_met": [m["realized_floor_met"] for m in metrics],
            "trace_bytes": sum(r["trace_bytes"] for r in runs),
        }
    return summary


def analyze(root=ROOT, objective=PRIMARY):
    identity = bind(root)
    pre = json.loads((root / f"selection-{objective}.json").read_text())
    if pre["identity"] != identity:
        raise ValueError("selection from different run")
    out = root / "analysis" / objective
    table = []
    intervals = []
    for mult, limit in product(
        GRID["budget_multipliers"]["primary_6"], GRID["limits"]["primary_3"]
    ):
        comparisons = defaultdict(list)
        for task in TASKS:
            cell = Cell(task, mult, limit, objective)
            chosen = pre["choices"][cell.key()]
            if chosen != selection(root, cell, identity):
                raise ValueError("cal selection mismatch")
            observed = records(root, cell, identity)
            for target in ("reference", "gold"):
                for pool, arm in chosen.items():
                    comparisons[f"{target}_{pool}"].append(paired(cell, observed, arm, target))
                for arm in BASELINES:
                    comparisons[f"{target}_{arm}"].append(paired(cell, observed, arm, target))
            ref = observed[MAIN][SEEDS[0]]["metrics"]
            write_json(
                out / f"{task}-b{mult}_k{limit}.json",
                {
                    "identity": identity,
                    "selection": chosen,
                    "arms": describe(cell, observed),
                    "reference_vs_gold": ref["reference_vs_gold"],
                    "reference_exhaustive_vs_gold": ref["reference_exhaustive_vs_gold"],
                },
            )
        stats = {k: aggregate(rows) for k, rows in comparisons.items()}
        for key in ("reference_candidate_pool", "gold_candidate_pool"):
            stats[key]["subtables"] = stratify(comparisons[key])
        iv = interval(stats["reference_candidate_pool"]["sources"])
        intervals.append(iv)
        table.append(
            {
                "mult": mult,
                "limit": limit,
                "estimates": stats,
                "pairs": dict(comparisons),
                "reference_primary_interval": asdict(iv),
            }
        )
    for row, passed in zip(table, bh_with_ci(intervals), strict=True):
        row["bh_and_ci"] = passed
    write_json(
        out / "paired.json",
        {
            "identity": identity,
            "objective": objective,
            "family": "reference, main vs cal-selected 13-arm baseline, 6 budgets x 3 limits",
            "alpha": 0.05,
            "grid": table,
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", choices=OBJECTIVES, default=PRIMARY)
    analyze(objective=ap.parse_args().objective)
