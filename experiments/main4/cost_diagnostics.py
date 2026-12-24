"""Descriptive CPU and card-time comparisons against the locked cal selection.

Read completed trials only. Neither process seconds nor replay wall time are
live query latency. No cost conversion is used for ranking or inference.
"""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import fmean, median

from system.layer2.acquisition.common import file_hash

from .analyze import paired, records
from .collect import write_json
from .grid import MAIN, OBJECTIVES, PRIMARY, SEEDS, TASKS, Cell, cells
from .replay import CHOICE, ROOT, bind


def dominates(delta_utility, delta_cpu, delta_gpu):
    # All deltas are treatment minus control. Never trade one resource for another.
    return (
        delta_utility >= 0
        and delta_cpu <= 0
        and delta_gpu <= 0
        and (delta_utility > 0 or delta_cpu < 0 or delta_gpu < 0)
    )


def measurements(run):
    if any(run["ledger"][k]["settled"] for k in ("part", "audit", "tune")):
        raise ValueError("diagnostic applies only to execution-only budgets")
    gpu = run["metrics"]["exec_cost"]
    if not isclose(gpu, run["ledger"]["exec"]["settled"], abs_tol=1e-9):
        raise ValueError("execution account mismatch")
    return {
        "cpu_s": run["cpu_seconds"],
        "gpu_s": gpu,
        "replay_wall_s": run["elapsed_seconds"],
        "offline_wall_s": run["wall_seconds_including_audit"] - run["elapsed_seconds"],
        "waves": run["n_waves"],
        "dispatched": run["audit"]["checks"]["dispatched"],
        "unfulfilled": len(run["unfulfilled"]),
        "overrun": bool(run["overruns"]),
        "reference": run["metrics"]["reference"]["utility"],
        "gold": run["metrics"]["gold"]["utility"],
    }


def compare(cell, observed, baseline):
    if baseline not in CHOICE["candidate_pool"]:
        raise ValueError("not a primary comparator")
    caps = {r["budgets"]["exec"] for a in (MAIN, baseline) for r in observed[a].values()}
    if len(caps) != 1 or any(set(observed[a]) != set(SEEDS) for a in (MAIN, baseline)):
        raise ValueError("unpaired seeds or budgets")
    row = {
        "task": cell.task,
        "source": TASKS[cell.task]["source"],
        "mult": cell.mult,
        "limit": cell.limit,
        "baseline": baseline,
        "budget_gpu_s": caps.pop(),
    }
    for prefix, arm in (("main", MAIN), ("baseline", baseline)):
        values = [measurements(observed[arm][seed]) for seed in SEEDS]
        row.update({f"{prefix}_{k}": fmean(v[k] for v in values) for k in values[0]})
    cpu = row["delta_cpu_s"] = row["main_cpu_s"] - row["baseline_cpu_s"]
    gpu = row["delta_gpu_s"] = row["main_gpu_s"] - row["baseline_gpu_s"]
    for target in ("reference", "gold"):
        pair = paired(cell, observed, baseline, target)
        delta = row[f"delta_{target}"] = pair["difference"]
        row[f"{target}_supply"] = pair["supply"]
        row[f"{target}_main_dominates"] = dominates(delta, cpu, gpu)
        row[f"{target}_baseline_dominates"] = dominates(-delta, -cpu, -gpu)
    return row


def summarize(rows):
    out = {
        "cells": len(rows),
        "main_cpu_above_gpu": sum(r["main_cpu_s"] > r["main_gpu_s"] for r in rows),
        "more_cpu": sum(r["delta_cpu_s"] > 0 for r in rows),
        "less_gpu": sum(r["delta_gpu_s"] < 0 for r in rows),
        "less_gpu_more_cpu": sum(r["delta_gpu_s"] < 0 < r["delta_cpu_s"] for r in rows),
    }
    for target in ("reference", "gold"):
        out[f"{target}_higher"] = sum(r[f"delta_{target}"] > 0 for r in rows)
        out[f"{target}_equal"] = sum(r[f"delta_{target}"] == 0 for r in rows)
        for arm in ("main", "baseline"):
            key = f"{target}_{arm}_dominates"
            out[key] = sum(r[key] for r in rows)
    for arm in ("main", "baseline", "delta"):
        for metric in ("cpu_s", "gpu_s"):
            key = f"{arm}_{metric}"
            out[f"median_{key}"] = median(r[key] for r in rows)
    return out


def run(root=ROOT, objective=PRIMARY):
    identity = bind(root)
    out = root / "analysis" / objective
    path = out / "paired.json"
    table = json.loads(path.read_text())
    locked = json.loads((root / f"selection-{objective}.json").read_text())
    if (
        table["identity"] != identity
        or table["objective"] != objective
        or locked["identity"] != identity
    ):
        raise ValueError("unmatched comparison")
    expected = {c for t in TASKS for c in cells(t, objective)}
    rows = []
    for block in table["grid"]:
        for pair in block["pairs"]["reference_candidate_pool"]:
            cell = Cell(pair["task"], block["mult"], block["limit"], objective)
            arm = locked["choices"][cell.key()]["candidate_pool"]
            if cell not in expected or pair["baseline"] != arm:
                raise ValueError("unexpected cell or changed selection")
            expected.remove(cell)
            row = compare(cell, records(root, cell, identity, (MAIN, arm)), arm)
            if row["delta_reference"] != pair["difference"]:
                raise ValueError("unmatched primary outcome")
            rows.append(row)
    if expected or not rows:
        raise ValueError("incomplete grid")
    tmp = out / "costs.csv.tmp"
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(out / "costs.csv")
    write_json(
        out / "costs.json",
        {
            "identity": identity,
            "objective": objective,
            "implementation": file_hash(Path(__file__)),
            "paired_sha256": file_hash(path),
            "csv_sha256": file_hash(out / "costs.csv"),
            "units": {
                "cpu_s": "engine process time including CPU replay, excluding offline audit",
                "gpu_s": "wave-surface estimated execution card-seconds",
                "replay_wall_s": "run_config wall time, no actual GPU wait",
                "offline_wall_s": "serialization, auditing, trace storage and evaluation",
            },
            "description": (
                "Five-seed means per task, budget and limit. Deltas are main minus the locked "
                "cal comparator. Dominance means no worse utility, CPU and GPU with at least "
                "one strict improvement. Counts include zero supply and failures. Timing "
                "differences are descriptive and may reflect noise, not live latency."
            ),
            "all": summarize(rows),
            "by_limit": [
                {"limit": k, **summarize([r for r in rows if r["limit"] == k])}
                for k in dict.fromkeys(r["limit"] for r in rows)
            ],
            "grid": [
                {
                    "mult": m,
                    "limit": k,
                    **summarize([r for r in rows if (r["mult"], r["limit"]) == (m, k)]),
                }
                for m, k in dict.fromkeys((r["mult"], r["limit"]) for r in rows)
            ],
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", choices=OBJECTIVES, default=PRIMARY)
    run(objective=ap.parse_args().objective)
