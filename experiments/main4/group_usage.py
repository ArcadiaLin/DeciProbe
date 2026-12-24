"""Count non-probe reductions, probes and follow-up S0s in audited primary trials."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from system.layer2.acquisition.common import file_hash
from system.layer2.acquisition.snapshot import Snapshot

from .collect import write_json
from .grid import MAIN, PRIMARY, SEEDS, TASKS, WA, WAVES, cells
from .primary_report import csv_table
from .replay import ROOT, bind, load_record, result_path
from .traces import TraceIndex, trace_read

ARMS = (MAIN, "probe_then_freeze_w3")


def request_counts(waves):
    counts = Counter()
    touched = set()
    for wave in waves:
        for rq, res in zip(wave.get("requests", []), wave.get("results", []), strict=True):
            kind, purpose = rq["kind"], rq["purpose"]
            counts["dispatched"] += 1
            if kind == "S0":
                if purpose in ("verify", "probe_pair"):
                    counts[purpose] += 1
                continue
            if kind not in ("S1", "S2") or purpose != ("probe_group" if rq["extra"] else "group"):
                raise ValueError("unexpected main-table group")
            counts[purpose] += 1
            counts[f"{purpose}_{kind}"] += 1
            if purpose == "probe_group":
                continue
            gate = res["gate"]
            counts[f"{kind}_{gate['branch']}"] += 1
            counts["fresh"] += len(rq["fresh"])
            touched.update(rq["members"][j] for j in rq["fresh"])
            counts["required"] += len(gate["verify"])
    counts["distinct_members"] = len(touched)
    return counts


def task_rows(args):
    root, identity, task = args
    index = None
    rows = []
    for cell in cells(task):
        for arm in ARMS:
            for seed in SEEDS:
                path = result_path(root, cell, "test", arm, seed)
                row = load_record(path, identity)
                if (row["cell"], row["split"], row["arm"], row["seed"]) != (
                    asdict(cell),
                    "test",
                    arm,
                    seed,
                ):
                    raise ValueError("mismatched group trial")
                checks = row["audit"]["checks"]
                stats = row["stats"]["structs"]
                charges = row["by_purpose"]
                counts = Counter(dispatched=checks["dispatched"])
                if stats or charges.keys() & {"group", "probe_group", "probe_pair", "verify"}:
                    if index is None:
                        index = TraceIndex(Snapshot(WA["snapshot"]).bundle(task, "test"))
                    doc = trace_read(path.with_suffix(".trace"), index)
                    counts = request_counts(doc["waves"])
                if (counts["dispatched"], counts["required"]) != (
                    checks["dispatched"],
                    checks["required_verifications"],
                ):
                    raise ValueError("dispatch / audit count mismatch")
                for kind in ("S1", "S2"):
                    summaries = [v for k, v in stats.items() if k.split("|")[1] == kind]
                    used = sum(v["n_groups"] - v["paired_n"] for v in summaries)
                    resolved = sum(v["paired_n"] for v in summaries)
                    if counts[f"group_{kind}"] != used or counts[f"probe_group_{kind}"] < resolved:
                        raise ValueError("inconsistent reduction counts")
                    counts["resolved_probes"] += resolved
                counts.update(
                    trajectories=1,
                    candidates=row["n_candidates"],
                    runs_with_reductions=int(counts["group"] > 0),
                    runs_with_S1=int(counts["group_S1"] > 0),
                    runs_with_S2=int(counts["group_S2"] > 0),
                    runs_with_probes=int(counts["probe_group"] > 0),
                    probe_only=int(counts["probe_group"] > 0 and not counts["group"]),
                    unfulfilled=len(row["unfulfilled"]),
                    execution_gpu_s=row["metrics"]["exec_cost"],
                    nominal_direct_gpu_s=sum(v["direct_equiv"] for v in stats.values()),
                )
                for purpose in ("group", "probe_group", "probe_pair", "verify"):
                    counts[f"{purpose}_gpu_s"] = charges.get(purpose, 0)
                rows.append((arm, cell.limit, cell.mult, seed, counts))
    return task, rows


def run(root=ROOT, jobs=2):
    identity = bind(root)
    stage = json.loads((root / "stages" / f"primary-test-{PRIMARY}-{WAVES}.json").read_text())
    if stage["identity"] != identity or stage["accounting"]["audited"] != 36450:
        raise ValueError("incomplete primary analysis")
    totals = defaultdict(Counter)
    by_limit = defaultdict(Counter)
    by_task = defaultdict(Counter)
    active_cells = defaultdict(set)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for task, rows in pool.map(task_rows, ((root, identity, t) for t in TASKS)):
            for arm, limit, mult, seed, counts in rows:
                totals[arm].update(counts)
                by_limit[arm, limit].update(counts)
                by_task[arm, task, limit].update(counts)
                if counts["group"]:
                    active_cells[arm].add((task, limit, mult))
    fields = sorted(set().union(*totals.values()))
    table = [
        {"arm": arm, "task": t, "limit": k, **{key: vals[key] for key in fields}}
        for (arm, t, k), vals in by_task.items()
    ]
    out = root / "analysis" / PRIMARY
    csv_table(out / "reductions.csv", table)
    write_json(
        out / "reductions.json",
        {
            "identity": identity,
            "implementation": file_hash(Path(__file__)),
            "csv_sha256": file_hash(out / "reductions.csv"),
            "description": (
                "Test only. Group excludes probes. Distinct fresh members deduplicated within each "
                "trial only. Trigger counts use all five seeds, including outcomes with unmet "
                "obligations. Nominal same-tier charges are not counterfactual utility or latency."
            ),
            "arms": {
                arm: {
                    "total": totals[arm],
                    "active_cells": len(active_cells[arm]),
                    "active_tasks": sorted({t for t, _, _ in active_cells[arm]}),
                    "by_limit": [{"limit": k, **v} for (a, k), v in by_limit.items() if a == arm],
                }
                for arm in ARMS
            },
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    run(jobs=ap.parse_args().jobs)
