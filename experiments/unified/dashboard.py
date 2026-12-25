"""Compact, local, static HTML using only aggregate rows of the verified C report."""

import argparse
import csv
from pathlib import Path

from .common import encode, read
from .data import sha
from .protocol import COMPARE, MAIN

CELL = """case task pool source prior n k epsilon cap_s tune_cap_s plan_ms generated eligible tested
status outcome quality_status comparable selected baseline retained saved_s saving delta_ref_u
delta_gold_u delta_ref_norm delta_gold_norm best_tested_extension best_tested_baseline
best_tested_comparison opposite predicted_fail missing_estimate short_reserve"""
ARM = """program kind is_baseline met paths_met predicted_loss ref_loss spent_s tune_s
returned ref_u gold_u ref_norm gold_norm cpu_ms judged closed S1 S2 verify upgrade anchor
maps displaced has_scan_change has_direction_change saturated first_fill stops waves
calls_0 calls_1 calls_2 calls_3"""
SUMMARY = """tasks comparable win tie loss selected_issued baseline_issued selected_met_count
baseline_met_count reuse new_selection delta_ref_norm delta_gold_norm saving saved_s
ref_gold_reversals no_baseline unresolved selected_only baseline_only both_failed"""


def cast(value):
    if not value:
        return None
    if value in ("True", "False"):
        return value == "True"
    # Keep masks as strings, independent of Python's underscore notation.
    if "_" in value:
        return value
    try:
        v = float(value)
    except ValueError:
        return value
    return int(v) if v.is_integer() else round(v, 10)


def fields(row, names):
    return {k: cast(row[k]) for k in names.split()}


def build(root, out):
    meta = read(root / "report.json")

    def read_table(name):
        p = root / (name + ".csv")
        if sha(p) != meta["files"][p.name]:
            raise ValueError("report changed")
        with p.open() as f:
            yield from csv.DictReader(f)

    data = {}
    for r in read_table("cells"):
        t, q, p = r["task"], r["case"], r["pool"]
        group = data.setdefault(p, {}).setdefault(q, {})
        if t in group:
            raise ValueError("duplicate cell")
        group[t] = fields(r, CELL) | {"arms": []}
    for r in read_table("arms"):
        data[r["pool"]][r["case"]][r["task"]]["arms"].append(list(fields(r, ARM).values()))
    summaries = {}
    for r in read_table("summary"):
        summaries.setdefault(r["pool"], {}).setdefault(r["case"], {})[r["scope"]] = fields(
            r, SUMMARY
        )
    tasks = sorted(data["all"]["bal"])
    if len(tasks) != 27 or any(
        set(data[p][q.name]) != set(tasks)
        or any(len(x["arms"]) != x["tested"] for x in data[p][q.name].values())
        for p in COMPARE
        for q in MAIN
    ):
        raise ValueError("incomplete comparison")
    blob = {
        "data": data,
        "summaries": summaries,
        "fields": ARM.split(),
        "tasks": tasks,
        "lock": meta["test_lock"][:16],
        "paths": meta["test_paths"],
    }
    page = Path(__file__).with_name("dashboard.html").read_text()
    with out.open("x") as f:
        f.write(page.replace("__DATA__", encode(blob).replace("<", r"\u003c")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.root, args.out)
