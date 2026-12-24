"""Paired Main4 supplement. A/D/B can be reported before the core C stage ends."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import fmean

from eval.stats import bh_with_ci
from system.layer2.acquisition.common import digest, file_hash

from . import adaptive_pointwise as b
from . import analyze, replay
from .collect import log, write_json
from .cost_diagnostics import measurements
from .grid import GRID, MAIN, PRIMARY, SEEDS, TASKS, WAVES, cells
from .primary_report import csv_table

FIXED = b.PLAN["comparisons"]["C"]
TARGETS = ("reference", "gold")
CONTRASTS = ("D-B", "D-A", "B-A", "B_A-A", "B-B_A")
INTERACTION = "(D-B)-(C-A)"


def read(path):
    return json.loads(path.read_text())


def require_stage(path, identity, count, arms):
    stage = read(path)
    if (
        stage["identity"] != identity
        or stage["objective"] != PRIMARY
        or stage["backend"] != WAVES
        or stage["expected"] != count
        or stage["completed"] != count
        or stage["accounting"]["audited"] != count
        or not set(arms) <= set(stage["arms"])
    ):
        raise ValueError(f"invalid or incomplete stage {path}")
    return stage


def validated_selections(root, with_core):
    identity = b.bind(root)
    parent = b.PLAN["primary_identity"]
    require_stage(
        replay.ROOT / "stages" / f"primary-test-{PRIMARY}-{WAVES}.json",
        parent,
        36450,
        (MAIN, *b.POOL),
    )
    if with_core:
        require_stage(
            replay.ROOT / "stages" / f"core-test-{PRIMARY}-{WAVES}.json", parent, 31590, (FIXED,)
        )
    stages = {
        split: require_stage(root / "stages" / f"{split}.json", identity, b.EXPECTED, b.ARMS)
        for split in ("cal", "test")
    }
    a = read(replay.ROOT / f"selection-{PRIMARY}.json")
    adaptive = read(root / f"selection-{PRIMARY}.json")
    if (
        a["identity"] != parent
        or adaptive["identity"] != identity
        or any(v["split"] != s for s, v in stages.items())
        or stages["test"]["cal_selection_digest"] != digest(adaptive)
    ):
        raise ValueError("cal preselection mismatch")
    for t in TASKS:
        for c in cells(t):
            if a["choices"][c.key()] != replay.selection(replay.ROOT, c, parent) or adaptive[
                "choices"
            ][c.key()] != b.selection(root, c, identity):
                raise ValueError("cal ranking changed")
    return a, adaptive, stages


def compare(cell, arms):
    """Take seed-paired differences and keep raw scores for zero supply."""
    expected = {"A", "B", "B_A", "D"}
    with_core = "C" in arms
    if with_core:
        expected.add("C")
    if set(arms) != expected or any(set(obs) != set(SEEDS) for obs in arms.values()):
        raise ValueError("unpaired treatment or seed")
    runs = [r for obs in arms.values() for r in obs.values()]
    if len({(r["catalog"], digest(r["budgets"]), r["n_candidates"]) for r in runs}) != 1:
        raise ValueError("unpaired catalog, resource cap or domain")
    # S0 prompt lengths are a property of the common input bundle. B's
    # compact summaries omit the median, which analyze.paired uses as a
    # task descriptor. Attach it only to the offline comparison views.
    median_tokens = arms["D"][SEEDS[0]]["median_s0_tokens"]
    if any(r.get("median_s0_tokens", median_tokens) != median_tokens for r in runs):
        raise ValueError("inconsistent reference request lengths")
    arms = {
        name: {s: {"median_s0_tokens": median_tokens} | r for s, r in obs.items()}
        for name, obs in arms.items()
    }
    names = {k: obs[SEEDS[0]]["arm"] for k, obs in arms.items()}
    if (
        names["A"] not in b.POOL
        or names["D"] != MAIN
        or names["B"] not in b.ARMS
        or b.ARMS[names["B_A"]] != names["A"]
        or (with_core and names["C"] != FIXED)
        or any(r["arm"] != names[k] for k, obs in arms.items() for r in obs.values())
    ):
        raise ValueError("unexpected arm identity")
    info = {
        "task": cell.task,
        "source": TASKS[cell.task]["source"],
        "mult": cell.mult,
        "limit": cell.limit,
        "cap": runs[0]["budgets"]["exec"],
        "A_arm": names["A"],
        "B_arm": names["B"],
        "reselected": b.ARMS[names["B"]] != names["A"],
    }
    for key, obs in arms.items():
        values = [measurements(obs[s]) for s in SEEDS]
        for field in values[0]:
            info[f"{key}_{field}"] = fmean(v[field] for v in values)
        info[f"{key}_coverage"] = fmean(
            r["stats"].get("n_judged", 0) / r["n_candidates"] for r in obs.values()
        )
        for target in TARGETS:
            for field in ("tp", "fp", "n_returned"):
                info[f"{key}_{target}_{field}"] = fmean(
                    r["metrics"][target][field] for r in obs.values()
                )
    out = {}
    for target in TARGETS:
        scores = {}
        for label in CONTRASTS + (("C-A", "D-C") if with_core else ()):
            x, y = label.split("-")
            scores[label] = analyze.paired(cell, arms, y, target, treatment=x)
        if with_core:
            diff = tuple(
                x - y
                for x, y in zip(
                    scores["D-B"]["seed_differences"],
                    scores["C-A"]["seed_differences"],
                    strict=True,
                )
            )
            scores[INTERACTION] = scores["D-B"] | {
                "treatment": "D-B",
                "baseline": "C-A",
                "difference": fmean(diff),
                "seed_differences": diff,
            }
        for i in range(len(SEEDS)):
            d = {k: v["seed_differences"][i] for k, v in scores.items()}
            if (
                d["D-B"] != d["D-A"] - d["B-A"]
                or d["B-A"] != d["B_A-A"] + d["B-B_A"]
                or (with_core and d[INTERACTION] != d["D-C"] - d["B-A"])
            ):
                raise ValueError("inconsistent paired decomposition")
        out[target] = scores
        info[f"{target}_supply"] = scores["D-B"]["supply"]
    return out, info


def aggregate_grid(groups):
    rows, details, intervals = [], [], []
    for limit in GRID["limits"]["primary_3"]:
        for mult in GRID["budget_multipliers"]["primary_6"]:
            comparisons = groups[mult, limit]
            if not comparisons or any(
                len(v) != len(TASKS) or {r["task"] for r in v} != set(TASKS)
                for v in comparisons.values()
            ):
                raise ValueError("missing task or repeated task in comparison")
            stats = {k: analyze.aggregate(v) for k, v in comparisons.items()}
            iv = analyze.interval(stats["reference_D-B"]["sources"])
            intervals.append(iv)
            row = {"limit": limit, "mult": mult}
            row.update({k: v["D_macro"] for k, v in stats.items()})
            row.update(low=iv.low, high=iv.high, bootstrap_p=iv.p)
            rows.append(row)
            details.append({"estimates": stats, "pairs": dict(comparisons)})
    if len(groups) != len(rows) or len(rows) != 18:
        raise ValueError("wrong BH family")
    for row, passed in zip(
        rows, bh_with_ci(intervals, alpha=b.PLAN["inference"]["bh_fdr"]), strict=True
    ):
        row["bh_ci"] = passed
    return rows, details


def report(root=b.ROOT, *, with_core=False):
    a, adaptive, stages = validated_selections(root, with_core)
    groups = defaultdict(lambda: defaultdict(list))
    tasks = []
    widths = Counter()
    provenance = {}
    for task in TASKS:
        for c in cells(task):
            fixed_arm = a["choices"][c.key()]["candidate_pool"]
            adaptive_arm = adaptive["choices"][c.key()]
            other = (MAIN, fixed_arm, FIXED) if with_core else (MAIN, fixed_arm)
            primary = analyze.records(replay.ROOT, c, a["identity"], other)
            results = analyze.records(root, c, adaptive["identity"], tuple(b.ARMS))
            arms = {
                "D": primary[MAIN],
                "A": primary[fixed_arm],
                "B": results[adaptive_arm],
                "B_A": results[f"adaptive_{fixed_arm}"],
            }
            if with_core:
                arms["C"] = primary[FIXED]
            for row in arms["B"].values():
                widths.update(row["requested_widths"])
            pairs, info = compare(c, arms)
            tasks.append(info)
            for target, values in pairs.items():
                for name, scores in values.items():
                    groups[c.mult, c.limit][f"{target}_{name}"].append(scores)
            provenance[c.key()] = digest(
                {
                    arm: [rows[s]["trace_sha256"] for s in SEEDS]
                    for arm, rows in (results | primary).items()
                }
            )
    rows, blocks = aggregate_grid(groups)
    primary = read(replay.ROOT / "analysis" / PRIMARY / "paired.json")
    original = {(v["mult"], v["limit"]): v for v in primary["grid"]}
    for row in rows:
        estimates = original[row["mult"], row["limit"]]["estimates"]
        for target in TARGETS:
            if not isclose(
                row[f"{target}_D-A"],
                estimates[f"{target}_candidate_pool"]["D_macro"],
                abs_tol=1e-12,
            ):
                raise ValueError("primary contrast changed")
    destination = root / "analysis" / ("with-core" if with_core else "without-core")
    destination.mkdir(parents=True, exist_ok=True)
    csv_table(destination / "cells.csv", tasks)
    csv_table(destination / "primary.csv", rows)
    sources = [
        {
            "limit": row["limit"],
            "mult": row["mult"],
            "contrast": name,
            "source": src,
            "difference": val,
        }
        for row, block in zip(rows, blocks, strict=True)
        for name, stats in block["estimates"].items()
        for src, val in stats["sources"].items()
    ]
    csv_table(destination / "sources.csv", sources)
    write_json(
        destination / "paired.json",
        {
            "primary_identity": a["identity"],
            "supplement_identity": adaptive["identity"],
            "plan": b.PLAN,
            "with_core": with_core,
            "selection_sha256": digest(adaptive),
            "trace_digests": provenance,
            "stages": stages,
            "report_sha256": file_hash(Path(__file__)),
            "table_sha256": {
                name: file_hash(destination / name)
                for name in ("primary.csv", "cells.csv", "sources.csv")
            },
            "n_reselected": sum(r["reselected"] for r in tasks),
            "requested_widths_selected_B": dict(widths),
            "grid": [row | block for row, block in zip(rows, blocks, strict=True)],
        },
    )
    log(
        "supplement_report",
        directory=str(destination),
        cells=len(tasks),
        passed=sum(r["bh_ci"] for r in rows),
        reselected=sum(r["reselected"] for r in tasks),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-core", action="store_true")
    report(with_core=parser.parse_args().with_core)
