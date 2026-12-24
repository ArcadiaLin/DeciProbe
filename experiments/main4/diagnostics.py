"""Offline Main4 space, ablation, transfer, budget, and cost-surface tables."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, replace
from statistics import fmean

from eval.stats import bh_with_ci

from .analyze import aggregate, describe, interval, paired, records
from .collect import write_json
from .grid import MAIN, PRIMARY, SEEDS, TASKS, WAVES, cells
from .partition import DIAG, PLANS, STATIC
from .replay import ROOT, SECTIONS, bind, worklist

START = DIAG["U_0"]["arm"]
AUXILIARY = ("core", "extensions", "transfer", "regimes", "stress", "fixed_cost")


def hindsight_cell(cell, observed, extra):
    """Take the maximum of the paired-seed means, never per-seed maxima."""
    static = tuple(STATIC)
    if not set(extra).issubset(PLANS) or set(observed) != {MAIN, *static, *extra}:
        raise ValueError("hindsight inventory mismatch")
    utility = {}
    contracts = set()
    for arm, runs in observed.items():
        if set(runs) != set(SEEDS):
            raise ValueError("unpaired hindsight outcomes")
        for r in runs.values():
            contracts.add((r["budgets"]["exec"], r["metrics"]["reference"]["M"], r["n_candidates"]))
        utility[arm] = fmean(runs[s]["metrics"]["realized_utility"] for s in SEEDS)
    if len(contracts) != 1:
        raise ValueError("inconsistent diagnostic budget, domain, or reference")
    # Stable first-plan tie break. In particular we keep U_S on ties.
    best_static = max(static, key=utility.__getitem__)
    best_mixed = max((*static, *extra), key=utility.__getitem__)
    selected = {"U_0": START, "U_S": best_static, "U_P": best_mixed, "U_A": MAIN}
    contrasts = {
        name: paired(cell, observed, baseline, "reference", treatment=treatment)
        for name, treatment, baseline in (
            ("H_query", best_static, START),
            ("H_part", best_mixed, best_static),
            ("D_online", MAIN, best_static),
        )
    }
    if contrasts["H_query"]["difference"] < 0 or contrasts["H_part"]["difference"] < 0:
        raise ValueError("non-nested diagnostic space")
    return {
        "cell": asdict(cell),
        "static_count": len(static),
        "additional_count": len(extra),
        "selected": selected,
        "means": {k: utility[a] for k, a in selected.items()},
        "reference_means_by_plan": utility,
        "contrasts": contrasts,
    }


def hindsight(root, identity):
    search = json.loads((root / "partition-search.json").read_text())
    if (
        tuple(search["inherited"]) != STATIC
        or set(search["plans"]) != set(PLANS)
        or set(search["eligible"]) != set(TASKS)
    ):
        raise ValueError("unexpected partition search")
    grouped = defaultdict(list)
    out = root / "analysis" / PRIMARY / "hindsight"
    for task in TASKS:
        extra = tuple(search["eligible"][task])
        for cell in cells(task):
            observed = records(root, cell, identity, (MAIN, *STATIC, *extra))
            row = hindsight_cell(cell, observed, extra)
            row["outcomes"] = describe(
                cell, {arm: observed[arm] for arm in set(row["selected"].values())}
            )
            write_json(
                out / f"{task}-b{cell.mult}_k{cell.limit}.json", row | {"identity": identity}
            )
            for name, diff in row["contrasts"].items():
                grouped[cell.mult, cell.limit, name].append(diff)
    stats = [
        {"mult": m, "limit": k, "metric": name, "estimates": aggregate(rows), "pairs": rows}
        for (m, k, name), rows in grouped.items()
    ]
    write_json(
        out / "summary.json",
        {
            "identity": identity,
            "objective": PRIMARY,
            "selection": "best searched reference utility after averaging five seeds",
            "grid": stats,
        },
    )


def comparisons(stage):
    if stage == "stress":
        for be in ("drift_stress_1p15", "drift_stress_1p25"):
            yield from worklist(TASKS, PRIMARY, ("ext_tail_replan_full",), be)
    elif stage == "fixed_cost":
        yield from worklist(TASKS, PRIMARY, (MAIN,), "static_replay_diagnostic")
    else:
        yield from worklist(TASKS, PRIMARY, SECTIONS[stage])


def feasibility(summary):
    predicted, realized = summary["predicted_floor_met"], summary["realized_floor_met"]
    if None in predicted or None in realized:
        raise ValueError("missing utility-floor outcome")
    return {
        "predicted_met": fmean(predicted),
        "realized_met": fmean(realized),
        "predicted_met_but_missed": fmean(
            p and not r for p, r in zip(predicted, realized, strict=True)
        ),
        "predicted_miss_but_met": fmean(
            not p and r for p, r in zip(predicted, realized, strict=True)
        ),
        "exec_gpu_s": summary["mean_exec_gpu_s"],
        "with_overrun": summary["n_with_overruns"] / len(realized),
        "with_unfulfilled": summary["n_with_unfulfilled"] / len(realized),
    }


def auxiliary(root, identity, stage):
    out = root / "analysis" / PRIMARY / stage
    grouped = defaultdict(list)
    floors = defaultdict(dict)
    for cell, pool in comparisons(stage):
        observed = records(root, cell, identity, pool)
        if cell.epsilon is None:
            base_cell = replace(cell, backend=WAVES) if stage == "fixed_cost" else cell
            base_name = "main_wave_surface" if stage == "fixed_cost" else MAIN
            observed[base_name] = records(root, base_cell, identity, (MAIN,))[MAIN]
            if (
                stage != "transfer"
                and len({r["catalog"] for runs in observed.values() for r in runs.values()}) != 1
            ):
                raise ValueError("cross-catalog comparison")
            for arm in pool:
                treatment, control = (base_name, arm) if stage == "core" else (arm, base_name)
                for target in ("reference", "gold"):
                    group = (cell.mult, cell.limit, cell.backend, arm, target)
                    grouped[group].append(
                        paired(cell, observed, control, target, treatment=treatment)
                    )
        desc = describe(cell, observed)
        if cell.epsilon is not None:
            for arm in pool:
                floors[cell.mult, cell.limit, cell.epsilon, arm][cell.task] = feasibility(desc[arm])
        write_json(out / (cell.key() + ".json"), {"identity": identity, "arms": desc})

    grid, ivs, tested = [], [], []
    for (mult, limit, backend, arm, target), pairs in grouped.items():
        stats = aggregate(pairs)
        row = {
            "mult": mult,
            "limit": limit,
            "backend": backend,
            "arm": arm,
            "target": target,
            "pairs": pairs,
            "estimates": stats,
        }
        if target == "reference" and stats["n_sources"] >= 2:
            iv = interval(stats["sources"])
            row["interval"] = asdict(iv)
            ivs.append(iv)
            tested.append(row)
        grid.append(row)
    if ivs:
        for row, passed in zip(tested, bh_with_ci(ivs), strict=True):
            row["bh_and_ci"] = passed
    write_json(
        out / "summary.json",
        {
            "identity": identity,
            "stage": stage,
            "family": "reference contrasts within this auxiliary stage",
            "alpha": 0.05,
            "direction": "main minus ablation" if stage == "core" else "variant minus main",
            "cost_backend": "CPU replay",
            "grid": grid,
            "floors": [
                {"mult": m, "limit": k, "epsilon": e, "arm": a, "tasks": vals}
                for (m, k, e, a), vals in floors.items()
            ],
        },
    )


def analyze_stage(stage, root=ROOT):
    identity = bind(root)
    if stage == "hindsight":
        hindsight(root, identity)
    elif stage in AUXILIARY:
        auxiliary(root, identity, stage)
    else:
        raise ValueError("unknown stage")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("hindsight", *AUXILIARY))
    analyze_stage(ap.parse_args().stage)
