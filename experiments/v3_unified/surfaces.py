"""A. Run a predeclared family on cal, lock choices, then audit test.

python -m experiments.v3_unified.surfaces --out runs/<new> --jobs 10
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter

import numpy as np

from system.v3.unified.domain import admission, compile_query, ns
from system.v3.unified.queues import Lane, Packed, ordered_menu

from .common import compressed, digest, freeze, manifest, parallel, read, records, save
from .data import catalog, labels, load, sha
from .metrics import returns, score
from .protocol import POOLS, SEEDS, SURFACES


def plan(arm, cap):
    return Packed((arm.fit(cap),)) if isinstance(arm, Lane) else arm.fit(cap)


def dispatch(menu, problem, mapping, packed, backend):
    """A static queue reserves all calls before the first backend access."""
    packed.verify(menu, ns(problem.cap))
    if problem.full and packed.count != menu.n:
        raise ValueError("incomplete coverage")
    evidence = np.full(menu.n, -1, dtype=np.int8)
    probabilities = np.zeros(menu.n)
    for part in packed.parts:
        if not len(part.ids):
            continue
        for block in part.batches():
            raw = backend(part.tier, "S0", block)
            if len(block) != len(raw):
                raise ValueError("unresolved dispatch")
            probabilities[block] = mapping.apply(part.tier, raw)
        evidence[part.ids] = part.tier
    return admission(problem, menu, evidence, probabilities)


def one_task(root, task, split, lock):
    start = perf_counter()
    out = root / f"{split}-{task}.jsonl.gz"
    if out.exists():
        if (root / f"{split}-{task}.done").read_text() != sha(out) + lock:
            raise ValueError("changed or incomplete artifact")
        return f"{split} {task} reused"
    source = load(task, split)
    menu = source.menu
    mapping = catalog(task)
    problems = {
        c.key: compile_query(c.contract(source.info, menu.n, source.basis)) for c in SURFACES
    }
    for p in problems.values():
        mapping.validate(p, menu)
    outcomes = []
    for seed in SEEDS:
        for order in ("lexical", "random"):
            for tiers, arm in ordered_menu(menu, seed, order):
                pid = order + "-" + "".join(map(str, tiers))
                for key, p in problems.items():
                    cap = ns(p.cap)
                    batch = plan(arm, cap)
                    ok = not p.full or batch.count == menu.n
                    result = None
                    if ok:
                        result = dispatch(menu, p, mapping, batch, source.backend)
                    row = {
                        "source": source.info["source"],
                        "task": task,
                        "split": split,
                        "seed": seed,
                        "cell": key,
                        "program": pid,
                        "tiers": tiers,
                        "cap_ns": cap,
                        "n": menu.n,
                        "limit": p.query.limit,
                        "epsilon": p.query.epsilon_ref,
                        "status": "frozen" if ok else "insufficient_full_reserve",
                        "cost_ns": batch.cost if ok else 0,
                        "count": batch.count if ok else 0,
                        "parts": [(x.tier, x.widths, x.cost) for x in batch.parts] if ok else [],
                    }
                    outcomes.append((row, p.query, result))
    # Offline-only diagnostic. All request choices and result IDs are already frozen.
    ref, gold = labels(source)
    with compressed(out) as write:
        for row, q, ids in outcomes:
            if ids is not None:
                row.update(returned=returns(ids), ref=score(q, ids, ref), gold=score(q, ids, gold))
            write(row)
    (root / f"{split}-{task}.done").write_text(sha(out) + lock)
    return f"{split} {task} {len(outcomes)} records {perf_counter() - start:.2f}s"


def aggregate(rows):
    if sorted(r["seed"] for r in rows) != list(SEEDS):
        raise ValueError("missing or duplicate seed")
    first = rows[0]
    result = {
        k: first[k]
        for k in ("source", "task", "cell", "n", "cap_ns", "limit", "epsilon", "program")
    }
    if any(any(r[k] != v for k, v in result.items()) or r["cost_ns"] > r["cap_ns"] for r in rows):
        raise ValueError("inconsistent cell or overspend")
    result["tiers"] = "".join(map(str, first["tiers"]))
    result["executed"] = sum(r["status"] == "frozen" for r in rows)
    if result["executed"] != len(SEEDS):
        return result | {"qualified": False}
    result.update(mean_ns=fmean(r["cost_ns"] for r in rows), count=fmean(r["count"] for r in rows))
    for label in ("ref", "gold"):
        if first[label] is not None:
            for metric in ("tp", "fp", "m", "u", "loss", "norm"):
                values = [r[label][metric] for r in rows]
                result[label + "_" + metric] = fmean(values) if None not in values else None
    eps = first["epsilon"]
    result["qualified"] = eps is None or result["ref_loss"] <= eps
    result["passed"] = sum(eps is None or r["ref"]["loss"] <= eps for r in rows)
    return result


def choose(group, pool, minimize):
    ok = [g for g in group if g["qualified"] and set(map(int, g["tiers"])) <= set(pool)]

    def key(g):
        axes = (g["mean_ns"], -g["ref_u"])
        return (axes if minimize else axes[::-1], len(g["tiers"]), g["program"])

    return min(ok, key=key, default=None)


def nondominated(rows):
    """Measured cost vs utility. For epsilon, plot cost vs achieved loss as well."""
    frontier = []
    for x in sorted(rows, key=lambda r: (r["mean_ns"], -r["ref_u"], r["program"])):
        if not frontier or x["ref_u"] > frontier[-1]["ref_u"]:
            frontier.append(x)
    return frontier


def rollup(root, split, tasks):
    for task in tasks:
        groups = defaultdict(list)
        for row in records(root / f"{split}-{task}.jsonl.gz"):
            groups[row["cell"], row["program"]].append(row)
        if len(groups) != 32 * len(SURFACES):
            raise ValueError("incomplete static menu")
        for group in groups.values():
            yield aggregate(group)


def index(table):
    grouped = defaultdict(list)
    for r in table:
        grouped[r["task"], r["cell"]].append(r)
    return grouped


def preselect(cal):
    result = {}
    for (task, cell), group in index(cal).items():
        result[task + "/" + cell] = {}
        for name, pool in POOLS.items():
            x = choose(group, pool, group[0]["epsilon"] is not None)
            result[task + "/" + cell][name] = x["program"] if x else None
    return result


def csvout(p, rows):
    with p.open("x", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        out.writeheader()
        out.writerows(rows)


def summarize(test, lock):
    comparisons = []
    frontiers = []
    for (task, cell), group in index(test).items():
        by_name = {x["program"]: x for x in group}
        minimum = group[0]["epsilon"] is not None
        allbest = choose(group, POOLS["all"], minimum)
        for name, pool in POOLS.items():
            base = {"task": task, "source": group[0]["source"], "cell": cell, "pool": name}
            arm = lock[task + "/" + cell][name]
            selected = by_name.get(arm)
            best = choose(group, pool, minimum)
            line = base | {
                "selected": arm,
                "oracle": best["program"] if best else None,
                "all_oracle": allbest["program"] if allbest else None,
            }
            for role, x in (("selected", selected), ("oracle", best), ("all", allbest)):
                if x is not None:
                    if not set(map(int, x["tiers"])) <= set(
                        pool if role != "all" else POOLS["all"]
                    ):
                        raise ValueError("disabled tier")
                    for k in (
                        "qualified",
                        "executed",
                        "passed",
                        "mean_ns",
                        "ref_loss",
                        "ref_u",
                        "gold_u",
                        "ref_norm",
                        "gold_norm",
                    ):
                        line[role + "_" + k] = x.get(k)
            if best:
                line["gap"] = (
                    best["mean_ns"] / allbest["mean_ns"] - 1
                    if minimum
                    else (allbest["ref_u"] - best["ref_u"]) / best["n"]
                )
                if line["gap"] < 0:
                    raise ValueError("broken menu inclusion")
            comparisons.append(line)
            complete = [
                g
                for g in group
                if g["executed"] == len(SEEDS) and set(map(int, g["tiers"])) <= set(pool)
            ]
            frontiers.extend(base | x for x in nondominated(complete))
    return comparisons, frontiers


def code():
    here = Path(__file__).parent.relative_to(Path.cwd())
    return (
        [
            here / f
            for f in (
                "surfaces.py",
                "protocol.py",
                "data.py",
                "metrics.py",
                "common.py",
                "PROTOCOL.md",
            )
        ]
        + [
            Path("system/v3") / f
            for f in ("contract.py", "prefix_cost.py", "unified/domain.py", "unified/queues.py")
        ]
        + [Path("system/hardware_cost.py"), Path("system/v2/contract.py")]
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--jobs", type=int, default=8)
    cli.add_argument("--resume", action="store_true")
    args = cli.parse_args()
    root = args.out
    doc = manifest("A", code())
    identity = freeze(root, doc, args.resume)
    tasks = doc["tasks"]
    for split in ("cal", "test"):
        parallel(args.jobs, [(root, t, split, identity) for t in tasks], one_task)
        table = list(rollup(root, split, tasks))
        if split == "cal":
            pre = preselect(table)
            path = root / "selection.json"
            if not path.exists():
                save(path, pre)
            if read(path) != pre:
                raise ValueError("changed cal selection")
            identity = digest([identity, pre])
            print("locked", identity, flush=True)
            cal = table
    if manifest("A", code()) != doc or read(root / "selection.json") != pre:
        raise ValueError("changed inputs during replay")
    comparisons, frontiers = summarize(table, pre)
    for f, rows in (
        ("cal", cal),
        ("test", table),
        ("pools", comparisons),
        ("frontiers", frontiers),
    ):
        csvout(root / (f + ".csv"), rows)
    print(
        len(table),
        "curves at budget knots",
        len(comparisons),
        "pool comparisons",
        len(frontiers),
        "retained points",
    )


if __name__ == "__main__":
    main()
