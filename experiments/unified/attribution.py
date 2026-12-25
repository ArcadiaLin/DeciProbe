"""Post-freeze diagnostics from existing A and C paths. No new execution or selection.

For unbounded returns, decompose realized paired loss by final evidence and
bound it over completions of reference bits that have not been read. Also
check exact parity of every shared static program and detect A witnesses
in C cells where no qualified policy was issued.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .common import read, records, save
from .competition import bundle, check_finished
from .data import sha
from .protocol import COMPARE, MAIN, POOLS, SEEDS, TIERS
from .results import _evaluation, verify, write_csv

EQUIV = {
    "logical": "epsilon-150",
    "direct": "epsilon-150",
    "bal": "bal-30",
    "joint": "hp-30",
    "limit": "limit-30",
}


def breakdown(doc, y, fp_cost):
    """Uncapped, reference threshold 0.5 and positive TP and FN weights of one."""
    if doc["limit"] is not None:
        raise ValueError("finite K needs a different completion envelope")
    tier = np.full(doc["n"], -1, dtype=int)
    verified = np.zeros(len(tier), bool)
    upgraded = np.zeros(len(tier), bool)
    accepted = np.zeros(len(tier), bool)
    accepted[doc["result"]] = True
    for k, t, p, ids, *_ in doc["waves"]:
        if k == "S0":
            tier[ids] = t
            if p == "verify":
                verified[ids] = True
            if p == "upgrade":
                upgraded[ids] = True
    direct = tier >= 0
    known = tier == 3
    if not np.array_equal(y[known], accepted[known]) or np.any(accepted & ~direct):
        raise ValueError("unexpected admission on reference or unobserved row")
    charge = np.where(accepted, fp_cost, 2)
    errors = charge * (accepted != y)
    pieces = {
        "missing": ~direct,
        "single_low": direct & ~(verified | upgraded | known),
        "group_low": verified & ~(upgraded | known),
        "single_upgrade": upgraded & ~(verified | known),
        "group_upgrade": verified & upgraded & ~known,
        "reference": known,
    }
    if not (np.sum(list(pieces.values()), axis=0) == 1).all():
        raise ValueError("not a partition")
    summary = {}
    for name, rows in pieces.items():
        summary[name + "_n"] = int(rows.sum())
        summary[name + "_loss"] = int(errors[rows].sum())
    total = int(errors.sum())
    high = int(charge[~known].sum())
    if total != doc["ref"]["loss"] or total > high:
        raise ValueError("bad attribution or completion bound")
    e = doc["epsilon"]
    return summary | {
        "loss": total,
        "ceiling": high,
        "within": total <= e,
        "worst_within": high <= e,
        "fp_cost": int(errors[accepted].sum()),
        "fn_cost": int(errors[~accepted].sum()),
        "clipped": sum(x["clipped"] for x in doc["events"] if x["kind"] == "reviews"),
        "closed": doc["closed"],
        "untouched": doc["n"] - int(direct.sum()) - doc["closed"],
    }


def aligned(name, case):
    if name.startswith("Stripe/"):
        return "-".join(name.split("/")[1:])
    if case == "limit":
        return None
    for prefix, order in (("fixed", "random"), ("lexical", "lexical")):
        for i, t in enumerate(TIERS):
            if name == "B_opt_batch/" + prefix + "_" + t.removeprefix("tdec_"):
                return order + "-" + str(i)
    return None


def a_table(a, task):
    path = a / f"test-{task}.jsonl.gz"
    if not path.with_suffix("").with_suffix(".done").read_text().startswith(sha(path)):
        raise ValueError("unsealed A data")
    receipts = defaultdict(list)
    for row in records(path):
        if row["cell"] in EQUIV.values():
            receipts[row["cell"], row["program"]].append(row)
    return receipts


def task_rows(job):
    a, c, task, identity = job
    y = np.array(list(_evaluation(task)["ref"].values()), bool)
    receipts = a_table(a, task)
    out = []
    cells = []
    counts = Counter()
    for query in MAIN:
        case = query.name
        if case not in EQUIV:
            continue
        for pool in COMPARE:
            path = Path(task) / (query.key + "__" + pool)
            lock = read((c / "plan" / path).with_suffix(".json"))["locked"]
            d = lock["decision"]
            eps = lock["epsilon"]
            meta = check_finished(c / "test" / path, identity)
            observed = set()
            for doc in records(bundle(c / "test" / path)):
                name = doc["program"]
                equivalent = aligned(name, case)
                if equivalent:
                    prev = next(
                        x for x in receipts[EQUIV[case], equivalent] if x["seed"] == doc["seed"]
                    )
                    if (
                        prev["status"] != "frozen"
                        or prev["returned"] != doc["returned"]
                        or prev["cost_ns"] != doc["spent"]
                        or prev["cap_ns"] != doc["cap"]
                        or prev["ref"] != doc["ref"]
                        or prev["gold"] != doc["gold"]
                    ):
                        raise ValueError(f"shared program changed at {path}/{name}")
                    counts[case] += 1
                if eps is not None and name in (d["selected"], d["baseline"]):
                    stats = breakdown(doc, y, query.fp)
                    if case in ("logical", "direct") and stats["untouched"]:
                        raise ValueError("unfulfilled coverage")
                    out.append(
                        {
                            "task": task,
                            "case": case,
                            "pool": pool,
                            "program": name,
                            "selected": name == d["selected"],
                            "baseline": name == d["baseline"],
                            "seed": doc["seed"],
                            "epsilon": eps,
                            "forecast": doc["forecast"],
                            "n": doc["n"],
                            **stats,
                        }
                    )
                observed.add((name, doc["seed"]))
            if len(observed) != len(meta["rows"]):
                raise ValueError("trajectory mismatch")
            if eps is None:
                continue
            good = []
            for (cell, program), rows in receipts.items():
                if cell != EQUIV[case] or not set(rows[0]["tiers"]) <= set(POOLS[pool]):
                    continue
                if sorted(r["seed"] for r in rows) != list(SEEDS) or any(
                    r["cap_ns"] != lock["cap"] or r["n"] != lock["n"] for r in rows
                ):
                    raise ValueError("A/C protocol mismatch")
                if (
                    all(r["status"] == "frozen" for r in rows)
                    and sum(r["ref"]["loss"] for r in rows) <= eps * len(rows) + 1e-12
                ):
                    good.append(program)
            cells.append(
                {
                    "task": task,
                    "pool": pool,
                    "case": case,
                    "status": d["status"],
                    "witnesses": len(good),
                    "reference_scan": "lexical-3" in good,
                    "programs": "|".join(sorted(good)),
                }
            )
    return out, cells, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("c", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    a, c = args.a, args.c
    first, second = read(a / "manifest.json"), read(c / "manifest.json")
    if first["step"] != "A" or any(
        first[k] != second[k]
        for k in ("tasks", "seeds", "snapshot", "inventory", "reference", "surface", "tiers")
    ):
        raise ValueError("need compatible A and C runs")
    identity, lock = verify(c)
    rows, cells, checks = [], [], Counter()
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        for item, cross, tally in pool.map(
            task_rows, [(a, c, t, identity) for t in second["tasks"]]
        ):
            rows.extend(item)
            cells.extend(cross)
            checks.update(tally)
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "loss.csv", rows)
    write_csv(args.out / "witnesses.csv", cells)
    save(
        args.out / "checks.json",
        {
            "shared_static_paths": dict(checks),
            "test_lock": lock,
            "a_selection": sha(a / "selection.json"),
            "program": sha(Path(__file__)),
            "outputs": {f.name: sha(f) for f in args.out.glob("*.csv")},
        },
    )


if __name__ == "__main__":
    main()
