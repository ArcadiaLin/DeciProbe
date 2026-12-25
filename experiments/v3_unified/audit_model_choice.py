"""Independently audit the post-hoc model-pair diagnostic, with no optimizer imports."""

import argparse
import gzip
import json
from bisect import bisect_left
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import permutations
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .audit_surfaces import (
    BUNDLE,
    CASES,
    LIMITS,
    ORDERS,
    SEEDS,
    SURFACE,
    SURFACE_SHA,
    check,
    csv_rows,
    data,
    digest,
    load_json,
    metrics,
    paths,
    price_lookup,
    sha,
)


def accumulate(values):
    return np.concatenate(([0], np.cumsum(values, dtype=np.int64)))


def inputs(info):
    tokens, posterior, labels, orders = data(info)
    t = pq.read_table(
        BUNDLE / "tables/candidates.parquet",
        columns=["candidate_id", "bm25"],
        filters=[("task", "=", info["task"]), ("split", "=", info["split"])],
        use_threads=False,
    )
    lex = t.sort_by("candidate_id")["bm25"].to_numpy()
    basis = price_lookup()[np.arange(4)[:, None], 31, tokens]
    return tokens, posterior, labels, orders, lex, basis


def lanes(ids, lex, basis, rule, ts):
    if rule == "single":
        mask = np.zeros(len(ids), bool)
    elif rule == "parity":
        mask = np.arange(len(ids)) % 2 == 1
    else:
        check(rule in {"lex", "price"}, "two-stratum rule")
        v = lex if rule == "lex" else basis[0]
        mask = v[ids] > np.median(v)
    counts = accumulate(mask)
    paths_by_arm = []
    for take in [False] if rule == "single" else [False, True]:
        selected = ids[mask == take]
        distances, tails = paths(ts[:, selected])
        number = counts if take else np.arange(len(ids) + 1) - counts
        paths_by_arm.append((selected, number, distances[number], tails))
    return mask, paths_by_arm


def utilities(p, ids, y, k):
    # K is common to all tiers. Sorted-list insertion is independent of the heap.
    m = int(y.sum())
    truth = y[ids]
    gain = 2 * p - (1 - p)
    increments = np.where(truth, 2, -1)
    order = []
    change = np.zeros(len(ids), dtype=int)
    for i in np.flatnonzero(gain >= 0):
        entry = (-gain[i], ids[i], i)
        rank = bisect_left(order, entry)
        if rank < k:
            order.insert(rank, entry)
            change[i] += increments[i]
            if len(order) > k:
                change[i] -= increments[order.pop()[2]]
    return {
        "limit": accumulate(change) - min(m, k),
        "bal": accumulate(np.where(gain >= 0, increments, 0)) - m,
        "hp": accumulate(np.where(2 * p >= 5 * (1 - p), np.where(truth, 2, -5), 0)) - m,
    }


def verify_cal(info, rows):
    task = info["task"]
    ts, posterior, labels, orders, lex, basis = inputs(info)
    n = int(info["candidates"])
    k = LIMITS.get(task, 100)
    y = labels["ref"]
    grid = np.arange(n + 1)
    s = np.arange(len(SEEDS))
    points = 0
    for mode in ORDERS:
        for rule in ("single", "parity", "lex", "price"):
            streams = []
            for seed in SEEDS:
                ids = orders[seed, mode]
                mask, options = lanes(ids, lex, basis, rule, ts)
                streams.append((ids, mask, options, accumulate(y[ids])))
            for levels in permutations(range(4), 1 if rule == "single" else 2):
                grades = "".join(map(str, levels))
                costs = []
                supplies = []
                present = []
                pay = []
                for ids, mask, options, hits in streams:
                    costs.append(
                        sum(part[2][:, t] for part, t in zip(options, levels, strict=True))
                    )
                    supplies.append(hits)
                    present.append(
                        np.logical_and.reduce([part[1] > 0 for part in options])
                        if len(levels) == 2
                        else np.ones(n + 1, bool)
                    )
                    p = posterior[np.where(mask, levels[-1], levels[0]), ids]
                    pay.append(utilities(p, ids, y, k))
                bills = np.stack(costs)
                eligible = np.stack(present)
                for name, pct in CASES:
                    full = name == "epsilon"
                    cell = f"{name}-{pct}"
                    cap = int(basis[3 if full else 0].sum()) * pct // 100
                    expected = rows.pop((cell, mode, rule, grades), None)
                    # Only cuts where at least one seed has a newly payable prefix
                    # can change the winner. Nonmonotone bills are allowed.
                    reachable = [np.flatnonzero(c <= cap) for c in bills]
                    horizon = grid[-1:] if full else np.unique(np.concatenate(reachable))
                    j = np.stack(
                        [js[np.searchsorted(js, horizon, side="right") - 1] for js in reachable]
                    )
                    valid = eligible[s[:, None], j].all(axis=0)
                    val = np.array([r["bal" if full else name] for r in pay])[s[:, None], j].sum(
                        axis=0
                    )
                    total = bills[s[:, None], j].sum(axis=0)
                    target = min(int(y.sum()), k if name == "limit" else n)
                    if full:
                        valid &= (j == n).all(axis=0) & ((len(s) * target - val) * 50 <= n * len(s))
                    points += len(horizon)
                    ok = np.flatnonzero(valid)
                    if not len(ok):
                        check(expected is None, "spurious qualification", task, cell, rule, grades)
                        continue
                    axes = (-val[ok], total[ok]) if full else (total[ok], -val[ok])
                    idx = ok[np.lexsort(axes)[0]]
                    kept = j[:, idx]
                    answer = {
                        "cut": int(horizon[idx]),
                        "n": n,
                        "utility": int(val[idx]),
                        "bill": int(total[idx]),
                        "read": int(kept.sum()),
                        "supply": int(np.minimum(np.stack(supplies)[s, kept], target).sum()),
                        "target": target,
                    }
                    check(
                        expected is not None
                        and all(expected[field] == v for field, v in answer.items()),
                        "cal mismatch",
                        task,
                        cell,
                        mode,
                        rule,
                        grades,
                        answer,
                        expected,
                    )
    check(not rows, "unaccounted calibration rows")
    return points


def verify_test(info, root, plan, from_table):
    ts, posterior, labels, orders, lex, basis = inputs(info)
    task = info["task"]
    expected = {}
    for cell, choice in plan.items():
        sides = (
            {"both": choice["base"]}
            if choice["base"] == choice["selected"]
            else {"base": choice["base"], "selected": choice["selected"]}
        )
        for side, r in sides.items():
            if r:
                for seed in SEEDS:
                    expected[cell, side, seed] = r
    n = int(info["candidates"])
    cache = {}
    seen = 0
    with gzip.open(root / f"locked-{task}.jsonl.gz", "rt") as file:
        for line in file:
            row = json.loads(line)
            key = (row["cell"], row["side"], row["seed"])
            r = expected.pop(key)
            printed = from_table.pop(key)
            check(
                all(
                    printed[f] == ("" if v is None else str(v))
                    for f, v in row.items()
                    if f not in ("parts", "result")
                ),
                "row differs from csv",
                key,
            )
            name, pct = key[0].split("-")
            limit = LIMITS.get(task, 100) if name == "limit" else None
            penalty = 5 if name == "hp" else 1
            cap = int(basis[3 if name == "epsilon" else 0].sum()) * int(pct) // 100
            cut = (r["cut"] * n + r["n"] - 1) // r["n"]
            check(
                row["n"] == n
                and row["task"] == task
                and row["cap_ns"] == cap
                and row["limit"] == limit
                and row["cal_cut"] == r["cut"]
                and row["cal_n"] == r["n"]
                and row["epsilon"] == (n / 50 if name == "epsilon" else None)
                and all(row[k] == r[k] for k in ("order", "rule", "grades")),
                "changed test program",
            )
            ids = orders[key[-1], r["order"]]
            ref = (key[-1], r["order"], r["rule"])
            if ref not in cache:
                cache[ref] = lanes(ids, lex, basis, r["rule"], ts)[1]
            tiers = tuple(map(int, r["grades"]))
            options = cache[ref]
            bills = sum(part[2][:, t] for part, t in zip(options, tiers, strict=True))
            j = int(np.flatnonzero(bills[: cut + 1] <= cap)[-1])
            seen += 1
            if name == "epsilon" and j < n:
                check(
                    row["status"] == "insufficient_full_reserve"
                    and not row["spent_ns"]
                    and not row["parts"],
                    "should not issue",
                )
                continue
            check(
                row["status"] == "frozen" and j == row["count"] and bills[j] == row["spent_ns"],
                "bill",
            )
            p = np.full(n, -10.0)
            for (selected, counts, costs, tails), t, part in zip(
                options, tiers, row["parts"], strict=True
            ):
                end = int(counts[j])
                raw = selected[:end]
                chunks = []
                while end > 0:
                    w = int(tails[end, t])
                    check(1 <= w <= 64 and w <= end, "illegal path")
                    chunks.append(w)
                    end -= w
                check(
                    part == [t, chunks[::-1], int(costs[j, t]), raw.tolist()],
                    "incorrect ordered calls",
                )
                p[raw] = posterior[t, raw]
            gains = 2 * p - penalty * (1 - p)
            hits = np.flatnonzero(gains >= 0)
            ranks = hits[np.lexsort((hits, -gains[hits]))][:limit]
            check(
                row["result"] == ranks.tolist()
                and sha256(ranks.astype("<i4").tobytes()).hexdigest() == row["returned"],
                "wrong return",
            )
            check(
                row["supply"] == min(limit or n, int(labels["ref"][ids[:j]].sum())), "wrong supply"
            )
            check(row["two"] == (sum(bool(part[3]) for part in row["parts"]) == 2), "tier use")
            for label, bits in labels.items():
                values = metrics(bits, ranks, limit, penalty)
                check(all(row[label + "_" + f] == v for f, v in values.items()), "scoring")
    check(not expected and not from_table, "missing test outcome")
    return seen


def confirm(job):
    root, cal, test, choices, source, dev = job
    return verify_cal(source, cal), verify_test(dev, root, choices, test)


def verify_winners(rows, selected, comparison):
    by_cell = defaultdict(list)
    for r in rows.values():
        by_cell[r["cell"]].append(r)
    for name, pct in CASES:
        cell = f"{name}-{pct}"

        def objectives(r, full=name == "epsilon"):
            return (r["bill"], -r["utility"]) if full else (-r["utility"], r["bill"])

        ordered = sorted(
            by_cell[cell],
            key=lambda r, axes=objectives: (axes(r), r["rule"], r["order"], r["grades"], r["cut"]),
        )
        one = next((r for r in ordered if len(r["grades"]) == 1), None)
        for pool in ("0123", "01", "02", "03", "12", "13", "23"):
            valid = [r for r in ordered if set(r["grades"]).issubset(pool)]
            mix = next((r for r in valid if len(r["grades"]) == 2), None)
            base = next((r for r in valid if len(r["grades"]) == 1), None)
            record = comparison.pop((cell, pool))
            for opponent, column in ((base, "vs_pool"), (one, "vs_four")):
                if mix and opponent:
                    x, y = objectives(mix)[0], objectives(opponent)[0]
                    expected = "win" if x < y else ("loss" if x > y else "tie")
                else:
                    expected = "only_mix" if mix else ("only_single" if opponent else "neither")
                check(record[column] == expected, "wrong ruler", cell, pool)
            for tag, arm in (("one", base), ("mix", mix), ("best_single", one)):
                if arm is not None:
                    for field, value in arm.items():
                        if field not in ("task", "cell"):
                            check(str(value) == record[tag + "_" + field], "pair selection drift")
            if pool == "0123":
                active = mix if record["vs_four"] in ("win", "only_mix") else base
                check(
                    selected[cell]
                    == {"base": base, "mix": mix, "selected": active, "status": record["vs_four"]},
                    "lock mismatch",
                )
    check(not comparison, "unverified pair")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--jobs", type=int, default=6)
    args = cli.parse_args()
    root = args.run
    cal = load_json(root / "cal.lock.json")
    test = load_json(root / "test.lock.json")
    check(test["cal"] == digest(cal), "bad seal")
    check(sha(SURFACE / "surface.json") == SURFACE_SHA, "unexpected surface")
    for lock in (cal, test):
        for f, h in lock["outputs"].items():
            check(sha(root / f) == h, "unsealed", f)
    inventory = {(r["task"], r["split"]): r for r in csv_rows(BUNDLE / "tables/tasks.csv")}
    choices = load_json(root / "selection.json")
    check(len(choices) == 27 and sum(len(k) for k in choices.values()) == 324, "incomplete")
    rows = defaultdict(dict)
    pair = defaultdict(dict)
    table = defaultdict(dict)
    for r in csv_rows(root / "cal.csv"):
        key = r["cell"], r["order"], r["rule"], r["grades"]
        check(key not in rows[r["task"]], "duplicate cal")
        rows[r["task"]][key] = {
            k: (v if k in ("task", "cell", "order", "rule", "grades") else int(v))
            for k, v in r.items()
        }
    for r in csv_rows(root / "test.csv"):
        key = r["cell"], r["side"], int(r["seed"])
        check(key not in table[r["task"]], "duplicate test")
        table[r["task"]][key] = r
    for r in csv_rows(root / "pairs.csv"):
        key = r["cell"], r["pool"]
        check(key not in pair[r["task"]], "duplicate pair")
        pair[r["task"]][key] = r
    check(set(rows) == set(pair) == set(table) == set(choices), "task coverage")
    jobs = []
    for t, lock in choices.items():
        verify_winners(rows[t], lock, pair[t])
        jobs.append((root, rows[t], table[t], lock, inventory[t, "cal"], inventory[t, "test"]))
    with ProcessPoolExecutor(args.jobs, mp_context=get_context("spawn")) as pool:
        points, seeds = zip(*pool.map(confirm, jobs), strict=True)
    check(sum(seeds) == test["paths"], "missing trace")
    report = {
        "test_lock": digest(test),
        "auditor": sha(Path(__file__)),
        "changed_or_full_cut_checks": sum(points),
        "qualified_cal_rules": sum(map(len, rows.values())),
        "tasks": len(choices),
        "test_paths": sum(seeds),
        "status": "ok",
    }
    with args.out.open("x") as out:
        out.write(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
