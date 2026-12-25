"""Independent audit of Step A. Run at the repository root.

python -m experiments.unified.audit_surfaces --run FRESH_RUN --output FRESH_AUDIT.json

Reads the two portable development splits and the frozen A artifacts only.
Imports no engine, replay adapter, scoring, selection, or reporting functions.
Rows reconstruct dispatched identities from the program, seed and lane cuts.
The recorded return hash binds the ordered output, not individual backend reads.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import file_digest, sha256
from itertools import permutations, product
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.special import expit, logit

BUNDLE = Path("runs/main4/portable-a-v1/bundle")
SURFACE = Path("runs/calibration/hardware-cost-surface-v2")
INVENTORY = "5b4dca87992b752d306fd1cb111647b52c65fa5b0dff63b801368bb318738f4c"
SNAPSHOT = "89161660caed0c911d601bfb528ab0c7581c42d3c3561c421708d1da6315ad79"
TARIFF = "d95f0667682313874db27be654c056f407116986b18e5ca3cdd25b79ea756e64"
SURFACE_SHA = "4360054a962d853b331480e4db984f074f55d083eaedcd5c9149e78331b4945d"
TIERS = ["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"]
REFERENCE = {"tier": TIERS[3], "threshold": 0.5, "tie_rule": "ge", "protocol": "D2_famB_g5"}
POOLS = {"all": "0123", "08_9": "03", "2_9": "13", "08_4": "02", "08_2_9": "013"}
LIMITS = {"movie_same": 10, "movie_opposite": 10, "enron_pipeline": 20, "go_grief": 10}
SEEDS = list(range(20261211, 20261216))
CASES = [
    (name, pct)
    for name in ("bal", "hp", "limit", "epsilon")
    for pct in ((60, 100, 150) if name == "epsilon" else (15, 30, 60))
]
LANES = [*permutations(range(4), 1), *permutations(range(4), 2)]
ORDERS = ("random", "lexical")
NS = 10**9


def check(ok, *why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def digest(doc):
    text = json.dumps(
        doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return sha256(text.encode()).hexdigest()


def load_json(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        check(len(reader.fieldnames) == len(set(reader.fieldnames)), path, "duplicate columns")
        return list(reader)


def verify_code(locked):
    # Independently name the experiment files, never trust a count or a list
    # supplied solely by the run being audited.
    here = Path("experiments/unified")
    sources = [
        here / name
        for name in (
            "surfaces.py",
            "protocol.py",
            "data.py",
            "metrics.py",
            "common.py",
            "PROTOCOL.md",
        )
    ]
    sources.extend([*Path("system").rglob("*.py"), Path("uv.lock")])
    check(locked == {str(p): sha(p) for p in sources}, "changed or missing frozen source")


def verify_artifacts(root):
    doc = load_json(root / "manifest.json")
    version = load_json(BUNDLE / "metadata/versions.json")
    check(doc["step"] == "A" and doc["schema"] == "deciprobe-unified-v1", "manifest")
    check(doc["inventory"] == sha(BUNDLE / "SHA256SUMS") == INVENTORY, "inventory")
    for line in (BUNDLE / "SHA256SUMS").read_text().splitlines():
        expected, path = line.split("  ", 1)
        if path.startswith(("metadata/", "tables/")):
            check(sha(BUNDLE / path) == expected, path)
    check(doc["snapshot"] == version["snapshot"] == SNAPSHOT, "snapshot")
    check(doc["reference"] == version["reference"] == REFERENCE, "reference")
    check(doc["tiers"] == version["tiers"] == TIERS, "tiers")
    check(doc["seeds"] == version["execution_seeds"] == SEEDS, "seeds")
    check(doc["pools"] == {k: list(map(int, v)) for k, v in POOLS.items()}, "pools")
    check(doc["surface"] == load_json(SURFACE / "manifest.json")["version"] == TARIFF, "version")
    check(sha(SURFACE / "surface.json") == SURFACE_SHA, "tariff")
    verify_code(doc["code"])
    contracts = [
        {
            "name": name,
            "percent": pct,
            "environment": "cal",
            "fp": 5 if name == "hp" else 1,
            "limited": name == "limit",
            "coverage": "direct_full" if name == "epsilon" else "best_effort",
            "epsilon_pct": 2 if name == "epsilon" else None,
        }
        for name, pct in CASES
    ]
    check(sorted(map(digest, doc["contracts"])) == sorted(map(digest, contracts)), "contracts")
    tasks = doc["tasks"]
    check(tasks == version["tasks"] and len(set(tasks)) == len(tasks) == 27, "tasks")
    check(
        set(tasks) == {r["id"] for r in csv_rows(Path("docs/designs/workload-matrix.csv"))},
        "matrix",
    )
    inventory = csv_rows(BUNDLE / "tables/tasks.csv")
    check(len(inventory) == 54 and len({r["source"] for r in inventory}) == 12, "inventory sizes")
    check(
        {(r["task"], r["split"]) for r in inventory} == set(product(tasks, ("cal", "test"))),
        "splits",
    )
    selection = load_json(root / "selection.json")
    locks = {"cal": digest(doc), "test": digest([digest(doc), selection])}
    check(len(list(root.glob("*.done"))) == len(list(root.glob("*.jsonl.gz"))) == 54, "artifacts")
    for info in inventory:
        base = info["split"] + "-" + info["task"]
        trace_sha = sha(root / (base + ".jsonl.gz"))
        check(
            (root / (base + ".done")).read_text() == trace_sha + locks[info["split"]], "seal", base
        )
    return inventory, selection, locks


@lru_cache(maxsize=1)
def price_lookup():
    """Independently expand the raw v2 length and log-width interpolation grid."""
    doc = load_json(SURFACE / "surface.json")
    limit = doc["context_limit"]
    matrix = np.zeros((4, 64, limit), dtype=np.int64)
    lengths = np.arange(1, limit, dtype=float)
    for tier, key in enumerate(TIERS):
        grid = doc["tiers"][key]
        x = np.array(grid["lengths"], dtype=float)
        rates = np.array(grid["per_call_sec"])
        yi = np.searchsorted(x, lengths, side="right").clip(1, len(x) - 1)
        t = (lengths - x[yi - 1]) / (x[yi] - x[yi - 1])
        values = rates[:, yi - 1] * (1 - t) + rates[:, yi] * t
        low, high = lengths <= x[0], lengths >= x[-1]
        slope = ((rates[:, 1] - rates[:, 0]) / (x[1] - x[0]))[:, None]
        offset = np.maximum(rates[:, :1] - slope * x[0], 0)
        values[:, low] = np.clip(offset + slope * lengths[low], 1e-9, rates[:, :1])
        tail = np.maximum(0, (rates[:, -1:] - rates[:, -2:-1]) / (x[-1] - x[-2]))
        values[:, high] = rates[:, -1:] + tail * (lengths[high] - x[-1])
        waves = list(map(math.log, grid["waves"]))
        check(waves[0] == 0 and waves[-1] == math.log(64), "width grid")
        for w in range(1, 65):
            y = math.log(w)
            hi = min(i for i, knot in enumerate(waves) if y <= knot)
            if y == waves[hi]:
                value = values[hi]
            else:
                alpha = (y - waves[hi - 1]) / (waves[hi] - waves[hi - 1])
                value = (1 - alpha) * values[hi - 1] + alpha * values[hi]
            matrix[tier, w - 1, 1:] = np.ceil(value * NS)
    check(matrix[:, :, 1:].min() > 0, "invalid interpolated price")
    return matrix


def data(info):
    task, split = info["task"], info["split"]
    n = int(info["candidates"])
    catalog = load_json(BUNDLE / "metadata/catalog" / (task + ".json"))
    check(
        catalog["task"] == task and catalog["sources"] == [SNAPSHOT[:12] + ":" + task + ":cal"],
        "catalog",
    )
    check(catalog["reference"] == REFERENCE and catalog["tiers"] == TIERS, "catalog identity")

    def read(name):
        return pq.read_table(
            BUNDLE / "tables" / (name + ".parquet"),
            filters=[("task", "=", task), ("split", "=", split)],
            use_threads=False,
        )

    c = read("candidates").sort_by("candidate_id")
    keys = c["candidate_id"].to_pylist()
    ids = c["cid"].to_numpy()
    check(len(set(keys)) == len(set(ids)) == n == len(c), "duplicate keys")
    position = ids.argsort()

    def align(rows):
        loc = rows["cid"].to_numpy().argsort()
        check(np.array_equal(rows["cid"].to_numpy()[loc], ids[position]), "cid mismatch")
        return rows.take(loc[position.argsort()])

    orders = {}
    lexical = c["bm25"].to_numpy()
    check(np.isfinite(lexical).all(), "missing BM25")
    for seed in SEEDS:
        rank = c[f"random_rank_{seed}"].to_numpy()
        order = rank.argsort()
        check(np.array_equal(rank[order], np.arange(n)), "not a permutation")
        observed = c[f"bm25_rank_{seed}"].to_numpy()
        expected = order[np.argsort(-lexical[order], kind="stable")]
        check(np.array_equal(observed[expected], np.arange(n)), "lexical ties")
        orders[seed, "random"], orders[seed, "lexical"] = order, observed.argsort()
    tokens = np.empty((4, n), dtype=np.int32)
    posterior = np.empty((4, n))
    obs = read("s0")
    check(len(obs) == int(info["s0_calls"]) == 4 * n, "S0 count")
    for tier, key in enumerate(TIERS):
        rows = align(obs.filter(obs["tier"].to_numpy() == key))
        raw = rows["prob_true"].to_numpy()
        check(
            np.all((0 <= raw) & (raw <= 1))
            and np.array_equal(rows["raw_ge_05"].to_numpy(), raw >= 0.5),
            "S0",
        )
        tokens[tier] = rows["prompt_tokens"].to_numpy()
        if tier == 3:
            ref = raw >= 0.5
            posterior[tier] = ref
        else:
            a, b = catalog["platt"][key]
            posterior[tier] = expit(b + a * logit(raw.clip(1e-6, 1 - 1e-6)))
    check((tokens > 0).all() and tokens.max() < price_lookup().shape[2], "unpriced")
    labels = {"ref": ref}
    if split == "test":
        gold = align(read("eval_gold"))
        check(np.array_equal(gold["reference_9b"].to_numpy(), ref), "reference mismatch")
        labels["gold"] = gold["label"].to_numpy()
        check(np.isin(labels["gold"], [0, 1]).all(), "incomplete gold")
    return tokens, posterior, labels, orders


def paths(tokens):
    """Forward relaxation, four independent shortest paths in one pass.

    At each start cut, relax all outgoing edges. Visit cuts in increasing
    order, keeping the first predecessor on ties (the longest final batch).
    """
    n = tokens.shape[1]
    prices = price_lookup()
    width = min(64, n)
    costs = np.empty((n, width, 4), dtype=np.int64)
    cumulative = np.zeros((n + 1, 4), dtype=np.int64)
    tiers = np.arange(4)[:, None]
    # The raw grid bound prevents overflow of all finite path and column sums.
    for w in range(1, width + 1):
        calls = prices[tiers, w - 1, tokens]
        np.cumsum(calls.T, axis=0, out=cumulative[1:])
        costs[: n + 1 - w, w - 1] = cumulative[w:] - cumulative[:-w]
    distance = np.full((n + 1, 4), np.iinfo(np.int64).max, dtype=np.int64)
    distance[0] = 0
    tail = np.zeros((n + 1, 4), dtype=np.uint8)
    widths = np.arange(1, width + 1, dtype=np.uint8)[:, None]
    for start, fees in enumerate(costs):
        part = slice(start + 1, start + 1 + width)
        old = distance[part]
        trial = fees[: len(old)] + distance[start]
        np.copyto(tail[part], widths[: len(old)], where=trial < old)
        np.minimum(old, trial, out=old)
    return distance, tail


def metrics(y, selection, limit, penalty):
    total = int(np.count_nonzero(y))
    slots = total if limit is None else min(limit, total)
    hits = int(np.count_nonzero(y[selection]))
    size = len(selection)
    wrong = size - hits
    utility = 2 * hits - penalty * wrong - slots
    return {
        "tp": hits,
        "fp": wrong,
        "m": total,
        "slots": slots,
        "u": utility,
        "loss": slots - utility,
        "norm": utility / slots if slots else None,
        "precision": hits / size if size else None,
        "recall": hits / total if total else None,
        "f1": 2 * hits / (size + total) if size + total else None,
    }


def inspect_record(row, info, cell, order, tiers, curves, full, inputs, counts):
    tokens, posterior, labels, basis = inputs
    name, percent = cell
    n = len(order)
    limit = LIMITS.get(info["task"], 100) if name == "limit" else None
    cap = basis[3 if name == "epsilon" else 0] * percent // 100
    for k in ("source", "task", "split"):
        check(info[k] == row[k], k)
    check(row["tiers"] == list(tiers) and row["cap_ns"] == cap and row["n"] == n, "queue")
    check(
        row["limit"] == limit and row["epsilon"] == (n / 50 if name == "epsilon" else None),
        "contract",
    )
    counts["rows"] += 1
    if name == "epsilon" and full[-1] > cap:
        check(
            row["status"] == "insufficient_full_reserve" and row["count"] == row["cost_ns"] == 0,
            "full rejection",
        )
        check(
            row["parts"] == [] and not {"returned", "ref", "gold"}.intersection(row),
            "rejection data",
        )
        counts["not_dispatched"] += 1
        return
    check(row["status"] == "frozen" and len(row["parts"]) == len(tiers), "expected dispatch")
    m = row["count"]
    check(
        0 <= m <= n and row["cost_ns"] == full[m] <= cap and not np.any(full[m + 1 :] <= cap),
        "prefix",
    )
    check(name != "epsilon" or m == n, "coverage")
    arity = len(tiers)
    paid = order[:m]
    probs = np.empty(m)
    for offset, (lane, tier, part) in enumerate(zip(curves, tiers, row["parts"], strict=True)):
        reported, widths, fee = part
        ids = paid[offset::arity]
        steps = np.array(widths, dtype=np.int64)
        check(reported == tier and all(type(w) is int and 1 <= w <= 64 for w in widths), "wave")
        check(sum(widths) == len(ids), "length")
        check(np.array_equal(steps, lane[1][steps.cumsum(), tier]), "tie or suboptimal cut")
        charges = price_lookup()[tier, np.repeat(steps - 1, steps), tokens[tier, ids]]
        check(fee == int(charges.sum()) == lane[0][len(ids), tier], "part bill")
        counts["batches"] += len(widths)
        counts["calls"] += len(ids)
        probs[offset::arity] = posterior[tier, ids]
    # The order is a permutation. Its striped slices are disjoint, and all
    # paid identities are eligible under the direct-evidence contract.
    penalty = 5 if name == "hp" else 1
    gain = 2 * probs - penalty * (1 - probs)
    positive = np.nonzero(gain >= 0)[0]
    ranked = np.lexsort((paid[positive], -gain[positive]))
    selection = paid[positive[ranked[:limit]]]
    key = sha256(selection.astype("<i4").tobytes()).hexdigest()
    check(row["returned"] == key, "frozen return order", key, row["returned"])
    for target, y in labels.items():
        check(row[target] == metrics(y, selection, limit, penalty), "score", target)
    if "gold" not in labels:
        check(row["gold"] is None, "cal gold")
    counts["frozen"] += 1
    counts["limited"] += int(limit is not None)
    counts["returned"] += len(selection)
    counts["ns"] += row["cost_ns"]


def reduce_seeds(rows):
    r = rows[0]
    out = {
        k: r[k] for k in ("source", "task", "cell", "program", "cap_ns", "limit", "epsilon", "n")
    }
    out["tiers"] = "".join(map(str, r["tiers"]))
    out["executed"] = sum(x["status"] == "frozen" for x in rows)
    out["qualified"] = False
    if out["executed"] != len(SEEDS):
        return out
    out["mean_ns"] = sum(x["cost_ns"] for x in rows) / len(rows)
    out["count"] = sum(x["count"] for x in rows) / len(rows)
    for target in ("ref", "gold"):
        if r[target] is None:
            continue
        for k in ("tp", "fp", "m", "loss", "norm", "u"):
            vals = [x[target][k] for x in rows]
            out[target + "_" + k] = None if None in vals else math.fsum(vals) / len(rows)
    # Exact comparison to n/50 on five seeds, not a rounded percentage.
    losses = [int(x["ref"]["loss"]) for x in rows]
    unconstrained = r["epsilon"] is None
    out["qualified"] = unconstrained or 50 * sum(losses) <= r["n"] * len(losses)
    out["passed"] = sum(unconstrained or 50 * loss <= r["n"] for loss in losses)
    return out


def trace(root, info):
    task, split = info["task"], info["split"]
    tokens, posterior, labels, orders = data(info)
    n = tokens.shape[1]
    prices = price_lookup()
    check(int(prices.max()) * n < 2**63, "int64 domain")
    basis = [int(prices[t, 31, tokens[t]].sum()) for t in range(4)]
    inputs = tokens, posterior, labels, basis
    rows = {}
    with gzip.open(root / f"{split}-{task}.jsonl.gz", "rt") as stream:
        for line in stream:
            r = json.loads(line)
            key = (r["seed"], r["program"], r["cell"])
            check(key not in rows, "duplicate", key)
            rows[key] = r
    counts = Counter(candidates=n)
    results = []
    for rule in ORDERS:
        for seed in SEEDS:
            order = orders[seed, rule]
            single = paths(tokens[:, order])
            striped = [paths(tokens[:, order[i::2]]) for i in (0, 1)]
            counts["dp_states"] += n * 8
            sizes = np.arange(n + 1)
            for tiers in LANES:
                pid = rule + "-" + "".join(map(str, tiers))
                curves = [single] if len(tiers) == 1 else striped
                full = sum(
                    lane[0][(sizes + len(tiers) - 1 - i) // len(tiers), t]
                    for i, (lane, t) in enumerate(zip(curves, tiers, strict=True))
                )
                for name, pct in CASES:
                    key = (seed, pid, f"{name}-{pct}")
                    try:
                        inspect_record(
                            rows[key], info, (name, pct), order, tiers, curves, full, inputs, counts
                        )
                    except Exception as exc:
                        raise ValueError((task, split, key, str(exc))) from exc
        for tiers, (name, pct) in product(LANES, CASES):
            pid = rule + "-" + "".join(map(str, tiers))
            results.append(reduce_seeds([rows[seed, pid, f"{name}-{pct}"] for seed in SEEDS]))
    check(len(rows) == counts["rows"], "unexpected records")
    return split, counts, results


def verify_csv(path, expected, keys):
    def key(r):
        return tuple(r[k] for k in keys)

    remaining = {key(r): r for r in expected}
    check(len(remaining) == len(expected), path, "unexpected duplicate key")
    actual = csv_rows(path)
    fields = {k for r in expected for k in r}
    for row in actual:
        idx = key(row)
        ref = remaining.pop(idx)
        check(set(row) == fields, path, "columns")
        for k, v in row.items():
            x = ref.get(k)
            if x is None:
                ok = v == ""
            elif isinstance(x, float):
                ok = (
                    float(v) == x
                    if k != "gap"
                    else math.isclose(float(v), x, rel_tol=1e-14, abs_tol=1e-15)
                )
            else:
                ok = v == str(x)
            check(ok, path, idx, k, v, x)
    check(not remaining, path, "missing rows", len(remaining))


def winners(rows, minimize):
    viable = [r for r in rows if r["qualified"]]
    if not viable:
        return None

    # Exact seed sums are recovered here because all totals are < 2**53.
    def rank(r):
        cost = round(5 * r["mean_ns"])
        score = round(5 * r["ref_u"])
        axes = (cost, -score) if minimize else (-score, cost)
        return (*axes, len(r["tiers"]), r["program"])

    return min(viable, key=rank)


def nondominated(group):
    """Pairwise domination, with just the first name at identical coordinates."""

    def dominates(a, b):
        return (
            a["mean_ns"] <= b["mean_ns"]
            and a["ref_u"] >= b["ref_u"]
            and (
                a["mean_ns"] < b["mean_ns"]
                or a["ref_u"] > b["ref_u"]
                or a["program"] < b["program"]
            )
        )

    full = [r for r in group if r["executed"] == 5]
    return [r for r in full if not any(dominates(s, r) for s in full)]


def restricted(rows, pool):
    return [r for r in rows if set(r["tiers"]) <= set(POOLS[pool])]


def review(root, curves, selection):
    groups = {}
    for split, table in curves.items():
        verify_csv(root / f"{split}.csv", table, ("task", "cell", "program"))
        for row in table:
            groups.setdefault((row["task"], row["cell"]), {"cal": [], "test": []})[split].append(
                row
            )
    check(len(selection) == len(groups) == 27 * 12, "selection size")
    totals = Counter()
    partial = []
    pool_rows = []
    front_rows = []
    for (task, cell), group in groups.items():
        minimum = cell.startswith("epsilon")
        eligible = {}
        best = {}
        picked = {}
        fronts = {}
        names = selection[f"{task}/{cell}"]
        check(set(names) == set(POOLS), "selection pools")
        for pool in POOLS:
            eligible[pool] = restricted(group["test"], pool)
            freeze = winners(restricted(group["cal"], pool), minimum)
            check(
                names[pool] == (freeze["program"] if freeze else None),
                task,
                cell,
                pool,
                "cal decision",
            )
            totals["cal_locks"] += 1
            picked[pool] = next((r for r in eligible[pool] if r["program"] == names[pool]), None)
            best[pool] = winners(eligible[pool], minimum)
            fronts[pool] = nondominated(eligible[pool])
            totals["cal_no_witness"] += int(freeze is None)
            totals["test_no_witness"] += int(best[pool] is None)
            totals["selected_no_test_pass"] += int(
                freeze is not None and not picked[pool]["qualified"]
            )
        for small, large in permutations(POOLS, 2):
            if set(POOLS[small]) < set(POOLS[large]):
                totals["nested_pools"] += 1
                a, b = best[small], best[large]
                if a:
                    check(
                        b
                        and (b["mean_ns"] <= a["mean_ns"] if minimum else b["ref_u"] >= a["ref_u"]),
                        task,
                        cell,
                        small,
                        large,
                        "non-nested optimum",
                    )
                for x in fronts[small]:
                    check(
                        any(
                            y["mean_ns"] <= x["mean_ns"] and y["ref_u"] >= x["ref_u"]
                            for y in fronts[large]
                        ),
                        task,
                        cell,
                        small,
                        large,
                        "frontier",
                    )
                    totals["nested_points"] += 1
        for x in group["test"]:
            if 0 < x["executed"] < 5:
                partial.append({k: x[k] for k in ("task", "cell", "program", "executed")})
        for pool in POOLS:
            head = {"task": task, "cell": cell, "pool": pool, "source": group["test"][0]["source"]}
            front_rows.extend(head | row for row in fronts[pool])
            row = head | {
                "selected": names[pool],
                "oracle": best[pool]["program"] if best[pool] else None,
                "all_oracle": best["all"]["program"] if best["all"] else None,
            }
            for role, x in [
                ("selected", picked[pool]),
                ("oracle", best[pool]),
                ("all", best["all"]),
            ]:
                if x:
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
                        row[role + "_" + k] = x.get(k)
            if best[pool]:
                base, alt = best["all"], best[pool]
                if minimum:
                    row["gap"] = (round(alt["mean_ns"] * 5) - round(base["mean_ns"] * 5)) / round(
                        base["mean_ns"] * 5
                    )
                else:
                    row["gap"] = round(5 * (base["ref_u"] - alt["ref_u"])) / (5 * base["n"])
            pool_rows.append(row)
    verify_csv(root / "pools.csv", pool_rows, ("task", "cell", "pool"))
    verify_csv(root / "frontiers.csv", front_rows, ("task", "cell", "pool", "program"))
    return {
        **totals,
        "partial_test_programs": partial,
        "comparisons": len(pool_rows),
        "frontiers": len(front_rows),
        "budget_reuse": budget_reuse(groups),
    }


def primary(row):
    """Integer sum over seeds, larger is better. No witness has no score."""
    if not row or not row["qualified"]:
        return None
    return round(5 * (row["ref_u"] if row["epsilon"] is None else -row["mean_ns"]))


def plan_id(row):
    return (row["cell"], row["program"]) if row else None


def snapshot(row):
    if row is None:
        return None
    return {k: row.get(k) for k in ("cell", "program", "qualified", "mean_ns", "ref_u", "gold_u")}


def budget_reuse(groups):
    """Post-hoc diagnostic. Only the original knot and program may transfer.

    Each candidate keeps all five seeds and its own dispatch/return rule.
    On a tie after A's original ranking, prefer the largest budget knot.
    Cal and test have different candidate sets and different absolute caps.
    """
    totals = {}
    regressions = []
    changes = []
    for name in ("bal", "hp", "limit", "epsilon"):
        counts = Counter()
        totals[name] = counts
        minimum = name == "epsilon"
        for task, pool in product(sorted({k[0] for k in groups}), POOLS):
            archive = {"cal": [], "test": []}
            prior = None
            prior_cell = None
            for pct in sorted(percent for family, percent in CASES if family == name):
                cell = f"{name}-{pct}"
                now = {}
                for split, prev in archive.items():
                    new = restricted(groups[task, cell][split], pool)
                    check(
                        all(
                            r["cap_ns"] <= new[0]["cap_ns"]
                            and all(r[k] == new[0][k] for k in ("n", "limit", "epsilon"))
                            for r in prev
                        ),
                        task,
                        cell,
                        pool,
                        "incompatible archived contract",
                    )
                    archive[split] = new + prev
                    now[split] = winners(new, minimum)
                    now[split + "_archive"] = winners(archive[split], minimum)
                    if prev:
                        old_front = nondominated(prev)
                        new_front = nondominated(archive[split])
                        for r in old_front:
                            check(
                                any(
                                    q["mean_ns"] <= r["mean_ns"] and q["ref_u"] >= r["ref_u"]
                                    for q in new_front
                                ),
                                task,
                                cell,
                                pool,
                                "archive frontier",
                            )
                        counts[split + "_pareto_points_rechecked"] += len(old_front)
                test = {plan_id(r): r for r in archive["test"]}
                now["locked"] = test.get(plan_id(now["cal"]))
                now["locked_archive"] = test.get(plan_id(now["cal_archive"]))
                if prior:
                    counts["adjacent_budget_pairs"] += 1
                    for split in ("test", "cal"):
                        before = primary(prior[split + "_archive"])
                        after = primary(now[split + "_archive"])
                        check(
                            before is None or (after is not None and after >= before),
                            task,
                            cell,
                            pool,
                            split,
                            "nonmonotone archive",
                        )
                        counts[split + "_monotonicity_checks"] += 1
                        raw = primary(now[split])
                        check(
                            raw is None or (after is not None and after >= raw),
                            task,
                            cell,
                            pool,
                            split,
                            "archive omits same-cap choice",
                        )
                        counts[split + "_strict_primary_improvements"] += int(
                            raw is not None and after > raw
                        )
                    declines = []
                    for role in ("test", "cal", "locked", "locked_archive"):
                        a, b = primary(prior[role]), primary(now[role])
                        if a is not None and b is not None:
                            counts[role + "_comparable_pairs"] += 1
                            if b < a:
                                counts[role + "_declines"] += 1
                                declines.append(role)
                        elif a is not None:
                            counts[role + "_lost_qualification"] += 1
                    if declines:
                        regressions.append(
                            {
                                "task": task,
                                "pool": pool,
                                "from": prior_cell,
                                "to": cell,
                                "declines": declines,
                                "before": {k: snapshot(v) for k, v in prior.items()},
                                "after": {k: snapshot(v) for k, v in now.items()},
                            }
                        )
                    if plan_id(now["cal"]) != plan_id(now["cal_archive"]):
                        x, y = primary(now["locked"]), primary(now["locked_archive"])
                        higher = now["cal"] is None or primary(now["cal_archive"]) > primary(
                            now["cal"]
                        )
                        counts["cal_primary_changed" if higher else "cal_primary_tied"] += 1
                        if x is None or y is None:
                            outcome = "unqualified"
                        else:
                            outcome = "win" if y > x else "loss" if y < x else "tie"
                        if outcome == "tie":
                            cheaper = now["locked_archive"]["mean_ns"] < now["locked"]["mean_ns"]
                            counts["test_tie_and_cheaper"] += int(cheaper)
                        counts["changed_on_cal_test_" + outcome] += 1
                        changes.append(
                            {
                                "task": task,
                                "pool": pool,
                                "cell": cell,
                                "test_effect": outcome,
                                "cal_primary_changed": higher,
                                "original": snapshot(now["locked"]),
                                "reused": snapshot(now["locked_archive"]),
                            }
                        )
                prior, prior_cell = now, cell
    return {
        "scope": "Post-hoc union of all smaller and current percentage knots within each task, pool and family. Whole five-seed programs only. Ties after A ranking keep the largest knot.",
        "roles": "cal and test denote their own best qualified programs. locked denotes test outcomes of cal choices. _archive allows reuse. Null scores do not count as zero.",
        "summary": totals,
        "adjacent_declines": regressions,
        "changed_cal_choices_on_test": changes,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--output", type=Path, help="New file, defaults to RUN/audit.json")
    args = p.parse_args()
    root = args.run
    destination = args.output or root / "audit.json"
    if destination.exists():
        p.error(f"Audit output already exists: {destination}")
    inventory, selection, locks = verify_artifacts(root)
    curves = {"cal": [], "test": []}
    sums = {k: Counter() for k in curves}
    with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(trace, root, info) for info in inventory]
        for info, job in zip(inventory, jobs, strict=True):
            split, counts, rows = job.result()
            curves[split].extend(rows)
            sums[split].update(counts)
            print(split, info["task"], counts["rows"], flush=True)
    summary = review(root, curves, selection)
    check(verify_artifacts(root) == (inventory, selection, locks), "changed inputs")
    report = {
        "status": "passed",
        "run": str(root),
        "auditor_sha256": sha(Path(__file__)),
        "locks": locks,
        "inventory_sha256": INVENTORY,
        "tariff_sha256": SURFACE_SHA,
        "sample": "All stored rows, ordered results, physical bills, optimal cuts and aggregates",
        "scope": "Offline reconstruction. Backend call identities are inferred from the committed queue and widths. The trace stores only a hash of ordered result positions.",
        "traces": sums,
        "curves": {k: len(v) for k, v in curves.items()},
        "checks": summary,
        "digests": {f.name: sha(f) for f in sorted(root.glob("*.csv"))},
    }
    output = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(output)
    print("Passed", sum(x["rows"] for x in sums.values()), "records.", destination)


if __name__ == "__main__":
    main()
