"""Reconstruct A's eight direct programs using public queue features and exact v2 prices.
The host reads only identities, public order and token counts. No probabilities, references
or gold are queried in this pass. The 'all' routes are isolated, uncapped controls.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from spec import HERE, TASKS, WORK

from experiments.v3_unified.data import inventory, ordered, sha, surface, verify_inputs
from experiments.v3_unified.protocol import ROOT, SEEDS, TIERS, K
from system.v3.prefix_cost import prefix_table, prices_ns

PATHS = WORK / "queues"
CELLS = {"bal-30": (1, 30), "hp-30": (5, 30), "limit-60": (1, 60)}
ORDERS = ("random", "lexical")
PROGS = tuple(f"{o}-{t}" for o in ORDERS for t in range(4))
FULL = tuple(f"all-{t}" for t in range(4))


def check(good, *info):
    if not good:
        raise ValueError(info)


def file_id(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def id_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i4").tobytes()).hexdigest()


def write_json(path, doc):
    with Path(path).open("x") as f:
        json.dump(doc, f, sort_keys=True, ensure_ascii=False, allow_nan=False)


def load_json(path):
    return json.loads(Path(path).read_bytes())


def table(name, task, split, columns, **where):
    check(task in TASKS and split in ("cal", "test"), "outside pilot")
    tests = {"task": task, "split": split, **where}
    return pq.read_table(
        ROOT / "tables" / f"{name}.parquet",
        columns=columns,
        filters=[(k, "=", v) for k, v in tests.items()],
        use_threads=False,
    )


def candidates(task, split, extra=()):
    return table("candidates", task, split, ["cid", "candidate_id", *extra]).sort_by("candidate_id")


def make(task, split):
    info = next(r for r in inventory() if (r["task"], r["split"]) == (task, split))
    c = candidates(
        task, split, ["bm25"] + [f"{o}_rank_{s}" for s in SEEDS for o in ("random", "bm25")]
    )
    n = len(c)
    ids = c["cid"].to_pylist()
    keys = c["candidate_id"].to_pylist()
    check(len(set(ids)) == len(set(keys)) == n == int(info["candidates"]), "ids")
    lexical = c["bm25"].to_numpy()
    prices = []
    tariff = surface()
    for tier in TIERS:
        rows = table("s0", task, split, ["cid", "prompt_tokens"], tier=tier)
        check(len(rows) == n, "missing local lengths")
        lengths = ordered(rows, "cid", ids)["prompt_tokens"].to_numpy()
        prices.append(prices_ns(tariff, tier, "S0", lengths))
    basis = int(prices[0][:, 31].sum())
    orders = {}
    for s in SEEDS:
        rank = c[f"random_rank_{s}"].to_numpy()
        order = np.argsort(rank)
        check(np.array_equal(rank[order], np.arange(n)), "random")
        orders[f"random-{s}"] = order
        lex = order[np.argsort(-lexical[order], kind="stable")]
        check(np.array_equal(c[f"bm25_rank_{s}"].to_numpy()[lex], np.arange(n)), "lexical")
        orders[f"lexical-{s}"] = lex
    orders["all-0"] = np.arange(n)
    rows = []
    for key, order in orders.items():
        name, s = key.split("-")
        full = name == "all"
        for tier, price in enumerate(prices):
            table0 = prefix_table(price[order])
            program = f"{name}-{tier}"
            for cell, (penalty, percent) in CELLS.items():
                cap = None if full else basis * percent // 100
                count = n if full else table0.affordable(cap)
                paid = order[:count]
                fee = int(table0.costs[count])
                widths = table0.widths(count)
                check(
                    sum(widths) == count
                    and all(1 <= w <= 64 for w in widths)
                    and (full or (fee <= cap and not (table0.costs[count + 1 :] <= cap).any())),
                    "cap",
                )
                check(int(price[paid, np.repeat(widths, widths) - 1].sum()) == fee, "charge")
                rows.append(
                    {
                        "cell": cell,
                        "program": program,
                        "tier": tier,
                        "queue": key,
                        "seed": int(s),
                        "fp": penalty,
                        "k": K.get(task, 100) if cell == "limit-60" else None,
                        "cap_ns": cap,
                        "count": count,
                        "cost_ns": fee,
                        "paid": id_hash(paid),
                        "widths": list(map(int, widths)),
                    }
                )
    doc = {
        "task": task,
        "split": split,
        "source": info["source"],
        "n": n,
        "basis": basis,
        "rows": rows,
    }
    dest = PATHS / f"{split}-{task}.json"
    write_json(dest, doc)
    np.savez_compressed(
        dest.with_suffix(".npz"), cids=np.asarray(ids), keys=np.asarray(keys), **orders
    )
    print(task, split, n, len(rows))


@dataclass
class Frame:
    task: str
    split: str
    source: str
    n: int
    rows: list
    cids: np.ndarray
    keys: np.ndarray
    orders: dict

    def paid(self, r):
        return self.orders[r["queue"]][: r["count"]]


def frame(task, split):
    path = PATHS / f"{split}-{task}.json"
    meta = load_json(PATHS / "manifest.json")
    for p in (path, path.with_suffix(".npz")):
        check(sha(p) == meta[p.name], "modified queues")
    doc = load_json(path)
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        obj = Frame(
            task,
            split,
            doc["source"],
            doc["n"],
            doc["rows"],
            f["cids"],
            f["keys"],
            {k: f[k] for k in f.files if k not in ("keys", "cids")},
        )
    for row in obj.rows:
        check(id_hash(obj.paid(row)) == row["paid"], "paid IDs")
    return obj


def main():
    verify_inputs()
    PATHS.mkdir(exist_ok=False)
    for split in ("cal", "test"):
        for task in TASKS:
            make(task, split)
    write_json(
        PATHS / "manifest.json", {p.name: sha(p) for p in [*PATHS.iterdir(), HERE / "frames.py"]}
    )


if __name__ == "__main__":
    main()
