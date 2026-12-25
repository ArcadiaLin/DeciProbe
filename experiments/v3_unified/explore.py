"""Build the offline A report from frozen outputs. No candidate identities are exported."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from .common import encode, read
from .data import sha
from .protocol import POOLS


def build(root, out):
    doc = read(root / "manifest.json")
    if doc["step"] != "A" or doc["pools"] != {k: list(v) for k, v in POOLS.items()}:
        raise ValueError("not the Step A artifact")
    rows = defaultdict(lambda: defaultdict(dict))
    with (root / "test.csv").open() as f:
        for r in csv.DictReader(f):
            name = r["program"]
            values = (
                [float(r[f]) for f in ("mean_ns", "ref_u", "gold_u", "ref_loss", "count", "passed")]
                if r["mean_ns"]
                else []
            )
            rows[r["task"]][r["cell"]][name] = values
    pools = defaultdict(dict)
    with (root / "pools.csv").open() as f:
        for r in csv.DictReader(f):
            pools[r["task"]][r["cell"], r["pool"]] = (r["selected"], r["oracle"])
    packed = {}
    for t, group in rows.items():
        packed[t] = {}
        for cell, plans in group.items():
            if len(plans) != 32:
                raise ValueError("incomplete table")
            packed[t][cell] = {"plans": plans, "compare": {k: pools[t][cell, k] for k in POOLS}}
    with (root / "test.csv").open() as f:
        for r in csv.DictReader(f):
            c = packed[r["task"]][r["cell"]]
            c["cap"] = int(r["cap_ns"])
            c["n"] = int(r["n"])
            c["k"] = int(r["limit"]) if r["limit"] else None
    page = Path(__file__).with_name("explore.html").read_text()
    payload = encode({"tasks": packed, "pools": POOLS}).replace("<", r"\u003c")
    page = page.replace("__DATA__", payload).replace("__SHA__", sha(root / "selection.json")[:16])
    with out.open("x") as f:
        f.write(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    build(a.root, a.out)
