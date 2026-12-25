"""A read-only check. The frozen A score fields are deliberately not returned."""

import csv
import gzip
import json

from frames import CELLS, PROGS, check, file_id, frame, id_hash, write_json
from signals import decisions, fixed, raw_table
from spec import SURFACES, TASKS, WORK


def primary(task, split):
    path = SURFACES / f"{split}-{task}.jsonl.gz"
    check((SURFACES / f"{split}-{task}.done").read_text().startswith(file_id(path)), "changed A")
    with gzip.open(path, "rt") as fd:
        for line in fd:
            r = json.loads(line)
            if r["cell"] in CELLS and r["program"] in PROGS:
                check(
                    r["status"] == "frozen" and r["split"] == split and r["task"] == task, "status"
                )
                yield {
                    k: r[k]
                    for k in (
                        "cell",
                        "seed",
                        "program",
                        "n",
                        "count",
                        "parts",
                        "limit",
                        "cost_ns",
                        "cap_ns",
                        "returned",
                    )
                }


def verify(task, split):
    f = frame(task, split)
    raw = raw_table(f)
    outputs = decisions(f, raw, fixed(task)["cat"])
    traces = {(r["cell"], r["seed"], r["program"]): r for r in primary(task, split)}
    check(len(traces) == 120, "missing baseline paths")
    gain = {}
    totals = {"rows": 0, "calls": 0, "ns": 0, "returned": 0}
    for r, out in zip(f.rows, outputs, strict=True):
        if r["program"] not in PROGS:
            continue
        key = r["cell"], r["seed"], r["program"]
        base = traces.pop(key)
        check(base["parts"] == [[r["tier"], r["widths"], r["cost_ns"]]], key, "batches")
        check(
            base["limit"] == r["k"]
            and base["n"] == f.n
            and all(base[k] == r[k] for k in ("count", "cost_ns", "cap_ns")),
            key,
            "fees",
        )
        check(id_hash(out) == base["returned"], task, key, "output")
        totals["rows"] += 1
        totals["calls"] += r["count"]
        totals["returned"] += len(out)
        totals["ns"] += r["cost_ns"]
        if split == "cal":
            pair = r["cell"], r["program"]
            tp = int((raw[3, out] >= 0.5).sum())
            value = 2 * tp - r["fp"] * (len(out) - tp)
            gain[pair] = gain.get(pair, 0) + value
    check(not traces, "unmatched")
    if split == "cal":
        with (SURFACES / "cal.csv").open() as fd:
            for row in csv.DictReader(fd):
                pair = row["cell"], row["program"]
                if row["task"] == task and pair in gain:
                    h = int((raw[3] >= 0.5).sum())
                    if row["limit"]:
                        h = min(h, int(row["limit"]))
                    check(
                        round(5 * (float(row["ref_u"]) + h)) == gain.pop(pair), pair, "cal utility"
                    )
        check(not gain, "missing aggregates")
    return totals


def main():
    out = {}
    for split in ("cal", "test"):
        for task in TASKS:
            out[f"{split}-{task}"] = verify(task, split)
    print({k: sum(v[k] for v in out.values()) for k in next(iter(out.values()))})
    write_json(WORK / "baseline.json", out)


if __name__ == "__main__":
    main()
