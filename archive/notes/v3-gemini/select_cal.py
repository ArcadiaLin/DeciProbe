"""Fit and choose on cal only. Commit the resulting policies by content hash."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from anchors import OUTPUT, paired
from frames import CELLS, PATHS, PROGS, check, file_id, frame, load_json, write_json
from signals import decisions, learn, raw_table
from spec import HERE, SURFACES, TASKS, WORK

CAL = WORK / "choices"
CAL_LOCK = CAL / "lock.json"


def needed(mapper, references):
    # Only cross within the same sampling design. Fixed/full controls may
    # also use matched reference estimates independently of their calibration.
    common = ["9H.all", "9S.all"]
    if mapper in {"cat", "raw", "rank", "9H.all", "9S.all"}:
        return common + [key for key in references if key.endswith(".256")]
    group = mapper.split(".")[1]
    return common + [key for key in references if key.endswith("." + group)]


def score_rows(f, out):
    counts = np.zeros((len(CELLS), len(PROGS), f.n), dtype=np.float64)
    costs = np.zeros((len(CELLS), len(PROGS)), dtype=np.int64)
    seen = np.zeros_like(costs)
    for r, take in zip(f.rows, out, strict=True):
        if r["cap_ns"] is None:
            continue
        i, j = list(CELLS).index(r["cell"]), PROGS.index(r["program"])
        counts[i, j, take] += 1
        costs[i, j] += r["cost_ns"]
        seen[i, j] += 1
    check((seen == 5).all(), "not a seed average")
    return counts, costs


def select(f, raw, g, idx):
    heads, panels, refs = learn(f, raw, g, idx)
    scores = defaultdict(dict)
    choices = defaultdict(dict)
    exposure = {}
    for mapper, head in heads.items():
        out = decisions(f, raw, head)
        counts, fees = score_rows(f, out)
        relevant = needed(mapper, refs)
        for i, (cell, (penalty, _)) in enumerate(CELLS.items()):
            pid = f"{cell}/{mapper}"
            tot = counts[i].sum(axis=1)
            exposure[pid] = [int(x) for x in tot]
            for key in relevant:
                if key.startswith("sample-"):
                    ix, y = refs[key]
                    val = (counts[i][:, ix] @ ((2 + penalty) * y - penalty)) * (f.n / len(ix))
                else:
                    val = (2 + penalty) * (counts[i] @ refs[key]) - penalty * tot
                check(np.isfinite(val).all(), "value")
                winner = min(
                    range(len(PROGS)), key=lambda j: (-float(val[j]), int(fees[i, j]), PROGS[j])
                )
                choices[pid][key] = PROGS[winner]
                scores[pid][key] = (val / 5.0).tolist()
    return {
        "task": f.task,
        "source": f.source,
        "n": f.n,
        "calibration": heads,
        "estimator": panels,
        "scores": dict(scores),
        "choices": dict(choices),
        "returns": exposure,
        "fee_sums": fees.tolist(),
        "programs": list(PROGS),
    }


def verify(choices):
    import csv

    score = {}
    with (SURFACES / "cal.csv").open() as f:
        for r in csv.DictReader(f):
            t = r["task"]
            p = r["program"]
            c = r["cell"]
            if p in PROGS and t in TASKS and c in CELLS:
                check(r["qualified"] == "True" and r["executed"] == "5", "baseline status")
                h = float(r["ref_m"])
                if r["limit"]:
                    h = min(h, int(r["limit"]))
                check(
                    abs(
                        float(r["ref_u"])
                        + h
                        - choices[t]["scores"][c + "/cat"]["9H.all"][PROGS.index(p)]
                    )
                    < 1e-7,
                    "cal mean",
                )
                score[t, c, p] = (-float(r["ref_u"]), float(r["mean_ns"]), p)
    for t in TASKS:
        for c in CELLS:
            winner = min(PROGS, key=lambda p: score[t, c, p])
            check(winner == choices[t]["choices"][c + "/cat"]["9H.all"], "catalog winner")


def policies(task):
    lock = load_json(CAL_LOCK)
    p = CAL / f"{task}.json"
    check(
        file_id(p) == lock[p.name] and file_id(PATHS / "manifest.json") == lock["queues"],
        "modified lock",
    )
    return load_json(p)


def main():
    CAL.mkdir(exist_ok=False)
    match = load_json(OUTPUT)
    check(match["ledger"] == file_id(WORK / "ledger.jsonl"), "ledger changed")
    sources = [
        HERE / n
        for n in (
            "frames.py",
            "signals.py",
            "select_cal.py",
            "anchors.py",
            "spec.py",
            "protocol.md",
            "estimands.md",
        )
    ]
    lock = {p.name: file_id(p) for p in [*sources, OUTPUT, WORK / "baseline.json"]}
    lock["queues"] = file_id(PATHS / "manifest.json")
    result = {}
    for task in TASKS:
        f = frame(task, "cal")
        idx, g = paired(f, match["data"])
        result[task] = select(f, raw_table(f), g, idx)
        path = CAL / f"{task}.json"
        write_json(path, result[task])
        lock[path.name] = file_id(path)
        print(
            task,
            "maps",
            len(result[task]["calibration"]),
            "choices",
            sum(map(len, result[task]["choices"].values())),
        )
    verify(result)
    write_json(CAL_LOCK, lock)
    print("locked", file_id(CAL_LOCK))


if __name__ == "__main__":
    main()
