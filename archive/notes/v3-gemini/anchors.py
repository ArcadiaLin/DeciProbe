"""Offline-only audit. Reads a redacted ledger, never credentials or prompts."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from hashlib import sha256

import numpy as np
from frames import check, file_id, load_json, write_json
from spec import CALL_CAP, HERE, MODELS, SEED, TASKS, TOKEN_CAP, WORK, N

INDEX = WORK / "index.json"
LOG = WORK / "ledger.jsonl"
OUTPUT = WORK / "matched.json"


def anchor_ids(f):
    check(f.split == "cal", "anchors restricted to calibration split")
    key = lambda i: sha256(f"{SEED}|{f.task}|{f.keys[i]}".encode()).digest()
    return np.array(sorted(range(f.n), key=key)[:N])


def audit(final=True):
    plan = load_json(WORK / "plan.json")
    check(plan["sha"]["index.json"] == file_id(INDEX), "modified index")
    index = load_json(INDEX)
    jobs = {j["fp"]: j for j in index}
    check(len(jobs) == len(index) == len(MODELS) * N * len(TASKS), "job count")
    records = {}
    tried = Counter()
    in_flight = {}
    first = None
    last = None
    counter = 0
    peak = 0
    attempts = 0
    cost = defaultdict(lambda: {"attempts": 0, "ok": 0, "tokens": 0, "hold": 0, "seconds": []})
    errors = Counter()
    script = file_id(HERE / "collect.py")
    protocol = file_id(HERE / "protocol.md")
    plan_hash = file_id(WORK / "plan.json")
    for line in LOG.read_text().splitlines():
        e = json.loads(line)
        fp = e["fp"]
        j = jobs[fp]
        i = e["i"]
        check(
            j["model"] == e["model"] and j["split"] == "cal" and fp not in records,
            "payload identity",
        )
        stat = cost[j["task"], j["model"]]
        if e["event"] == "start":
            if not first:
                first = e["utc"]
            check(
                e["script"] == script and e["protocol"] == protocol and e["plan"] == plan_hash,
                "source lock",
            )
            check(
                i == attempts and fp not in in_flight.values() and e["charge"] == 262144,
                "reservation",
            )
            check(tried[fp] < 3, "retry cap")
            tried[fp] += 1
            in_flight[i] = fp
            attempts += 1
            stat["attempts"] += 1
            counter += e["charge"]
            peak = max(peak, counter)
            check(attempts <= CALL_CAP and counter <= TOKEN_CAP, "budget")
        else:
            last = e["utc"]
            check(e["event"] == "finish" and in_flight.pop(i) == fp, "lost reservation")
            t = e["tokens"] or 0
            check(0 <= t <= e["charge"] <= 262144, "billing")
            stat["tokens"] += t
            stat["hold"] += e["charge"] - t
            stat["seconds"].append(e["seconds"])
            counter += e["charge"] - 262144
            if e["ok"]:
                check(
                    e["status"] == 200 and 0 <= e["p"] <= 1 and t > 0 and e["charge"] == t,
                    "response",
                )
                check("total_input_tokens" in e["usage_schema"], "expected billed field")
                records[fp] = e["p"]
                stat["ok"] += 1
            else:
                errors[e["error"]] += 1
    check(
        sum(r["tokens"] + r["hold"] for r in cost.values()) + len(in_flight) * 262144 == counter,
        "spent",
    )
    data = {}
    for task in TASKS:
        matched = []
        for r in sorted(
            [j for j in index if j["task"] == task and j["model"] == MODELS[0]],
            key=lambda j: j["rank"],
        ):
            matched.append(
                {"key": r["key"], "rank": r["rank"], "p": [None, None], "rendered": r["rendered"]}
            )
        check(len({r["key"] for r in matched}) == N, "sample size")
        data[task] = matched
    for j in index:
        r = data[j["task"]][j["rank"]]
        check(
            r["key"] == j["key"] and r["rank"] == j["rank"] and r["rendered"] == j["rendered"],
            "unequal input",
        )
        r["p"][MODELS.index(j["model"])] = records.get(j["fp"])
    summary = []
    for (task, model), s in cost.items():
        latency = s.pop("seconds")
        summary.append(
            {
                "task": task,
                "teacher": "G" + model[-1],
                **s,
                "usd": s["tokens"] / 1e7,
                "median_s": float(np.median(latency)) if latency else None,
                "p95_s": float(np.percentile(latency, 95)) if latency else None,
            }
        )
    check(len(records) <= len(index), "duplicates")
    print(
        "attempts",
        attempts,
        "valid",
        len(records),
        "peak",
        peak,
        "held/spent",
        counter,
        "input_tokens",
        sum(r["tokens"] for r in summary),
        "failures",
        dict(errors),
    )
    if final:
        check(
            not in_flight and len(records) == len(index), "still missing", len(index) - len(records)
        )
        write_json(
            OUTPUT,
            {
                "data": data,
                "cost": summary,
                "start": first,
                "end": last,
                "errors": dict(errors),
                "ledger": file_id(LOG),
                "token_peak": peak,
                "total_with_reserve": counter,
            },
        )
    return data


def paired(f, match):
    idx = anchor_ids(f)
    rows = match[f.task]
    check([r["key"] for r in rows] == f.keys[idx].tolist(), "anchor join")
    values = np.array([r["p"] for r in rows], dtype=float).T
    check(values.shape == (2, N) and np.all((values >= 0) & (values <= 1)), "pairing")
    return idx, values


if __name__ == "__main__":
    audit()
