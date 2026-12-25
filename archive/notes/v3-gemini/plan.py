"""Bind the semantic prompt to four paid local S0 receipts. No credentials or calls."""

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import yaml
from spec import CALL_CAP, ENDPOINT, HERE, MODELS, SEED, SOURCE, TASKS, TOKEN_CAP, WORK, N

from experiments.v3_unified.data import ordered, read
from experiments.v3_unified.protocol import SNAPSHOT, TIERS
from system.layer2.acquisition.common import PROTOCOL, P, Request, canonical, digest, file_hash

CACHES = (
    Path("runs/e10-prototype-v2/cache/gemini_dm"),
    Path("runs/archive/scratch-2026-12-02/op01_explore/results/gemini_dm/cache"),
)


def make(task, meta, snap):
    c = read("candidates", task, "cal")
    ids = dict(zip(c["candidate_id"].to_pylist(), c["cid"].to_pylist(), strict=True))
    assert len(ids) == len(c) and len(set(ids.values())) == len(c)
    keys = sorted(ids, key=lambda s: sha256(f"{SEED}|{task}|{s}".encode()).digest())[:N]
    chosen = dict(zip(keys, range(N), strict=True))
    cal = {
        tier: ordered(read("s0", task, "cal", tier=tier), "cid", [ids[k] for k in keys]).to_pylist()
        for tier in TIERS
    }
    assert file_hash(Path(meta["path"])) == meta["sha256"]
    prompt = {}
    with Path(meta["path"]).open() as f:
        for line in f:
            row = json.loads(line)
            key = row["id"]
            if key not in chosen:
                continue
            assert row["split"] == "cal" and key not in prompt
            bindings = meta["bindings"]
            assert set(row["inputs"]) == set(bindings)
            for name, b in bindings.items():
                assert set(row["inputs"][name]) == set(b["fields"])
            value = P.build_tdecision_item(PROTOCOL, meta, row["inputs"])
            assert value[2] == {"false": "False", "true": "True"}
            prompt[key] = Request(task, "cal", "S0", key, (key,), value)
    assert len(prompt) == N
    seen = set()
    path = SOURCE / "snapshot" / f"{task}.jsonl"
    assert file_hash(path) == snap["files"][task]
    with path.open() as f:
        for line in f:
            if '"structure":"S0"' not in line:
                continue
            r = json.loads(line)
            key = r["candidate_id"]
            tier = r["tier"]
            if key not in chosen:
                continue
            assert r["split"] == "cal" and (key, tier) not in seen and tier in TIERS
            req = prompt[key]
            h = req.input_hash()
            assert r["rendered_input_hash"] == h and r["fingerprint"] == req.fingerprint(
                snap["models"][tier], h
            )
            rec = cal[tier][chosen[key]]
            assert (
                r["prompt_tokens"] == rec["prompt_tokens"]
                and abs(r["prob_true"] - rec["prob_true"]) < 1e-7
            )
            seen.add((key, tier))
    assert len(seen) == len(TIERS) * N
    jobs = []
    for i, key in enumerate(keys):
        req = prompt[key]
        state, question, _ = req.prompt
        for model in MODELS:
            payload = {
                "model": model,
                "input": state,
                "questions": {"verdict": {"type": "noul", "instructions": question}},
            }
            scope = {"endpoint": ENDPOINT, "payload": payload}
            e10key = sha256(
                json.dumps(scope, sort_keys=True, ensure_ascii=False).encode()
            ).hexdigest()
            hits = [str(d) for d in CACHES if (d / f"{e10key}.json").exists()]
            if hits:
                raise ValueError("Inspect existing payload and reuse before dispatch")
            jobs.append(
                {
                    "task": task,
                    "rank": i,
                    "key": key,
                    "split": "cal",
                    "model": model,
                    "rendered": req.input_hash(),
                    "fp": digest(scope),
                    "payload": payload,
                }
            )
    return jobs


def main():
    if not __debug__:
        raise ValueError("assertions required")
    report = json.loads((WORK / "local-plan.json").read_text())
    assert report["forward_passes"] == 0
    cfg = yaml.safe_load((WORK / "local.yaml").read_text())
    snap = json.loads((SOURCE / "snapshot/manifest.json").read_text())
    assert snap.pop("version") == digest(snap) == SNAPSHOT and snap["protocol"] == PROTOCOL
    instructions = yaml.safe_load(Path("docs/designs/workload-instructions.yaml").read_text())
    jobs = []
    for task in TASKS:
        meta = next(x for x in cfg["dataset"]["tasks"] if x["task_id"] == task)
        assert meta["predicate"] in instructions["tasks"][task]["predicates"].values()
        jobs.extend(make(task, meta, snap))
        print(task, N, "matched")
    jobs.sort(key=lambda r: (r["rank"], TASKS.index(r["task"]), r["model"]))
    # Deduplicate identical model/input/question requests, even across distinct IDs.
    payloads = {x["fp"]: x["payload"] for x in jobs}
    keys = [{k: v for k, v in r.items() if k != "payload"} for r in jobs]
    assert len(keys) == N * len(TASKS) * len(MODELS) and len(payloads) <= CALL_CAP
    p = WORK / "private-payloads.json"
    j = WORK / "index.json"
    p.write_text(canonical(payloads))
    j.write_text(canonical(keys))
    manifest = {
        "protocol": PROTOCOL,
        "split": "cal",
        "endpoint": ENDPOINT,
        "models": MODELS,
        "tasks": TASKS,
        "snapshot": SNAPSHOT,
        "rank_seed": SEED,
        "paired_keys": N * len(TASKS),
        "requests": len(payloads),
        "dedup": len(jobs) - len(payloads),
        "cache_sizes": [sum(1 for _ in d.glob("*.json")) for d in CACHES],
        "matched_cache": 0,
        "token_cap": TOKEN_CAP,
        "attempt_cap": CALL_CAP,
        "requests_by_model": dict(Counter(q["model"] for q in payloads.values())),
        "sha": {
            f.name: file_hash(f)
            for f in (
                j,
                p,
                WORK / "local-plan.json",
                WORK / "local.yaml",
                HERE / "spec.py",
                HERE / "plan.py",
            )
        },
    }
    with (WORK / "plan.json").open("x") as f:
        f.write(canonical(manifest))
    print("External", len(payloads), manifest["cache_sizes"], "plan", file_hash(WORK / "plan.json"))


if __name__ == "__main__":
    main()
