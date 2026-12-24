"""Main4 workers. One exclusive local DM per GPU, one resumable store per tier/task.

Run from repo root, after saving the original acquisition plan to BASE/plan.json.
Task selection never changes the full custom dataset identity or the request order
within a frozen group. Worker and merge use the stock acquisition store format.
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path

import yaml

from system.layer2.acquisition.common import canonical, digest, file_hash
from system.layer2.acquisition.engine import settings
from system.layer2.acquisition.live import local_executor
from system.layer2.acquisition.store import store

BASE = Path("runs/main4/collect-a")
PROTO = Path("experiments/main4/configs/protocol.yaml")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(canonical(obj) + "\n")
    tmp.replace(path)


def log(event, **data):
    print(canonical({"utc": datetime.now(UTC).isoformat(), "event": event, **data}), flush=True)


def frozen():
    protocol = yaml.safe_load(PROTO.read_text())
    wa = protocol["workloads"]["workload_a"]
    cfg = yaml.safe_load(Path(wa["acquisition_config"]).read_text())
    src, meta, tasks, sizes, _, _ = settings(cfg)
    m = json.loads((Path(wa["workload_dir"]) / "manifest.json").read_text())
    plan = json.loads((BASE / "plan.json").read_text())
    ref = m["acquisition_plan"]
    if not (
        meta["inventory"]
        == wa["inventory_sha256"]
        == ref["inventory"]
        == plan["inventory"]
        == m["context_validation"]["inventory"]
        and plan["missing"] == ref["missing"]
        and plan["forward_passes"] == m["context_validation"]["checked"] == 4796576
        and set(tasks) == {r["id"] for r in wa["tasks"]}
        and list(meta["models"]) == protocol["model_pool"]["tiers"]
        and meta["witness_version"] == protocol["model_pool"]["witness_version"]
        and meta["protocol"] == protocol["model_pool"]["protocol"]
        and meta["structures"] == {"S0": True, "S1": [4, 8], "S2": [4, 8]}
    ):
        raise ValueError("frozen inventory or protocol mismatch")
    return cfg, src, meta, sizes, ref["surface_estimate"]


def approved_idle(gpu):
    """One local grant, scoped to this run's original acquisition plan file."""
    grant = BASE / "exclusive-gpu5.json"
    if gpu != 5 or not grant.is_file() or (BASE / "coverage.json").exists():
        return None
    baseline = json.loads(grant.read_text())
    plan = BASE / "plan.json"
    if (
        baseline.get("gpu") != gpu
        or baseline.get("mib") != 1899
        or baseline.get("plan_sha256") != file_hash(plan)
        or baseline.get("plan_ctime_ns") != plan.stat().st_ctime_ns
    ):
        return None
    return baseline


def check_idle(gpu):
    if gpu not in range(6):
        raise ValueError("unauthorized device")
    from system.layer2.acquisition.live import check_gpu_exclusive

    check_gpu_exclusive(gpu, idle_baseline=approved_idle(gpu))
    busy = subprocess.check_output(
        ["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    if busy:
        raise RuntimeError(f"GPU {gpu} has compute processes {busy}")


def shard(tier, task):
    return BASE / tier / f"{task}.sqlite"


def work_items(src, meta, sizes, tier, task, cache, counts):
    for r in src.requests(task, meta["structures"], sizes):
        if r.singleton:
            continue
        counts[r.kind] += 1
        key = r.fingerprint(meta["models"][tier], r.input_hash())
        if cache.get(key, len(r.prompt[2])) is None:
            yield r, key, None


def collect_task(src, meta, sizes, tier, task, cache, live, runtime, expected, path):
    counts = Counter()
    n_target = sum(expected[k] for k in ("S0", "S1", "S2"))
    done = cache.db.execute("SELECT count(*) FROM observations").fetchone()[0]
    log("begin", task=task, tier=tier, target=n_target, resumed=done)
    wall = time.monotonic()
    base_done = done
    batch = runtime["batch_size"]
    high = runtime.get("concurrency", 1)
    low = max(1, high // 2)
    # Use only planned calls. Exclude warmup; balance order to limit length drift.
    trials = [high, high, low, low, high, low, high, high, low]
    speed = {c: [] for c in (high, low)}
    selected = high
    for retry in range(3):
        counts.clear()
        jobs = work_items(src, meta, sizes, tier, task, cache, counts)
        batches = batched(jobs, batch)

        def prepare(chunk):
            actions, backend = live.prepare(chunk)
            if [a.key for a in actions] != [j[1] for j in chunk]:
                raise ValueError("preparation changed request keys")
            return actions, backend

        failures_total = 0
        with ThreadPoolExecutor(max_workers=1) as cpu:
            chunk = next(batches, None)
            pending = cpu.submit(prepare, chunk) if chunk else None
            while pending:
                actions, backend = pending.result()
                # Prefetch CPU encoding, never issue a second overlapping GPU batch.
                kind, k = chunk[0][0].kind, chunk[0][0].k
                chunk = next(batches, None)
                pending = cpu.submit(prepare, chunk) if chunk else None
                if shutil.disk_usage(BASE).free < 12 * 2**30 or (BASE / "STOP").exists():
                    raise RuntimeError("low disk or operator stop")
                keys = [a.key for a in actions]
                concurrency = trials[0] if trials else selected
                backend.concurrency = concurrency
                tokens = sum(a.tokens for a in actions)
                details = {
                    "model": meta["models"][tier],
                    "inventory": meta["inventory"],
                    "runtime": runtime | {"concurrency": concurrency},
                    "task": task,
                    "tokens": tokens,
                    "first_kind": kind,
                    "first_k": k,
                    "retry": retry,
                }
                attempt = cache.start(tier, keys, details)
                obs = backend.execute(actions)
                failed, sec = cache.finish(attempt, actions, obs)
                if trials and not failed and len(keys) == batch and sec > 0:
                    if len(trials) < 9:
                        speed[concurrency].append(tokens / sec)
                    trials.pop(0)
                    if not trials:
                        from statistics import median

                        rates = {c: median(values) for c, values in speed.items()}
                        selected = low if rates[low] >= 0.98 * rates[high] else high
                        log("throughput", task=task, tier=tier, tokens_s=rates, selected=selected)
                failures_total += len(failed)
                done += len(keys) - len(failed)
                if attempt <= 5 or attempt % 10 == 0 or failed:
                    log(
                        "batch",
                        task=task,
                        tier=tier,
                        done=done,
                        target=n_target,
                        batch=attempt,
                        failures=len(failed),
                        tokens=tokens,
                        seconds=round(sec, 4),
                        tokens_s=round(tokens / max(sec, 1e-9)),
                        requests_s=round((done - base_done) / (time.monotonic() - wall), 2),
                    )
                if len(failed) >= max(1, len(keys) // 4) or failures_total > 128:
                    raise RuntimeError(f"systematic failure on {task} batch {attempt}")
        if not failures_total:
            break
    if counts != Counter({k: expected[k] for k in ("S0", "S1", "S2")}) or done != n_target:
        raise RuntimeError(f"incomplete shard {tier}/{task}: {counts}, {done}/{n_target}")
    report = {
        "tier": tier,
        "task": task,
        "done": done,
        "counts": {k: counts[k] for k in ("S0", "S1", "S2")},
        "identity": digest(meta),
        "accounting": cache.accounting(),
        "sha256": file_hash(path),
    }
    write_json(path.with_suffix(".done.json"), report)
    log("complete", **report)


def worker(tier, gpu, first=None):
    _, src, meta, sizes, estimate = frozen()
    if tier not in meta["models"]:
        raise ValueError(tier)
    tasks = estimate["by_task_card_minutes"]
    if first and first not in tasks:
        raise ValueError(first)
    provenance = {
        "gpu": gpu,
        "pid": os.getpid(),
        "tier": tier,
        "identity": digest(meta),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "worker_sha256": file_hash(Path(__file__)),
        "port": 31140 + gpu,
    }
    log("worker", **provenance)
    live = None
    with ExitStack() as stack:
        for task in sorted(tasks, key=lambda t: (t != first, -tasks[t], t)):
            path = shard(tier, task)
            marker = path.with_suffix(".done.json")
            if marker.exists():
                continue
            with ExitStack() as claim:
                try:
                    cache = claim.enter_context(store(path, True))
                except BlockingIOError:
                    continue
                if marker.exists():
                    continue
                if (BASE / "STOP").exists():
                    break
                cache.mode("local_dm")
                if live is None:
                    check_idle(gpu)
                    grant = approved_idle(gpu)
                    if grant:
                        provenance["idle_baseline"] = grant
                    live = stack.enter_context(
                        local_executor(tier, meta, provenance, idle_baseline=grant)
                    )
                    log("ready", **provenance)
                long_text = task == "biodex_reaction" or task.startswith("enron_")
                live.concurrency = 16 if long_text else 32
                runtime = dict(
                    provenance, concurrency=live.concurrency, batch_size=64 if long_text else 128
                )
                collect_task(
                    src,
                    meta,
                    sizes,
                    tier,
                    task,
                    cache,
                    live,
                    runtime,
                    estimate["per_tier_requests_by_task"][task],
                    path,
                )
    log("worker_exit", **provenance)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tier")
    ap.add_argument("gpu", type=int)
    ap.add_argument("--first")
    args = ap.parse_args()
    worker(args.tier, args.gpu, args.first)
