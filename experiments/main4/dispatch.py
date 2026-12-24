"""Main4 local scheduler. Run as one user service, from the repository root."""

import csv
import json
import shutil
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path

from system.layer2.acquisition.store import store

from .collect import BASE, approved_idle, check_idle, frozen, log, shard, write_json

PERIOD = 50 * 60
GPUS = range(6)


def output(*args):
    return subprocess.check_output(args, text=True, timeout=30).strip()


def inventory():
    def query(key):
        lines = output("nvidia-smi", "--query-" + key, "--format=csv,noheader,nounits")
        return csv.reader(lines.splitlines(), skipinitialspace=True)

    cards = {
        uuid: {
            "gpu": int(idx),
            "used_mib": int(mem),
            "utilization": int(util),
            "processes": [],
            "containers": [],
        }
        for idx, uuid, mem, util in query("gpu=index,uuid,memory.used,utilization.gpu")
        if int(idx) in GPUS
    }
    for uuid, pid, mem, cmd in query("compute-apps=gpu_uuid,pid,used_memory,process_name"):
        if uuid in cards:
            cards[uuid]["processes"].append({"pid": int(pid), "mib": int(mem), "cmd": cmd})
    ids = output("docker", "ps", "-q").split()
    if ids:
        for line in output(
            "docker", "inspect", "-f", "{{.Name}} {{json .HostConfig.DeviceRequests}}", *ids
        ).splitlines():
            name, devices = line.split(" ", 1)
            for req in json.loads(devices) or []:
                if not any("gpu" in caps for caps in req["Capabilities"]):
                    continue
                for uuid, row in cards.items():
                    selected = req.get("DeviceIDs") or []
                    if not selected or uuid in selected or str(row["gpu"]) in selected:
                        row["containers"].append(name)
    by_gpu = {card["gpu"]: card for card in cards.values()}
    if set(by_gpu) != set(GPUS):
        raise RuntimeError("unexpected GPU inventory")
    return by_gpu


def idle(card):
    if card["processes"] or card["containers"] or card["utilization"] > 5:
        return False
    if card["used_mib"] <= 512:
        return True
    baseline = approved_idle(card.get("gpu"))
    if not baseline or card["used_mib"] != baseline["mib"] or card["utilization"]:
        return False
    try:
        check_idle(card["gpu"])
    except RuntimeError:
        return False
    return True


def active():
    result = {}
    for gpu in GPUS:
        pid = int(
            output("systemctl", "--user", "show", f"main4-acq-g{gpu}", "-p", "MainPID", "--value")
        )
        if pid:
            try:
                argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
            except FileNotFoundError:
                continue
            i = argv.index("experiments.main4.collect")
            if int(argv[i + 2]) != gpu:
                raise RuntimeError("worker device mismatch")
            result[gpu] = argv[i + 1]
    return result


def locked(path):
    path = path.with_suffix(".sqlite.lock")
    if path.exists():
        with path.open("r") as f:
            try:
                flock(f, LOCK_EX | LOCK_NB)
            except BlockingIOError:
                return True
    return False


def progress(estimate):
    rows = {}
    for tier, hours in estimate["by_tier_card_hours"].items():
        tasks = {}
        for task, minutes in estimate["by_task_card_minutes"].items():
            path = shard(tier, task)
            info = estimate["per_tier_requests_by_task"][task]
            count = sum(info[k] for k in ("S0", "S1", "S2"))
            marker = path.with_suffix(".done.json")
            row = {
                "target": count,
                "done": 0,
                "complete": marker.exists(),
                "claimed": locked(path),
                "card_seconds": 0,
                "settled_tokens": 0,
                "unsettled_batches": 0,
                "failures": 0,
            }
            if path.exists() and path.stat().st_size:
                with store(path) as cache:
                    db = cache.db
                    db.execute("BEGIN")
                    row.update(cache.accounting())
                    row["done"] = db.execute("SELECT count(*) FROM observations").fetchone()[0]
                    row["settled_tokens"] = db.execute(
                        "SELECT total(json_extract(execution,'$.tokens')) FROM attempts WHERE seconds IS NOT NULL AND results='{}'"
                    ).fetchone()[0]
                    row["failures"] = db.execute(
                        "SELECT count(*) FROM attempts, json_each(attempts.results) WHERE results!='{}'"
                    ).fetchone()[0]
            fraction = row["settled_tokens"] / info["prompt_tokens_per_tier"]
            row["hours_left"] = (
                0
                if row["complete"]
                else max(0, 1 - fraction) * minutes / 60 * hours / estimate["total_card_hours"]
            )
            tasks[task] = row
        rows[tier] = tasks
    return rows


def next_shard(rows, workers):
    running = Counter(workers.values())
    choices = []
    for tier, tasks in rows.items():
        free = [
            (r["hours_left"], task)
            for task, r in tasks.items()
            if not r["complete"] and not r["claimed"]
        ]
        if free:
            remaining = sum(r["hours_left"] for r in tasks.values())
            choices.append((remaining / (1 + running[tier]), tier, max(free)[1]))
    return max(choices)[1:] if choices else None


def launch(gpu, tier, task):
    check_idle(gpu)
    subprocess.run(
        [
            "systemd-run",
            "--user",
            f"--unit=main4-acq-g{gpu}",
            "--collect",
            f"--property=WorkingDirectory={Path.cwd()}",
            f"--property=StandardOutput=append:{BASE.resolve()}/gpu{gpu}.log",
            "--property=StandardError=inherit",
            "--property=TimeoutStopSec=180",
            "--setenv=OPENBLAS_NUM_THREADS=1",
            "--setenv=OMP_NUM_THREADS=1",
            "--setenv=TOKENIZERS_PARALLELISM=false",
            sys.executable,
            "-u",
            "-m",
            "experiments.main4.collect",
            tier,
            str(gpu),
            "--first",
            task,
        ],
        check=True,
    )
    log("launch", gpu=gpu, tier=tier, first=task)


def summarize(rows, workers):
    stats = {}
    for tier, tasks in rows.items():
        stats[tier] = {
            k: sum(r[k] for r in tasks.values())
            for k in (
                "done",
                "target",
                "unsettled_batches",
                "failures",
                "card_seconds",
                "hours_left",
                "complete",
            )
        }
    hours_left = sum(t["hours_left"] for t in stats.values())
    longest = max(r["hours_left"] for tasks in rows.values() for r in tasks.values())
    return {
        "workers": workers,
        "tiers": stats,
        "total_done": sum(t["done"] for t in stats.values()),
        "surface_eta_hours": max(longest, hours_left / len(workers)) if workers else None,
    }


def supervise():
    estimate = frozen()[4]
    next_scan = next_report = 0
    previous = {}
    admitted = set()
    starts = {gpu: [] for gpu in GPUS}
    while not (BASE / "STOP").exists():
        now = time.monotonic()
        try:
            workers = active()
            poll = now >= next_scan
            if poll or previous != workers or now >= next_report:
                rows = progress(estimate)
                summary = summarize(rows, workers)
                write_json(
                    BASE / "progress.json", dict(summary, shards=rows, timestamp=time.time())
                )
                log("progress", **summary)
                next_report = now + 300
                if poll or previous.keys() - workers.keys():
                    cards = inventory()
                    log("inventory", cards=cards)
                    if poll:
                        admitted = {g for g in GPUS if g in workers or idle(cards[g])}
                        next_scan = now + PERIOD
                    else:
                        admitted = {g for g in admitted if g in workers or idle(cards[g])}
                if (
                    all(r["complete"] for tasks in rows.values() for r in tasks.values())
                    and not workers
                ):
                    log("collected", cards=inventory())
                    return
                for g in sorted(admitted - workers.keys()):
                    target = next_shard(rows, workers)
                    if not target or shutil.disk_usage(BASE).free < 12 * 2**30:
                        break
                    starts[g] = [s for s in starts[g] if now - s < 3600]
                    if len(starts[g]) >= 3:
                        log("retry_limit", gpu=g)
                        continue
                    if not idle(inventory()[g]):
                        admitted.discard(g)
                        continue
                    tier, task = target
                    starts[g].append(now)
                    launch(g, tier, task)
                    rows[tier][task]["claimed"] = True
                    workers[g] = tier
            previous = workers
        except (
            OSError,
            RuntimeError,
            ValueError,
            subprocess.SubprocessError,
            sqlite3.Error,
        ) as exc:
            log("scheduler_error", error=repr(exc))
            time.sleep(30)
        time.sleep(10)


if __name__ == "__main__":
    with (BASE / "dispatch.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        supervise()
