"""Summarize physical acquisition from the verified attempt ledger, including retries.

The CPU replay's modeled charges never enter this report. Run after freeze.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import yaml

from system.layer2.acquisition.common import file_hash
from system.layer2.acquisition.store import store

from .collect import BASE, log, write_json
from .grid import PROTOCOL, WA


def summarize_attempts(db):
    by_job, by_tier, by_device, by_concurrency = (defaultdict(Counter) for _ in range(4))
    totals = Counter(unsettled_batches=0, requests_in_unsettled_batches=0, failed_requests=0)
    failures = Counter()
    hashes = set()
    for tier, requests, execution, results, seconds in db.execute(
        "SELECT model,request_keys,execution,results,seconds FROM attempts ORDER BY id"
    ):
        meta = json.loads(execution)
        keys = json.loads(requests)
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate dispatch within acquisition batch")
        rt = meta["runtime"]
        device = str(rt["gpu"])
        hashes.add(rt["worker_sha256"])
        row = Counter(batches=1, planned_in_attempts=len(keys), tokens_in_attempts=meta["tokens"])
        if seconds is None:
            # A crash between dispatch and settlement leaves the actual
            # completion and charge unknown. Never treat it as a free attempt.
            row.update(unsettled_batches=1, requests_in_unsettled_batches=len(keys))
        else:
            errors = json.loads(results)
            if seconds < 0 or not errors.keys() <= set(keys):
                raise ValueError("invalid acquisition settlement")
            failures.update(str(v) for v in errors.values())
            row.update(
                successes=len(keys) - len(errors),
                failed_requests=len(errors),
                measured_gpu_s=seconds,
                settled_tokens=meta["tokens"],
            )
        totals.update(row)
        by_job[f"{tier}/{meta['task']}"].update(row)
        by_tier[tier].update(row)
        by_device[device].update(row)
        by_concurrency[f"{tier}/gpu{device}/c{rt['concurrency']}"].update(row)
    for counter in (
        totals,
        *by_job.values(),
        *by_device.values(),
        *by_tier.values(),
        *by_concurrency.values(),
    ):
        if counter["measured_gpu_s"] > 0:
            counter["settled_tokens_per_s"] = counter["settled_tokens"] / counter["measured_gpu_s"]
    return {
        "totals": dict(totals),
        "by_job": dict(by_job),
        "by_device": dict(by_device),
        "by_tier": dict(by_tier),
        "by_concurrency": dict(by_concurrency),
        "failed_readouts": dict(failures),
        "worker_sha256": sorted(hashes),
    }


def service_times(path):
    sessions = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = event.get("event")
        if kind == "worker":
            sessions.append({k: event[k] for k in ("tier", "gpu", "pid", "utc")})
        elif kind in ("ready", "worker_exit") and sessions:
            s = sessions[-1]
            if event["pid"] != s["pid"]:
                raise ValueError("unmatched worker lifecycle")
            elapsed = datetime.fromisoformat(event["utc"]) - datetime.fromisoformat(s["utc"])
            s["setup_wall_s" if kind == "ready" else "lifetime_wall_s"] = elapsed.total_seconds()
    return sessions


def publish():
    merged = json.loads((BASE / "merged.json").read_text())
    verified = json.loads((BASE / "verify_final.json").read_text())
    coverage = json.loads((BASE / "coverage.json").read_text())
    plan = json.loads((BASE / "plan.json").read_text())
    manifest = json.loads((Path(WA["workload_dir"]) / "manifest.json").read_text())
    estimate = manifest["acquisition_plan"]["surface_estimate"]
    cfg = yaml.safe_load(Path(WA["acquisition_config"]).read_text())
    path = Path(cfg["store"])
    if (
        file_hash(path) != merged["sha256"]
        or verified["snapshot_version"] != coverage["snapshot_version"]
    ):
        raise ValueError("resource report requires verified merged inputs")
    with store(path) as cache:
        stats = summarize_attempts(cache.db)
    expected = plan["forward_passes"]
    if (
        stats["totals"]["successes"] != expected
        or expected != 4796576
        or verified["existing"]["measured"] != expected
        or verified["forward_passes"]
        or len(stats["by_job"]) != len(PROTOCOL["model_pool"]["tiers"]) * WA["n_tasks"]
    ):
        raise ValueError("acquisition accounting mismatch")
    stats.update(
        planned_requests=expected,
        snapshot=coverage["snapshot_version"],
        inventory=WA["inventory_sha256"],
        worker_sessions=[s for p in sorted(BASE.glob("gpu*.log")) for s in service_times(p)],
        measured_gpu_hours=stats["totals"]["measured_gpu_s"] / 3600,
        planned_surface_gpu_hours=estimate["total_card_hours"],
    )
    write_json(BASE / "resources.json", stats)
    log("acquisition_accounting", **stats["totals"])


if __name__ == "__main__":
    publish()
