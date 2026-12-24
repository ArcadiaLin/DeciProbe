"""Resumable wave-surface replay. Freeze cal selections before starting test."""

import argparse
import gc
import json
import multiprocessing
import shutil
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from fcntl import LOCK_EX, LOCK_NB, flock
from functools import lru_cache
from itertools import product
from math import fsum
from pathlib import Path
from statistics import median

from eval.v2_eval import InventoryCheck, evaluate_result, gold_labels
from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.common import digest, file_hash
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.backends.wave_replay import DEFAULT_BATCHES_CSV
from system.v2.api import catalog_for, run_config
from system.v2.audit import audit_result
from system.v2.contract import ReferenceProtocol
from system.v2.data import load_task

from . import partition
from .collect import BASE, log, write_json
from .grid import (
    ARMS,
    BASELINES,
    CERT,
    MAIN,
    OBJECTIVES,
    PRIMARY,
    PROTOCOL,
    SEEDS,
    TASKS,
    WA,
    WAVES,
    cells,
    config,
)
from .traces import TraceIndex, trace_read, trace_write
from .validate_configs import CONFIG_DIR, validate_all

ROOT = Path("runs/main4/replay-a-v2")
CHOICE = ARMS["cal_selected_primary_baseline"]
SECTIONS = {
    "core": tuple(ARMS["core_ablations"]),
    "static": tuple(ARMS["static_reduction_diagnostics"]),
    "extensions": tuple(ARMS["v2_extension_ablations"]),
    "regimes": tuple(a for a in ARMS["regime_studies"] if a not in (CERT, "mig_leave_source_out")),
    "transfer": ("mig_leave_source_out",),
    "partition": tuple(partition.PLANS),
}


def bind(root):
    if not validate_all()["manifest_verified"]:
        raise ValueError("missing workload")
    coverage = json.loads((BASE / "coverage.json").read_text())
    verified = json.loads((BASE / "verify_final.json").read_text())
    snap = Snapshot(WA["snapshot"])
    if (
        snap.version != coverage["snapshot_version"]
        or snap.version != verified["snapshot_version"]
        or verified["forward_passes"] != 0
        or verified["existing"]["measured"] != 4796576
        or coverage["totals"] != {s: WA[f"total_{s}_candidates"] for s in ("cal", "test")}
        or snap.meta["inventory"] != WA["inventory_sha256"]
        or snap.meta["executor"] != "local_dm"
        or set(snap.meta["files"]) != set(TASKS)
        or set(coverage["checks"]) != {f"{t}/{s}" for t in TASKS for s in ("test", "cal")}
        or not all(r["clean"] and r["valid_reference"] > 0 for r in coverage["checks"].values())
    ):
        raise ValueError("snapshot audit missing or mismatched")
    snap.verify()
    workload = Path(WA["workload_dir"])
    inputs = [
        *CONFIG_DIR.glob("*.yaml"),
        *workload.glob("*.json"),
        Path(WA["acquisition_config"]),
        Path(WA["sources_lock"]),
        Path(WA["instructions_yaml"]),
        *workload.glob("*/*.parquet"),
        *Path(PROTOCOL["backends"][WAVES]["surface"]).glob("*.json"),
        DEFAULT_BATCHES_CSV,
        Path("uv.lock"),
        Path("docs/designs/workload-matrix.csv"),
    ]
    code = [
        Path(__file__),
        Path(__file__).with_name("traces.py"),
        Path(__file__).with_name("grid.py"),
        Path(__file__).with_name("partition.py"),
        Path(__file__).with_name("validate_configs.py"),
        Path(__file__).with_name("analyze.py"),
        Path(__file__).with_name("diagnostics.py"),
        Path(__file__).with_name("certificates.py"),
        *Path("system").rglob("*.py"),
        *Path("eval").glob("*.py"),
    ]
    record = {
        "snapshot": snap.version,
        "sha256": {
            str(p.relative_to(Path.cwd()) if p.is_absolute() else p): file_hash(p)
            for p in inputs + code
        },
    }
    path = root / "manifest.json"
    search = root / "partition-search.json"
    if not path.exists():
        inv = partition.inventory()
        if search.exists() and digest(json.loads(search.read_text())) != digest(inv):
            raise ValueError("changed partition search before start")
        write_json(search, inv)
    record["partition_search_sha256"] = file_hash(search)
    if path.exists():
        if json.loads(path.read_text()) != record:
            raise ValueError("changed replay inputs or implementation, use a fresh run")
    else:
        write_json(path, record)
    return digest(record)


def pick(scores, pool):
    def rank(arm):
        values = scores[arm]
        if set(values) != set(SEEDS):
            raise ValueError("incomplete cal seeds")
        return (
            -fsum(values[s]["realized_utility"] for s in SEEDS),
            fsum(values[s]["exec_cost"] for s in SEEDS),
        )

    return min(pool, key=rank)


def result_path(root, cell, split, arm, seed):
    return root / split / cell.key() / arm / f"{seed}.json"


def load_record(path, identity):
    row = json.loads(path.read_text())
    checksum = row.pop("summary_sha256", None)
    if checksum != digest(row):
        raise ValueError(f"damaged checkpoint summary {path}")
    trace = path.with_suffix(".trace")
    if (
        row["identity"] != identity
        or not row["audit"]["ok"]
        or row["trace_sha256"] != file_hash(trace)
    ):
        raise ValueError(f"invalid checkpoint {path}")
    return row


def selection(root, cell, identity):
    scores = {}
    for arm in BASELINES:
        scores[arm] = {}
        for seed in SEEDS:
            row = load_record(result_path(root, cell, "cal", arm, seed), identity)
            if (row["split"], row["arm"], row["seed"], row["cell"]) != (
                "cal",
                arm,
                seed,
                asdict(cell),
            ):
                raise ValueError("cross-cell selection")
            scores[arm][seed] = row["metrics"]
    return {k: pick(scores, CHOICE[k]) for k in ("candidate_pool", "secondary_all_deployable_pool")}


def preselect(root, objective, identity):
    choices = {
        c.key(): selection(root, c, identity) for task in TASKS for c in cells(task, objective)
    }
    path = root / f"selection-{objective}.json"
    doc = {"identity": identity, "choices": choices}
    if path.exists():
        if json.loads(path.read_text()) != doc:
            raise ValueError("selection changed")
        return
    write_json(path, doc)


class ReplayChecks(InventoryCheck):
    def __init__(self, bundle):
        super().__init__()
        self.index = TraceIndex(bundle)
        ref = PROTOCOL["model_pool"]["reference"]["tier"]
        self.median_tokens = median(
            a.tokens for a in bundle.actions if a.kind == "S0" and a.tier == ref
        )
        self.verified = set()


@lru_cache(maxsize=1)
def _load_inputs(root, task, split, transfer):
    be = PROTOCOL["backends"][WAVES]
    data = load_task(
        task,
        split,
        snapshot_dir=WA["snapshot"],
        features_dir=WA["features_dir"],
        surface=HardwareCostSurface.load(be["surface"]),
        pricing_w=be["reference_w"],
    )
    # Serialized cache creation. All workers use the same cal-only file.
    # A transfer Catalog may build from all 26 other tasks at once. Only one
    # such build fits alongside the replay pool on the shared host.
    lock = "transfer" if transfer else task
    with (root / f"{lock}.lock").open("a") as f:
        flock(f, LOCK_EX)
        cat = catalog_for(
            task,
            reference=ReferenceProtocol(**PROTOCOL["model_pool"]["reference"]),
            snapshot=WA["snapshot"],
            features_dir=WA["features_dir"],
            split="cal",
            leave_source_out=transfer,
            cache_dir=root / "catalog",
        )
    sources = {s.split(":")[1] for s in cat.sources}
    expected = (
        {t for t in TASKS if TASKS[t]["source"] != TASKS[task]["source"]} if transfer else {task}
    )
    if sources != expected or not all(s.endswith(":cal") for s in cat.sources):
        raise ValueError(f"unexpected calibration sources for {task}")
    return data, cat, ReplayChecks(data.bundle)


_current_task = None


def inputs_for(root, task, split, transfer=False):
    global _current_task
    key = (root, task, split, transfer)
    if key != _current_task:
        # Drop the old bundle before decoding another large snapshot.
        _load_inputs.cache_clear()
        gc.collect()
        _current_task = key
    return _load_inputs(*key)


@lru_cache(maxsize=1)
def _external_labels(task, split, directory):
    return gold_labels(task, split, labels_dir=directory)


def execute(cfg, data, cat, check, path, *, identity, cell, arm, seed, split):
    start = time.monotonic()
    if arm in partition.PLANS:
        result = partition.run_plan(cfg, data, cat)
    else:
        result = run_config(cfg, data=data, catalog=cat)
    wall = time.monotonic() - start
    doc = result.to_json()
    report = audit_result(doc, data.bundle)
    trace = path.with_suffix(".trace")
    if trace.exists():
        trace.rename(path.with_suffix(f".orphan-{time.time_ns()}.trace"))
    sha = trace_write(trace, doc, check.index if report.ok else None)
    if not report.ok:
        write_json(path.with_suffix(".audit_error.json"), asdict(report))
        raise ValueError(f"trace failed audit {path}: {report.failures[:3]}")
    if arm not in check.verified:
        if digest(trace_read(trace, check.index)) != digest(doc):
            raise ValueError("trajectory did not round-trip")
        check.verified.add(arm)
    # Cal rankings use reference utility only. No source labels are needed on cal.
    gold = (
        {}
        if split == "cal"
        else _external_labels(cell.task, split, cfg["data"]["features_dir"] + "/eval_labels")
    )
    metrics = evaluate_result(
        doc,
        cell.task,
        split,
        gold=gold,
        bundle=data.bundle,
        require_clean_context=True,
        inventory_check=check,
    )
    if split == "test" and (
        not metrics["gold"] or metrics["gold"]["n_labeled"] != len(doc["decisions"])
    ):
        raise ValueError("external label coverage mismatch")
    summary = {
        k: doc[k]
        for k in (
            "ledger",
            "by_purpose",
            "overruns",
            "stop_reason",
            "unfulfilled",
            "cpu_seconds",
            "predicted",
            "stats",
            "certificate",
        )
    }
    summary.update(
        n_unverified=len(doc["unverified"]),
        n_candidates=len(doc["decisions"]),
        median_s0_tokens=check.median_tokens,
        n_waves=len(doc["waves"]),
        elapsed_seconds=wall,
        metrics=metrics,
        audit=asdict(report),
        identity=identity,
        trace_sha256=sha,
        trace_bytes=trace.stat().st_size,
        cell=asdict(cell),
        split=split,
        arm=arm,
        seed=seed,
        catalog=cat.version,
        calibration_sources=list(cat.sources),
        wall_seconds_including_audit=time.monotonic() - start,
        budgets=doc["config"]["contract"]["budgets"],
    )
    write_json(path, summary | {"summary_sha256": digest(summary)})
    return summary


def account(totals, row):
    totals.update(
        {
            "trajectories": 1,
            "trace_bytes": row["trace_bytes"],
            "scheduler_cpu_s": row["cpu_seconds"],
            "query_wall_s_sum": row["elapsed_seconds"],
            "wall_with_audit_s_sum": row["wall_seconds_including_audit"],
            "audited": int(row["audit"]["ok"]),
            "audit_warnings": len(row["audit"]["warnings"]),
            "runs_with_overruns": int(bool(row["overruns"])),
            "unfulfilled": len(row["unfulfilled"]),
            "unverified": row["n_unverified"],
            "dispatched": row["audit"]["checks"]["dispatched"],
            f"stop_{row['stop_reason']}": 1,
        }
    )


def run_cell(args, *, report=False, seeds=None):
    root, cell, split, arms, identity = args
    count = resumed = 0
    totals = Counter()
    start = time.process_time()
    if seeds is None:
        seeds = SEEDS
    for arm, seed in product(arms, seeds):
        path = result_path(root, cell, split, arm, seed)
        if path.exists():
            row = load_record(path, identity)
            if (row["cell"], row["split"], row["arm"], row["seed"]) != (
                asdict(cell),
                split,
                arm,
                seed,
            ):
                raise ValueError(f"misplaced checkpoint {path}")
            account(totals, row)
            resumed += 1
            continue
        if (root / "STOP").exists() or shutil.disk_usage(root).free < 12 * 2**30:
            raise RuntimeError("low disk space or operator stop")
        path.parent.mkdir(exist_ok=True, parents=True)
        try:
            cfg = (
                partition.plan_config(cell, arm, seed)
                if arm in partition.PLANS
                else config(cell, split, arm, seed)
            )
            row = execute(
                cfg,
                *inputs_for(root, cell.task, split, cfg["catalog"].get("leave_source_out", False)),
                path,
                identity=identity,
                cell=cell,
                split=split,
                arm=arm,
                seed=seed,
            )
        except Exception:
            log("trajectory_error", split=split, cell=cell.key(), arm=arm, seed=seed)
            write_json(
                path.with_suffix(f".error-{time.time_ns()}.json"), {"error": traceback.format_exc()}
            )
            raise
        account(totals, row)
        count += 1
    log("cell", cell=cell.key(), split=split, seeds=list(seeds), completed=count, resumed=resumed)
    if report:
        return dict(totals, resumed=resumed, attempt_worker_cpu_s=time.process_time() - start)
    return count + resumed


def worklist(tasks, objective, arms, backend=WAVES):
    """Group identical cells without turning a restricted arm into a full grid."""
    if not arms or CERT in arms or len(set(arms)) != len(arms):
        raise ValueError("invalid stage")
    for task in tasks:
        by_cell = {}
        for arm in arms:
            for cell in cells(task, objective, backend, arm):
                by_cell.setdefault(cell, []).append(arm)
        yield from by_cell.items()


def worker_count(jobs, transfer=False):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    # Peak was 2.8 GiB on a synthetic 25k-candidate, 358k-action split.
    # Leave headroom for other services and transfer calibration.
    available = (
        next(
            int(line.split()[1])
            for line in Path("/proc/meminfo").read_text().splitlines()
            if line.startswith("MemAvailable:")
        )
        / 2**20
    )
    reserve = 24 if transfer else 10
    return min(jobs, max(1, int((available - reserve) / 3.25)))


def stage(root, objective, split, arms, identity, jobs, *, backend=WAVES, name="primary"):
    manifest = json.loads((Path(WA["workload_dir"]) / "manifest.json").read_text())
    tasks = sorted(TASKS, key=lambda t: -manifest["tasks"][t][f"n_{split}"])
    if name == "partition":
        eligible = json.loads((root / "partition-search.json").read_text())["eligible"]
        work = [
            (root, c, split, tuple(eligible[t]), identity)
            for t in tasks
            if eligible[t]
            for c in cells(t, objective)
        ]
    else:
        work = [
            (root, c, split, tuple(pool), identity)
            for c, pool in worklist(tasks, objective, arms, backend)
        ]
    expected = sum(len(pool) * len(SEEDS) for _, _, _, pool, _ in work)
    if not expected or (name == "primary" and expected != 486 * len(arms) * len(SEEDS)):
        raise RuntimeError("invalid stage inventory")
    # Seed jobs are independent, each with its own output path. Schedule
    # heavy exhaustive queries first within a task to limit idle tail time.
    order = {task: i for i, task in enumerate(tasks)}
    work.sort(key=lambda w: (order[w[1].task], w[1].limit is not None, -(w[1].mult or 0)))
    workers = worker_count(jobs, "mig_leave_source_out" in arms)
    descriptor = {
        "stage": name,
        "split": split,
        "objective": objective,
        "arms": list(arms),
        "identity": identity,
        "expected": expected,
        "backend": backend,
    }
    log("starting", workers=workers, **descriptor)
    started = time.time()
    start = time.monotonic()
    totals = Counter()
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [
            pool.submit(run_cell, args, report=True, seeds=(seed,))
            for args in work
            for seed in SEEDS
        ]
        try:
            for future in as_completed(futures):
                totals.update(future.result())
        finally:
            for f in futures:
                f.cancel()
    total = totals["trajectories"]
    if total != expected or totals["audited"] != total:
        raise RuntimeError("incomplete stage")
    if bind(root) != identity:
        raise ValueError("stage inputs changed")
    report = {
        **descriptor,
        "completed": total,
        "workers": workers,
        "started_utc_epoch": started,
        "elapsed": time.monotonic() - start,
        "accounting": dict(totals),
    }
    stem = f"{name}-{split}-{objective}-{backend}"
    write_json(root / "attempts" / f"{stem}-{started}.json", report)
    write_json(root / "stages" / f"{stem}.json", report)
    log("stage", **report)


def run_stage(root, name, objective, jobs):
    if name != "primary" and objective != PRIMARY:
        raise ValueError("auxiliary stages use the primary objective")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runner.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        identity = bind(root)
        if name == "primary":
            stage(root, objective, "cal", BASELINES, identity, jobs)
            preselect(root, objective, identity)
            stage(root, objective, "test", (MAIN, *BASELINES), identity, jobs)
            return
        main = json.loads((root / "stages" / f"primary-test-{PRIMARY}-{WAVES}.json").read_text())
        if main["identity"] != identity or main["completed"] != 36450:
            raise ValueError("primary stage incomplete")
        if name == "stress":
            for backend in ("drift_stress_1p15", "drift_stress_1p25"):
                stage(
                    root,
                    objective,
                    "test",
                    (MAIN, "ext_tail_replan_full"),
                    identity,
                    jobs,
                    backend=backend,
                    name=name,
                )
        elif name == "fixed_cost":
            # Static replay uses exactly the w=32 prices on the same input bundle.
            stage(
                root,
                objective,
                "test",
                (MAIN,),
                identity,
                jobs,
                backend="static_replay_diagnostic",
                name=name,
            )
        else:
            stage(root, objective, "test", SECTIONS[name], identity, jobs, name=name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--objective", choices=OBJECTIVES, default=PRIMARY)
    ap.add_argument(
        "--stage", choices=("primary", *SECTIONS, "stress", "fixed_cost"), default="primary"
    )
    args = ap.parse_args()
    run_stage(ROOT, args.stage, args.objective, args.jobs)
