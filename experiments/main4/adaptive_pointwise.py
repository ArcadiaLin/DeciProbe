"""Supplement B. Reuse the frozen pointwise queues, change only wave sizing.

Run from the repo root with python -m experiments.main4.adaptive_pointwise --jobs N.
This module has its own manifest, output root, lock and cal selection. Primary
replays bind every system/ file and the original runner, so neither is patched.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
import time
import traceback
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from math import inf
from pathlib import Path

import yaml

from eval.v2_eval import evaluate_result
from system.layer2.acquisition.common import digest, file_hash
from system.v2.api import contract_from, git_state, make_backend, make_policy
from system.v2.audit import audit_result
from system.v2.batching import BatchParams, beta_H, choose_wave_size
from system.v2.config import mechanisms_from, params_from
from system.v2.controller import Engine, bucket_uncertainty

from . import replay
from .collect import log, write_json
from .grid import GRID, PRIMARY, SEEDS, SPECS, TASKS, WA, WAVES, cells, config
from .traces import trace_read, trace_write

ROOT = Path("runs/main4/adaptive-pointwise-v1")
SPEC = Path(__file__).with_name("supplements") / "adaptive_pointwise.yaml"
PLAN = yaml.safe_load(SPEC.read_text())
POOL = tuple(replay.CHOICE["candidate_pool"])
ARMS = {f"adaptive_{a}": a for a in POOL}
EXPECTED = len(TASKS) * len(tuple(cells(next(iter(TASKS))))) * len(SEEDS) * len(ARMS)


def check_plan():
    if (
        PLAN["status"] != "frozen"
        or PLAN["schema_version"] != "main4-adaptive-pointwise-v1"
        or (PLAN["objective"], PLAN["backend"]) != (PRIMARY, WAVES)
        or PLAN["expected_per_split"] != EXPECTED
        or len(ARMS) != 13
        or digest(PLAN["batch"]) != digest(asdict(BatchParams()))
        or PLAN["inference"]["replicates"] != GRID["seeds"]["bootstrap_replicates"]
        or PLAN["inference"]["seed"] != GRID["seeds"]["bootstrap_seed"]
        or PLAN["comparisons"]["primary"] != "D-B"
    ):
        raise ValueError("incompatible adaptive pointwise protocol")
    for name in POOL:
        strategy = SPECS[name]["strategy"]
        if (
            strategy["name"]
            not in ("fixed_tier", "fixed_lexical", "band_cascade", "interleaved_cascade")
            or strategy["args"]["w"] != 32
        ):
            raise ValueError(f"unexpected pointwise strategy {name}")


def freeze_file(path, doc):
    if path.exists():
        if json.loads(path.read_text()) != doc:
            raise ValueError(f"changed frozen artifact {path}")
    else:
        write_json(path, doc)


def bind(root):
    check_plan()
    parent = replay.bind(replay.ROOT)
    if parent != PLAN["primary_identity"]:
        raise ValueError("changed main replay")
    # Copy only the 27 calibration Catalogs used by A. Additional transfer
    # catalogs may appear in the primary run later and are irrelevant to B.
    record = {
        "primary": parent,
        "spec": file_hash(SPEC),
        "implementation": file_hash(Path(__file__)),
        "arms_in_order": list(ARMS),
        "catalogs": {},
    }
    for task in TASKS:
        main_cal = replay.result_path(replay.ROOT, next(cells(task)), "cal", POOL[0], SEEDS[0])
        row = replay.load_record(main_cal, parent)
        if row["split"] != "cal" or row["cell"]["task"] != task:
            raise ValueError("wrong parent calibration catalog")
        version = row["catalog"]
        matches = [
            f
            for f in (replay.ROOT / "catalog").glob(f"{task}-*.json")
            if json.loads(f.read_text())["version"] == version
        ]
        if len(matches) != 1:
            raise ValueError(f"missing or ambiguous Catalog for {task}")
        original = matches[0]
        copy = root / "catalog" / original.name
        copy.parent.mkdir(parents=True, exist_ok=True)
        if not copy.exists():
            tmp = copy.with_suffix(".tmp")
            shutil.copyfile(original, tmp)
            tmp.replace(copy)
        if file_hash(original) != file_hash(copy):
            raise ValueError(f"modified supplement Catalog for {task}")
        record["catalogs"][task] = version
    freeze_file(root / "manifest.json", record)
    return digest(record)


class AdaptivePointwise:
    """Choose a prefix length only. The underlying policy retains queue semantics."""

    def __init__(self, base):
        self.base = base
        self.name = f"adaptive_{base.name}"
        # Every legal S0 is available in this clean snapshot. Proposing a longer
        # prefix never consumes evidence. The baseline advances on settlement.
        self.base.w = max(BatchParams().sizes)

    def propose(self, engine, rec):
        prop = self.base.propose(engine, rec)
        requests = prop.requests
        if not requests:
            return prop
        if set(engine.buckets) != {"all"} or any(r.action.kind != "S0" for r in requests):
            raise ValueError("expected a single pointwise queue")
        # Same scheduler inputs as OptimizerPolicy._execute, but only the
        # existing pointwise bucket and the baseline's own queue priorities.
        bucket = engine.buckets["all"]
        p = engine.P.batch
        pi = bucket.local_pi(engine.P.kappa_local)
        uncertain = bool(
            bucket.n_rem and bucket_uncertainty(bucket, engine.P.kappa) > p.uncertain_rel_sd
        )
        ratios = sorted((r.gain / max(r.predicted, 1e-15) for r in requests[:2]), reverse=True)
        close = (
            len(ratios) == 2
            and ratios[0] > 0
            and (ratios[0] - ratios[1]) / ratios[0] < p.close_ratio
        )
        k = engine.contract.K
        returned = len(engine.store.returned())
        mu = engine.store.index.mu_K() if engine.m.mu else 0.0
        boundary = k != inf and (
            abs(mu - engine.last_mu) > 1e-12 or engine.last_returned_n < k <= returned
        )
        w, details = choose_wave_size(
            p,
            lambda size: engine.costs.call(requests[0].action, size),
            k,
            returned,
            pi,
            beta_H(p, uncertain, close, boundary),
            len(requests),
        )
        engine.last_mu, engine.last_returned_n = mu, returned
        prop.diag["batch"] = details | {
            "pi": pi,
            "available": len(requests),
            "uncertain": uncertain,
            "close": close,
            "boundary": boundary,
        }
        return replace(prop, requests=requests[:w], w=w)


def run_query(cfg, data, catalog):
    if cfg["task"] != data.task or cfg["split"] != data.split:
        raise ValueError("mismatched task or split")
    strategy = cfg["strategy"]
    backend, costs = make_backend(cfg["backend"], data)
    contract = contract_from(cfg["query"], data, costs)
    base, mech, params = make_policy(
        strategy["name"],
        strategy["args"],
        catalog,
        contract,
        mechanisms_from(cfg["mechanisms"]),
        params_from(cfg["params"]),
    )
    if params.batch.adaptive or params.batch.fixed != 32 or mech.groups or mech.partition:
        raise ValueError("not a fixed-width pointwise baseline")
    params = replace(params, batch=replace(params.batch, adaptive=True))
    source = cfg | {"strategy": {"name": "adaptive_pointwise", "args": {"base": strategy}}}
    provenance = (
        git_state()
        | dict(data.provenance)
        | {
            "backend": cfg["backend"]["kind"],
            "strategy": "adaptive_pointwise",
            "config_sha256": digest(source),
            "supplement": PLAN["schema_version"],
        }
    )
    engine = Engine(
        contract,
        catalog,
        data.bundle,
        backend,
        policy=AdaptivePointwise(base),
        mechanisms=mech,
        params=params,
        cost_model=costs,
        vault=data.vault,
        bucket_specs=data.bucket_specs,
        provenance=provenance,
    )
    result = engine.run()
    result.config["source_config"] = source
    result.config["strategy_args"] = source["strategy"]["args"]
    result.provenance["backend_provenance"] = dict(backend.provenance())
    return result


def execute(path, cell, split, arm, seed, identity, inputs):
    data, cat, check = inputs
    cfg = config(cell, split, ARMS[arm], seed)
    start = time.monotonic()
    doc = run_query(cfg, data, cat).to_json()
    elapsed = time.monotonic() - start
    report = audit_result(doc, data.bundle)
    trace = path.with_suffix(".trace")
    if trace.exists():
        trace.rename(path.with_suffix(f".orphan-{time.time_ns()}.trace"))
    sha = trace_write(trace, doc, check.index if report.ok else None)
    if not report.ok:
        write_json(path.with_suffix(".audit_error.json"), asdict(report))
        raise ValueError(f"trace audit failed {path}: {report.failures[:3]}")
    if arm not in check.verified:
        if digest(trace_read(trace, check.index)) != digest(doc):
            raise ValueError("adaptive trajectory did not round-trip")
        check.verified.add(arm)
    # No task labels are loaded on cal. Evaluation happens after engine.freeze.
    gold = (
        {}
        if split == "cal"
        else replay._external_labels(cell.task, split, cfg["data"]["features_dir"] + "/eval_labels")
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
    if split == "test" and metrics["gold"]["n_labeled"] != len(doc["decisions"]):
        raise ValueError("incomplete external labels")
    widths, dispatched = Counter(), Counter()
    for wave in doc["waves"]:
        if not wave.get("requests"):
            continue
        b = wave["policy"]["batch"]
        n = len(wave["requests"])
        if b["mode"] != "adaptive" or not n <= b["w"] <= b["available"]:
            raise ValueError("incorrect adaptive width or dispatch")
        widths[str(b["w"])] += 1
        dispatched[str(n)] += 1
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
        identity=identity,
        cell=asdict(cell),
        split=split,
        arm=arm,
        seed=seed,
        catalog=cat.version,
        calibration_sources=list(cat.sources),
        n_candidates=len(doc["decisions"]),
        n_unverified=len(doc["unverified"]),
        n_waves=len(doc["waves"]),
        requested_widths=dict(widths),
        dispatched_widths=dict(dispatched),
        budgets=doc["config"]["contract"]["budgets"],
        metrics=metrics,
        audit=asdict(report),
        elapsed_seconds=elapsed,
        trace_sha256=sha,
        trace_bytes=trace.stat().st_size,
        wall_seconds_including_audit=time.monotonic() - start,
    )
    write_json(path, summary | {"summary_sha256": digest(summary)})
    return summary


def checked(path, identity, cell, split, arm, seed):
    row = replay.load_record(path, identity)
    if (
        (row["cell"], row["split"], row["arm"], row["seed"]) != (asdict(cell), split, arm, seed)
        or row["metrics"]["reference_coverage"] != 1
        or not row["metrics"]["context_overflow_clean"]
    ):
        raise ValueError(f"bad adaptive trajectory {path}")
    return row


def run_cell(root, cell, split, identity, catalog_version):
    started = time.process_time()
    inputs = None
    counts = Counter()
    widths, actual = Counter(), Counter()
    for seed in SEEDS:
        for arm in ARMS:
            path = replay.result_path(root, cell, split, arm, seed)
            if path.exists():
                row = checked(path, identity, cell, split, arm, seed)
                counts["resumed"] += 1
            else:
                if (root / "STOP").exists() or shutil.disk_usage(root).free < 12 * 2**30:
                    raise RuntimeError("low disk space or operator stop")
                path.parent.mkdir(parents=True, exist_ok=True)
                try:
                    if inputs is None:
                        inputs = replay.inputs_for(root, cell.task, split)
                        if inputs[1].version != catalog_version:
                            raise ValueError("catalog changed between primary and supplement")
                    row = execute(path, cell, split, arm, seed, identity, inputs)
                except Exception:
                    log("trajectory_error", split=split, cell=cell.key(), arm=arm, seed=seed)
                    write_json(
                        path.with_suffix(f".error-{time.time_ns()}.json"),
                        {"error": traceback.format_exc()},
                    )
                    raise
            if row["catalog"] != catalog_version:
                raise ValueError("wrong catalog in checkpoint")
            replay.account(counts, row)
            widths.update(row["requested_widths"])
            actual.update(row["dispatched_widths"])
    log(
        "cell",
        cell=cell.key(),
        split=split,
        resumed=counts["resumed"],
        completed=counts["trajectories"] - counts["resumed"],
    )
    counts["attempt_worker_cpu_s"] = time.process_time() - started
    return counts, widths, actual


def selection(root, cell, identity):
    scores = {}
    for arm in ARMS:
        scores[arm] = {}
        for seed in SEEDS:
            path = replay.result_path(root, cell, "cal", arm, seed)
            row = checked(path, identity, cell, "cal", arm, seed)
            # Only these two quantities can influence the ranking.
            scores[arm][seed] = {k: row["metrics"][k] for k in ("realized_utility", "exec_cost")}
    return replay.pick(scores, ARMS)


def preselect(root, identity):
    choices = {c.key(): selection(root, c, identity) for t in TASKS for c in cells(t)}
    doc = {"identity": identity, "choices": choices}
    freeze_file(root / "selection-U_bal.json", doc)
    return doc


def stage(root, split, jobs, identity):
    manifest = json.loads((root / "manifest.json").read_text())
    if identity != digest(manifest):
        raise ValueError("invalid manifest")
    selection_sha = None
    if split == "test":
        selection_sha = digest(preselect(root, identity))
    elif split != "cal":
        raise ValueError("unexpected split")
    sizes = json.loads((Path(WA["workload_dir"]) / "manifest.json").read_text())["tasks"]
    tasks = sorted(TASKS, key=lambda t: -sizes[t][f"n_{split}"])
    order = [
        c for t in tasks for c in sorted(cells(t), key=lambda c: (c.limit is not None, -c.mult))
    ]
    workers = replay.worker_count(jobs)
    desc = {
        "stage": "adaptive_pointwise",
        "objective": PRIMARY,
        "split": split,
        "backend": WAVES,
        "expected": EXPECTED,
        "arms": list(ARMS),
        "workers": workers,
        "identity": identity,
        "cal_selection_digest": selection_sha,
    }
    log("starting", **desc)
    total, widths, actual = Counter(), Counter(), Counter()
    start = time.monotonic()
    started = time.time()
    with ProcessPoolExecutor(
        max_workers=workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        work = [
            pool.submit(run_cell, root, c, split, identity, manifest["catalogs"][c.task])
            for c in order
        ]
        try:
            for future in as_completed(work):
                counts, planned, sent = future.result()
                total.update(counts)
                widths.update(planned)
                actual.update(sent)
        finally:
            for future in work:
                future.cancel()
    if (
        total["trajectories"] != EXPECTED
        or total["audited"] != EXPECTED
        or widths.total() != actual.total()
        or sum(int(k) * v for k, v in actual.items()) != total["dispatched"]
        or bind(root) != identity
    ):
        raise ValueError("incomplete or changed adaptive pointwise stage")
    report = desc | {
        "started_utc_epoch": started,
        "completed": total["trajectories"],
        "elapsed": time.monotonic() - start,
        "accounting": dict(total),
        "requested_widths": dict(widths),
        "dispatched_widths": dict(actual),
    }
    write_json(root / "attempts" / f"{split}-{started}.json", report)
    write_json(root / "stages" / f"{split}.json", report)
    log("stage", **report)


def run(root, jobs):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "runner.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        identity = bind(root)
        stage(root, "cal", jobs, identity)
        stage(root, "test", jobs, identity)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=4)
    run(ROOT, parser.parse_args().jobs)
