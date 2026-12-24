"""Post-freeze certification of the finite-K, U_bal main runs.

One checkpoint per frozen execution. The base trace remains immutable. Each
separate audit uses only prior paid S0s and its own independent audit purchases.
The complete trace is the base plus the corresponding recorded delta.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import shutil
import time
import traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from statistics import fmean
from types import SimpleNamespace

from system.hardware_cost import HardwareCostSurface
from system.layer2.acquisition.common import digest, file_hash
from system.layer2.backends.wave_replay import WaveSurfaceReplayBackend
from system.v2.api import contract_from, full_scan_cost
from system.v2.audit import audit_result
from system.v2.budget import Ledger
from system.v2.certify import CertSpec, certify
from system.v2.costs import CostModel
from system.v2.layer2 import Executor

from .collect import log, write_json
from .grid import (
    GRID,
    MAIN,
    PRIMARY,
    SEEDS,
    TASKS,
    WAVES,
    cells,
    certificate_specs,
    config,
)
from .replay import ROOT, bind, inputs_for, load_record, result_path, worker_count
from .traces import trace_read, trace_write


class FrozenExecution:
    """Expose exactly the returned candidates and already purchased references."""

    def __init__(self, data, doc, cell, seed):
        cfg = config(cell, "test", MAIN, seed)
        be = cfg["backend"]
        if (
            cell.backend != WAVES
            or cell.objective != PRIMARY
            or cell.limit is None
            or data.split != "test"
            or data.task != cell.task
            or be["empirical_residuals"]
            or be["drift"] != 1.0
            or digest(doc["config"]["source_config"]) != digest(cfg)
            or doc["certificate"] is not None
            or doc["ledger"]["audit"]["cap"] != 0
        ):
            raise ValueError("only frozen main results with an independent audit account qualify")
        if not audit_result(doc, data.bundle).ok:
            raise ValueError("base audit failed")
        self.doc = doc
        self.surface = HardwareCostSurface.load(be["surface"])
        self.costs = CostModel(surface=self.surface, reference_w=be["reference_w"])
        self.contract = contract_from(cfg["query"], data, self.costs)
        if (
            self.contract.budgets.pools
            or self.contract.budgets.exec != doc["ledger"]["exec"]["cap"]
        ):
            raise ValueError("budget mismatch")
        self.basis = full_scan_cost(data, GRID["budget_tier_basis"], self.costs)
        self.returned = tuple(doc["returned"])
        self.items = {cid: SimpleNamespace(ev={}, failed=set()) for cid in self.returned}
        self.dispatched = set()
        tier = self.contract.reference.tier
        for w in doc["waves"]:
            results = {res["key"]: res for res in w.get("results", [])}
            for req in w.get("requests", []):
                self.dispatched.add(req["key"])
                if req["kind"] != "S0" or req["tier"] != tier:
                    continue
                item = self.items.get(req["members"][0])
                if item is None:
                    continue
                res = results[req["key"]]
                if res["valid"]:
                    item.ev[tier] = (res["q"], req["key"], w["wave"])
                else:
                    item.failed.add(tier)
        self.point = {
            (a.tier, a.members[0]): a
            for a in data.bundle.actions
            if a.kind == "S0" and a.tier == tier and a.members[0] in self.items
        }
        keys = {a.key for a in self.point.values()}
        self.bundle = replace(
            data.bundle,
            actions=tuple(self.point.values()),
            observations=tuple(o for o in data.bundle.observations if o.key in keys),
        )
        self.original = data.bundle

    def run(self, label, mult, options):
        spec = CertSpec(**options)
        budgets = replace(self.contract.budgets, audit=mult * self.basis)
        ledger = Ledger(budgets)
        backend = WaveSurfaceReplayBackend(self.bundle, self.surface)
        engine = SimpleNamespace(
            contract=replace(self.contract, budgets=budgets),
            store=SimpleNamespace(items=self.items),
            point=self.point,
            costs=self.costs,
            dispatched=self.dispatched,
            ledger=ledger,
            executor=Executor(backend, {}),
        )
        result = SimpleNamespace(returned=self.returned)
        cert = certify(engine, result, spec)
        draws = {d["cid"] for d in cert.draws}
        unknown = {c for c, it in self.items.items() if not it.ev and not it.failed}
        if (
            tuple(self.doc["returned"]) != result.returned
            or result.returned != self.returned
            or cert.sampled != len(draws)
            or len(draws) != len(cert.draws)
            or not draws.issubset(unknown)
            or cert.population != len(unknown)
            or set(ledger.entries) & self.dispatched
            or "audit" in self.doc["by_purpose"]
            or abs(cert.cost - ledger.settled("audit")) > 1e-9
        ):
            raise ValueError("inconsistent post-freeze audit")
        delta = {
            "regime": label,
            "mult": mult,
            "audit": ledger.snapshot()["audit"],
            "certificate": asdict(cert) | {"spec": asdict(spec)},
            "by_purpose": ledger.by_purpose(),
            "overruns": ledger.overruns,
            "purchases": [asdict(e) for e in ledger.entries.values()],
        }
        report = audit_result(attach(self.doc, delta), self.original)
        if not report.ok:
            raise ValueError(f"certification failed audit {report.failures[:3]}")
        return delta | {"trace_audit": asdict(report)}


def attach(base, delta):
    """Rehydrate a certified trace without altering the original execution."""
    cfg = base["config"]
    contract = cfg["contract"]
    budgets = contract["budgets"] | {"audit": delta["audit"]["cap"]}
    return base | {
        "config": cfg
        | {
            "contract": contract | {"budgets": budgets},
            "post_freeze": {"mult": delta["mult"], "regime": delta["regime"]},
        },
        "ledger": base["ledger"] | {"audit": delta["audit"]},
        "certificate": delta["certificate"],
        "by_purpose": base["by_purpose"] | delta["by_purpose"],
        "overruns": base["overruns"] + delta["overruns"],
    }


def trial_path(root, cell, seed):
    return root / "certificates" / cell.key() / f"{seed}.json"


def read_trials(path, expected, cell):
    meta = json.loads(path.read_text())
    trace = path.with_suffix(".trace")
    if meta != (expected | {"sha256": file_hash(trace)}):
        raise ValueError("changed certificate checkpoint")
    trials = trace_read(trace)["trials"]
    specs = [(r["regime"], r["mult"], r["certificate"]["spec"]) for r in trials]
    if specs != [(k, m, asdict(CertSpec(**s))) for k, m, s in certificate_specs(cell)] or not all(
        r["trace_audit"]["ok"] for r in trials
    ):
        raise ValueError("certificate inventory or audit mismatch")
    return trials


def checkpoint(root, identity, cell, seed):
    base = result_path(root, cell, "test", MAIN, seed)
    row = load_record(base, identity)
    if (row["cell"], row["arm"], row["seed"], row["split"]) != (asdict(cell), MAIN, seed, "test"):
        raise ValueError("incorrect frozen result")
    path = trial_path(root, cell, seed)
    expected = {
        "identity": identity,
        "cell": asdict(cell),
        "seed": seed,
        "implementation": file_hash(Path(__file__)),
        "base_sha256": row["trace_sha256"],
    }
    if not path.exists():
        if (root / "STOP").exists() or shutil.disk_usage(root).free < 12 * 2**30:
            raise RuntimeError("operator stop or low disk space")
        data, _, checks = inputs_for(root, cell.task, "test")
        doc = trace_read(base.with_suffix(".trace"), checks.index)
        execution = FrozenExecution(data, doc, cell, seed)
        trials = [execution.run(*spec) for spec in certificate_specs(cell)]
        path.parent.mkdir(exist_ok=True, parents=True)
        trace = path.with_suffix(".trace")
        if trace.exists():
            trace.rename(path.with_suffix(f".orphan-{time.time_ns()}.trace"))
        sha = trace_write(trace, {"trials": trials, "returned_sha256": digest(doc["returned"])})
        write_json(path, expected | {"sha256": sha})
    trials = read_trials(path, expected, cell)
    gap = -row["metrics"]["realized_paired_vs_reference"]
    for trial in trials:
        cert = trial["certificate"]
        yield {
            "regime": trial["regime"],
            "mult": trial["mult"],
            "epsilon": cert["spec"]["epsilon"],
            "certified": cert["status"] == "certified",
            "audit_gpu_s": cert["cost"],
            "sampled": cert["sampled"],
            "overrun": bool(trial["overruns"]),
            "realized_met": gap <= cert["spec"]["epsilon"],
            "false_certificate": cert["status"] == "certified" and gap > cert["spec"]["epsilon"],
        }


def run_cell(args):
    root, identity, cell = args
    values = defaultdict(list)
    try:
        for seed in SEEDS:
            for row in checkpoint(root, identity, cell, seed):
                key = (row.pop("regime"), row.pop("mult"), row.pop("epsilon"))
                values[key].append(row)
    except Exception:
        write_json(
            trial_path(root, cell, seed).with_suffix(f".error-{time.time_ns()}.json"),
            {"error": traceback.format_exc()},
        )
        raise
    if len(values) != 12 or any(len(rows) != 50 for rows in values.values()):
        raise ValueError("incomplete certificate grid")
    return [
        {
            "cell": asdict(cell),
            "regime": k[0],
            "mult": k[1],
            "epsilon": k[2],
            "trials": len(rows),
            **{metric: fmean(r[metric] for r in rows) for metric in rows[0]},
        }
        for k, rows in values.items()
    ]


def run(root=ROOT, jobs=8):
    with (root / "runner.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        identity = bind(root)
        work = [(root, identity, c) for t in TASKS for c in cells(t) if c.limit is not None]
        rows = []
        with ProcessPoolExecutor(
            max_workers=worker_count(jobs), mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [pool.submit(run_cell, args) for args in work]
            try:
                for future in as_completed(futures):
                    rows.extend(future.result())
            finally:
                for f in futures:
                    f.cancel()
        n = sum(r["trials"] for r in rows)
        if n != 194400 or bind(root) != identity:
            raise ValueError("certificate coverage mismatch")
        rows.sort(
            key=lambda r: (
                r["cell"]["task"],
                r["cell"]["mult"],
                r["cell"]["limit"],
                r["regime"],
                r["mult"],
                r["epsilon"],
            )
        )
        write_json(
            root / "analysis" / PRIMARY / "certificates.json",
            {"identity": identity, "total": n, "rows": rows},
        )
        log("certification", completed=n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    run(jobs=ap.parse_args().jobs)
