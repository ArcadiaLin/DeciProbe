"""C. Calibrate, lock plans on public inputs, then run cold, charged queries.

Run each stage on the SAME fresh directory:
    python -m experiments.v3_unified.competition cal --out ...
    python -m experiments.v3_unified.competition plan --out ...
    python -m experiments.v3_unified.competition test --out ...
The host never passes Dataset, calibration rows or evaluation labels to a policy.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from functools import cache
from pathlib import Path
from time import perf_counter, process_time

from system.v3.unified.prior import prior_estimates
from system.v3.unified.selection import Estimate, calibration

from .check_path import verify
from .common import compressed, digest, freeze, manifest, parallel, read, save
from .data import inventory, labels, load, sha
from .metrics import returns, score
from .protocol import COMPARE, MAIN, SEEDS
from .public import menu_digest, public
from .settings import Calibration, Dispatch, layout, optimizer, transfer_map


def code():
    here = Path(__file__).resolve().parent.relative_to(Path.cwd())
    return [
        here / x
        for x in (
            "PROTOCOL.md",
            "C.md",
            "protocol.py",
            "data.py",
            "settings.py",
            "competition.py",
            "check_path.py",
            "common.py",
            "metrics.py",
            "public.py",
        )
    ] + [
        *Path("system/v3").rglob("*.py"),
        *Path("system/v2").rglob("*.py"),
        Path("system/hardware_cost.py"),
        Path("system/contracts.py"),
        Path("uv.lock"),
    ]


def stem(root, phase, task, case, pool):
    return root / phase / task / (case.key + "__" + pool)


def bundle(path):
    return path.with_suffix(".jsonl.gz")


def check_finished(path, identity):
    meta = read(path.with_suffix(".json"))
    if meta["identity"] != identity or (
        "trace_sha" in meta and sha(bundle(path)) != meta["trace_sha"]
    ):
        raise ValueError(f"mismatched identity or trace at {path}")
    return meta


def record(host, data, seed, name, split, *, decision=None):
    """Serialize an online path only after the independent verification."""
    spec = host.programs[name]
    q = host.problem.query
    summary = {
        "program": name,
        "family": spec.family,
        "baseline": spec.baseline,
        "seed": seed,
        "n": host.menu.n,
        "cap": host.cap,
        "split": split,
        "epsilon": q.epsilon_ref,
        "limit": q.limit,
    }
    start = process_time()
    begin = perf_counter()
    reserve = host.reserve(name, seed)
    if reserve > host.cap:
        if split != "cal":
            raise ValueError("unfunded test selection")
        return summary | {"status": "insufficient_completion_reserve", "reserve": reserve}
    proxy = Dispatch(data.backend, host.menu.tiers)
    if split == "cal":
        out = host.run(name, seed, proxy, calibration=True)
    elif decision.selected == name:
        out = host.execute(decision, seed, proxy)
    else:
        if name in decision.blocked:
            raise ValueError("unqualified test trajectory")
        out = host.run(name, seed, proxy, forecast=decision.forecasts.get(name))
    wall = perf_counter() - begin
    cpu = process_time() - start
    proxy.audit(out)
    verify(host.problem, host.menu, host.knowledge.mapping, data.backend, out)
    sample = Counter()
    for w in out.waves:
        sample[w.kind, w.tier, w.purpose] += len(w.ids)
    return summary | {
        "status": "frozen",
        "reserve": reserve,
        "verified": True,
        "returned": returns(out.result),
        "cpu": cpu,
        "wall": wall,
        "counts": [[*k, n] for k, n in sorted(sample.items())],
        "spent": out.spent,
        "tune": out.tune,
        "judged": out.judged,
        "closed": out.closed,
        "forecast": out.forecast,
        "stop": out.stop,
        "waves": out.waves,
        "events": out.events,
        "result": out.result,
    }


def assess(doc, problem, answers):
    if doc["status"] != "frozen":
        return
    import numpy as np

    ref, gold = answers()
    ids = np.array(doc["result"], dtype=np.int64)
    doc["ref"] = score(problem.query, ids, ref)
    doc["gold"] = score(problem.query, ids, gold)


def _comparators(opt, choice, estimates):
    """Within each ordering or cascade class, keep its best eligible scheduler."""
    representatives = {}
    for name, p in opt.programs.items():
        if p.kind != "queue" or name in choice.blocked:
            continue
        role = (
            ("interleaved" if p.spec.interleave else "cascade") if p.spec.cascade else p.spec.order
        )
        e = estimates[name]
        key = (e.fee, -e.utility, name) if opt.problem.minimize else (-e.utility, e.fee, name)
        if role not in representatives or key < representatives[role]:
            representatives[role] = key
    return {k: v[-1] for k, v in representatives.items()}


def test_set(opt, choice, comparators):
    """Primary pair and a limited, ex ante list of explanatory controls."""
    keep = {choice.baseline, choice.selected, *choice.families.values()} - {None}
    keep.update(comparators.values())
    keep.update(
        k
        for k, v in opt.programs.items()
        if v.kind == "adaptive" or k in ("Mixed/group/1", "Mixed/direct/1")
    )
    return sorted(keep - choice.blocked.keys())


def frozen_plan(opt, estimates, source):
    result = opt.select(estimates, seeds=SEEDS)
    comparators = _comparators(opt, result, estimates)
    return result, {
        "decision": asdict(result),
        "limits": opt.limits,
        "source": source,
        "menu": {k: [p.kind, p.family, p.baseline, list(p.tiers)] for k, p in opt.programs.items()},
        "test_set": test_set(opt, result, comparators),
        "comparators": comparators,
        "estimates": digest({k: asdict(v) for k, v in estimates.items()}),
        "prior_grid": {k: asdict(v) for k, v in estimates.items()}
        if source == "explicit_grid"
        else None,
        "holds": {
            k: [opt.reserve(k, s) for s in SEEDS]
            for k in opt.programs
            if k in estimates and opt.problem.full
        },
        "n": opt.menu.n,
        "cap": opt.cap,
        "tune_limit": round(opt.problem.query.budgets.tune * 1e9),
        "epsilon": opt.problem.query.epsilon_ref,
        "limit": opt.problem.query.limit,
        "contract": digest(asdict(opt.problem.contract)),
    }


def _estimate(doc):
    return {
        k: Estimate(tuple(e["utilities"]), tuple(e["fees"]), tuple(e["losses"]), e["source"])
        for k, e in doc["estimates"].items()
    }


def _short(doc):
    return {k: v for k, v in doc.items() if k not in ("waves", "events", "result")}


def one(
    root, phase, task, case, pool, identity, data, layout_ids, source_prior, answers, public_digest
):
    path = stem(root, phase, task, case, pool)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.with_suffix(".json").exists():
        check_finished(path, identity)
        return
    if bundle(path).exists():
        # Never overwrite a partial attempt. Only the completed, hashed path is consumed.
        old = bundle(path)
        i = 1
        while old.with_name(old.name + f".partial{i}").exists():
            i += 1
        old.rename(old.with_name(old.name + f".partial{i}"))
    start = process_time()
    opt = optimizer(case, data, pool, source_prior, layout_ids)
    source = source_prior.source if source_prior else "explicit_grid"
    meta = {"task": task, "pool": pool, "cell": case.key, "identity": identity, "source": source}
    decision = None
    if phase == "cal":
        names = sorted(opt.programs)
    else:
        if case.environment == "cold":
            estimates = prior_estimates(opt, SEEDS)
        else:
            estimates = _estimate(read(stem(root, "cal", source, case, pool).with_suffix(".json")))
        decision, planned = frozen_plan(opt, estimates, source)
        planned["public"] = public_digest
        if phase == "plan":
            save(
                path.with_suffix(".json"),
                meta | {"locked": planned, "planning_cpu": process_time() - start},
            )
            return
        locked = read(stem(root, "plan", task, case, pool).with_suffix(".json"))["locked"]
        if digest(locked) != digest(planned):
            raise ValueError("selection, policy input or public menu changed since lock")
        names = locked["test_set"]
        meta["locked"] = digest(locked)
    meta["planning_cpu"] = process_time() - start
    rows = []
    with compressed(bundle(path)) as write:
        for name in names:
            for seed in SEEDS:
                doc = record(opt, data, seed, name, data.info["split"], decision=decision)
                assess(doc, opt.problem, answers)
                rows.append(_short(doc))
                write(doc)
    if phase == "cal":
        estimates = calibration(rows, SEEDS)
        meta["estimates"] = {k: asdict(e) for k, e in estimates.items()}
    meta.update(rows=rows, trace_sha=sha(bundle(path)), total_cpu=process_time() - start)
    save(path.with_suffix(".json"), meta)


def job(root, phase, task, names, identity):
    start = perf_counter()
    all_cases = [case for case in MAIN if case.name in names]
    if not all_cases:
        raise ValueError("empty job")
    environment = {case.environment for case in all_cases}
    if phase == "cal":
        cal = Calibration(task)
        data = cal.data
        target_layout = cal.layout
    else:
        if len(environment) != 1:
            raise ValueError("inconsistent authorization")
        if phase == "plan":
            data, target_layout = public(task, reductions="cold" not in environment)
        else:
            data = load(task, "test", reductions="cold" not in environment)
            target_layout = layout(data)
        if "cold" in environment:
            cal = None
        else:
            source = transfer_map()[task] if "transfer" in environment else task
            cal = Calibration(source)

    @cache
    def answers():
        if phase == "plan":
            raise ValueError("no offline scoring during plan selection")
        return labels(data)

    public_digest = menu_digest(data.menu, target_layout)
    for case in all_cases:
        priors = cal.forecast(case) if cal else None
        for pool in COMPARE:
            one(
                root,
                phase,
                task,
                case,
                pool,
                identity,
                data,
                target_layout,
                priors,
                answers,
                public_digest,
            )
    return f"{phase} {task} {names} {perf_counter() - start:.2f}s"


def tasks(phase):
    # Cal jobs build the source policies, never a target-cal lookup at transfer time.
    rows = sorted(
        (r for r in inventory() if r["split"] == "cal"), key=lambda r: -int(r["candidates"])
    )
    for r in rows:
        if phase == "cal":
            # Split the heaviest fits across processes by clause.
            for names in (("logical", "direct"), ("bal", "joint"), ("limit", "transfer")):
                yield r["task"], names
        else:
            for env in ("cal", "transfer", "cold"):
                yield r["task"], tuple(case.name for case in MAIN if case.environment == env)


def cells(root, phase):
    for task, names in tasks(phase):
        for case in MAIN:
            if case.name in names:
                for pool in COMPARE:
                    yield stem(root, phase, task, case, pool)


def stage_digest(root, phase, identity):
    paths = list(cells(root, phase))
    parts = {}
    for path in paths:
        meta = path.with_suffix(".json")
        if read(meta)["identity"] != identity:
            raise ValueError("changed upstream inputs")
        parts[str(meta.relative_to(root))] = sha(meta)
    return digest([identity, phase, parts])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cal", "plan", "test"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    root = args.out
    initial = manifest("C", code()) | {"transfer": transfer_map()}
    identity = freeze(root, initial, args.phase != "cal" or args.resume)
    for previous in ("cal", "plan", "test"):
        if previous == args.phase:
            break
        identity = stage_digest(root, previous, identity)
        if identity != read(root / (previous + ".lock.json"))["digest"]:
            raise ValueError("prior stage changed")
    count = len(list(cells(root, args.phase)))
    print(args.phase, identity, count, "cells", flush=True)
    parallel(args.jobs, [(root, args.phase, t, e, identity) for t, e in tasks(args.phase)], job)
    if (manifest("C", code()) | {"transfer": transfer_map()}) != initial:
        raise ValueError("protocol changed during execution")
    result = stage_digest(root, args.phase, identity)
    save(root / (args.phase + ".lock.json"), {"digest": result, "cells": count})
    print("complete", args.phase, count, result, flush=True)


if __name__ == "__main__":
    main()
