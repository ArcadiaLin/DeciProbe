"""Offline tier mix by request purpose. Count actual dispatches, including failures."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from system.layer2.acquisition.common import file_hash
from system.layer2.acquisition.snapshot import Snapshot

from .collect import write_json
from .grid import MAIN, PRIMARY, PROTOCOL, SEEDS, TASKS, WA, WAVES, cells
from .primary_report import csv_table
from .replay import ROOT, bind, load_record, result_path
from .traces import FORMAT, ZSTD

TIERS = PROTOCOL["model_pool"]["tiers"]


def actions_used(path, actions, version):
    # The caller has verified the trace SHA. Only request metadata is needed here.
    data = path.read_bytes()
    trace = json.loads(ZSTD.decompress(data[8:], int.from_bytes(data[:8], "big"), asbytes=True))
    if trace.get("format") != FORMAT:
        for wave in trace["waves"]:
            for rq in wave.get("requests", []):
                yield rq["purpose"], rq["tier"], rq["members"][0]
        return
    if trace["doc"]["provenance"]["snapshot"] != version:
        raise ValueError("mismatched action index")
    req = trace["requests"]
    for ix, purpose in zip(req.get("key", []), req.get("purpose", []), strict=True):
        a = actions[ix]
        if (a.kind in ("S1", "S2")) != (purpose in ("group", "probe_group")):
            raise ValueError("inconsistent purpose")
        yield purpose, a.tier, a.members[0]


def summarize(requests):
    by = defaultdict(Counter)
    upgraded = set()
    for purpose, tier, cid in requests:
        if tier not in TIERS:
            raise ValueError("unexpected tier")
        by[purpose][tier] += 1
        if purpose == "upgrade":
            upgraded.add(cid)
    regular = by["scan"] + by["group"]
    primary = by["explore"] + regular
    used = primary + by["upgrade"] + by["verify"]
    full = used + by["probe_group"] + by["probe_pair"]
    if full.total() != sum(v.total() for v in by.values()):
        raise ValueError("unknown main-table request purpose")
    first = next(iter(by["explore"]), None)
    out = Counter(
        runs=1,
        dispatched=full.total(),
        with_exploration=int(bool(by["explore"])),
        mixed_exploration=int(len(by["explore"]) > 1),
        with_scan=int(bool(by["scan"])),
        mixed_scan=int(len(by["scan"]) > 1),
        mixed_scan_or_group=int(len(regular) > 1),
        mixed_explore_or_scan=int(len(by["explore"] + by["scan"]) > 1),
        mixed_primary=int(len(primary) > 1),
        mixed_nonprobe=int(len(used) > 1),
        mixed_all=int(len(full) > 1),
        upgraded_candidates=len(upgraded),
        with_upgrade=int(bool(by["upgrade"])),
        scan_new_tier=int(bool(set(by["scan"]) - set(by["explore"]))),
    )
    for tier in TIERS:
        out[f"first_{tier}"] = int(first == tier)
        out[f"scan_only_{tier}"] = int(set(by["scan"]) == {tier})
        for purpose in (
            "explore",
            "scan",
            "group",
            "upgrade",
            "verify",
            "probe_pair",
            "probe_group",
        ):
            out[f"{purpose}_{tier}"] = by[purpose][tier]
    return out


def task_rows(args):
    root, identity, task = args
    snap = Snapshot(WA["snapshot"])
    actions = snap.bundle(task, "test").actions
    rows = []
    for cell in cells(task):
        for seed in SEEDS:
            path = result_path(root, cell, "test", MAIN, seed)
            row = load_record(path, identity)
            if (row["cell"], row["split"], row["arm"], row["seed"]) != (
                asdict(cell),
                "test",
                MAIN,
                seed,
            ):
                raise ValueError("mismatched trial")
            counts = summarize(actions_used(path.with_suffix(".trace"), actions, snap.version))
            if counts["dispatched"] != row["audit"]["checks"]["dispatched"]:
                raise ValueError("dispatch count mismatch")
            charges = row["by_purpose"]
            for purpose in (
                "explore",
                "scan",
                "group",
                "upgrade",
                "verify",
                "probe_pair",
                "probe_group",
            ):
                if bool(sum(counts[f"{purpose}_{tier}"] for tier in TIERS)) != (purpose in charges):
                    raise ValueError("dispatch / accounting mismatch")
            counts["execution_gpu_s"] = row["metrics"]["exec_cost"]
            counts["upgrade_gpu_s"] = charges.get("upgrade", 0)
            rows.append((cell, seed, counts))
    return rows


def run(root=ROOT, jobs=2):
    identity = bind(root)
    stage = json.loads((root / "stages" / f"primary-test-{PRIMARY}-{WAVES}.json").read_text())
    if stage["identity"] != identity or stage["accounting"]["audited"] != 36450:
        raise ValueError("incomplete primary analysis")
    total = Counter()
    by_limit = defaultdict(Counter)
    rows = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for task in pool.map(task_rows, ((root, identity, t) for t in TASKS)):
            for cell, seed, counts in task:
                total.update(counts)
                by_limit[cell.limit].update(counts)
                rows.append(
                    {
                        "task": cell.task,
                        "mult": cell.mult,
                        "limit": cell.limit,
                        "seed": seed,
                        **counts,
                    }
                )
    if total["runs"] != 2430:
        raise ValueError("incomplete tier census")
    out = root / "analysis" / PRIMARY
    csv_table(out / "tiers.csv", rows)
    write_json(
        out / "tiers.json",
        {
            "identity": identity,
            "implementation": file_hash(Path(__file__)),
            "csv_sha256": file_hash(out / "tiers.csv"),
            "description": (
                "U_bal main test only. Mixed means at least two dispatched tiers per run within "
                "the stated purposes. Primary includes exploration, S0 scans and non-probe groups. "
                "Nonprobe adds upgrades and verification. First is the first paid exploration tier."
            ),
            "total": total,
            "by_limit": [{"limit": k, **v} for k, v in by_limit.items()],
        },
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    run(jobs=ap.parse_args().jobs)
