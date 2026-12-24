"""Validate and merge the Main4 shards, verify, publish, then audit every split."""

import argparse
import json
import os
import time
from collections import Counter
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from eval.workload import check_bundle_context_clean
from system.layer2.acquisition.common import digest, file_hash
from system.layer2.acquisition.engine import run
from system.layer2.acquisition.snapshot import Snapshot
from system.layer2.acquisition.store import store

from .collect import BASE, PROTO, frozen, log, shard, write_json
from .validate_configs import validate_all


def append_shard(db, path, tier, task, identity, expected):
    marker = json.loads(path.with_suffix(".done.json").read_text())
    counts = {k: expected[k] for k in ("S0", "S1", "S2")}
    if (
        marker["identity"] != identity
        or marker["tier"] != tier
        or marker["task"] != task
        or marker["counts"] != counts
        or marker["done"] != sum(counts.values())
        or marker["sha256"] != file_hash(path)
    ):
        raise ValueError(f"shard manifest mismatch {path}")
    offset = db.execute("SELECT coalesce(max(id),0) FROM attempts").fetchone()[0]
    db.execute("ATTACH DATABASE ? AS part", (path.resolve().as_uri() + "?mode=ro",))
    try:
        if (
            db.execute("PRAGMA part.integrity_check").fetchall() != [("ok",)]
            or db.execute("PRAGMA part.foreign_key_check").fetchall()
            or db.execute("SELECT mode FROM part.origin").fetchall() != [("local_dm",)]
        ):
            raise ValueError(f"shard integrity error {path}")
        n, tokens, hi, lo = db.execute("""
           SELECT count(*), sum(json_extract(payload,'$.tokens')),
           max(json_extract(payload,'$.tokens')), min(json_extract(payload,'$.tokens'))
           FROM part.observations WHERE json_extract(payload,'$.source')='measured'
        """).fetchone()
        if (
            n != marker["done"]
            or tokens != expected["prompt_tokens_per_tier"]
            or not 0 < lo <= hi < 32768
            or db.execute("SELECT count(*) FROM part.observations").fetchone()[0] != n
        ):
            raise ValueError(f"shard length/count error {path} {n} {tokens}")
        for model, execution in db.execute("SELECT model,execution FROM part.attempts"):
            info = json.loads(execution)
            if model != tier or info["runtime"]["identity"] != identity or info["task"] != task:
                raise ValueError(f"shard provenance error {path}")
        with db:
            db.execute(
                """INSERT INTO main.attempts SELECT id+?,started,model,request_keys,
               execution,results,seconds FROM part.attempts""",
                (offset,),
            )
            db.execute(
                """INSERT INTO main.observations SELECT key,attempt+?,payload,checksum
               FROM part.observations""",
                (offset,),
            )
    finally:
        db.execute("DETACH DATABASE part")
    return marker


def merge(target, meta, estimate):
    identity = digest(meta)
    inputs = [
        (shard(tier, task), tier, task, identity, info)
        for tier in meta["models"]
        for task, info in estimate["per_tier_requests_by_task"].items()
    ]
    missing = [str(p) for p, *_ in inputs if not p.with_suffix(".done.json").exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} shards pending, including {missing[0]}")
    manifest = BASE / "merged.json"
    if target.exists():
        prior = json.loads(manifest.read_text())
        if prior["identity"] != identity or prior["sha256"] != file_hash(target):
            raise FileExistsError(target)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        temp = Path(tmp) / target.name
        with store(temp, True) as cache:
            cache.mode("local_dm")
            markers = [append_shard(cache.db, *args) for args in inputs]
            report = {"identity": identity, "inputs": markers, "accounting": cache.accounting()}
            if cache.db.execute("SELECT count(*) FROM observations").fetchone()[0] != 4796576:
                raise ValueError("merged request count")
        write_json(manifest, report | {"sha256": file_hash(temp)})
        os.link(temp, target)


def audit_snapshot(path, wa):
    snap = Snapshot(path)
    checks = {}
    totals = Counter()
    max_length = 0
    for task in snap.meta["files"]:
        for split in ("cal", "test"):
            bundle = snap.bundle(task, split)
            report = check_bundle_context_clean(bundle)
            refs = {a.key for a in bundle.actions if a.kind == "S0" and a.tier == "tdec_9b"}
            valid = sum(
                o.key in refs and not (o.invalid or o.overflow) and len(o.probabilities) == 2
                for o in bundle.observations
            )
            if not report["clean"] or valid != len(bundle.candidates):
                raise ValueError(f"context/reference coverage failure {task}/{split}")
            totals[split] += valid
            max_length = max(max_length, max(a.tokens for a in bundle.actions))
            checks[f"{task}/{split}"] = report | {"valid_reference": valid}
            del bundle
    if (
        any(totals[s] != wa[f"total_{s}_candidates"] for s in totals)
        or max_length != wa["max_verified_prompt_tokens"]
    ):
        raise ValueError("snapshot totals mismatch")
    return {
        "snapshot_version": snap.version,
        "checks": checks,
        "totals": dict(totals),
        "max_tokens": max_length,
    }


def publish():
    cfg, _, meta, _, estimate = frozen()
    wa = yaml.safe_load(PROTO.read_text())["workloads"]["workload_a"]
    if not validate_all()["manifest_verified"] or cfg["snapshot"] != wa["snapshot"]:
        raise ValueError("invalid workload")
    merge(Path(cfg["store"]), meta, estimate)
    for stage in ("verify", "freeze", "verify_final"):
        if stage == "freeze" and Path(cfg["snapshot"]).exists():
            continue
        report = run(cfg, stage.split("_")[0])
        if (
            report["forward_passes"]
            or report["existing"]["measured"] != 4796576
            or report["executor"] != "local_dm"
        ):
            raise RuntimeError("incomplete observations")
        write_json(BASE / f"{stage}.json", report)
        log(stage, **report)
    write_json(BASE / "coverage.json", audit_snapshot(cfg["snapshot"], wa))


def wait_for_collection():
    from .dispatch import active, inventory

    _, _, meta, _, estimate = frozen()
    markers = [
        shard(tier, task).with_suffix(".done.json")
        for tier in meta["models"]
        for task in estimate["per_tier_requests_by_task"]
    ]
    log("waiting", expected_shards=len(markers))
    while not (BASE / "STOP").exists():
        if all(path.exists() for path in markers) and not active():
            cards = inventory()
            log("post_collection_inventory", cards=cards)
            if any(
                name.startswith("/textual-view-acq-")
                for card in cards.values()
                for name in card["containers"]
            ):
                raise RuntimeError("acquisition container still running")
            return
        time.sleep(60)
    raise SystemExit("operator stop")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", action="store_true")
    if ap.parse_args().wait:
        wait_for_collection()
    with (BASE / "merge.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        publish()
