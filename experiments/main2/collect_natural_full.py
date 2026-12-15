"""Collect and freeze Plan A natural canonical-bucket S1/S2 backfill for all 8 external tasks.

Uses the sanctioned `system.layer2.acquisition` primitives (`live.local_executor`,
`store.store`, `snapshot.publish`, `Snapshot`) without modifying `development-v1`
or `runs/acquisition/observations.sqlite`.

Pipeline:
  1. `build-manifest`: Runs exact E17 `form_groups` on the full `test` split of all 8
     external human-gold tasks under their canonical schemes (Enron uses the merged
     sparse 2-bucket `{b0+b1+b2, b3}` scheme to preserve 100% reuse of `b0+b1+b2`),
     matches exact ordered-member groups against `development-v1` (verifying byte-identical
     `rendered_input_hash`), records singleton tail groups for 100% candidate coverage,
     and saves a frozen canonical manifest CSV.
  2. `plan`: Reports exact reused / singleton / pending request counts per tier & task.
  3. `collect`: Runs specified DM tiers on a dedicated GPU & port into a per-GPU SQLite
     store with atomic batch commits and a 3s inter-tier GPU settle wait.
  4. `freeze`: Atomically publishes `runs/acquisition/external-natural-v1/` (100% reused
     S0 + reused frozen groups + singletons + newly measured groups) and verifies
     `Snapshot.verify()` + `Snapshot.bundle(task, split="test")` across all 8 tasks.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter, defaultdict
from importlib import import_module
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml

from experiments.main1.external_gold import EXT8_TASKS
from experiments.main2.external_gold import CANONICAL_B4_SCHEME
from system.layer2.acquisition.common import (
    KINDS,
    MODELS,
    PROTOCOL,
    ROOT,
    ST,
    P,
    Request,
    digest,
    file_hash,
)
from system.layer2.acquisition.engine import CHECKPOINTS
from system.layer2.acquisition.live import local_executor
from system.layer2.acquisition.snapshot import Snapshot, publish
from system.layer2.acquisition.store import store

ALL_TIERS: tuple[str, ...] = ("tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b")
LOGGER = logging.getLogger(__name__)
DEFAULT_STORE_DIR = Path("runs/acquisition/external-natural-v1-store")
DEFAULT_MANIFEST = DEFAULT_STORE_DIR / "canonical_groups_manifest.csv"
DEFAULT_DEV_SNAPSHOT = Path("runs/acquisition/development-v1")
DEFAULT_E16_ROOT = Path("runs/e16-bucket-criteria/active_e02_semceb")
DEFAULT_E17_ROOT = Path("runs/e17-operator-structure")
DEFAULT_PARTITIONS_DIR = Path("runs/main2/partitions-v1")


def build_acquisition_meta(manifest_path: Path, tiers: tuple[str, ...] = ALL_TIERS) -> dict[str, Any]:
    profile = yaml.safe_load(
        (ROOT / "experiments/e17-operator-structure/config/default.yaml").read_text(encoding="utf-8")
    )["serving"]
    models = {
        t: digest(
            [
                t,
                CHECKPOINTS[t],
                profile,
                P.protocol_hash(PROTOCOL),
                P.build_sglang_generate_payload([], []),
            ]
        )
        for t in tiers
    }
    return {
        "source": "external_natural_full_v1",
        "inventory": file_hash(manifest_path),
        "manifest_path": str(manifest_path),
        "models": models,
        "structures": {"S0": True, "S1": [4, 8], "S2": [4, 8]},
        "checkpoints": {t: CHECKPOINTS[t] for t in tiers},
        "protocol": PROTOCOL,
        "serving": profile,
        "templates": {k: ST.structure_template_hash(KINDS[k]) for k in ("S0", "S1", "S2")},
        "executor": "local_dm",
    }


def _load_task_inputs_and_sides(
    task: str,
    e16_root: Path = DEFAULT_E16_ROOT,
) -> tuple[dict[str, Any], str | None, str, dict[str, dict[str, Any]]]:
    tasks_meta = {
        t["id"]: t for t in json.loads((e16_root / "sample_manifest/tasks.json").read_text(encoding="utf-8"))
    }
    meta = dict(tasks_meta[task])
    if meta["op"] == "join":
        # Both BioDEX and ESCI share alias "a" and vary alias "b"
        meta["_shared_alias"] = "a"
    else:
        meta["_shared_alias"] = None
    shared_alias, member_alias = ST.resolve_sides(meta)

    filters = [("nested_slice", "in", ["100", "250"])] if task == "biodex_reaction" else None
    tbl = pq.read_table(
        e16_root / "sample_manifest" / meta["parquet_relpath"],
        columns=["candidate_id", "inputs_json", "split"],
        filters=filters,
    )
    inputs: dict[str, dict[str, Any]] = {}
    for row in tbl.to_pylist():
        if row["split"] == "test":
            inputs[row["candidate_id"]] = json.loads(row["inputs_json"])
    return meta, shared_alias, member_alias, inputs


def _build_full_groups_incl_singletons(
    task: str,
    e16_root: Path = DEFAULT_E16_ROOT,
    partitions_dir: Path = DEFAULT_PARTITIONS_DIR,
) -> dict[int, list[tuple[str, tuple[str, ...]]]]:
    """Run exact E17 `form_groups` per canonical bucket, keeping BOTH multi-member & singleton tail groups."""
    sl = import_module("experiments.e17-operator-structure.src.slices")
    e17_cfg = yaml.safe_load(
        (ROOT / "experiments/e17-operator-structure/config/default.yaml").read_text(encoding="utf-8")
    )
    tasks_meta = {
        t["id"]: t for t in json.loads((e16_root / "sample_manifest/tasks.json").read_text(encoding="utf-8"))
    }
    meta = tasks_meta[task]
    sid = CANONICAL_B4_SCHEME[task]
    max_prefill = int(e17_cfg["serving"]["max_prefill_tokens"])

    frame = sl.load_task_frame(e17_cfg, meta)
    sides = sl.resolve_group_sides(meta, frame, sl.measure_sides(meta, frame), allow_long_member_side=True)
    df_t = frame[frame["split"] == "test"].copy().reset_index(drop=True)
    asgn = pd.read_parquet(partitions_dir / "assignments" / f"{task}.parquet")
    df_t = df_t.merge(
        asgn[asgn["split"] == "test"][["candidate_id", sid]],
        on="candidate_id",
        validate="one_to_one",
    )
    test_ids = set(df_t["candidate_id"].astype(str))

    out: dict[int, list[tuple[str, tuple[str, ...]]]] = {4: [], 8: []}
    for k in (4, 8):
        covered: set[str] = set()
        if task.startswith("enron_"):
            bucket_cells = [("b0+b1+b2", df_t[df_t[sid] < 3]), ("b3", df_t[df_t[sid] == 3])]
        else:
            bucket_cells = [(f"b{b_id}", cell) for b_id, cell in df_t.groupby(sid, sort=True)]

        for b_lbl, cell in bucket_cells:
            bucket_id = f"{task}::{sid}::{b_lbl}"
            gs = sl.form_groups(
                meta,
                cell,
                bucket_id=b_lbl,
                k=k,
                seed=e17_cfg["seed"],
                sides=sides,
                max_prefill_tokens=max_prefill,
            )
            for g in gs:
                mems = tuple(str(x) for x in g["member_candidate_ids"])
                out[k].append((bucket_id, mems))
                covered.update(mems)

        if covered != test_ids:
            raise AssertionError(f"{task} k={k}: coverage mismatch {len(covered)} vs {len(test_ids)}")
    return out


def cmd_build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    manifest_out = Path(args.manifest)
    dev_snap = Snapshot(Path(args.dev_snapshot))
    dev_snap.verify()

    rows: list[dict[str, Any]] = []
    summary_by_task: dict[str, Any] = {}

    for task in EXT8_TASKS:
        tm, shared_alias, member_alias, inputs = _load_task_inputs_and_sides(task)
        # Index existing test groups in development-v1 across all 4 tiers
        dev_group_hashes: dict[tuple[str, int, tuple[str, ...]], set[str]] = defaultdict(set)
        dev_group_tiers: dict[tuple[str, int, tuple[str, ...]], set[str]] = defaultdict(set)
        for row in dev_snap.rows(task):
            if row["split"] == "test" and row["structure"] in ("S1", "S2") and len(row["member_item_ids"]) > 1:
                mems = tuple(row["member_item_ids"])
                dev_group_hashes[(row["structure"], int(row["requested_k"]), mems)].add(row["rendered_input_hash"])
                dev_group_tiers[(row["structure"], int(row["requested_k"]), mems)].add(row["tier"])

        full_groups = _build_full_groups_incl_singletons(task)
        t_counts = Counter()
        for k in (4, 8):
            for bucket_id, mems in full_groups[k]:
                is_singleton = len(mems) == 1
                reused = False
                if not is_singleton:
                    in_dev = (
                        dev_group_tiers.get(("S1", k, mems)) == set(ALL_TIERS)
                        and dev_group_tiers.get(("S2", k, mems)) == set(ALL_TIERS)
                    )
                    if in_dev:
                        # Verify exact byte-identical rendered_input_hash before marking reused!
                        shared_rec = inputs[mems[0]][shared_alias] if shared_alias else None
                        member_recs = [inputs[m][member_alias] for m in mems]
                        h1 = P.sha256_text(
                            P.render_new256_user_content(*ST.build_group_existence_item(tm, shared_rec, member_recs))
                        )
                        h2 = P.sha256_text(
                            P.render_new256_user_content(*ST.build_count_witness_item(tm, shared_rec, member_recs))
                        )
                        if dev_group_hashes[("S1", k, mems)] == {h1} and dev_group_hashes[("S2", k, mems)] == {h2}:
                            reused = True
                        else:
                            raise AssertionError(
                                f"Hash mismatch on matched dev-v1 group {task} k={k} {mems}"
                            )
                rows.append(
                    {
                        "task": task,
                        "scheme_id": CANONICAL_B4_SCHEME[task],
                        "bucket_id": bucket_id,
                        "k": k,
                        "group_size": len(mems),
                        "is_singleton": is_singleton,
                        "reused_from_dev_v1": reused,
                        "member_ids": "|".join(mems),
                    }
                )
                if is_singleton:
                    t_counts[f"singleton_k{k}"] += 1
                elif reused:
                    t_counts[f"reused_k{k}"] += 1
                else:
                    t_counts[f"missing_k{k}"] += 1

        missing_req_4tiers = (t_counts["missing_k4"] + t_counts["missing_k8"]) * 2 * len(ALL_TIERS)
        summary_by_task[task] = dict(t_counts) | {"missing_requests_all4tiers": missing_req_4tiers}
        LOGGER.info("Built manifest for %s: %s", task, summary_by_task[task])

    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(manifest_out, index=False)
    total_missing_req = sum(v["missing_requests_all4tiers"] for v in summary_by_task.values())
    report = {
        "manifest": str(manifest_out),
        "manifest_sha256": file_hash(manifest_out),
        "total_rows": len(rows),
        "total_missing_requests_all4tiers": total_missing_req,
        "by_task": summary_by_task,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def build_manifest_requests(
    manifest_path: Path,
    *,
    only_new: bool = False,
) -> dict[str, list[tuple[Request, bool, bool]]]:
    """Return {task: [(Request, is_singleton, reused_from_dev_v1), ...]}."""
    df = pd.read_csv(manifest_path)
    by_task: dict[str, list[tuple[Request, bool, bool]]] = {}

    for task in EXT8_TASKS:
        sub = df[df["task"] == task]
        if sub.empty:
            continue
        tm, shared_alias, member_alias, inputs = _load_task_inputs_and_sides(task)
        entries: list[tuple[Request, bool, bool]] = []
        for row in sub.itertuples(index=False):
            is_singleton = bool(row.is_singleton)
            reused = bool(row.reused_from_dev_v1)
            if only_new and (is_singleton or reused):
                continue
            k = int(row.k)
            bucket_id = str(row.bucket_id)
            members = tuple(str(row.member_ids).split("|"))
            gid = digest([task, "test", bucket_id, k, members])
            if is_singleton:
                for kind in ("S1", "S2"):
                    req = Request(task, "test", kind, gid, members, (), k, bucket_id)
                    entries.append((req, True, False))
                continue
            shared_rec = inputs[members[0]][shared_alias] if shared_alias else None
            member_recs = [inputs[m][member_alias] for m in members]
            for kind, render_fn in (
                ("S1", ST.build_group_existence_item),
                ("S2", ST.build_count_witness_item),
            ):
                prompt = render_fn(tm, shared_rec, member_recs)
                req = Request(task, "test", kind, gid, members, prompt, k, bucket_id)
                entries.append((req, False, reused))
        by_task[task] = entries
    return by_task


def cmd_plan(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest)
    meta = build_acquisition_meta(manifest_path)
    by_task = build_manifest_requests(manifest_path, only_new=False)
    stores = [Path(p) for p in (args.stores or [])]

    existing_keys: set[str] = set()
    for sp in stores:
        if sp.exists():
            with store(sp, write=False) as cache:
                if cache.db is not None:
                    existing_keys.update(r[0] for r in cache.db.execute("SELECT key FROM observations"))

    reused_per_tier = 0
    singleton_per_tier = 0
    new_per_tier = 0
    pending_by_tier = Counter()
    pending_by_task = Counter()

    for task, entries in by_task.items():
        for req, is_singleton, reused in entries:
            if is_singleton:
                singleton_per_tier += 1
                continue
            if reused:
                reused_per_tier += 1
                continue
            new_per_tier += 1
            rendered = req.input_hash()
            for tier, model_key in meta["models"].items():
                key = req.fingerprint(model_key, rendered)
                if key not in existing_keys:
                    pending_by_tier[tier] += 1
                    pending_by_task[task] += 1

    report = {
        "manifest": str(manifest_path),
        "manifest_sha256": meta["inventory"],
        "singleton_rows_all4tiers": singleton_per_tier * len(ALL_TIERS),
        "reused_requests_all4tiers": reused_per_tier * len(ALL_TIERS),
        "new_requests_all4tiers": new_per_tier * len(ALL_TIERS),
        "pending_requests_by_tier": {t: pending_by_tier[t] for t in ALL_TIERS},
        "pending_requests_by_task_all4tiers": {t: pending_by_task[t] for t in EXT8_TASKS},
        "total_pending_requests": sum(pending_by_tier.values()),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def cmd_collect(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest)
    tiers = tuple(args.tiers)
    for t in tiers:
        if t not in MODELS:
            raise ValueError(f"Unknown tier: {t}")
    meta = build_acquisition_meta(manifest_path, tiers=ALL_TIERS)
    by_task = build_manifest_requests(manifest_path, only_new=True)
    store_path = Path(args.store)
    runtime = {
        "gpu": int(args.gpu),
        "port": int(args.port),
        "concurrency": int(args.concurrency),
        "batch_size": int(args.batch_size),
    }

    wall_start = time.monotonic()
    tier_reports: dict[str, Any] = {}

    with store(store_path, write=True) as cache:
        cache.mode("local_dm")
        for tier in tiers:
            model_key = meta["models"][tier]
            jobs: list[tuple[Request, str, int | None]] = []
            already_cached = 0
            for task in EXT8_TASKS:
                for req, _, _ in by_task.get(task, ()):
                    rendered = req.input_hash()
                    key = req.fingerprint(model_key, rendered)
                    if cache.get(key, len(req.prompt[2])) is not None:
                        already_cached += 1
                        continue
                    jobs.append((req, key, None))

            if not jobs:
                LOGGER.info("[%s] 0 pending jobs (%d already cached)", tier, already_cached)
                tier_reports[tier] = {
                    "gpu": runtime["gpu"],
                    "port": runtime["port"],
                    "already_cached": already_cached,
                    "collected": 0,
                    "card_seconds": 0.0,
                    "wall_seconds_incl_container": 0.0,
                    "segments": {},
                }
                continue

            LOGGER.info(
                "[%s] GPU=%d port=%d launching SGLang for %d pending jobs (%d cached)",
                tier,
                runtime["gpu"],
                runtime["port"],
                len(jobs),
                already_cached,
            )
            t0 = time.monotonic()
            tier_card_sec = 0.0
            seg_stats: dict[str, dict[str, Any]] = {}

            def _seg_key(job: tuple[Request, str, int | None]) -> tuple[str, str, int]:
                r = job[0]
                return (r.task, r.kind, r.k)

            with local_executor(tier, meta, runtime) as live:
                t_ready = time.monotonic()
                startup_sec = t_ready - t0
                LOGGER.info("[%s] SGLang ready in %.1fs", tier, startup_sec)

                for seg, batch_iter in groupby(sorted(jobs, key=_seg_key), _seg_key):
                    work = list(batch_iter)
                    seg_name = f"{seg[0]}__{seg[1]}__k{seg[2]}"
                    seg_sec = 0.0
                    seg_tok = 0
                    for i in range(0, len(work), runtime["batch_size"]):
                        chunk = work[i : i + runtime["batch_size"]]
                        actions, backend = live.prepare(chunk)
                        keys = list(map(itemgetter(1), chunk))
                        if [a.key for a in actions] != keys or any(a.tier != tier for a in actions):
                            raise ValueError("unmatched request keys")
                        attempt = cache.start(
                            tier,
                            keys,
                            {
                                "model": model_key,
                                "segment": seg,
                                "inventory": meta["inventory"],
                                "runtime": runtime,
                            },
                        )
                        obs = backend.execute(actions)
                        failures, seconds = cache.finish(attempt, actions, obs)
                        seg_sec += seconds
                        seg_tok += sum(a.tokens for a in actions)
                        tier_card_sec += seconds
                        if failures:
                            raise RuntimeError(
                                f"tier={tier} seg={seg_name} attempt={attempt}: {len(failures)} failures"
                            )
                    seg_stats[seg_name] = {
                        "requests": len(work),
                        "tokens": seg_tok,
                        "card_seconds": round(seg_sec, 4),
                        "sec_per_mtok": round(seg_sec * 1e6 / seg_tok, 3) if seg_tok else 0.0,
                    }
                    LOGGER.info(
                        "[%s] %s done: %d req, %d tok, %.2fs (%.1f s/Mtok)",
                        tier,
                        seg_name,
                        len(work),
                        seg_tok,
                        seg_sec,
                        seg_stats[seg_name]["sec_per_mtok"],
                    )

            t_end = time.monotonic()
            tier_reports[tier] = {
                "gpu": runtime["gpu"],
                "port": runtime["port"],
                "already_cached": already_cached,
                "collected": len(jobs),
                "startup_seconds": round(startup_sec, 2),
                "card_seconds": round(tier_card_sec, 4),
                "wall_seconds_incl_container": round(t_end - t0, 2),
                "segments": seg_stats,
            }
            if tier != tiers[-1]:
                time.sleep(3.0)

        summary = {
            "manifest": str(manifest_path),
            "manifest_sha256": meta["inventory"],
            "store": str(store_path),
            "runtime": runtime,
            "tiers": tier_reports,
            "total_wall_seconds": round(time.monotonic() - wall_start, 2),
            "store_totals": cache.accounting(),
        }

    if args.report_out:
        out_p = Path(args.report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def cmd_freeze(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest)
    dev_snap_dir = Path(args.dev_snapshot)
    snap_out = Path(args.snapshot)
    store_paths = [Path(p) for p in args.stores]

    meta = build_acquisition_meta(manifest_path, tiers=ALL_TIERS)
    by_task = build_manifest_requests(manifest_path, only_new=False)

    measured: dict[str, dict[str, Any]] = {}
    store_accounting: dict[str, Any] = {}
    for sp in store_paths:
        with store(sp, write=False) as cache:
            if cache.db is None:
                raise FileNotFoundError(f"Missing store {sp}")
            store_accounting[str(sp)] = cache.accounting()
            for key, payload, checksum in cache.db.execute(
                "SELECT key, payload, checksum FROM observations"
            ):
                data = json.loads(payload)
                if digest([key, data]) != checksum:
                    raise ValueError(f"Damaged observation {key} in {sp}")
                if key in measured and measured[key] != data:
                    raise ValueError(f"Conflicting duplicate key {key}")
                measured[key] = data

    dev_snap = Snapshot(dev_snap_dir)
    dev_snap.verify()
    meta["parent_development_snapshot_version"] = dev_snap.version

    e16_root = DEFAULT_E16_ROOT
    tasks_meta = {
        t["id"]: t for t in json.loads((e16_root / "sample_manifest/tasks.json").read_text(encoding="utf-8"))
    }

    if not snap_out.exists():
        with publish(snap_out, meta) as writer:
            for task in EXT8_TASKS:
                entries = by_task[task]
                needed_cids = {m for req, _, _ in entries for m in req.members}

                dev_s0: dict[tuple[str, str], dict[str, Any]] = {}
                dev_groups: dict[tuple[str, str, int, tuple[str, ...]], dict[str, Any]] = {}
                for row in dev_snap.rows(task):
                    if row["split"] != "test":
                        continue
                    if row["structure"] == "S0" and row["candidate_id"] in needed_cids:
                        dev_s0[(row["tier"], row["candidate_id"])] = row
                    elif row["structure"] in ("S1", "S2") and len(row["member_item_ids"]) > 1:
                        dev_groups[
                            (row["tier"], row["structure"], int(row["requested_k"]), tuple(row["member_item_ids"]))
                        ] = row

                tmeta = tasks_meta[task]
                filters = [("nested_slice", "in", ["100", "250"])] if task == "biodex_reaction" else None
                tbl = pq.read_table(
                    e16_root / "sample_manifest" / tmeta["parquet_relpath"],
                    columns=["candidate_id", "inputs_json", "split"],
                    filters=filters,
                )
                inputs = {
                    r["candidate_id"]: json.loads(r["inputs_json"])
                    for r in tbl.to_pylist()
                    if r["split"] == "test" and r["candidate_id"] in needed_cids
                }

                with writer.task(task) as save:
                    # 1. S0 for all test candidates across all 4 tiers (100% reused from dev-v1)
                    for cid in sorted(needed_cids):
                        prompt = P.build_tdecision_item(PROTOCOL, tmeta, inputs[cid])
                        s0_req = Request(task, "test", "S0", cid, (cid,), prompt)
                        rendered = s0_req.input_hash()
                        for tier in ALL_TIERS:
                            old = dev_s0.get((tier, cid))
                            if old is None:
                                raise ValueError(f"Missing S0 in dev-v1: {task} {tier} {cid}")
                            if old["rendered_input_hash"] != rendered:
                                raise ValueError(f"S0 hash mismatch: {task} {tier} {cid}")
                            data = {
                                "probs": (1.0 - float(old["prob_true"]), float(old["prob_true"])),
                                "tokens": int(old["prompt_tokens"]),
                                "rate": float(old["rate"]),
                                "mass": float(old["label_mass"]),
                                "source": f"dev_v1:{old['rate_source']}",
                            }
                            key = s0_req.fingerprint(meta["models"][tier], rendered)
                            save(s0_req, tier, key, rendered, data)

                    # 2. S1 & S2 for all canonical groups (singletons, reused, newly measured)
                    for req, is_singleton, reused in entries:
                        rendered = req.input_hash()
                        for tier in ALL_TIERS:
                            model_key = meta["models"][tier]
                            key = req.fingerprint(model_key, rendered)
                            if is_singleton:
                                data = {
                                    "probs": (),
                                    "tokens": 0,
                                    "rate": 0.0,
                                    "mass": 0.0,
                                    "source": "singleton",
                                }
                            elif reused:
                                old = dev_groups.get((tier, req.kind, req.k, req.members))
                                if old is None:
                                    raise ValueError(
                                        f"Missing reused group in dev-v1: {task} {tier} {req.kind} k={req.k}"
                                    )
                                if old["rendered_input_hash"] != rendered:
                                    raise ValueError(f"Reused group hash mismatch: {task} {tier} {req.kind}")
                                probs = (
                                    (1.0 - float(old["p_group_positive"]), float(old["p_group_positive"]))
                                    if req.kind == "S1"
                                    else tuple(float(x) for x in old["choice_probs"])
                                )
                                data = {
                                    "probs": probs,
                                    "tokens": int(old["prompt_tokens"]),
                                    "rate": float(old["rate"]),
                                    "mass": float(old["label_mass"]),
                                    "source": f"dev_v1:{old['rate_source']}",
                                }
                            else:
                                data = measured.get(key)
                                if data is None:
                                    raise ValueError(
                                        f"Missing newly collected observation: {task} {tier} {req.kind} k={req.k} {key}"
                                    )
                            save(req, tier, key, rendered, data)

    frozen = Snapshot(snap_out)
    frozen.verify()
    counts = Counter()
    seg_summary: dict[str, dict[str, Any]] = defaultdict(lambda: {"requests": 0, "tokens": 0, "card_seconds": 0.0})
    bundle_checks = {}
    for task in EXT8_TASKS:
        for row in frozen.rows(task):
            if row["structure"] == "S0":
                counts["S0_reused"] += 1
            elif row["rate_source"] == "singleton":
                counts["group_singleton"] += 1
            elif row["rate_source"] == "measured":
                counts["group_measured"] += 1
                seg_k = f"{row['tier']}__{task}__{row['structure']}__k{row['requested_k']}"
                seg_summary[seg_k]["requests"] += 1
                seg_summary[seg_k]["tokens"] += int(row["prompt_tokens"])
                seg_summary[seg_k]["card_seconds"] += float(row["rate"]) * int(row["prompt_tokens"]) / 1e6
            else:
                counts["group_reused"] += 1
        b = frozen.bundle(task, split="test")
        bundle_checks[task] = {
            "n_candidates": len(b.candidates),
            "n_actions": len(b.actions),
            "n_observations": len(b.observations),
        }

    by_tier = defaultdict(lambda: {"requests": 0, "tokens": 0, "card_seconds": 0.0})
    by_task_meas = defaultdict(lambda: {"requests": 0, "tokens": 0, "card_seconds": 0.0})
    for seg_k, st in seg_summary.items():
        tier, task, _, _ = seg_k.split("__")
        by_tier[tier]["requests"] += st["requests"]
        by_tier[tier]["tokens"] += st["tokens"]
        by_tier[tier]["card_seconds"] += st["card_seconds"]
        by_task_meas[task]["requests"] += st["requests"]
        by_task_meas[task]["tokens"] += st["tokens"]
        by_task_meas[task]["card_seconds"] += st["card_seconds"]

    total_meas_sec = sum(v["card_seconds"] for v in by_tier.values())
    final_summary = {
        "snapshot": str(snap_out),
        "snapshot_version": frozen.version,
        "manifest": str(manifest_path),
        "manifest_sha256": meta["inventory"],
        "parent_development_snapshot_version": dev_snap.version,
        "counts": dict(counts),
        "measured_total_card_seconds": round(total_meas_sec, 4),
        "measured_total_card_minutes": round(total_meas_sec / 60.0, 4),
        "measured_by_tier": {
            t: {
                "requests": by_tier[t]["requests"],
                "tokens": by_tier[t]["tokens"],
                "card_seconds": round(by_tier[t]["card_seconds"], 4),
                "sec_per_mtok": round(by_tier[t]["card_seconds"] * 1e6 / by_tier[t]["tokens"], 3),
            }
            for t in ALL_TIERS
        },
        "measured_by_task": {
            t: {
                "requests": by_task_meas[t]["requests"],
                "tokens": by_task_meas[t]["tokens"],
                "card_seconds": round(by_task_meas[t]["card_seconds"], 4),
                "card_minutes": round(by_task_meas[t]["card_seconds"] / 60.0, 4),
            }
            for t in EXT8_TASKS
        },
        "store_accounting": store_accounting,
        "bundle_checks": bundle_checks,
    }
    if args.summary_out:
        sp_out = Path(args.summary_out)
        sp_out.parent.mkdir(parents=True, exist_ok=True)
        sp_out.write_text(json.dumps(final_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(final_summary, indent=2, ensure_ascii=False))
    return final_summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Collect and freeze Plan A natural canonical backfill.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bm = sub.add_parser("build-manifest")
    p_bm.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p_bm.add_argument("--dev-snapshot", default=str(DEFAULT_DEV_SNAPSHOT))

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p_plan.add_argument("--stores", nargs="*", default=[])

    p_col = sub.add_parser("collect")
    p_col.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p_col.add_argument("--tiers", nargs="+", required=True)
    p_col.add_argument("--gpu", type=int, required=True)
    p_col.add_argument("--port", type=int, required=True)
    p_col.add_argument("--store", required=True)
    p_col.add_argument("--concurrency", type=int, default=32)
    p_col.add_argument("--batch-size", type=int, default=128)
    p_col.add_argument("--report-out", default="")

    p_frz = sub.add_parser("freeze")
    p_frz.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p_frz.add_argument("--dev-snapshot", default=str(DEFAULT_DEV_SNAPSHOT))
    p_frz.add_argument("--stores", nargs="+", required=True)
    p_frz.add_argument("--snapshot", required=True)
    p_frz.add_argument("--summary-out", default="")

    args = ap.parse_args()
    if args.cmd == "build-manifest":
        cmd_build_manifest(args)
    elif args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "collect":
        cmd_collect(args)
    elif args.cmd == "freeze":
        cmd_freeze(args)


if __name__ == "__main__":
    main()
