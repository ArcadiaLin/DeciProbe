"""Collect and freeze §2.3 controlled sparse S1/S2 observations via local DM tiers.

Uses the sanctioned `system.layer2.acquisition` primitives (`live.local_executor`,
`store.store`, `snapshot.publish`, `Snapshot`) without modifying `development-v1`
or `runs/acquisition/observations.sqlite`.

Supports dual-GPU parallel execution by splitting tiers across independent per-GPU
SQLite stores (e.g., GPU 0: tdec_9b + tdec_0p8b; GPU 1: tdec_4b + tdec_2b), then
atomically publishing a verified `Snapshot` combining:
  - 100% reused S0 observations from `runs/acquisition/development-v1`
  - 526 byte-identical reused S1/S2 groups from `runs/acquisition/development-v1`
  - 642 newly collected S1/S2 groups (5,136 measured requests across 4 tiers)
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections import Counter, defaultdict
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml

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
DEFAULT_MANIFEST = Path("runs/main2/external-gold/s23_controlled_groups_manifest.csv")
DEFAULT_DEV_SNAPSHOT = Path("runs/acquisition/development-v1")
DEFAULT_E16_ROOT = Path("runs/e16-bucket-criteria/active_e02_semceb")
DEFAULT_E17_ROOT = Path("runs/e17-operator-structure")


def build_acquisition_meta(manifest_path: Path, tiers: tuple[str, ...] = ALL_TIERS) -> dict[str, Any]:
    """Build exact acquisition metadata matching `system.layer2.acquisition.engine`."""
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
        "source": "controlled_sparse_manifest_v1",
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


def _load_task_inputs(
    task: str,
    e16_root: Path = DEFAULT_E16_ROOT,
    e17_root: Path = DEFAULT_E17_ROOT,
) -> tuple[dict[str, Any], str | None, str, dict[str, dict[str, Any]]]:
    tasks_meta = {
        t["id"]: t for t in json.loads((e16_root / "sample_manifest/tasks.json").read_text(encoding="utf-8"))
    }
    meta = dict(tasks_meta[task])
    gparq = pq.read_table(
        e17_root / "sample_manifest/groups" / f"{task}__k4.parquet",
        columns=["shared_alias"],
    ).to_pylist()
    shared_vals = {r["shared_alias"] for r in gparq}
    if len(shared_vals) != 1:
        raise ValueError(f"Expected unique shared_alias for {task}, got {shared_vals}")
    meta["_shared_alias"] = next(iter(shared_vals))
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


def build_manifest_requests(
    manifest_path: Path,
    *,
    only_new: bool = False,
) -> dict[str, list[tuple[Request, int, bool, str]]]:
    """Build exact (Request, expected_tokens, reused_flag, stratum) entries per task."""
    cman = pd.read_csv(manifest_path)
    by_task: dict[str, list[tuple[Request, int, bool, str]]] = {}

    for task in sorted(cman["task"].unique()):
        sub = cman[cman["task"] == task]
        tm, shared_alias, member_alias, inputs = _load_task_inputs(task)
        entries: list[tuple[Request, int, bool, str]] = []
        for _, row in sub.iterrows():
            reused = bool(row["reused_from_dev_v1"])
            if only_new and reused:
                continue
            k = int(row["k"])
            stratum = str(row["stratum"])
            bucket = f"controlled_{stratum}"
            members = tuple(str(row["member_ids"]).split("|"))
            if len(members) != k or len(set(members)) != k:
                raise ValueError(f"Invalid member list for {task} k={k}: {members}")
            shared_rec = inputs[members[0]][shared_alias] if shared_alias else None
            member_recs = [inputs[m][member_alias] for m in members]
            gid = digest([task, "test", bucket, k, members])
            for kind, render_fn, tok_col in (
                ("S1", ST.build_group_existence_item, "actual_s1_prompt_tokens"),
                ("S2", ST.build_count_witness_item, "actual_s2_prompt_tokens"),
            ):
                prompt = render_fn(tm, shared_rec, member_recs)
                req = Request(
                    task=task,
                    split="test",
                    kind=kind,
                    identity=gid,
                    members=members,
                    prompt=prompt,
                    k=k,
                    bucket=bucket,
                )
                entries.append((req, int(row[tok_col]), reused, stratum))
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
    new_total_per_tier = 0
    pending_by_tier = Counter()
    tokens_pending_by_tier = Counter()

    for entries in by_task.values():
        for req, exp_tok, reused, _ in entries:
            if reused:
                reused_per_tier += 1
                continue
            new_total_per_tier += 1
            rendered = req.input_hash()
            for tier, model_key in meta["models"].items():
                key = req.fingerprint(model_key, rendered)
                if key not in existing_keys:
                    pending_by_tier[tier] += 1
                    tokens_pending_by_tier[tier] += exp_tok

    report = {
        "manifest": str(manifest_path),
        "manifest_sha256": meta["inventory"],
        "reused_requests_all4tiers": reused_per_tier * len(ALL_TIERS),
        "new_requests_all4tiers": new_total_per_tier * len(ALL_TIERS),
        "pending_requests_by_tier": {t: pending_by_tier[t] for t in ALL_TIERS},
        "pending_tokens_by_tier": {t: tokens_pending_by_tier[t] for t in ALL_TIERS},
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
            jobs: list[tuple[Request, str, int]] = []
            already_cached = 0
            for task in sorted(by_task):
                for req, exp_tok, _, _ in by_task[task]:
                    rendered = req.input_hash()
                    key = req.fingerprint(model_key, rendered)
                    if cache.get(key, len(req.prompt[2])) is not None:
                        already_cached += 1
                        continue
                    jobs.append((req, key, exp_tok))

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

            def _seg_key(job: tuple[Request, str, int]) -> tuple[str, str, int]:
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
                                f"tier={tier} seg={seg_name} attempt={attempt}: {len(failures)} failures: {failures}"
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
                # Allow nvidia-smi's trailing 1s utilization window to settle after docker rm.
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

    # Load all measured observations from all per-GPU stores (read-only)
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

    # Verify development-v1 snapshot integrity before reading reused S0/S1/S2
    dev_snap = Snapshot(dev_snap_dir)
    dev_snap.verify()
    meta["parent_development_snapshot_version"] = dev_snap.version

    e16_root = DEFAULT_E16_ROOT
    tasks_meta = {
        t["id"]: t for t in json.loads((e16_root / "sample_manifest/tasks.json").read_text(encoding="utf-8"))
    }

    counts = Counter()
    seg_summary: dict[str, dict[str, Any]] = defaultdict(lambda: {"requests": 0, "tokens": 0, "card_seconds": 0.0})

    # Publish snapshot atomically unless already published (idempotent summary generation)
    if not snap_out.exists():
        with publish(snap_out, meta) as writer:
            for task in sorted(by_task):
                entries = by_task[task]
                needed_cids = {m for req, _, _, _ in entries for m in req.members}

                dev_s0: dict[tuple[str, str], dict[str, Any]] = {}
                dev_groups: dict[tuple[str, str, int, tuple[str, ...]], dict[str, Any]] = {}
                for row in dev_snap.rows(task):
                    if row["split"] != "test":
                        continue
                    if row["structure"] == "S0" and row["candidate_id"] in needed_cids:
                        dev_s0[(row["tier"], row["candidate_id"])] = row
                    elif row["structure"] in ("S1", "S2"):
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
                    for cid in sorted(needed_cids):
                        prompt = P.build_tdecision_item(PROTOCOL, tmeta, inputs[cid])
                        s0_req = Request(task, "test", "S0", cid, (cid,), prompt)
                        rendered = s0_req.input_hash()
                        for tier in ALL_TIERS:
                            old = dev_s0.get((tier, cid))
                            if old is None:
                                raise ValueError(f"Missing S0 in development-v1: {task} {tier} {cid}")
                            if old["rendered_input_hash"] != rendered:
                                raise ValueError(f"S0 rendered_input_hash mismatch: {task} {tier} {cid}")
                            data = {
                                "probs": (1.0 - float(old["prob_true"]), float(old["prob_true"])),
                                "tokens": int(old["prompt_tokens"]),
                                "rate": float(old["rate"]),
                                "mass": float(old["label_mass"]),
                                "source": f"dev_v1:{old['rate_source']}",
                            }
                            key = s0_req.fingerprint(meta["models"][tier], rendered)
                            save(s0_req, tier, key, rendered, data)
                            counts["S0_reused"] += 1

                    for req, exp_tok, reused, _ in entries:
                        rendered = req.input_hash()
                        for tier in ALL_TIERS:
                            model_key = meta["models"][tier]
                            key = req.fingerprint(model_key, rendered)
                            if reused:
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
                                save(req, tier, key, rendered, data)
                                counts["group_reused"] += 1
                            else:
                                data = measured.get(key)
                                if data is None:
                                    raise ValueError(
                                        f"Missing newly collected observation: {task} {tier} {req.kind} k={req.k} {key}"
                                    )
                                if int(data["tokens"]) != exp_tok:
                                    raise ValueError(
                                        f"Token length mismatch for {key}: measured={data['tokens']} vs manifest={exp_tok}"
                                    )
                                save(req, tier, key, rendered, data)
                                counts["group_measured"] += 1

    # Verify published snapshot, aggregate measured segment stats, and verify Snapshot.bundle() on all 4 tasks
    frozen = Snapshot(snap_out)
    frozen.verify()
    counts.clear()
    bundle_checks = {}
    for task in sorted(by_task):
        for row in frozen.rows(task):
            if row["structure"] == "S0":
                counts["S0_reused"] += 1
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

    # Aggregate measured totals by tier and task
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
            for t in sorted(by_task_meas)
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
    ap = argparse.ArgumentParser(description="Collect and freeze §2.3 controlled sparse observations.")
    sub = ap.add_subparsers(dest="cmd", required=True)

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
    if args.cmd == "plan":
        cmd_plan(args)
    elif args.cmd == "collect":
        cmd_collect(args)
    elif args.cmd == "freeze":
        cmd_freeze(args)


if __name__ == "__main__":
    main()
