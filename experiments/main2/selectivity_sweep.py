"""Controlled Selectivity Sweep protocol, manifest builder, dual-GPU collector, and evaluator.

Constructs real-text, real-predicate, real-label workloads across target selectivities
  {0%, 0.5%, 1%, 2%, 5%, 10%, 15%, 20%, 30%, 50%} (adapted to feasible supply per task)
with fixed candidate size N=400 across 3 independent random seeds (20261221-20261223),
normal observable E17 `form_groups` hash grouping (zero online label visibility),
and preserved Join shared-entity constraints (50 entities x 8 candidates = 400).

Within each (task, seed), coupled positive-thinning keeps the underlying shared entities
and negative pool fixed while stepping selectivity down, providing paired variance reduction
and exact content-addressed group deduplication across adjacent selectivities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from collections import Counter, defaultdict
from importlib import import_module
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from eval.loaders import frozen_s0
from eval.loaders import manifest as load_manifest
from experiments.main2.eval_controlled_sparse import (
    ALL_TIERS,
    E16_DIR,
    E17_DIR,
    TASK_LABELS,
    TIER_LABELS,
    _configure_matplotlib,
    evaluate_group_structure,
)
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
from system.layer2.acquisition.live import Encoder, local_executor
from system.layer2.acquisition.snapshot import Snapshot, publish
from system.layer2.acquisition.store import store
from system.layer2.backends.loaders.e16_e17 import read_rates

LOGGER = logging.getLogger(__name__)
SWEEP_TASKS: dict[str, dict[str, Any]] = {
    "biodex_reaction": {
        "op": "join",
        "op_family": "shared_long_join",
        "rates": [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30],
        "n_entities": 50,
        "per_entity": 8,
    },
    "esci_exact": {
        "op": "join",
        "op_family": "shared_short_join",
        "rates": [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50],
        "n_entities": 50,
        "per_entity": 8,
    },
    "movie_negative": {
        "op": "filter",
        "op_family": "short_filter",
        "rates": [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50],
    },
    "fever_supports": {
        "op": "filter",
        "op_family": "fact_filter",
        "rates": [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50],
    },
}
SWEEP_SEEDS: tuple[int, ...] = (20261221, 20261222, 20261223)
WORKLOAD_N = 400
MAX_PROMPT_TOKENS = 16384

DEFAULT_SWEEP_DIR = Path("runs/main2/selectivity-sweep")
DEFAULT_STORE_DIR = Path("runs/acquisition/selectivity-sweep-v1-store")
DEFAULT_SNAPSHOT = Path("runs/acquisition/selectivity-sweep-v1")
DEFAULT_FIG_DEST = Path("docs/experiments/main2/external-gold/figures")
DEFAULT_REUSE_SNAPSHOTS = (
    Path("runs/acquisition/development-v1"),
    Path("runs/acquisition/controlled-sparse-v1"),
    Path("runs/acquisition/external-natural-v1"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
        "source": "selectivity_sweep_v1",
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


def _load_task_frame_and_sides(task: str):
    sl = import_module("experiments.e17-operator-structure.src.slices")
    e17_cfg = yaml.safe_load(
        (ROOT / "experiments/e17-operator-structure/config/default.yaml").read_text(encoding="utf-8")
    )
    tasks_meta = {
        t["id"]: t for t in json.loads((E16_DIR / "sample_manifest/tasks.json").read_text(encoding="utf-8"))
    }
    meta = dict(tasks_meta[task])
    frame = sl.load_task_frame(e17_cfg, meta)
    sides = sl.resolve_group_sides(meta, frame, sl.measure_sides(meta, frame), allow_long_member_side=True)
    df_t = frame[frame["split"] == "test"].copy().reset_index(drop=True)
    meta["_shared_alias"] = sides.get("shared_alias")
    shared_alias, member_alias = ST.resolve_sides(meta)
    inputs = {
        str(cid): json.loads(ij)
        for cid, ij in zip(df_t["candidate_id"], df_t["inputs_json"], strict=True)
    }
    return sl, e17_cfg, meta, sides, shared_alias, member_alias, df_t, inputs


def _sample_coupled_filter_workloads(
    df_t: pd.DataFrame,
    rates: list[float],
    seed: int,
) -> dict[float, list[str]]:
    """Coupled positive-thinning for Filter tasks: fixed N=400, nested positive/negative prefixes."""
    rng = np.random.default_rng(seed)
    pos_ids = sorted(df_t.loc[df_t["label"] == 1, "candidate_id"].astype(str).tolist())
    neg_ids = sorted(df_t.loc[df_t["label"] == 0, "candidate_id"].astype(str).tolist())
    rng.shuffle(pos_ids)
    rng.shuffle(neg_ids)

    max_p = max(round(r * WORKLOAD_N) for r in rates)
    if len(pos_ids) < max_p or len(neg_ids) < WORKLOAD_N:
        raise ValueError(f"Insufficient filter supply: pos={len(pos_ids)}<{max_p}, neg={len(neg_ids)}<{WORKLOAD_N}")

    pos_pool = pos_ids[:max_p]
    neg_pool = neg_ids[:WORKLOAD_N]
    workloads: dict[float, list[str]] = {}
    for rate in rates:
        n_pos = round(rate * WORKLOAD_N)
        n_neg = WORKLOAD_N - n_pos
        workloads[rate] = pos_pool[:n_pos] + neg_pool[:n_neg]
    return workloads


def _sample_coupled_join_workloads(
    df_t: pd.DataFrame,
    rates: list[float],
    n_entities: int,
    per_entity: int,
    seed: int,
) -> dict[float, list[str]]:
    """Coupled positive-thinning for Join tasks: 50 fixed entities x 8 candidates = 400.

    Selects 50 distinct entities with `neg >= per_entity` and total capped positives >= max_P,
    shuffles each entity's positives & negatives once per seed, then steps down total positives
    along a random permutation of the max_P positive slots so unchanged entities stay byte-identical.
    """
    rng = np.random.default_rng(seed)
    by_ent_pos: dict[str, list[str]] = {}
    by_ent_neg: dict[str, list[str]] = {}
    for gid, g in df_t.groupby("group_id", sort=True):
        gid_s = str(gid)
        p_ids = sorted(g.loc[g["label"] == 1, "candidate_id"].astype(str).tolist())
        n_ids = sorted(g.loc[g["label"] == 0, "candidate_id"].astype(str).tolist())
        if len(n_ids) >= per_entity:
            rng.shuffle(p_ids)
            rng.shuffle(n_ids)
            by_ent_pos[gid_s] = p_ids
            by_ent_neg[gid_s] = n_ids

    max_p = max(round(r * WORKLOAD_N) for r in rates)
    eligible = sorted(by_ent_pos.keys())
    if len(eligible) < n_entities:
        raise ValueError(f"Not enough entities with neg>={per_entity}: {len(eligible)} < {n_entities}")

    # Pick 50 entities via random draw; if capped positives < max_p, swap zero/low-pos entities for richer ones.
    rng.shuffle(eligible)
    chosen = list(eligible[:n_entities])
    reserve = list(eligible[n_entities:])
    cap_fn = lambda e: min(len(by_ent_pos[e]), per_entity)

    def _cap_sum(ents: list[str]) -> int:
        return sum(cap_fn(e) for e in ents)

    if _cap_sum(chosen) < max_p:
        # Sort reserve by descending cap (with random tie-break via existing shuffle) and swap lowest-cap chosen
        reserve.sort(key=cap_fn, reverse=True)
        for cand in reserve:
            if _cap_sum(chosen) >= max_p:
                break
            min_idx = min(range(len(chosen)), key=lambda i: cap_fn(chosen[i]))
            if cap_fn(cand) > cap_fn(chosen[min_idx]):
                chosen[min_idx] = cand

    if _cap_sum(chosen) < max_p:
        raise ValueError(f"Infeasible max_p={max_p} on {n_entities} entities (max cap={_cap_sum(chosen)})")

    # Build a natural entity-proportional allocation of max_p positive slots across the 50 chosen entities
    avail_slots: list[tuple[str, int]] = []
    for e in sorted(chosen):
        for slot_i in range(cap_fn(e)):
            avail_slots.append((e, slot_i))
    rng.shuffle(avail_slots)
    active_slots = avail_slots[:max_p]

    # Step down from max_p to 0 by keeping the prefix active_slots[:n_pos]
    workloads: dict[float, list[str]] = {}
    for rate in rates:
        n_pos = round(rate * WORKLOAD_N)
        pos_cnt = Counter(e for e, _ in active_slots[:n_pos])
        cids: list[str] = []
        for e in sorted(chosen):
            k_p = pos_cnt[e]
            k_n = per_entity - k_p
            cids.extend(by_ent_pos[e][:k_p])
            cids.extend(by_ent_neg[e][:k_n])
        if len(cids) != WORKLOAD_N:
            raise AssertionError(f"Expected {WORKLOAD_N} cids, got {len(cids)}")
        workloads[rate] = cids
    return workloads


def _index_reusable_snapshots(
    reuse_paths: tuple[Path, ...],
) -> dict[str, dict[tuple[str, str, int, tuple[str, ...]], dict[str, Any]]]:
    """Load existing S1/S2 observations across all 4 tiers from available frozen snapshots."""
    reusable: dict[str, dict[tuple[str, str, int, tuple[str, ...]], dict[str, Any]]] = defaultdict(dict)
    for sp in reuse_paths:
        if not sp.exists():
            continue
        snap = Snapshot(sp)
        for task in SWEEP_TASKS:
            if task not in snap.meta["files"]:
                continue
            for row in snap.rows(task):
                if row["split"] == "test" and row["structure"] in ("S1", "S2") and len(row["member_item_ids"]) > 1:
                    k_key = (row["tier"], row["structure"], int(row["requested_k"]), tuple(row["member_item_ids"]))
                    reusable[task].setdefault(k_key, row)
    return reusable


def cmd_build_manifest(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse_paths = tuple(Path(p) for p in args.reuse_snapshots)
    reusable = _index_reusable_snapshots(reuse_paths)
    encoder = Encoder(Path("/srv/models/t-tech/T-Decision-1-4B"))

    workload_rows: list[dict[str, Any]] = []
    unique_group_rows: list[dict[str, Any]] = []
    stats_by_task: dict[str, Any] = {}

    for task, spec in SWEEP_TASKS.items():
        sl, e17_cfg, meta, sides, shared_alias, member_alias, df_t, inputs = _load_task_frame_and_sides(task)
        max_prefill = int(e17_cfg["serving"]["max_prefill_tokens"])
        df_idx = df_t.set_index("candidate_id", drop=False)
        y_map = dict(zip(df_t["candidate_id"].astype(str), df_t["label"].astype(int), strict=True))

        seen_unique: dict[tuple[int, tuple[str, ...]], dict[str, Any]] = {}
        t_total_groups = 0
        t_reused_groups = 0
        t_new_groups = 0
        t_new_toks = 0

        for seed in SWEEP_SEEDS:
            if spec["op"] == "filter":
                w_map = _sample_coupled_filter_workloads(df_t, spec["rates"], seed)
            else:
                w_map = _sample_coupled_join_workloads(
                    df_t, spec["rates"], spec["n_entities"], spec["per_entity"], seed
                )
            for rate in spec["rates"]:
                cids = w_map[rate]
                realized_pos = sum(y_map[c] for c in cids)
                if realized_pos != round(rate * WORKLOAD_N):
                    raise AssertionError(f"Mismatch pos count for {task} seed={seed} rate={rate}")
                sub_df = df_idx.loc[cids].reset_index(drop=True)
                for k in (4, 8):
                    # Normal observable E17 hash grouping (zero label peeking!)
                    gs = sl.form_groups(
                        meta,
                        sub_df,
                        bucket_id=f"sweep_p{round(rate * 1000):04d}_s{seed}",
                        k=k,
                        seed=int(e17_cfg["seed"]),
                        sides=sides,
                        max_prefill_tokens=max_prefill,
                    )
                    covered = set()
                    for g in gs:
                        mems = tuple(str(x) for x in g["member_candidate_ids"])
                        if len(mems) != k:
                            raise AssertionError(f"Non-full group size {len(mems)} != {k} in {task}")
                        covered.update(mems)
                        t_total_groups += 1
                        ukey = (k, mems)
                        if ukey not in seen_unique:
                            shared_rec = inputs[mems[0]][shared_alias] if shared_alias else None
                            member_recs = [inputs[m][member_alias] for m in mems]
                            p_s1 = ST.build_group_existence_item(meta, shared_rec, member_recs)
                            p_s2 = ST.build_count_witness_item(meta, shared_rec, member_recs)
                            h1 = P.sha256_text(P.render_new256_user_content(*p_s1))
                            h2 = P.sha256_text(P.render_new256_user_content(*p_s2))
                            _, in1, _ = P.encode_new256_prompt(
                                encoder.tokenizer, *p_s1, profile_token_ids=encoder.ids[: len(p_s1[2])]
                            )
                            _, in2, _ = P.encode_new256_prompt(
                                encoder.tokenizer, *p_s2, profile_token_ids=encoder.ids[: len(p_s2[2])]
                            )
                            tok1, tok2 = len(in1), len(in2)
                            if tok1 > MAX_PROMPT_TOKENS or tok2 > MAX_PROMPT_TOKENS:
                                raise AssertionError(f"Prompt overflow >{MAX_PROMPT_TOKENS}: {task} {tok1}/{tok2}")

                            # Check exact reuse across ALL 4 tiers & both structures
                            reused = True
                            for tier in ALL_TIERS:
                                r1 = reusable[task].get((tier, "S1", k, mems))
                                r2 = reusable[task].get((tier, "S2", k, mems))
                                if (
                                    r1 is None
                                    or r2 is None
                                    or r1["rendered_input_hash"] != h1
                                    or r2["rendered_input_hash"] != h2
                                ):
                                    reused = False
                                    break
                            rec = {
                                "task": task,
                                "op": spec["op"],
                                "op_family": spec["op_family"],
                                "k": k,
                                "n_pos": sum(y_map[m] for m in mems),
                                "reused_from_existing": reused,
                                "actual_s1_prompt_tokens": tok1,
                                "actual_s2_prompt_tokens": tok2,
                                "member_ids": "|".join(mems),
                            }
                            seen_unique[ukey] = rec
                            unique_group_rows.append(rec)
                            if reused:
                                t_reused_groups += 1
                            else:
                                t_new_groups += 1
                                t_new_toks += tok1 + tok2

                        workload_rows.append(
                            {
                                "task": task,
                                "op": spec["op"],
                                "op_family": spec["op_family"],
                                "seed": seed,
                                "target_selectivity": rate,
                                "realized_selectivity": realized_pos / WORKLOAD_N,
                                "k": k,
                                "group_n_pos": sum(y_map[m] for m in mems),
                                "member_ids": "|".join(mems),
                            }
                        )
                    if len(covered) != WORKLOAD_N:
                        raise AssertionError(f"Coverage mismatch {len(covered)} != {WORKLOAD_N}")

        stats_by_task[task] = {
            "rates": spec["rates"],
            "n_workloads": len(SWEEP_SEEDS) * len(spec["rates"]),
            "total_group_instances": t_total_groups,
            "unique_groups": len(seen_unique),
            "reused_unique_groups": t_reused_groups,
            "new_unique_groups": t_new_groups,
            "new_requests_all4tiers": t_new_groups * 2 * len(ALL_TIERS),
            "new_tokens_per_tier": t_new_toks,
        }
        LOGGER.info("Sweep manifest %s: %s", task, stats_by_task[task])

    w_path = out_dir / "workloads_manifest.csv"
    u_path = out_dir / "unique_groups_manifest.csv"
    pd.DataFrame(workload_rows).to_csv(w_path, index=False)
    pd.DataFrame(unique_group_rows).to_csv(u_path, index=False)

    e16_rates = read_rates(E16_DIR / "cost_ledger.jsonl", "task_segment")
    tot_new_toks = sum(v["new_tokens_per_tier"] for v in stats_by_task.values())
    est_card_sec = sum(tot_new_toks * float(e16_rates[t]) / 1e6 for t in ALL_TIERS)
    protocol = {
        "protocol_id": "main2_selectivity_sweep_v1",
        "workload_size_n": WORKLOAD_N,
        "seeds": list(SWEEP_SEEDS),
        "max_prompt_tokens_verified": MAX_PROMPT_TOKENS,
        "coupling": "coupled_positive_thinning_per_seed_with_unmodified_E17_observable_hash_grouping",
        "tasks": SWEEP_TASKS,
        "stats_by_task": stats_by_task,
        "total_unique_groups": len(unique_group_rows),
        "total_new_requests_all4tiers": sum(v["new_requests_all4tiers"] for v in stats_by_task.values()),
        "total_new_tokens_per_tier": tot_new_toks,
        "estimated_card_minutes_all4tiers": round(est_card_sec / 60.0, 2),
        "digests": {
            str(w_path): _sha256(w_path),
            str(u_path): _sha256(u_path),
        },
    }
    (out_dir / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(protocol, indent=2, ensure_ascii=False))
    return protocol


def _build_unique_requests(
    unique_manifest: Path,
    *,
    only_new: bool = False,
) -> dict[str, list[tuple[Request, int, bool]]]:
    df = pd.read_csv(unique_manifest)
    by_task: dict[str, list[tuple[Request, int, bool]]] = {}
    for task in SWEEP_TASKS:
        sub = df[df["task"] == task]
        if sub.empty:
            continue
        _, _, meta, _, shared_alias, member_alias, _, inputs = _load_task_frame_and_sides(task)
        entries: list[tuple[Request, int, bool]] = []
        for row in sub.itertuples(index=False):
            reused = bool(row.reused_from_existing)
            if only_new and reused:
                continue
            k = int(row.k)
            members = tuple(str(row.member_ids).split("|"))
            bucket = f"sweep_k{k}"
            gid = digest([task, "test", bucket, k, members])
            shared_rec = inputs[members[0]][shared_alias] if shared_alias else None
            member_recs = [inputs[m][member_alias] for m in members]
            for kind, render_fn, exp_tok in (
                ("S1", ST.build_group_existence_item, int(row.actual_s1_prompt_tokens)),
                ("S2", ST.build_count_witness_item, int(row.actual_s2_prompt_tokens)),
            ):
                prompt = render_fn(meta, shared_rec, member_recs)
                req = Request(task, "test", kind, gid, members, prompt, k, bucket)
                entries.append((req, exp_tok, reused))
        by_task[task] = entries
    return by_task


def cmd_collect(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.unique_manifest)
    tiers = tuple(args.tiers)
    for t in tiers:
        if t not in MODELS:
            raise ValueError(f"Unknown tier: {t}")
    meta = build_acquisition_meta(manifest_path, tiers=ALL_TIERS)
    by_task = _build_unique_requests(manifest_path, only_new=True)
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
            for task in SWEEP_TASKS:
                for req, exp_tok, _ in by_task.get(task, ()):
                    rendered = req.input_hash()
                    key = req.fingerprint(model_key, rendered)
                    if cache.get(key, len(req.prompt[2])) is not None:
                        already_cached += 1
                        continue
                    jobs.append((req, key, exp_tok))

            if not jobs:
                tier_reports[tier] = {"collected": 0, "already_cached": already_cached, "card_seconds": 0.0}
                continue

            LOGGER.info(
                "[%s] GPU=%d port=%d launching SGLang for %d pending sweep jobs (%d cached)",
                tier,
                runtime["gpu"],
                runtime["port"],
                len(jobs),
                already_cached,
            )
            t0 = time.monotonic()
            tier_card_sec = 0.0
            seg_stats: dict[str, Any] = {}

            def _seg_key(job: tuple[Request, str, int]) -> tuple[str, str, int]:
                r = job[0]
                return (r.task, r.kind, r.k)

            with local_executor(tier, meta, runtime) as live:
                startup_sec = time.monotonic() - t0
                for seg, batch_iter in groupby(sorted(jobs, key=_seg_key), _seg_key):
                    work = list(batch_iter)
                    seg_name = f"{seg[0]}__{seg[1]}__k{seg[2]}"
                    seg_sec = 0.0
                    seg_tok = 0
                    for i in range(0, len(work), runtime["batch_size"]):
                        chunk = work[i : i + runtime["batch_size"]]
                        actions, backend = live.prepare(chunk)
                        keys = list(map(itemgetter(1), chunk))
                        attempt = cache.start(
                            tier,
                            keys,
                            {"model": model_key, "segment": seg, "inventory": meta["inventory"], "runtime": runtime},
                        )
                        obs = backend.execute(actions)
                        failures, seconds = cache.finish(attempt, actions, obs)
                        seg_sec += seconds
                        seg_tok += sum(a.tokens for a in actions)
                        tier_card_sec += seconds
                        if failures:
                            raise RuntimeError(f"tier={tier} seg={seg_name}: {len(failures)} failures")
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

            tier_reports[tier] = {
                "gpu": runtime["gpu"],
                "port": runtime["port"],
                "already_cached": already_cached,
                "collected": len(jobs),
                "startup_seconds": round(startup_sec, 2),
                "card_seconds": round(tier_card_sec, 4),
                "wall_seconds_incl_container": round(time.monotonic() - t0, 2),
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
        p_out = Path(args.report_out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def cmd_freeze(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.unique_manifest)
    snap_out = Path(args.snapshot)
    reuse_paths = tuple(Path(p) for p in args.reuse_snapshots)
    store_paths = [Path(p) for p in args.stores]

    meta = build_acquisition_meta(manifest_path, tiers=ALL_TIERS)
    by_task = _build_unique_requests(manifest_path, only_new=False)

    measured: dict[str, dict[str, Any]] = {}
    store_accounting: dict[str, Any] = {}
    for sp in store_paths:
        with store(sp, write=False) as cache:
            store_accounting[str(sp)] = cache.accounting()
            for key, payload, checksum in cache.db.execute("SELECT key, payload, checksum FROM observations"):
                data = json.loads(payload)
                if digest([key, data]) != checksum:
                    raise ValueError(f"Damaged observation {key}")
                measured[key] = data

    dev_snap = Snapshot(Path("runs/acquisition/development-v1"))
    dev_snap.verify()
    reusable = _index_reusable_snapshots(reuse_paths)
    meta["parent_development_snapshot_version"] = dev_snap.version

    tasks_meta = {
        t["id"]: t for t in json.loads((E16_DIR / "sample_manifest/tasks.json").read_text(encoding="utf-8"))
    }

    if not snap_out.exists():
        with publish(snap_out, meta) as writer:
            for task in SWEEP_TASKS:
                entries = by_task[task]
                needed_cids = {m for req, _, _ in entries for m in req.members}
                dev_s0 = {
                    (r["tier"], r["candidate_id"]): r
                    for r in dev_snap.rows(task)
                    if r["split"] == "test" and r["structure"] == "S0" and r["candidate_id"] in needed_cids
                }
                tmeta = tasks_meta[task]
                filters = [("nested_slice", "in", ["100", "250"])] if task == "biodex_reaction" else None
                tbl = pq.read_table(
                    E16_DIR / "sample_manifest" / tmeta["parquet_relpath"],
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
                            old = dev_s0[(tier, cid)]
                            data = {
                                "probs": (1.0 - float(old["prob_true"]), float(old["prob_true"])),
                                "tokens": int(old["prompt_tokens"]),
                                "rate": float(old["rate"]),
                                "mass": float(old["label_mass"]),
                                "source": f"dev_v1:{old['rate_source']}",
                            }
                            save(s0_req, tier, s0_req.fingerprint(meta["models"][tier], rendered), rendered, data)

                    for req, exp_tok, reused in entries:
                        rendered = req.input_hash()
                        for tier in ALL_TIERS:
                            key = req.fingerprint(meta["models"][tier], rendered)
                            if reused:
                                old = reusable[task][(tier, req.kind, req.k, req.members)]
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
                                    "source": f"reused:{old['rate_source']}",
                                }
                            else:
                                data = measured[key]
                                if int(data["tokens"]) != exp_tok:
                                    raise ValueError(f"Token mismatch {key}: {data['tokens']} != {exp_tok}")
                            save(req, tier, key, rendered, data)

    frozen = Snapshot(snap_out)
    frozen.verify()
    tot_meas_sec = 0.0
    counts = Counter()
    for task in SWEEP_TASKS:
        for row in frozen.rows(task):
            if row["structure"] == "S0":
                counts["S0_reused"] += 1
            elif row["rate_source"] == "measured":
                counts["group_measured"] += 1
                tot_meas_sec += float(row["rate"]) * int(row["prompt_tokens"]) / 1e6
            else:
                counts["group_reused"] += 1

    summary = {
        "snapshot": str(snap_out),
        "snapshot_version": frozen.version,
        "manifest": str(manifest_path),
        "manifest_sha256": meta["inventory"],
        "counts": dict(counts),
        "measured_total_card_seconds": round(tot_meas_sec, 4),
        "measured_total_card_minutes": round(tot_meas_sec / 60.0, 4),
        "store_accounting": store_accounting,
    }
    if args.summary_out:
        p_out = Path(args.summary_out)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def cmd_evaluate(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    fig_dest = Path(args.fig_dest)
    snap = Snapshot(Path(args.snapshot))
    snap.verify()
    w_df = pd.read_csv(out_dir / "workloads_manifest.csv")
    e16_rates = read_rates(E16_DIR / "cost_ledger.jsonl", "task_segment")

    rows: list[dict[str, Any]] = []
    for task in SWEEP_TASKS:
        op = SWEEP_TASKS[task]["op"]
        op_family = SWEEP_TASKS[task]["op_family"]
        test_meta = load_manifest(E16_DIR, E17_DIR, task, "test")
        y_map = {str(r["candidate_id"]): int(r["label"]) for r in test_meta}
        cluster_map = {str(r["candidate_id"]): str(r["group_id"]) for r in test_meta}

        s0_by_tier: dict[str, dict[str, dict[str, Any]]] = {t: {} for t in ALL_TIERS}
        grp_by_key: dict[tuple[str, str, int], dict[tuple[str, ...], dict[str, Any]]] = {}
        for row in snap.rows(task):
            if row["split"] != "test":
                continue
            tier, st = row["tier"], row["structure"]
            if st == "S0":
                s0_by_tier[tier][row["candidate_id"]] = row
            elif st in ("S1", "S2"):
                grp_by_key.setdefault((tier, st, int(row["requested_k"])), {})[
                    tuple(row["member_item_ids"])
                ] = row

        s0_platt_by_tier = {tier: frozen_s0(E16_DIR, E17_DIR, task, tier)[3:] for tier in ALL_TIERS}
        sub_t = w_df[w_df["task"] == task]

        for (seed, rate, k), g_df in sub_t.groupby(["seed", "target_selectivity", "k"], sort=True):
            for tier in ALL_TIERS:
                for kind in ("S1", "S2"):
                    res = evaluate_group_structure(
                        kind=kind,
                        groups_df=g_df,
                        s0_map=s0_by_tier[tier],
                        grp_obs_map=grp_by_key[(tier, kind, int(k))],
                        y_map=y_map,
                        cluster_map=cluster_map,
                        op=op,
                        tier_rate_steady=float(e16_rates[tier]),
                        s0_platt=s0_platt_by_tier[tier],
                        n_boot=500,
                        boot_seed=int(seed),
                    )
                    rows.append(
                        {
                            "task": task,
                            "op": op,
                            "op_family": op_family,
                            "seed": int(seed),
                            "selectivity": float(rate),
                            "tier": tier,
                            "k": int(k),
                            "structure": kind,
                        }
                        | res
                    )

    df_runs = pd.DataFrame(rows)
    df_runs.to_csv(out_dir / "sweep_per_seed_outcomes.csv", index=False)

    # Aggregate across 3 seeds per (task, selectivity, tier, k, structure)
    agg = (
        df_runs.groupby(["task", "op", "op_family", "selectivity", "tier", "k", "structure"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            tok_ratio=("tok_ratio_vs_member_s0", "mean"),
            cr_mean=("cr_steady", "mean"),
            cr_std=("cr_steady", "std"),
            du_mean=("du", "mean"),
            du_std=("du", "std"),
            ci_lo_mean=("ci_lo", "mean"),
            pass_rate=("passed", "mean"),
            s0_recall=("s0_recall", "mean"),
            recall=("recall", "mean"),
            precision=("precision", "mean"),
            open_group_rate=("open_group_rate", "mean"),
            false_close_group_rate=("false_close_group_rate", "mean"),
            false_close_item_rate=("false_close_item_rate", "mean"),
            s2_single_verify_rate=("s2_single_verify_rate", "mean"),
            s2_witness_hit_rate=("s2_witness_hit_rate", "mean"),
            fallback_item_rate=("fallback_item_rate", "mean"),
        )
    )
    agg.to_csv(out_dir / "sweep_summary.csv", index=False)

    # Identify optimal structure per (task, selectivity, tier, k): require pass_rate >= 2/3 & lowest cr_mean < 1
    opt_rows: list[dict[str, Any]] = []
    for (task, op_family, sel, tier, k), g in agg.groupby(
        ["task", "op_family", "selectivity", "tier", "k"], sort=True
    ):
        s1 = g[g["structure"] == "S1"].iloc[0]
        s2 = g[g["structure"] == "S2"].iloc[0]
        cands = [(1.0, "S0")]
        # Majority-seed pass (>= 2/3 seeds pass frozen criterion) & mean cr < 1 & mean ci_lo >= -0.01
        s1_ok = bool(s1["pass_rate"] >= 0.66 and s1["cr_mean"] < 1.0 - 1e-9 and s1["ci_lo_mean"] >= -0.01)
        s2_ok = bool(s2["pass_rate"] >= 0.66 and s2["cr_mean"] < 1.0 - 1e-9 and s2["ci_lo_mean"] >= -0.01)
        if s1_ok:
            cands.append((float(s1["cr_mean"]), "S1"))
        if s2_ok:
            cands.append((float(s2["cr_mean"]), "S2"))
        best_cr, winner = min(cands)
        opt_rows.append(
            {
                "task": task,
                "op_family": op_family,
                "selectivity": float(sel),
                "tier": tier,
                "k": int(k),
                "s1_cr": float(s1["cr_mean"]),
                "s2_cr": float(s2["cr_mean"]),
                "s1_du": float(s1["du_mean"]),
                "s2_du": float(s2["du_mean"]),
                "s1_recall": float(s1["recall"]),
                "s2_recall": float(s2["recall"]),
                "s0_recall": float(s1["s0_recall"]),
                "s1_ok": s1_ok,
                "s2_ok": s2_ok,
                "winner": winner,
                "best_cr": best_cr,
            }
        )
    df_opt = pd.DataFrame(opt_rows)
    df_opt.to_csv(out_dir / "sweep_optimal_regions.csv", index=False)

    # Render 3 core editorial figures
    fig_dest.mkdir(parents=True, exist_ok=True)
    _plot_sweep_cost_curves(agg, fig_dest / "s23-sweep-cost-curves.png")
    _plot_sweep_utility_recall(agg, fig_dest / "s23-sweep-utility-recall.png")
    _plot_sweep_optimal_heatmap(df_opt, fig_dest / "s23-sweep-optimal-heatmap.png")

    win_counts = df_opt["winner"].value_counts().to_dict()
    manifest_eval = {
        "experiment": "main2_selectivity_sweep_eval",
        "snapshot_version": snap.version,
        "total_seed_runs": len(df_runs),
        "total_grid_cells": len(df_opt),
        "winner_counts": {k: int(win_counts.get(k, 0)) for k in ("S0", "S1", "S2")},
        "digests": {
            str(out_dir / fn): _sha256(out_dir / fn)
            for fn in ("sweep_per_seed_outcomes.csv", "sweep_summary.csv", "sweep_optimal_regions.csv")
        },
    }
    (out_dir / "eval_manifest.json").write_text(json.dumps(manifest_eval, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(manifest_eval, indent=2, ensure_ascii=False))
    return manifest_eval


def _plot_sweep_cost_curves(agg: pd.DataFrame, dest: Path) -> None:
    _configure_matplotlib()
    tasks = ["biodex_reaction", "esci_exact", "movie_negative", "fever_supports"]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=180)
    fig.subplots_adjust(hspace=0.34, wspace=0.22, top=0.88, bottom=0.14)

    styles = [
        ("tdec_4b", 4, "S1", "#0f766e", "-", "o", "S1 4B k=4"),
        ("tdec_4b", 8, "S1", "#14b8a6", "--", "s", "S1 4B k=8"),
        ("tdec_9b", 4, "S1", "#1d4ed8", "-", "^", "S1 9B k=4"),
        ("tdec_4b", 4, "S2", "#b45309", "-", "o", "S2 4B k=4"),
        ("tdec_9b", 4, "S2", "#ea580c", ":", "D", "S2 9B k=4"),
        ("tdec_9b", 8, "S2", "#f59e0b", "--", "v", "S2 9B k=8"),
    ]
    for ax, task in zip(axes.flat, tasks, strict=True):
        sub_t = agg[agg["task"] == task]
        sels = sorted(sub_t["selectivity"].unique())
        xpos = np.arange(len(sels))
        for tier, k_val, st, col, ls, mk, lbl in styles:
            s = sub_t[(sub_t["tier"] == tier) & (sub_t["k"] == k_val) & (sub_t["structure"] == st)].sort_values(
                "selectivity"
            )
            ax.plot(xpos, s["cr_mean"].to_numpy(), color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.7, label=lbl)
            ax.fill_between(
                xpos,
                (s["cr_mean"] - s["cr_std"].fillna(0)).to_numpy(),
                (s["cr_mean"] + s["cr_std"].fillna(0)).to_numpy(),
                color=col,
                alpha=0.10,
            )
        ax.axhline(1.0, color="#475569", linestyle="-.", linewidth=1.2)
        ax.axvspan(-0.4, min(5.4, len(sels) - 0.6), color="#f1f5f9", alpha=0.55, zorder=0)
        ax.set_title(TASK_LABELS[task], fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{r * 100:g}%" for r in sels], fontsize=8.5)
        ax.set_xlabel("受控目标阳性率（阴影区为 0%–15% 重点稀疏带）", fontsize=9)
        ax.set_ylabel("稳态成本比 (相对同档 S0)", fontsize=9.5)
        ax.set_ylim(0, max(1.85, float(sub_t["cr_mean"].max()) + 0.12))
        ax.grid(axis="y", alpha=0.5)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(
        "受控选择率扫描：选择率—稳态成本比曲线（3 随机种子均值 ± 标准差；虚线 1.0 为盈亏线）",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def _plot_sweep_utility_recall(agg: pd.DataFrame, dest: Path) -> None:
    _configure_matplotlib()
    tasks = ["biodex_reaction", "esci_exact", "movie_negative", "fever_supports"]
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=180)
    fig.subplots_adjust(hspace=0.34, wspace=0.28, top=0.88, bottom=0.14)

    for ax, task in zip(axes.flat, tasks, strict=True):
        sub_t = agg[(agg["task"] == task) & (agg["tier"] == "tdec_4b")]
        sels = sorted(sub_t["selectivity"].unique())
        xpos = np.arange(len(sels))
        for k_val, st, col, ls, mk, lbl in [
            (4, "S1", "#0f766e", "-", "o", "S1 ΔU (k=4)"),
            (8, "S1", "#14b8a6", "--", "s", "S1 ΔU (k=8)"),
            (4, "S2", "#b45309", "-", "D", "S2 ΔU (k=4)"),
            (8, "S2", "#f59e0b", "--", "^", "S2 ΔU (k=8)"),
        ]:
            s = sub_t[(sub_t["k"] == k_val) & (sub_t["structure"] == st)].sort_values("selectivity")
            ax.plot(xpos, s["du_mean"].to_numpy(), color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.7, label=lbl)
        ax.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.0)
        ax.axhline(-0.01, color="#dc2626", linestyle="--", linewidth=1.1, label="容限 −0.01")
        ax.set_title(f"{TASK_LABELS[task]} (4B)", fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks(xpos)
        ax.set_xticklabels([f"{r * 100:g}%" for r in sels], fontsize=8.5)
        ax.set_xlabel("受控目标阳性率", fontsize=9)
        ax.set_ylabel("每候选配对均衡效用差 ΔU", fontsize=9.5)
        ax.grid(axis="y", alpha=0.5)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_color("#94a3b8")
        s1_fc = sub_t[(sub_t["k"] == 4) & (sub_t["structure"] == "S1")].sort_values("selectivity")
        s2_fc = sub_t[(sub_t["k"] == 4) & (sub_t["structure"] == "S2")].sort_values("selectivity")
        ax2.plot(
            xpos,
            s1_fc["false_close_item_rate"].fillna(0).to_numpy(),
            color="#991b1b",
            linestyle=":",
            linewidth=1.2,
            alpha=0.75,
            label="S1 错关漏阳率 (k=4)",
        )
        ax2.plot(
            xpos,
            s2_fc["false_close_item_rate"].fillna(0).to_numpy(),
            color="#7c2d12",
            linestyle="-.",
            linewidth=1.1,
            alpha=0.6,
            label="S2 错关漏阳率 (k=4)",
        )
        ax2.set_ylabel("错关组漏阳率 (右轴)", fontsize=8.5, color="#7f1d1d")
        ax2.set_ylim(-0.02, 1.05)

    h1, l1 = axes.flat[0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", ncol=5, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, 0.02))
    fig.suptitle(
        "受控选择率扫描：效用差 ΔU 曲线与错关漏阳边界（4B 代表档；红虚线为 −0.01 过线容限）",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def _plot_sweep_optimal_heatmap(df_opt: pd.DataFrame, dest: Path) -> None:
    _configure_matplotlib()
    tasks = ["biodex_reaction", "esci_exact", "movie_negative", "fever_supports"]
    row_keys = [(t, k) for t in ALL_TIERS for k in (4, 8)]
    row_labels = [f"{TIER_LABELS[t]} k={k}" for t, k in row_keys]
    code_map = {"S0": 0, "S1": 1, "S2": 2}
    cmap = ListedColormap(["#e2e8f0", "#0f766e", "#d97706"])

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.2), dpi=180)
    fig.subplots_adjust(hspace=0.34, wspace=0.22, top=0.87, bottom=0.12)

    for ax, task in zip(axes.flat, tasks, strict=True):
        sub = df_opt[df_opt["task"] == task]
        sels = sorted(sub["selectivity"].unique())
        mat = np.zeros((len(row_keys), len(sels)), dtype=int)
        txt = [["" for _ in sels] for _ in row_keys]
        for r_i, (tier, k_val) in enumerate(row_keys):
            for c_i, sel in enumerate(sels):
                cell = sub[(sub["tier"] == tier) & (sub["k"] == k_val) & (sub["selectivity"] == sel)].iloc[0]
                w = str(cell["winner"])
                mat[r_i, c_i] = code_map[w]
                txt[r_i][c_i] = f"{w}\n{cell['best_cr']:.2f}" if w != "S0" else "S0"

        ax.imshow(mat, cmap=cmap, vmin=0, vmax=2, aspect="auto")
        for r_i in range(len(row_keys)):
            for c_i in range(len(sels)):
                fg = "white" if mat[r_i, c_i] > 0 else "#475569"
                ax.text(c_i, r_i, txt[r_i][c_i], ha="center", va="center", fontsize=6.8, color=fg, fontweight="bold")
        ax.set_title(TASK_LABELS[task], fontsize=11.5, fontweight="bold", pad=8)
        ax.set_xticks(np.arange(len(sels)))
        ax.set_xticklabels([f"{r * 100:g}%" for r in sels], fontsize=8.5)
        ax.set_yticks(np.arange(len(row_keys)))
        ax.set_yticklabels(row_labels, fontsize=8.5)
        ax.set_xlabel("受控目标阳性率", fontsize=9)

    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor="#e2e8f0", edgecolor="#94a3b8", label="S0 最优（无分组优势/未过线）"),
        Patch(facecolor="#0f766e", label="S1 存在性判组最优（格内标成本比）"),
        Patch(facecolor="#d97706", label="S2 计数见证最优（格内标成本比）"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9.8,
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.suptitle(
        "受控选择率扫描：最优结构热力图（跨四档模型 × k∈{4,8} × 阳性率；要求 ≥2/3 种子过线且成本 < S0）",
        fontsize=12.5,
        fontweight="bold",
        y=0.95,
    )
    fig.savefig(dest, dpi=180)
    plt.close(fig)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description="Controlled selectivity sweep experiment.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_bm = sub.add_parser("build-manifest")
    p_bm.add_argument("--out", default=str(DEFAULT_SWEEP_DIR))
    p_bm.add_argument("--reuse-snapshots", nargs="*", default=[str(p) for p in DEFAULT_REUSE_SNAPSHOTS])

    p_col = sub.add_parser("collect")
    p_col.add_argument("--unique-manifest", default=str(DEFAULT_SWEEP_DIR / "unique_groups_manifest.csv"))
    p_col.add_argument("--tiers", nargs="+", required=True)
    p_col.add_argument("--gpu", type=int, required=True)
    p_col.add_argument("--port", type=int, required=True)
    p_col.add_argument("--store", required=True)
    p_col.add_argument("--concurrency", type=int, default=32)
    p_col.add_argument("--batch-size", type=int, default=128)
    p_col.add_argument("--report-out", default="")

    p_frz = sub.add_parser("freeze")
    p_frz.add_argument("--unique-manifest", default=str(DEFAULT_SWEEP_DIR / "unique_groups_manifest.csv"))
    p_frz.add_argument("--stores", nargs="+", required=True)
    p_frz.add_argument("--reuse-snapshots", nargs="*", default=[str(p) for p in DEFAULT_REUSE_SNAPSHOTS])
    p_frz.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT))
    p_frz.add_argument("--summary-out", default="runs/acquisition/selectivity-sweep-v1-summary.json")

    p_ev = sub.add_parser("evaluate")
    p_ev.add_argument("--out", default=str(DEFAULT_SWEEP_DIR))
    p_ev.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT))
    p_ev.add_argument("--fig-dest", default=str(DEFAULT_FIG_DEST))

    args = ap.parse_args()
    if args.cmd == "build-manifest":
        cmd_build_manifest(args)
    elif args.cmd == "collect":
        cmd_collect(args)
    elif args.cmd == "freeze":
        cmd_freeze(args)
    elif args.cmd == "evaluate":
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
