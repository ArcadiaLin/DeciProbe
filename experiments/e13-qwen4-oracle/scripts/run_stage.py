#!/usr/bin/env python3
"""Resumable, stop-safe, RadixCache-friendly async labeling runner for E13 (Stage 1 E11 & Stage 2 SemCEB)."""
from __future__ import annotations

import argparse
import asyncio
import json
import signal
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

EXP_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP_DIR))

from src.cost_ledger import (  # noqa: E402
    append_ledger_event,
    record_cold_start_event,
    sample_gpu_vram_mib,
    sample_host_ram_mib,
    utc_now,
)
from src.llm_client import EndpointWorker, JudgeResult, LLMConfig  # noqa: E402
from src.prompts import PROMPT_VERSION  # noqa: E402
from src.provenance import (  # noqa: E402
    freeze_or_verify_stage_manifest,
    read_jsonl_records,
    repair_jsonl_append_boundary,
    sha256_file,
    verify_e11_manifest,
    verify_semceb_e02_manifest,
)
from src.workloads import (  # noqa: E402
    QueryJob,
    TaskItem,
    list_e11_jobs,
    list_semceb_jobs,
    load_semceb_tables,
    materialize_e11_tasks,
    materialize_semceb_tasks,
)


def load_done_keys(
    jsonl_path: Path,
    *,
    expected_query_id: Any,
    expected_slice: str,
    expected_fingerprint: str,
    expected_model: str,
    expected_prompt_version: str,
) -> set[tuple[str, str]]:
    """Load completed (left_doc_id, right_doc_id) keys and reject provenance mismatches."""
    done: set[tuple[str, str]] = set()
    if not jsonl_path.exists():
        return done
    records, _ = read_jsonl_records(jsonl_path)
    for rec in records:
        if str(rec.get("query_id")) != str(expected_query_id):
            raise RuntimeError(
                f"Mismatched query_id in {jsonl_path}: {rec.get('query_id')} != {expected_query_id}"
            )
        if rec.get("slice") != expected_slice:
            raise RuntimeError(
                f"Mismatched slice in {jsonl_path}: {rec.get('slice')} != {expected_slice}"
            )
        if rec.get("run_fingerprint") != expected_fingerprint:
            raise RuntimeError(
                f"Mismatched run_fingerprint in {jsonl_path}: {rec.get('run_fingerprint')} != {expected_fingerprint}"
            )
        if rec.get("model") != expected_model:
            raise RuntimeError(
                f"Mismatched model in {jsonl_path}: {rec.get('model')} != {expected_model}"
            )
        if rec.get("prompt_version") != expected_prompt_version:
            raise RuntimeError(
                f"Mismatched prompt_version in {jsonl_path}: {rec.get('prompt_version')} != {expected_prompt_version}"
            )
        if rec.get("verdict") in (0, 1):
            done.add((str(rec.get("left_doc_id", "")), str(rec.get("right_doc_id", ""))))
    return done


def format_record(
    job: QueryJob,
    item: TaskItem,
    res: JudgeResult,
    *,
    model: str,
    reasoning_effort: str,
    prompt_version: str,
    run_fingerprint: str,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "stage": job.stage,
        "query_id": job.raw_query_id,
        "query_key": job.query_id,
        "slice": job.slice_name,
        "op": job.op,
        "candidate_id": item.candidate_id,
        "left_doc_id": item.left_doc_id,
        "right_doc_id": item.right_doc_id,
        "verdict": res.verdict,
        "initial_verdict": res.initial_verdict,
        "repaired": res.repaired,
        "finish_reason": res.finish_reason,
        "prompt_tokens": res.prompt_tokens,
        "cached_tokens": res.cached_tokens,
        "completion_tokens": res.completion_tokens,
        "elapsed_s": res.elapsed_s,
        "endpoint": res.endpoint,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "prompt_version": prompt_version,
        "run_fingerprint": run_fingerprint,
        "calls": [c.to_dict() for c in res.calls],
    }
    if res.error is not None:
        rec["error"] = res.error
    return rec


async def run_one_job(
    job: QueryJob,
    tasks_all: list[TaskItem],
    raw_dir: Path,
    worker: EndpointWorker,
    cfg: dict[str, Any],
    run_fingerprint: str,
    ledger_path: Path,
    stop_event: asyncio.Event,
) -> dict[str, Any]:
    raw_path = raw_dir / job.raw_filename
    evidence_path = raw_dir / "corrupted_lines.jsonl"
    repair_jsonl_append_boundary(raw_path, evidence_path)

    llm_cfg = cfg["llm"]
    hw_cfg = cfg["hardware"]
    model = str(llm_cfg["model"])
    reasoning_effort = str(llm_cfg["reasoning_effort"])
    prompt_version = str(cfg.get("prompt_version", PROMPT_VERSION))

    done = load_done_keys(
        raw_path,
        expected_query_id=job.raw_query_id,
        expected_slice=job.slice_name,
        expected_fingerprint=run_fingerprint,
        expected_model=model,
        expected_prompt_version=prompt_version,
    )
    pending = [t for t in tasks_all if (t.left_doc_id, t.right_doc_id) not in done]
    if not pending:
        print(f"[SKIP] {job.query_id} ({job.slice_name}): already complete ({len(done):,}/{len(tasks_all):,})", flush=True)
        return {"query_id": job.query_id, "skipped": True, "done": len(done), "total": len(tasks_all)}

    # Decide whether to prime 1st item of each long left-anchor group (e.g., BioDEX ~18k-char articles)
    use_anchor_prime = (
        job.op == "join"
        and len(pending) >= int(llm_cfg.get("anchor_prime_min_group_size", 4))
        and len(pending[0].user_prompt) >= 4000
    )

    seg_id = f"{job.stage}:{job.query_id}:{uuid.uuid4().hex[:12]}"
    t0 = time.perf_counter()
    cpu0 = time.process_time()

    seg_completed = 0
    seg_failed = 0
    calls_initial = 0
    calls_repair = 0
    in_tok = 0
    cached_tok = 0
    out_tok = 0
    out_tok_initial = 0
    out_tok_repair = 0

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    fh = raw_path.open("a", encoding="utf-8")
    last_log_t = t0

    def record_result(item: TaskItem, res: JudgeResult) -> None:
        nonlocal seg_completed, seg_failed, calls_initial, calls_repair
        nonlocal in_tok, cached_tok, out_tok, out_tok_initial, out_tok_repair, last_log_t

        rec = format_record(
            job,
            item,
            res,
            model=model,
            reasoning_effort=reasoning_effort,
            prompt_version=prompt_version,
            run_fingerprint=run_fingerprint,
        )
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        if res.verdict in (0, 1):
            seg_completed += 1
        else:
            seg_failed += 1
        for c in res.calls:
            if c.call_type == "initial":
                calls_initial += 1
                out_tok_initial += c.completion_tokens
            else:
                calls_repair += 1
                out_tok_repair += c.completion_tokens
        in_tok += res.prompt_tokens
        cached_tok += res.cached_tokens
        out_tok += res.completion_tokens

        now = time.perf_counter()
        if (seg_completed + seg_failed) % 200 == 0 or (now - last_log_t) >= 30.0:
            fh.flush()
            el = max(0.001, now - t0)
            rate = (seg_completed + seg_failed) / el
            hit = cached_tok / max(1, in_tok) * 100.0
            print(
                f"  [{job.query_id}] {len(done) + seg_completed:,}/{len(tasks_all):,} "
                f"(+{seg_completed} ok, {seg_failed} err, {calls_repair} rep) | "
                f"{rate:.2f} item/s | cache={hit:.1f}%",
                flush=True,
            )
            last_log_t = now

    try:
        if use_anchor_prime:
            # Group pending items by contiguous left_doc_id and prime item 0 of each long anchor
            groups: list[list[TaskItem]] = []
            cur_l = None
            for t in pending:
                if t.left_doc_id != cur_l:
                    groups.append([t])
                    cur_l = t.left_doc_id
                else:
                    groups[-1].append(t)

            for grp in groups:
                if stop_event.is_set():
                    break
                # Prime first item so the long left document enters RadixCache once
                first_item = grp[0]
                r0 = await worker.judge(first_item.system_prompt, first_item.user_prompt, stop_event)
                if r0 is not None:
                    record_result(first_item, r0)
                if stop_event.is_set() or len(grp) == 1:
                    continue

                async def _run_item(it: TaskItem) -> tuple[TaskItem, JudgeResult | None]:
                    return it, await worker.judge(it.system_prompt, it.user_prompt, stop_event)

                coros = [asyncio.create_task(_run_item(it)) for it in grp[1:]]
                for fut in asyncio.as_completed(coros):
                    it, r = await fut
                    if r is not None:
                        record_result(it, r)
        else:
            # Bounded in-flight window preserves left-anchor ordering while keeping all workers saturated
            max_in_flight = worker.concurrency * 2
            it_iter = iter(pending)
            in_flight: set[asyncio.Task] = set()

            async def _run_item(it: TaskItem) -> tuple[TaskItem, JudgeResult | None]:
                return it, await worker.judge(it.system_prompt, it.user_prompt, stop_event)

            def _refill() -> None:
                while len(in_flight) < max_in_flight and not stop_event.is_set():
                    try:
                        nxt = next(it_iter)
                    except StopIteration:
                        break
                    in_flight.add(asyncio.create_task(_run_item(nxt)))

            _refill()
            while in_flight:
                done_futs, in_flight = await asyncio.wait(
                    in_flight, return_when=asyncio.FIRST_COMPLETED
                )
                for fut in done_futs:
                    it, r = fut.result()
                    if r is not None:
                        record_result(it, r)
                _refill()
    finally:
        fh.flush()
        fh.close()

    wall_s = time.perf_counter() - t0
    cpu_s = time.process_time() - cpu0
    tp = int(hw_cfg["tp"])
    gpu_ids = [int(x) for x in hw_cfg["gpu_ids"]]
    metrics = await worker.sample_metrics()

    if (seg_completed + seg_failed) > 0:
        seg_event = {
            "event_type": "labeling_segment",
            "segment_id": seg_id,
            "recorded_at_utc": utc_now(),
            "stage": job.stage,
            "slice": job.slice_name,
            "query_id": job.query_id,
            "op": job.op,
            "tp": tp,
            "gpu_ids": gpu_ids,
            "items_completed": seg_completed,
            "items_failed": seg_failed,
            "calls_total": calls_initial + calls_repair,
            "calls_initial": calls_initial,
            "calls_repair": calls_repair,
            "input_tokens": in_tok,
            "cached_tokens": cached_tok,
            "output_tokens": out_tok,
            "output_tokens_initial": out_tok_initial,
            "output_tokens_repair": out_tok_repair,
            "wall_sec": round(wall_s, 3),
            "gpu_card_sec": round(wall_s * tp, 3),
            "cpu_sec": round(cpu_s, 3),
            "spec_accept_length": metrics.get("sglang:spec_accept_length"),
            "spec_accept_rate": metrics.get("sglang:spec_accept_rate"),
            "sglang_cache_hit_rate": metrics.get("sglang:cache_hit_rate"),
            "vram_mib": sample_gpu_vram_mib(gpu_ids),
            "host_ram_mib": sample_host_ram_mib(),
            "run_fingerprint": run_fingerprint,
            "anchor_primed": use_anchor_prime,
        }
        append_ledger_event(ledger_path, seg_event)

    rate = (seg_completed + seg_failed) / max(0.001, wall_s)
    hit = cached_tok / max(1, in_tok) * 100.0
    print(
        f"[DONE] {job.query_id} ({job.slice_name}): "
        f"{len(done) + seg_completed:,}/{len(tasks_all):,} ok, {seg_failed} err, {calls_repair} rep | "
        f"wall={wall_s:.1f}s ({rate:.2f}/s) | cache={hit:.1f}% | sal={metrics.get('sglang:spec_accept_length')}",
        flush=True,
    )
    return {
        "query_id": job.query_id,
        "done": len(done) + seg_completed,
        "failed": seg_failed,
        "total": len(tasks_all),
        "wall_s": wall_s,
    }


async def run_stage_async(args: argparse.Namespace) -> int:
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    paths = cfg["paths"]
    llm_raw = cfg["llm"]
    hw_cfg = cfg["hardware"]

    ledger_path = (EXP_DIR / paths["cost_ledger_jsonl"]).resolve()
    if args.record_cold_start_wall is not None:
        record_cold_start_event(
            ledger_path,
            stage=args.stage,
            tp=int(hw_cfg["tp"]),
            gpu_ids=[int(x) for x in hw_cfg["gpu_ids"]],
            wall_sec=float(args.record_cold_start_wall),
            load_weight_sec=args.cold_load_weight_s,
            kv_cache_alloc_sec=args.cold_kv_alloc_s,
            cuda_graph_sec=args.cold_cuda_graph_s,
            engine_e2e_sec=args.cold_engine_e2e_s,
            notes=args.cold_start_notes or "",
        )
        print(f"[COLD_START] Logged cold start wall={args.record_cold_start_wall:.2f}s -> {ledger_path}", flush=True)
        if args.cold_start_only:
            return 0

    ep = llm_raw["endpoints"][0]
    llm_cfg = LLMConfig(
        model=str(llm_raw["model"]),
        reasoning_effort=str(llm_raw["reasoning_effort"]),
        temperature=float(llm_raw["temperature"]),
        max_tokens=int(llm_raw["max_tokens"]),
        repair_on_truncation=bool(llm_raw["repair_on_truncation"]),
        repair_max_tokens=int(llm_raw["repair_max_tokens"]),
        repair_reasoning_tail_chars=int(llm_raw["repair_reasoning_tail_chars"]),
        timeout_s=float(llm_raw["timeout_s"]),
        max_retries=int(llm_raw["max_retries"]),
        retry_backoff_s=float(llm_raw["retry_backoff_s"]),
    )
    worker = EndpointWorker(str(ep["url"]), int(args.concurrency or ep["concurrency"]), llm_cfg)

    if not await worker.check_health():
        await worker.aclose()
        raise RuntimeError(f"SGLang endpoint unhealthy: {ep['url']}")

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)

    try:
        if args.stage == "stage1_e11":
            e11_exp_dir = (EXP_DIR / paths["e11_experiment_dir"]).resolve()
            e11_val_root = (EXP_DIR / paths["e11_validation_root"]).resolve()
            raw_dir = (EXP_DIR / paths["e11_raw_dir"]).resolve()
            e11_manifest = verify_e11_manifest(e11_val_root)
            input_checksums = {
                "e11_manifest_sha256": sha256_file(e11_val_root / "manifest.json"),
                "e11_queries_sha256": sha256_file(e11_val_root / "queries.json"),
                "e11_build_fingerprint": str(e11_manifest.get("build_fingerprint", "")),
            }
            fp, _ = freeze_or_verify_stage_manifest(raw_dir, "stage1_e11", cfg, input_checksums)
            jobs = list_e11_jobs(e11_exp_dir, e11_val_root)
            tables = None
        elif args.stage == "stage2_semceb":
            e02_dir = (EXP_DIR / paths["e02_dir"]).resolve()
            raw_dir = (EXP_DIR / paths["semceb_raw_dir"]).resolve()
            e02_manifest = verify_semceb_e02_manifest(e02_dir)
            input_checksums = {
                "e02_queries_sha256": e02_manifest["queries_file"]["sha256"],
                **{f"slice_{k}": v["sha256"] for k, v in sorted(e02_manifest["slices"].items())},
            }
            fp, _ = freeze_or_verify_stage_manifest(raw_dir, "stage2_semceb", cfg, input_checksums)
            jobs = list_semceb_jobs(e02_dir)
            tables = load_semceb_tables(e02_dir)
            e11_exp_dir = e11_val_root = None
        else:
            raise ValueError(f"Unknown stage: {args.stage}")

        if args.queries:
            wanted = {q.strip() for q in args.queries.split(",") if q.strip()}
            jobs = [j for j in jobs if j.query_id in wanted]
        if args.slices:
            wanted_s = {s.strip() for s in args.slices.split(",") if s.strip()}
            jobs = [j for j in jobs if j.slice_name in wanted_s]

        print(
            f"=== E13 {args.stage} | jobs={len(jobs)} | total_items={sum(j.expected_count for j in jobs):,} "
            f"| fp={fp[:16]} | conc={worker.concurrency} ===",
            flush=True,
        )

        # Up to 2 automatic retry passes for any transient item failures
        for pass_idx in range(1, 3):
            any_failed = False
            for job in jobs:
                if stop_event.is_set():
                    print("[STOP] Signal received, exiting cleanly.", flush=True)
                    return 0
                if args.stage == "stage1_e11":
                    tasks_all = materialize_e11_tasks(job, e11_exp_dir, e11_val_root)
                else:
                    tasks_all = materialize_semceb_tasks(job, tables)
                res = await run_one_job(
                    job, tasks_all, raw_dir, worker, cfg, fp, ledger_path, stop_event
                )
                if res.get("failed", 0) > 0:
                    any_failed = True
            if not any_failed or stop_event.is_set():
                break
            print(f"[RETRY PASS {pass_idx + 1}] Retrying failed items...", flush=True)
        return 0
    finally:
        await worker.aclose()


def main() -> None:
    ap = argparse.ArgumentParser(description="Run E13 Qwen4-35B-A3B oracle labeling stage.")
    ap.add_argument("--config", type=Path, default=EXP_DIR / "config/default.yaml")
    ap.add_argument("--stage", required=True, choices=["stage1_e11", "stage2_semceb"])
    ap.add_argument("--queries", default="", help="Optional comma-separated query_ids")
    ap.add_argument("--slices", default="", help="Optional comma-separated slice names")
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--record-cold-start-wall", type=float, default=None)
    ap.add_argument("--cold-load-weight-s", type=float, default=None)
    ap.add_argument("--cold-kv-alloc-s", type=float, default=None)
    ap.add_argument("--cold-cuda-graph-s", type=float, default=None)
    ap.add_argument("--cold-engine-e2e-s", type=float, default=None)
    ap.add_argument("--cold-start-notes", default="")
    ap.add_argument("--cold-start-only", action="store_true")
    args = ap.parse_args()
    raise SystemExit(asyncio.run(run_stage_async(args)))


if __name__ == "__main__":
    main()
