#!/usr/bin/env python3
"""Step 3 for E16: Resumable, cache-reusing, cost-ledger-logged T-Decision-1 pointwise inference runner.

Features:
- Strictly follows frozen `protocol.json` / config (`D2_famB_g5` across all 5 tiers under Plan A).
- Reuses verified E14 (external) and E12 (SemCEB scaled12) predictions ONLY when model + protocol match.
- Resumable per-task JSONL output under `<run_dir>/predictions/<tier>/<task_id>.jsonl` with trailing-line repair.
- Supports `--tasks`, `--exclude-tasks`, and `--biodex-max-slice` (`100` | `250` | `1000`) for staged execution.
- Logs every segment and cache-reuse event to `<run_dir>/cost_ledger.jsonl`.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import signal
import sys
import time
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parents[1]
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from scripts.launch_e16 import DEFAULT_LAUNCH_CONFIG, load_effective_config  # noqa: E402
from src.prompts import (  # noqa: E402
    build_sglang_generate_payload,
    build_tdecision_item,
    encode_new256_prompt,
    protocol_hash,
)

_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_STOP_REQUESTED = False


def _handle_sig(signum: int, _frame: Any) -> None:
    global _STOP_REQUESTED
    _STOP_REQUESTED = True
    print(f"\n[STOP] Signal {signum} received; finishing in-flight batch and exiting cleanly...", flush=True)


def http_get_json(url: str, timeout: float = 10.0) -> Any:
    with _NO_PROXY.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, payload: dict[str, Any], timeout: float = 240.0, retries: int = 5) -> Any:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with _NO_PROXY.open(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_err = exc
            time.sleep(min(15.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"POST {url} failed after {retries} retries: {type(last_err).__name__}: {last_err}")


def append_ledger(ledger_path: Path, event: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(event)
    rec.setdefault("timestamp_utc", datetime.now(timezone.utc).isoformat())
    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def repair_and_load_done(path: Path, expected_protocol: str) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    raw = path.read_bytes()
    if not raw:
        return {}
    lines = raw.splitlines(keepends=True)
    valid_bytes: list[bytes] = []
    done: dict[str, dict[str, Any]] = {}
    repaired = False
    for i, b in enumerate(lines):
        s = b.strip()
        if not s:
            continue
        try:
            obj = json.loads(s.decode("utf-8"))
            if obj.get("protocol") != expected_protocol:
                raise ValueError(
                    f"Protocol mismatch in {path}: found {obj.get('protocol')!r} != expected {expected_protocol!r}"
                )
            done[str(obj["source_candidate_key"])] = obj
            valid_bytes.append(b if b.endswith(b"\n") else b + b"\n")
        except Exception as exc:
            if i == len(lines) - 1 and not isinstance(exc, ValueError):
                repaired = True
                break
            raise
    if repaired:
        path.write_bytes(b"".join(valid_bytes))
    return done


def load_e14_reusable(e14_pred_dir: Path, tier: str, task_id: str, expected_protocol: str) -> dict[str, dict[str, Any]]:
    p = e14_pred_dir / tier / f"{task_id}.jsonl"
    if not p.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if obj.get("protocol") == expected_protocol and not obj.get("invalid", False):
                out[str(obj["candidate_id"])] = obj
    return out


def load_e12_reusable(e12_dir: Path, tier: str, qid: str, expected_protocol: str) -> list[dict[str, Any]] | None:
    # Only tdec_2b used D2_famB_g5 in E12 scaled12; tdec_4b used D4, tdec_9b used D1.
    e12_proto_map = {
        "tdec_2b": ("t_decision_1_2b_b0_scaled12.json", "D2_famB_g5"),
        "tdec_4b": ("t_decision_1_4b_b0_scaled12.json", "D4_spec_9seg_qpred"),
        "tdec_9b": ("t_decision_1_9b_b0_scaled12.json", "D1_famA_9seg"),
    }
    if tier not in e12_proto_map:
        return None
    fname, e12_proto = e12_proto_map[tier]
    if e12_proto != expected_protocol:
        return None
    fp = e12_dir / fname
    if not fp.exists():
        return None
    data = json.loads(fp.read_text(encoding="utf-8"))
    return data.get("queries", {}).get(qid)


def filter_biodex_slice(df: pd.DataFrame, max_slice: str) -> pd.DataFrame:
    if max_slice == "1000":
        return df
    if max_slice == "250":
        return df[df["nested_slice"].isin(["100", "250"])].reset_index(drop=True)
    if max_slice == "100":
        return df[df["nested_slice"] == "100"].reset_index(drop=True)
    raise ValueError(f"Unknown biodex max slice: {max_slice!r}")


def run_tier(
    cfg: dict[str, Any],
    tier: str,
    *,
    port: int,
    concurrency: int,
    include_tasks: set[str] | None,
    exclude_tasks: set[str] | None,
    biodex_max_slice: str,
    reuse_only: bool,
) -> None:
    mcfg = cfg["models"][tier]
    protocol = str(mcfg["protocol"])
    if not protocol or protocol == "None":
        raise RuntimeError(f"Tier {tier} does not have a frozen protocol in config!")
    p_hash = protocol_hash(protocol)[:16]
    tp = int(mcfg["tp"])
    model_id = str(mcfg["model_id"])
    model_dir = Path(mcfg["model_dir"])
    base_url = f"http://127.0.0.1:{port}"

    run_dir = REPO_ROOT / cfg["paths"]["run_dir"]
    manifest_dir = run_dir / "sample_manifest"
    pred_dir = run_dir / "predictions" / tier
    pred_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = run_dir / "cost_ledger.jsonl"

    e14_pred_dir = REPO_ROOT / cfg["paths"]["e14_predictions_dir"]
    e12_dir = REPO_ROOT / cfg["paths"]["e12_scaled_tdecision_dir"]

    tasks_list = json.loads((manifest_dir / "tasks.json").read_text(encoding="utf-8"))
    if include_tasks:
        tasks_list = [t for t in tasks_list if t["id"] in include_tasks]
    if exclude_tasks:
        tasks_list = [t for t in tasks_list if t["id"] not in exclude_tasks]

    tok = None
    label_ids_2: list[int] = []
    if not reuse_only:
        info = http_get_json(f"{base_url}/model_info", timeout=10.0)
        print(f"[{tier}] Connected to {base_url} ({info.get('model_path')}) | protocol={protocol} | conc={concurrency}", flush=True)
        prof = json.loads((model_dir / "new256-profile.json").read_text(encoding="utf-8"))
        assert prof["contract_id"] == "oss-new256-ascii-v1" and prof["status"] == "verified"
        label_ids_2 = [int(x) for x in prof["token_ids"][:2]]
        tok = AutoTokenizer.from_pretrained(str(model_dir))

    verified_inv = False

    for tmeta in tasks_list:
        if _STOP_REQUESTED:
            break
        tid = tmeta["id"]
        df = pd.read_parquet(manifest_dir / tmeta["parquet_relpath"])
        if tid == "biodex_reaction":
            df = filter_biodex_slice(df, biodex_max_slice)

        out_path = pred_dir / f"{tid}.jsonl"
        done = repair_and_load_done(out_path, expected_protocol=protocol)

        # 1) Materialize verified reusable predictions (E14 / E12) before making any live calls
        reused_rows: list[dict[str, Any]] = []
        if tmeta["role"] == "primary_external":
            e14_map = load_e14_reusable(e14_pred_dir, tier, tid, protocol)
            if e14_map:
                for r in df.itertuples(index=False):
                    skey = str(r.source_candidate_key)
                    if skey in done:
                        continue
                    rcid = str(r.e14_reuse_candidate_id)
                    if rcid and rcid in e14_map:
                        src = e14_map[rcid]
                        rec = {
                            "tier": tier,
                            "task_id": tid,
                            "candidate_id": str(r.candidate_id),
                            "source_candidate_key": skey,
                            "split": str(r.split),
                            "prob_true": float(src["prob_true"]),
                            "verdict": int(src["verdict"]),
                            "label_mass": float(src["label_mass"]),
                            "invalid": False,
                            "calls": 0,
                            "prompt_tokens": int(src["prompt_tokens"]),
                            "cached_tokens": int(src.get("cached_tokens", 0)),
                            "elapsed_s": 0.0,
                            "protocol": protocol,
                            "protocol_hash": p_hash,
                            "model": model_id,
                            "reused_from": f"e14:{tier}:{tid}",
                        }
                        reused_rows.append(rec)
                        done[skey] = rec
        else:
            e12_arr = load_e12_reusable(e12_dir, tier, tmeta["semceb_qid"], protocol)
            if e12_arr is not None and len(e12_arr) == len(df):
                for r in df.itertuples(index=False):
                    skey = str(r.source_candidate_key)
                    if skey in done:
                        continue
                    idx = int(r.e12_reuse_index)
                    src = e12_arr[idx]
                    p_true = float(src["prob"])
                    rec = {
                        "tier": tier,
                        "task_id": tid,
                        "candidate_id": str(r.candidate_id),
                        "source_candidate_key": skey,
                        "split": str(r.split),
                        "prob_true": p_true,
                        "verdict": 1 if p_true >= 0.5 else 0,
                        "label_mass": float(src.get("mass", 0.0)),
                        "invalid": False,
                        "calls": 0,
                        "prompt_tokens": int(src.get("prompt_tokens", 0)),
                        "cached_tokens": 0,
                        "elapsed_s": 0.0,
                        "protocol": protocol,
                        "protocol_hash": p_hash,
                        "model": model_id,
                        "reused_from": f"e12_scaled12:{tier}:{tmeta['semceb_qid']}",
                    }
                    reused_rows.append(rec)
                    done[skey] = rec

        if reused_rows:
            with out_path.open("a", encoding="utf-8") as f:
                for rec in reused_rows:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            append_ledger(ledger_path, {
                "event_type": "cache_reuse",
                "tier": tier,
                "task_id": tid,
                "protocol": protocol,
                "items_reused": len(reused_rows),
                "reused_from": reused_rows[0]["reused_from"],
                "gpu_card_sec": 0.0,
            })
            print(f"[{tier}] {tid}: materialized {len(reused_rows):,} verified cached rows", flush=True)

        pending = [r for r in df.itertuples(index=False) if str(r.source_candidate_key) not in done]
        if not pending:
            print(f"[{tier}] {tid}: complete ({len(done):,}/{len(df):,})", flush=True)
            continue
        if reuse_only:
            print(f"[{tier}] {tid}: reuse-only mode ({len(done):,}/{len(df):,} done, {len(pending):,} pending)", flush=True)
            continue

        assert tok is not None
        print(f"[{tier}] {tid}: running {len(pending):,} live items ({len(done):,}/{len(df):,} already done) ...", flush=True)

        # Verify single-token invariant once per run
        if not verified_inv:
            inp0 = json.loads(pending[0].inputs_json)
            st0, q0, opt0 = build_tdecision_item(protocol, tmeta, inp0)
            encode_new256_prompt(tok, st0, q0, opt0, profile_token_ids=label_ids_2, verify_single_token=True)
            verified_inv = True

        def _score_row(r: Any) -> dict[str, Any]:
            inp = json.loads(r.inputs_json)
            st, q, opt = build_tdecision_item(protocol, tmeta, inp)
            _, input_ids, lbl_ids = encode_new256_prompt(tok, st, q, opt, profile_token_ids=label_ids_2, verify_single_token=False)
            payload = build_sglang_generate_payload(input_ids, lbl_ids)
            t_req = time.perf_counter()
            rows = http_post_json(f"{base_url}/generate", payload)
            dt = time.perf_counter() - t_req
            row = rows[0] if isinstance(rows, list) else rows
            meta = row["meta_info"]
            [entries] = meta["output_token_ids_logprobs"]
            scores = {int(t): float(val) for val, t, *_ in entries}
            raw = [scores[t] for t in lbl_ids]
            invalid = any((not math.isfinite(p)) or p > 1e-6 for p in raw)
            peak = max(raw)
            w0, w1 = math.exp(raw[0] - peak), math.exp(raw[1] - peak)
            tot = w0 + w1
            p_true = float(w1 / tot)
            return {
                "tier": tier,
                "task_id": tid,
                "candidate_id": str(r.candidate_id),
                "source_candidate_key": str(r.source_candidate_key),
                "split": str(r.split),
                "prob_true": p_true,
                "verdict": 1 if p_true >= 0.5 else 0,
                "label_mass": float(math.exp(peak) * tot),
                "invalid": bool(invalid),
                "calls": 1,
                "prompt_tokens": int(meta["prompt_tokens"]),
                "cached_tokens": int(meta.get("cached_tokens", 0)),
                "elapsed_s": round(dt, 4),
                "protocol": protocol,
                "protocol_hash": p_hash,
                "model": model_id,
                "reused_from": None,
            }

        t0 = time.perf_counter()
        written = 0
        tot_tok = 0
        tot_cached = 0
        inv_cnt = 0
        chunk_size = max(concurrency * 8, 256)

        with out_path.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                for start in range(0, len(pending), chunk_size):
                    if _STOP_REQUESTED:
                        break
                    chunk = pending[start : start + chunk_size]
                    for rec in ex.map(_score_row, chunk):
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        written += 1
                        tot_tok += rec["prompt_tokens"]
                        tot_cached += rec["cached_tokens"]
                        inv_cnt += int(rec["invalid"])
                    fout.flush()
                    if written % (chunk_size * 4) == 0 or start + chunk_size >= len(pending):
                        el = time.perf_counter() - t0
                        print(
                            f"[{tier}] {tid}: {len(done) + written:,}/{len(df):,} "
                            f"({written / max(0.1, el):.1f} item/s, {tot_tok / 1e6:.2f}M tok, el={el:.1f}s)",
                            flush=True,
                        )

        wall_sec = time.perf_counter() - t0
        card_sec = wall_sec * tp
        if written > 0:
            append_ledger(ledger_path, {
                "event_type": "task_segment",
                "segment_id": f"{tier}::{tid}::{uuid.uuid4().hex[:10]}",
                "tier": tier,
                "task_id": tid,
                "model": model_id,
                "protocol": protocol,
                "tp": tp,
                "items_written": written,
                "calls_initial": written,
                "invalid_count": inv_cnt,
                "input_tokens": tot_tok,
                "cached_tokens": tot_cached,
                "wall_sec": round(wall_sec, 3),
                "gpu_card_sec": round(card_sec, 3),
                "card_sec_per_1m_tokens": round(card_sec / max(1e-6, tot_tok / 1e6), 2),
            })


def main() -> None:
    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    ap = argparse.ArgumentParser(description="E16 Step 3 resumable T-Decision-1 inference runner.")
    ap.add_argument("--config", type=Path, default=DEFAULT_LAUNCH_CONFIG)
    ap.add_argument("--tier", required=True, choices=["tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b", "tdec_27b"])
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--concurrency", type=int, default=None)
    ap.add_argument("--tasks", default="", help="Optional comma-separated task IDs to include")
    ap.add_argument("--exclude-tasks", default="", help="Optional comma-separated task IDs to skip")
    ap.add_argument("--biodex-max-slice", default="1000", choices=["100", "250", "1000"])
    ap.add_argument("--reuse-only", action="store_true", help="Only materialize verified E14/E12 cache hits (no GPU calls)")
    args = ap.parse_args()

    cfg = load_effective_config(args.config)
    mcfg = cfg["models"][args.tier]
    port = args.port or int(mcfg["port"])
    conc = args.concurrency or int(mcfg["concurrency"])
    inc = {x.strip() for x in args.tasks.split(",") if x.strip()} or None
    exc = {x.strip() for x in args.exclude_tasks.split(",") if x.strip()} or None

    run_tier(
        cfg,
        args.tier,
        port=port,
        concurrency=conc,
        include_tasks=inc,
        exclude_tasks=exc,
        biodex_max_slice=args.biodex_max_slice,
        reuse_only=args.reuse_only,
    )


if __name__ == "__main__":
    main()
