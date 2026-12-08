"""Resumable, proxy-bypassed inference runners for T-Decision-1 (2B/4B/9B) and Qwen4 (off/low/high)."""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import math
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from transformers import AutoTokenizer

from .cost_ledger import (
    append_ledger_event,
    extract_spec_accept_length,
    sample_host_ram_used_mib,
    sample_vram_mib,
    scrape_sglang_metrics,
)
from .prompts import (
    build_qwen4_messages,
    build_qwen4_off_prompt,
    build_tdecision_item,
    parse_verdict,
    prompt_sha256,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# Exact T-Decision-1 New256 label alphabet (matches E12 phase_a1_parity.py)
NEW256_LABELS = tuple(
    """
A B C D E F G H I J K L M N O P Q R S T U V W X Y Z AA AB AC AD AE AF AG AH AI AJ AK AL AM AN
AO AP AQ AR AS AT AU AV AW AX AY AZ BA BB BC BD BE BF BG BH BI BJ BK BL BM BN BO BP BR BS BT
BU BV BW BX BY CA CB CC CD CE CF CG CH CI CK CL CM CN CO CP CR CS CT CU CV CW CX CY DA DB DC
DD DE DF DG DH DI DJ DK DL DM DN DO DP DR DS DT DU DV DW DX DY EA EB EC ED EE EF EG EH EI EK
EL EM EN EO EP EQ ER ES ET EU EV EW EX EZ FA FB FC FD FE FF FG FH FI FK FL FM FN FO FP FR FS
FT FU FW FX FY GA GB GC GD GE GF GG GH GI GL GM GN GO GP GR GS GT GU GV GW GX GY HA HB HC HD
HE HF HG HH HI HK HL HM HN HO HP HQ HR HS HT HU HV HW HX HY HZ IA IB IC ID IE IF IG IH II IJ
IK IL IM IN IO IP IQ IR IS IT IU IV IW IX IZ JA JB JC JD JE JI JJ JK JM JO JP JR JS JT JU
""".split()
)


def _json_canon(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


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


def http_get_json(url: str, timeout: float = 15.0) -> Any:
    with _NO_PROXY.open(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def repair_and_load_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    """Truncate any corrupted trailing bytes and return {candidate_id: record}."""
    if not path.exists():
        return {}
    raw_bytes = path.read_bytes()
    if not raw_bytes:
        return {}
    lines = raw_bytes.splitlines(keepends=True)
    valid_bytes: list[bytes] = []
    done: dict[str, dict[str, Any]] = {}
    repaired = False
    for i, b in enumerate(lines):
        s = b.strip()
        if not s:
            continue
        try:
            obj = json.loads(s.decode("utf-8"))
            cid = str(obj["candidate_id"])
            done[cid] = obj
            valid_bytes.append(b if b.endswith(b"\n") else b + b"\n")
        except Exception:
            if i == len(lines) - 1:
                repaired = True
                break
            raise ValueError(f"Corrupted non-trailing JSONL line {i + 1} in {path}")
    if repaired:
        path.write_bytes(b"".join(valid_bytes))
    return done


def load_tasks_and_items(dataset_dir: Path, task_ids: list[str] | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, pd.DataFrame]]:
    tasks_list = json.loads((dataset_dir / "tasks.json").read_text(encoding="utf-8"))
    tasks = {t["id"]: t for t in tasks_list}
    selected = task_ids or list(tasks.keys())
    dfs = {tid: pd.read_parquet(dataset_dir / "items" / f"{tid}.parquet") for tid in selected}
    return {tid: tasks[tid] for tid in selected}, dfs


# ---------------------------------------------------------------------------
# T-Decision-1 Runner (2B / 4B / 9B)
# ---------------------------------------------------------------------------

class TDecisionSGLangRunner:
    """Validated SGLang v0.5.22 triton client for T-Decision-1 (exact New256 contract)."""

    def __init__(self, base_url: str, model_dir: Path):
        self.base_url = base_url.rstrip("/")
        self.model_dir = Path(model_dir)
        self.info = http_get_json(f"{self.base_url}/model_info")
        profile = json.loads((self.model_dir / "new256-profile.json").read_text(encoding="utf-8"))
        assert profile.get("contract_id") == "oss-new256-ascii-v1"
        assert profile.get("status") == "verified"
        self.token_ids = [int(x) for x in profile["token_ids"]]
        assert len(self.token_ids) == len(NEW256_LABELS)
        self.tok = AutoTokenizer.from_pretrained(str(self.model_dir))
        self._label_ids_2 = self.token_ids[:2]

    def encode_item(self, state: str, question: str, options: dict[str, str]) -> tuple[list[int], list[int]]:
        state_str = _json_canon(state)
        codes = NEW256_LABELS[: len(options)]
        choices = [str(v) if v not in (None, "") else str(k) for k, v in options.items()]
        content = (
            "Decide using the state below. Return only the label of the best option.\n"
            f"State:\n{state_str}\nQuestion:\n{question}\nOptions:\n"
            + "\n".join(f"{code}: {choice}" for code, choice in zip(codes, choices))
        )
        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_ids = self.tok.encode(prompt, add_special_tokens=False)
        # Verify invariant once on first item or fast-path for standard 2-choice
        return input_ids, self.token_ids[: len(codes)]

    def verify_new256_invariant(self, state: str, question: str, options: dict[str, str]) -> None:
        state_str = _json_canon(state)
        codes = NEW256_LABELS[: len(options)]
        choices = [str(v) if v not in (None, "") else str(k) for k, v in options.items()]
        content = (
            "Decide using the state below. Return only the label of the best option.\n"
            f"State:\n{state_str}\nQuestion:\n{question}\nOptions:\n"
            + "\n".join(f"{code}: {choice}" for code, choice in zip(codes, choices))
        )
        prompt = self.tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        input_ids = self.tok.encode(prompt, add_special_tokens=False)
        exts = self.tok([prompt + c for c in codes], add_special_tokens=False)["input_ids"]
        if any(not x or x[:-1] != input_ids for x in exts):
            raise ValueError("New256 single-token invariant violated")
        if [int(x[-1]) for x in exts] != self.token_ids[: len(codes)]:
            raise ValueError("New256 token IDs differ from profile")

    def score_one(self, input_ids: list[int], label_ids: list[int], options: dict[str, str]) -> dict[str, Any]:
        payload = {
            "input_ids": [input_ids],
            "token_ids_logprob": [label_ids],
            "return_logprob": True,
            "logprob_start_len": -1,
            "stream": False,
            "sampling_params": {
                "max_new_tokens": 1,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "min_p": 0.0,
            },
        }
        t0 = time.perf_counter()
        rows = http_post_json(f"{self.base_url}/generate", payload)
        dt = time.perf_counter() - t0
        row = rows[0] if isinstance(rows, list) else rows
        meta = row["meta_info"]
        [entries] = meta["output_token_ids_logprobs"]
        scores = {int(tid): float(val) for val, tid, *_ in entries}
        raw = [scores[t] for t in label_ids]
        invalid = any((not math.isfinite(p)) or p > 1e-6 for p in raw)
        peak = max(raw)
        weights = [math.exp(p - peak) for p in raw]
        total = math.fsum(weights)
        probs = [w / total for w in weights]
        dist = dict(zip(options.keys(), probs))
        prob_true = float(dist["true"])
        return {
            "prob_true": prob_true,
            "verdict": 1 if prob_true >= 0.5 else 0,
            "label_mass": float(math.exp(peak) * total),
            "invalid": bool(invalid),
            "prompt_tokens": int(meta["prompt_tokens"]),
            "cached_tokens": int(meta.get("cached_tokens", 0)),
            "completion_tokens": 0,
            "elapsed_s": dt,
        }


def run_tdecision_tier(
    cfg: dict[str, Any],
    tier_name: str,
    task_ids: list[str] | None = None,
) -> None:
    tcfg = cfg["tiers"][tier_name]
    dataset_dir = REPO_ROOT / cfg["paths"]["dataset_dir"]
    pred_dir = REPO_ROOT / cfg["paths"]["predictions_dir"] / tier_name
    pred_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = REPO_ROOT / cfg["paths"]["cost_ledger"]

    base_url = f"http://127.0.0.1:{tcfg['port']}"
    runner = TDecisionSGLangRunner(base_url, Path(tcfg["model_dir"]))
    tasks, dfs = load_tasks_and_items(dataset_dir, task_ids)

    variant = str(tcfg["protocol"])
    concurrency = int(tcfg.get("concurrency", 32))
    tp = int(tcfg["tp"])
    gpu_ids = [int(g) for g in tcfg["gpu_ids"]]
    verified_inv = False

    for tid, df in dfs.items():
        task_meta = tasks[tid]
        out_path = pred_dir / f"{tid}.jsonl"
        done = repair_and_load_jsonl(out_path)
        pending = [r for r in df.itertuples(index=False) if r.candidate_id not in done]
        if not pending:
            print(f"[{tier_name}] {tid}: already complete ({len(done)}/{len(df)})", flush=True)
            continue

        # Pre-encode pending items on CPU before starting timed GPU execution
        t_cpu0 = time.process_time()
        encoded: list[tuple[Any, list[int], list[int], dict[str, str]]] = []
        for r in pending:
            inputs = json.loads(r.inputs_json)
            st, q, opts = build_tdecision_item(variant, task_meta, inputs)
            if not verified_inv:
                runner.verify_new256_invariant(st, q, opts)
                verified_inv = True
            ids, lbl_ids = runner.encode_item(st, q, opts)
            encoded.append((r, ids, lbl_ids, opts))

        print(f"[{tier_name}] {tid}: running {len(encoded)} pending items (c={concurrency})...", flush=True)
        t_wall0 = time.perf_counter()
        t_cpu_run0 = time.process_time()

        def _worker(job: tuple[Any, list[int], list[int], dict[str, str]]) -> dict[str, Any]:
            r, ids, lbl_ids, opts = job
            res = runner.score_one(ids, lbl_ids, opts)
            return {
                "tier": tier_name,
                "task_id": tid,
                "candidate_id": r.candidate_id,
                "split": r.split,
                "prob_true": res["prob_true"],
                "verdict": res["verdict"],
                "label_mass": res["label_mass"],
                "invalid": res["invalid"],
                "repaired": False,
                "calls": 1,
                "prompt_tokens": res["prompt_tokens"],
                "cached_tokens": res["cached_tokens"],
                "completion_tokens": 0,
                "elapsed_s": res["elapsed_s"],
                "protocol": variant,
                "model": tcfg["model_name"],
            }

        written = 0
        tot_in = 0
        tot_cache = 0
        invalid_n = 0
        with out_path.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                for rec in ex.map(_worker, encoded):
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
                    tot_in += rec["prompt_tokens"]
                    tot_cache += rec["cached_tokens"]
                    if rec["invalid"]:
                        invalid_n += 1
                    if written % 1000 == 0:
                        fout.flush()
                        dt_now = time.perf_counter() - t_wall0
                        print(
                            f"  [{tier_name}] {tid}: {written}/{len(encoded)} "
                            f"({written / dt_now:.1f} item/s)",
                            flush=True,
                        )
            fout.flush()

        wall_sec = time.perf_counter() - t_wall0
        cpu_sec = (time.process_time() - t_cpu0)
        vram = sample_vram_mib(gpu_ids)
        ram = sample_host_ram_used_mib()
        append_ledger_event(
            ledger_path,
            {
                "event_type": "task_segment",
                "segment_id": f"{tier_name}::{tid}::{uuid.uuid4().hex[:10]}",
                "tier": tier_name,
                "task_id": tid,
                "model": tcfg["model_name"],
                "protocol": variant,
                "tp": tp,
                "items_written": written,
                "calls_initial": written,
                "calls_repair": 0,
                "invalid_count": invalid_n,
                "input_tokens": tot_in,
                "cached_tokens": tot_cache,
                "cache_hit_rate": (tot_cache / tot_in) if tot_in > 0 else 0.0,
                "output_tokens": 0,
                "wall_sec": wall_sec,
                "gpu_card_sec": wall_sec * tp,
                "cpu_sec": cpu_sec,
                "vram_mib": vram,
                "host_ram_mib": ram,
                "spec_accept_length": None,
                "reused_from_e13": False,
            },
        )
        print(
            f"[{tier_name}] {tid} DONE: n={written}, wall={wall_sec:.1f}s "
            f"({written / wall_sec:.1f} item/s), gpu_ms/op={wall_sec * tp * 1000 / written:.2f}, invalid={invalid_n}",
            flush=True,
        )


# ---------------------------------------------------------------------------
# Qwen4 Runners (off 1-tok logprob / low / high + verified E13 reuse)
# ---------------------------------------------------------------------------

def run_qwen4_off(
    cfg: dict[str, Any],
    task_ids: list[str] | None = None,
    answer_prefix: str = "<answer>",
) -> None:
    tier_name = "qwen4_off"
    tcfg = cfg["tiers"][tier_name]
    dataset_dir = REPO_ROOT / cfg["paths"]["dataset_dir"]
    pred_dir = REPO_ROOT / cfg["paths"]["predictions_dir"] / tier_name
    pred_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = REPO_ROOT / cfg["paths"]["cost_ledger"]

    base_url = f"http://127.0.0.1:{tcfg['port']}"
    tok = AutoTokenizer.from_pretrained(tcfg["model_dir"], subfolder="tokenizer-compat")
    t_ids = tok.encode("TRUE", add_special_tokens=False)
    f_ids = tok.encode("FALSE", add_special_tokens=False)
    assert len(t_ids) == 1 and len(f_ids) == 1, f"Unexpected TRUE/FALSE token ids: {t_ids}, {f_ids}"
    id_t, id_f = int(t_ids[0]), int(f_ids[0])
    label_ids = [id_f, id_t]

    tasks, dfs = load_tasks_and_items(dataset_dir, task_ids)
    concurrency = int(tcfg.get("concurrency", 48))
    tp = int(tcfg["tp"])
    gpu_ids = [int(g) for g in tcfg["gpu_ids"]]

    for tid, df in dfs.items():
        task_meta = tasks[tid]
        out_path = pred_dir / f"{tid}.jsonl"
        done = repair_and_load_jsonl(out_path)
        pending = [r for r in df.itertuples(index=False) if r.candidate_id not in done]
        if not pending:
            print(f"[{tier_name}] {tid}: already complete ({len(done)}/{len(df)})", flush=True)
            continue

        t_cpu0 = time.process_time()
        jobs: list[tuple[Any, list[int]]] = []
        for r in pending:
            inputs = json.loads(r.inputs_json)
            sys_p, usr_p = build_qwen4_messages(task_meta, inputs)
            _, input_ids = build_qwen4_off_prompt(tok, sys_p, usr_p, answer_prefix=answer_prefix)
            jobs.append((r, input_ids))

        print(f"[{tier_name}] {tid}: running {len(jobs)} pending items (c={concurrency})...", flush=True)
        t_wall0 = time.perf_counter()

        def _worker(job: tuple[Any, list[int]]) -> dict[str, Any]:
            r, input_ids = job
            payload = {
                "input_ids": input_ids,
                "token_ids_logprob": label_ids,
                "return_logprob": True,
                "logprob_start_len": -1,
                "stream": False,
                "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            }
            ts = time.perf_counter()
            row = http_post_json(f"{base_url}/generate", payload)
            dt = time.perf_counter() - ts
            meta = row["meta_info"]
            entries = (meta.get("output_token_ids_logprobs") or [[]])[0]
            lp_map = {int(t): float(lp) for lp, t, *_ in entries}
            lt = lp_map.get(id_t)
            lf = lp_map.get(id_f)
            invalid = (lt is None) or (lf is None) or (not math.isfinite(lt)) or (not math.isfinite(lf))
            if invalid:
                prob_true = 0.5
                mass = 0.0
            else:
                m = max(lt, lf)
                et = math.exp(lt - m)
                ef = math.exp(lf - m)
                prob_true = et / (et + ef)
                mass = math.exp(lt) + math.exp(lf)
            return {
                "tier": tier_name,
                "task_id": tid,
                "candidate_id": r.candidate_id,
                "split": r.split,
                "prob_true": float(prob_true),
                "verdict": 1 if prob_true >= 0.5 else 0,
                "label_mass": float(mass),
                "invalid": bool(invalid),
                "repaired": False,
                "calls": 1,
                "prompt_tokens": int(meta["prompt_tokens"]),
                "cached_tokens": int(meta.get("cached_tokens", 0)),
                "completion_tokens": 1,
                "elapsed_s": dt,
                "protocol": tcfg["protocol"],
                "model": tcfg["model_name"],
            }

        written = 0
        tot_in = 0
        tot_cache = 0
        tot_out = 0
        mass_sum = 0.0
        invalid_n = 0
        with out_path.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                for rec in ex.map(_worker, jobs):
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
                    tot_in += rec["prompt_tokens"]
                    tot_cache += rec["cached_tokens"]
                    tot_out += rec["completion_tokens"]
                    mass_sum += rec["label_mass"]
                    if rec["invalid"]:
                        invalid_n += 1
                    if written % 1000 == 0:
                        fout.flush()
                        dt_now = time.perf_counter() - t_wall0
                        print(
                            f"  [{tier_name}] {tid}: {written}/{len(jobs)} "
                            f"({written / dt_now:.1f} item/s, mean_mass={mass_sum / written:.3f})",
                            flush=True,
                        )
            fout.flush()

        wall_sec = time.perf_counter() - t_wall0
        cpu_sec = time.process_time() - t_cpu0
        metrics_after = scrape_sglang_metrics(base_url)
        append_ledger_event(
            ledger_path,
            {
                "event_type": "task_segment",
                "segment_id": f"{tier_name}::{tid}::{uuid.uuid4().hex[:10]}",
                "tier": tier_name,
                "task_id": tid,
                "model": tcfg["model_name"],
                "protocol": tcfg["protocol"],
                "tp": tp,
                "items_written": written,
                "calls_initial": written,
                "calls_repair": 0,
                "invalid_count": invalid_n,
                "input_tokens": tot_in,
                "cached_tokens": tot_cache,
                "cache_hit_rate": (tot_cache / tot_in) if tot_in > 0 else 0.0,
                "output_tokens": tot_out,
                "wall_sec": wall_sec,
                "gpu_card_sec": wall_sec * tp,
                "cpu_sec": cpu_sec,
                "vram_mib": sample_vram_mib(gpu_ids),
                "host_ram_mib": sample_host_ram_used_mib(),
                "spec_accept_length": extract_spec_accept_length(metrics_after),
                "mean_label_mass": (mass_sum / written) if written else 0.0,
                "reused_from_e13": False,
            },
        )
        print(
            f"[{tier_name}] {tid} DONE: n={written}, wall={wall_sec:.1f}s ({written / wall_sec:.1f} item/s), "
            f"hit={tot_cache / max(tot_in, 1) * 100:.1f}%, mean_mass={mass_sum / max(written, 1):.3f}, invalid={invalid_n}",
            flush=True,
        )


def _try_reuse_e13_high(
    cfg: dict[str, Any],
    task_meta: dict[str, Any],
    df: pd.DataFrame,
    out_path: Path,
    ledger_path: Path,
) -> bool:
    """Cryptographically verify 100% prompt SHA-256 identity with E13 before reusing Qwen4-high."""
    e13_qid = task_meta.get("e13_reuse_query_id")
    if not e13_qid:
        return False
    e13_raw_path = REPO_ROOT / cfg["paths"]["e13_raw_dir"] / f"{e13_qid}.jsonl"
    e13_ledger_path = REPO_ROOT / cfg["paths"]["e13_cost_ledger"]
    if not e13_raw_path.exists() or not e13_ledger_path.exists():
        return False

    # Load E13's exact prompt builder + E11 ValidationDataset to verify byte-for-byte prompt match
    import importlib.util, sys
    e13_prompts_p = REPO_ROOT / "experiments/e13-qwen4-oracle/src/prompts.py"
    e11_dir = REPO_ROOT / "experiments/e11-dataset-construction"
    if str(e11_dir) not in sys.path:
        sys.path.insert(0, str(e11_dir))
    from validation_dataset import ValidationDataset  # type: ignore

    spec = importlib.util.spec_from_file_location("e13_prompts_ro", e13_prompts_p)
    assert spec and spec.loader
    e13_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e13_mod)

    vds = ValidationDataset()
    e11_qmeta = vds.queries[e13_qid]
    e11_items = {it["candidate_id"]: it for it in vds.iter_inputs(e13_qid)}

    # Verify prompt SHA-256 on ALL candidates (not just a sample!)
    for r in df.itertuples(index=False):
        cid = r.e11_candidate_id
        if cid not in e11_items:
            print(f"[reuse-check] {task_meta['id']}: missing {cid} in E11", flush=True)
            return False
        s14, u14 = build_qwen4_messages(task_meta, json.loads(r.inputs_json))
        s13, u13 = e13_mod.build_e11_prompt(e11_qmeta, e11_items[cid])
        if prompt_sha256(s14, u14) != prompt_sha256(s13, u13):
            print(f"[reuse-check] {task_meta['id']}: prompt SHA mismatch at {cid}", flush=True)
            return False

    # Verify E13 raw predictions cover 100% of df with valid 0/1 verdicts
    e13_recs: dict[str, dict[str, Any]] = {}
    for line in e13_raw_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        v = obj.get("verdict")
        if v not in (0, 1, True, False):
            return False
        e13_recs[str(obj["candidate_id"])] = obj

    if not all(r.e11_candidate_id in e13_recs for r in df.itertuples(index=False)):
        return False

    # Find exact E13 cost ledger segments for this query_id
    e13_segs = [
        json.loads(line)
        for line in e13_ledger_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and json.loads(line).get("query_id") == e13_qid
    ]
    if not e13_segs:
        return False

    # Write imported predictions atomically
    tmp_path = out_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as fout:
        for r in df.itertuples(index=False):
            src = e13_recs[r.e11_candidate_id]
            v_int = 1 if (src["verdict"] is True or src["verdict"] == 1) else 0
            rec = {
                "tier": "qwen4_high",
                "task_id": task_meta["id"],
                "candidate_id": r.candidate_id,
                "split": r.split,
                "prob_true": None,
                "verdict": v_int,
                "label_mass": None,
                "invalid": False,
                "repaired": bool(src.get("repaired", False)),
                "calls": len(src["calls"]) if isinstance(src.get("calls"), list) else int(src.get("calls", 1)),
                "prompt_tokens": int(src.get("prompt_tokens", 0)),
                "cached_tokens": int(src.get("cached_tokens", 0)),
                "completion_tokens": int(src.get("completion_tokens", 0)),
                "elapsed_s": float(src.get("elapsed_s", 0.0)),
                "protocol": cfg["tiers"]["qwen4_high"]["protocol"],
                "model": cfg["tiers"]["qwen4_high"]["model_name"],
                "reused_from_e13": True,
                "e13_run_fingerprint": src.get("run_fingerprint"),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    tmp_path.replace(out_path)

    # Record verified cost segment from E13
    tot_items = sum(int(s.get("items_completed", s.get("items_written", 0))) for s in e13_segs)
    tot_in = sum(int(s.get("input_tokens", 0)) for s in e13_segs)
    tot_cache = sum(int(s.get("cached_tokens", 0)) for s in e13_segs)
    tot_out = sum(int(s.get("output_tokens", 0)) for s in e13_segs)
    tot_wall = sum(float(s.get("wall_sec", 0.0)) for s in e13_segs)
    tot_gpu_cs = sum(float(s.get("gpu_card_sec", 0.0)) for s in e13_segs)
    tot_cpu = sum(float(s.get("cpu_sec", 0.0)) for s in e13_segs)
    tot_c_init = sum(int(s.get("calls_initial", 0)) for s in e13_segs)
    tot_c_rep = sum(int(s.get("calls_repair", 0)) for s in e13_segs)

    def _to_vram(v: Any) -> float | None:
        if isinstance(v, dict):
            vals = [float(x) for x in v.values() if isinstance(x, (int, float))]
            return sum(vals) if vals else None
        return float(v) if v is not None else None

    def _to_ram(v: Any) -> float | None:
        if isinstance(v, dict):
            return float(v["used_mib"]) if "used_mib" in v else None
        return float(v) if v is not None else None

    vrams = [x for x in (_to_vram(s.get("vram_mib")) for s in e13_segs) if x is not None]
    rams = [x for x in (_to_ram(s.get("host_ram_mib")) for s in e13_segs) if x is not None]
    specs = [float(s["spec_accept_length"]) for s in e13_segs if s.get("spec_accept_length") is not None]

    append_ledger_event(
        ledger_path,
        {
            "event_type": "task_segment",
            "segment_id": f"qwen4_high::{task_meta['id']}::e13_reuse",
            "tier": "qwen4_high",
            "task_id": task_meta["id"],
            "model": cfg["tiers"]["qwen4_high"]["model_name"],
            "protocol": cfg["tiers"]["qwen4_high"]["protocol"],
            "tp": int(cfg["tiers"]["qwen4_high"]["tp"]),
            "items_written": tot_items,
            "calls_initial": tot_c_init,
            "calls_repair": tot_c_rep,
            "invalid_count": 0,
            "input_tokens": tot_in,
            "cached_tokens": tot_cache,
            "cache_hit_rate": (tot_cache / tot_in) if tot_in > 0 else 0.0,
            "output_tokens": tot_out,
            "wall_sec": tot_wall,
            "gpu_card_sec": tot_gpu_cs,
            "cpu_sec": tot_cpu,
            "vram_mib": max(vrams) if vrams else None,
            "host_ram_mib": max(rams) if rams else None,
            "spec_accept_length": (sum(specs) / len(specs)) if specs else None,
            "reused_from_e13": True,
            "source_e13_query_id": e13_qid,
        },
    )
    print(
        f"[qwen4_high] {task_meta['id']}: REUSED from E13 ({tot_items} items, 100% prompt SHA-256 verified!)",
        flush=True,
    )
    return True


def run_qwen4_thinking(
    cfg: dict[str, Any],
    tier_name: str,
    task_ids: list[str] | None = None,
    allow_e13_reuse: bool = True,
) -> None:
    tcfg = cfg["tiers"][tier_name]
    effort = str(tcfg["reasoning_effort"])
    dataset_dir = REPO_ROOT / cfg["paths"]["dataset_dir"]
    pred_dir = REPO_ROOT / cfg["paths"]["predictions_dir"] / tier_name
    pred_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = REPO_ROOT / cfg["paths"]["cost_ledger"]

    base_url = f"http://127.0.0.1:{tcfg['port']}"
    chat_url = f"{base_url}/v1/chat/completions"
    model_name = str(tcfg["model_name"])
    temperature = float(tcfg.get("temperature", 0.0))
    max_tokens = int(tcfg.get("max_tokens", 2048))
    repair_on_trunc = bool(tcfg.get("repair_on_truncation", True))
    concurrency = int(tcfg.get("concurrency", 48))
    tp = int(tcfg["tp"])
    gpu_ids = [int(g) for g in tcfg["gpu_ids"]]

    tasks, dfs = load_tasks_and_items(dataset_dir, task_ids)
    tok = AutoTokenizer.from_pretrained(tcfg["model_dir"], subfolder="tokenizer-compat")
    id_t = int(tok.encode("TRUE", add_special_tokens=False)[0])
    id_f = int(tok.encode("FALSE", add_special_tokens=False)[0])

    for tid, df in dfs.items():
        task_meta = tasks[tid]
        out_path = pred_dir / f"{tid}.jsonl"
        done = repair_and_load_jsonl(out_path)

        if not done and tier_name == "qwen4_high" and allow_e13_reuse:
            if _try_reuse_e13_high(cfg, task_meta, df, out_path, ledger_path):
                continue

        pending = [r for r in df.itertuples(index=False) if r.candidate_id not in done]
        if not pending:
            print(f"[{tier_name}] {tid}: already complete ({len(done)}/{len(df)})", flush=True)
            continue

        print(f"[{tier_name}] {tid}: running {len(pending)} pending items (effort={effort}, c={concurrency})...", flush=True)
        t_wall0 = time.perf_counter()
        t_cpu0 = time.process_time()

        def _worker(r: Any) -> dict[str, Any]:
            inputs = json.loads(r.inputs_json)
            sys_p, usr_p = build_qwen4_messages(task_meta, inputs)
            payload = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": usr_p},
                ],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"reasoning_effort": effort},
            }
            ts = time.perf_counter()
            body = http_post_json(chat_url, payload)
            dt = time.perf_counter() - ts
            ch = body["choices"][0]
            msg = ch.get("message") or {}
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            usage = body.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens", 0))
            c_tok = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
            o_tok = int(usage.get("completion_tokens", 0))

            verdict = parse_verdict(content)
            repaired = False
            calls = 1
            if verdict is None and repair_on_trunc:
                # Truncation / missing-tag repair matching E02/E13
                repair_usr = (
                    f"{usr_p}\n\n[Partial Reasoning]\n{(reasoning or content)[-1500:]}\n\n"
                    "Now conclude immediately with ONLY <answer>TRUE</answer> or <answer>FALSE</answer>."
                )
                r_payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": repair_usr},
                    ],
                    "temperature": 0.0,
                    "max_tokens": 32,
                    "chat_template_kwargs": {"reasoning_effort": "off"},
                }
                ts2 = time.perf_counter()
                r_body = http_post_json(chat_url, r_payload)
                dt += time.perf_counter() - ts2
                r_content = ((r_body["choices"][0].get("message") or {}).get("content")) or ""
                r_usage = r_body.get("usage") or {}
                p_tok += int(r_usage.get("prompt_tokens", 0))
                c_tok += int((r_usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0)
                o_tok += int(r_usage.get("completion_tokens", 0))
                verdict = parse_verdict(r_content)
                repaired = True
                calls = 2
                if verdict is None:
                    # Final deterministic fallback: native <answer> 1-tok logprob readout
                    _, f_ids = build_qwen4_off_prompt(tok, sys_p, repair_usr, answer_prefix="<answer>")
                    ts3 = time.perf_counter()
                    f_row = http_post_json(
                        f"{base_url}/generate",
                        {
                            "input_ids": f_ids,
                            "token_ids_logprob": [id_f, id_t],
                            "return_logprob": True,
                            "logprob_start_len": -1,
                            "stream": False,
                            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                        },
                    )
                    dt += time.perf_counter() - ts3
                    f_meta = f_row["meta_info"]
                    f_lp = {int(t): float(lp) for lp, t, *_ in (f_meta.get("output_token_ids_logprobs") or [[]])[0]}
                    if id_t in f_lp and id_f in f_lp:
                        verdict = 1 if f_lp[id_t] >= f_lp[id_f] else 0
                    p_tok += int(f_meta.get("prompt_tokens", 0))
                    c_tok += int(f_meta.get("cached_tokens", 0))
                    o_tok += 1
                    calls = 3

            invalid = verdict is None
            return {
                "tier": tier_name,
                "task_id": tid,
                "candidate_id": r.candidate_id,
                "split": r.split,
                "prob_true": None,
                "verdict": int(verdict) if verdict is not None else -1,
                "label_mass": None,
                "invalid": bool(invalid),
                "repaired": bool(repaired),
                "calls": calls,
                "prompt_tokens": p_tok,
                "cached_tokens": c_tok,
                "completion_tokens": o_tok,
                "elapsed_s": dt,
                "protocol": tcfg["protocol"],
                "model": model_name,
                "reused_from_e13": False,
            }

        written = 0
        calls_rep = 0
        tot_in = 0
        tot_cache = 0
        tot_out = 0
        invalid_n = 0
        with out_path.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
                for rec in ex.map(_worker, pending):
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    written += 1
                    if rec["repaired"]:
                        calls_rep += 1
                    tot_in += rec["prompt_tokens"]
                    tot_cache += rec["cached_tokens"]
                    tot_out += rec["completion_tokens"]
                    if rec["invalid"]:
                        invalid_n += 1
                    if written % 500 == 0:
                        fout.flush()
                        dt_now = time.perf_counter() - t_wall0
                        print(
                            f"  [{tier_name}] {tid}: {written}/{len(pending)} "
                            f"({written / dt_now:.2f} item/s, avg_out={tot_out / written:.1f}, rep={calls_rep})",
                            flush=True,
                        )
            fout.flush()

        wall_sec = time.perf_counter() - t_wall0
        cpu_sec = time.process_time() - t_cpu0
        metrics_after = scrape_sglang_metrics(base_url)
        append_ledger_event(
            ledger_path,
            {
                "event_type": "task_segment",
                "segment_id": f"{tier_name}::{tid}::{uuid.uuid4().hex[:10]}",
                "tier": tier_name,
                "task_id": tid,
                "model": model_name,
                "protocol": tcfg["protocol"],
                "tp": tp,
                "items_written": written,
                "calls_initial": written,
                "calls_repair": calls_rep,
                "invalid_count": invalid_n,
                "input_tokens": tot_in,
                "cached_tokens": tot_cache,
                "cache_hit_rate": (tot_cache / tot_in) if tot_in > 0 else 0.0,
                "output_tokens": tot_out,
                "wall_sec": wall_sec,
                "gpu_card_sec": wall_sec * tp,
                "cpu_sec": cpu_sec,
                "vram_mib": sample_vram_mib(gpu_ids),
                "host_ram_mib": sample_host_ram_used_mib(),
                "spec_accept_length": extract_spec_accept_length(metrics_after),
                "reused_from_e13": False,
            },
        )
        print(
            f"[{tier_name}] {tid} DONE: n={written}, wall={wall_sec:.1f}s ({written / wall_sec:.2f} item/s), "
            f"hit={tot_cache / max(tot_in, 1) * 100:.1f}%, avg_out={tot_out / max(written, 1):.1f}, rep={calls_rep}, invalid={invalid_n}",
            flush=True,
        )
