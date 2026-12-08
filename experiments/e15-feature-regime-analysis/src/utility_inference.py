"""Traced utility-only inference. Failures are never silently repaired by another tier."""
from __future__ import annotations

import concurrent.futures
import importlib.util
from importlib import import_module
import json
import math
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

from .utility_protocol import ROOT, build_messages, canonical, digest, freeze_manifest, parse_answer, probability_prompt, resolve, selected_items


class RequestBudgetExhausted(RuntimeError):
    pass


class Transport:
    """Every actual HTTP attempt is counted and persisted, including failed attempts."""

    def __init__(self, trace_path: Path, settings: dict[str, Any], max_requests: int):
        if max_requests < 1:
            raise ValueError("An explicit positive max_requests is required")
        self.path, self.settings, self.remaining = trace_path, settings, max_requests
        self.lock = threading.Lock()
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def get(self, url: str) -> Any:
        with self.opener.open(url, timeout=self.settings["timeout_s"]) as response:
            return json.loads(response.read())

    def post(self, url: str, payload: dict[str, Any], context: dict[str, Any]) -> tuple[Any, list[str]]:
        attempts, last_error = [], None
        for attempt in range(self.settings["transport_attempts"]):
            with self.lock:
                if self.remaining <= 0:
                    raise RequestBudgetExhausted("HTTP request budget exhausted")
                self.remaining -= 1
                sequence = time.time_ns()
            event = {"trace_id": f"{sequence}-{threading.get_ident()}", "context": context,
                     "attempt": attempt + 1, "url": url, "request": payload}
            attempts.append(event["trace_id"])
            started = time.perf_counter()
            body = None
            try:
                req = urllib.request.Request(url, data=canonical(payload).encode(), headers={"Content-Type": "application/json"})
                with self.opener.open(req, timeout=self.settings["timeout_s"]) as response:
                    body = json.loads(response.read())
                event["response"] = body
            except Exception as exc:
                last_error = exc
                event["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                event["elapsed_s"] = time.perf_counter() - started
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.lock, self.path.open("a") as stream:
                    stream.write(canonical(event) + "\n")
            if body is not None:
                return body, attempts
        raise RuntimeError(f"All recorded HTTP attempts failed: {last_error}")


def load_records(path: Path, protocol_id: str) -> dict[str, Any]:
    if not path.exists():
        return {}
    rows = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)  # Do not silently discard damaged traces.
        if row["protocol_id"] != protocol_id or row["candidate_id"] in rows:
            raise ValueError(f"Mixed protocols or duplicate candidates: {path}")
        rows[row["candidate_id"]] = row
    return rows


def label_distribution(row: dict[str, Any], label_ids: list[int]) -> tuple[float, dict[str, Any]]:
    meta = row["meta_info"]
    entries = meta["output_token_ids_logprobs"][0]
    scores = {int(tid): float(value) for value, tid, *_ in entries}
    logs = [scores[t] for t in label_ids]
    if any(not math.isfinite(x) or x > 1e-6 for x in logs):
        raise ValueError("Invalid label log probabilities")
    peak = max(logs)
    weights = [math.exp(x - peak) for x in logs]
    return weights[1] / sum(weights), {"label_logprobs": logs, "label_mass": math.exp(peak) * sum(weights)}


def score_generation(transport: Transport, model: dict[str, Any], tier: dict[str, Any], settings: dict[str, Any],
                     system: str, user: str, context: dict[str, Any]) -> dict[str, Any]:
    payload = {"model": model["served_name"], "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
               "temperature": settings["temperature"], "max_tokens": settings["max_tokens"],
               "chat_template_kwargs": {"reasoning_effort": tier["effort"]}}
    body, trace_ids = transport.post(model["base_url"].rstrip("/") + "/v1/chat/completions", payload, context)
    choice = body["choices"][0]
    message = choice["message"]
    verdict, failure = parse_answer(message.get("content"), choice.get("finish_reason"))
    return {"verdict": verdict, "prob_true": None, "failure": failure, "invalid": failure is not None,
            "content": message.get("content"), "reasoning_content": message.get("reasoning_content"),
            "finish_reason": choice.get("finish_reason"), "usage": body.get("usage", {}),
            "trace_ids": trace_ids, "request_sha256": digest(payload), "repaired": False}


def score_probability(transport: Transport, model: dict[str, Any], tier: dict[str, Any], settings: dict[str, Any],
                      tok: Any, system: str, user: str, context: dict[str, Any], source: dict[str, Any] | None = None,
                      native_client: Any = None) -> dict[str, Any]:
    if native_client is not None:
        # Semantic rules are shared; native New256 has its own output alphabet.
        rules = system.split("\n[G]", 1)[0]
        input_ids, label_ids = native_client.encode_item(user, rules, {"false": "False", "true": "True"})
    else:
        if tier.get("reasoning_source"):
            # Complete reasoning is usable even if final-answer formatting failed.
            if source is None or source.get("finish_reason") != "stop":
                return {"verdict": -1, "prob_true": None, "invalid": True,
                        "failure": "source_reasoning_incomplete", "trace_ids": [], "repaired": False}
        prompt = probability_prompt(tok, system, user, tier["effort"], (source or {}).get("reasoning_content"))
        input_ids = tok.encode(prompt, add_special_tokens=False)
        label_ids = []
        for label in ("FALSE", "TRUE"):
            ext = tok.encode(prompt + label, add_special_tokens=False)
            if ext[:-1] != input_ids:
                raise ValueError("TRUE/FALSE must each extend the prompt by exactly one token")
            label_ids.append(ext[-1])
    payload = {"input_ids": [input_ids], "token_ids_logprob": [label_ids], "return_logprob": True,
               "logprob_start_len": -1, "stream": False,
               "sampling_params": {"max_new_tokens": 1, "temperature": settings["temperature"]}}
    body, trace_ids = transport.post(model["base_url"].rstrip("/") + "/generate", payload, context)
    row = body[0] if isinstance(body, list) else body
    prob, extra = label_distribution(row, label_ids)
    return {"verdict": int(prob >= 0.5), "prob_true": prob, "invalid": False, "failure": None,
            "trace_ids": trace_ids, "usage": row["meta_info"], "repaired": False,
            "request_sha256": digest(payload), **extra}


def _dm_class():
    # A named package avoids collisions with E15's own `src` package.
    name = "e14_utility_native"
    if name not in sys.modules:
        path = ROOT / "experiments/e14-gold-loss-ladder/src"
        spec = importlib.util.spec_from_file_location(name, path / "__init__.py", submodule_search_locations=[str(path)])
        package = importlib.util.module_from_spec(spec)
        sys.modules[name] = package
        spec.loader.exec_module(package)
    return import_module(name + ".runners").TDecisionSGLangRunner


def run_tier(cfg: dict[str, Any], tier_name: str, max_requests: int) -> dict[str, int]:
    from transformers import AutoTokenizer

    manifest = freeze_manifest(cfg)
    protocol_id = manifest["protocol_id"]
    root = resolve(cfg["paths"]["run_dir"])
    tasks, frames = selected_items(cfg)
    tier, settings = cfg["tiers"][tier_name], cfg["inference"]
    model = cfg["models"][tier["model"]]
    transport = Transport(root / "traces" / f"{tier_name}.jsonl", settings, max_requests)
    info = transport.get(model["base_url"].rstrip("/") + "/model_info")
    actual_path = info.get("model_path", "")
    if not actual_path or Path(actual_path).name.lower() != Path(model["model_dir"]).name.lower():
        raise ValueError(f"Serving model does not match config: {info}")
    tok = native_client = None
    if tier["readout"] == "native_probability":
        native_client = _dm_class()(model["base_url"], resolve(model["model_dir"]))
    else:
        tok = AutoTokenizer.from_pretrained(str(resolve(cfg["paths"]["reference_tokenizer"])), local_files_only=True)
    backend_path = root / "backends" / f"{tier_name}.json"
    backend_path.parent.mkdir(parents=True, exist_ok=True)
    if backend_path.exists() and json.loads(backend_path.read_text()) != info:
        raise ValueError("Serving model_info changed while resuming; use a new run_dir")
    backend_path.write_text(json.dumps(info, indent=2) + "\n")
    completed = pending_total = 0
    for tid, frame in frames.items():
        path = root / "predictions" / tier_name / f"{tid}.jsonl"
        done = load_records(path, protocol_id)
        source_rows = {}
        if tier.get("reasoning_source"):
            source_rows = load_records(root / "predictions" / tier["reasoning_source"] / f"{tid}.jsonl", protocol_id)
            missing = set(frame.candidate_id) - set(source_rows)
            if missing:
                raise ValueError(f"Run {tier['reasoning_source']} first: {len(missing)} missing source records for {tid}")
        jobs = []
        for item in frame.itertuples(index=False):
            system, user = build_messages(tasks[tid], json.loads(item.inputs_json))
            prompt_hash = digest([system, user])
            if item.candidate_id in done:
                if done[item.candidate_id]["prompt_sha256"] != prompt_hash:
                    raise ValueError("Resume prompt mismatch")
                continue
            jobs.append((item, system, user, prompt_hash))
        pending_total += len(jobs)

        def worker(job):
            item, system, user, prompt_hash = job
            context = {"protocol_id": protocol_id, "tier": tier_name, "task_id": tid, "candidate_id": item.candidate_id}
            source = source_rows.get(item.candidate_id)
            if source is not None and source["prompt_sha256"] != prompt_hash:
                raise ValueError("Reasoning source prompt mismatch")
            started = time.perf_counter()
            try:
                if tier["readout"] == "generate":
                    result = score_generation(transport, model, tier, settings, system, user, context)
                else:
                    result = score_probability(transport, model, tier, settings, tok, system, user, context, source, native_client)
            except RequestBudgetExhausted:
                return None
            except Exception as exc:
                result = {"verdict": -1, "prob_true": None, "invalid": True,
                          "failure": f"{type(exc).__name__}: {exc}", "repaired": False}
            return {**context, "prompt_sha256": prompt_hash, "split": item.split,
                    "source_record_sha256": digest(source) if source is not None else None,
                    "effort": tier.get("effort"), "readout": tier["readout"],
                    "elapsed_s": time.perf_counter() - started, **result}

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream, concurrent.futures.ThreadPoolExecutor(max_workers=settings["concurrency"]) as pool:
            for result in pool.map(worker, jobs):
                if result is not None:
                    stream.write(canonical(result) + "\n")
                    stream.flush()
                    completed += 1
        if transport.remaining <= 0:
            break
    return {"new_records": completed, "pending_in_visited_tasks": pending_total - completed,
            "requests_used": max_requests - transport.remaining}
