"""Explicitly paid private pilot. No URL/model/payload overrides. Dry-run by default."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

import requests
from spec import CALL_CAP, ENDPOINT, HERE, MODELS, TOKEN_CAP, WORK

PLAN_SHA = "153bdf650b70f521aedb188a19b39ca2372ad54932c2cd1ddb859a3c65a36f5c"
PROTOCOL_SHA = "7b5bd32b09f23607977cfc636cb2f61917ec1522a1b44b29f27fbfa261484ee9"
# Allow the entire published input limit per in-flight request. Unknown settled
# costs keep this reservation unless the request never reached the endpoint.
RESERVE = 262144
LOG = WORK / "ledger.jsonl"
LOCAL = threading.local()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(good):
    if not good:
        raise ValueError("pilot integrity check failed")


def batch():
    require(sha(WORK / "plan.json") == PLAN_SHA and sha(HERE / "protocol.md") == PROTOCOL_SHA)
    plan = json.loads((WORK / "plan.json").read_bytes())
    for name, ident in plan["sha"].items():
        require(sha((HERE if name.endswith(".py") else WORK) / name) == ident)
    require(
        plan["endpoint"] == ENDPOINT
        and plan["split"] == "cal"
        and tuple(plan["models"]) == MODELS
        and plan["requests"] == 5632
    )
    require(TOKEN_CAP == plan["token_cap"] == 5000000 and CALL_CAP == plan["attempt_cap"] == 5850)
    keys = json.loads((WORK / "index.json").read_bytes())
    raw = json.loads((WORK / "private-payloads.json").read_bytes())
    result = {}
    for r in keys:
        doc = raw[r["fp"]]
        require(r["split"] == "cal" and r["model"] == doc["model"] and r["model"] in MODELS)
        require(
            set(doc) == {"model", "input", "questions"} and list(doc["questions"]) == ["verdict"]
        )
        q = doc["questions"]["verdict"]
        require(set(q) == {"type", "instructions"} and q["type"] == "noul")
        data = json.dumps(
            {"endpoint": ENDPOINT, "payload": doc},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        require(hashlib.sha256(data.encode()).hexdigest() == r["fp"])
        result[r["fp"]] = doc
    require(len(result) == len(raw) == plan["requests"])
    return result


def credentials():
    config = {}
    for line in Path(".env").read_text().splitlines():
        k, sep, v = line.strip().removeprefix("export ").partition("=")
        if sep and k in {"GEMINI_DECISION_ENDPOINT", "GEMINI_PROXY", "GEMINI_API_KEY"}:
            config[k] = v.strip().strip("'\"")
    require(
        config["GEMINI_DECISION_ENDPOINT"]
        == ENDPOINT
        == "https://generativelanguage.googleapis.com/v1beta/decisions"
    )
    proxy = config["GEMINI_PROXY"]
    parsed = urlsplit(proxy)
    require(
        parsed.hostname in ("localhost", "127.0.0.1")
        and parsed.scheme == "http"
        and parsed.port
        and parsed.username is None
        and not parsed.password
        and not parsed.query
        and not parsed.fragment
    )
    key = config["GEMINI_API_KEY"]
    require(bool(key) and key.isascii() and not any(c.isspace() for c in key))
    return key, proxy


def count_tokens(body):
    usage = body.get("usage", {})
    for k in ("total_input_tokens", "totalInputTokens", "total_tokens", "totalTokens"):
        if k in usage and isinstance(usage[k], int) and 0 < usage[k] <= RESERVE:
            return usage[k]
    return None


def call(payload, key, proxy):
    start = time.monotonic()
    row = {"status": None, "error": None, "charge": RESERVE, "tokens": None, "ok": False}
    try:
        if not hasattr(LOCAL, "s"):
            s = requests.Session()
            s.trust_env = False
            s.mount("https://", requests.adapters.HTTPAdapter(max_retries=0))
            LOCAL.s = s
        r = LOCAL.s.post(
            ENDPOINT,
            headers={"X-goog-api-key": key},
            json=payload,
            proxies={"https": proxy},
            verify="/etc/ssl/certs/ca-certificates.crt",
            timeout=(13, 50),
            allow_redirects=False,
        )
        row["status"] = r.status_code
        row["response_sha"] = hashlib.sha256(r.content).hexdigest()
        if r.status_code != 200:
            row["error"] = f"http-{r.status_code}"
            if r.status_code in (400, 401, 403, 404, 429):
                # No answer. Keep a pessimistic prompt reserve for explicit rejections.
                row["charge"] = min(
                    RESERVE, 1024 + len(json.dumps(payload, ensure_ascii=False).encode())
                )
            if r.status_code == 429 and r.headers.get("Retry-After", "").isdigit():
                row["wait"] = min(300, int(r.headers["Retry-After"]))
            return row
        body = r.json()
        require(isinstance(body, dict))
        tokens = count_tokens(body)
        row["tokens"] = tokens
        if tokens:
            row["charge"] = tokens
        row["schema"] = [k for k in body if re.fullmatch("[a-zA-Z_]{1,32}", k)]
        row["usage_schema"] = [
            k for k in body.get("usage", {}) if re.fullmatch("[a-zA-Z_]{1,32}", k)
        ]
        for k in ("model", "modelVersion", "model_version"):
            if (
                k in body
                and isinstance(body[k], str)
                and re.fullmatch(r"(models/)?gemini-decision[-.a-z0-9_]{1,60}", body[k])
            ):
                row[k if k != "model" else "returned_model"] = body[k]
        require(set(body["answers"]) == {"verdict"})
        ans = body["answers"]["verdict"]
        val = float(ans["noul"])
        require(0 <= val <= 1 and math.isfinite(val))
        row["p"] = val
        if isinstance(ans.get("confidence"), (int, float)) and math.isfinite(ans["confidence"]):
            row["confidence"] = ans["confidence"]
        row["ok"] = True
        if not tokens:
            row["error"] = "unknown_usage"
    except (
        requests.RequestException,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        OverflowError,
    ) as exc:
        row["error"] = type(exc).__name__
        # Pre-HTTP failures cannot have submitted an authenticated request.
        if isinstance(exc, (requests.exceptions.ProxyError, requests.exceptions.ConnectTimeout)):
            row["charge"] = min(
                RESERVE, 1024 + len(json.dumps(payload, ensure_ascii=False).encode())
            )
    finally:
        row["seconds"] = round(time.monotonic() - start, 4)
    return row


def state():
    entries = {}
    if LOG.exists():
        for line in LOG.read_text().splitlines():
            e = json.loads(line)
            if e["event"] == "start":
                require(e["i"] == len(entries) and e["charge"] == RESERVE)
                entries[e["i"]] = e
            else:
                old = entries[e["i"]]
                require(old["event"] == "start" and old["fp"] == e["fp"] and e["event"] == "finish")
                entries[e["i"]] = e
    return entries


def report(entries):
    settled = list(entries.values())
    stats = {
        "attempts": len(entries),
        "answers": sum(r.get("ok", False) for r in settled),
        "tokens": sum(r.get("tokens") or 0 for r in settled),
        "reserved_or_spent": sum(r["charge"] for r in settled),
        "errors": dict(
            Counter(r.get("error") or r["event"] for r in settled if not r.get("ok") or r["error"])
        ),
    }
    print(stats, flush=True)
    return stats


def write(f, entry):
    event = {**entry, "utc": datetime.now(UTC).isoformat()}
    f.write(json.dumps(event, allow_nan=False) + "\n")
    f.flush()
    os.fsync(f.fileno())


def collect(mode, width, rate):
    payloads = batch()
    if mode == "status":
        report(state())
        return
    with (WORK / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        entries = state()
        stats = report(entries)
        require(all(e["fp"] in payloads for e in entries.values()))
        require(all(e["event"] == "finish" for e in entries.values()))
        done = {e["fp"] for e in entries.values() if e["ok"]}
        require(len(done) == stats["answers"])
        queue = deque(list(payloads)[:2] if mode == "probe" else list(payloads))
        queue = deque(fp for fp in queue if fp not in done)
        if mode == "all":
            require(set(list(payloads)[:2]) <= done)
        tries = Counter(e["fp"] for e in entries.values())
        queue = deque(fp for fp in queue if tries[fp] < 3)
        if not queue:
            return
        key, proxy = credentials()
        outstanding = {}
        used = stats["reserved_or_spent"]
        halted = False
        next_start = 0.0
        errors = 0
        ident = sha(Path(__file__))
        with LOG.open("a") as log, ThreadPoolExecutor(max_workers=width) as pool:
            while (queue and not halted) or outstanding:
                if not halted and queue and len(outstanding) < width:
                    if len(entries) >= CALL_CAP or used + RESERVE > TOKEN_CAP:
                        if not outstanding:
                            print("client ceiling")
                            break
                    else:
                        delay = next_start - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                        fp = queue.popleft()
                        require(fp not in done)
                        tries[fp] += 1
                        i = len(entries)
                        entry = {
                            "event": "start",
                            "i": i,
                            "fp": fp,
                            "model": payloads[fp]["model"],
                            "charge": RESERVE,
                            "script": ident,
                            "protocol": PROTOCOL_SHA,
                            "plan": PLAN_SHA,
                            "rate": rate,
                            "width": width,
                        }
                        write(log, entry)
                        entries[i] = entry
                        used += RESERVE
                        outstanding[pool.submit(call, payloads[fp], key, proxy)] = i
                        next_start = time.monotonic() + 1 / rate
                        if len(outstanding) < width:
                            continue
                ready, _ = wait(outstanding, return_when=FIRST_COMPLETED)
                for future in ready:
                    i = outstanding.pop(future)
                    old = entries[i]
                    fp = old["fp"]
                    res = future.result()
                    rec = {**res, "event": "finish", "fp": fp, "model": old["model"], "i": i}
                    write(log, rec)
                    entries[i] = rec
                    used += rec["charge"] - RESERVE
                    if mode == "probe":
                        print(
                            {
                                k: v
                                for k, v in rec.items()
                                if k not in ("p", "confidence", "fp", "response_sha")
                            }
                        )
                    if rec["ok"]:
                        done.add(fp)
                        errors = 0
                        if len(done) % 250 == 0:
                            report(entries)
                        if rec["error"]:
                            halted = True
                        continue
                    errors += 1
                    fatal = rec["status"] in (200, 400, 401, 403, 404) or errors >= max(4, width)
                    if mode == "probe" or fatal:
                        halted = True
                    elif tries[fp] < 3:
                        queue.append(fp)
                        if rec["status"] == 429:
                            next_start = max(
                                next_start, time.monotonic() + max(20, rec.get("wait", 0))
                            )
                            rate = max(0.25, rate / 2)
        report(entries)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("status", "probe", "all"), nargs="?", default="status")
    p.add_argument("--width", type=int, default=6, choices=range(1, 9))
    p.add_argument("--rate", type=float, default=3.0)
    args = p.parse_args()
    require(0.1 <= args.rate <= 5)
    collect(args.mode, 1 if args.mode == "probe" else args.width, args.rate)
