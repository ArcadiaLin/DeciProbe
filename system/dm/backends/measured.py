"""Dedicated-card wall-clock settlement for frozen D2 New256 requests.

Use the E16/E17 renderer and tokenizer to populate EncodedRequest. A deployment
must pin one model per endpoint. Serialize tier batches, parallelize requests
within a batch, and allocate each exclusive wall interval exactly once.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from hashlib import sha256
from math import exp, fsum, isfinite
from time import perf_counter
from urllib.request import ProxyHandler, Request, build_opener

from system.dm.records import Observation

_LOCAL_HTTP = build_opener(ProxyHandler({}))


@dataclass(frozen=True)
class EncodedRequest:
    input_ids: tuple[int, ...]
    label_ids: tuple[int, ...]
    fingerprint: str
    protocol: str = "D2_famB_g5"


def _post(port, body):
    url = f"http://127.0.0.1:{port}/generate"
    req = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with _LOCAL_HTTP.open(req, timeout=600) as r:
        return json.load(r)


class LocalDM:
    """Local SGLang v0.5.22. No automatic retry or assumed deadline guarantee."""

    budget_mode = "measured_predictive"

    def __init__(self, requests, ports, *, concurrency=32, clock=perf_counter, post=_post):
        if not ports or not set(ports) <= {"tdec_0p8b", "tdec_2b", "tdec_4b", "tdec_9b"}:
            raise ValueError("expected local Decision Model tiers")
        if (
            any(not isinstance(p, int) or not 0 < p < 65536 for p in ports.values())
            or concurrency < 1
        ):
            raise ValueError("invalid DM execution settings")
        self.requests = dict(requests)
        self.ports = dict(ports)
        self.concurrency = concurrency
        self.clock = clock
        self.post = post
        self.segments = []
        self.used = set()

    def _score(self, a):
        req = self.requests[a.key]
        body = {
            "input_ids": [list(req.input_ids)],
            "token_ids_logprob": [list(req.label_ids)],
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
        try:
            row = self.post(self.ports[a.tier], body)
            meta = (row[0] if isinstance(row, list) else row)["meta_info"]
            if meta["prompt_tokens"] != a.tokens or meta.get("cached_tokens", 0):
                raise ValueError("protocol mismatch")
            [entries] = meta["output_token_ids_logprobs"]
            logp = {int(t): float(v) for v, t, *_ in entries}
            raw = [logp[t] for t in req.label_ids]
            if any(not isfinite(x) or x > 1e-6 for x in raw):
                raise ValueError("invalid label score")
            peak = max(raw)
            w = [exp(x - peak) for x in raw]
            total = fsum(w)
            return Observation(a.key, tuple(x / total for x in w), label_mass=exp(peak) * total)
        except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
            return Observation(a.key, (), invalid=True, error=type(exc).__name__)

    def execute(self, actions):
        keys = {a.key for a in actions}
        if len(keys) != len(actions) or keys & self.used:
            raise PermissionError("repeated DM dispatch")
        results = {}
        batches = {}
        for a in actions:
            req = self.requests[a.key]
            n = {"S0": 2, "S1": 2, "S2": len(a.members) + 2, "S4": 5}[a.kind]
            if (
                a.tier not in self.ports
                or req.protocol != "D2_famB_g5"
                or not a.fingerprint
                or req.fingerprint != a.fingerprint
                or not a.tokens
                or len(req.input_ids) != a.tokens
                or len(req.label_ids) != n
                or len(set(req.label_ids)) != n
            ):
                raise ValueError("request does not match the frozen action")
            if a.tokens >= 32768:
                results[a.key] = Observation(a.key, (), True, True, 0.0, "prefill overflow")
            else:
                batches.setdefault(a.tier, []).append(a)
        self.used.update(keys)
        for tier, batch in batches.items():
            with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                start = self.clock()
                obs = list(pool.map(self._score, batch))
                elapsed = self.clock() - start
            total_tokens = sum(a.tokens for a in batch)
            self.segments.append((tier, tuple(a.key for a in batch), total_tokens, elapsed))
            for a, o in zip(batch, obs, strict=True):
                results[o.key] = replace(o, card_seconds=elapsed * a.tokens / total_tokens)
        return tuple(results[a.key] for a in actions)

    def provenance(self):
        digest = sha256()
        for key in sorted(self.used):
            digest.update(repr((key, self.requests[key])).encode())
        return (
            ("request_digest", digest.hexdigest()),
            ("dm_ports", repr(sorted(self.ports.items()))),
            ("concurrency", str(self.concurrency)),
            ("clock", "exclusive_wall_per_tier"),
        )


def captured_bundle(bundle, outcome):
    """Archive measured observations while preserving pre-dispatch cost estimates."""
    observed = {o.key: o for w in outcome.traces for o in w.observations}
    return replace(bundle, observations=tuple(observed.values()))


class CapturedPath:
    """Replay an exact measured path, rejecting changed batches or missing calls."""

    def __init__(self, outcome):
        self.budget_mode = outcome.budget_mode
        self._waves = iter(w for w in outcome.traces if w.dispatched)

    def execute(self, actions):
        if not actions:
            return ()
        w = next(self._waves, None)
        if w is None or w.dispatched != actions:
            raise PermissionError("unmeasured path or changed batch")
        return w.observations


class BoundedDM:
    """Adapter for an executor that enforces a per-batch GPU card-second cap.

    ActionSpec.cost is a certified upper bound. The executor must synchronously
    finish or cancel all work within the supplied cap and report actual charges
    including failed calls. A network timeout is not a cancellation mechanism.
    """

    budget_mode = "measured_bounded"

    def __init__(self, execute_bounded, bound_source):
        if not bound_source or not callable(execute_bounded):
            raise ValueError("missing enforceable bound or executor")
        self.execute_bounded = execute_bounded
        self.bound_source = bound_source
        self.breached = False

    def execute(self, actions):
        if self.breached:
            raise RuntimeError("executor previously breached its bound")
        cap = fsum(a.cost for a in actions)
        observations = tuple(self.execute_bounded(actions, cap))
        if any(
            o.card_seconds is None or not isfinite(o.card_seconds) or o.card_seconds < 0
            for o in observations
        ):
            raise ValueError("bounded executor did not report valid measurements")
        # Keep the measurements so the caller can count violations.
        self.breached = fsum(o.card_seconds for o in observations) > cap + 1e-12
        return observations

    def provenance(self):
        return (("bound_source", self.bound_source),)
