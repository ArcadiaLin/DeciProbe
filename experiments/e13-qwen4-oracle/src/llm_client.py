"""Async SGLang Qwen4 client with full call auditing, proxy bypass, and /metrics sampling."""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field

import httpx

from .prompts import parse_verdict


@dataclass(frozen=True)
class LLMConfig:
    model: str = "qwen4-35b-a3b"
    reasoning_effort: str = "high"
    temperature: float = 0.0
    max_tokens: int = 2048
    repair_on_truncation: bool = True
    repair_max_tokens: int = 32
    repair_reasoning_tail_chars: int = 600
    timeout_s: float = 300.0
    max_retries: int = 4
    retry_backoff_s: float = 2.0


@dataclass
class CallRecord:
    call_type: str  # "initial" | "repair"
    content: str
    reasoning_content: str
    finish_reason: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    elapsed_s: float
    parsed_verdict: int | None
    error: str | None = None

    def to_dict(self) -> dict:
        d = {
            "call_type": self.call_type,
            "content": self.content,
            "reasoning_content": self.reasoning_content,
            "finish_reason": self.finish_reason,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed_s": self.elapsed_s,
            "parsed_verdict": self.parsed_verdict,
        }
        if self.error is not None:
            d["error"] = self.error
        return d


@dataclass
class JudgeResult:
    verdict: int | None
    initial_verdict: int | None
    repaired: bool
    finish_reason: str
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    elapsed_s: float
    endpoint: str
    calls: list[CallRecord] = field(default_factory=list)
    error: str | None = None


def parse_sglang_metrics(metrics_text: str) -> dict[str, float]:
    """Extract key SGLang Prometheus metrics (MTP accept length/rate, cache hit rate, throughput)."""
    out: dict[str, float] = {}
    targets = (
        "sglang:spec_accept_length",
        "sglang:spec_accept_rate",
        "sglang:cache_hit_rate",
        "sglang:gen_throughput",
        "sglang:token_usage",
    )
    for ln in metrics_text.splitlines():
        if not ln or ln.startswith("#"):
            continue
        for key in targets:
            if ln.startswith(key) and key not in out:
                m = re.search(r"\s([0-9.eE+-]+)$", ln)
                if m:
                    out[key] = float(m.group(1))
    return out


class EndpointWorker:
    """Single SGLang Qwen4 endpoint client with dedicated concurrency semaphore (bypasses proxy)."""

    def __init__(self, url: str, concurrency: int, cfg: LLMConfig) -> None:
        self.url = url.rstrip("/")
        self.concurrency = concurrency
        self.cfg = cfg
        self._sem = asyncio.Semaphore(concurrency)
        limits = httpx.Limits(
            max_connections=concurrency + 16,
            max_keepalive_connections=concurrency + 16,
        )
        # trust_env=False strictly bypasses HTTP_PROXY/HTTPS_PROXY for localhost SGLang calls
        self._client = httpx.AsyncClient(
            base_url=self.url,
            timeout=cfg.timeout_s,
            trust_env=False,
            limits=limits,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def check_health(self) -> bool:
        try:
            r = await self._client.get("/health", timeout=10.0)
            return r.status_code == 200
        except Exception:
            return False

    async def sample_metrics(self) -> dict[str, float]:
        try:
            r = await self._client.get("/metrics", timeout=10.0)
            if r.status_code == 200:
                return parse_sglang_metrics(r.text)
        except Exception:
            pass
        return {}

    async def _post_chat(self, payload: dict) -> dict:
        last_err: Exception | None = None
        for attempt in range(self.cfg.max_retries + 1):
            try:
                resp = await self._client.post("/v1/chat/completions", json=payload)
                resp.raise_for_status()
                return resp.json()
            except Exception as e:
                last_err = e
                if attempt < self.cfg.max_retries:
                    await asyncio.sleep(self.cfg.retry_backoff_s * (2**attempt))
        raise RuntimeError(f"Request failed after {self.cfg.max_retries + 1} attempts: {last_err}") from last_err

    @staticmethod
    def _extract_call_record(call_type: str, data: dict, elapsed_s: float) -> CallRecord:
        choice = data["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or ""
        finish_reason = str(choice.get("finish_reason") or "")
        usage = data.get("usage") or {}
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        ptd = usage.get("prompt_tokens_details") or {}
        cached = int(ptd.get("cached_tokens") or 0)
        return CallRecord(
            call_type=call_type,
            content=content,
            reasoning_content=reasoning,
            finish_reason=finish_reason,
            prompt_tokens=pt,
            cached_tokens=cached,
            completion_tokens=ct,
            elapsed_s=round(elapsed_s, 3),
            parsed_verdict=parse_verdict(content),
        )

    async def judge(
        self,
        system_prompt: str,
        user_prompt: str,
        stop_event: asyncio.Event | None = None,
    ) -> JudgeResult | None:
        if stop_event is not None and stop_event.is_set():
            return None

        async with self._sem:
            if stop_event is not None and stop_event.is_set():
                return None

            t_all = time.perf_counter()
            calls: list[CallRecord] = []

            t0 = time.perf_counter()
            payload = {
                "model": self.cfg.model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": self.cfg.temperature,
                "max_tokens": self.cfg.max_tokens,
                "reasoning_effort": self.cfg.reasoning_effort,
            }
            try:
                data = await self._post_chat(payload)
            except Exception as e:
                dt = time.perf_counter() - t0
                err_msg = str(e)[:300]
                calls.append(
                    CallRecord(
                        call_type="initial",
                        content="",
                        reasoning_content="",
                        finish_reason="error",
                        prompt_tokens=0,
                        cached_tokens=0,
                        completion_tokens=0,
                        elapsed_s=round(dt, 3),
                        parsed_verdict=None,
                        error=err_msg,
                    )
                )
                return JudgeResult(
                    verdict=None,
                    initial_verdict=None,
                    repaired=False,
                    finish_reason="error",
                    prompt_tokens=0,
                    cached_tokens=0,
                    completion_tokens=0,
                    elapsed_s=round(time.perf_counter() - t_all, 3),
                    endpoint=self.url,
                    calls=calls,
                    error=err_msg,
                )

            initial_call = self._extract_call_record("initial", data, time.perf_counter() - t0)
            calls.append(initial_call)

            verdict = initial_call.parsed_verdict
            repaired = False
            final_finish_reason = initial_call.finish_reason
            err_msg: str | None = None

            if verdict is None and self.cfg.repair_on_truncation:
                repaired = True
                tail = (
                    initial_call.reasoning_content[-self.cfg.repair_reasoning_tail_chars :]
                    if initial_call.reasoning_content
                    else (initial_call.content[-self.cfg.repair_reasoning_tail_chars :] if initial_call.content else "")
                )
                repair_user = (
                    f"{user_prompt}\n\n[Partial Reasoning]\n{tail}\n\n"
                    "Now output ONLY the final tag: <answer>TRUE</answer> or <answer>FALSE</answer>."
                )
                repair_payload = {
                    "model": self.cfg.model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": repair_user},
                    ],
                    "temperature": 0.0,
                    "max_tokens": self.cfg.repair_max_tokens,
                    "reasoning_effort": "off",
                }
                t1 = time.perf_counter()
                try:
                    r_data = await self._post_chat(repair_payload)
                    repair_call = self._extract_call_record("repair", r_data, time.perf_counter() - t1)
                    calls.append(repair_call)
                    verdict = repair_call.parsed_verdict
                    final_finish_reason = repair_call.finish_reason
                except Exception as e:
                    dt = time.perf_counter() - t1
                    err_msg = str(e)[:300]
                    final_finish_reason = "repair_error"
                    calls.append(
                        CallRecord(
                            call_type="repair",
                            content="",
                            reasoning_content="",
                            finish_reason="repair_error",
                            prompt_tokens=0,
                            cached_tokens=0,
                            completion_tokens=0,
                            elapsed_s=round(dt, 3),
                            parsed_verdict=None,
                            error=err_msg,
                        )
                    )

            total_pt = sum(c.prompt_tokens for c in calls)
            total_cached = sum(c.cached_tokens for c in calls)
            total_ct = sum(c.completion_tokens for c in calls)

            return JudgeResult(
                verdict=verdict,
                initial_verdict=initial_call.parsed_verdict,
                repaired=repaired,
                finish_reason=final_finish_reason,
                prompt_tokens=total_pt,
                cached_tokens=total_cached,
                completion_tokens=total_ct,
                elapsed_s=round(time.perf_counter() - t_all, 3),
                endpoint=self.url,
                calls=calls,
                error=err_msg,
            )
