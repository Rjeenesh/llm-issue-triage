"""LLM API adapter (DeepSeek, OpenAI-compatible Chat Completions API).

* one non-streaming request per logical run; SDK-internal retries are disabled
* bounded, visible transport retries: timeouts, connection errors, HTTP 429 and 5xx
  (wait 2 s then 4 s, or the server's Retry-After value), then ``infrastructure_failure``
* authentication / quota / unknown-model errors stop the batch (``FatalLLMError``) instead of
  being counted as classification failures
* every attempt is returned for logging: timing, HTTP status, request id, usage, raw response

``MockClient`` is a deterministic keyword classifier with the same interface. It exists only
for automated tests and offline dry runs (``--provider mock``); it is never used for results.
"""
from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from .common import TriageError, api_key, model_config

RETRYABLE = "retryable"
FATAL = "fatal"
NON_RETRYABLE = "non_retryable"


class FatalLLMError(TriageError):
    """Account, quota or configuration problem: pause the batch and fix it."""

    def __init__(self, message: str, attempts: list[dict]):
        super().__init__(message)
        self.attempts = attempts


@dataclass
class LLMCall:
    final_status: str                      # ok | infrastructure_failure | request_error
    attempts: list[dict] = field(default_factory=list)
    content: str | None = None
    finish_reason: str | None = None
    model_returned: str | None = None
    usage: dict = field(default_factory=dict)
    raw_response: dict | None = None
    request_id: str | None = None
    latency_s: float | None = None
    total_wait_s: float = 0.0
    error_type: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def classify_exception(exc: Exception) -> tuple[str, str, int | None]:
    """Return (kind, error_type, http_status) for an SDK exception."""
    import openai
    status = getattr(exc, "status_code", None)
    if isinstance(exc, openai.APITimeoutError):
        return RETRYABLE, "timeout", None
    if isinstance(exc, openai.APIConnectionError):
        return RETRYABLE, "connection_error", None
    if isinstance(exc, openai.RateLimitError):
        return RETRYABLE, "rate_limited", status
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return FATAL, "authentication_error", status
    if isinstance(exc, openai.NotFoundError):
        return FATAL, "model_or_endpoint_not_found", status
    if isinstance(exc, openai.APIStatusError):
        if status == 402:
            return FATAL, "insufficient_balance", status
        if status is not None and status >= 500:
            return RETRYABLE, "server_error", status
        return NON_RETRYABLE, "request_error", status
    return NON_RETRYABLE, "unexpected_error", status


def retry_after_seconds(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    try:
        value = resp.headers.get("retry-after") if resp is not None else None
        return float(value) if value else None
    except (TypeError, ValueError):
        return None


class DeepSeekClient:
    provider = "deepseek"

    def __init__(self, cfg: dict | None = None, sdk_client=None, sleep=time.sleep):
        self.cfg = cfg or model_config()
        self.sleep = sleep
        if sdk_client is None:
            from openai import OpenAI
            sdk_client = OpenAI(api_key=api_key(), base_url=self.cfg["base_url"],
                                timeout=self.cfg["request_timeout_s"], max_retries=0)
        self.sdk = sdk_client

    @property
    def model(self) -> str:
        return self.cfg["model"]

    def request_params(self) -> dict:
        p = {"model": self.cfg["model"], "temperature": self.cfg["temperature"],
             "top_p": self.cfg["top_p"], "max_tokens": self.cfg["max_tokens"], "n": 1, "stream": False}
        if self.cfg.get("response_format") == "json_object":
            p["response_format"] = {"type": "json_object"}
        if self.cfg.get("extra_body"):
            p["extra_body"] = self.cfg["extra_body"]
        return p

    def complete(self, messages: list[dict]) -> LLMCall:
        params = self.request_params()
        attempts: list[dict] = []
        total_wait = 0.0
        max_attempts = 1 + int(self.cfg["max_retries"])
        for n in range(1, max_attempts + 1):
            started = utc_now()
            t0 = time.perf_counter()
            try:
                resp = self.sdk.chat.completions.create(messages=messages, **params)
                latency = time.perf_counter() - t0
                raw = resp.model_dump() if hasattr(resp, "model_dump") else dict(resp)
                choice = raw["choices"][0]
                usage = raw.get("usage") or {}
                request_id = getattr(resp, "_request_id", None) or raw.get("id")
                attempts.append({"attempt": n, "started_utc": started, "latency_s": round(latency, 3),
                                 "status": "ok", "http_status": 200, "request_id": request_id,
                                 "usage": usage, "raw_response": raw})
                return LLMCall(final_status="ok", attempts=attempts,
                               content=choice.get("message", {}).get("content"),
                               finish_reason=choice.get("finish_reason"), model_returned=raw.get("model"),
                               usage=usage, raw_response=raw, request_id=request_id,
                               latency_s=round(latency, 3), total_wait_s=total_wait)
            except Exception as exc:  # classified below; nothing is swallowed silently
                latency = time.perf_counter() - t0
                kind, err, status = classify_exception(exc)
                attempts.append({"attempt": n, "started_utc": started, "latency_s": round(latency, 3),
                                 "status": err, "http_status": status, "error": str(exc)[:500]})
                if kind == FATAL:
                    raise FatalLLMError(f"{err} (HTTP {status}): {str(exc)[:300]}", attempts) from exc
                if kind == NON_RETRYABLE:
                    return LLMCall(final_status="request_error", attempts=attempts, error_type=err,
                                   total_wait_s=total_wait)
                if n < max_attempts:
                    backoff = self.cfg["backoff_s"][min(n - 1, len(self.cfg["backoff_s"]) - 1)]
                    wait = max(backoff, retry_after_seconds(exc) or 0)
                    attempts[-1]["wait_before_next_s"] = wait
                    total_wait += wait
                    self.sleep(wait)
                else:
                    return LLMCall(final_status="infrastructure_failure", attempts=attempts,
                                   error_type=err, total_wait_s=total_wait)
        raise AssertionError("unreachable")


class MockClient:
    """Deterministic offline stand-in. NOT an LLM. Used by tests and --provider mock dry runs."""
    provider = "mock"
    model = "mock-keyword-v1"

    def __init__(self, scripted: list[str | None] | None = None, finish_reason: str = "stop"):
        self.scripted = list(scripted) if scripted else None
        self.finish_reason = finish_reason
        self.calls = 0

    def request_params(self) -> dict:
        return {"model": self.model, "temperature": 0.0, "top_p": 1.0, "max_tokens": 64,
                "response_format": {"type": "json_object"}}

    @staticmethod
    def guess(text: str) -> str:
        t = text.lower()
        if re.search(r"\b(how (do|can|to)|is it possible|why does|what is|any (way|idea)|help)\b|\?\s*\"?\s*[,}]", t):
            return "question"
        if re.search(r"\b(feature|support for|add (a|an|support)|would be (nice|great)|request|allow|option to)\b", t):
            return "feature"
        return "bug"

    def complete(self, messages: list[dict]) -> LLMCall:
        self.calls += 1
        target = messages[-1]["content"]
        if self.scripted is not None:
            content = self.scripted.pop(0) if self.scripted else '{"label": "bug"}'
        else:
            content = '{"label": "%s"}' % self.guess(target)
        prompt_chars = sum(len(m["content"]) for m in messages)
        usage = {"prompt_tokens": prompt_chars // 4, "completion_tokens": 6,
                 "total_tokens": prompt_chars // 4 + 6, "prompt_cache_hit_tokens": 0,
                 "prompt_cache_miss_tokens": prompt_chars // 4}
        raw = {"id": f"mock-{self.calls}", "model": self.model, "object": "chat.completion",
               "choices": [{"index": 0, "finish_reason": self.finish_reason,
                            "message": {"role": "assistant", "content": content}}], "usage": usage}
        attempt = {"attempt": 1, "started_utc": utc_now(), "latency_s": 0.0, "status": "ok",
                   "http_status": 200, "request_id": raw["id"], "usage": usage, "raw_response": raw}
        return LLMCall(final_status="ok", attempts=[attempt], content=content,
                       finish_reason=self.finish_reason, model_returned=self.model, usage=usage,
                       raw_response=raw, request_id=raw["id"], latency_s=0.0)


def make_client(provider: str = "deepseek"):
    if provider == "mock":
        return MockClient()
    if provider == "deepseek":
        return DeepSeekClient()
    raise TriageError(f"unknown provider {provider!r}")
