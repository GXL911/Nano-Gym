"""Zero-dependency OpenAI-compatible Chat Completions ModelAdapter.

Connects Nano-Gym to any OpenAI, vLLM, SGLang, or Ollama HTTP endpoint using
only Python's standard library (urllib.request + asyncio.to_thread), with
physical in-flight concurrency limiting and caller timeout coupling.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import json
import os
import threading
import time
from typing import Any, Callable, Iterator
import urllib.error
import urllib.request

from nano_gym.contracts import ModelDecision, ToolCall


Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]

# Propagates EpisodeRunner / AgentHarness model_timeout_s down to transport sockets
# without altering the ModelSession.generate(history, tools) protocol signature.
ACTIVE_MODEL_TIMEOUT_S: ContextVar[float | None] = ContextVar("nano_gym_active_model_timeout_s", default=None)


@dataclass(frozen=True)
class ModelCallMetadata:
    """Inference metadata captured per model call (for RL export and auditing)."""
    model_call_id: str
    model: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    logprobs: Any = None


@dataclass(frozen=True)
class InFlightMetrics:
    """Physical transport concurrency counters across a limiter's lifetime."""
    max_inflight_requests: int
    active_inflight: int
    peak_inflight: int
    total_started: int
    abandoned_on_cancel: int


class InFlightTransportLimiter:
    """Enforces a hard cap on *physical* in-flight transport threads.

    Unlike an asyncio.Semaphore around ``asyncio.to_thread(...)``, a permit here
    is ONLY released inside the worker thread's ``finally:`` block after the
    blocking transport actually returns or raises. If the awaiting coroutine
    times out or is cancelled, the physical slot remains occupied until the
    underlying thread finishes, preventing runaway background HTTP fan-out.
    """

    def __init__(self, max_inflight_requests: int):
        if type(max_inflight_requests) is not int or max_inflight_requests < 1:
            raise ValueError("max_inflight_requests must be a positive integer")
        self.max_inflight_requests = max_inflight_requests
        self._lock = threading.Lock()
        self._active = 0
        self._peak = 0
        self._total_started = 0
        self._abandoned = 0
        self._slot_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        self._drain_waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []

    def metrics(self) -> InFlightMetrics:
        with self._lock:
            return InFlightMetrics(
                max_inflight_requests=self.max_inflight_requests,
                active_inflight=self._active,
                peak_inflight=self._peak,
                total_started=self._total_started,
                abandoned_on_cancel=self._abandoned,
            )

    def _try_acquire_now(self) -> bool:
        with self._lock:
            if self._active < self.max_inflight_requests:
                self._active += 1
                self._total_started += 1
                if self._active > self._peak:
                    self._peak = self._active
                return True
            return False

    async def acquire(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            if self._try_acquire_now():
                return
            fut: asyncio.Future[None] = loop.create_future()
            with self._lock:
                if self._active < self.max_inflight_requests:
                    self._active += 1
                    self._total_started += 1
                    if self._active > self._peak:
                        self._peak = self._active
                    return
                self._slot_waiters.append((loop, fut))
            try:
                await fut
            except BaseException:
                with self._lock:
                    self._slot_waiters = [(lp, f) for lp, f in self._slot_waiters if f is not fut]
                raise

    def release_from_worker(self) -> None:
        """Called strictly from the worker thread after physical transport exits."""
        slot_to_wake: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        drains_to_wake: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        with self._lock:
            self._active -= 1
            if self._slot_waiters:
                slot_to_wake.append(self._slot_waiters.pop(0))
            if self._active == 0 and self._drain_waiters:
                drains_to_wake = list(self._drain_waiters)
                self._drain_waiters.clear()
        for lp, fut in slot_to_wake:
            if not lp.is_closed():
                lp.call_soon_threadsafe(self._resolve_future, fut)
        for lp, fut in drains_to_wake:
            if not lp.is_closed():
                lp.call_soon_threadsafe(self._resolve_future, fut)

    def record_abandoned(self) -> None:
        with self._lock:
            self._abandoned += 1

    @staticmethod
    def _resolve_future(fut: asyncio.Future[None]) -> None:
        if not fut.done():
            fut.set_result(None)

    async def wait_drained(self, timeout_s: float | None = None) -> bool:
        """Wait until all physical in-flight transport threads have exited."""
        loop = asyncio.get_running_loop()
        deadline = None if timeout_s is None else time.monotonic() + timeout_s
        while True:
            with self._lock:
                if self._active == 0:
                    return True
                fut: asyncio.Future[None] = loop.create_future()
                self._drain_waiters.append((loop, fut))
            try:
                if deadline is None:
                    await fut
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    await asyncio.wait_for(fut, timeout=remaining)
            except TimeoutError:
                with self._lock:
                    self._drain_waiters = [(lp, f) for lp, f in self._drain_waiters if f is not fut]
                return False
            except BaseException:
                with self._lock:
                    self._drain_waiters = [(lp, f) for lp, f in self._drain_waiters if f is not fut]
                raise


def _default_http_transport(
    url: str, headers: dict[str, str], payload: dict[str, Any], timeout_s: float,
) -> dict[str, Any]:
    body = json.dumps(payload, allow_nan=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"HTTP {exc.code} from model server: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Model server connection failed: {exc.reason}") from exc
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Model server response must be a JSON object")
    return data


def _to_openai_messages(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    for item in history:
        role = item.get("role")
        if role == "user":
            messages.append({"role": "user", "content": str(item.get("content", ""))})
        elif role == "assistant":
            tool_calls = item.get("tool_calls") or ()
            if tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": tc["tool_call_id"],
                        "type": "function",
                        "function": {
                            "name": tc["tool_name"],
                            "arguments": tc["arguments_json"],
                        },
                    } for tc in tool_calls],
                })
            else:
                messages.append({"role": "assistant", "content": str(item.get("final_text", ""))})
        elif role == "tool":
            payload = {
                "status": item.get("status"),
                "result": item.get("result"),
                "error_type": item.get("error_type"),
                "error_message": item.get("error_message"),
            }
            messages.append({
                "role": "tool",
                "tool_call_id": str(item["tool_call_id"]),
                "content": json.dumps(payload, ensure_ascii=False),
            })
    return messages


def _to_openai_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool["parameters"],
        },
    } for tool in tools]


class OpenAICompatibleSession:
    """Per-episode stateful session tracking call sequence and usage metadata."""

    def __init__(self, adapter: OpenAICompatibleModel):
        self._adapter = adapter
        self._call_index = 0
        self.call_metadata: list[ModelCallMetadata] = []

    async def generate(
        self, history: list[dict[str, Any]], tools: list[dict[str, Any]],
    ) -> ModelDecision:
        self._call_index += 1
        payload: dict[str, Any] = {
            "model": self._adapter.model,
            "messages": _to_openai_messages(history),
            "temperature": self._adapter.temperature,
            "max_tokens": self._adapter.max_tokens,
        }
        if tools:
            payload["tools"] = _to_openai_tools(tools)
        if self._adapter.request_logprobs:
            payload["logprobs"] = True

        headers = {"Content-Type": "application/json"}
        if self._adapter.api_key:
            headers["Authorization"] = f"Bearer {self._adapter.api_key}"

        caller_timeout = ACTIVE_MODEL_TIMEOUT_S.get()
        effective_timeout = (
            min(self._adapter.timeout_s, caller_timeout)
            if caller_timeout is not None
            else self._adapter.timeout_s
        )

        limiter = self._adapter._active_limiter()
        if limiter is None:
            response = await asyncio.to_thread(
                self._adapter._transport,
                self._adapter.endpoint_url,
                headers,
                payload,
                effective_timeout,
            )
            return self._parse_response(response)

        await limiter.acquire()

        def _guarded_transport() -> dict[str, Any]:
            try:
                return self._adapter._transport(
                    self._adapter.endpoint_url,
                    headers,
                    payload,
                    effective_timeout,
                )
            finally:
                limiter.release_from_worker()

        worker_started = False
        try:
            worker_started = True
            response = await asyncio.to_thread(_guarded_transport)
        except asyncio.CancelledError:
            if worker_started:
                limiter.record_abandoned()
            raise
        return self._parse_response(response)

    def _parse_response(self, response: dict[str, Any]) -> ModelDecision:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("Model response missing non-empty choices list")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ValueError("Model response choice missing message object")

        raw_id = response.get("id")
        model_call_id = (
            f"{raw_id}-c{self._call_index}"
            if isinstance(raw_id, str) and raw_id.strip()
            else f"openai-c{self._call_index}"
        )
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        self.call_metadata.append(ModelCallMetadata(
            model_call_id=model_call_id,
            model=response.get("model"),
            finish_reason=choice.get("finish_reason"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            total_tokens=usage.get("total_tokens"),
            logprobs=choice.get("logprobs"),
        ))

        raw_tool_calls = message.get("tool_calls") or []
        if raw_tool_calls:
            parsed: list[ToolCall] = []
            for idx, tc in enumerate(raw_tool_calls):
                fn = tc.get("function") or {}
                tc_id = tc.get("id") or f"{model_call_id}-t{idx + 1}"
                # Keep raw arguments string untouched so ToolExecutor owns JSON validation.
                args_raw = fn.get("arguments", "")
                if not isinstance(args_raw, str):
                    args_raw = json.dumps(args_raw)
                parsed.append(ToolCall(str(tc_id), str(fn.get("name", "")), args_raw))
            return ModelDecision(model_call_id=model_call_id, tool_calls=tuple(parsed))

        content = message.get("content")
        final_text = "" if content is None else str(content)
        return ModelDecision(model_call_id=model_call_id, final_text=final_text)


class OpenAICompatibleModel:
    """ModelAdapter for OpenAI, vLLM, SGLang, or Ollama Chat Completions APIs."""

    def __init__(
        self,
        model: str,
        *,
        base_url: str = "http://127.0.0.1:8000/v1",
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 60.0,
        request_logprobs: bool = False,
        max_inflight_requests: int | None = None,
        transport: Transport | None = None,
    ):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.endpoint_url = (
            self.base_url
            if self.base_url.endswith("/chat/completions")
            else f"{self.base_url}/chat/completions"
        )
        self.api_key = api_key if api_key is not None else os.environ.get("OPENAI_API_KEY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.request_logprobs = request_logprobs
        self._transport = transport or _default_http_transport
        self._own_limiter = (
            InFlightTransportLimiter(max_inflight_requests)
            if max_inflight_requests is not None
            else None
        )
        self._scoped_limiter: InFlightTransportLimiter | None = None

    def _active_limiter(self) -> InFlightTransportLimiter | None:
        return self._scoped_limiter if self._scoped_limiter is not None else self._own_limiter

    @contextmanager
    def bind_inflight_limiter(self, limiter: InFlightTransportLimiter) -> Iterator[InFlightTransportLimiter]:
        """Temporarily bind a collector-managed physical in-flight limiter."""
        prev = self._scoped_limiter
        effective = self._own_limiter if (
            self._own_limiter is not None
            and self._own_limiter.max_inflight_requests <= limiter.max_inflight_requests
        ) else limiter
        self._scoped_limiter = effective
        try:
            yield effective
        finally:
            self._scoped_limiter = prev

    def inflight_metrics(self) -> InFlightMetrics | None:
        limiter = self._active_limiter()
        return limiter.metrics() if limiter is not None else None

    async def wait_inflight_drained(self, timeout_s: float | None = None) -> bool:
        limiter = self._active_limiter()
        if limiter is None:
            return True
        return await limiter.wait_drained(timeout_s=timeout_s)

    def new_episode(self) -> OpenAICompatibleSession:
        return OpenAICompatibleSession(self)
