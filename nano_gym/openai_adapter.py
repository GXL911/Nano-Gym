"""Zero-dependency OpenAI-compatible Chat Completions ModelAdapter.

Connects Nano-Gym to any OpenAI, vLLM, SGLang, or Ollama HTTP endpoint using
only Python's standard library (urllib.request + asyncio.to_thread).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
from typing import Any, Callable
import urllib.error
import urllib.request

from nano_gym.contracts import ModelDecision, ToolCall


Transport = Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]]


@dataclass(frozen=True)
class ModelCallMetadata:
    """Optional inference metadata captured per model call (for RL/auditing)."""
    model_call_id: str
    model: str | None = None
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    logprobs: Any = None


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

        response = await asyncio.to_thread(
            self._adapter._transport,
            self._adapter.endpoint_url,
            headers,
            payload,
            self._adapter.timeout_s,
        )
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

    def new_episode(self) -> OpenAICompatibleSession:
        return OpenAICompatibleSession(self)
