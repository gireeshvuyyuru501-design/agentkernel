"""Adapter for OpenAI-style chat completions (OpenAI, Azure-compatible gateways, Ollama, vLLM).

Needs `pip install agentkernel[openai]`. For a local server pass base_url, for example
http://localhost:11434/v1 for Ollama. Translation is unit-tested against a fake client only.
"""

from __future__ import annotations

import json
import os
from typing import Any

from ..tools import ToolSpec
from ..types import Message, ProviderResponse, ToolCall, Usage
from .anthropic_provider import is_transient
from .base import ProviderError


def to_openai_messages(messages: list[Message], system: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system:
        out.append({"role": "system", "content": system})
    for msg in messages:
        if msg.role == "system":
            out.append({"role": "system", "content": msg.content})
        elif msg.role == "user":
            out.append({"role": "user", "content": msg.content})
        elif msg.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant", "content": msg.content or None}
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in msg.tool_calls
                ]
            out.append(entry)
        elif msg.role == "tool":
            out.append({"role": "tool", "tool_call_id": msg.tool_call_id, "content": msg.content})
    return out


def to_openai_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {"name": t.name, "description": t.description, "parameters": t.input_schema},
        }
        for t in tools
    ]


def from_openai_response(response: Any) -> ProviderResponse:
    message = response.choices[0].message
    calls: list[ToolCall] = []
    for raw in getattr(message, "tool_calls", None) or []:
        try:
            arguments = json.loads(raw.function.arguments or "{}")
        except json.JSONDecodeError:
            arguments = {"_unparsed_arguments": raw.function.arguments}
        calls.append(ToolCall(raw.id, raw.function.name, arguments))
    usage = getattr(response, "usage", None)
    return ProviderResponse(
        text=message.content or "",
        tool_calls=calls,
        usage=Usage(
            getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0
        ),
        stop_reason=response.choices[0].finish_reason or "stop",
    )


class OpenAICompatProvider:
    name = "openai-compatible"

    def __init__(
        self,
        model: str,
        client: Any = None,
        base_url: str | None = None,
        api_key: str | None = None,
    ) -> None:
        if not model:
            raise ValueError("model is required")
        self.model = model
        if client is None:
            try:
                import openai
            except ImportError as exc:
                raise RuntimeError("install the extra first: pip install 'agentkernel[openai]'") from exc
            key = api_key or os.environ.get("OPENAI_API_KEY") or ("ollama" if base_url else None)
            if not key:
                raise RuntimeError("set OPENAI_API_KEY (or pass base_url for a local server)")
            client = openai.OpenAI(api_key=key, base_url=base_url, max_retries=0)
        self.client = client

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system: str = "",
        max_tokens: int = 1024,
    ) -> ProviderResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_messages(messages, system),
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = to_openai_tools(tools)
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:  # noqa: BLE001
            raise ProviderError(f"{type(exc).__name__}: {exc}", transient=is_transient(exc)) from exc
        return from_openai_response(response)
