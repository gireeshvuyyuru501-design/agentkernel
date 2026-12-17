"""Adapter for the Anthropic Messages API (tool_use / tool_result blocks).

Needs `pip install agentkernel[anthropic]` and ANTHROPIC_API_KEY. The translation logic is
unit-tested against a fake client; it has not been exercised against the live API.
"""

from __future__ import annotations

import os
from typing import Any

from ..tools import ToolSpec
from ..types import Message, ProviderResponse, ToolCall, Usage
from .base import ProviderError

DEFAULT_MODEL = "claude-sonnet-5-5"


def to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Translate runtime messages to the Messages API shape.

    The API requires strict user/assistant alternation and wants all tool_result blocks that answer
    one assistant turn together in the next user message, so consecutive user-side messages are merged.
    """
    out: list[dict[str, Any]] = []

    def push(role: str, blocks: list[dict[str, Any]]) -> None:
        if out and out[-1]["role"] == role:
            out[-1]["content"].extend(blocks)
        else:
            out.append({"role": role, "content": list(blocks)})

    for msg in messages:
        if msg.role == "system":
            continue
        if msg.role == "user":
            push("user", [{"type": "text", "text": msg.content}])
        elif msg.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for call in msg.tool_calls:
                blocks.append(
                    {"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}
                )
            if blocks:
                push("assistant", blocks)
        elif msg.role == "tool":
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": msg.tool_call_id,
                "content": msg.content,
            }
            if msg.is_error:
                block["is_error"] = True
            push("user", [block])
    return out


def to_anthropic_tools(tools: list[ToolSpec]) -> list[dict[str, Any]]:
    return [
        {"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools
    ]


def from_anthropic_response(response: Any) -> ProviderResponse:
    text_parts: list[str] = []
    calls: list[ToolCall] = []
    for block in response.content:
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            calls.append(ToolCall(block.id, block.name, dict(block.input)))
    usage = getattr(response, "usage", None)
    return ProviderResponse(
        text="".join(text_parts),
        tool_calls=calls,
        usage=Usage(getattr(usage, "input_tokens", 0) or 0, getattr(usage, "output_tokens", 0) or 0),
        stop_reason=getattr(response, "stop_reason", None) or "end_turn",
    )


def is_transient(exc: Exception) -> bool:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status in (408, 409, 429) or status >= 500
    name = type(exc).__name__
    return name in {"APIConnectionError", "APITimeoutError", "ConnectionError", "TimeoutError"}


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str | None = None, client: Any = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("AGENTKERNEL_MODEL") or DEFAULT_MODEL
        if client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise RuntimeError("install the extra first: pip install 'agentkernel[anthropic]'") from exc
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError("set ANTHROPIC_API_KEY to use the Anthropic provider")
            client = anthropic.Anthropic(api_key=key, max_retries=0)  # the runtime owns retries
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
            "max_tokens": max_tokens,
            "messages": to_anthropic_messages(messages),
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = to_anthropic_tools(tools)
        try:
            response = self.client.messages.create(**kwargs)
        except Exception as exc:  # noqa: BLE001 - classify, then re-raise as ProviderError
            raise ProviderError(f"{type(exc).__name__}: {exc}", transient=is_transient(exc)) from exc
        return from_anthropic_response(response)
