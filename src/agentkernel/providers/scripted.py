"""A deterministic stand-in for a model, driven by a script.

Used by the demo, the eval scenarios and the tests so the whole runtime can be exercised offline
and reproducibly. It tests the *runtime* (policy, sandbox, budgets, retries), not model quality.

Each turn is a dict:
    {"text": "..."}                                         a final or intermediate message
    {"text": "...", "tool_calls": [{"name": "calculator", "arguments": {"expression": "2+2"}}]}
    {"fail": "message", "transient": true}                   raise a ProviderError on this call
"""

from __future__ import annotations

from typing import Any

from ..tools import ToolSpec
from ..types import Message, ProviderResponse, ToolCall, Usage
from .base import ProviderError


def _estimate(messages: list[Message], system: str) -> int:
    chars = len(system) + sum(len(m.content) for m in messages)
    return max(1, chars // 4)


class ScriptedProvider:
    name = "scripted"

    def __init__(self, turns: list[dict[str, Any]], repeat_last: bool = False) -> None:
        self.turns = list(turns)
        self.repeat_last = repeat_last
        self.calls = 0
        self.seen_messages: list[list[Message]] = []
        self.seen_systems: list[str] = []
        self._counter = 0

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec],
        system: str = "",
        max_tokens: int = 1024,
    ) -> ProviderResponse:
        self.seen_messages.append(list(messages))
        self.seen_systems.append(system)
        index = self.calls
        self.calls += 1
        if index >= len(self.turns):
            if self.repeat_last and self.turns:
                turn = self.turns[-1]
            else:
                return ProviderResponse(text="(script finished)", usage=Usage(_estimate(messages, system), 5))
        else:
            turn = self.turns[index]

        if "fail" in turn:
            raise ProviderError(str(turn["fail"]), transient=bool(turn.get("transient", False)))

        calls = []
        for raw in turn.get("tool_calls", []):
            self._counter += 1
            calls.append(ToolCall(f"call_{self._counter}", raw["name"], dict(raw.get("arguments", {}))))
        text = turn.get("text", "")
        out_tokens = max(1, (len(text) + 30 * len(calls)) // 4)
        return ProviderResponse(
            text=text,
            tool_calls=calls,
            usage=Usage(_estimate(messages, system), out_tokens),
            stop_reason="tool_use" if calls else "end_turn",
        )
