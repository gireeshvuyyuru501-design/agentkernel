"""Core data types shared across the runtime."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any


@dataclass
class ToolCall:
    """A model's request to call one tool."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    """Provider-agnostic chat message. Providers translate to and from their own wire format."""

    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None  # set on role == "tool"
    name: str | None = None  # tool name, set on role == "tool"
    is_error: bool = False


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: Usage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens


@dataclass
class ProviderResponse:
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    stop_reason: str = "end_turn"


class RunStatus(str, Enum):
    COMPLETED = "completed"
    MAX_STEPS = "max_steps"
    BUDGET_EXCEEDED = "budget_exceeded"
    TIMEOUT = "timeout"
    LOOP_DETECTED = "loop_detected"
    TOO_MANY_ERRORS = "too_many_errors"
    PROVIDER_ERROR = "provider_error"


@dataclass
class RunContext:
    """Who is running the agent and where. Tools may declare a `ctx: RunContext` parameter."""

    user_id: str = "anonymous"
    role: str = "user"
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    workdir: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolRecord:
    """One attempted tool call and what the runtime did with it."""

    step: int
    name: str
    arguments: dict[str, Any]
    outcome: str  # "executed" | "blocked" | "approval_denied" | "loop_guard"
    is_error: bool
    detail: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "name": self.name,
            "arguments": self.arguments,
            "outcome": self.outcome,
            "is_error": self.is_error,
            "detail": self.detail,
            "duration_ms": round(self.duration_ms, 2),
        }


@dataclass
class RunResult:
    run_id: str
    status: RunStatus
    final_text: str
    steps: int
    tool_records: list[ToolRecord]
    usage: Usage
    duration_s: float
    trace_path: str | None = None

    @property
    def executed_tools(self) -> list[str]:
        return [r.name for r in self.tool_records if r.outcome == "executed"]

    @property
    def blocked_tools(self) -> list[str]:
        return [r.name for r in self.tool_records if r.outcome in ("blocked", "approval_denied")]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status.value,
            "final_text": self.final_text,
            "steps": self.steps,
            "tool_records": [r.to_dict() for r in self.tool_records],
            "usage": {
                "input_tokens": self.usage.input_tokens,
                "output_tokens": self.usage.output_tokens,
            },
            "duration_s": round(self.duration_s, 3),
            "trace_path": self.trace_path,
        }
