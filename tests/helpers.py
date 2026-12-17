"""Shared test helpers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from agentkernel import AgentRuntime, Policy, RuntimeConfig
from agentkernel.builtin_tools import build_default_registry
from agentkernel.demo_tools import register_demo_tools
from agentkernel.providers.scripted import ScriptedProvider
from agentkernel.sandbox import SubprocessSandbox
from agentkernel.types import Message

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX resource limits")


def call(name: str, **arguments):
    return {"name": name, "arguments": arguments}


def turn(text: str = "", *calls):
    return {"text": text, "tool_calls": list(calls)}


def make_runtime(
    turns,
    *,
    tmp_path: Path,
    registry=None,
    policy=None,
    approver=None,
    config=None,
    long_term=None,
    repeat_last=False,
    trace_dir=None,
    sandbox_timeout=3.0,
):
    sleeps: list[float] = []
    if registry is None:
        registry = build_default_registry(
            sandbox=SubprocessSandbox(timeout_s=sandbox_timeout, cpu_s=3),
            memory=long_term,
            workspace_root=tmp_path / "ws",
        )
        register_demo_tools(registry)
    provider = ScriptedProvider(turns, repeat_last=repeat_last)
    runtime = AgentRuntime(
        provider=provider,
        registry=registry,
        policy=policy or Policy.allow_all(),
        long_term=long_term,
        approver=approver,
        config=config or RuntimeConfig(),
        trace_dir=trace_dir,
        sleep=sleeps.append,
    )
    runtime.sleeps = sleeps  # type: ignore[attr-defined]
    return runtime, provider


def assert_valid_transcript(messages: list[Message]) -> None:
    """Providers reject transcripts with orphaned tool results or unanswered tool calls."""
    pending: set[str] = set()
    for msg in messages:
        if msg.role == "tool":
            assert msg.tool_call_id in pending, f"orphan tool result {msg.tool_call_id}"
            pending.discard(msg.tool_call_id)
        else:
            assert not pending, f"tool calls without results: {pending}"
            if msg.role == "assistant":
                pending = {c.id for c in msg.tool_calls}
    assert not pending, f"tool calls without results at end: {pending}"
