"""Structured run tracing: JSONL events, secret redaction, and a summary for quick triage."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

_REDACTIONS = [
    (re.compile(r"sk-[A-Za-z0-9_\-]{16,}"), "[redacted-key]"),
    (re.compile(r"(?i)bearer\s+[A-Za-z0-9._\-]{12,}"), "Bearer [redacted-token]"),
    (re.compile(r"(?i)(api[_-]?key|secret|password|token)([\"']?\s*[=:]\s*)[\"']?[^\s,;\"']{6,}"), r"\1\2[redacted]"),
    (re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"), "[redacted-email]"),
]
MAX_FIELD_CHARS = 1000


def redact(text: str) -> str:
    for pattern, replacement in _REDACTIONS:
        text = pattern.sub(replacement, text)
    return text


def _clean(value: Any, do_redact: bool) -> Any:
    if isinstance(value, str):
        if do_redact:
            value = redact(value)
        return value if len(value) <= MAX_FIELD_CHARS else value[:MAX_FIELD_CHARS] + "...[truncated]"
    if isinstance(value, dict):
        return {str(k): _clean(v, do_redact) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v, do_redact) for v in value]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _clean(str(value), do_redact)


class Tracer:
    """Collects events in memory and, if a path is given, appends them as JSON lines."""

    def __init__(
        self,
        run_id: str,
        path: str | Path | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        redact_secrets: bool = True,
    ) -> None:
        self.run_id = run_id
        self.events: list[dict[str, Any]] = []
        self.path = Path(path) if path else None
        self.on_event = on_event
        self.redact_secrets = redact_secrets
        self._handle = None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a", encoding="utf-8")

    def emit(self, event_type: str, **data: Any) -> dict[str, Any]:
        event = {
            "ts": round(time.time(), 3),
            "run_id": self.run_id,
            "seq": len(self.events),
            "type": event_type,
            "data": _clean(data, self.redact_secrets),
        }
        self.events.append(event)
        if self._handle:
            self._handle.write(json.dumps(event, ensure_ascii=False) + "\n")
            self._handle.flush()
        if self.on_event:
            self.on_event(event)
        return event

    def close(self) -> None:
        if self._handle:
            self._handle.close()
            self._handle = None


def load_events(path: str | Path) -> list[dict[str, Any]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def summarize(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    events = list(events)
    tools: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    model_calls = 0
    model_ms = 0.0
    tokens_in = tokens_out = retries = guards = 0
    status = None
    run_id = events[0]["run_id"] if events else None
    for ev in events:
        data = ev["data"]
        kind = ev["type"]
        if kind == "model_call":
            model_calls += 1
            model_ms += data.get("latency_ms", 0)
            tokens_in += data.get("input_tokens", 0)
            tokens_out += data.get("output_tokens", 0)
        elif kind == "provider_retry":
            retries += 1
        elif kind == "tool_result":
            tools[data.get("name", "?")] += 1
            outcomes[data.get("outcome", "?")] += 1
        elif kind == "guard":
            guards += 1
        elif kind == "run_end":
            status = data.get("status")
    return {
        "run_id": run_id,
        "status": status,
        "events": len(events),
        "model_calls": model_calls,
        "model_latency_ms": round(model_ms, 1),
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "provider_retries": retries,
        "tool_calls_by_name": dict(tools),
        "tool_outcomes": dict(outcomes),
        "guard_events": guards,
    }


def format_event(event: dict[str, Any]) -> str:
    """One readable line per event, for the CLI."""
    kind = event["type"]
    d = event["data"]
    if kind == "run_start":
        return f"run {event['run_id']} started  user={d.get('user_id')} role={d.get('role')}"
    if kind == "model_call":
        return (
            f"  step {d.get('step')}: model replied in {d.get('latency_ms', 0):.0f} ms "
            f"({d.get('input_tokens', 0)} in / {d.get('output_tokens', 0)} out), "
            f"{d.get('tool_calls', 0)} tool call(s)"
        )
    if kind == "provider_retry":
        return f"  provider error, retry {d.get('attempt')} in {d.get('delay_s')}s: {d.get('error')}"
    if kind == "policy":
        return f"    policy: {d.get('tool')} -> {d.get('effect')} ({d.get('reason')})"
    if kind == "approval":
        verdict = "approved" if d.get("approved") else "denied"
        return f"    approval: {d.get('tool')} {verdict} by human"
    if kind == "guard":
        return f"    guard: {d.get('kind')}: {d.get('message')}"
    if kind == "tool_result":
        flag = "ERROR" if d.get("is_error") else "ok"
        preview = str(d.get("preview", "")).replace("\n", " | ")
        return f"    tool {d.get('name')} [{d.get('outcome')}, {flag}]: {preview[:110]}"
    if kind == "run_end":
        return (
            f"run finished: status={d.get('status')} steps={d.get('steps')} "
            f"tokens={d.get('total_tokens')} in {d.get('duration_s')}s"
        )
    return f"  {kind}: {json.dumps(d, ensure_ascii=False)[:120]}"
