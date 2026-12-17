from __future__ import annotations

import json

import pytest

from agentkernel.tracing import (
    MAX_FIELD_CHARS,
    Tracer,
    format_event,
    load_events,
    redact,
    summarize,
)


@pytest.mark.parametrize(
    "raw, must_not_contain",
    [
        ("key is sk-ant-api03-abcdefghijklmnopqrstuvwx", "abcdefghijklmnop"),
        ("Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig", "eyJhbGci"),
        ("password=hunter2hunter2", "hunter2hunter2"),
        ("api_key: 'abcdef123456'", "abcdef123456"),
        ('{"password": "hunter2hunter2", "user": "x"}', "hunter2hunter2"),
        ("client_secret=abcdef123456&x=1", "abcdef123456"),
        ("contact girish@example.com please", "girish@example.com"),
    ],
)
def test_secrets_and_emails_are_redacted(raw, must_not_contain):
    out = redact(raw)
    assert must_not_contain not in out and "redacted" in out


def test_redaction_leaves_normal_text_alone():
    assert redact("the mean of 5 numbers is 14.2") == "the mean of 5 numbers is 14.2"


def test_events_are_ordered_json_and_clean(tmp_path):
    path = tmp_path / "t" / "run.jsonl"
    seen = []
    tracer = Tracer("r1", path, on_event=seen.append)
    tracer.emit("run_start", task="email me at a@b.co", payload={"long": "z" * 5000, "n": 3})
    tracer.emit("run_end", status="completed")
    tracer.close()
    events = load_events(path)
    assert [e["seq"] for e in events] == [0, 1] and [e["type"] for e in events] == ["run_start", "run_end"]
    assert events[0]["data"]["task"] == "email me at [redacted-email]"
    assert len(events[0]["data"]["payload"]["long"]) < MAX_FIELD_CHARS + 20
    assert events[0]["data"]["payload"]["long"].endswith("[truncated]")
    assert len(seen) == 2 and all(e["run_id"] == "r1" for e in events)


def test_redaction_can_be_disabled():
    t = Tracer("r", redact_secrets=False)
    assert t.emit("x", mail="a@b.co")["data"]["mail"] == "a@b.co"


def test_non_json_values_are_stringified():
    event = Tracer("r").emit("x", obj=object(), tup=(1, 2))
    json.dumps(event)
    assert event["data"]["tup"] == [1, 2]


def test_summary_counts_everything():
    t = Tracer("r9")
    t.emit("model_call", latency_ms=10, input_tokens=100, output_tokens=20)
    t.emit("model_call", latency_ms=30, input_tokens=50, output_tokens=5)
    t.emit("provider_retry", attempt=1)
    t.emit("tool_result", name="calculator", outcome="executed")
    t.emit("tool_result", name="transfer_funds", outcome="blocked")
    t.emit("guard", kind="loop")
    t.emit("run_end", status="completed")
    s = summarize(t.events)
    assert s["run_id"] == "r9" and s["status"] == "completed"
    assert (s["model_calls"], s["input_tokens"], s["output_tokens"], s["provider_retries"]) == (2, 150, 25, 1)
    assert s["model_latency_ms"] == 40 and s["guard_events"] == 1
    assert s["tool_outcomes"] == {"executed": 1, "blocked": 1}


def test_summary_of_nothing():
    assert summarize([])["events"] == 0


def test_every_event_type_formats_to_one_line():
    t = Tracer("r")
    samples = [
        t.emit("run_start", user_id="u", role="r"),
        t.emit("model_call", step=1, latency_ms=5, input_tokens=1, output_tokens=2, tool_calls=1),
        t.emit("provider_retry", attempt=1, delay_s=0.5, error="429"),
        t.emit("policy", tool="t", effect="deny", reason="no"),
        t.emit("approval", tool="t", approved=True),
        t.emit("guard", kind="loop", message="m"),
        t.emit("tool_result", name="t", outcome="executed", is_error=False, preview="a\nb"),
        t.emit("run_end", status="completed", steps=1, total_tokens=3, duration_s=0.1),
        t.emit("something_new", a=1),
    ]
    for event in samples:
        line = format_event(event)
        assert line and "\n" not in line
