from __future__ import annotations

import time

import pytest

from agentkernel.tools import ToolRegistry
from agentkernel.types import RunContext


def make_registry() -> ToolRegistry:
    reg = ToolRegistry()

    @reg.tool(risk="low")
    def add(a: int, b: int = 10) -> int:
        """Add two integers."""
        return a + b

    @reg.tool()
    def whoami(ctx: RunContext) -> str:
        """Return the caller."""
        return ctx.user_id

    @reg.tool(name="describe", description="Has a property literally named title.")
    def describe(title: str, tags: list[str] | None = None) -> dict:
        return {"title": title, "tags": tags or []}

    @reg.tool(timeout_s=0.2)
    def slow() -> str:
        """Sleeps too long."""
        time.sleep(2)
        return "done"

    @reg.tool()
    def boom() -> str:
        """Always fails."""
        raise RuntimeError("kaput")

    return reg


CTX = RunContext(user_id="u1")


def test_schema_has_required_and_defaults_and_no_titles():
    spec = make_registry().get("add").spec
    schema = spec.input_schema
    assert schema["type"] == "object"
    assert schema["required"] == ["a"]
    assert schema["properties"]["b"]["default"] == 10
    assert "title" not in schema
    assert all("title" not in p for p in schema["properties"].values())


def test_property_named_title_survives_title_stripping():
    schema = make_registry().get("describe").spec.input_schema
    assert "title" in schema["properties"]


def test_ctx_is_injected_and_hidden_from_the_model():
    reg = make_registry()
    assert "ctx" not in reg.get("whoami").spec.input_schema.get("properties", {})
    assert reg.execute("whoami", {}, CTX).content == "u1"


def test_successful_call_and_default_argument():
    out = make_registry().execute("add", {"a": 5}, CTX)
    assert (out.content, out.is_error) == ("15", False)


def test_non_string_results_are_json_encoded():
    out = make_registry().execute("describe", {"title": "x", "tags": ["a"]}, CTX)
    assert out.content == '{"title": "x", "tags": ["a"]}'


@pytest.mark.parametrize(
    "arguments, fragment",
    [
        ({}, "a: Field required"),
        ({"a": "not a number"}, "a:"),
        ({"a": 1, "zzz": 2}, "Extra inputs are not permitted"),
    ],
)
def test_invalid_arguments_become_errors_not_exceptions(arguments, fragment):
    out = make_registry().execute("add", arguments, CTX)
    assert out.is_error and out.error_type == "invalid_arguments"
    assert fragment in out.content


def test_tool_exception_is_reported_not_raised():
    out = make_registry().execute("boom", {}, CTX)
    assert out.is_error and "RuntimeError: kaput" in out.content


def test_hanging_tool_times_out():
    started = time.perf_counter()
    out = make_registry().execute("slow", {}, CTX)
    assert out.is_error and out.error_type == "timeout"
    assert time.perf_counter() - started < 1.5


def test_unknown_tool_lists_available_names():
    out = make_registry().execute("nope", {}, CTX)
    assert out.error_type == "unknown_tool" and "add" in out.content


def test_duplicate_registration_and_bad_risk_are_rejected():
    reg = make_registry()
    with pytest.raises(ValueError):

        @reg.tool(name="add")
        def other() -> str:
            """dup"""
            return ""

    with pytest.raises(ValueError):

        @reg.tool(risk="catastrophic")
        def bad() -> str:
            """bad"""
            return ""


def test_tool_without_description_is_rejected():
    reg = ToolRegistry()
    with pytest.raises(ValueError):

        @reg.tool()
        def nodoc() -> str:
            return ""


def test_varargs_are_rejected():
    reg = ToolRegistry()
    with pytest.raises(TypeError):

        @reg.tool()
        def bad(*args: int) -> str:
            """x"""
            return ""
