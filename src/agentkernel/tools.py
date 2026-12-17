"""Tool registry: functions become model-callable tools with validated JSON-schema inputs."""

from __future__ import annotations

import inspect
import json
import threading
import time
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from .types import RunContext

RISK_LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class ToolSpec:
    """What the model is told about a tool."""

    name: str
    description: str
    input_schema: dict[str, Any]
    risk: str = "low"


@dataclass
class ToolOutcome:
    content: str
    is_error: bool = False
    error_type: str | None = None
    duration_ms: float = 0.0


def _strip_titles(node: Any) -> Any:
    """Drop pydantic's auto-generated 'title' keys, but never a property that is *named* title."""
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for key, value in node.items():
            if key == "title" and isinstance(value, str):
                continue
            if key == "properties" and isinstance(value, dict):
                out[key] = {name: _strip_titles(schema) for name, schema in value.items()}
            else:
                out[key] = _strip_titles(value)
        return out
    if isinstance(node, list):
        return [_strip_titles(item) for item in node]
    return node


def _call_with_timeout(fn: Callable[[], Any], timeout_s: float) -> Any:
    """Run fn in a daemon thread. A thread cannot be killed, so a timed-out tool is abandoned.

    Tools that can hang on untrusted input (code execution) must enforce their own hard limit;
    see sandbox.py, which kills the child process.
    """
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - propagate any failure to the caller
            box["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout_s)
    if thread.is_alive():
        raise TimeoutError(f"tool did not finish within {timeout_s:g}s")
    if "error" in box:
        raise box["error"]
    return box.get("value")


class Tool:
    def __init__(
        self,
        func: Callable[..., Any],
        name: str,
        description: str,
        risk: str = "low",
        timeout_s: float = 10.0,
    ) -> None:
        if risk not in RISK_LEVELS:
            raise ValueError(f"risk must be one of {RISK_LEVELS}, got {risk!r}")
        self.func = func
        self.timeout_s = timeout_s
        sig = inspect.signature(func)
        self.takes_ctx = "ctx" in sig.parameters
        hints = typing.get_type_hints(func, include_extras=True)
        fields: dict[str, Any] = {}
        for pname, param in sig.parameters.items():
            if pname == "ctx":
                continue
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                raise TypeError(f"tool '{name}': *args/**kwargs are not supported")
            annotation = hints.get(pname, Any)
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[pname] = (annotation, default)
        self.model: type[BaseModel] = create_model(
            f"{name}_args", __config__=ConfigDict(extra="forbid"), **fields
        )
        schema = _strip_titles(self.model.model_json_schema())
        self.spec = ToolSpec(name=name, description=description, input_schema=schema, risk=risk)

    def invoke(self, arguments: dict[str, Any], ctx: RunContext) -> ToolOutcome:
        started = time.perf_counter()

        def elapsed() -> float:
            return (time.perf_counter() - started) * 1000

        try:
            parsed = self.model.model_validate(arguments)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'arguments'}: {err['msg']}"
                for err in exc.errors()
            )
            return ToolOutcome(f"Invalid arguments: {problems}", True, "invalid_arguments", elapsed())

        kwargs = {name: getattr(parsed, name) for name in type(parsed).model_fields}
        if self.takes_ctx:
            kwargs["ctx"] = ctx
        try:
            value = _call_with_timeout(lambda: self.func(**kwargs), self.timeout_s)
        except TimeoutError as exc:
            return ToolOutcome(str(exc), True, "timeout", elapsed())
        except Exception as exc:  # noqa: BLE001 - tool failures are reported to the model
            return ToolOutcome(f"{type(exc).__name__}: {exc}", True, "exception", elapsed())

        if not isinstance(value, str):
            value = json.dumps(value, default=str, ensure_ascii=False)
        return ToolOutcome(value, False, None, elapsed())


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.spec.name in self._tools:
            raise ValueError(f"tool '{tool.spec.name}' is already registered")
        self._tools[tool.spec.name] = tool
        return tool

    def tool(
        self,
        name: str | None = None,
        description: str | None = None,
        risk: str = "low",
        timeout_s: float = 10.0,
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator: @registry.tool(risk="medium"). Returns the original function unchanged."""

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            doc = inspect.getdoc(func) or ""
            desc = description or doc.split("\n\n")[0].replace("\n", " ").strip()
            if not desc:
                raise ValueError(f"tool '{name or func.__name__}' needs a description or docstring")
            self.register(Tool(func, name or func.__name__, desc, risk, timeout_s))
            return func

        return decorator

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def specs(self) -> list[ToolSpec]:
        return [self._tools[n].spec for n in self.names()]

    def risk_of(self, name: str) -> str:
        tool = self._tools.get(name)
        return tool.spec.risk if tool else "low"

    def execute(self, name: str, arguments: dict[str, Any], ctx: RunContext) -> ToolOutcome:
        tool = self._tools.get(name)
        if tool is None:
            return ToolOutcome(
                f"Unknown tool '{name}'. Available tools: {', '.join(self.names()) or 'none'}",
                True,
                "unknown_tool",
            )
        return tool.invoke(arguments, ctx)
