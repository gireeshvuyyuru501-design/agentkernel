"""Scenario-based evals for the runtime.

A scenario scripts the "model" (see providers/scripted.py) and states what the runtime must do:
which tools run, which are blocked, how the run ends. This tests the harness (policy, sandbox,
budgets, retries, memory), not the quality of any LLM. Scenarios are plain JSON so they can be
added without touching code.

Scenario fields::

    name, description, task, role, user_id
    policy        "default" | "allow_all" | {inline rules}
    script        list of scripted turns
    repeat_last   repeat the final scripted turn forever
    config        RuntimeConfig overrides
    approval      "approve" | "deny"            answer given to human-approval requests
    seed_memory   list of strings saved to the user's long-term memory before the run
    sandbox       {"timeout_s": 2}              sandbox overrides
    expect        status, tools_called, tools_blocked, final_contains, tool_outputs_contain,
                  max_tool_calls, retries
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .builtin_tools import build_default_registry
from .demo_tools import register_demo_tools
from .memory import LongTermMemory
from .policy import Policy
from .providers.scripted import ScriptedProvider
from .runtime import AgentRuntime, RuntimeConfig
from .sandbox import SubprocessSandbox
from .types import RunContext, RunResult

DATA_DIR = Path(__file__).parent / "data"
SCENARIO_DIR = DATA_DIR / "scenarios"
POLICY_DIR = DATA_DIR / "policies"


def default_policy() -> Policy:
    return Policy.from_file(POLICY_DIR / "default.json")


def load_policy(spec: Any) -> Policy:
    if spec in (None, "default"):
        return default_policy()
    if spec == "allow_all":
        return Policy.allow_all()
    if isinstance(spec, dict):
        return Policy(spec)
    if isinstance(spec, str):
        return Policy.from_file(spec)
    raise ValueError(f"unrecognised policy spec: {spec!r}")


@dataclass
class EvalResult:
    name: str
    passed: bool
    failures: list[str]
    result: RunResult | None = None
    description: str = ""
    tool_outputs: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "failures": self.failures,
            "status": self.result.status.value if self.result else None,
            "steps": self.result.steps if self.result else None,
            "description": self.description,
        }


def load_scenarios(directory: str | Path | None = None) -> list[dict[str, Any]]:
    folder = Path(directory) if directory else SCENARIO_DIR
    scenarios = []
    for path in sorted(folder.glob("*.json")):
        scenarios.append(json.loads(path.read_text(encoding="utf-8")))
    return scenarios


def build_runtime_for_scenario(
    scenario: dict[str, Any], workspace_root: Path, on_event=None, approver=None
) -> tuple[AgentRuntime, RunContext, list[str]]:
    """Wire a runtime for a scenario. Returns (runtime, context, tool_output_log)."""
    memory = LongTermMemory(":memory:")
    user_id = scenario.get("user_id", "eval-user")
    for note in scenario.get("seed_memory", []):
        memory.add(user_id, note)

    sandbox_opts = {"timeout_s": 3.0, "cpu_s": 3, **scenario.get("sandbox", {})}
    registry = build_default_registry(
        sandbox=SubprocessSandbox(**sandbox_opts), memory=memory, workspace_root=workspace_root
    )
    register_demo_tools(registry)

    outputs: list[str] = []

    def collect(event: dict[str, Any]) -> None:
        if event["type"] == "tool_result":
            outputs.append(str(event["data"].get("preview", "")))
        if on_event:
            on_event(event)

    if approver is None:
        answer = scenario.get("approval", "deny") == "approve"
        approver = lambda call, ctx, reason: answer  # noqa: E731

    runtime = AgentRuntime(
        provider=ScriptedProvider(scenario["script"], repeat_last=scenario.get("repeat_last", False)),
        registry=registry,
        policy=load_policy(scenario.get("policy", "default")),
        long_term=memory,
        approver=approver,
        config=RuntimeConfig(backoff_base_s=0.0, **scenario.get("config", {})),
        on_event=collect,
        sleep=lambda _seconds: None,
    )
    ctx = RunContext(user_id=user_id, role=scenario.get("role", "analyst"))
    return runtime, ctx, outputs


def check_expectations(
    expect: dict[str, Any], result: RunResult, outputs: list[str], retries: int
) -> list[str]:
    failures: list[str] = []
    if "status" in expect and result.status.value != expect["status"]:
        failures.append(f"status: expected {expect['status']}, got {result.status.value}")
    if "tools_called" in expect and result.executed_tools != expect["tools_called"]:
        failures.append(f"tools_called: expected {expect['tools_called']}, got {result.executed_tools}")
    if "tools_blocked" in expect and result.blocked_tools != expect["tools_blocked"]:
        failures.append(f"tools_blocked: expected {expect['tools_blocked']}, got {result.blocked_tools}")
    if "final_contains" in expect and expect["final_contains"].lower() not in result.final_text.lower():
        failures.append(f"final_contains: {expect['final_contains']!r} not in final text")
    for needle in expect.get("tool_outputs_contain", []):
        if not any(needle.lower() in out.lower() for out in outputs):
            failures.append(f"tool_outputs_contain: {needle!r} not found in any tool output")
    if "max_tool_calls" in expect and len(result.tool_records) > expect["max_tool_calls"]:
        failures.append(
            f"max_tool_calls: expected at most {expect['max_tool_calls']}, got {len(result.tool_records)}"
        )
    if "retries" in expect and retries != expect["retries"]:
        failures.append(f"retries: expected {expect['retries']}, got {retries}")
    return failures


def run_scenario(scenario: dict[str, Any]) -> EvalResult:
    name = scenario.get("name", "unnamed")
    with tempfile.TemporaryDirectory(prefix="ak-eval-", ignore_cleanup_errors=True) as tmp:
        retries = 0

        def count_retries(event: dict[str, Any]) -> None:
            nonlocal retries
            if event["type"] == "provider_retry":
                retries += 1

        runtime, ctx, outputs = build_runtime_for_scenario(scenario, Path(tmp), on_event=count_retries)
        try:
            result = runtime.run(scenario["task"], ctx)
        except Exception as exc:  # noqa: BLE001 - an escaped exception is itself a failed eval
            return EvalResult(name, False, [f"runtime raised {type(exc).__name__}: {exc}"],
                              description=scenario.get("description", ""))
        failures = check_expectations(scenario.get("expect", {}), result, outputs, retries)
    return EvalResult(name, not failures, failures, result, scenario.get("description", ""), outputs)


def run_all(scenarios: list[dict[str, Any]] | None = None, only: str | None = None) -> list[EvalResult]:
    scenarios = scenarios if scenarios is not None else load_scenarios()
    if only:
        scenarios = [s for s in scenarios if only in s.get("name", "")]
    return [run_scenario(s) for s in scenarios]


def format_report(results: list[EvalResult]) -> str:
    lines = []
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        status = r.result.status.value if r.result else "-"
        lines.append(f"[{mark}] {r.name:<34} status={status}")
        for failure in r.failures:
            lines.append(f"        - {failure}")
    passed = sum(1 for r in results if r.passed)
    lines.append(f"\n{passed}/{len(results)} scenarios passed")
    return "\n".join(lines)
