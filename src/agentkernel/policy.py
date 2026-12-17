"""Deterministic policy engine.

Every tool call goes through `Policy.evaluate` before it runs. The decision depends only on the
call, the caller's role and the run's counters, never on anything the model wrote in prose, so a
prompt-injected or confused model cannot talk its way past it.

Rule file (JSON) shape::

    {
      "default": "deny",                       # what to do for a role that is not listed
      "roles": {"analyst": {"allow": ["calc*"], "deny": ["delete_*"]}},
      "tools": {
        "transfer_funds": {
          "require_approval": true,
          "max_calls_per_run": 3,
          "constraints": [{"arg": "amount", "min": 0.01, "max": 500}]
        }
      },
      "global": {"max_tool_calls_per_run": 25, "require_approval_for_risk": ["high"]}
    }

Evaluation order: global call cap, role allow/deny (deny wins), per-tool call cap, argument
constraints, then approval. The first rule that fires decides.
"""

from __future__ import annotations

import fnmatch
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from .types import RunContext, ToolCall


class Effect(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_APPROVAL = "require_approval"


@dataclass(frozen=True)
class Decision:
    effect: Effect
    reason: str = ""
    rule: str = ""

    @property
    def allowed(self) -> bool:
        return self.effect is Effect.ALLOW


def _matches(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def _check_constraint(constraint: Mapping[str, Any], arguments: Mapping[str, Any]) -> str | None:
    """Return a violation message, or None if the constraint holds (or does not apply)."""
    arg = constraint["arg"]
    if arg not in arguments:
        return None  # required-ness is the tool schema's job
    value = arguments[arg]

    if "min" in constraint or "max" in constraint:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return f"argument '{arg}' must be a number"
        if "min" in constraint and value < constraint["min"]:
            return f"argument '{arg}'={value} is below the minimum {constraint['min']}"
        if "max" in constraint and value > constraint["max"]:
            return f"argument '{arg}'={value} is above the maximum {constraint['max']}"
    if "one_of" in constraint and value not in constraint["one_of"]:
        return f"argument '{arg}'={value!r} is not one of {constraint['one_of']}"
    if "max_len" in constraint:
        if not isinstance(value, str):
            return f"argument '{arg}' must be a string"
        if len(value) > constraint["max_len"]:
            return f"argument '{arg}' is longer than {constraint['max_len']} characters"
    if "regex" in constraint:
        if not isinstance(value, str) or not re.search(constraint["regex"], value):
            return f"argument '{arg}' does not match the required pattern"
    if "not_regex" in constraint:
        if isinstance(value, str) and re.search(constraint["not_regex"], value):
            return f"argument '{arg}' contains a forbidden pattern"
    return None


class Policy:
    def __init__(self, rules: Mapping[str, Any] | None = None) -> None:
        self.rules: dict[str, Any] = dict(rules or {"default": "allow"})
        default = self.rules.get("default", "deny")
        if default not in ("allow", "deny"):
            raise ValueError("policy 'default' must be 'allow' or 'deny'")
        self.default = default

    @classmethod
    def allow_all(cls) -> Policy:
        return cls({"default": "allow"})

    @classmethod
    def from_file(cls, path: str | Path) -> Policy:
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def evaluate(
        self,
        call: ToolCall,
        ctx: RunContext,
        risk: str = "low",
        call_counts: Mapping[str, int] | None = None,
        total_calls: int = 0,
    ) -> Decision:
        counts = call_counts or {}
        global_rules = self.rules.get("global", {})

        cap = global_rules.get("max_tool_calls_per_run")
        if cap is not None and total_calls >= cap:
            return Decision(Effect.DENY, f"run reached the limit of {cap} tool calls", "global.cap")

        role_rules = self.rules.get("roles", {}).get(ctx.role)
        if role_rules is None:
            if self.default != "allow":
                return Decision(Effect.DENY, f"role '{ctx.role}' has no permissions", "roles.unknown")
        else:
            if _matches(call.name, role_rules.get("deny", [])):
                return Decision(
                    Effect.DENY, f"role '{ctx.role}' may not use '{call.name}'", "roles.deny"
                )
            allow = role_rules.get("allow")
            if allow is not None and not _matches(call.name, allow):
                return Decision(
                    Effect.DENY, f"role '{ctx.role}' may not use '{call.name}'", "roles.allow"
                )

        tool_rules = self.rules.get("tools", {}).get(call.name, {})
        max_calls = tool_rules.get("max_calls_per_run")
        if max_calls is not None and counts.get(call.name, 0) >= max_calls:
            return Decision(
                Effect.DENY,
                f"'{call.name}' may be called at most {max_calls} times per run",
                f"tools.{call.name}.max_calls_per_run",
            )
        for constraint in tool_rules.get("constraints", []):
            problem = _check_constraint(constraint, call.arguments)
            if problem:
                return Decision(Effect.DENY, problem, f"tools.{call.name}.constraints")

        if tool_rules.get("require_approval"):
            return Decision(
                Effect.REQUIRE_APPROVAL,
                f"'{call.name}' requires human approval",
                f"tools.{call.name}.require_approval",
            )
        if risk in global_rules.get("require_approval_for_risk", []):
            return Decision(
                Effect.REQUIRE_APPROVAL,
                f"'{call.name}' is a {risk}-risk tool and requires human approval",
                "global.require_approval_for_risk",
            )
        return Decision(Effect.ALLOW, "allowed", "default")
