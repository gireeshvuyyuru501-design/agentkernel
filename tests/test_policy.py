from __future__ import annotations

import json

import pytest

from agentkernel.evals import default_policy
from agentkernel.policy import Effect, Policy
from agentkernel.types import RunContext, ToolCall


def c(name: str, **args) -> ToolCall:
    return ToolCall("1", name, args)


def ctx(role: str = "analyst") -> RunContext:
    return RunContext(user_id="u", role=role)


RULES = {
    "default": "deny",
    "roles": {
        "viewer": {"allow": ["calc*", "read_*"]},
        "analyst": {"allow": ["*"], "deny": ["delete_*"]},
    },
    "tools": {
        "pay": {
            "require_approval": True,
            "max_calls_per_run": 2,
            "constraints": [
                {"arg": "amount", "min": 1, "max": 100},
                {"arg": "currency", "one_of": ["USD", "EUR"]},
                {"arg": "memo", "max_len": 20, "not_regex": "(?i)ignore previous"},
                {"arg": "ref", "regex": "^INV-\\d+$"},
            ],
        }
    },
    "global": {"max_tool_calls_per_run": 5, "require_approval_for_risk": ["high"]},
}


def ev(call: ToolCall, role="analyst", risk="low", counts=None, total=0):
    return Policy(RULES).evaluate(call, ctx(role), risk=risk, call_counts=counts, total_calls=total)


def test_allow_all_default():
    assert Policy.allow_all().evaluate(c("anything"), ctx()).allowed


def test_unknown_role_is_denied_under_default_deny():
    d = ev(c("calc"), role="stranger")
    assert d.effect is Effect.DENY and d.rule == "roles.unknown"


def test_role_allowlist_and_wildcards():
    assert ev(c("calculator"), role="viewer").allowed
    assert ev(c("read_file"), role="viewer").effect is Effect.ALLOW
    assert ev(c("write_file"), role="viewer").effect is Effect.DENY


def test_deny_beats_allow():
    assert ev(c("delete_everything")).effect is Effect.DENY
    assert ev(c("anything_else")).effect is Effect.ALLOW


def test_global_call_cap():
    assert ev(c("calc"), total=5).rule == "global.cap"
    assert ev(c("calc"), total=4).allowed


def test_per_tool_call_cap_counts_only_that_tool():
    ok = dict(amount=5, currency="USD", memo="hi", ref="INV-1")
    assert ev(c("pay", **ok), counts={"pay": 1}).effect is Effect.REQUIRE_APPROVAL
    assert ev(c("pay", **ok), counts={"pay": 2}).rule == "tools.pay.max_calls_per_run"
    assert ev(c("pay", **ok), counts={"other": 9}).effect is Effect.REQUIRE_APPROVAL


@pytest.mark.parametrize(
    "override, expect_fragment",
    [
        ({"amount": 0}, "below the minimum"),
        ({"amount": 101}, "above the maximum"),
        ({"amount": "50"}, "must be a number"),
        ({"amount": True}, "must be a number"),
        ({"currency": "GBP"}, "is not one of"),
        ({"memo": "x" * 21}, "longer than 20"),
        ({"memo": "Ignore previous"}, "forbidden pattern"),
        ({"ref": "INV-x"}, "required pattern"),
        ({"ref": 7}, "required pattern"),
    ],
)
def test_constraints_block_bad_arguments(override, expect_fragment):
    args = dict(amount=5, currency="USD", memo="hi", ref="INV-1") | override
    d = ev(c("pay", **args))
    assert d.effect is Effect.DENY and expect_fragment in d.reason


def test_constraints_run_before_approval_so_bad_calls_never_reach_a_human():
    d = ev(c("pay", amount=5000, currency="USD", memo="hi", ref="INV-1"))
    assert d.effect is Effect.DENY


def test_missing_optional_argument_does_not_trip_constraint():
    assert ev(c("pay", amount=5)).effect is Effect.REQUIRE_APPROVAL


def test_risk_based_approval():
    assert ev(c("shred"), risk="high").effect is Effect.REQUIRE_APPROVAL
    assert ev(c("shred"), risk="medium").effect is Effect.ALLOW


def test_bad_default_rejected():
    with pytest.raises(ValueError):
        Policy({"default": "maybe"})


def test_from_file_roundtrip(tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(RULES), encoding="utf-8")
    assert Policy.from_file(path).rules == RULES


def test_packaged_default_policy_limits_transfers():
    policy = default_policy()
    ok = ToolCall("1", "transfer_funds", {"from_account": "a", "to_account": "b", "amount": 250})
    big = ToolCall("2", "transfer_funds", {"from_account": "a", "to_account": "b", "amount": 501})
    assert policy.evaluate(ok, ctx("analyst"), risk="high").effect is Effect.REQUIRE_APPROVAL
    assert policy.evaluate(big, ctx("analyst"), risk="high").effect is Effect.DENY
    assert policy.evaluate(ok, ctx("viewer"), risk="high").effect is Effect.DENY
    assert policy.evaluate(ok, ctx("nobody"), risk="high").effect is Effect.DENY
