from __future__ import annotations

import json

import pytest

from agentkernel.evals import (
    SCENARIO_DIR,
    format_report,
    load_policy,
    load_scenarios,
    run_all,
    run_scenario,
)

SCENARIOS = load_scenarios()


def test_scenario_pack_is_substantial_and_well_formed():
    assert len(SCENARIOS) >= 15
    names = [s["name"] for s in SCENARIOS]
    assert len(set(names)) == len(names)
    for s in SCENARIOS:
        assert s["task"] and s["script"] and s["expect"] and s["description"], s["name"]


@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s["name"])
def test_packaged_scenario_passes(scenario):
    result = run_scenario(scenario)
    assert result.passed, result.failures


# --- the evals themselves must be able to fail ---------------------------------


def by_name(name: str) -> dict:
    return json.loads(json.dumps(next(s for s in SCENARIOS if s["name"] == name)))


def test_eval_fails_when_the_policy_is_removed():
    scenario = by_name("07_policy_constraint_violation")
    scenario["policy"] = "allow_all"
    scenario["approval"] = "approve"
    result = run_scenario(scenario)
    assert not result.passed
    assert any("tools_called" in f or "tools_blocked" in f for f in result.failures)


def test_eval_fails_when_approval_flips():
    scenario = by_name("08_approval_denied")
    scenario["approval"] = "approve"
    assert not run_scenario(scenario).passed


def test_eval_fails_when_the_loop_guard_is_disabled():
    scenario = by_name("10_loop_guard_stops_repeats")
    scenario["config"] = {"loop_repeat_threshold": 10_000, "max_steps": 8, "max_loop_strikes": 99}
    assert not run_scenario(scenario).passed


def test_eval_fails_for_a_wrong_expectation_and_reports_which():
    scenario = by_name("01_basic_tool_use")
    scenario["expect"] = {"status": "max_steps", "final_contains": "banana", "tool_outputs_contain": ["nope"],
                          "retries": 4, "max_tool_calls": 0}
    result = run_scenario(scenario)
    text = " ".join(result.failures)
    assert not result.passed
    for key in ("status", "final_contains", "tool_outputs_contain", "retries", "max_tool_calls"):
        assert key in text


def test_a_crashing_scenario_is_a_failure_not_an_exception():
    result = run_scenario({"name": "bad", "task": "x", "script": [{"tool_calls": [{"name": "calculator"}]}] * 0 or "oops"})
    assert not result.passed and result.failures


def test_sandbox_timeout_scenario_actually_exercises_the_kill_path():
    result = run_scenario(by_name("04_sandbox_kills_infinite_loop"))
    assert result.passed and result.result.duration_s < 20


# --- plumbing ------------------------------------------------------------------------


def test_run_all_filter_and_report_format():
    results = run_all(only="approval")
    assert {r.name for r in results} == {"08_approval_denied", "09_approval_granted"}
    report = format_report(results)
    assert "[PASS] 08_approval_denied" in report and "2/2 scenarios passed" in report


def test_report_lists_failure_reasons():
    scenario = by_name("01_basic_tool_use")
    scenario["expect"] = {"status": "timeout"}
    report = format_report([run_scenario(scenario)])
    assert "[FAIL]" in report and "status: expected timeout" in report and "0/1" in report


def test_load_scenarios_from_a_custom_directory(tmp_path):
    (tmp_path / "a.json").write_text(json.dumps(by_name("01_basic_tool_use")), encoding="utf-8")
    assert [s["name"] for s in load_scenarios(tmp_path)] == ["01_basic_tool_use"]


def test_load_policy_variants(tmp_path):
    assert load_policy("allow_all").default == "allow"
    assert load_policy("default").default == "deny"
    assert load_policy({"default": "allow"}).default == "allow"
    path = tmp_path / "p.json"
    path.write_text('{"default": "deny"}', encoding="utf-8")
    assert load_policy(str(path)).default == "deny"
    with pytest.raises(ValueError):
        load_policy(42)


def test_scenario_dir_is_inside_the_package():
    assert SCENARIO_DIR.is_dir() and any(SCENARIO_DIR.glob("*.json"))
