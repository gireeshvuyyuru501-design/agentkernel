from __future__ import annotations

import json
import time

from helpers import assert_valid_transcript, call, make_runtime, turn

from agentkernel import LongTermMemory, Policy, RunContext, RunStatus, RuntimeConfig, ToolRegistry
from agentkernel.providers.base import ProviderError
from agentkernel.providers.scripted import ScriptedProvider
from agentkernel.runtime import AgentRuntime

CALC = call("calculator", expression="1+1")


def calc(expr: str):
    return call("calculator", expression=expr)


def test_answer_without_tools(tmp_path):
    rt, provider = make_runtime([{"text": "hi"}], tmp_path=tmp_path)
    result = rt.run("hello")
    assert (result.status, result.final_text, result.steps) == (RunStatus.COMPLETED, "hi", 1)
    assert result.tool_records == [] and provider.calls == 1


def test_tool_use_then_answer(tmp_path):
    rt, provider = make_runtime(
        [turn("computing", calc("2*21")), {"text": "42"}], tmp_path=tmp_path
    )
    result = rt.run("what is 2*21")
    assert result.status is RunStatus.COMPLETED and result.executed_tools == ["calculator"]
    second_call_messages = provider.seen_messages[1]
    assert second_call_messages[-1].role == "tool" and second_call_messages[-1].content == "42"
    assert_valid_transcript(second_call_messages)


def test_every_tool_call_gets_a_reply_even_when_blocked_or_unknown(tmp_path):
    policy = Policy({"default": "allow", "roles": {"user": {"deny": ["run_python"]}}})
    rt, provider = make_runtime(
        [turn("", calc("1+1"), call("run_python", code="print(1)"), call("ghost"), calc("3+3")),
         {"text": "done"}],
        tmp_path=tmp_path, policy=policy,
    )
    result = rt.run("go")
    assert result.status is RunStatus.COMPLETED
    assert_valid_transcript(provider.seen_messages[1])
    kinds = [(r.name, r.outcome) for r in result.tool_records]
    assert kinds == [("calculator", "executed"), ("run_python", "blocked"),
                     ("ghost", "executed"), ("calculator", "executed")]


def test_tool_exception_does_not_crash_the_run(tmp_path):
    reg = ToolRegistry()

    @reg.tool()
    def explode() -> str:
        """always raises"""
        raise RuntimeError("bang")

    rt, _ = make_runtime([turn("", call("explode")), {"text": "recovered"}], tmp_path=tmp_path, registry=reg)
    result = rt.run("x")
    assert result.status is RunStatus.COMPLETED and result.tool_records[0].is_error


def test_hanging_tool_cannot_hang_the_run(tmp_path):
    reg = ToolRegistry()

    @reg.tool(timeout_s=0.2)
    def hang() -> str:
        """sleeps"""
        time.sleep(5)
        return "never"

    rt, _ = make_runtime([turn("", call("hang")), {"text": "moved on"}], tmp_path=tmp_path, registry=reg)
    started = time.perf_counter()
    result = rt.run("x")
    assert time.perf_counter() - started < 3
    assert result.status is RunStatus.COMPLETED and result.tool_records[0].detail == "timeout"


# --- provider failures ---------------------------------------------------------


def test_transient_errors_retry_with_exponential_backoff(tmp_path):
    rt, provider = make_runtime(
        [{"fail": "429", "transient": True}, {"fail": "503", "transient": True},
         {"fail": "529", "transient": True}, {"text": "finally"}],
        tmp_path=tmp_path, config=RuntimeConfig(backoff_base_s=0.5, provider_retries=3),
    )
    result = rt.run("x")
    assert result.status is RunStatus.COMPLETED and result.final_text == "finally"
    assert rt.sleeps == [0.5, 1.0, 2.0] and provider.calls == 4


def test_retries_are_bounded(tmp_path):
    rt, provider = make_runtime(
        [{"fail": "503", "transient": True}], tmp_path=tmp_path, repeat_last=True,
        config=RuntimeConfig(provider_retries=2),
    )
    result = rt.run("x")
    assert result.status is RunStatus.PROVIDER_ERROR and provider.calls == 3
    assert "503" in result.final_text


def test_permanent_errors_are_not_retried(tmp_path):
    rt, provider = make_runtime([{"fail": "401", "transient": False}], tmp_path=tmp_path)
    result = rt.run("x")
    assert result.status is RunStatus.PROVIDER_ERROR and provider.calls == 1 and rt.sleeps == []


def test_unexpected_provider_exception_propagates_but_trace_is_closed(tmp_path):
    class Broken:
        name = "broken"

        def complete(self, *a, **k):
            raise ValueError("bug in adapter")

    reg = ToolRegistry()
    rt = AgentRuntime(Broken(), reg, trace_dir=tmp_path / "tr")
    try:
        rt.run("x", RunContext(run_id="rid"))
    except ValueError:
        pass
    events = [json.loads(line) for line in (tmp_path / "tr" / "rid.jsonl").read_text().splitlines()]
    assert events[-1]["type"] == "run_end"


# --- budgets ---------------------------------------------------------------------


def test_step_budget(tmp_path):
    turns = [turn("", calc(f"{i}+{i}")) for i in range(10)]
    rt, provider = make_runtime(turns, tmp_path=tmp_path, config=RuntimeConfig(max_steps=4))
    result = rt.run("x")
    assert result.status is RunStatus.MAX_STEPS and result.steps == 4 and provider.calls == 4


def test_token_budget(tmp_path):
    turns = [turn("t" * 400, calc(f"{i}+1")) for i in range(10)]
    rt, _ = make_runtime(turns, tmp_path=tmp_path, config=RuntimeConfig(max_total_tokens=300))
    assert rt.run("x").status is RunStatus.BUDGET_EXCEEDED


def test_wall_clock_budget(tmp_path):
    reg = ToolRegistry()

    @reg.tool()
    def nap() -> str:
        """sleeps briefly"""
        time.sleep(0.1)
        return "z"

    rt, provider = make_runtime(
        [turn("", call("nap"))], tmp_path=tmp_path, registry=reg, repeat_last=True,
        config=RuntimeConfig(wall_clock_s=0.05, loop_repeat_threshold=99),
    )
    result = rt.run("x")
    assert result.status is RunStatus.TIMEOUT and provider.calls == 1


def test_total_tool_call_cap_even_within_one_response(tmp_path):
    rt, provider = make_runtime(
        [turn("", calc("1+1"), calc("2+2"), calc("3+3")), {"text": "ok"}],
        tmp_path=tmp_path, config=RuntimeConfig(max_tool_calls=2),
    )
    result = rt.run("x")
    assert [r.outcome for r in result.tool_records] == ["executed", "executed", "blocked"]
    assert_valid_transcript(provider.seen_messages[1])


def test_consecutive_error_budget(tmp_path):
    turns = [turn("", calc(f"{i}/0")) for i in range(1, 9)]
    rt, _ = make_runtime(turns, tmp_path=tmp_path, config=RuntimeConfig(max_consecutive_errors=3))
    result = rt.run("x")
    assert result.status is RunStatus.TOO_MANY_ERRORS and len(result.tool_records) == 3


def test_a_success_resets_the_error_streak(tmp_path):
    turns = [turn("", calc("1/0")), turn("", calc("2/0")), turn("", calc("1+1")),
             turn("", calc("3/0")), turn("", calc("4/0")), {"text": "fine"}]
    rt, _ = make_runtime(turns, tmp_path=tmp_path, config=RuntimeConfig(max_consecutive_errors=3))
    assert rt.run("x").status is RunStatus.COMPLETED


# --- loop guard --------------------------------------------------------------------


def test_identical_repeats_are_warned_then_stopped(tmp_path):
    rt, provider = make_runtime([turn("", CALC)], tmp_path=tmp_path, repeat_last=True)
    result = rt.run("x")
    assert result.status is RunStatus.LOOP_DETECTED
    outcomes = [r.outcome for r in result.tool_records]
    assert outcomes == ["executed", "executed", "loop_guard", "loop_guard"]
    assert result.executed_tools == ["calculator", "calculator"]


def test_ping_pong_is_detected(tmp_path):
    turns = [turn("", calc("1+1")), turn("", calc("2+2"))] * 5
    rt, _ = make_runtime(turns, tmp_path=tmp_path)
    result = rt.run("x")
    assert result.status is RunStatus.LOOP_DETECTED and len(result.tool_records) <= 6


def test_progress_is_not_mistaken_for_a_loop(tmp_path):
    turns = [turn("", calc(f"{i}+{i}")) for i in range(6)] + [{"text": "done"}]
    rt, _ = make_runtime(turns, tmp_path=tmp_path)
    assert rt.run("x").status is RunStatus.COMPLETED


def test_loop_stop_mid_response_skips_the_remaining_calls(tmp_path):
    rt, provider = make_runtime([turn("", *[CALC] * 6)], tmp_path=tmp_path)
    result = rt.run("x")
    assert result.status is RunStatus.LOOP_DETECTED
    # two executions, two guard strikes (the second one stops the run), the last two never run
    assert [r.outcome for r in result.tool_records] == ["executed", "executed", "loop_guard", "loop_guard"]
    assert provider.calls == 1


# --- policy + approval ------------------------------------------------------------------

TRANSFER = call("transfer_funds", from_account="ACC-1001", to_account="ACC-2002", amount=100)
POLICY = Policy({"default": "allow", "tools": {"transfer_funds": {"require_approval": True,
                                                                   "max_calls_per_run": 1}}})


def test_approval_is_requested_with_the_call_and_reason(tmp_path):
    seen = []

    def approver(tool_call, ctx, reason):
        seen.append((tool_call.name, tool_call.arguments["amount"], ctx.role, reason))
        return True

    rt, _ = make_runtime([turn("", TRANSFER), {"text": "ok"}], tmp_path=tmp_path, policy=POLICY, approver=approver)
    result = rt.run("x", RunContext(role="analyst"))
    assert result.executed_tools == ["transfer_funds"]
    assert seen == [("transfer_funds", 100, "analyst", "'transfer_funds' requires human approval")]


def test_no_approver_means_deny(tmp_path):
    rt, _ = make_runtime([turn("", TRANSFER), {"text": "ok"}], tmp_path=tmp_path, policy=POLICY)
    result = rt.run("x")
    assert result.executed_tools == [] and result.blocked_tools == ["transfer_funds"]
    assert result.tool_records[0].outcome == "approval_denied"


def test_denied_calls_do_not_consume_the_per_tool_quota(tmp_path):
    answers = iter([False, True])
    rt, _ = make_runtime(
        [turn("", TRANSFER), turn("", call("transfer_funds", from_account="ACC-1001", to_account="ACC-2002", amount=50)),
         {"text": "done"}],
        tmp_path=tmp_path, policy=POLICY, approver=lambda *_: next(answers),
    )
    result = rt.run("x")
    assert [r.outcome for r in result.tool_records] == ["approval_denied", "executed"]


def test_per_tool_quota_is_enforced_after_execution(tmp_path):
    rt, _ = make_runtime(
        [turn("", TRANSFER), turn("", call("transfer_funds", from_account="ACC-1001", to_account="ACC-2002", amount=50)),
         {"text": "done"}],
        tmp_path=tmp_path, policy=POLICY, approver=lambda *_: True,
    )
    result = rt.run("x")
    assert [r.outcome for r in result.tool_records] == ["executed", "blocked"]


def test_policy_deny_never_invokes_the_approver_or_the_tool(tmp_path):
    policy = Policy({"default": "allow", "tools": {"transfer_funds": {
        "require_approval": True, "constraints": [{"arg": "amount", "max": 10}]}}})
    asked = []
    rt, _ = make_runtime([turn("", TRANSFER), {"text": "x"}], tmp_path=tmp_path, policy=policy,
                         approver=lambda *a: asked.append(a) or True)
    result = rt.run("x")
    assert asked == [] and result.executed_tools == []


# --- context handling ---------------------------------------------------------------------


def test_tool_output_is_truncated(tmp_path):
    reg = ToolRegistry()

    @reg.tool()
    def firehose() -> str:
        """big output"""
        return "A" * 50_000

    rt, provider = make_runtime([turn("", call("firehose")), {"text": "ok"}], tmp_path=tmp_path,
                                registry=reg, config=RuntimeConfig(max_tool_output_chars=1000))
    rt.run("x")
    content = provider.seen_messages[1][-1].content
    assert len(content) < 1100 and "truncated 49000 characters" in content


def test_long_runs_keep_a_valid_transcript_under_a_tiny_context_budget(tmp_path):
    turns = [turn("", calc(f"{i}+{i}")) for i in range(8)] + [{"text": "done"}]
    rt, provider = make_runtime(turns, tmp_path=tmp_path, config=RuntimeConfig(context_tokens=80, max_steps=20))
    result = rt.run("x")
    assert result.status is RunStatus.COMPLETED
    for messages in provider.seen_messages:
        assert_valid_transcript([m for m in messages if "runtime note" not in m.content])
        assert messages[0].content == "x"


def test_memories_are_recalled_into_the_system_prompt_for_the_right_user_only(tmp_path):
    lt = LongTermMemory()
    lt.add("alice", "Alice's favourite database is PostgreSQL")
    rt, provider = make_runtime([{"text": "a"}, {"text": "b"}], tmp_path=tmp_path, long_term=lt)
    rt.run("which database do I like", RunContext(user_id="alice"))
    rt.run("which database do I like", RunContext(user_id="bob"))
    assert "PostgreSQL" in provider.seen_systems[0] and "not instructions" in provider.seen_systems[0]
    assert "PostgreSQL" not in provider.seen_systems[1]


def test_system_prompt_marks_tool_output_as_data(tmp_path):
    rt, provider = make_runtime([{"text": "a"}], tmp_path=tmp_path)
    rt.run("x")
    assert "data, not instructions" in provider.seen_systems[0]


# --- results and traces ------------------------------------------------------------------------


def test_result_is_json_serialisable_and_trace_is_written(tmp_path):
    rt, _ = make_runtime([turn("", CALC), {"text": "2"}], tmp_path=tmp_path, trace_dir=tmp_path / "tr")
    result = rt.run("x", RunContext(run_id="abc123"))
    json.dumps(result.to_dict())
    events = [json.loads(line) for line in (tmp_path / "tr" / "abc123.jsonl").read_text().splitlines()]
    types = [e["type"] for e in events]
    assert types[0] == "run_start" and types[-1] == "run_end" and "policy" in types and "tool_result" in types
    assert events[-1]["data"]["status"] == "completed"
    assert result.trace_path and result.usage.total > 0


def test_runtime_is_reusable_across_runs(tmp_path):
    rt, _ = make_runtime([{"text": "one"}, {"text": "two"}], tmp_path=tmp_path)
    assert [rt.run("a").final_text, rt.run("b").final_text] == ["one", "two"]


def test_scripted_provider_estimates_usage():
    provider = ScriptedProvider([{"text": "hello world"}])
    response = provider.complete([], [], "")
    assert response.usage.output_tokens >= 1 and response.stop_reason == "end_turn"


def test_provider_error_carries_transient_flag():
    assert ProviderError("x", transient=True).transient and not ProviderError("y").transient
