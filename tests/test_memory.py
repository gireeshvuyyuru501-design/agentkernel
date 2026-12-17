from __future__ import annotations

import pytest
from helpers import assert_valid_transcript

from agentkernel.memory import ConversationMemory, LongTermMemory, estimate_tokens
from agentkernel.types import Message, ToolCall


def tool_turn(i: int, size: int = 400) -> list[Message]:
    call = ToolCall(f"c{i}", "calculator", {"expression": str(i)})
    return [
        Message("assistant", "thinking " + "x" * size, [call]),
        Message("tool", "result " + "y" * size, tool_call_id=f"c{i}", name="calculator"),
    ]


def filled(max_tokens: int, turns: int = 20, **kw) -> ConversationMemory:
    mem = ConversationMemory(max_tokens=max_tokens, **kw)
    mem.add(Message("user", "THE TASK"))
    for i in range(turns):
        for m in tool_turn(i):
            mem.add(m)
    return mem


def test_nothing_is_trimmed_when_it_fits():
    mem = filled(max_tokens=100_000, turns=3)
    assert mem.window() == mem.messages


def test_empty_conversation():
    assert ConversationMemory().window() == []


def test_trimming_keeps_task_and_most_recent_turns():
    mem = filled(max_tokens=1500)
    window = mem.window()
    assert window[0].content == "THE TASK"
    assert "trimmed" in window[1].content
    assert window[-1].tool_call_id == "c19"
    assert len(window) < len(mem.messages)


def test_tool_call_pairs_are_never_split():
    for budget in (300, 700, 1200, 2500, 5000):
        window = filled(max_tokens=budget).window()
        assert_valid_transcript([m for m in window if "runtime note" not in m.content])


def test_window_fits_the_budget_roughly():
    mem = filled(max_tokens=2000)
    used = sum(estimate_tokens(m.content) + 4 for m in mem.window())
    assert used <= 2000 + 400  # one unit of slack: the newest unit is always kept


def test_newest_unit_is_kept_even_if_it_alone_exceeds_the_budget():
    mem = ConversationMemory(max_tokens=10)
    mem.add(Message("user", "task"))
    for m in tool_turn(1, size=2000):
        mem.add(m)
    assert mem.window()[-1].role == "tool"


def test_custom_summarizer_replaces_the_default_note():
    seen = []
    mem = filled(max_tokens=1500, summarizer=lambda dropped: seen.append(len(dropped)) or "SUMMARY")
    window = mem.window()
    assert window[1].content == "SUMMARY" and seen and seen[0] > 0


def test_parallel_tool_calls_stay_together():
    mem = ConversationMemory(max_tokens=150)
    mem.add(Message("user", "task"))
    calls = [ToolCall(f"p{i}", "t", {}) for i in range(3)]
    mem.add(Message("assistant", "old", [ToolCall("old", "t", {})]))
    mem.add(Message("tool", "z" * 800, tool_call_id="old", name="t"))
    mem.add(Message("assistant", "now", calls))
    for c in calls:
        mem.add(Message("tool", "ok", tool_call_id=c.id, name="t"))
    window = mem.window()
    assert [m.tool_call_id for m in window if m.role == "tool"] == ["p0", "p1", "p2"]
    assert_valid_transcript([m for m in window if "runtime note" not in m.content])


# --- long-term memory ---------------------------------------------------------


@pytest.fixture()
def mem():
    m = LongTermMemory()
    yield m
    m.close()


def test_search_ranks_the_relevant_note_first(mem):
    mem.add("u", "The quarterly report is due on Friday")
    mem.add("u", "Alice prefers green tea over coffee")
    mem.add("u", "The server runs Ubuntu 22.04 with Postgres")
    hits = mem.search("u", "what tea does alice like", k=3)
    assert hits and "green tea" in hits[0].text
    assert hits[0].score > 0 and all(h.score > 0 for h in hits)


def test_rarer_terms_outweigh_common_ones(mem):
    mem.add("u", "report report report report weekly")
    mem.add("u", "kubernetes report")
    assert "kubernetes" in mem.search("u", "kubernetes report", k=1)[0].text


def test_tags_are_searchable(mem):
    mem.add("u", "remember this", tags=["birthday"])
    assert mem.search("u", "birthday")


def test_namespaces_are_isolated(mem):
    mem.add("alice", "alice's api rotation schedule is monthly")
    assert mem.search("bob", "api rotation schedule") == []
    assert mem.count("alice") == 1 and mem.count("bob") == 0


def test_delete_is_scoped_to_the_namespace(mem):
    mid = mem.add("alice", "keep me")
    assert mem.delete("bob", mid) is False
    assert mem.count("alice") == 1
    assert mem.delete("alice", mid) is True
    assert mem.count("alice") == 0


def test_empty_and_stopword_queries_return_nothing(mem):
    mem.add("u", "something")
    assert mem.search("u", "") == [] and mem.search("u", "the of and") == []
    assert mem.search("u", "nomatchwordhere") == []


def test_empty_text_rejected(mem):
    with pytest.raises(ValueError):
        mem.add("u", "   ")


def test_k_limits_results(mem):
    for i in range(6):
        mem.add("u", f"note {i} about apples")
    assert len(mem.search("u", "apples", k=2)) == 2


def test_sql_injection_attempts_are_inert(mem):
    mem.add("u'; DROP TABLE memories;--", "x marks the spot")
    assert mem.search("u'; DROP TABLE memories;--", "spot")
    assert mem.count("u'; DROP TABLE memories;--") == 1
    assert mem.search("u", "x') OR 1=1 --") == []


def test_persistence_across_instances(tmp_path):
    path = tmp_path / "m.db"
    first = LongTermMemory(path)
    first.add("u", "persistent fact about saturn")
    first.close()
    second = LongTermMemory(path)
    assert "saturn" in second.search("u", "saturn")[0].text
    second.close()
