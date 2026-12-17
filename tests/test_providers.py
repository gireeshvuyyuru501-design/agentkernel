from __future__ import annotations

import json
from types import SimpleNamespace as NS

import pytest

from agentkernel.providers.anthropic_provider import (
    DEFAULT_MODEL,
    AnthropicProvider,
    from_anthropic_response,
    is_transient,
    to_anthropic_messages,
    to_anthropic_tools,
)
from agentkernel.providers.base import Provider, ProviderError
from agentkernel.providers.openai_compat import (
    OpenAICompatProvider,
    from_openai_response,
    to_openai_messages,
    to_openai_tools,
)
from agentkernel.providers.scripted import ScriptedProvider
from agentkernel.tools import ToolSpec
from agentkernel.types import Message, ToolCall

SPEC = ToolSpec("calculator", "Do math", {"type": "object", "properties": {"expression": {"type": "string"}}})
CALLS = [ToolCall("t1", "calculator", {"expression": "1+1"}), ToolCall("t2", "calculator", {"expression": "2+2"})]
TRANSCRIPT = [
    Message("user", "do two sums"),
    Message("assistant", "ok", CALLS),
    Message("tool", "2", tool_call_id="t1", name="calculator"),
    Message("tool", "boom", tool_call_id="t2", name="calculator", is_error=True),
]


class HTTPError(Exception):
    def __init__(self, status_code: int):
        super().__init__(f"http {status_code}")
        self.status_code = status_code


# --- anthropic -----------------------------------------------------------------


def test_anthropic_message_translation():
    out = to_anthropic_messages(TRANSCRIPT)
    assert [m["role"] for m in out] == ["user", "assistant", "user"]
    assert out[1]["content"][0] == {"type": "text", "text": "ok"}
    assert out[1]["content"][1] == {"type": "tool_use", "id": "t1", "name": "calculator",
                                    "input": {"expression": "1+1"}}
    results = out[2]["content"]
    assert [b["tool_use_id"] for b in results] == ["t1", "t2"], "tool results must share one user turn"
    assert "is_error" not in results[0] and results[1]["is_error"] is True


def test_anthropic_roles_always_alternate():
    messages = [Message("user", "a"), Message("user", "b"), Message("assistant", "c"), Message("user", "d")]
    roles = [m["role"] for m in to_anthropic_messages(messages)]
    assert roles == ["user", "assistant", "user"]


def test_anthropic_skips_system_and_empty_assistant_messages():
    out = to_anthropic_messages([Message("system", "s"), Message("user", "u"), Message("assistant", "")])
    assert out == [{"role": "user", "content": [{"type": "text", "text": "u"}]}]


def test_anthropic_tools_translation():
    assert to_anthropic_tools([SPEC]) == [
        {"name": "calculator", "description": "Do math", "input_schema": SPEC.input_schema}
    ]


def test_anthropic_response_parsing():
    response = NS(
        content=[NS(type="text", text="hel"), NS(type="text", text="lo"),
                 NS(type="tool_use", id="x1", name="calculator", input={"expression": "3*3"})],
        usage=NS(input_tokens=11, output_tokens=7), stop_reason="tool_use",
    )
    parsed = from_anthropic_response(response)
    assert parsed.text == "hello" and parsed.tool_calls == [ToolCall("x1", "calculator", {"expression": "3*3"})]
    assert (parsed.usage.input_tokens, parsed.usage.output_tokens, parsed.stop_reason) == (11, 7, "tool_use")


class FakeAnthropic:
    def __init__(self, response=None, error=None):
        self.calls = []
        self.messages = self
        self._response, self._error = response, error

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._response


def test_anthropic_provider_request_shape_and_default_model():
    client = FakeAnthropic(NS(content=[NS(type="text", text="hi")], usage=NS(input_tokens=1, output_tokens=1),
                              stop_reason="end_turn"))
    provider = AnthropicProvider(client=client)
    result = provider.complete(TRANSCRIPT, [SPEC], system="be brief", max_tokens=77)
    sent = client.calls[0]
    assert sent["model"] == DEFAULT_MODEL == "claude-sonnet-5-5"
    assert sent["system"] == "be brief" and sent["max_tokens"] == 77 and sent["tools"][0]["name"] == "calculator"
    assert result.text == "hi" and isinstance(provider, Provider)


def test_anthropic_model_can_be_overridden(monkeypatch):
    monkeypatch.setenv("AGENTKERNEL_MODEL", "from-env")
    assert AnthropicProvider(client=FakeAnthropic()).model == "from-env"
    assert AnthropicProvider(model="explicit", client=FakeAnthropic()).model == "explicit"


@pytest.mark.parametrize("status, transient", [(408, True), (409, True), (429, True), (500, True),
                                               (529, True), (400, False), (401, False), (404, False)])
def test_anthropic_error_classification(status, transient):
    provider = AnthropicProvider(client=FakeAnthropic(error=HTTPError(status)))
    with pytest.raises(ProviderError) as info:
        provider.complete(TRANSCRIPT, [SPEC])
    assert info.value.transient is transient


def test_connection_errors_are_transient():
    class APIConnectionError(Exception):
        pass

    assert is_transient(APIConnectionError("reset"))
    assert not is_transient(ValueError("bad"))


def test_anthropic_requires_a_key_when_no_client_is_given(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        AnthropicProvider()


# --- openai-compatible ----------------------------------------------------------


def test_openai_message_translation():
    out = to_openai_messages(TRANSCRIPT, system="sys")
    assert out[0] == {"role": "system", "content": "sys"}
    assistant = out[2]
    assert assistant["content"] == "ok" and len(assistant["tool_calls"]) == 2
    first = assistant["tool_calls"][0]
    assert first["type"] == "function" and first["id"] == "t1"
    assert json.loads(first["function"]["arguments"]) == {"expression": "1+1"}
    assert [(m["role"], m["tool_call_id"]) for m in out[3:]] == [("tool", "t1"), ("tool", "t2")]


def test_openai_assistant_without_text_uses_none_content():
    out = to_openai_messages([Message("assistant", "", CALLS[:1])])
    assert out[0]["content"] is None


def test_openai_tools_translation():
    assert to_openai_tools([SPEC])[0]["function"]["parameters"] == SPEC.input_schema


def _openai_response(content="", tool_calls=None):
    message = NS(content=content, tool_calls=tool_calls)
    return NS(choices=[NS(message=message, finish_reason="tool_calls" if tool_calls else "stop")],
              usage=NS(prompt_tokens=9, completion_tokens=4))


def test_openai_response_parsing():
    raw = NS(id="c1", function=NS(name="calculator", arguments='{"expression": "5*5"}'))
    parsed = from_openai_response(_openai_response("thinking", [raw]))
    assert parsed.text == "thinking" and parsed.tool_calls == [ToolCall("c1", "calculator", {"expression": "5*5"})]
    assert (parsed.usage.input_tokens, parsed.usage.output_tokens) == (9, 4)


def test_openai_malformed_arguments_do_not_crash_the_adapter():
    raw = NS(id="c1", function=NS(name="calculator", arguments="{not json"))
    parsed = from_openai_response(_openai_response("", [raw]))
    assert parsed.tool_calls[0].arguments == {"_unparsed_arguments": "{not json"}


class FakeOpenAI:
    def __init__(self, response=None, error=None):
        self.chat = NS(completions=self)
        self.calls, self._response, self._error = [], response, error

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._error:
            raise self._error
        return self._response


def test_openai_provider_roundtrip_and_errors():
    client = FakeOpenAI(_openai_response("pong"))
    provider = OpenAICompatProvider("llama3", client=client)
    assert provider.complete(TRANSCRIPT, [SPEC], system="s").text == "pong"
    assert client.calls[0]["model"] == "llama3" and client.calls[0]["tools"]
    failing = OpenAICompatProvider("m", client=FakeOpenAI(error=HTTPError(429)))
    with pytest.raises(ProviderError) as info:
        failing.complete(TRANSCRIPT, [])
    assert info.value.transient


def test_openai_requires_a_model():
    with pytest.raises(ValueError):
        OpenAICompatProvider("", client=FakeOpenAI())


# --- scripted ----------------------------------------------------------------------


def test_scripted_provider_runs_out_gracefully_and_can_repeat():
    p = ScriptedProvider([{"text": "one"}])
    assert p.complete([], [], "").text == "one" and p.complete([], [], "").text == "(script finished)"
    r = ScriptedProvider([{"text": "again"}], repeat_last=True)
    assert [r.complete([], [], "").text for _ in range(3)] == ["again"] * 3


def test_scripted_provider_failure_turns():
    p = ScriptedProvider([{"fail": "nope", "transient": True}])
    with pytest.raises(ProviderError) as info:
        p.complete([], [], "")
    assert info.value.transient and str(info.value) == "nope"


def test_scripted_tool_call_ids_are_unique():
    p = ScriptedProvider([{"tool_calls": [{"name": "a"}, {"name": "b"}]}, {"tool_calls": [{"name": "c"}]}])
    ids = [c.id for _ in range(2) for c in p.complete([], [], "").tool_calls]
    assert len(set(ids)) == 3
