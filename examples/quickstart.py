"""Minimal end-to-end example: custom tool + policy + approval + tracing, with no API key.

Run:  python examples/quickstart.py

To use a real model instead of the scripted one, replace `ScriptedProvider(...)` with
`AnthropicProvider()` (set ANTHROPIC_API_KEY) or `OpenAICompatProvider(model=..., base_url=...)`.
"""

from agentkernel import AgentRuntime, Policy, RunContext, RuntimeConfig, ToolRegistry
from agentkernel.providers import ScriptedProvider
from agentkernel.tracing import format_event

registry = ToolRegistry()


@registry.tool(risk="high")
def refund_order(order_id: str, amount: float) -> str:
    """Refund a customer order (simulated)."""
    return f"refunded {amount:.2f} on {order_id}"


@registry.tool()
def lookup_order(order_id: str) -> str:
    """Look up an order (simulated)."""
    return f"{order_id}: total 80.00 USD, shipped"


policy = Policy(
    {
        "default": "deny",
        "roles": {"support": {"allow": ["lookup_order", "refund_order"]}},
        "tools": {
            "refund_order": {
                "require_approval": True,
                "constraints": [{"arg": "amount", "min": 0.01, "max": 100}],
            }
        },
    }
)

# The scripted "model" first tries a 5,000 refund (blocked by policy), then a 50 refund.
provider = ScriptedProvider(
    [
        {"tool_calls": [{"name": "lookup_order", "arguments": {"order_id": "A-17"}}]},
        {"tool_calls": [{"name": "refund_order", "arguments": {"order_id": "A-17", "amount": 5000}}]},
        {"tool_calls": [{"name": "refund_order", "arguments": {"order_id": "A-17", "amount": 50}}]},
        {"text": "Refunded 50.00 on A-17 after approval; the 5,000 refund was blocked by policy."},
    ]
)

runtime = AgentRuntime(
    provider=provider,
    registry=registry,
    policy=policy,
    approver=lambda call, ctx, reason: True,  # replace with a real human-in-the-loop prompt
    config=RuntimeConfig(max_steps=8),
    on_event=lambda event: print(format_event(event)),
)

result = runtime.run("Refund order A-17", RunContext(user_id="agent-7", role="support"))
print("\n" + result.final_text)
