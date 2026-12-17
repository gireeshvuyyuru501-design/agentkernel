# agentkernel

A small agent runtime in Python: the loop that sits between a language model and the tools it can call.
It handles tool calling, sandboxed code execution, memory, a deterministic policy layer with
human-in-the-loop approval, tracing, and a scenario eval harness.

> **Status: a personal engineering project.** It has no users and has never run in production.
> I built it to work through the runtime problems that agent products hit: runaway loops, unsafe tool
> calls, lost context, silent failures. The scope and the limits are spelled out below.

## What it does

| Concern | How it is handled | Where |
|---|---|---|
| Tool calling | Plain Python functions become tools; pydantic builds the JSON schema and validates every call. Bad arguments go back to the model as errors, not exceptions. | `tools.py` |
| Safety policy | A deterministic rule engine decides allow / deny / needs-approval for every call, from role, tool, arguments and per-run counters. The model's text is never consulted. | `policy.py` |
| Human approval | Calls the policy marks as sensitive go to an `approver` callback. No approver means deny. | `runtime.py` |
| Code execution | Model-written Python runs in a separate process behind an AST gate, an import allow-list, wall-clock and output caps, and POSIX resource limits. An optional Docker backend is included (experimental). | `sandbox.py` |
| Loops and budgets | Step, tool-call, token and wall-clock budgets. Identical repeated calls and A-B-A-B ping-pong are warned about, then stopped. Consecutive failures stop the run. | `runtime.py` |
| Provider failures | Transient errors (rate limit, 5xx, timeout) retry with exponential backoff; permanent errors end the run cleanly. | `runtime.py` |
| Memory | Short-term: token-budget windowing that never splits a tool call from its result. Long-term: SQLite with BM25 keyword search, isolated per user. | `memory.py` |
| Tracing | JSONL event log per run, with secret and email redaction and a summary command. | `tracing.py` |
| Evals | 20 JSON scenarios run the real runtime against a scripted model and check what ran, what was blocked, and how the run ended. | `evals.py`, `data/scenarios/` |
| Providers | Scripted (offline), Anthropic Messages API, and any OpenAI-compatible endpoint (OpenAI, Ollama, vLLM). | `providers/` |

## Run it (Windows + VS Code)

Needs Python 3.10 or newer (check with `py --version`).

1. Extract the zip and open the `agentkernel` folder in VS Code (File > Open Folder).
2. Open a terminal (Ctrl+`) and run:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
pytest
agentkernel demo
agentkernel eval
```

If PowerShell refuses to activate the venv, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first,
or use `.venv\Scripts\activate.bat` from a Command Prompt. In VS Code, pick the interpreter with
Ctrl+Shift+P > "Python: Select Interpreter" > `.venv`.

macOS or Linux: `python3 -m venv .venv && source .venv/bin/activate`, then the same `pip install` and commands.

`agentkernel demo` needs no API key and no network. A scripted model drives the real runtime through a
five-step workflow: save a memory, compute statistics in the sandbox, attempt a 2,500 USD transfer that
policy blocks, then a 250 USD transfer that needs approval and gets it. Every decision is printed, and
`--trace-dir traces` also writes the JSONL trace for `agentkernel trace summary <file>`.

## Using a real model

```bash
pip install -e ".[anthropic]"          # or ".[openai]"
export ANTHROPIC_API_KEY=...           # PowerShell: $env:ANTHROPIC_API_KEY="..."
agentkernel run "What is 12.5 * 4 / 3? Use the calculator." --role analyst
# local model through Ollama:
agentkernel run "..." --provider openai --model llama3.1 --base-url http://localhost:11434/v1
```

## Use it as a library

```python
from agentkernel import AgentRuntime, Policy, RunContext, ToolRegistry
from agentkernel.providers.anthropic_provider import AnthropicProvider

registry = ToolRegistry()

@registry.tool(risk="high")
def refund_order(order_id: str, amount: float) -> str:
    """Refund a customer order."""
    ...

policy = Policy({
    "default": "deny",
    "roles": {"support": {"allow": ["refund_order"]}},
    "tools": {"refund_order": {"require_approval": True,
                               "constraints": [{"arg": "amount", "max": 100}]}},
})
runtime = AgentRuntime(AnthropicProvider(), registry, policy,
                       approver=lambda call, ctx, reason: input(f"{reason}. ok? ") == "y")
result = runtime.run("Refund order A-17", RunContext(user_id="agent-7", role="support"))
```

A runnable offline version is in `examples/quickstart.py`.

## How a call flows

```
model reply ──> tool call ──> policy ──deny──────────────> error returned to the model
                                 │
                                 ├─ needs approval ──> approver ──no──> error returned to the model
                                 │                        │yes
                                 ▼                        ▼
                             loop guard ──repeat──> warning (2nd strike stops the run)
                                 │
                                 ▼
                          execute (validated args, timeout, output cap) ──> result back to the model
```

More detail, including the threat model and extension points, is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Limits you should know about

- **The sandbox is defense in depth, not a security boundary.** It stops accidents and casual abuse, and
  I closed the escapes I found while testing it (for example reaching `os` through `statistics.sys`). A
  determined attacker should be assumed able to get further. For untrusted multi-tenant code, use the
  Docker backend or a VM and keep the policy layer in front.
- **Windows has no CPU or memory limits for sandboxed code** (the `resource` module is POSIX-only). Only the
  wall-clock kill and the output cap apply there.
- **Evals test the runtime, not a language model.** Scenarios use a scripted model, so they show that
  policy, sandbox, budgets, retries and memory behave correctly. They say nothing about answer quality.
- **The Anthropic and OpenAI-compatible adapters are tested against fake clients only.** I have not run
  them against the live APIs in this repository's test suite.
- Tool timeouts for ordinary tools abandon the worker thread (Python cannot kill a thread). Anything that
  can hang on untrusted input must enforce its own limit, as the sandbox does.
- Long-term memory is keyword search (BM25), not embeddings. Redaction in traces is regex-based and
  best effort.
- Not implemented: an MCP client, streaming, async execution, parallel tool execution, a persistent run
  store, and a real approval UI (the HTTP server denies anything that needs approval).

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest                 # unit and integration tests, including sandbox escape attempts
agentkernel eval       # the scenario evals
```

The test suite covers every module. Beyond the happy paths it checks sandbox escape attempts, path
traversal and symlinks, tenant isolation of memory and files, loop detection, retry and budget behaviour,
and transcript validity under context trimming. A few tests that need POSIX resource limits are skipped
on Windows. CI (GitHub Actions) runs Ubuntu and Windows on Python 3.10, 3.11 and 3.12.

Layout:

```
src/agentkernel/   runtime.py policy.py tools.py sandbox.py memory.py tracing.py evals.py cli.py server.py
                   providers/ (scripted, anthropic, openai_compat)   data/ (default policy, scenarios)
tests/             one module per source module, plus CLI, server and example tests
examples/          quickstart.py
docs/              ARCHITECTURE.md
```

Optional HTTP API: `pip install -e ".[server]"` then `uvicorn agentkernel.server:create_app --factory`.

## License

MIT. See [LICENSE](LICENSE).
