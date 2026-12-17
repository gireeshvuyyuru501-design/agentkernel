# Architecture

agentkernel is organised around one idea: **the model proposes, deterministic code disposes.** Everything
the model asks for is a request that passes through code whose behaviour does not depend on what the model
wrote in prose.

## Modules

| Module | Responsibility |
|---|---|
| `runtime.py` | The loop: budgets, provider retries, policy, approval, loop guard, execution, tracing. |
| `policy.py` | Pure function `(call, role, risk, counters) -> allow / deny / require_approval`. No I/O. |
| `tools.py` | `ToolRegistry`; builds a pydantic model from each function signature, validates arguments, runs the tool with a timeout, turns every failure into an error string for the model. |
| `builtin_tools.py` | Calculator (AST arithmetic, never `eval`), `run_python`, memory tools, jailed per-user file tools. |
| `sandbox.py`, `_sandbox_runner.py` | Subprocess sandbox and the trusted launcher that runs inside the child. Optional Docker backend. |
| `memory.py` | `ConversationMemory` (context windowing) and `LongTermMemory` (SQLite + BM25). |
| `tracing.py` | Event emitter, redaction, JSONL persistence, summaries. |
| `providers/` | `Provider` protocol (one method, `complete`) and adapters. The runtime never imports an SDK. |
| `evals.py` | Scenario loader and runner; scenarios are JSON in `data/scenarios/`. |
| `cli.py`, `server.py` | Entry points. The server is optional and needs the `server` extra. |

## The run loop

Per step: check wall-clock, step and token budgets, then call the model (retrying transient provider
errors with exponential backoff). If the reply has no tool calls, the run is complete. Otherwise, for
**every** tool call in the reply, in order:

1. **Global tool-call cap** for the run.
2. **Policy.** `deny` returns an error to the model and counts toward the consecutive-error budget.
   `require_approval` calls the approver; no approver, or a "no", is a denial.
3. **Loop guard.** The same call three times in a row, or an A-B-A-B alternation, is not executed; the model
   gets a warning instead. The second warning stops the run with `loop_detected`.
4. **Execute.** Arguments are validated against the schema, the tool runs under its timeout, output is
   truncated to a fixed size, and the result goes back to the model as a `tool` message.

Invariants worth stating, because provider APIs enforce them and agents break when they are violated:

- Every tool call gets exactly one tool result, including blocked, denied and skipped calls.
- When the context is trimmed, an assistant message with tool calls and the results that answer it are kept
  or dropped as one unit, and the original task message is always kept.
- A run always ends in a `RunStatus` and a closed trace. Provider failures, tool exceptions and hanging
  tools do not escape as exceptions.

Statuses: `completed`, `max_steps`, `budget_exceeded`, `timeout`, `loop_detected`, `too_many_errors`,
`provider_error`.

## Policy

Rules are plain JSON (`data/policies/default.json` is an example) with this evaluation order, first match wins:

1. global call cap
2. role allow / deny lists with `fnmatch` wildcards (deny wins; an unknown role falls to `default`)
3. per-tool call cap (counts only calls that actually executed)
4. argument constraints: `min`, `max`, `one_of`, `max_len`, `regex`, `not_regex`
5. `require_approval`, or `require_approval_for_risk`

Constraints run before approval, so a call that can never be allowed never reaches a human reviewer.

## Threat model

The agent is assumed to be steerable by untrusted text: user input, retrieved documents, tool output,
stored memories. The system prompt says tool output is data and not instructions, but the design does not
depend on the model obeying that.

| Threat | What stops it | What does not |
|---|---|---|
| Prompt-injected tool call (for example "transfer 9,000 USD") | Policy constraints and approval are decided in code. Scenario `17_injected_instruction_hits_policy` makes the scripted model obey an injected instruction and shows the call is still blocked. | Anything the policy allows. Policy quality is the ceiling. |
| Model-written code reading files, using the network, or spawning processes | AST gate, import allow-list, restricted builtins, stripped module proxies, no inherited environment, working directory in a temp dir. | A determined attacker with a new Python-level escape. Use Docker or a VM for hostile code. |
| Runaway code (infinite loop, memory bomb, output flood) | Wall-clock kill, output cap with kill, POSIX CPU / address-space / file-size limits. | Memory and CPU exhaustion on Windows beyond the wall-clock window. |
| Path traversal and symlinks in file tools | Resolved paths must stay inside a per-user directory. | Nothing known; covered by tests including a symlink escape. |
| Cross-tenant memory or file access | Every memory query and every workspace path is scoped by `ctx.user_id` (sanitised for paths). | Callers who pass the wrong `user_id`. |
| Agent stuck in a loop or burning budget | Loop guard, step / tool / token / wall-clock / consecutive-error budgets. | Slow, expensive but non-repeating behaviour within the budgets. |
| Secrets in logs | Regex redaction of API keys, bearer tokens, `password=` style pairs and emails in traces. | Secrets that do not match a pattern. |

### Sandbox layers

1. **Static gate** (`check_code`): rejects imports outside the allow-list (exact module names), `open`,
   `eval`, `exec`, `getattr` and friends, any attribute starting with `_`, frame and generator internals,
   and `.format` / `.format_map` (which can read attributes through the format mini-language).
2. **Child process** (`python -I -X utf8`, temp working directory, empty environment, stdin closed).
3. **Inside the child:** reduced builtins and an import hook that returns *proxies* containing only a
   module's public, non-module attributes. This matters: without it, `statistics.sys.modules["os"]` and
   `json.codecs.open(...)` pass the static gate and work. Both are covered by tests.
4. **Limits:** wall-clock kill, bounded stdout/stderr readers that kill the process on overflow, and on POSIX
   `RLIMIT_CPU`, `RLIMIT_AS`, `RLIMIT_FSIZE`, `RLIMIT_CORE`.

## Extending

- **New tool:** decorate a function with `@registry.tool(risk="medium")`. Type hints become the schema; a
  `ctx: RunContext` parameter is injected and hidden from the model.
- **New provider:** implement `complete(messages, tools, system, max_tokens) -> ProviderResponse` and raise
  `ProviderError(transient=...)`. Nothing else in the runtime changes.
- **New sandbox backend:** anything with `run(code, timeout_s) -> SandboxResult`.
- **New scenario:** drop a JSON file in `data/scenarios/` (see the docstring in `evals.py` for fields).

## Testing approach

- Unit tests per module, including adversarial inputs (sandbox escapes, traversal, SQL-looking namespaces).
- Integration tests drive the real runtime with a scripted model and assert on the transcript the model
  would have seen, since providers reject malformed transcripts.
- The scenario evals double as regression tests, and `tests/test_evals.py` proves they can fail: it removes
  the policy, flips approval, or disables the loop guard and asserts the matching scenario goes red.
- Adapter tests use fake clients, so they check message translation and error classification but say
  nothing about live API behaviour.
