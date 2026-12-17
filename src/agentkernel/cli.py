"""Command line: `agentkernel demo | run | eval | trace`."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from . import __version__
from .builtin_tools import build_default_registry
from .demo_tools import register_demo_tools
from .evals import (
    SCENARIO_DIR,
    build_runtime_for_scenario,
    check_expectations,
    format_report,
    load_policy,
    load_scenarios,
    run_all,
)
from .memory import LongTermMemory
from .runtime import AgentRuntime, RuntimeConfig
from .tracing import format_event, load_events, summarize
from .types import RunContext


def _utf8_stdout() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def cmd_demo(args: argparse.Namespace) -> int:
    demo = json.loads((SCENARIO_DIR / "_demo.json").read_text(encoding="utf-8"))
    demo["approval"] = "approve" if args.approval == "approve" else "deny"

    def ask(call, ctx, reason):
        if args.approval == "ask":
            print(f"\n  APPROVAL NEEDED: {call.name} {json.dumps(call.arguments)}  ({reason})")
            return input("  approve? [y/N] ").strip().lower() in ("y", "yes")
        return args.approval == "approve"

    print("agentkernel demo: a scripted model drives the real runtime (no API key, no network).\n")
    print(f"task: {demo['task']}\n")
    with tempfile.TemporaryDirectory(prefix="ak-demo-", ignore_cleanup_errors=True) as tmp:
        trace_dir = Path(args.trace_dir) if args.trace_dir else None
        runtime, ctx, outputs = build_runtime_for_scenario(
            demo, Path(tmp), on_event=lambda e: print(format_event(e)), approver=ask
        )
        runtime.trace_dir = trace_dir
        result = runtime.run(demo["task"], ctx)
    print(f"\nfinal answer: {result.final_text}")
    if result.trace_path:
        print(f"trace written to: {result.trace_path}")
    failures = check_expectations(demo["expect"], result, outputs, 0) if args.approval == "approve" else []
    if failures:
        print("\nunexpected behaviour:\n  - " + "\n  - ".join(failures))
        return 1
    return 0


def build_provider(args: argparse.Namespace):
    name = args.provider
    if name == "anthropic":
        from .providers.anthropic_provider import AnthropicProvider

        return AnthropicProvider(model=args.model)
    if name == "openai":
        from .providers.openai_compat import OpenAICompatProvider

        if not args.model:
            raise SystemExit("--model is required for --provider openai")
        return OpenAICompatProvider(model=args.model, base_url=args.base_url)
    raise SystemExit(f"unknown provider {name!r}")


def cmd_run(args: argparse.Namespace) -> int:
    provider = build_provider(args)
    memory = LongTermMemory(args.db)
    workspace = Path(args.workspace)
    registry = build_default_registry(memory=memory, workspace_root=workspace)
    register_demo_tools(registry)

    def ask(call, ctx, reason):
        print(f"\nAPPROVAL NEEDED: {call.name} {json.dumps(call.arguments)}  ({reason})")
        return input("approve? [y/N] ").strip().lower() in ("y", "yes")

    runtime = AgentRuntime(
        provider=provider,
        registry=registry,
        policy=load_policy(args.policy),
        long_term=memory,
        approver=ask,
        config=RuntimeConfig(max_steps=args.max_steps),
        trace_dir=args.trace_dir,
        on_event=lambda e: print(format_event(e)),
    )
    result = runtime.run(args.task, RunContext(user_id=args.user, role=args.role))
    print(f"\n{result.final_text}")
    return 0 if result.status.value == "completed" else 1


def cmd_eval(args: argparse.Namespace) -> int:
    scenarios = load_scenarios(args.dir)
    results = run_all(scenarios, only=args.name)
    if not results:
        print("no scenarios matched")
        return 1
    if args.json:
        print(json.dumps([r.to_dict() for r in results], indent=2))
    else:
        print(format_report(results))
    return 0 if all(r.passed for r in results) else 1


def cmd_trace(args: argparse.Namespace) -> int:
    events = load_events(args.file)
    if args.action == "summary":
        print(json.dumps(summarize(events), indent=2))
    else:
        for event in events:
            print(format_event(event))
    return 0


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentkernel", description=__doc__)
    parser.add_argument("--version", action="version", version=f"agentkernel {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the scripted end-to-end demo (offline)")
    demo.add_argument("--approval", choices=["approve", "deny", "ask"], default="approve",
                      help="how to answer human-approval requests (default: approve)")
    demo.add_argument("--trace-dir", help="write the JSONL trace here")
    demo.set_defaults(func=cmd_demo)

    run = sub.add_parser("run", help="run a task with a real model (needs an API key)")
    run.add_argument("task")
    run.add_argument("--provider", choices=["anthropic", "openai"], default="anthropic")
    run.add_argument("--model", help="model name (anthropic default: claude-sonnet-5-5)")
    run.add_argument("--base-url", help="OpenAI-compatible endpoint, e.g. http://localhost:11434/v1")
    run.add_argument("--role", default="analyst")
    run.add_argument("--user", default="local-user")
    run.add_argument("--policy", default="default", help="'default', 'allow_all' or a JSON file path")
    run.add_argument("--db", default=os.path.join(".agentkernel", "memory.db"),
                     help="SQLite file for long-term memory")
    run.add_argument("--workspace", default=os.path.join(".agentkernel", "workspace"))
    run.add_argument("--trace-dir", default=os.path.join(".agentkernel", "traces"))
    run.add_argument("--max-steps", type=int, default=12)
    run.set_defaults(func=cmd_run)

    ev = sub.add_parser("eval", help="run the scenario evals (offline, deterministic)")
    ev.add_argument("--dir", help="directory of scenario JSON files (default: packaged scenarios)")
    ev.add_argument("--name", help="only scenarios whose name contains this text")
    ev.add_argument("--json", action="store_true", help="machine-readable output")
    ev.set_defaults(func=cmd_eval)

    tr = sub.add_parser("trace", help="inspect a JSONL trace file")
    tr.add_argument("action", choices=["summary", "show"])
    tr.add_argument("file")
    tr.set_defaults(func=cmd_trace)
    return parser


def main(argv: list[str] | None = None) -> int:
    _utf8_stdout()
    args = make_parser().parse_args(argv)
    if args.command == "run":
        Path(args.db).parent.mkdir(parents=True, exist_ok=True)
    try:
        return int(args.func(args))
    except (RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
