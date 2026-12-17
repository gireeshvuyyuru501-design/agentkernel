"""Optional HTTP API around the runtime (needs the `server` extra).

    uvicorn "agentkernel.server:create_app" --factory

Human-approval requests cannot be answered over a one-shot HTTP call, so the server denies every
action that requires approval. Wire your own approval flow before exposing high-risk tools.
"""

from __future__ import annotations

import os
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .builtin_tools import build_default_registry
from .demo_tools import register_demo_tools
from .evals import load_policy
from .memory import LongTermMemory
from .runtime import AgentRuntime, RuntimeConfig
from .tracing import load_events, summarize
from .types import RunContext


class RunRequest(BaseModel):
    task: str = Field(min_length=1, max_length=4000)
    user_id: str = Field(default="api-user", min_length=1, max_length=64)
    role: str = Field(default="viewer", max_length=32)


class RunResponse(BaseModel):
    run_id: str
    status: str
    final_text: str
    steps: int
    tool_calls: list[dict[str, Any]]
    total_tokens: int


def _default_runtime_factory(trace_dir: Path) -> Callable[[], AgentRuntime]:
    provider_name = os.environ.get("AGENTKERNEL_PROVIDER", "anthropic")
    memory = LongTermMemory(os.environ.get("AGENTKERNEL_DB", ":memory:"))
    workspace = Path(tempfile.mkdtemp(prefix="ak-server-workspace-"))

    def factory() -> AgentRuntime:
        if provider_name == "openai":
            from .providers.openai_compat import OpenAICompatProvider

            provider = OpenAICompatProvider(
                model=os.environ["AGENTKERNEL_MODEL"], base_url=os.environ.get("OPENAI_BASE_URL")
            )
        else:
            from .providers.anthropic_provider import AnthropicProvider

            provider = AnthropicProvider()
        registry = build_default_registry(memory=memory, workspace_root=workspace)
        register_demo_tools(registry)
        return AgentRuntime(
            provider=provider,
            registry=registry,
            policy=load_policy("default"),
            long_term=memory,
            config=RuntimeConfig(),
            trace_dir=trace_dir,
        )

    return factory


def create_app(
    runtime_factory: Callable[[], AgentRuntime] | None = None,
    trace_dir: str | Path | None = None,
) -> FastAPI:
    traces = Path(trace_dir) if trace_dir else Path(tempfile.mkdtemp(prefix="ak-server-traces-"))
    factory = runtime_factory or _default_runtime_factory(traces)
    results: dict[str, dict[str, Any]] = {}
    lock = threading.Lock()
    app = FastAPI(title="agentkernel", version="0.1.0")

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/runs", response_model=RunResponse)
    def create_run(request: RunRequest) -> RunResponse:
        runtime = factory()
        runtime.trace_dir = traces  # always trace API runs
        ctx = RunContext(user_id=request.user_id, role=request.role)
        result = runtime.run(request.task, ctx)  # sync endpoint: FastAPI runs it in a worker thread
        payload = result.to_dict()
        with lock:
            results[result.run_id] = payload
        return RunResponse(
            run_id=result.run_id,
            status=result.status.value,
            final_text=result.final_text,
            steps=result.steps,
            tool_calls=payload["tool_records"],
            total_tokens=result.usage.total,
        )

    @app.get("/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        with lock:
            payload = results.get(run_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="unknown run")
        return payload

    @app.get("/runs/{run_id}/trace")
    def get_trace(run_id: str) -> dict[str, Any]:
        if not run_id.isalnum():
            raise HTTPException(status_code=400, detail="invalid run id")
        path = traces / f"{run_id}.jsonl"
        if not path.is_file():
            raise HTTPException(status_code=404, detail="no trace for this run")
        events = load_events(path)
        return {"summary": summarize(events), "events": events}

    return app
