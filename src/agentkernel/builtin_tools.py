"""Built-in tools. `build_default_registry` wires them to a sandbox, a memory store and a workspace."""

from __future__ import annotations

import ast
import math
import operator
import re
import tempfile
from pathlib import Path

from .memory import LongTermMemory
from .sandbox import SubprocessSandbox
from .tools import ToolRegistry
from .types import RunContext

MAX_FILE_BYTES = 100_000

# ---------------------------------------------------------------------------
# calculator: arithmetic only, evaluated from the AST (never eval())
# ---------------------------------------------------------------------------

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max}
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval_arithmetic(expression: str) -> float | int:
    if len(expression) > 200:
        raise ValueError("expression is too long")
    tree = ast.parse(expression.strip(), mode="eval")

    def walk(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](walk(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ValueError("exponent or base is too large")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[walk(arg) for arg in node.args])
        raise ValueError(f"unsupported expression element: {type(node).__name__}")

    return walk(tree)


# ---------------------------------------------------------------------------
# file workspace: one jailed directory per user
# ---------------------------------------------------------------------------


def _safe_segment(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value).strip(".") or "anonymous"


def workspace_for(ctx: RunContext, root: Path) -> Path:
    path = (root / _safe_segment(ctx.user_id)).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolve_in_workspace(workspace: Path, relative: str) -> Path:
    """Resolve `relative` inside `workspace`; raise if it would escape (.., absolute, symlink)."""
    if not relative or "\x00" in relative:
        raise ValueError("invalid path")
    candidate = (workspace / relative).resolve()
    try:
        candidate.relative_to(workspace.resolve())
    except ValueError:
        raise PermissionError("path escapes the workspace") from None
    return candidate


def build_default_registry(
    sandbox: SubprocessSandbox | None = None,
    memory: LongTermMemory | None = None,
    workspace_root: Path | None = None,
) -> ToolRegistry:
    """Calculator, sandboxed Python, memory and workspace file tools."""
    sandbox = sandbox or SubprocessSandbox()
    memory = memory or LongTermMemory()
    root = Path(workspace_root) if workspace_root else Path(tempfile.mkdtemp(prefix="ak-workspace-"))
    root.mkdir(parents=True, exist_ok=True)
    registry = ToolRegistry()

    @registry.tool(risk="low")
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression such as '(12.5 * 4) / 3'. Supports + - * / // % **, sqrt, abs, round, min, max, pi, e."""
        return str(safe_eval_arithmetic(expression))

    @registry.tool(risk="medium", timeout_s=30)
    def run_python(code: str) -> str:
        """Run a short Python program in an isolated sandbox and return its output. Only math, statistics, json, re, itertools, collections, datetime, decimal, fractions, random, textwrap, heapq, bisect and functools can be imported. No files, network or shell. Use print() to produce output."""
        return sandbox.run(code).render()

    @registry.tool(risk="low")
    def memory_save(text: str, tags: list[str] | None = None, ctx: RunContext | None = None) -> str:
        """Save a fact or note to long-term memory so it can be recalled in later runs."""
        assert ctx is not None
        memory_id = memory.add(ctx.user_id, text, tags or [])
        return f"saved memory #{memory_id}"

    @registry.tool(risk="low")
    def memory_search(query: str, k: int = 3, ctx: RunContext | None = None) -> str:
        """Search long-term memory for notes relevant to a query. Returns the best matches."""
        assert ctx is not None
        hits = memory.search(ctx.user_id, query, k=min(max(k, 1), 10))
        if not hits:
            return "no matching memories"
        return "\n".join(f"#{h.id} (score {h.score:.2f}): {h.text}" for h in hits)

    @registry.tool(risk="low")
    def list_files(ctx: RunContext | None = None) -> str:
        """List the files in your private workspace."""
        assert ctx is not None
        workspace = workspace_for(ctx, root)
        names = sorted(
            str(p.relative_to(workspace)).replace("\\", "/")
            for p in workspace.rglob("*")
            if p.is_file()
        )
        return "\n".join(names) if names else "(workspace is empty)"

    @registry.tool(risk="low")
    def read_file(path: str, ctx: RunContext | None = None) -> str:
        """Read a text file from your private workspace."""
        assert ctx is not None
        target = resolve_in_workspace(workspace_for(ctx, root), path)
        if not target.is_file():
            raise FileNotFoundError(f"no such file: {path}")
        if target.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"file is larger than {MAX_FILE_BYTES} bytes")
        return target.read_text(encoding="utf-8", errors="replace")

    @registry.tool(risk="medium")
    def write_file(path: str, content: str, ctx: RunContext | None = None) -> str:
        """Write a text file in your private workspace (overwrites)."""
        assert ctx is not None
        if len(content.encode("utf-8")) > MAX_FILE_BYTES:
            raise ValueError(f"content is larger than {MAX_FILE_BYTES} bytes")
        target = resolve_in_workspace(workspace_for(ctx, root), path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} characters to {path}"

    return registry
