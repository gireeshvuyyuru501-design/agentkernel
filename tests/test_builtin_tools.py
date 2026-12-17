from __future__ import annotations

import os

import pytest
from helpers import posix_only

from agentkernel.builtin_tools import (
    build_default_registry,
    resolve_in_workspace,
    safe_eval_arithmetic,
    workspace_for,
)
from agentkernel.memory import LongTermMemory
from agentkernel.types import RunContext

A = RunContext(user_id="alice")
B = RunContext(user_id="bob")


@pytest.fixture()
def reg(tmp_path):
    return build_default_registry(memory=LongTermMemory(), workspace_root=tmp_path / "ws")


# --- calculator ---------------------------------------------------------------


@pytest.mark.parametrize(
    "expr, expected",
    [
        ("1 + 2 * 3", 7),
        ("(12.5 * 4) / 3", 50 / 3),
        ("2 ** 10", 1024),
        ("-5 + +3", -2),
        ("7 // 2 + 7 % 2", 4),
        ("sqrt(16) + abs(-2)", 6),
        ("max(1, 5, 3) - min(4, 2)", 3),
        ("round(pi, 2)", 3.14),
    ],
)
def test_calculator_values(expr, expected):
    assert safe_eval_arithmetic(expr) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('id')",
        "open('x')",
        "[1, 2]",
        "'a' * 3",
        "x + 1",
        "(lambda: 1)()",
        "2 ** 1000",
        "10 ** 101",
        "1" * 300,
        "sqrt(1, 2, key=3)",
        "True + 1",
    ],
)
def test_calculator_rejects_anything_but_arithmetic(expr):
    with pytest.raises((ValueError, SyntaxError, TypeError)):
        safe_eval_arithmetic(expr)


def test_calculator_tool_reports_errors_to_the_model(reg):
    out = reg.execute("calculator", {"expression": "1/0"}, A)
    assert out.is_error and "ZeroDivisionError" in out.content


# --- run_python is wired to the sandbox ---------------------------------------


def test_run_python_tool(reg):
    assert "exit_code: 0" in reg.execute("run_python", {"code": "print(6*7)"}, A).content
    assert "Sandbox policy violation" in reg.execute("run_python", {"code": "import os"}, A).content


# --- workspace files ----------------------------------------------------------


def test_write_read_list_roundtrip(reg):
    assert not reg.execute("write_file", {"path": "notes/a.txt", "content": "hello"}, A).is_error
    assert reg.execute("read_file", {"path": "notes/a.txt"}, A).content == "hello"
    assert reg.execute("list_files", {}, A).content == "notes/a.txt"


def test_empty_workspace_message(reg):
    assert reg.execute("list_files", {}, A).content == "(workspace is empty)"


def test_users_cannot_see_each_others_files(reg):
    reg.execute("write_file", {"path": "secret.txt", "content": "alice only"}, A)
    assert reg.execute("list_files", {}, B).content == "(workspace is empty)"
    out = reg.execute("read_file", {"path": "secret.txt"}, B)
    assert out.is_error and "no such file" in out.content


@pytest.mark.parametrize(
    "path", ["../escape.txt", "../../etc/passwd", "a/../../b.txt", "/etc/passwd", "..", ""]
)
def test_path_traversal_is_refused(reg, path):
    for tool, args in (("read_file", {"path": path}), ("write_file", {"path": path, "content": "x"})):
        out = reg.execute(tool, args, A)
        assert out.is_error, (tool, path)


def test_traversal_error_message_is_explicit(reg):
    out = reg.execute("read_file", {"path": "../../etc/passwd"}, A)
    assert "path escapes the workspace" in out.content


@posix_only
def test_symlink_pointing_outside_is_refused(reg, tmp_path):
    outside = tmp_path / "outside.txt"
    outside.write_text("top secret", encoding="utf-8")
    workspace = workspace_for(A, tmp_path / "ws")
    os.symlink(outside, workspace / "link.txt")
    out = reg.execute("read_file", {"path": "link.txt"}, A)
    assert out.is_error and "top secret" not in out.content
    assert reg.execute("write_file", {"path": "link.txt", "content": "pwned"}, A).is_error
    assert outside.read_text(encoding="utf-8") == "top secret"


def test_hostile_user_ids_stay_inside_the_root(tmp_path):
    root = tmp_path / "ws"
    for hostile in ("../../etc", "a/b", "..", "", "x\x00y", "C:\\Windows"):
        ws = workspace_for(RunContext(user_id=hostile), root)
        ws.resolve().relative_to(root.resolve())


def test_file_size_cap(reg):
    out = reg.execute("write_file", {"path": "big.txt", "content": "x" * 100_001}, A)
    assert out.is_error and "larger than" in out.content


def test_resolve_rejects_null_bytes(tmp_path):
    with pytest.raises(ValueError):
        resolve_in_workspace(tmp_path, "a\x00b")


# --- memory tools are scoped by user -------------------------------------------


def test_memory_tools_are_tenant_isolated(reg):
    reg.execute("memory_save", {"text": "alice likes green tea", "tags": ["pref"]}, A)
    assert "green tea" in reg.execute("memory_search", {"query": "tea"}, A).content
    assert reg.execute("memory_search", {"query": "tea"}, B).content == "no matching memories"


def test_memory_k_is_clamped(reg):
    for i in range(15):
        reg.execute("memory_save", {"text": f"fact {i} about widgets"}, A)
    lines = reg.execute("memory_search", {"query": "widgets", "k": 9999}, A).content.splitlines()
    assert len(lines) == 10
