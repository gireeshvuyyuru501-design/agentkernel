from __future__ import annotations

import os

import pytest
from helpers import posix_only

from agentkernel.sandbox import (
    DockerSandbox,
    SandboxResult,
    SubprocessSandbox,
    _child_env,
    check_code,
)


@pytest.fixture(scope="module")
def sb() -> SubprocessSandbox:
    return SubprocessSandbox(timeout_s=3.0, cpu_s=3, max_output_chars=2000)


# --- happy path -------------------------------------------------------------


def test_runs_allowlisted_code_and_captures_stdout(sb):
    r = sb.run("import statistics\nprint(statistics.mean([1, 2, 3, 4]))")
    assert r.ok and r.stdout.strip() == "2.5"


def test_unicode_output_roundtrips(sb):
    r = sb.run("print('héllo ✓')")
    assert r.ok and "héllo ✓" in r.stdout


def test_runtime_error_is_reported_with_nonzero_exit(sb):
    r = sb.run("print(1/0)")
    assert not r.ok and r.exit_code == 1 and "ZeroDivisionError" in r.stderr


def test_classes_and_comprehensions_work(sb):
    code = (
        "class P:\n    def __init__(self, x):\n        self.x = x\n"
        "print(sum(P(i).x for i in range(5)))\n"
    )
    r = sb.run(code)
    assert r.ok and r.stdout.strip() == "10"


def test_render_is_compact_text(sb):
    text = sb.run("print('hi')").render()
    assert "exit_code: 0" in text and "stdout:" in text and "hi" in text


# --- static gate: each of these must be refused before anything executes ----

BLOCKED = [
    ("import os", "import of 'os'"),
    ("import subprocess", "import of 'subprocess'"),
    ("import sys", "import of 'sys'"),
    ("import string", "import of 'string'"),  # string.Formatter bypasses the format() block
    ("from os import path", "import from 'os'"),
    ("from . import x", "import from"),
    ("import json, socket", "import of 'socket'"),
    ("import os.path", "import of 'os.path'"),
    ("import json.tool", "import of 'json.tool'"),
    ("from collections.abc import Mapping", "import from 'collections.abc'"),
    ("open('/etc/passwd')", "use of 'open'"),
    ("eval('1+1')", "use of 'eval'"),
    ("exec('x=1')", "use of 'exec'"),
    ("compile('1', 'f', 'eval')", "use of 'compile'"),
    ("__import__('os')", "use of '__import__'"),
    ("getattr(int, '__name__')", "use of 'getattr'"),
    ("globals()", "use of 'globals'"),
    ("print(().__class__)", "dunder"),
    ("print(().__class__.__bases__[0].__subclasses__())", "dunder"),
    ("x = (i for i in [1]); x.gi_frame", "gi_frame"),
    ("print('{0.__class__}'.format(1))", "'format'"),
    ("print('{0}'.format_map({}))", "format_map"),
    ("f = print.__self__", "dunder"),
    ("print(__builtins__)", "__builtins__"),
    ("input()", "use of 'input'"),
]


@pytest.mark.parametrize("code, fragment", BLOCKED)
def test_static_gate_blocks(code, fragment):
    violations = check_code(code)
    assert violations, f"expected {code!r} to be blocked"
    assert any(fragment in v for v in violations), violations


@pytest.mark.parametrize("code", [c for c, _ in BLOCKED])
def test_blocked_code_never_reaches_a_process(sb, code):
    r = sb.run(code)
    assert r.violations and r.exit_code is None and r.stdout == ""
    assert r.render().startswith("Sandbox policy violation")


def test_syntax_error_is_a_violation(sb):
    assert "syntax error" in sb.run("def (:").violations[0]


# --- second layer: runtime import guard and restricted builtins --------------


def test_runtime_import_guard_catches_what_the_ast_gate_could_miss(tmp_path):
    """Defense in depth: run the child directly with code the static gate never saw."""
    import subprocess
    import sys

    from agentkernel.sandbox import RUNNER_PATH

    program = tmp_path / "main.py"
    program.write_text("import os\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(RUNNER_PATH), str(program), "3", "0", "1048576", '["math"]'],
        capture_output=True, text=True, timeout=20, check=False,
    )
    assert proc.returncode == 1
    assert "import of 'os' is not allowed" in proc.stderr


def test_restricted_builtins_in_child(tmp_path):
    import subprocess
    import sys

    from agentkernel.sandbox import RUNNER_PATH

    program = tmp_path / "main.py"
    program.write_text("print(open)\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(RUNNER_PATH), str(program), "3", "0", "1048576", "[]"],
        capture_output=True, text=True, timeout=20, check=False,
    )
    assert proc.returncode == 1 and "NameError" in proc.stderr


# --- module-attribute pivots: pass the static gate, must die inside the child -

PIVOTS = [
    "import statistics\nprint(statistics.sys.modules['os'].listdir('/'))",
    "import json\nprint(json.codecs.open('/etc/hostname').read())",
    "import re\nprint(re.enum)",
    "import collections\nprint(collections.abc)",
    "import random\nprint(random.math)",
    "import functools\nprint(functools.sys)",
    "from statistics import sys",
    "from json import codecs",
]


@pytest.mark.parametrize("code", PIVOTS)
def test_module_attribute_pivots_do_not_reach_other_modules(sb, code):
    assert not check_code(code), "these are meant to pass the static gate and fail at runtime"
    r = sb.run(code)
    assert not r.ok
    assert "AttributeError" in r.stderr or "ImportError" in r.stderr
    assert "etc" not in r.stdout and "<module" not in r.stdout


def test_public_functions_and_classes_still_work_through_the_proxy(sb):
    code = (
        "import math, statistics, json, re, collections, itertools, datetime, decimal, fractions\n"
        "from functools import reduce\n"
        "from heapq import nsmallest\n"
        "print(math.pi > 3, statistics.median([3, 1, 2]), json.dumps({'a': 1}))\n"
        "print(re.findall(r'\\d+', 'a1b22'), collections.Counter('aab')['a'])\n"
        "print(list(itertools.islice(itertools.count(), 3)), datetime.date(2020, 1, 2).year)\n"
        "print(decimal.Decimal('1.1') + decimal.Decimal('2.2'), fractions.Fraction(1, 3) * 3)\n"
        "print(reduce(lambda a, b: a * b, [1, 2, 3, 4]), nsmallest(2, [5, 1, 4]))\n"
    )
    r = sb.run(code)
    assert r.ok, r.render()
    assert "True 2 {\"a\": 1}" in r.stdout and "['1', '22'] 2" in r.stdout
    assert "[0, 1, 2] 2020" in r.stdout and "3.3 1" in r.stdout and "24 [1, 4]" in r.stdout


# --- resource limits ---------------------------------------------------------


def test_infinite_loop_is_killed_at_the_wall_clock_limit():
    sb = SubprocessSandbox(timeout_s=1.0, cpu_s=5)
    r = sb.run("while True:\n    pass")
    assert r.timed_out and not r.ok and "TIMED OUT" in r.render()
    assert r.duration_ms < 5000


def test_output_flood_is_cut_off_and_the_process_killed():
    sb = SubprocessSandbox(timeout_s=5.0, max_output_chars=500)
    r = sb.run("while True:\n    print('x' * 1000)")
    assert r.output_truncated and len(r.stdout) <= 500
    assert "OUTPUT LIMIT EXCEEDED" in r.render()


@posix_only
def test_memory_limit_stops_a_memory_bomb():
    sb = SubprocessSandbox(timeout_s=5.0, memory_mb=128)
    r = sb.run("x = [0] * (10 ** 9)\nprint(len(x))")
    assert not r.ok and "MemoryError" in r.stderr


@posix_only
def test_cpu_limit_applies_even_if_wall_clock_is_generous():
    sb = SubprocessSandbox(timeout_s=20.0, cpu_s=1)
    r = sb.run("while True:\n    pass")
    assert not r.ok and r.duration_ms < 10_000


def test_child_environment_has_no_secrets(monkeypatch):
    monkeypatch.setenv("AK_TEST_SECRET", "hunter2")
    env = _child_env()
    assert "AK_TEST_SECRET" not in env and "PATH" not in env
    if os.name != "nt":
        assert env == {}


def test_sandbox_can_be_reused_many_times(sb):
    assert all(sb.run(f"print({i})").stdout.strip() == str(i) for i in range(5))


# --- docker backend: only the command line is unit tested --------------------


def test_docker_command_is_locked_down():
    cmd = DockerSandbox(image="python:3.12-slim", memory_mb=64).build_command("/tmp/x", "ak-test")
    joined = " ".join(cmd)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "no-new-privileges",
                 "--pids-limit", "--memory 64m", "--user 65534:65534"):
        assert flag in joined, flag
    assert cmd[-5:][0] != "--privileged" and "--privileged" not in cmd
    assert "/tmp/x:/sandbox:ro" in joined


def test_docker_sandbox_applies_the_static_gate_before_touching_docker():
    r = DockerSandbox().run("import os")
    assert r.violations


def test_result_object_flags():
    assert SandboxResult(0, "", "").ok
    assert not SandboxResult(0, "", "", timed_out=True).ok
    assert not SandboxResult(0, "", "", violations=("x",)).ok
