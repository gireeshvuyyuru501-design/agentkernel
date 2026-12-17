"""Sandboxed execution of model-written Python.

Layers, outermost first:
  1. Static gate: an AST check rejects obviously dangerous code before anything runs.
  2. Separate process: `python -I` (isolated mode), temp working directory, near-empty environment,
     stdin closed, hard wall-clock kill, output cap that kills the process when exceeded.
  3. Inside the child: builtins reduced to a safe subset, and an import hook that admits only
     allow-listed modules and hands back stripped proxies (no module-valued attributes, so
     `statistics.sys` or `json.codecs` cannot be used to reach os).
  4. POSIX only: CPU, address-space and file-size rlimits.
  5. Optional `DockerSandbox`: no network, read-only filesystem, memory/CPU/pids limits.

Be honest about what this is: layers 1 to 4 make accidents and casual abuse fail safely. They are
not a hardened boundary against a determined attacker. For untrusted multi-tenant code use the
Docker backend or a VM, and keep the policy layer in front.
"""

from __future__ import annotations

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

DEFAULT_ALLOWED_MODULES = (
    "math",
    "statistics",
    "json",
    "re",
    "itertools",
    "collections",
    "datetime",
    "decimal",
    "fractions",
    "random",
    "textwrap",
    "heapq",
    "bisect",
    "functools",
)

_DENIED_NAMES = {
    "eval", "exec", "compile", "open", "input", "breakpoint", "getattr", "setattr", "delattr",
    "vars", "dir", "globals", "locals", "memoryview", "help", "exit", "quit", "format",
    "__import__", "__builtins__",
}
# Attribute names that reach interpreter internals or bypass the checks via str.format.
_DENIED_ATTRS = {
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await", "ag_frame",
    "ag_code", "f_globals", "f_locals", "f_builtins", "f_back", "f_code", "tb_frame", "tb_next",
    "co_code", "mro", "format", "format_map",
}

RUNNER_PATH = Path(__file__).with_name("_sandbox_runner.py")


@dataclass
class SandboxResult:
    exit_code: int | None
    stdout: str
    stderr: str
    timed_out: bool = False
    output_truncated: bool = False
    duration_ms: float = 0.0
    violations: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.violations and not self.timed_out and self.exit_code == 0

    def render(self) -> str:
        """Compact text for the model."""
        if self.violations:
            return "Sandbox policy violation: " + "; ".join(self.violations)
        parts = []
        if self.timed_out:
            parts.append("TIMED OUT: the process was killed")
        if self.output_truncated:
            parts.append("OUTPUT LIMIT EXCEEDED: the process was killed")
        parts.append(f"exit_code: {self.exit_code}")
        if self.stdout:
            parts.append(f"stdout:\n{self.stdout.rstrip()}")
        if self.stderr:
            parts.append(f"stderr:\n{self.stderr.rstrip()}")
        return "\n".join(parts)


def check_code(code: str, allowed_modules: tuple[str, ...] = DEFAULT_ALLOWED_MODULES) -> list[str]:
    """Static gate. Returns human-readable violations; an empty list means the code may run."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax error on line {exc.lineno}: {exc.msg}"]

    violations: list[str] = []

    def add(node: ast.AST, message: str) -> None:
        violations.append(f"line {getattr(node, 'lineno', '?')}: {message}")

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in allowed_modules:  # exact match: no dotted submodules
                    add(node, f"import of '{alias.name}' is not allowed")
        elif isinstance(node, ast.ImportFrom):
            if node.level or (node.module or "") not in allowed_modules:
                add(node, f"import from '{'.' * node.level}{node.module or ''}' is not allowed")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                add(node, f"access to private or dunder attribute '{node.attr}' is not allowed")
            elif node.attr in _DENIED_ATTRS:
                hint = " (use f-strings or % formatting)" if node.attr.startswith("format") else ""
                add(node, f"attribute '{node.attr}' is not allowed{hint}")
        elif isinstance(node, ast.Name):
            if node.id in _DENIED_NAMES or node.id.startswith("__"):
                hint = " (use f-strings or % formatting)" if node.id == "format" else ""
                add(node, f"use of '{node.id}' is not allowed{hint}")
    return violations


class _BoundedReader(threading.Thread):
    """Drain a pipe into memory up to a cap; flag overflow so the parent can kill the child."""

    def __init__(self, stream, cap: int, on_overflow) -> None:
        super().__init__(daemon=True)
        self.stream = stream
        self.cap = cap
        self.on_overflow = on_overflow
        self.chunks: list[bytes] = []
        self.size = 0
        self.overflowed = False

    def run(self) -> None:
        while True:
            chunk = self.stream.read(4096)
            if not chunk:
                return
            if self.size + len(chunk) > self.cap:
                keep = max(self.cap - self.size, 0)
                if keep:
                    self.chunks.append(chunk[:keep])
                    self.size += keep
                self.overflowed = True
                self.on_overflow()
                return
            self.chunks.append(chunk)
            self.size += len(chunk)

    def text(self) -> str:
        return b"".join(self.chunks).decode("utf-8", errors="replace")


def _child_env() -> dict[str, str]:
    env: dict[str, str] = {}
    if os.name == "nt":  # Python will not start on Windows without these
        for key in ("SYSTEMROOT", "SYSTEMDRIVE", "TEMP", "TMP"):
            if key in os.environ:
                env[key] = os.environ[key]
    return env


def _supervise(argv: list[str], cwd: str | None, timeout_s: float, max_output: int,
               kill_extra=None) -> SandboxResult:
    started = time.perf_counter()
    proc = subprocess.Popen(  # noqa: S603 - argv is built from trusted parts only
        argv,
        cwd=cwd,
        env=_child_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    def kill() -> None:
        try:
            proc.kill()
        except OSError:
            pass
        if kill_extra:
            kill_extra()

    out = _BoundedReader(proc.stdout, max_output, kill)
    err = _BoundedReader(proc.stderr, max_output, kill)
    out.start()
    err.start()
    timed_out = False
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        kill()
        proc.wait()
    out.join(2)
    err.join(2)
    return SandboxResult(
        exit_code=None if timed_out else proc.returncode,
        stdout=out.text(),
        stderr=err.text(),
        timed_out=timed_out,
        output_truncated=out.overflowed or err.overflowed,
        duration_ms=(time.perf_counter() - started) * 1000,
    )


class SubprocessSandbox:
    def __init__(
        self,
        timeout_s: float = 5.0,
        memory_mb: int = 256,
        cpu_s: int = 5,
        max_output_chars: int = 10_000,
        max_file_mb: int = 1,
        allowed_modules: tuple[str, ...] = DEFAULT_ALLOWED_MODULES,
    ) -> None:
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        self.cpu_s = cpu_s
        self.max_output_chars = max_output_chars
        self.max_file_mb = max_file_mb
        self.allowed_modules = tuple(allowed_modules)

    def run(self, code: str, timeout_s: float | None = None) -> SandboxResult:
        violations = check_code(code, self.allowed_modules)
        if violations:
            return SandboxResult(None, "", "", violations=tuple(violations))
        timeout = min(timeout_s or self.timeout_s, self.timeout_s)
        with tempfile.TemporaryDirectory(prefix="agentkernel-", ignore_cleanup_errors=True) as tmp:
            user_file = Path(tmp) / "main.py"
            user_file.write_text(code, encoding="utf-8")
            argv = [
                sys.executable, "-I", "-X", "utf8", str(RUNNER_PATH), str(user_file),
                str(max(1, self.cpu_s)), str(self.memory_mb * 1024 * 1024),
                str(self.max_file_mb * 1024 * 1024), json.dumps(list(self.allowed_modules)),
            ]
            return _supervise(argv, tmp, timeout, self.max_output_chars)


class DockerSandbox:
    """Stronger isolation via a throwaway container. Experimental: needs a local Docker daemon.

    The command line is unit-tested; the container run itself is not exercised in CI.
    """

    def __init__(
        self,
        image: str = "python:3.12-slim",
        timeout_s: float = 10.0,
        memory_mb: int = 128,
        cpus: float = 0.5,
        pids_limit: int = 64,
        max_output_chars: int = 10_000,
        allowed_modules: tuple[str, ...] = DEFAULT_ALLOWED_MODULES,
    ) -> None:
        self.image = image
        self.timeout_s = timeout_s
        self.memory_mb = memory_mb
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.max_output_chars = max_output_chars
        self.allowed_modules = tuple(allowed_modules)

    @staticmethod
    def is_available() -> bool:
        return shutil.which("docker") is not None

    def build_command(self, host_dir: str, container_name: str) -> list[str]:
        return [
            "docker", "run", "--rm", "--name", container_name,
            "--network", "none",
            "--memory", f"{self.memory_mb}m", "--memory-swap", f"{self.memory_mb}m",
            "--cpus", str(self.cpus), "--pids-limit", str(self.pids_limit),
            "--read-only", "--tmpfs", "/tmp:rw,size=16m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "-v", f"{host_dir}:/sandbox:ro",
            self.image,
            "python", "-I", "-X", "utf8", "/sandbox/_sandbox_runner.py", "/sandbox/main.py",
            str(int(self.timeout_s) + 1), str(self.memory_mb * 1024 * 1024),
            str(1024 * 1024), json.dumps(list(self.allowed_modules)),
        ]

    def run(self, code: str, timeout_s: float | None = None) -> SandboxResult:
        violations = check_code(code, self.allowed_modules)
        if violations:
            return SandboxResult(None, "", "", violations=tuple(violations))
        if not self.is_available():
            raise RuntimeError("docker is not installed or not on PATH")
        timeout = min(timeout_s or self.timeout_s, self.timeout_s)
        name = f"agentkernel-{uuid.uuid4().hex[:10]}"
        with tempfile.TemporaryDirectory(prefix="agentkernel-", ignore_cleanup_errors=True) as tmp:
            Path(tmp, "main.py").write_text(code, encoding="utf-8")
            shutil.copy(RUNNER_PATH, Path(tmp, "_sandbox_runner.py"))
            argv = self.build_command(tmp, name)

            def remove_container() -> None:
                subprocess.run(  # noqa: S603
                    ["docker", "rm", "-f", name], capture_output=True, check=False, timeout=15
                )

            return _supervise(argv, None, timeout, self.max_output_chars, remove_container)
