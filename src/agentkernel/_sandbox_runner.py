"""Trusted launcher that runs untrusted code inside the sandbox child process.

Invoked as:  python -I -X utf8 _sandbox_runner.py <user_file> <cpu_s> <mem_bytes> <fsize_bytes> <allowed_json>

It applies OS resource limits where the platform supports them (POSIX), then executes the user
file with a reduced set of builtins and an import hook that only admits allow-listed modules.
This is defense in depth, not a security boundary; see docs/ARCHITECTURE.md.
Only the standard library is used here, and nothing from the agentkernel package.
"""

import builtins
import json
import sys
import types

SAFE_BUILTINS = [
    "abs", "all", "any", "bin", "bool", "bytes", "chr", "classmethod", "complex", "dict",
    "divmod", "enumerate", "filter", "float", "frozenset", "hash", "hex", "int", "isinstance",
    "issubclass", "iter", "len", "list", "map", "max", "min", "next", "object", "oct", "ord",
    "pow", "print", "property", "range", "repr", "reversed", "round", "set", "slice", "sorted",
    "staticmethod", "str", "sum", "super", "tuple", "type", "zip",
    "ArithmeticError", "AssertionError", "AttributeError", "Exception", "ImportError",
    "IndexError", "KeyError", "LookupError", "NameError", "NotImplementedError",
    "OverflowError", "RecursionError", "RuntimeError", "StopIteration", "TypeError",
    "ValueError", "ZeroDivisionError", "True", "False", "None",
]


def apply_limits(cpu_s: int, mem_bytes: int, fsize_bytes: int) -> None:
    try:
        import resource
    except ImportError:  # Windows: no rlimits; the parent's wall-clock kill still applies
        return

    def limit(which: int, value: int) -> None:
        try:
            resource.setrlimit(which, (value, value))
        except (ValueError, OSError):
            pass

    limit(resource.RLIMIT_CPU, cpu_s)
    if mem_bytes > 0:
        limit(resource.RLIMIT_AS, mem_bytes)
    limit(resource.RLIMIT_FSIZE, fsize_bytes)
    limit(resource.RLIMIT_CORE, 0)


def main() -> None:
    user_file, cpu_s, mem_bytes, fsize_bytes, allowed_json = sys.argv[1:6]
    allowed = set(json.loads(allowed_json))
    apply_limits(int(cpu_s), int(mem_bytes), int(fsize_bytes))

    with open(user_file, encoding="utf-8") as handle:
        source = handle.read()

    real_import = builtins.__import__
    proxies = {}

    def proxy_for(module):
        """Hand user code a namespace of the module's public non-module attributes.

        Real modules leak other modules: statistics.sys, json.codecs and re.enum are all public
        attributes. A proxy that drops every module-valued name closes those pivots.
        """
        cached = proxies.get(module.__name__)
        if cached is None:
            public = {}
            for attr in dir(module):
                if attr.startswith("_"):
                    continue
                value = getattr(module, attr)
                if not isinstance(value, types.ModuleType):
                    public[attr] = value
            cached = proxies[module.__name__] = types.SimpleNamespace(**public)
        return cached

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        if level != 0 or name not in allowed:
            raise ImportError(f"import of '{name}' is not allowed in the sandbox")
        return proxy_for(real_import(name, globals, locals, fromlist, level))

    safe = {n: getattr(builtins, n) for n in SAFE_BUILTINS if hasattr(builtins, n)}
    safe["__import__"] = guarded_import
    safe["__build_class__"] = builtins.__build_class__

    code = compile(source, "<sandbox>", "exec")
    namespace = {"__builtins__": safe, "__name__": "__main__"}
    try:
        exec(code, namespace)  # noqa: S102 - this is the sandbox's whole purpose
    except BaseException as exc:  # noqa: BLE001
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
