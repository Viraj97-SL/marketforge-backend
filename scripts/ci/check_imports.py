"""
Fail when a file imports a module or a name that the installed packages lack.

worker.py imports most of its code inside the job functions, so `import worker`
succeeds even when a job would crash at 07:00 on Tuesday. This reads every import
statement in the file, at any depth, and resolves each one (SPEC-002 FR-6).

Usage: python scripts/ci/check_imports.py worker.py api/main.py
"""
from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path


def _resolve(module: str, name: str | None = None) -> str | None:
    """The reason an import fails, or None when it works."""
    try:
        loaded = importlib.import_module(module)
        if name is None or name == "*" or hasattr(loaded, name):
            return None
    except Exception as exc:  # any error at import time would also break the job
        return f"{type(exc).__name__}: {exc}"
    try:
        importlib.import_module(f"{module}.{name}")
    except ModuleNotFoundError:
        return f"{module} has no name {name!r}"
    except Exception as exc:
        return f"{type(exc).__name__}: {exc}"
    return None


def broken_imports(source: str, filename: str) -> list[tuple[int, str]]:
    """(line, reason) for each import statement in the source that does not work."""
    broken = []
    for node in ast.walk(ast.parse(source, filename)):
        targets: list[tuple[str, str | None]] = []
        if isinstance(node, ast.Import):
            targets = [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                broken.append((node.lineno, "relative import: not supported by this check"))
                continue
            targets = [(node.module or "", alias.name) for alias in node.names]
        for module, name in targets:
            if reason := _resolve(module, name):
                broken.append((node.lineno, reason))
    return sorted(broken)


def main(paths: list[str]) -> int:
    if not paths:
        print("usage: check_imports.py FILE [FILE ...]", file=sys.stderr)
        return 2
    sys.path.insert(0, str(Path.cwd()))
    failed = False
    for path in paths:
        broken = broken_imports(Path(path).read_text(encoding="utf-8"), path)
        for line, reason in broken:
            print(f"::error file={path},line={line}::{path}:{line}: {reason}")
        print(f"{path}: {'FAILED' if broken else 'OK'}")
        failed = failed or bool(broken)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
