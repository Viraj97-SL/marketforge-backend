"""
Fail unless every marketforge module comes from the installed core package.

This repo used to hold a stale copy under src/marketforge/. Loading even one
module from such a copy would run code that differs from the pinned commit
(SPEC-002 FR-9).

Usage: python scripts/ci/check_core_location.py
"""
from __future__ import annotations

import importlib
import pkgutil
import sys
import sysconfig
from pathlib import Path


def outside(files: dict[str, str | None], installed: Path) -> list[str]:
    """Modules whose file is not in the installed package. None marks a folder without __init__.py."""
    return [
        f"{name}: {file or 'no __init__.py'}" for name, file in sorted(files.items())
        if file is None or not Path(file).resolve().is_relative_to(installed)
    ]


def main() -> int:
    sys.path.insert(0, str(Path.cwd()))
    importlib.import_module("api.main")
    importlib.import_module("worker")
    core = importlib.import_module("marketforge")
    for module in pkgutil.walk_packages(core.__path__, "marketforge."):
        importlib.import_module(module.name)

    files = {
        name: getattr(module, "__file__", None) for name, module in sys.modules.items()
        if name.split(".")[0] == "marketforge"
    }
    installed = (Path(sysconfig.get_path("purelib")) / "marketforge").resolve()
    wrong = outside(files, installed)
    for line in wrong:
        print(f"::error::not from the installed package: {line}")
    if not wrong:
        print(f"OK: all {len(files)} marketforge modules come from {installed}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
