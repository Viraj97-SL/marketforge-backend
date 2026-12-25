"""
Write or check requirements-lock.txt, the exact set the production image installs.

The lock covers requirements.txt, pyproject.toml and everything they need,
including what the pinned marketforge-ai commit needs. marketforge-ai itself is
left out: a package installed from a commit has no hash, so the Dockerfile
installs it afterwards with --no-deps.

    python scripts/ci/lock.py             after changing a requirement or the core pin:
                                          keeps every locked version that still fits
    python scripts/ci/lock.py --upgrade   moves everything to the newest versions
    python scripts/ci/lock.py --check     fails if the lock is out of date (CI)

Needs the uv version pinned in requirements-build.txt, and access to PyPI, GitHub
and download.pytorch.org.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = "requirements-lock.txt"
SOURCES = ("requirements.txt", "pyproject.toml")

# Full patch version: some packages need at least 3.11.5, and "3.11" means 3.11.0.
PYTHON_VERSION = "3.11.18"
PLATFORM = "x86_64-manylinux_2_28"

_HASH = re.compile(r"--hash=(\S+)")

# requirement -> hashes
Lock = dict[str, frozenset[str]]


def compile_command(output: Path, upgrade: bool = False) -> list[str]:
    command = [
        "uv", "pip", "compile", "--quiet", "--no-config", *SOURCES,
        "--generate-hashes",
        "--torch-backend", "cpu",
        "--python-version", PYTHON_VERSION,
        "--python-platform", PLATFORM,
        "--no-emit-package", "marketforge-ai",
        "--custom-compile-command", "python scripts/ci/lock.py",
        "--output-file", str(output),
    ]
    return [*command, "--upgrade"] if upgrade else command


def parse(text: str) -> Lock:
    """Requirements and their hashes. Comments and order carry no meaning."""
    lock: Lock = {}
    for logical in text.replace("\\\n", " ").splitlines():
        line = logical.strip()
        if not line or line.startswith("#"):
            continue
        requirement = " ".join(line.split(" --hash=")[0].split())
        lock[requirement] = frozenset(_HASH.findall(line))
    return lock


def differences(current: Lock, expected: Lock) -> list[str]:
    """One line for each entry that has to change, and for each entry without a hash."""
    lines = [f"missing: {r}" for r in sorted(expected.keys() - current.keys())]
    lines += [f"not needed: {r}" for r in sorted(current.keys() - expected.keys())]
    lines += [
        f"other hashes: {r}" for r in sorted(current.keys() & expected.keys())
        if current[r] != expected[r]
    ]
    lines += [f"no hash: {r}" for r, hashes in sorted(current.items()) if not hashes and not r.startswith("-")]
    return lines


def check() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        fresh = Path(tmp) / LOCK
        # uv keeps the versions and hashes it finds in the output file, so a new
        # release on PyPI does not make an unchanged lock look out of date.
        shutil.copyfile(ROOT / LOCK, fresh)
        subprocess.run(compile_command(fresh), cwd=ROOT, check=True)
        found = differences(
            parse((ROOT / LOCK).read_text(encoding="utf-8")),
            parse(fresh.read_text(encoding="utf-8")),
        )
    for line in found:
        print(f"::error file={LOCK}::{line}")
    print(f"{LOCK} is out of date. Run: python scripts/ci/lock.py" if found else f"{LOCK} is up to date")
    return 1 if found else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Write or check requirements-lock.txt")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="fail if the lock is out of date")
    mode.add_argument("--upgrade", action="store_true", help="move to the newest versions")
    args = parser.parse_args()
    if args.check:
        return check()
    subprocess.run(compile_command(ROOT / LOCK, args.upgrade), cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
