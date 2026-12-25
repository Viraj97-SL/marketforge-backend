"""
Fail when a file that must be identical to the core package is not.

api/main.py and api/security.py are copied by hand from marketforge-ai. A pin
update without the matching copy would run an API against a core library it was
not written for (SPEC-002 FR-8). worker.py differs from core's on purpose and is
not compared.

Usage: python scripts/ci/check_core_sync.py
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

CORE_URL = "https://github.com/Viraj97-SL/marketforge-ai.git"
SYNCED_FILES = ("api/main.py", "api/security.py")

# The local release script rewrites this same pattern with sed.
_PIN = re.compile(r"marketforge-ai\.git@([0-9a-f]{40})(?![0-9a-f])")


def pinned_commit(requirements: str) -> str:
    """The one core commit named in requirements.txt."""
    active = [line for line in requirements.splitlines() if not line.lstrip().startswith("#")]
    pins = _PIN.findall("\n".join(active))
    if len(pins) != 1:
        raise ValueError(
            f"requirements.txt must pin marketforge-ai.git@<40-hex> exactly once, found {len(pins)}"
        )
    return pins[0]


def normalise(content: bytes) -> bytes:
    """Line endings differ between Windows and Linux checkouts and carry no meaning."""
    return content.replace(b"\r\n", b"\n")


def differing_files(core: Path, backend: Path, files: tuple[str, ...] = SYNCED_FILES) -> list[str]:
    """Files that are missing on either side or whose content differs."""
    different = []
    for name in files:
        ours, theirs = backend / name, core / name
        if not (ours.is_file() and theirs.is_file()) or (
            normalise(ours.read_bytes()) != normalise(theirs.read_bytes())
        ):
            different.append(name)
    return different


def fetch_core(commit: str, target: Path, url: str = CORE_URL) -> None:
    """Check out exactly one commit of core."""

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(target), *args], check=True)

    git("init", "--quiet")
    git("fetch", "--quiet", "--depth", "1", url, commit)
    git("-c", "advice.detachedHead=false", "checkout", "--quiet", "FETCH_HEAD")


def main() -> int:
    backend = Path(__file__).resolve().parents[2]
    commit = pinned_commit((backend / "requirements.txt").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        fetch_core(commit, Path(tmp))
        different = differing_files(Path(tmp), backend)
    for name in different:
        print(f"::error file={name}::{name} differs from marketforge-ai@{commit}. Copy it from there.")
    if not different:
        print(f"OK: {', '.join(SYNCED_FILES)} match marketforge-ai@{commit}")
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
