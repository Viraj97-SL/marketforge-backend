"""Tests for scripts/ci/lock.py and for the files that must agree with each other."""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import check_core_sync  # noqa: E402
import lock  # noqa: E402

LOCK = """\
# header
aiohttp==3.0 \\
    --hash=sha256:aa \\
    --hash=sha256:bb
    # via x
model @ https://example.com/model.whl \\
    --hash=sha256:cc
"""


def test_parse_reads_requirements_and_hashes():
    assert lock.parse(LOCK) == {
        "aiohttp==3.0": {"sha256:aa", "sha256:bb"},
        "model @ https://example.com/model.whl": {"sha256:cc"},
    }


def test_comments_and_hash_order_do_not_matter():
    reordered = LOCK.replace("aa", "zz").replace("bb", "aa").replace("zz", "bb").replace("# via x", "# via y")
    assert lock.differences(lock.parse(LOCK), lock.parse(reordered)) == []


def test_every_kind_of_difference_is_named():
    current = lock.parse("a==1 --hash=sha256:aa\nb==1 --hash=sha256:bb\nc==1\n")
    expected = lock.parse("a==2 --hash=sha256:aa\nb==1 --hash=sha256:xx\nc==1\n")
    assert lock.differences(current, expected) == [
        "missing: a==2", "not needed: a==1", "other hashes: b==1", "no hash: c==1",
    ]


def test_committed_lock_is_hashed_cpu_only_and_leaves_core_out():
    locked = lock.parse((ROOT / lock.LOCK).read_text(encoding="utf-8"))
    names = {re.split(r"[=\s@\[]", requirement)[0] for requirement in locked}
    assert len(locked) > 200
    assert all(locked.values()), "every requirement needs a hash"
    assert any(re.fullmatch(r"torch==\S+\+cpu", requirement) for requirement in locked)
    assert not [name for name in names if name.startswith(("nvidia-", "cuda-"))]
    assert "marketforge-ai" not in names


def test_core_pin_is_one_line_that_the_dockerfile_and_release_script_can_read():
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if line.startswith("marketforge-ai @")]
    assert len(lines) == 1
    assert check_core_sync.pinned_commit(text) in lines[0]


def test_uv_version_is_the_same_everywhere():
    workflow = re.search(r'UV_VERSION: "([\d.]+)"', (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    built = re.search(r"^uv==([\d.]+)", (ROOT / "requirements-build.txt").read_text(encoding="utf-8"), re.M)
    source = re.search(r"^uv==([\d.]+)", (ROOT / "requirements-build.in").read_text(encoding="utf-8"), re.M)
    readme = re.search(r"uv==([\d.]+)", (ROOT / "README.md").read_text(encoding="utf-8"))
    assert workflow and built and source and readme
    assert workflow[1] == built[1] == source[1] == readme[1]
