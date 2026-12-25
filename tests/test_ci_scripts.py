"""Tests for the CI gates in scripts/ci and for the network guard in conftest.py."""
from __future__ import annotations

import socket
import sys
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import audit_dependencies as audit  # noqa: E402
import check_core_location  # noqa: E402
import check_core_sync as sync  # noqa: E402
import check_imports  # noqa: E402

SHA = "a" * 40
TODAY = date(2027, 1, 1)


# ── check_core_sync ───────────────────────────────────────────────────────────


def _tree(root: Path, main: bytes, security: bytes) -> Path:
    (root / "api").mkdir(parents=True)
    (root / "api/main.py").write_bytes(main)
    (root / "api/security.py").write_bytes(security)
    return root


def test_pin_is_read_from_the_line_the_release_script_rewrites():
    text = f"# note\nmarketforge-ai @ git+https://github.com/Viraj97-SL/marketforge-ai.git@{SHA}\nhttpx\n"
    assert sync.pinned_commit(text) == SHA


@pytest.mark.parametrize("text", [
    "marketforge-ai @ git+https://github.com/x/marketforge-ai.git@main",
    "marketforge-ai @ git+https://github.com/x/marketforge-ai.git@abc1234",
    f"# marketforge-ai.git@{SHA}",
    f"marketforge-ai.git@{SHA}\nmarketforge-ai.git@{'b' * 40}",
    "",
])
def test_pin_must_be_one_full_commit(text):
    with pytest.raises(ValueError):
        sync.pinned_commit(text)


def test_line_endings_are_ignored(tmp_path):
    core = _tree(tmp_path / "core", b"a\nb\n", b"c\n")
    backend = _tree(tmp_path / "backend", b"a\r\nb\r\n", b"c\n")
    assert sync.differing_files(core, backend) == []


def test_changed_file_is_named(tmp_path):
    core = _tree(tmp_path / "core", b"a\n", b"limit = 10\n")
    backend = _tree(tmp_path / "backend", b"a\n", b"limit = 99\n")
    assert sync.differing_files(core, backend) == ["api/security.py"]


def test_missing_file_is_named(tmp_path):
    core = _tree(tmp_path / "core", b"a\n", b"c\n")
    (core / "api/main.py").unlink()
    backend = _tree(tmp_path / "backend", b"a\n", b"c\n")
    assert sync.differing_files(core, backend) == ["api/main.py"]


# ── check_imports ─────────────────────────────────────────────────────────────


def test_working_imports_pass():
    source = "import os.path\ndef job():\n    from json import loads\n    from concurrent import futures\n"
    assert check_imports.broken_imports(source, "x.py") == []


def test_lazy_import_of_a_missing_module_is_found():
    source = "import os\ndef job():\n    try:\n        import no_such_module_xyz\n    except ValueError:\n        pass\n"
    [(line, reason)] = check_imports.broken_imports(source, "x.py")
    assert line == 4
    assert "no_such_module_xyz" in reason


def test_lazy_import_of_a_missing_name_is_found():
    [(line, reason)] = check_imports.broken_imports("def job():\n    from json import nope\n", "x.py")
    assert line == 2
    assert "nope" in reason


def test_every_import_in_the_worker_resolves():
    source = (ROOT / "worker.py").read_text(encoding="utf-8")
    assert "    from marketforge." in source, "worker.py no longer imports lazily: update this test"
    assert check_imports.broken_imports(source, "worker.py") == []


# ── check_core_location ───────────────────────────────────────────────────────


def test_modules_outside_the_installed_package_are_named(tmp_path):
    installed = tmp_path / "site-packages" / "marketforge"
    files = {
        "marketforge": str(installed / "__init__.py"),
        "marketforge.memory": str(tmp_path / "src" / "marketforge" / "memory" / "__init__.py"),
        "marketforge.agents": None,
    }
    wrong = check_core_location.outside(files, installed)
    assert [line.split(":")[0] for line in wrong] == ["marketforge.agents", "marketforge.memory"]


# ── audit_dependencies ────────────────────────────────────────────────────────


def _report(vulns: list[dict], name: str = "Some_Pkg") -> dict:
    return {"dependencies": [{"name": name, "version": "1.0", "vulns": vulns}]}


def _exception(**changes) -> dict:
    return {"id": "CVE-1", "package": "some-pkg", "reason": "why", "expires": date(2027, 2, 1)} | changes


VULN = {"id": "PYSEC-1", "aliases": ["CVE-1"], "fix_versions": ["1.1"]}


def test_pins_drop_hashes_extras_and_local_versions():
    text = (
        "# header\n--index-url https://pypi.org/simple\n"
        "torch==2.16.0+cpu \\\n    --hash=sha256:aa\n    # via x\n"
        "Foo_Bar[extra]==1.0 ; python_version >= '3.11'\n"
        "marketforge-ai @ git+https://example.com/x.git@abc\n"
    )
    assert audit.auditable_pins(text) == ["torch==2.16.0", "foo-bar==1.0"]


@pytest.mark.parametrize("text", ["httpx>=0.27\n", "other @ https://example.com/other.whl\n", "# nothing\n"])
def test_anything_that_cannot_be_audited_is_refused(text):
    with pytest.raises(ValueError):
        audit.auditable_pins(text)


def test_unlisted_vulnerability_fails_and_shows_the_fix():
    errors, _ = audit.evaluate(_report([VULN]), [], TODAY)
    assert len(errors) == 1
    assert "PYSEC-1" in errors[0] and "1.1" in errors[0]


def test_listed_vulnerability_passes_by_any_alias():
    assert audit.evaluate(_report([VULN]), [_exception()], TODAY) == ([], [])


def test_exception_covers_only_its_own_package():
    errors, _ = audit.evaluate(_report([VULN], name="other"), [_exception()], TODAY)
    assert len(errors) == 1


def test_package_that_was_skipped_fails():
    report = {"dependencies": [{"name": "x", "skip_reason": "not found on PyPI"}]}
    errors, _ = audit.evaluate(report, [], TODAY)
    assert "not audited" in errors[0]


@pytest.mark.parametrize(("changes", "message"), [
    ({"expires": date(2026, 12, 31)}, "expired"),
    ({"expires": date(2027, 4, 2)}, "more than 90 days"),
    ({"expires": "2027-02-01"}, "plain date"),
    ({"reason": ""}, "missing reason"),
])
def test_bad_exception_fails(changes, message):
    errors, _ = audit.evaluate(_report([VULN]), [_exception(**changes)], TODAY)
    assert len(errors) == 1
    assert message in errors[0]


def test_last_valid_day_and_longest_term_pass():
    for expires in (TODAY, date(2027, 4, 1)):
        assert audit.evaluate(_report([VULN]), [_exception(expires=expires)], TODAY)[0] == []


def test_exception_that_matches_nothing_is_reported():
    errors, notes = audit.evaluate(_report([]), [_exception()], TODAY)
    assert errors == []
    assert "remove it" in notes[0]


# ── conftest network guard ────────────────────────────────────────────────────


def test_network_is_blocked():
    with pytest.raises(OSError, match="tests may not use the network"):
        socket.create_connection(("example.com", 443), timeout=1)
    with socket.socket() as sock, pytest.raises(OSError, match="tests may not use the network"):
        sock.connect(("192.0.2.1", 443))


async def test_model_calls_are_blocked():
    from langchain_google_genai import ChatGoogleGenerativeAI

    model = ChatGoogleGenerativeAI(model="gemini-test", google_api_key="test_key_not_real")
    with pytest.raises(RuntimeError, match="tests may not call a model"):
        model.invoke("hello")
    with pytest.raises(RuntimeError, match="tests may not call a model"):
        await model.ainvoke("hello")
