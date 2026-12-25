"""
Fail on a known vulnerability that has no dated exception (SPEC-002 FR-4).

Reads a fully pinned requirements file, asks pip-audit about each package, and
compares the answer with .github/audit-exceptions.toml. An exception needs an id,
a package, a reason and an expiry date at most 90 days away; an expired one fails.

Usage: python scripts/ci/audit_dependencies.py PINNED_REQUIREMENTS
       (needs the pip-audit command on PATH)
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import tomllib
from datetime import date, timedelta
from pathlib import Path
from typing import Any

EXCEPTIONS_FILE = Path(__file__).resolve().parents[2] / ".github" / "audit-exceptions.toml"
MAX_DAYS = 90

# Installed from a commit or a release file, so the advisory database cannot know them.
NOT_ON_PYPI = {"marketforge-ai", "en-core-web-sm"}

_PINNED = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^\s;\\]+)")
_DIRECT = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?\s*@\s")


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def auditable_pins(requirements: str) -> list[str]:
    """
    name==version lines, without hashes.

    The local part is dropped (2.16.0+cpu -> 2.16.0): advisories are recorded
    against the public version, and pip-audit skips a version PyPI does not list.
    """
    pins = []
    for line in requirements.splitlines():
        if not line.strip() or line.startswith((" ", "\t", "#", "-")):
            continue  # comments, hashes and options such as --index-url
        if match := _PINNED.match(line):
            pins.append(f"{canonical(match[1])}=={match[2].split('+')[0]}")
        elif (match := _DIRECT.match(line)) and canonical(match[1]) in NOT_ON_PYPI:
            continue
        else:
            raise ValueError(f"not a pinned requirement: {line.strip()}")
    if not pins:
        raise ValueError("no pinned requirements found")
    return pins


def exception_errors(exceptions: list[dict[str, Any]], today: date) -> list[str]:
    """Problems with the exceptions file itself."""
    errors = []
    for entry in exceptions:
        label = f"exception {entry.get('id', '<no id>')}"
        missing = [key for key in ("id", "package", "reason", "expires") if not entry.get(key)]
        if missing:
            errors.append(f"{label}: missing {', '.join(missing)}")
        elif type(entry["expires"]) is not date:
            errors.append(f"{label}: expires must be a plain date, such as 2027-01-31")
        elif entry["expires"] < today:
            errors.append(f"{label}: expired on {entry['expires']}")
        elif entry["expires"] > today + timedelta(days=MAX_DAYS):
            errors.append(f"{label}: expires more than {MAX_DAYS} days from now ({entry['expires']})")
    return errors


def evaluate(
    report: dict[str, Any], exceptions: list[dict[str, Any]], today: date
) -> tuple[list[str], list[str]]:
    """(errors, notes) for a pip-audit JSON report."""
    errors = exception_errors(exceptions, today)
    notes = []
    allowed = {(canonical(str(e.get("package", ""))), e.get("id")) for e in exceptions}
    used = set()
    reported = set()

    for dep in report["dependencies"]:
        package = canonical(dep["name"])
        if "skip_reason" in dep:
            errors.append(f"{package}: not audited ({dep['skip_reason']})")
            continue
        for vuln in dep["vulns"]:
            ids = {vuln["id"], *vuln.get("aliases", [])}
            matches = {(package, i) for i in ids} & allowed
            used |= matches
            if matches or (package, vuln["id"]) in reported:
                continue
            reported.add((package, vuln["id"]))
            fixed = ", ".join(vuln.get("fix_versions", [])) or "none"
            errors.append(
                f"{package} {dep['version']}: {vuln['id']} "
                f"({', '.join(vuln.get('aliases', []))}), fixed in: {fixed}"
            )

    for package, vuln_id in sorted(allowed - used, key=str):
        notes.append(f"exception {vuln_id} for {package} matches nothing now: remove it")
    return errors, notes


def run_pip_audit(pins: list[str]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        pinned, output = Path(tmp) / "requirements.txt", Path(tmp) / "report.json"
        pinned.write_text("\n".join(pins) + "\n", encoding="utf-8")
        result = subprocess.run(
            [
                "pip-audit", "--disable-pip", "--no-deps", "--progress-spinner", "off",
                "--requirement", str(pinned), "--format", "json", "--output", str(output),
            ],
            capture_output=True,
            text=True,
        )
        # 0 = clean, 1 = findings or an error. Only a written report tells them apart.
        if result.returncode not in (0, 1) or not output.exists():
            raise RuntimeError(f"pip-audit failed ({result.returncode}): {result.stderr[-2000:]}")
        report: dict[str, Any] = json.loads(output.read_text(encoding="utf-8"))
    if len(report["dependencies"]) != len(pins):
        raise RuntimeError(f"pip-audit covered {len(report['dependencies'])} of {len(pins)} packages")
    return report


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: audit_dependencies.py PINNED_REQUIREMENTS", file=sys.stderr)
        return 2
    pins = auditable_pins(Path(argv[0]).read_text(encoding="utf-8"))
    exceptions = tomllib.loads(EXCEPTIONS_FILE.read_text(encoding="utf-8")).get("exception", [])
    errors, notes = evaluate(run_pip_audit(pins), exceptions, date.today())
    for note in notes:
        print(f"::warning::{note}")
    for error in errors:
        print(f"::error::{error}")
    print(f"{len(pins)} packages audited, {len(exceptions)} exceptions, {len(errors)} errors")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
