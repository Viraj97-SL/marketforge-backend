"""Tests for scripts/ci/release_check.py (SPEC-002 FR-14, AC-10). No network."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from urllib.error import URLError

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "ci"))

import release_check as rc  # noqa: E402

GOOD: dict[str, rc.Reply] = {
    f"{rc.API}/health": rc.Reply(
        200, json.dumps({"status": "healthy", "jobs_total": 5}), f"{rc.API}/health", rc.SITE
    ),
    f"{rc.API}/market/snapshot": rc.Reply(
        200, json.dumps({"week_start": "2026-12-21", "job_count": 3}), f"{rc.API}/market/snapshot"
    ),
    f"{rc.API}/jobs?page=1&page_size=1": rc.Reply(
        200, json.dumps({"jobs": [{"job_id": "a"}], "total": 5}), f"{rc.API}/jobs"
    ),
    f"{rc.SITE}/market": rc.Reply(200, "<title>MarketForge AI</title>", f"{rc.SITE}/market"),
    f"{rc.BARE_SITE}/": rc.Reply(200, "<title>MarketForge AI</title>", f"{rc.SITE}/"),
}


def _fetch(changes: dict[str, rc.Reply | Exception] | None = None) -> Callable[..., rc.Reply]:
    replies: dict[str, rc.Reply | Exception] = {**GOOD, **(changes or {})}

    def fetch(url: str, origin: str | None = None) -> rc.Reply:
        reply = replies[url]
        if isinstance(reply, Exception):
            raise reply
        return reply

    return fetch


def test_a_working_release_passes() -> None:
    assert rc.run_checks(_fetch()) == {}


def test_a_snapshot_error_fails_only_the_snapshot_check() -> None:
    url = f"{rc.API}/market/snapshot"
    problems = rc.run_checks(_fetch({url: rc.Reply(500, "oops", url)}))
    assert problems == {"snapshot": "HTTP 500"}


@pytest.mark.parametrize(
    ("url", "reply", "check"),
    [
        (
            f"{rc.API}/health",
            rc.Reply(200, '{"status": "degraded", "jobs_total": 0}', "", rc.SITE),
            "health",
        ),
        (
            f"{rc.API}/health",
            rc.Reply(200, '{"status": "healthy", "jobs_total": 5}', "", None),
            "website access",
        ),
        (
            f"{rc.API}/jobs?page=1&page_size=1",
            rc.Reply(200, '{"jobs": [], "total": 0}', ""),
            "jobs",
        ),
        (f"{rc.API}/market/snapshot", rc.Reply(200, "not json", ""), "snapshot"),
        (f"{rc.API}/market/snapshot", rc.Reply(200, "[]", ""), "snapshot"),
        (f"{rc.SITE}/market", rc.Reply(200, "blank", ""), "page"),
        (f"{rc.BARE_SITE}/", rc.Reply(200, "MarketForge", f"{rc.BARE_SITE}/"), "bare address"),
        (f"{rc.BARE_SITE}/", URLError("certificate verify failed"), "bare address"),
    ],
)
def test_each_fault_is_reported_by_its_own_check(
    url: str, reply: rc.Reply | Exception, check: str
) -> None:
    assert list(rc.run_checks(_fetch({url: reply}))) == [check]


def test_data_older_than_three_days_is_not_a_failed_release() -> None:
    # Jobs are collected on Tuesday and Thursday, so "stale" is normal by Sunday.
    url = f"{rc.API}/health"
    reply = rc.Reply(200, '{"status": "stale", "jobs_total": 5}', url, rc.SITE)
    assert rc.run_checks(_fetch({url: reply})) == {}


def test_a_brief_fault_is_retried_and_a_lasting_one_fails(
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = f"{rc.API}/market/snapshot"
    broken = _fetch({url: rc.Reply(502, "", url)})
    waits: list[float] = []
    fetchers = iter([broken, _fetch()])
    assert rc.main(fetch_for_attempt=lambda: next(fetchers), sleep=waits.append) == 0
    assert waits == [rc.RETRY_WAIT_S]

    assert rc.main(fetch_for_attempt=lambda: broken, sleep=waits.append) == 1
    assert "::error::snapshot: HTTP 502" in capsys.readouterr().out


def test_the_slowest_failure_is_reported_within_five_minutes() -> None:
    slowest = rc.ATTEMPTS * len(rc.CHECKS) * rc.TIMEOUT_S + (rc.ATTEMPTS - 1) * rc.RETRY_WAIT_S
    assert slowest <= 240


def test_no_checked_address_can_call_a_model() -> None:
    assert not [url for url in GOOD if "career" in url or "cv" in url]
