"""
Check the live site after a release (SPEC-002 FR-14).

Reads health, the market snapshot, one job and one page, confirms that the
website may call the API, and confirms that the address without www still
works. Every request is a plain read: none of these addresses calls a model.

Usage: python scripts/ci/release_check.py
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from typing import Any, NamedTuple
from urllib.error import HTTPError
from urllib.request import Request, urlopen

API = "https://marketforge-backend.up.railway.app/api/v1"
SITE = "https://www.marketforge.digital"
BARE_SITE = "https://marketforge.digital"

ATTEMPTS = 3
RETRY_WAIT_S = 15.0
TIMEOUT_S = 10.0


class Reply(NamedTuple):
    status: int
    body: str
    final_url: str
    allowed_origin: str | None = None


Fetch = Callable[..., Reply]


def fetch_live(url: str, origin: str | None = None) -> Reply:
    headers = {"User-Agent": "marketforge-release-check"}
    if origin:
        headers["Origin"] = origin
    try:
        with urlopen(Request(url, headers=headers), timeout=TIMEOUT_S) as response:  # noqa: S310
            body = response.read().decode("utf-8", errors="replace")
            allowed = response.headers.get("Access-Control-Allow-Origin")
            return Reply(response.status, body, response.geturl(), allowed)
    except HTTPError as error:
        return Reply(error.code, "", url)


class CheckFailedError(Exception):
    """The live site answered, but not as a working release should."""


def _require(condition: object, problem: str) -> None:
    if not condition:
        raise CheckFailedError(problem)


def _json_object(reply: Reply) -> dict[str, Any]:
    _require(reply.status == 200, f"HTTP {reply.status}")
    try:
        data = json.loads(reply.body)
    except ValueError as error:
        raise CheckFailedError("the reply is not JSON") from error
    if not isinstance(data, dict):
        raise CheckFailedError("the reply is not a JSON object")
    return data


def check_health(fetch: Fetch) -> None:
    data = _json_object(fetch(f"{API}/health"))
    # "stale" is normal between the Thursday and Tuesday runs; "degraded" is not.
    _require(data.get("status") in ("healthy", "stale"), f"status is {data.get('status')!r}")
    _require(data.get("jobs_total"), "no jobs in the database")


def check_website_access(fetch: Fetch) -> None:
    reply = fetch(f"{API}/health", origin=SITE)
    _require(reply.allowed_origin == SITE, f"{SITE} may not call the API")


def check_snapshot(fetch: Fetch) -> None:
    data = _json_object(fetch(f"{API}/market/snapshot"))
    _require("job_count" in data and data.get("week_start"), "the snapshot is incomplete")


def check_jobs(fetch: Fetch) -> None:
    data = _json_object(fetch(f"{API}/jobs?page=1&page_size=1"))
    _require(data.get("jobs"), "the job list is empty")


def check_page(fetch: Fetch) -> None:
    reply = fetch(f"{SITE}/market")
    _require(reply.status == 200, f"HTTP {reply.status}")
    _require("MarketForge" in reply.body, "the page is not the expected one")


def check_bare_address(fetch: Fetch) -> None:
    reply = fetch(f"{BARE_SITE}/")
    _require(reply.status == 200, f"HTTP {reply.status}")
    _require(reply.final_url.startswith(SITE), f"leads to {reply.final_url}, not {SITE}")


CHECKS: dict[str, Callable[[Fetch], None]] = {
    "health": check_health,
    "website access": check_website_access,
    "snapshot": check_snapshot,
    "jobs": check_jobs,
    "page": check_page,
    "bare address": check_bare_address,
}


def run_checks(fetch: Fetch) -> dict[str, str]:
    """The failed checks, each with its reason."""
    problems = {}
    for name, check in CHECKS.items():
        try:
            check(fetch)
        except (CheckFailedError, OSError) as error:  # OSError: refused, timed out, bad certificate
            problems[name] = str(error)
    return problems


def main(
    fetch_for_attempt: Callable[[], Fetch] = lambda: fetch_live,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    problems: dict[str, str] = {}
    for attempt in range(ATTEMPTS):
        if attempt:
            sleep(RETRY_WAIT_S)
        problems = run_checks(fetch_for_attempt())
        if not problems:
            print(f"The live site works: {', '.join(CHECKS)}")
            return 0
        print(f"Attempt {attempt + 1} of {ATTEMPTS}: {problems}")
    for name, reason in problems.items():
        print(f"::error::{name}: {reason}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
