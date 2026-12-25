"""
Shared pytest configuration.

Tests here must be hermetic: no database, API key, tracing account, network or
model of the developer's (or the CI runner's) may be used.
"""
from __future__ import annotations

import os
import socket
from typing import Any

# Redis on an unused port: DedupStore, RedisCache and RateLimiter fall back to
# their SQLite / in-memory paths, so no state leaks between tests.
os.environ["REDIS_URL"] = "redis://127.0.0.1:19999/15"

# Environment variables outrank .env in pydantic-settings, so a local .env with
# real credentials is never used. Assigned, not setdefault: a real key exported
# in the shell must not reach a test either.
os.environ["DATABASE_URL_SYNC"] = "sqlite:///./test.db"
os.environ["DATABASE_URL"] = "sqlite+aiosqlite:///./test.db"
os.environ["GEMINI_API_KEY"] = "test_key_not_real"
for _key in (
    "ADZUNA_APP_ID", "ADZUNA_APP_KEY", "REED_API_KEY", "TAVILY_API_KEY",
    "LANGCHAIN_API_KEY", "LANGSMITH_API_KEY", "SMTP_USER", "SMTP_PASSWORD",
):
    os.environ[_key] = ""
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["ENVIRONMENT"] = "development"
os.environ["HF_HUB_OFFLINE"] = "1"

# A proxy on localhost would carry requests past the guard below.
for _key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
    os.environ.pop(_key, None)
    os.environ.pop(_key.lower(), None)


# ── Network guard ─────────────────────────────────────────────────────────────

_LOOPBACK = {"127.0.0.1", "::1", "localhost", "", None}

_real_getaddrinfo = socket.getaddrinfo
_real_connect = socket.socket.connect
_real_connect_ex = socket.socket.connect_ex


class LiveNetworkBlocked(OSError):
    """A test tried to reach a host other than this machine."""


def _check(host: Any) -> None:
    if isinstance(host, bytes):
        host = host.decode()
    if host not in _LOOPBACK:
        raise LiveNetworkBlocked(f"tests may not use the network (host: {host})")


def _guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
    _check(host)
    return _real_getaddrinfo(host, *args, **kwargs)


def _guarded_connect(self: socket.socket, address: Any) -> Any:
    if isinstance(address, tuple):  # AF_UNIX addresses are plain strings
        _check(address[0])
    return _real_connect(self, address)


def _guarded_connect_ex(self: socket.socket, address: Any) -> Any:
    if isinstance(address, tuple):
        _check(address[0])
    return _real_connect_ex(self, address)


socket.getaddrinfo = _guarded_getaddrinfo
socket.socket.connect = _guarded_connect  # type: ignore[method-assign]
socket.socket.connect_ex = _guarded_connect_ex  # type: ignore[method-assign]


# ── Model guard ───────────────────────────────────────────────────────────────
# The network guard already stops a model call, but the client retries for
# seconds first. Fail at once instead: callers take the same fallback path.

from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: E402  (after the settings above)


class LiveModelBlocked(RuntimeError):
    """A test tried to call a model."""


def _no_model(self: Any, *args: Any, **kwargs: Any) -> Any:
    raise LiveModelBlocked("tests may not call a model")


async def _no_model_async(self: Any, *args: Any, **kwargs: Any) -> Any:
    raise LiveModelBlocked("tests may not call a model")


ChatGoogleGenerativeAI._generate = _no_model  # type: ignore[method-assign]
ChatGoogleGenerativeAI._stream = _no_model  # type: ignore[method-assign]
ChatGoogleGenerativeAI._agenerate = _no_model_async  # type: ignore[method-assign]
ChatGoogleGenerativeAI._astream = _no_model_async  # type: ignore[method-assign]
