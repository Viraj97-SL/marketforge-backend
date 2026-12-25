"""
MarketForge AI — FastAPI Security Middleware

Integrates Department 8 (Security & Guardrails) with the FastAPI app.
All user-facing endpoints pass through this middleware before any LLM call.

Usage:
    from api.security import SecurityMiddleware, require_clean_input
    app.add_middleware(SecurityMiddleware)
"""
from __future__ import annotations

import time
from typing import Callable, Mapping

import structlog
from fastapi import Request, Response, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from marketforge.utils.ip_hash import hash_ip
from marketforge.web.client import client_address
from marketforge.web.errors import ApiError, error_response
from marketforge.web.policy import policy_for
from marketforge.web.request_id import request_id_of

logger = structlog.get_logger(__name__)

# ── Production configuration guards ──────────────────────────────────────────

# Env vars the API process cannot safely run without in production.
REQUIRED_PRODUCTION_ENV: tuple[str, ...] = (
    "DATABASE_URL",
    "REDIS_URL",
    "GEMINI_API_KEY",
    "ALLOWED_ORIGINS",
)


def resolve_allowed_origins(raw: str, is_production: bool) -> list[str]:
    """
    Parse the comma-separated ALLOWED_ORIGINS value.

    Production must name explicit origins — an unset value or "*" raises so a
    misconfigured deploy fails its healthcheck instead of serving open CORS.
    Development falls back to "*" for local convenience.
    """
    # Browsers send Origin without a trailing slash — normalise so "https://x.com/" still matches
    origins = [o.strip().rstrip("/") for o in raw.split(",") if o.strip().rstrip("/")]
    if not is_production:
        return origins or ["*"]
    if not origins:
        raise RuntimeError("ALLOWED_ORIGINS must be set in production (comma-separated origins)")
    if "*" in origins:
        raise RuntimeError("ALLOWED_ORIGINS must not contain a wildcard in production")
    insecure = [o for o in origins if not o.startswith("https://")]
    if insecure:
        raise RuntimeError(f"ALLOWED_ORIGINS must use https:// in production: {insecure}")
    return origins


def missing_production_secrets(env: Mapping[str, str]) -> list[str]:
    """Return the required production env vars that are unset or blank, in declared order."""
    return [name for name in REQUIRED_PRODUCTION_ENV if not env.get(name, "").strip()]


# ── Request body limit ───────────────────────────────────────────────────────

MAX_BODY_BYTES = 64 * 1024
# The file scan allows 5 MB; the rest is room for the multipart wrapping.
MAX_BODY_BYTES_BY_PATH: Mapping[str, int] = {"/api/v1/career/cv-analyse": 6 * 1024 * 1024}


class BodySizeLimitMiddleware:
    """
    Refuse request bodies over a limit before they are held in memory.

    Register it before CORSMiddleware, so refusals carry CORS headers and the
    browser can read them.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = MAX_BODY_BYTES_BY_PATH.get(scope["path"], MAX_BODY_BYTES)
        declared = dict(scope["headers"]).get(b"content-length", b"0")
        if not declared.isdigit():
            await error_response("bad_request", request_id_of(scope))(scope, receive, send)
            return
        if int(declared) > limit:
            await error_response("body_too_large", request_id_of(scope))(scope, receive, send)
            return
        await self.app(scope, self._counted(receive, limit), send)

    @staticmethod
    def _counted(receive: Receive, limit: int) -> Receive:
        """Wrap receive so a body sent without a length is cut off at the limit."""
        received = 0

        async def counted_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > limit:
                raise ApiError("body_too_large")
            return message

        return counted_receive


class SecurityMiddleware(BaseHTTPMiddleware):
    """
    Starlette middleware that enforces:
    1. Security and cache headers on all responses
    2. A safe reply for errors that no handler caught

    Rate limits are applied by rate_limit_middleware in main.py.

    Note: The deep input validation (injection detection, PII scrubbing)
    is handled by SecurityLeadAgent inside each endpoint handler, not here.
    This middleware handles the HTTP layer only — fast, synchronous checks.
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.time()
        path = request.url.path

        # ── Process request ───────────────────────────────────────────────────
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.error("security.unhandled_exception", path=path, error_type=type(exc).__name__)
            response = error_response("internal_error", request_id_of(request.scope))

        # ── Security headers ──────────────────────────────────────────────────
        duration_ms = round((time.time() - start) * 1000)
        response.headers["X-Content-Type-Options"]    = "nosniff"
        response.headers["X-Frame-Options"]           = "DENY"
        response.headers["X-XSS-Protection"]          = "1; mode=block"
        response.headers["Referrer-Policy"]           = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"]   = "default-src 'none'; frame-ancestors 'none'"
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        response.headers["Permissions-Policy"]        = "geolocation=(), microphone=(), camera=()"
        response.headers["X-Response-Time-Ms"]        = str(duration_ms)
        response.headers["Cache-Control"]             = self._cache_rule(path, response.status_code)

        if duration_ms > 10_000:
            logger.warning("security.slow_request", path=path, ip=hash_ip(client_address(request)), ms=duration_ms)

        return response

    @staticmethod
    def _cache_rule(path: str, status_code: int) -> str:
        """Errors and replies made for one person are never kept by a cache."""
        if status_code >= 400 or policy_for(path).no_store:
            return "no-store"
        return "public, max-age=300"


# ── Dependency injection helpers for endpoint handlers ───────────────────────

async def validate_career_input(
    raw_input: dict,
    request: Request,
) -> tuple[bool, dict, str | None]:
    """
    Dependency used by the career advisor endpoint.
    Runs the full SecurityLeadAgent pipeline on user input.
    Returns (accepted, sanitised_input, rejection_reason).
    """
    client_ip = client_address(request)
    try:
        from marketforge.agents.security.lead_agent import validate_user_input
        return await validate_user_input(raw_input, source_ip=client_ip)
    except Exception as exc:
        logger.error("security.validate_career_input.failed", error_type=type(exc).__name__)
        # Fail closed — reject on error rather than passing unsafe input
        return False, {}, "security_check_failed"


def require_clean_input(accepted: bool, rejection_reason: str | None) -> None:
    """
    Raises HTTPException 400 if the security validation rejected the input.
    Call this after validate_career_input() in the endpoint handler.
    """
    if not accepted:
        raise HTTPException(
            status_code=400,
            detail={
                "error":   "input_rejected",
                "reason":  rejection_reason or "security_validation_failed",
                "message": "Your input could not be processed. Please check your input and try again.",
            },
        )


async def sanitise_output(text: str) -> tuple[str, list[str]]:
    """
    Run output guardrails (PII scrub, salary sanity check) before serving.
    Returns (sanitised_text, warnings).
    """
    try:
        from marketforge.agents.security.guardrails import validate_output
        return validate_output(text)
    except Exception as exc:
        logger.warning("security.sanitise_output.failed", error_type=type(exc).__name__)
        return text, []
