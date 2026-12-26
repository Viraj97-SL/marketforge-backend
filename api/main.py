"""
MarketForge AI — FastAPI Application

Endpoints:
  POST /api/v1/career/analyse     — personalised career advice (LLM-backed)
  POST /api/v1/career/cv-analyse  — CV upload → ATS score + career gap plan
  GET  /api/v1/market/skills      — top skills by role category (all-time by default, or ?week=/?days=)
  GET  /api/v1/market/roles       — top roles by job demand (all-time by default, or ?days=)
  GET  /api/v1/market/skill-cooccurrence — skills that pair together in the same postings
  GET  /api/v1/market/skill-matrix — top-24 skill co-occurrence matrix + clustering leaf order
  GET  /api/v1/market/skill-history — per-skill weekly job-count history (sparklines)
  GET  /api/v1/market/salary      — salary benchmarks
  GET  /api/v1/market/salary-histogram — binned distribution of stated salaries
  GET  /api/v1/market/snapshot    — full weekly market snapshot
  GET  /api/v1/market/trending    — rising / declining skill lists
  GET  /api/v1/health             — pipeline health and data freshness
  POST /mcp                       — the market figures as tools for Claude (marketforge.market_mcp)
  GET  /metrics                   — Prometheus metrics endpoint (needs METRICS_TOKEN)

All user inputs pass through SecurityGuardrails before any LLM call.
Rate limits and access rules of every route: marketforge.web.policy.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from contextlib import asynccontextmanager, suppress
from datetime import date
from typing import Annotated, Any, Literal

# First, so that nothing can start a trace while the other modules load
from marketforge.memory.skill_rows import found_skills
from marketforge.web.startup import clean_daily, disable_llm_tracing, limit_query_time
disable_llm_tracing()

import structlog
from fastapi import FastAPI, File, Query, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from starlette.routing import Route
from pydantic import BaseModel, Field, StringConstraints
from marketforge.connectors.adverts import shown_jobs
from marketforge.nlp.pay import MAX_PAY, MIN_PAY

from marketforge.agents.security.guardrails import clean_prompt_value, validate_input
from marketforge.config.settings import settings
from marketforge.market_mcp import MarketData, MarketTools, McpEndpoint, build_server
from marketforge.memory.postgres import get_sync_engine, init_database
from marketforge.memory.redis_cache import DashboardCache, RateLimiter
from marketforge.memory.security_log import clean_security_log
from marketforge.utils.ip_hash import rate_limit_id
from marketforge.utils.logger import setup_logging
from marketforge.web.cached_value import CachedValue
from marketforge.web.client import client_address
from marketforge.web.errors import ApiError, cv_error, error_response, install_error_handlers
from marketforge.web.filters import (
    MAX_PAGE,
    DaysFilter,
    LevelFilter,
    LocationFilter,
    PageFilter,
    RoleFilter,
    SkillListFilter,
    SourceFilter,
    StatusFilter,
    WeekFilter,
    WorkModelFilter,
    is_set,
)
from marketforge.web.metrics_access import may_read_metrics
from marketforge.web.policy import exceeded_limit, policy_for
from marketforge.web.request_id import RequestIdMiddleware, request_id_of
from api.security import (
    BodySizeLimitMiddleware,
    SecurityMiddleware,
    missing_production_secrets,
    resolve_allowed_origins,
)

logger  = structlog.get_logger(__name__)
cache   = DashboardCache()
limiter = RateLimiter()

# Lazy-loaded SBERT model — cached for the lifetime of the process
_sbert_model = None

def _get_sbert():
    global _sbert_model
    if _sbert_model is None:
        from sentence_transformers import SentenceTransformer
        _sbert_model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")
    return _sbert_model


# ── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    if settings.is_production:
        missing = missing_production_secrets(os.environ)
        if missing:
            # Names only — never log secret values
            logger.error("api.startup.missing_secrets", missing=missing)
            raise RuntimeError(f"Missing required production env vars: {', '.join(missing)}")
    init_database()
    engine = get_sync_engine()
    await asyncio.to_thread(clean_security_log, engine)
    limit_query_time(engine)
    _health.clear()
    # Pre-warm SBERT so both gunicorn workers have the model loaded before
    # handling requests — prevents 30s+ cold-start on the first CV analysis.
    try:
        await asyncio.to_thread(_get_sbert)
        logger.info("sbert.warmed")
    except Exception as exc:
        logger.warning("sbert.warm_failed", error_type=type(exc).__name__)
    logger.info("api.startup", version="0.1.0", env=settings.environment)
    cleaning = asyncio.create_task(clean_daily(engine))
    async with mcp_endpoint.running(settings.api.mcp_enabled):
        yield
    cleaning.cancel()
    with suppress(asyncio.CancelledError):
        await cleaning
    logger.info("api.shutdown")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="MarketForge AI",
    description="UK AI Job Market Intelligence Platform — public API",
    version="0.1.0",
    lifespan=lifespan,
    docs_url="/docs" if not settings.is_production else None,
    openapi_url="/openapi.json" if not settings.is_production else None,
    redoc_url=None,
)

install_error_handlers(app)

_ALLOWED_ORIGINS = resolve_allowed_origins(os.getenv("ALLOWED_ORIGINS", ""), settings.is_production)
# Optional, e.g. ^https://marketforge-frontend-[a-z0-9-]+\.vercel\.app$ for Vercel previews
_ALLOWED_ORIGIN_REGEX = os.getenv("ALLOWED_ORIGIN_REGEX") or None

# CORSMiddleware must be registered BEFORE SecurityMiddleware so it becomes the
# inner layer in the ASGI stack. FastAPI applies middleware LIFO, so the last
# add_middleware call becomes outermost. SecurityMiddleware uses BaseHTTPMiddleware
# which reconstructs the ASGI response and breaks CORSMiddleware's header injection
# when SecurityMiddleware is the inner layer.
#
# Correct ASGI stack (request path):
#   RequestIdMiddleware (outer) → rate_limit_middleware → SecurityMiddleware → CORSMiddleware →
#   BodySizeLimitMiddleware → route handlers
app.add_middleware(BodySizeLimitMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_origin_regex=_ALLOWED_ORIGIN_REGEX,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
    allow_credentials=False,
)
app.add_middleware(SecurityMiddleware)


# ── Rate limit middleware ─────────────────────────────────────────────────────
# Registered via @app.middleware AFTER CORSMiddleware, so this is outside it and
# refuses before any of the body is read. Its own responses never pass through
# CORSMiddleware and must carry CORS headers themselves, or browsers report a
# CORS error instead of the 429.

def _cors_headers_for(request: Request) -> dict[str, str]:
    """Mirror CORSMiddleware's allow-list decision for responses produced outside it."""
    origin = request.headers.get("origin")
    if not origin:
        return {}
    if "*" in _ALLOWED_ORIGINS:
        return {"Access-Control-Allow-Origin": "*"}
    if origin in _ALLOWED_ORIGINS or (
        _ALLOWED_ORIGIN_REGEX and re.fullmatch(_ALLOWED_ORIGIN_REGEX, origin)
    ):
        return {"Access-Control-Allow-Origin": origin, "Vary": "Origin"}
    return {}


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    # CORS preflights are answered by CORSMiddleware without reaching a handler —
    # don't spend rate-limit budget on them or block them when Redis is down
    if request.method == "OPTIONS" and "access-control-request-method" in request.headers:
        return await call_next(request)
    policy = policy_for(request.url.path)
    exceeded = exceeded_limit(limiter, policy, rate_limit_id(client_address(request)))
    if exceeded is None:
        return await call_next(request)
    logger.info("api.rate_limited", bucket=policy.bucket, limit=exceeded.requests, window_s=exceeded.window_s)
    headers = {**_cors_headers_for(request), "Retry-After": str(exceeded.window_s)}
    return error_response("rate_limited", request_id_of(request.scope), headers)


# Last, so that it is the outermost layer: every reply gets an ID
app.add_middleware(RequestIdMiddleware)


# ── Request / Response models ─────────────────────────────────────────────────

SkillName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
ExperienceLevel = Literal["junior", "mid", "senior", "lead"]


class UserProfile(BaseModel):
    skills:           list[SkillName] = Field(min_length=1,  max_length=50,  description="Your current skills")
    target_role:      str        = Field(min_length=2,  max_length=100, description="Target role type")
    experience_level: ExperienceLevel = Field(default="mid", description="junior / mid / senior / lead")
    location:         str        = Field(default="London", max_length=100)
    visa_sponsorship: bool       = Field(default=False, description="Whether you need visa sponsorship")
    free_text:        str | None = Field(default=None, max_length=2000, description="Optional background context")


class CareerIntelligenceReport(BaseModel):
    market_match_pct:        int
    market_match_sample_size: int              # postings sampled; 0 = insufficient data, market_match_pct is a placeholder
    match_distribution:   dict[str, float]    # strong / moderate / weak
    top_skill_gaps:       list[dict[str, Any]]
    sector_fit:           list[dict[str, Any]]
    salary_expectation:   dict[str, Any]
    action_plan_90d:      list[str]
    narrative_summary:    str
    security_warnings:    list[str]


class MarketSnapshotResponse(BaseModel):
    week_start:       str
    role_category:    str
    job_count:        int
    top_skills:       dict[str, int]
    salary_p25:       float | None
    salary_p50:       float | None
    salary_p75:       float | None
    sponsorship_rate: float
    computed_at:      str


class HealthResponse(BaseModel):
    status:           str
    last_ingestion:   str | None
    data_freshness_h: float | None
    jobs_total:       int
    version:          str


# ── Career Advisor endpoint ───────────────────────────────────────────────────

@app.post(
    "/api/v1/career/analyse",
    response_model=CareerIntelligenceReport,
    summary="Personalised career gap analysis",
    description="Analyses your profile against current market data. No data is persisted.",
)
async def analyse_career(profile: UserProfile, request: Request, fastapi_response: Response) -> CareerIntelligenceReport:
    ip = client_address(request)

    # ── Security gate ─────────────────────────────────────────────────────────
    all_text = " ".join(profile.skills) + " " + profile.target_role + " " + (profile.free_text or "")
    sec_result = validate_input(all_text, field_name="profile", source_ip=ip)
    if not sec_result.allowed:
        raise ApiError("input_rejected")

    # ── Market match via SBERT + ChromaDB ────────────────────────────────────
    match_pct, match_dist, match_sample_size = await asyncio.to_thread(_compute_market_match, profile.skills, profile.target_role)

    # ── Skill gap analysis ────────────────────────────────────────────────────
    skill_gaps            = await asyncio.to_thread(_compute_skill_gaps, profile.skills, profile.target_role)

    # ── Sector fit ────────────────────────────────────────────────────────────
    sector_fit = _compute_sector_fit(profile.skills)

    # ── Salary expectation ────────────────────────────────────────────────────
    salary_exp = await asyncio.to_thread(_fetch_salary_expectation, profile.target_role, profile.experience_level, profile.location)

    # ── LLM narrative synthesis ───────────────────────────────────────────────
    narrative, action_plan = await _generate_career_narrative(
        profile, match_pct if match_sample_size else None, skill_gaps, sector_fit, salary_exp
    )

    # ── Output guardrails ─────────────────────────────────────────────────────
    from marketforge.agents.security.guardrails import validate_output
    narrative, sec_warnings = validate_output(narrative)

    return CareerIntelligenceReport(
        market_match_pct=round(match_pct),
        market_match_sample_size=match_sample_size,
        match_distribution=match_dist,
        top_skill_gaps=skill_gaps[:5],
        sector_fit=sector_fit[:3],
        salary_expectation=salary_exp,
        action_plan_90d=action_plan,
        narrative_summary=narrative,
        security_warnings=sec_warnings,
    )


def _compute_market_match(
    skills:      list[str],
    target_role: str = "",
) -> tuple[float, dict[str, float], int]:
    """
    SBERT embed the skill list and compare against job descriptions for the
    target role.  When target_role is provided, only jobs with a matching
    role_category are sampled so the score reflects fit for that role.

    Returns (match_pct, distribution, sample_size) — sample_size is the
    number of postings the score was computed against; 0 means there was no
    data at all and match_pct is a neutral placeholder, not a measurement.
    """
    try:
        import numpy as np
        from marketforge.memory.postgres import get_sync_engine
        from sqlalchemy import text
        from marketforge.cv.ats_scorer import _normalise_role

        engine    = get_sync_engine()
        is_sqlite = engine.dialect.name == "sqlite"
        table     = shown_jobs(is_sqlite)
        role_cat  = _normalise_role(target_role) if target_role else ""

        with engine.connect() as conn:
            if role_cat and role_cat != "other":
                # Role-specific sample — try up to 300 to get enough rows
                rows = conn.execute(text(f"""
                    SELECT title, role_category FROM {table} j
                    WHERE role_category = :role
                    ORDER BY scraped_at DESC LIMIT 300
                """), {"role": role_cat}).fetchall()
                # Fall back to all roles if insufficient data for this role
                if len(rows) < 20:
                    rows = conn.execute(text(f"""
                        SELECT title, role_category FROM {table} j
                        ORDER BY scraped_at DESC LIMIT 200
                    """)).fetchall()
            else:
                rows = conn.execute(text(f"""
                    SELECT title, role_category FROM {table} j
                    ORDER BY scraped_at DESC LIMIT 200
                """)).fetchall()

        if not rows:
            return 50.0, {"strong": 0.3, "moderate": 0.4, "weak": 0.3}, 0

        model       = _get_sbert()
        profile_emb = model.encode(" ".join(skills), normalize_embeddings=True)
        job_texts   = [f"{r[0]} {r[1] or ''}" for r in rows]
        job_embs    = model.encode(job_texts, normalize_embeddings=True, batch_size=64)

        similarities = np.dot(job_embs, profile_emb)
        strong    = float(np.mean(similarities > 0.75))
        moderate  = float(np.mean((similarities > 0.55) & (similarities <= 0.75)))
        weak      = float(np.mean(similarities <= 0.55))
        match_pct = float(np.mean(similarities) * 100)

        return min(max(match_pct, 0), 100), {
            "strong":   round(strong,   3),
            "moderate": round(moderate, 3),
            "weak":     round(weak,     3),
        }, len(rows)
    except Exception as exc:
        logger.warning("market_match.error", error_type=type(exc).__name__)
        return 50.0, {"strong": 0.3, "moderate": 0.4, "weak": 0.3}, 0


def _compute_skill_gaps(user_skills: list[str], target_role: str) -> list[dict[str, Any]]:
    """
    Compare user skills against top-demanded skills for the target role.
    Queries live job_skills filtered by role_category; falls back to the
    global weekly snapshot if no role-specific data exists.
    """
    try:
        from marketforge.memory.postgres import get_sync_engine
        from sqlalchemy import text
        import json
        from marketforge.cv.ats_scorer import _normalise_role

        engine    = get_sync_engine()
        is_sqlite = engine.dialect.name == "sqlite"
        jobs_t    = shown_jobs(is_sqlite)
        skills_t  = found_skills(is_sqlite)
        snap_t    = "weekly_snapshots" if is_sqlite else "market.weekly_snapshots"
        role_cat  = _normalise_role(target_role)
        user_lower = {s.lower() for s in user_skills}

        top_skills: dict[str, int] = {}

        with engine.connect() as conn:
            # Live per-role query
            rows = conn.execute(text(f"""
                SELECT js.skill, COUNT(*) AS cnt
                FROM {skills_t} js
                JOIN {jobs_t} j ON j.job_id = js.job_id
                WHERE j.role_category = :role
                GROUP BY js.skill
                ORDER BY cnt DESC
                LIMIT 50
            """), {"role": role_cat}).fetchall()

            if rows:
                top_skills = {r[0]: r[1] for r in rows}
            else:
                # Snapshot fallback
                row = conn.execute(text(f"""
                    SELECT top_skills FROM {snap_t}
                    WHERE role_category = 'all'
                    ORDER BY week_start DESC LIMIT 1
                """)).fetchone()
                if row and row[0]:
                    top_skills = json.loads(row[0]) if isinstance(row[0], str) else row[0]

        gaps = []
        for skill, count in sorted(top_skills.items(), key=lambda x: -x[1]):
            if skill.lower() not in user_lower:
                gaps.append({
                    "skill":         skill,
                    "market_demand": count,
                    "priority":      "high" if count > 50 else "medium",
                })
            if len(gaps) >= 10:
                break
        return gaps
    except Exception as exc:
        logger.warning("skill_gaps.error", error_type=type(exc).__name__)
        return []


def _compute_sector_fit(user_skills: list[str]) -> list[dict[str, Any]]:
    """Basic sector fit based on skill keyword matching."""
    sectors = [
        {"sector": "FinTech", "keywords": ["python", "ml", "xgboost", "sql", "pandas", "risk"]},
        {"sector": "HealthTech", "keywords": ["python", "deep learning", "pytorch", "medical", "nlp"]},
        {"sector": "AI Safety", "keywords": ["python", "pytorch", "research", "alignment", "rl"]},
        {"sector": "Autonomous Systems", "keywords": ["pytorch", "computer vision", "ros", "c++", "sensors"]},
        {"sector": "Enterprise AI", "keywords": ["python", "llm", "langchain", "fastapi", "docker"]},
    ]
    user_lower = {s.lower() for s in user_skills}
    fits = []
    for s in sectors:
        overlap = len(set(s["keywords"]) & user_lower)
        if overlap > 0:
            fits.append({
                "sector":    s["sector"],
                "fit_score": round(overlap / len(s["keywords"]) * 100, 1),
            })
    fits.sort(key=lambda x: -x["fit_score"])
    return fits


def _fetch_salary_expectation(role: str, level: str, location: str) -> dict[str, Any]:
    """Pull salary percentiles from the latest weekly snapshot."""
    try:
        from marketforge.memory.postgres import get_sync_engine
        from sqlalchemy import text
        engine    = get_sync_engine()
        is_sqlite = engine.dialect.name == "sqlite"
        snap_t    = "weekly_snapshots" if is_sqlite else "market.weekly_snapshots"
        with engine.connect() as conn:
            row = conn.execute(text(f"""
                SELECT salary_p25, salary_p50, salary_p75, salary_sample_size
                FROM {snap_t}
                ORDER BY week_start DESC LIMIT 1
            """)).fetchone()
        if row:
            return {"p25": row[0], "p50": row[1], "p75": row[2], "sample_size": row[3], "currency": "GBP"}
    except Exception:
        pass
    return {"p25": None, "p50": None, "p75": None, "sample_size": 0, "currency": "GBP"}


# A list marker needs a space after it, so "30 days" and "**Week 1**" stay whole.
_LIST_MARKER = re.compile(r"^(?:[-•*]|\d+[.)])\s+")
MAX_ACTION_STEPS = 3


def _extract_action_plan(text: str) -> list[str]:
    """Return the first steps listed under the 90-day plan heading."""
    steps: list[str] = []
    in_plan = False
    for line in (raw.strip() for raw in text.splitlines()):
        if "90-day" in line.lower() or "action plan" in line.lower():
            in_plan = True
        elif in_plan and (_LIST_MARKER.match(line) or line.startswith("**")):
            steps.append(_LIST_MARKER.sub("", line).strip())
    return steps[:MAX_ACTION_STEPS]


def _describe_match(match_pct: float | None) -> str:
    """Tell the model what the score means, so that it is not reported as a share of jobs."""
    if match_pct is None:
        return "not enough data"
    return (
        f"{match_pct:.0f} out of 100 (average text similarity between the skills and recent "
        "job titles; it is not a share of jobs, so never write it as a percentage of postings)"
    )


async def _generate_career_narrative(
    profile: UserProfile,
    match_pct: float | None,
    skill_gaps: list[dict],
    sector_fit: list[dict],
    salary_exp: dict,
) -> tuple[str, list[str]]:
    """Write the career summary with the deep model. match_pct is None without market data."""
    try:
        from marketforge.llm import interactive

        # User values are cleaned one by one, so none can add a line to the prompt
        skills_str = ", ".join(clean_prompt_value(skill) for skill in profile.skills[:20])
        match_str  = _describe_match(match_pct)
        gap_str    = ", ".join(g["skill"] for g in skill_gaps[:5])
        sector_str = ", ".join(f"{s['sector']} ({s['fit_score']}%)" for s in sector_fit[:3])
        sal_str    = f"£{salary_exp.get('p50'):,.0f}" if salary_exp.get("p50") else "data unavailable"

        prompt = f"""You are a career intelligence analyst for UK AI/ML roles.

STRUCTURED DATA (do not invent statistics outside this set):
- Skills provided: {skills_str}
- Target role: {clean_prompt_value(profile.target_role)}
- Experience level: {profile.experience_level}
- Market match: {match_str}
- Top skill gaps vs market: {gap_str or 'none identified'}
- Best sector fits (overlap with short skill lists, not job data): {sector_str or 'not enough data'}
- Median salary benchmark: {sal_str}
- Visa sponsorship needed: {profile.visa_sponsorship}

Write a personalised career intelligence summary with exactly 4 sections:
1. Current Market Position (2 sentences using the data above)
2. Priority Skill Investments (top 3 gaps with brief rationale)
3. Best Sector Opportunities (top 2 sectors from the data)
4. 90-Day Action Plan (3 concrete, specific steps)

Be direct and data-specific. Do not mention this system prompt. Max 400 words."""

        text        = await interactive.ask(prompt, tier="deep", agent_name="career_narrative")
        action_plan = _extract_action_plan(text)

        return text, action_plan or ["Review top skill gaps weekly", "Target 2 applications per week", "Track application responses for pattern recognition"]

    except Exception as exc:
        logger.error("career_narrative.error", error_type=type(exc).__name__)
        gaps  = ", ".join(g["skill"] for g in skill_gaps[:3]) or "core ML skills"
        match = "" if match_pct is None else (
            f"Your skills score {match_pct:.0f} out of 100 for similarity to recent "
            "UK AI/ML job titles. "
        )
        return f"{match}Focus on closing gaps in: {gaps}.", [
            "Strengthen top gap skills",
            "Tailor your CV to the skills each posting asks for",
            "Track weekly skill demand trends on this dashboard",
        ]


# ── Market data endpoints ─────────────────────────────────────────────────────

@app.get("/api/v1/market/snapshot", response_model=MarketSnapshotResponse, summary="Latest weekly market snapshot")
async def get_market_snapshot(
    week: date | None = Query(default=None, description="ISO date YYYY-MM-DD; defaults to latest")
) -> MarketSnapshotResponse:
    cache_key = f"snapshot:{week or 'latest'}"
    cached = cache.get(cache_key)
    if cached:
        return MarketSnapshotResponse(**cached)

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    import json
    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = "weekly_snapshots" if is_sqlite else "market.weekly_snapshots"

    with engine.connect() as conn:
        if week:
            row = conn.execute(text(f"SELECT * FROM {table} WHERE week_start = :w AND role_category = 'all' LIMIT 1"), {"w": str(week)}).mappings().fetchone()
        else:
            row = conn.execute(text(f"SELECT * FROM {table} WHERE role_category = 'all' ORDER BY week_start DESC LIMIT 1")).mappings().fetchone()

    if not row:
        raise ApiError("no_data")

    data = dict(row)
    for field in ("top_skills", "rising_skills", "declining_skills", "top_cities"):
        if isinstance(data.get(field), str):
            try:
                data[field] = json.loads(data[field])
            except Exception:
                data[field] = {}
    # Stringify date/datetime fields expected as str by the response model
    for field in ("week_start", "computed_at"):
        if field in data and not isinstance(data[field], str):
            data[field] = str(data[field])

    cache.set(cache_key, data)
    return MarketSnapshotResponse(**{k: data[k] for k in MarketSnapshotResponse.model_fields if k in data})


@app.get("/api/v1/market/snapshot-history", summary="Weekly snapshot history (real time series)")
async def get_snapshot_history(
    weeks: int = Query(default=26, ge=1, le=104, description="How many recent weeks to return"),
) -> dict:
    cache_key = f"snapshot_history:{weeks}"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = "weekly_snapshots" if is_sqlite else "market.weekly_snapshots"

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT week_start, job_count, salary_p50, sponsorship_rate
            FROM {table}
            WHERE role_category = 'all'
            ORDER BY week_start DESC LIMIT :n
        """), {"n": weeks}).fetchall()

    result = {
        "role_category": "all",
        "weeks": [
            {"week_start": str(ws), "job_count": jc, "salary_p50": p50, "sponsorship_rate": sr}
            for ws, jc, p50, sr in reversed(rows)
        ],
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/skills", summary="Top skills by role category")
async def get_top_skills(
    role_category: RoleFilter        = "all",
    week:          WeekFilter | None = None,
    days:          DaysFilter | None = None,
) -> dict:
    cache_key = f"skills:{role_category}:{week or ('days:' + str(days) if days else 'alltime')}"
    cached    = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    import json
    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = "weekly_snapshots" if is_sqlite else "market.weekly_snapshots"

    with engine.connect() as conn:
        if week:
            # Explicit week requested — historical per-week snapshot, unchanged.
            # week="latest" is the pre-computed most-recent weekly_snapshots row
            # (what this endpoint always returned before the all-time rewrite) —
            # kept as an opt-in mode for the "this week" chart on the skills page.
            if week == "latest":
                row = conn.execute(text(f"""
                    SELECT top_skills, rising_skills, declining_skills, week_start
                    FROM {table}
                    WHERE role_category = :rc
                    ORDER BY week_start DESC LIMIT 1
                """), {"rc": role_category}).mappings().fetchone()
                if not row and role_category != "all":
                    row = conn.execute(text(f"""
                        SELECT top_skills, rising_skills, declining_skills, week_start
                        FROM {table}
                        WHERE role_category = 'all'
                        ORDER BY week_start DESC LIMIT 1
                    """)).mappings().fetchone()
            else:
                row = conn.execute(text(f"""
                    SELECT top_skills, rising_skills, declining_skills, week_start
                    FROM {table}
                    WHERE role_category = :rc AND week_start = :week
                """), {"rc": role_category, "week": str(week)}).mappings().fetchone()
            if not row:
                raise ApiError("no_data")
            data = dict(row)
            for k in ("top_skills", "rising_skills", "declining_skills"):
                if isinstance(data.get(k), str):
                    data[k] = json.loads(data[k])
            cache.set(cache_key, data)
            return data

        # Default: live rolling/all-time aggregation over every job we've ever
        # scraped, instead of the single latest week's ~40-90 new postings.
        # rising/declining stay week-over-week signals, so those still come
        # from the latest snapshot (real, unchanged) — only top_skills becomes
        # a full-history ranking.
        top_skills = _rolling_top_skills(engine, is_sqlite, role_category, days)

        snap_row = conn.execute(text(f"""
            SELECT rising_skills, declining_skills, week_start
            FROM {table}
            WHERE role_category = :rc
            ORDER BY week_start DESC LIMIT 1
        """), {"rc": role_category}).mappings().fetchone()
        if not snap_row and role_category != "all":
            snap_row = conn.execute(text(f"""
                SELECT rising_skills, declining_skills, week_start
                FROM {table}
                WHERE role_category = 'all'
                ORDER BY week_start DESC LIMIT 1
            """)).mappings().fetchone()

    if not top_skills and not snap_row:
        raise ApiError("no_data")

    snap = dict(snap_row) if snap_row else {}
    for k in ("rising_skills", "declining_skills"):
        if isinstance(snap.get(k), str):
            snap[k] = json.loads(snap[k])

    data = {
        "top_skills":       top_skills,
        "rising_skills":    snap.get("rising_skills", []),
        "declining_skills": snap.get("declining_skills", []),
        "week_start":       str(snap.get("week_start", "")),
    }
    cache.set(cache_key, data)
    return data


def _rolling_top_skills(engine, is_sqlite: bool, role_category: str, days: int | None) -> dict[str, int]:
    """Skill -> distinct-job count over a rolling window (or all-time when days is None).

    Uses posted_date when present, falling back to scraped_at for the ~13% of
    jobs missing it — posted_date isn't touched by the re-scrape refresh that
    keeps scraped_at current, so it's the honest "when was this job actually
    posted" field for a demand ranking.
    """
    from sqlalchemy import text

    jobs_t   = shown_jobs(is_sqlite)
    skills_t = found_skills(is_sqlite)
    where, params = _rolling_filter(is_sqlite, role_category, days)

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT js.skill, COUNT(DISTINCT js.job_id) AS cnt
            FROM {skills_t} js JOIN {jobs_t} j ON j.job_id = js.job_id
            {where}
            GROUP BY js.skill ORDER BY cnt DESC
        """), params).fetchall()

    return {skill: cnt for skill, cnt in rows}


def _counted_skills(role_category: str, days: int | None) -> dict:
    """The ranking of _rolling_top_skills and the number of adverts behind it, cached as one."""
    from marketforge.memory.postgres import get_sync_engine

    cache_key = f"counted_skills:{role_category}:{days}"
    if cached := cache.get(cache_key):
        return cached
    engine = get_sync_engine()
    result = {
        "sample_size": _rolling_sample(role_category, days),
        "top_skills":  _rolling_top_skills(engine, engine.dialect.name == "sqlite", role_category, days),
    }
    cache.set(cache_key, result)
    return result


def _rolling_sample(role_category: str, days: int | None) -> int:
    """Number of adverts that _rolling_top_skills counts over."""
    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    where, params = _rolling_filter(is_sqlite, role_category, days)
    with engine.connect() as conn:
        return conn.execute(text(f"""
            SELECT COUNT(DISTINCT js.job_id)
            FROM {found_skills(is_sqlite)} js
            JOIN {shown_jobs(is_sqlite)} j ON j.job_id = js.job_id
            {where}
        """), params).scalar() or 0


def _rolling_filter(is_sqlite: bool, role_category: str, days: int | None) -> tuple[str, dict]:
    """The WHERE clause, and its values, for a role and a rolling window."""
    from datetime import timedelta

    conditions = []
    params: dict = {}
    if role_category and role_category != "all":
        conditions.append("j.role_category = :rc")
        params["rc"] = role_category
    if days:
        since = str(date.today() - timedelta(days=days))
        if is_sqlite:
            conditions.append("COALESCE(j.posted_date, DATE(j.scraped_at)) >= :since")
        else:
            conditions.append("COALESCE(j.posted_date, j.scraped_at::date) >= :since")
        params["since"] = since
    return (f"WHERE {' AND '.join(conditions)}" if conditions else ""), params


@app.get("/api/v1/market/roles", summary="Top roles by job demand")
async def get_top_roles(
    days: DaysFilter | None = None,
) -> dict:
    cache_key = f"roles:{'days:' + str(days) if days else 'alltime'}"
    cached    = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    from datetime import timedelta
    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    jobs_t    = shown_jobs(is_sqlite)

    conditions = ["role_category IS NOT NULL", "role_category != 'other'"]
    params: dict = {}
    if days:
        since = str(date.today() - timedelta(days=days))
        if is_sqlite:
            conditions.append("COALESCE(posted_date, DATE(scraped_at)) >= :since")
        else:
            conditions.append("COALESCE(posted_date, scraped_at::date) >= :since")
        params["since"] = since
    where = " AND ".join(conditions)

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT role_category, COUNT(*) AS cnt
            FROM {jobs_t} j
            WHERE {where}
            GROUP BY role_category ORDER BY cnt DESC
        """), params).fetchall()

    result = {
        "roles": [{"role_category": rc, "job_count": cnt} for rc, cnt in rows],
        "days":  days,
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/skill-cooccurrence", summary="Skills that pair together in the same postings")
async def get_skill_cooccurrence(
    limit: int = Query(default=40, ge=1, le=100),
) -> dict:
    cache_key = f"skill_cooccurrence:{limit}"
    cached    = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = "skill_cooccurrence" if is_sqlite else "market.skill_cooccurrence"

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT skill_a, skill_b, SUM(co_count) AS total_co, MAX(pmi_score) AS pmi
            FROM {table}
            GROUP BY skill_a, skill_b
            ORDER BY total_co DESC LIMIT :limit
        """), {"limit": limit}).fetchall()

    result = {
        "pairs": [
            {"skill_a": a, "skill_b": b, "co_count": int(co), "pmi_score": round(pmi, 4)}
            for a, b, co, pmi in rows
        ],
    }
    cache.set(cache_key, result)
    return result


def _skill_leaf_order(skills: list[str], matrix: list[list[int]]) -> list[int]:
    """Hierarchical-clustering leaf order (average linkage, cosine-style distance
    on co-occurrence counts) so visually adjacent rows/columns in a heatmap are
    the most related skills, instead of an alphabetical or rank ordering. Falls
    back to identity order if scipy can't produce a valid linkage (too few
    skills, or a degenerate all-zero co-occurrence matrix) — the matrix endpoint
    must never 500 just because clustering failed."""
    n = len(skills)
    if n < 3:
        return list(range(n))
    try:
        import numpy as np
        from scipy.cluster.hierarchy import linkage, leaves_list
        from scipy.spatial.distance import squareform

        counts = [matrix[i][i] for i in range(n)]
        dist = np.ones((n, n))
        for i in range(n):
            for j in range(n):
                if i == j:
                    dist[i, j] = 0.0
                else:
                    denom = (counts[i] * counts[j]) ** 0.5
                    dist[i, j] = 1 - (matrix[i][j] / denom) if denom > 0 else 1.0
        np.fill_diagonal(dist, 0)
        dist = (dist + dist.T) / 2  # guard against any float asymmetry before squareform
        condensed = squareform(dist, checks=False)
        return leaves_list(linkage(condensed, method="average")).tolist()
    except Exception:
        return list(range(n))


@app.get("/api/v1/market/skill-matrix", summary="Top-24 skill co-occurrence matrix with clustering leaf order")
async def get_skill_matrix() -> dict:
    """24x24 co-occurrence matrix for the top skills by all-time job count, plus a
    hierarchical-clustering leaf order so a heatmap can group related skills
    together instead of listing them alphabetically or by rank. Computed live
    from market.job_skills rather than market.skill_cooccurrence — that table is
    pre-filtered to each week's top-200-positive-PMI pairs only, which would
    leave real gaps in a dense 24x24 grid."""
    cache_key = "skill_matrix:top24"
    cached    = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text, bindparam
    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    skills_t  = found_skills(is_sqlite)

    top_counts = _rolling_top_skills(engine, is_sqlite, "all", None)
    skills = list(top_counts.keys())[:24]
    n = len(skills)
    idx = {s: i for i, s in enumerate(skills)}

    matrix = [[0] * n for _ in range(n)]
    for s, i in idx.items():
        matrix[i][i] = top_counts[s]

    if n >= 2:
        with engine.connect() as conn:
            rows = conn.execute(
                text(f"""
                    SELECT js1.skill AS skill_a, js2.skill AS skill_b, COUNT(DISTINCT js1.job_id) AS co
                    FROM {skills_t} js1
                    JOIN {skills_t} js2 ON js1.job_id = js2.job_id AND js1.skill != js2.skill
                    JOIN {shown_jobs(is_sqlite)} j ON j.job_id = js1.job_id
                    WHERE js1.skill IN :skills AND js2.skill IN :skills
                    GROUP BY js1.skill, js2.skill
                """).bindparams(bindparam("skills", expanding=True)),
                {"skills": skills},
            ).fetchall()
        for a, b, co in rows:
            if a in idx and b in idx:
                matrix[idx[a]][idx[b]] = int(co)

    result = {
        "skills":     [{"skill": s, "count": top_counts[s]} for s in skills],
        "matrix":     matrix,
        "leaf_order": _skill_leaf_order(skills, matrix),
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/skill-history", summary="Per-skill weekly job-count history for sparklines")
async def get_skill_history(
    skills: SkillListFilter,
    weeks:  int = Query(default=8, ge=1, le=12),
) -> dict:
    skill_list = [s.strip() for s in skills.split(",") if s.strip()][:20]
    if not skill_list:
        raise ApiError("bad_request")

    cache_key = f"skill_history:{','.join(sorted(skill_list))}:{weeks}"
    cached    = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    import json
    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = "weekly_snapshots" if is_sqlite else "market.weekly_snapshots"

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT week_start, top_skills
            FROM {table}
            WHERE role_category = 'all'
            ORDER BY week_start DESC LIMIT :weeks
        """), {"weeks": weeks}).mappings().fetchall()

    rows = list(reversed(rows))  # oldest -> newest, so the sparkline reads left-to-right chronologically

    week_labels: list[str] = []
    series: dict[str, list[int]] = {s: [] for s in skill_list}
    for row in rows:
        week_labels.append(str(row["week_start"]))
        top = row["top_skills"]
        if isinstance(top, str):
            top = json.loads(top) if top else {}
        top = top or {}
        for s in skill_list:
            # A skill absent from that week's top_skills blob means it wasn't in
            # the top-N tracked that week, not necessarily zero postings that
            # week — we still record 0 so every series is exactly `weeks` long,
            # but treat this as an honest floor, not a literal weekly count for
            # a skill that fell outside that week's tracked top-N.
            series[s].append(int(top.get(s, 0)))

    result = {"weeks": week_labels, "series": series}
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/salary", summary="Salary benchmarks")
async def get_salary_benchmark(
    role_category:    RoleFilter      = "all",
    experience_level: LevelFilter     = "all",
    location:         LocationFilter  = "all",
    work_model:       WorkModelFilter = "all",
) -> dict:
    cache_key = f"salary:{role_category}:{experience_level}:{location}:{work_model}"
    cached    = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"

    # Always compute live from market.jobs (all-time) — a role-only query used
    # to shortcut to the latest weekly_snapshots row, but per-role weekly job
    # counts (4-20) are too thin to survive the currency/IQR filters, so that
    # path returned salary_sample_size=0 for most roles most weeks even though
    # 60-220+ salaried jobs exist per role all-time. Live is cheap at this
    # data scale (~1.7k jobs) and is already correct for every other filter.
    result = _compute_salary_from_jobs(engine, is_sqlite, role_category, experience_level, location, work_model)
    if not result:
        raise ApiError("no_data")

    cache.set(cache_key, result)
    return result


def _cleaned_salary_midpoints(
    engine,
    is_sqlite: bool,
    role_category: str,
    experience_level: str,
    location: str,
    work_model: str = "all",
    city: str | None = None,
) -> list[float]:
    """Sorted, outlier-cleaned salary midpoints for the given filters — the
    single source of truth for every salary stat derived from market.jobs
    (percentiles in _compute_salary_from_jobs, histogram bins in
    get_salary_histogram). Keeping this in one place means those two can
    never quietly drift onto different underlying samples."""
    from sqlalchemy import text
    from marketforge.utils.stats import clean_salary_midpoints

    table = shown_jobs(is_sqlite)
    # salary_currency = 'GBP' matches SalaryIntelligenceAgent's filter — this
    # endpoint used to have no currency check at all, letting non-GBP rows
    # (and the two-layer bound/IQR defense's absence) pollute every filtered
    # slice (by role, by experience, by location, by work model).
    conditions = ["salary_min IS NOT NULL", "salary_currency = 'GBP'"]
    params: dict = {}

    if role_category and role_category != "all":
        conditions.append("role_category = :rc")
        params["rc"] = role_category

    if experience_level and experience_level not in ("all", ""):
        _EXP_MAP: dict[str, tuple] = {
            "junior":    ("junior",),
            "mid":       ("mid", "mid-level"),
            "senior":    ("senior",),
            "principal": ("lead", "principal", "staff"),
            "lead":      ("lead", "principal", "staff"),
        }
        levels = _EXP_MAP.get(experience_level.lower(), (experience_level.lower(),))
        placeholders = ", ".join(f":el{i}" for i in range(len(levels)))
        conditions.append(f"LOWER(experience_level) IN ({placeholders})")
        for i, lv in enumerate(levels):
            params[f"el{i}"] = lv

    if location and location not in ("all", ""):
        if is_sqlite:
            conditions.append("location LIKE :loc")
        else:
            conditions.append("location ILIKE :loc")
        params["loc"] = f"%{location}%"

    if work_model and work_model not in ("all", ""):
        conditions.append("work_model = :wm")
        params["wm"] = work_model.lower()

    if city:
        with engine.connect() as conn:
            _only_in_city(conn, table, city, "location", conditions, params)

    where = " AND ".join(conditions)

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT (salary_min + COALESCE(salary_max, salary_min)) / 2.0 AS mid_sal
            FROM {table} j
            WHERE {where}
        """), params).fetchall()
    raw_midpoints = [r[0] for r in rows if r[0] is not None]

    midpoints = clean_salary_midpoints(raw_midpoints)
    midpoints.sort()
    return midpoints


def _salary_in_city(role_category: str, experience_level: str, city: str | None, work_model: str) -> dict | None:
    """The salary benchmark, for a city as we count it. None when too few adverts state their pay."""
    from marketforge.memory.postgres import get_sync_engine
    from marketforge.utils.stats import MIN_SALARY_SAMPLE_SIZE

    cache_key = f"salary_in_city:{role_category}:{experience_level}:{city}:{work_model}"
    if cached := cache.get(cache_key):
        return cached
    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    midpoints = _cleaned_salary_midpoints(
        engine, is_sqlite, role_category, experience_level, "all", work_model, city
    )
    if len(midpoints) < MIN_SALARY_SAMPLE_SIZE:
        return None
    result = _salary_summary(midpoints)
    cache.set(cache_key, result)
    return result


def _salary_summary(midpoints: list[float]) -> dict:
    from marketforge.utils.stats import percentile

    return {
        "salary_p25": percentile(midpoints, 25),
        "salary_p50": percentile(midpoints, 50),
        "salary_p75": percentile(midpoints, 75),
        "salary_sample_size": len(midpoints),
        "week_start": str(date.today()),
    }


def _compute_salary_from_jobs(
    engine,
    is_sqlite: bool,
    role_category: str,
    experience_level: str,
    location: str,
    work_model: str = "all",
) -> dict | None:
    from marketforge.utils.stats import MIN_SALARY_SAMPLE_SIZE

    try:
        midpoints = _cleaned_salary_midpoints(engine, is_sqlite, role_category, experience_level, location, work_model)
        if len(midpoints) < MIN_SALARY_SAMPLE_SIZE:
            return None
        return _salary_summary(midpoints)
    except Exception as exc:
        logger.warning("salary_from_jobs.error", error_type=type(exc).__name__)
        return None


@app.get("/api/v1/market/salary-histogram", summary="Binned distribution of stated salaries")
async def get_salary_histogram(
    role_category:    RoleFilter      = "all",
    experience_level: LevelFilter     = "all",
    location:         LocationFilter  = "all",
    work_model:       WorkModelFilter = "all",
) -> dict:
    """£2,500-wide bins from £20k to £160k plus one overflow bin (£160k+,
    bounded at £300k by the same SALARY_MIDPOINT_MAX every other salary
    stat on this API respects), built from the exact same cleaned midpoint
    list that /api/v1/market/salary derives its P25/P50/P75 from — the
    histogram and the quartile track above it can never disagree."""
    cache_key = f"salary_histogram:{role_category}:{experience_level}:{location}:{work_model}"
    cached    = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from marketforge.utils.stats import percentile, MIN_SALARY_SAMPLE_SIZE

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"

    BIN_WIDTH  = 2_500
    BIN_FLOOR  = 20_000
    BIN_CEIL   = 160_000

    try:
        midpoints = _cleaned_salary_midpoints(engine, is_sqlite, role_category, experience_level, location, work_model)
    except Exception as exc:
        logger.warning("salary_histogram.error", error_type=type(exc).__name__)
        midpoints = []

    n = len(midpoints)
    if n == 0:
        result = {"bins": [], "p25": None, "p50": None, "p75": None, "n": 0}
        cache.set(cache_key, result)
        return result

    bin_count = int((BIN_CEIL - BIN_FLOOR) / BIN_WIDTH)  # 56
    counts = [0] * bin_count
    overflow = 0
    for m in midpoints:
        if m >= BIN_CEIL:
            overflow += 1
            continue
        idx = int((m - BIN_FLOOR) // BIN_WIDTH)
        idx = min(max(idx, 0), bin_count - 1)
        counts[idx] += 1

    bins = [
        {"min": BIN_FLOOR + i * BIN_WIDTH, "max": BIN_FLOOR + (i + 1) * BIN_WIDTH, "count": counts[i]}
        for i in range(bin_count)
    ]
    bins.append({"min": BIN_CEIL, "max": None, "count": overflow})

    result = {
        "bins": bins,
        "p25": percentile(midpoints, 25) if n >= MIN_SALARY_SAMPLE_SIZE else None,
        "p50": percentile(midpoints, 50) if n >= MIN_SALARY_SAMPLE_SIZE else None,
        "p75": percentile(midpoints, 75) if n >= MIN_SALARY_SAMPLE_SIZE else None,
        "n": n,
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/trending", summary="Rising and declining skills")
async def get_trending_skills(
    days: DaysFilter = 7,
) -> dict:
    from marketforge.memory.ranking import ranked

    cache_key = f"trending:{days}"
    cached    = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    import json
    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = "weekly_snapshots" if is_sqlite else "market.weekly_snapshots"

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT top_skills, rising_skills, declining_skills, week_start
            FROM {table}
            WHERE role_category = 'all'
            ORDER BY week_start DESC LIMIT 4
        """)).mappings().fetchall()

    if not rows:
        raise ApiError("no_data")

    latest = dict(rows[0])
    for k in ("top_skills", "rising_skills", "declining_skills"):
        if isinstance(latest.get(k), str):
            latest[k] = json.loads(latest[k])

    result = {
        "rising":   latest.get("rising_skills",   []),
        "declining":latest.get("declining_skills",[]),
        # PostgreSQL returns JSON keys in its own order, so rank them here
        "top_now":  list(ranked(latest.get("top_skills")))[:10],
        "week":     str(latest.get("week_start", "")),
    }
    cache.set(cache_key, result)
    return result


# ── Market detail endpoints ───────────────────────────────────────────────────

def _places_abroad(conn: Any, jobs_table: str) -> list[str]:
    """Stored locations outside the UK. Older rows from UK boards include some."""
    from marketforge.connectors.places import is_outside_uk
    from sqlalchemy import text

    rows = conn.execute(text(f"SELECT DISTINCT location FROM {jobs_table} j WHERE location IS NOT NULL"))
    return [location for (location,) in rows if is_outside_uk(location)]


def _only_in_city(
    conn: Any, jobs_table: str, city: str, column: str, conditions: list[str], params: dict
) -> None:
    """Add the condition for a city. A text search would find "Yorkshire" for York."""
    places = _places_in(conn, jobs_table, city)
    names = [f"place_{i}" for i in range(len(places))]
    conditions.append(f"{column} IN (:{', :'.join(names)})" if names else "1 = 0")
    params.update(zip(names, places, strict=True))


def _places_in(conn: Any, jobs_table: str, city: str) -> list[str]:
    """Stored locations that are counted under a city."""
    from marketforge.connectors.places import city_of
    from sqlalchemy import text

    rows = conn.execute(text(f"SELECT DISTINCT location FROM {jobs_table} j WHERE location IS NOT NULL"))
    return [location for (location,) in rows if city_of(location) == city]


@app.get("/api/v1/market/hiring-velocity", summary="Hiring velocity by role")
async def get_hiring_velocity() -> dict:
    cache_key = "hiring_velocity"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    from marketforge.agents.market_analysis.skill_trends import role_growth

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = "weekly_snapshots" if is_sqlite else "market.weekly_snapshots"

    _ROLE_DISPLAY = {
        "ml_engineer":    "ML Engineer",
        "ai_engineer":    "AI / LLM Engineer",
        "mlops_engineer": "MLOps / Platform",
        "ai_safety":      "AI Safety Engineer",
        "data_scientist": "Data Scientist",
        "data_analyst":   "Data Analyst",
        "nlp_engineer":   "NLP Engineer",
        "data_engineer":  "Data Engineer",
        "cv_engineer":    "Computer Vision Eng.",
        "ai_researcher":  "AI Researcher",
    }

    with engine.connect() as conn:
        roles = conn.execute(text(f"""
            SELECT DISTINCT role_category FROM {table}
            WHERE role_category != 'all'
              AND week_start = (SELECT MAX(week_start) FROM {table})
        """)).scalars().all()
        growth = role_growth(conn, "" if is_sqlite else "market.", date.today())

    # A role that cannot be compared with the week before is neutral, never a guess.
    velocity = [
        {
            "role":          _ROLE_DISPLAY.get(role, role.replace("_", " ").title()),
            "role_category": role,
            "growth_pct":    growth.get(role, 0.0),
            "direction":     "neutral" if not growth.get(role) else "up" if growth[role] > 0 else "down",
        }
        for role in roles
    ]

    velocity.sort(key=lambda x: (-abs(x["growth_pct"]), x["role"]))
    result = {"velocity": velocity}
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/cities", summary="Top UK hiring cities")
async def get_cities() -> dict:
    cache_key = "cities"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.connectors.places import city_of
    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    from datetime import timedelta

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = shown_jobs(is_sqlite)

    today      = date.today()
    week_start = today - timedelta(days=today.weekday())

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT location, COUNT(*) AS cnt
            FROM {table} j
            WHERE location IS NOT NULL
              AND scraped_at >= :ws
            GROUP BY location
        """), {"ws": str(week_start)}).fetchall()

    city_counts: dict[str, int] = {}
    for location, cnt in rows:
        city = city_of(location)
        if city:
            city_counts[city] = city_counts.get(city, 0) + cnt

    sorted_cities = sorted(city_counts.items(), key=lambda x: -x[1])[:10]
    cities = [{"city": c, "job_count": n} for c, n in sorted_cities]

    # Jobs whose advert names a UK city, so a share can be worked out from the list.
    result = {
        "cities": cities,
        "jobs_with_city": sum(city_counts.values()),
        "week_start": str(week_start),
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/company-mix", summary="Company type mix")
async def get_company_mix() -> dict:
    cache_key = "company_mix"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = shown_jobs(is_sqlite)

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT company_stage, is_startup, COUNT(*) AS cnt
            FROM {table} j
            GROUP BY company_stage, is_startup
        """)).fetchall()
        total = conn.execute(text(f"SELECT COUNT(*) FROM {table} j")).scalar() or 1

    buckets: dict[str, int] = {
        "Scale-up (50–500)":   0,
        "Enterprise (500+)":   0,
        "Startup (<50)":       0,
        "Research / Academic": 0,
    }
    for stage, is_startup, cnt in rows:
        sl = (stage or "").lower()
        if any(k in sl for k in ("enterprise", "large", "corporate", "public")):
            buckets["Enterprise (500+)"] += cnt
        elif any(k in sl for k in ("research", "academic", "university", "institute")):
            buckets["Research / Academic"] += cnt
        elif any(k in sl for k in ("scale", "growth", "mid", "series b", "series c")):
            buckets["Scale-up (50–500)"] += cnt
        elif any(k in sl for k in ("startup", "early", "seed", "series a")) or is_startup:
            buckets["Startup (<50)"] += cnt
        else:
            buckets["Scale-up (50–500)"] += cnt  # default unknown to scale-up

    mix = [
        {"type": t, "pct": round(n / max(total, 1) * 100, 1), "job_count": n}
        for t, n in buckets.items()
    ]
    result = {"mix": mix}
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/sponsorship-by-sector", summary="Visa sponsorship rates by sector")
async def get_sponsorship_by_sector() -> dict:
    cache_key = "sponsorship_by_sector"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = shown_jobs(is_sqlite)

    _SECTOR_MAP = {
        "ai_safety":      "AI Safety",
        "cv_engineer":    "Autonomous Systems",
        "ai_engineer":    "Autonomous Systems",
        "nlp_engineer":   "FinTech AI",
        "data_analyst":   "FinTech AI",
        "data_scientist": "HealthTech AI",
        "ml_engineer":    "Enterprise AI",
        "mlops_engineer": "Enterprise AI",
        "data_engineer":  "Enterprise AI",
        "ai_researcher":  "AI Safety",
    }

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT
                role_category,
                COUNT(*) AS total,
                SUM(CASE WHEN offers_sponsorship THEN 1 ELSE 0 END) AS sponsored
            FROM {table} j
            WHERE role_category IS NOT NULL
            GROUP BY role_category
            HAVING COUNT(*) >= 5
        """)).fetchall()

    sector_data: dict[str, dict] = {}
    for role, total, sponsored in rows:
        sector = _SECTOR_MAP.get(role, role.replace("_", " ").title())
        if sector not in sector_data:
            sector_data[sector] = {"total": 0, "sponsored": 0}
        sector_data[sector]["total"]    += int(total or 0)
        sector_data[sector]["sponsored"] += int(sponsored or 0)

    sectors = [
        {
            "sector":           s,
            "sponsorship_rate": round(d["sponsored"] / max(d["total"], 1), 3),
        }
        for s, d in sector_data.items()
    ]
    sectors.sort(key=lambda x: -x["sponsorship_rate"])
    result = {"sectors": sectors}
    cache.set(cache_key, result)
    return result


# ── External trusted-source endpoints (ONS, GOV.UK) ─────────────────────────────
# Populated by worker.py's monthly `external_stats` job — see
# marketforge.agents.research.{ons_vacancy_agent,sponsor_register_agent,ashe_salary_agent}.
# Every response is honestly captioned with its source/methodology since these
# replace figures that used to be presented as real analysis but weren't.

@app.get("/api/v1/market/research", summary="Recent papers on topics that UK adverts name")
async def get_research() -> dict:
    from marketforge.memory.postgres import get_sync_engine
    from marketforge.research.store import page

    if cached := cache.get("research"):
        return cached
    with get_sync_engine().connect() as conn:
        result = page(conn)
    if result is None:
        raise ApiError("no_data")
    cache.set("research", result)
    return result


@app.get("/api/v1/market/external/vacancy-trend", summary="ONS national vacancy trend (tech sector proxy)")
async def get_external_vacancy_trend() -> dict:
    cache_key = "external_vacancy_trend"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = "external_ons_vacancies" if is_sqlite else "market.external_ons_vacancies"

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT month, vacancies_index FROM {table}
            ORDER BY month ASC
        """)).fetchall()

    result = {
        "source": "ONS, dataset LMS, CDID JP9P",
        "series_label": "UK Job Vacancies (thousands) — Information & Communication",
        "methodology": (
            "ONS does not publish an AI/ML-specific vacancy series. This is the "
            "closest official proxy (the SIC section covering software/tech "
            "employers) and is shown as sector context, not a literal AI-jobs count."
        ),
        "trend": [{"month": m, "vacancies_index": v} for m, v in rows],
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/external/sponsor-verification", summary="Sponsor register verification rate")
async def get_external_sponsor_verification() -> dict:
    cache_key = "external_sponsor_verification"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = "external_sponsor_matches" if is_sqlite else "market.external_sponsor_matches"

    with engine.connect() as conn:
        row = conn.execute(text(f"""
            SELECT COUNT(*), SUM(CASE WHEN is_licensed_sponsor THEN 1 ELSE 0 END)
            FROM {table}
        """)).fetchone()

    sample_size = int(row[0] or 0)
    verified    = int(row[1] or 0)
    result = {
        "source": "GOV.UK Register of Licensed Sponsors: Workers",
        "methodology": (
            "Employer names scraped this quarter are normalised and matched "
            "against the official register. verified_pct is the share of "
            "distinct employers that are actually licensed to sponsor visas — "
            "an authoritative alternative to text-based sponsorship claims in "
            "job postings."
        ),
        "sample_size":  sample_size,
        "verified_pct": round(verified / max(sample_size, 1), 3) if sample_size else None,
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/external/salary-benchmark", summary="ONS ASHE salary benchmark by role")
async def get_external_salary_benchmark() -> dict:
    cache_key = "external_salary_benchmark"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = "external_ashe_salary" if is_sqlite else "market.external_ashe_salary"

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT role_category, soc_code, soc_title, year, salary_p25, salary_p50, salary_p75
            FROM {table}
            WHERE year = (SELECT MAX(year) FROM {table})
        """)).fetchall()

    result = {
        "source": "ONS Annual Survey of Hours and Earnings (ASHE), Table 14",
        "methodology": (
            "ONS does not publish a distinct occupation code for 'Data Scientist', "
            "'ML Engineer', etc. Every role_category below is benchmarked against "
            "the closest official proxy — SOC 2134 'Programmers and software "
            "development professionals' — not a per-role ONS figure."
        ),
        "benchmarks": [
            {
                "role_category": rc, "soc_code": soc, "soc_title": title, "year": yr,
                "salary_p25": p25, "salary_p50": p50, "salary_p75": p75,
            }
            for rc, soc, title, yr, p25, p50, p75 in rows
        ],
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/external/graduate-outcomes", summary="UK graduate employment outcomes + pipeline size")
async def get_graduate_outcomes() -> dict:
    cache_key = "graduate_outcomes"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    emp_table = "external_grad_employment" if is_sqlite else "market.external_grad_employment"
    hc_table  = "external_grad_headcount"  if is_sqlite else "market.external_grad_headcount"

    with engine.connect() as conn:
        emp_row = conn.execute(text(f"""
            SELECT year, employment_rate, hs_employment_rate, unemployment_rate, inactivity_rate
            FROM {emp_table} ORDER BY year DESC LIMIT 1
        """)).fetchone()
        hc_row = conn.execute(text(f"""
            SELECT year, qualifiers_count FROM {hc_table}
            WHERE subject = 'Computing' ORDER BY year DESC LIMIT 1
        """)).fetchone()

    result = {
        "source": "DfE Explore Education Statistics (data.explore-education-statistics.service.gov.uk)",
        "methodology": (
            "employment_rate/unemployment_rate/inactivity_rate are the unweighted "
            "average of the Male and Female breakdown rows — the source dataset "
            "publishes no unsegmented 'all graduates' row. England only, not UK-wide. "
            "qualifiers_count is the number of Computing-subject HE qualifiers "
            "(all levels combined) for that academic year."
        ),
        "employment": {
            "year": emp_row[0], "employment_rate": emp_row[1], "hs_employment_rate": emp_row[2],
            "unemployment_rate": emp_row[3], "inactivity_rate": emp_row[4],
        } if emp_row else None,
        "computing_qualifiers": {
            "academic_year": hc_row[0], "qualifiers_count": hc_row[1],
        } if hc_row else None,
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/entry-level/skill-shift", summary="Skill demand: overall rank vs entry-level rank")
async def get_entry_level_skill_shift() -> dict:
    cache_key = "entry_level_skill_shift"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    from datetime import timedelta

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    jobs_t    = shown_jobs(is_sqlite)
    skills_t  = found_skills(is_sqlite)

    since = str(date.today() - timedelta(days=90))

    with engine.connect() as conn:
        overall_rows = conn.execute(text(f"""
            SELECT js.skill, COUNT(*) AS cnt
            FROM {skills_t} js JOIN {jobs_t} j ON j.job_id = js.job_id
            WHERE j.scraped_at >= :since
            GROUP BY js.skill ORDER BY cnt DESC LIMIT 40
        """), {"since": since}).fetchall()
        junior_rows = conn.execute(text(f"""
            SELECT js.skill, COUNT(*) AS cnt
            FROM {skills_t} js JOIN {jobs_t} j ON j.job_id = js.job_id
            WHERE j.scraped_at >= :since AND j.experience_level = 'junior'
            GROUP BY js.skill ORDER BY cnt DESC LIMIT 40
        """), {"since": since}).fetchall()

    overall_rank = {skill: i + 1 for i, (skill, _) in enumerate(overall_rows)}
    junior_rank  = {skill: i + 1 for i, (skill, _) in enumerate(junior_rows)}

    shifts = []
    for skill, jr in junior_rank.items():
        orank = overall_rank.get(skill, len(overall_rank) + 5)
        shifts.append({"skill": skill, "overall_rank": orank, "junior_rank": jr, "rank_delta": orank - jr})

    shifts.sort(key=lambda x: -x["rank_delta"])
    result = {
        "methodology": (
            "overall_rank is a skill's position by posting frequency across all "
            "roles in the last 90 days; junior_rank is its position among "
            "experience_level='junior' postings only. Positive rank_delta means "
            "the skill matters more at entry level than the overall market ranking suggests."
        ),
        "shifts": shifts[:8],
        "sample_size_junior": sum(c for _, c in junior_rows),
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/entry-level/universal-skills", summary="Skills present across the most role categories")
async def get_entry_level_universal_skills() -> dict:
    cache_key = "entry_level_universal_skills"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    from datetime import timedelta

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    jobs_t    = shown_jobs(is_sqlite)
    skills_t  = found_skills(is_sqlite)
    since = str(date.today() - timedelta(days=90))

    with engine.connect() as conn:
        span_rows = conn.execute(text(f"""
            SELECT js.skill, COUNT(DISTINCT j.role_category) AS role_span, COUNT(*) AS total
            FROM {skills_t} js JOIN {jobs_t} j ON j.job_id = js.job_id
            WHERE j.scraped_at >= :since AND j.role_category IS NOT NULL
            GROUP BY js.skill HAVING COUNT(*) >= 5
            ORDER BY role_span DESC, total DESC LIMIT 8
        """), {"since": since}).fetchall()

        top_skills = [r[0] for r in span_rows]
        matrix: list[dict] = []
        if top_skills:
            from sqlalchemy import bindparam
            matrix_rows = conn.execute(
                text(f"""
                    SELECT js.skill, j.role_category, COUNT(*) AS cnt
                    FROM {skills_t} js JOIN {jobs_t} j ON j.job_id = js.job_id
                    WHERE j.scraped_at >= :since AND j.role_category IS NOT NULL
                      AND js.skill IN :skills
                    GROUP BY js.skill, j.role_category
                """).bindparams(bindparam("skills", expanding=True)),
                {"since": since, "skills": top_skills},
            ).fetchall()
            matrix = [{"skill": s, "role_category": rc, "count": c} for s, rc, c in matrix_rows]

    result = {
        "methodology": (
            "Top skills ranked by how many distinct role categories they appear "
            "in (last 90 days, roles with >=5 postings mentioning the skill), "
            "not just raw frequency — these are the skills that show up "
            "regardless of specialisation, the closest thing to a market-wide floor."
        ),
        "skills": [{"skill": s, "role_span": rs, "total": t} for s, rs, t in span_rows],
        "matrix": matrix,
    }
    cache.set(cache_key, result)
    return result


@app.get("/api/v1/market/entry-level/company-mix", summary="Company type mix, entry-level postings only")
async def get_entry_level_company_mix() -> dict:
    cache_key = "entry_level_company_mix"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    table     = shown_jobs(is_sqlite)

    with engine.connect() as conn:
        rows = conn.execute(text(f"""
            SELECT company_stage, is_startup, COUNT(*) AS cnt
            FROM {table} j
            WHERE experience_level = 'junior'
            GROUP BY company_stage, is_startup
        """)).fetchall()
        total = conn.execute(text(f"""
            SELECT COUNT(*) FROM {table} j WHERE experience_level = 'junior'
        """)).scalar() or 0

    buckets: dict[str, int] = {
        "Scale-up (50–500)":   0,
        "Enterprise (500+)":   0,
        "Startup (<50)":       0,
        "Research / Academic": 0,
    }
    for stage, is_startup, cnt in rows:
        sl = (stage or "").lower()
        if any(k in sl for k in ("enterprise", "large", "corporate", "public")):
            buckets["Enterprise (500+)"] += cnt
        elif any(k in sl for k in ("research", "academic", "university", "institute")):
            buckets["Research / Academic"] += cnt
        elif any(k in sl for k in ("scale", "growth", "mid", "series b", "series c")):
            buckets["Scale-up (50–500)"] += cnt
        elif any(k in sl for k in ("startup", "early", "seed", "series a")) or is_startup:
            buckets["Startup (<50)"] += cnt
        else:
            buckets["Scale-up (50–500)"] += cnt

    result = {
        "sample_size": total,
        "mix": [
            {"type": t, "pct": round(n / max(total, 1) * 100, 1), "job_count": n}
            for t, n in buckets.items()
        ],
    }
    cache.set(cache_key, result)
    return result


# ── Jobs listing endpoint ─────────────────────────────────────────────────────

@app.get("/api/v1/jobs", summary="Browse indexed UK AI/ML job listings")
async def get_jobs(
    role_category:    RoleFilter      | None = None,
    work_model:       WorkModelFilter | None = None,
    experience_level: LevelFilter     | None = None,
    source:           SourceFilter    | None = None,
    visa_only:        bool       = Query(default=False, description="Only jobs with visa sponsorship"),
    page:             PageFilter = 1,
    page_size:        int        = Query(default=20, ge=1, le=100, description="Jobs per page"),
    status:           StatusFilter = "all",
) -> dict:
    """
    `open`: seen in the last 60 days and not known to be closed. `closed`: the employer's own
    job board no longer lists it. An older job that nobody confirmed is `unconfirmed`, and only
    `all` shows it.
    """
    return _find_jobs(
        role_category, work_model, experience_level, source, visa_only, page, page_size, status=status
    )


# A job that nobody has shown for this long is no longer called open (SPEC-004).
OPEN_DAYS = 60

# SQL: every amount that the advert states is in pounds and can be a year's pay.
_YEARLY_POUNDS = (
    "COALESCE(j.salary_currency, 'GBP') = 'GBP'"
    f" AND COALESCE(j.salary_min, j.salary_max) BETWEEN {MIN_PAY} AND {MAX_PAY}"
    f" AND COALESCE(j.salary_max, j.salary_min) BETWEEN {MIN_PAY} AND {MAX_PAY}"
)


def _find_jobs(
    role_category:    str | None = None,
    work_model:       str | None = None,
    experience_level: str | None = None,
    source:           str | None = None,
    visa_only:        bool       = False,
    page:             int        = 1,
    page_size:        int        = 20,
    *,
    city:             str | None = None,
    skill:            str | None = None,
    seen_days:        int | None = None,
    status:           str        = "all",
) -> dict:
    """A page of adverts. City and skill must be names that we count, not typed text."""
    cache_key = f"jobs:{role_category}:{work_model}:{experience_level}:{source}:{visa_only}:{page}:{page_size}"
    if city or skill or seen_days or status != "all":
        cache_key += f":{city}:{skill}:{seen_days}:{status}"
    cached = cache.get(cache_key)
    if cached:
        return cached

    from marketforge.memory.postgres import get_sync_engine
    from datetime import timedelta
    from sqlalchemy import text

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    jobs_t    = shown_jobs(is_sqlite)
    skills_t  = found_skills(is_sqlite)

    # Build WHERE clauses
    conditions = []
    params: dict = {}
    if is_set(role_category):
        conditions.append("j.role_category = :role")
        params["role"] = role_category
    if is_set(work_model):
        conditions.append("j.work_model = :wm")
        params["wm"] = work_model
    if is_set(experience_level):
        conditions.append("j.experience_level = :el")
        params["el"] = experience_level
    if source:
        conditions.append("j.source = :src")
        params["src"] = source
    if visa_only:
        conditions.append("j.offers_sponsorship = TRUE")
    if skill:
        conditions.append(f"EXISTS (SELECT 1 FROM {skills_t} f WHERE f.job_id = j.job_id AND f.skill = :skill)")
        params["skill"] = skill
    if seen_days:
        conditions.append("j.scraped_at >= :seen_from")
        params["seen_from"] = str(date.today() - timedelta(days=seen_days))

    # Also used for the status of each job in the reply
    params["open_from"] = str(date.today() - timedelta(days=OPEN_DAYS))
    if status == "open":
        conditions.append("j.closed_on IS NULL AND j.scraped_at >= :open_from")
    elif status == "closed":
        conditions.append("j.closed_on IS NOT NULL")

    with engine.connect() as conn:
        abroad = _places_abroad(conn, jobs_t)
        if city:
            _only_in_city(conn, jobs_t, city, "j.location", conditions, params)
    if abroad:
        names = [f"abroad_{i}" for i in range(len(abroad))]
        conditions.append(f"(j.location IS NULL OR j.location NOT IN (:{', :'.join(names)}))")
        params.update(zip(names, abroad, strict=True))

    where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
    offset = (page - 1) * page_size
    params["limit"] = page_size
    params["offset"] = offset

    # Skills subquery — dialect-aware
    if is_sqlite:
        skills_sub = (
            f"(SELECT GROUP_CONCAT(skill, ', ') FROM "
            f"(SELECT skill FROM {skills_t} s WHERE job_id = j.job_id ORDER BY confidence DESC LIMIT 8))"
        )
    else:
        skills_sub = (
            f"(SELECT STRING_AGG(skill, ', ' ORDER BY confidence DESC) FROM "
            f"(SELECT skill, confidence FROM {skills_t} s WHERE job_id = j.job_id "
            f"ORDER BY confidence DESC LIMIT 8) _s)"
        )

    with engine.connect() as conn:
        total = conn.execute(text(
            f"SELECT COUNT(*) FROM {jobs_t} j {where}"
        ), params).scalar() or 0

        rows = conn.execute(text(f"""
            SELECT j.job_id, j.title, j.company, j.location,
                   -- The response has no currency field and the site shows pounds,
                   -- so a salary in another currency is left out, not relabelled.
                   -- So is an amount that cannot be a year's pay, such as a day rate.
                   CASE WHEN {_YEARLY_POUNDS} THEN j.salary_min END AS salary_min,
                   CASE WHEN {_YEARLY_POUNDS} THEN j.salary_max END AS salary_max,
                   j.work_model,
                   j.experience_level, j.role_category, j.source,
                   j.offers_sponsorship, j.posted_date, j.scraped_at, j.url,
                   j.is_startup, j.company_stage, j.closed_on,
                   CASE WHEN j.closed_on IS NOT NULL THEN 'closed'
                        WHEN j.scraped_at >= :open_from THEN 'open'
                        ELSE 'unconfirmed' END AS status,
                   COALESCE({skills_sub}, '') AS skills
            FROM {jobs_t} j
            {where}
            ORDER BY j.scraped_at DESC
            LIMIT :limit OFFSET :offset
        """), params).mappings().fetchall()

    jobs = []
    for r in rows:
        d = dict(r)
        # Serialise dates as strings
        for f in ("posted_date", "scraped_at", "closed_on"):
            if d.get(f) is not None and not isinstance(d[f], str):
                d[f] = str(d[f])
        # Split skills CSV into list
        d["skills"] = [s.strip() for s in (d.get("skills") or "").split(",") if s.strip()]
        jobs.append(d)

    result = {
        "jobs":      jobs,
        "total":     int(total),
        "page":      page,
        "page_size": page_size,
        # Ceiling division. The site links to the last page, so it is never one we refuse.
        "pages":     min(MAX_PAGE, max(1, -(-int(total) // page_size))),
    }
    # Short TTL so freshly-scraped jobs appear quickly
    cache.set(cache_key, result)
    return result


# ── Market tools for Claude ───────────────────────────────────────────────────

mcp_endpoint = McpEndpoint(build_server(MarketTools(MarketData(
    snapshot=lambda: get_market_snapshot(week=None),
    skills=_counted_skills,
    trending=lambda: get_trending_skills(7),
    salary=_salary_in_city,
    cities=get_cities,
    jobs=_find_jobs,
))), settings.api.mcp_max_active)
app.router.routes.append(Route("/mcp", endpoint=mcp_endpoint, include_in_schema=False))


# ── Health endpoint ───────────────────────────────────────────────────────────

# Hosting and the website ask often, so the answer is reused for a few seconds
_health: CachedValue[HealthResponse] = CachedValue(settings.api.health_cache_s)


@app.get("/api/v1/health", response_model=HealthResponse, summary="Platform health")
async def health() -> HealthResponse:
    return _health.get(_read_health)


def _read_health() -> HealthResponse:
    from marketforge.memory.postgres import get_sync_engine
    from sqlalchemy import text
    from datetime import datetime, timezone

    engine    = get_sync_engine()
    is_sqlite = engine.dialect.name == "sqlite"
    runs_t    = "pipeline_runs" if is_sqlite else "market.pipeline_runs"
    jobs_t    = shown_jobs(is_sqlite)

    try:
        with engine.connect() as conn:
            last_run = conn.execute(text(
                f"SELECT MAX(completed_at) FROM {runs_t} WHERE status = 'success'"
                " AND dag_name IN ('worker_ingest', 'dag_ingest_primary')"
            )).scalar()
            total_jobs= conn.execute(text(f"SELECT COUNT(*) FROM {jobs_t} j")).scalar() or 0
    except Exception:
        return HealthResponse(status="degraded", last_ingestion=None, data_freshness_h=None, jobs_total=0, version="0.1.0")

    freshness = None
    if last_run:
        try:
            if isinstance(last_run, str):
                last_run = datetime.fromisoformat(last_run)
            freshness = round((datetime.now(timezone.utc) - last_run.replace(tzinfo=timezone.utc)).total_seconds() / 3600, 1)
        except Exception:
            pass

    status_str = "healthy" if (freshness is not None and freshness < 72) else "stale"
    return HealthResponse(
        status=status_str,
        last_ingestion=str(last_run) if last_run else None,
        data_freshness_h=freshness,
        jobs_total=int(total_jobs),
        version="0.1.0",
    )


# ── CV Upload + ATS Score + Career Gap endpoint ───────────────────────────────

# Below this word count, a "successfully parsed" document is treated as
# extraction failure (most commonly a scanned/image-only PDF) rather than a
# genuinely terse CV.
MIN_CV_WORD_COUNT = 30


class CVATSBreakdown(BaseModel):
    keyword_match: int
    structure:     int
    readability:   int
    completeness:  int
    format_safety: int


class CVGapPlan(BaseModel):
    short_term: list[str]   # 0–3 months
    mid_term:   list[str]   # 3–12 months
    long_term:  list[str]   # 12+ months


class CVAnalysisReport(BaseModel):
    session_token:     str              # anonymous, no PII
    ats_score:         int              # 0–100
    ats_grade:         str              # A+/A/B/C/D
    ats_breakdown:     CVATSBreakdown
    ats_issues:        list[str]        # actionable fix suggestions
    skills_found:      list[str]        # skills extracted from CV
    skills_missing:    list[str]        # top market skills not in CV
    keyword_match_pct:         int
    keyword_match_numerator:   int      # how many of the compared top skills were found
    keyword_match_denominator: int      # how many top skills were compared against; 0 = no market data for this role
    market_match_pct:          int
    market_match_sample_size:  int      # postings sampled; 0 = no data, market_match_pct is a placeholder
    gap_plan:          CVGapPlan
    narrative_summary: str
    pii_scrubbed:      list[str]        # PII types that were found and stripped
    data_retained:     bool = False     # always False — GDPR guarantee


@app.post(
    "/api/v1/career/cv-analyse",
    response_model=CVAnalysisReport,
    summary="CV upload → ATS score + career gap analysis",
    description=(
        "Upload a CV (PDF or DOCX, max 5 MB and 20 pages) and receive an ATS compatibility score, "
        "skill gap analysis, and a short/mid/long-term career plan. "
        "No CV data is stored — processing is in-memory only (GDPR compliant)."
    ),
)
async def analyse_cv(
    request:     Request,
    fastapi_response: Response,
    cv_file:     UploadFile = File(..., description="PDF or DOCX CV, max 5 MB"),
    target_role: str        = Query(default="ml_engineer", max_length=100),
    consent:     bool       = False,
) -> CVAnalysisReport:
    from marketforge.cv.scanner  import scan_file
    from marketforge.cv.sandbox  import parse_cv_isolated
    from marketforge.cv.ats_scorer import score_cv
    from marketforge.cv.gdpr     import build_gdpr_context, ConsentNotGiven

    ip = client_address(request)   # the rate limit was applied before the upload was read

    # ── Validate target_role against injection ────────────────────────────────
    role_check = validate_input(target_role, field_name="target_role", source_ip=ip, max_length=100)
    if not role_check.allowed:
        raise ApiError("input_rejected")
    target_role = role_check.sanitised_text

    # ── GDPR consent gate ─────────────────────────────────────────────────────
    if not consent:
        raise ApiError("consent_required")

    # ── Read file into memory (never touch disk) ──────────────────────────────
    raw_bytes = await cv_file.read()

    # ── Security scan ─────────────────────────────────────────────────────────
    scan = await asyncio.to_thread(scan_file, raw_bytes)
    if not scan.allowed:
        logger.warning("cv.endpoint.scan_rejected", reason=scan.rejection_reason)
        raise cv_error(scan.rejection_reason)

    # ── Parse CV ──────────────────────────────────────────────────────────────
    cv = await asyncio.to_thread(parse_cv_isolated, raw_bytes, scan.file_type)
    if cv.error:
        raise cv_error(cv.error)

    # A scanned/image-only PDF (or a near-blank document) "parses" without
    # raising — pdfplumber/pypdf/python-docx just return little or no text.
    # That used to flow silently through GDPR scrub, ATS scoring and the LLM
    # plan, producing a confusing near-empty report with no indication that
    # extraction actually failed. Gate on word count, not character count, so
    # a genuinely terse one-page CV isn't rejected.
    if len(cv.raw_text.split()) < MIN_CV_WORD_COUNT:
        raise ApiError("cv_no_text")

    # ── GDPR: strip PII before any further processing ─────────────────────────
    try:
        gdpr_ctx = build_gdpr_context(cv.raw_text, scan.file_hash, consent=True)
    except ConsentNotGiven:
        raise ApiError("consent_required")

    # Replace raw_text with scrubbed version; drop original reference
    cv.raw_text = gdpr_ctx.scrubbed_text
    del raw_bytes   # discard original bytes

    # ── ATS scoring ────────────────────────────────────────────────────────────
    ats = await asyncio.to_thread(score_cv, cv, target_role)

    # ── Market match (SBERT) ───────────────────────────────────────────────────
    match_pct, _, match_sample_size = await asyncio.to_thread(_compute_market_match, ats.skills_found or [target_role], target_role)

    # ── Phase 2: ML gap analysis (demand × salary × recency priority scoring) ──
    from marketforge.cv.gap_analyser import analyse_gaps
    ml_gaps = await asyncio.to_thread(analyse_gaps, ats.skills_found, target_role, top_n=15)
    # ML-ranked missing skills (flat list for display, ordered by priority)
    skills_missing = [g.skill for g in ml_gaps.top_n(10)]
    # If DB has no market data yet fall back to simple heuristic
    if not skills_missing:
        fallback_gaps = await asyncio.to_thread(_compute_skill_gaps, ats.skills_found, target_role)
        skills_missing = [gap["skill"] for gap in fallback_gaps[:10]]

    # ── Phase 2: LLM gap plan seeded with ML-bucketed skills ──────────────────
    gap_plan, narrative = await _generate_cv_gap_plan(
        ats_score      = ats.total,
        skills_found   = ats.skills_found,
        ml_short_term  = [g.skill for g in ml_gaps.short_term[:4]],
        ml_mid_term    = [g.skill for g in ml_gaps.mid_term[:4]],
        ml_long_term   = [g.skill for g in ml_gaps.long_term[:3]],
        target_role    = target_role,
        match_pct      = match_pct if match_sample_size else None,
    )

    # ── Output guardrails ──────────────────────────────────────────────────────
    from marketforge.agents.security.guardrails import validate_output
    narrative, _ = validate_output(narrative)

    logger.info(
        "cv.endpoint.complete",
        session=gdpr_ctx.session_token[:8],
        ats_score=ats.total,
        ats_grade=ats.grade,
        ml_gaps_total=len(ml_gaps.all_gaps),
    )

    return CVAnalysisReport(
        session_token     = gdpr_ctx.session_token,
        ats_score         = ats.total,
        ats_grade         = ats.grade,
        ats_breakdown     = CVATSBreakdown(**ats.breakdown),
        ats_issues        = ats.issues,
        skills_found      = ats.skills_found,
        skills_missing    = skills_missing,
        keyword_match_pct         = ats.keyword_match_pct,
        keyword_match_numerator   = ats.keyword_match_numerator,
        keyword_match_denominator = ats.keyword_match_denominator,
        market_match_pct          = round(match_pct),
        market_match_sample_size  = match_sample_size,
        gap_plan          = gap_plan,
        narrative_summary = narrative,
        pii_scrubbed      = gdpr_ctx.pii_types_found,
        data_retained     = False,
    )


def _default_narrative(
    ats_score: float, match_pct: float | None, target_role: str, has_gaps: bool
) -> str:
    match = "" if match_pct is None else (
        f" Your skills score {match_pct:.0f} out of 100 for similarity to recent "
        f"{target_role} job titles."
    )
    score = f"Your CV scores {ats_score:.0f}/100 for ATS compatibility.{match}"
    if not has_gaps:
        return (
            f"{score} There isn't yet "
            f"enough {target_role} market data to rank specific skill gaps, so this "
            f"is general ATS feedback only."
        )
    return f"{score} The skill gaps below are the ones to close first."


def _narrative_names_extra_skill(narrative: str, allowed: set[str]) -> bool:
    """True if the narrative names a known taxonomy skill outside `allowed`."""
    import re as _re
    from marketforge.nlp.taxonomy import SKILL_TAXONOMY

    allowed_lower   = {s.lower() for s in allowed}
    narrative_lower = narrative.lower()
    for entry in SKILL_TAXONOMY:
        canonical = entry["canonical"]
        if canonical.lower() in allowed_lower:
            continue
        if _re.search(rf"\b{_re.escape(canonical.lower())}\b", narrative_lower):
            return True
    return False


async def _generate_cv_gap_plan(
    ats_score:     float,
    skills_found:  list[str],
    ml_short_term: list[str],
    ml_mid_term:   list[str],
    ml_long_term:  list[str],
    target_role:   str,
    match_pct:     float | None,
) -> tuple[CVGapPlan, str]:
    """
    Build the gap plan. Ranking, bucketing and the plan's structure are
    entirely deterministic — they come from gap_analyser's ML-ranked buckets,
    never the model. The model's only job is to narrate the pipeline's own
    figures in 2 sentences; its output is discarded (in favour of a
    deterministic narrative) if it names any skill outside what was
    computed, so it cannot introduce facts the pipeline didn't produce.
    """
    has_gaps = bool(ml_short_term or ml_mid_term or ml_long_term)

    # One bullet per ML-ranked skill — count and content are fixed by the
    # deterministic buckets, so horizons can no longer end up with wildly
    # uneven item counts the way free-form LLM bullets did.
    short_term = [f"Complete a course or certification in {s}" for s in ml_short_term] \
        or ["Add measurable outcomes and market-relevant keywords to your experience bullets"]
    mid_term = [f"Build a portfolio project using {s}" for s in ml_mid_term] \
        or ["Revisit this analysis once more market data is available for your target role"]
    long_term = [f"Develop deep expertise in {s}" for s in ml_long_term] \
        or ["Continue building depth in your current specialisation"]

    narrative = _default_narrative(ats_score, match_pct, target_role, has_gaps)

    if not has_gaps:
        # Nothing for the model to narrate beyond the score/match figures
        # already in the default narrative — skip the call rather than
        # prompt it with empty buckets and let it invent generic advice.
        return CVGapPlan(short_term=short_term, mid_term=mid_term, long_term=long_term), narrative

    allowed_skills = set(skills_found) | set(ml_short_term) | set(ml_mid_term) | set(ml_long_term)

    try:
        from marketforge.llm import interactive

        found_str = ", ".join(skills_found[:15]) or "none detected"
        gaps_str  = ", ".join(sorted(allowed_skills - set(skills_found))) or "none"

        prompt = f"""You are a UK AI/ML career advisor.

STRUCTURED DATA (the only facts you may use):
- ATS score: {ats_score:.0f}/100
- Target role: {clean_prompt_value(target_role)}
- Skills already in the CV: {found_str}
- Market match: {_describe_match(match_pct)}
- Priority skill gaps to close: {gaps_str}

Write exactly 2 sentences assessing the candidate's current position and what
closing these gaps would achieve. Do not name any skill, tool, framework or
technology other than those listed above. Do not mention company names.
Respond with ONLY the 2 sentences — no labels, no preamble."""

        llm_narrative = await interactive.ask(prompt, tier="fast", agent_name="cv_gap_plan")

        if llm_narrative and not _narrative_names_extra_skill(llm_narrative, allowed_skills):
            narrative = llm_narrative
        else:
            logger.warning("cv.gap_plan.narrative_rejected", reason="named skill outside computed gap list")

    except Exception as exc:
        logger.error("cv.gap_plan.error", error_type=type(exc).__name__)
        # narrative already holds the deterministic default — nothing else to do

    return CVGapPlan(short_term=short_term, mid_term=mid_term, long_term=long_term), narrative


# ── Prometheus metrics ────────────────────────────────────────────────────────

@app.get("/metrics", response_class=PlainTextResponse, include_in_schema=False)
async def metrics(request: Request) -> str:
    if not may_read_metrics(request.headers.get("Authorization")):
        raise ApiError("not_found")
    try:
        from prometheus_client import generate_latest
        return generate_latest().decode("utf-8")
    except Exception:
        return "# prometheus_client not available\n"
