# MarketForge Backend

**FastAPI + APScheduler Deployment Layer for MarketForge AI**

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.168-green)](https://fastapi.tiangolo.com)
[![Railway](https://img.shields.io/badge/deploy-Railway-blueviolet)](https://railway.app)
![Gunicorn](https://img.shields.io/badge/Gunicorn-2_workers-lightgrey)
![PostgreSQL 18](https://img.shields.io/badge/PostgreSQL-18-blue)
![Redis](https://img.shields.io/badge/Redis-cache-red)

> Live API at the backend for **[www.marketforge.digital](https://www.marketforge.digital)**

---

## What Is This?

This repo is the **production deployment layer** for MarketForge AI. It hosts the FastAPI application and the APScheduler pipeline worker that runs on Railway. It contains no agent or ML code — all intelligence lives in the [`marketforge-ai`](https://github.com/Viraj97-SL/marketforge-ai) core package, installed as a git dependency at build time.

The separation of concerns is deliberate:
- **`marketforge-ai`** — all agent logic, LangGraph graphs, NLP pipelines, ML models, CV analyser
- **`marketforge-backend`** ← you are here — infrastructure: HTTP server, scheduling, rate limiting, CORS, deployment config

---

## Repositories

| Repo | Role | Deployed on |
|---|---|---|
| [`marketforge-ai`](https://github.com/Viraj97-SL/marketforge-ai) | Core package: 9 agents, LangGraph graphs, ML/NLP, CV analyser | Installed as git package |
| **`marketforge-backend`** ← you are here | FastAPI REST API + APScheduler worker | Railway |
| [`marketforge-frontend`](https://github.com/Viraj97-SL/marketforge-frontend) | Next.js 16 dashboard | Vercel |
| [`marketforge-claude`](https://github.com/Viraj97-SL/marketforge-claude) | Claude plugin for the market data | Installed from GitHub |

---

## Recent Updates

### 2026-12-26 — Maintenance release

Full list: [core changelog](https://github.com/Viraj97-SL/marketforge-ai/blob/main/CHANGELOG.md).

- The image installs from a hashed lockfile and runs as a non-root user. CI checks the copied files, the lockfile, dependencies, secrets, tests and the image, and Railway waits for it.
- After each deployment, a release check calls the live API and website.
- The worker reports every job to Telegram and runs overdue jobs after `ingest`.
- `/mcp` serves the market figures to Claude, and `/api/v1/market/research` lists recent papers.
- Every route has a declared limit, and API model calls have a daily budget and a deadline.
- The Railway settings are in the dashboard, and the database is backed up every day.

### 2026-09-03 — Data integrity fixes synced from marketforge-ai + deploy-blocking bug fixed

- Synced the AI/ML relevance gate, salary integrity fixes (day-rate bug, currency detection, IQR outlier trimming), and deeper skill-extraction changes from `marketforge-ai@d5d5cf4` — see that repo's README for full detail.
- **Fixed a deploy-blocking bug**: `pyproject.toml` had a stale duplicate `marketforge-ai` git dependency pinned to a since-renamed branch (`feature/langgraph-refactor`), which no longer resolved for an anonymous clone. Every Railway build was silently failing at the `pip install -e .` step, leaving production stuck on whichever build last succeeded — regardless of what had been pushed since. Removed the redundant declaration; `requirements.txt`'s commit-hash pin (kept current by `sync-repos.sh`) is now the only place `marketforge-ai` is declared. Confirmed fixed via a healthy post-deploy `/api/v1/health` check showing a fresh ingestion.
- Production DB cleanup: removed 871 pre-relevance-gate irrelevant job rows, corrected 13 mis-flagged salary currencies, regenerated the weekly snapshot, flushed the Redis dashboard cache.

### 2026-09-02 — Real external data endpoints synced from marketforge-ai

- Synced 4 new research agents (ONS vacancy trend, Home Office sponsor register, ONS ASHE salary benchmarks, DfE graduate outcomes) and their new tables/endpoints from `marketforge-ai`.
- Added `/api/v1/market/snapshot-history` for time-series charting on the frontend.
- Fixed the ASHE agent grabbing the wrong workbook out of its source zip archive (was storing "hours worked" figures as if they were annual salaries).

---

## Repository Layout

```
marketforge-backend/
├── api/
│   ├── main.py          # FastAPI app: REST endpoints and the MCP server for Claude
│   └── security.py      # SecurityMiddleware: rate limits, request size limits, request IDs
├── worker.py            # Pipeline worker, started by Railway for each run
├── scripts/
│   ├── bootstrap.py     # DB schema init + skill taxonomy seed
│   └── run_pipeline.py  # Manual one-shot pipeline trigger
├── tests/               # API integration tests
├── Dockerfile           # Multi-stage build; pre-installs heavy deps for layer caching
├── requirements.txt       # What the backend needs, and the core commit pin
├── requirements-lock.txt  # Exact versions and hashes the image installs (generated)
├── requirements-build.txt # Hashed build tools: uv, hatchling, setuptools (from requirements-build.in)
├── requirements-ci.txt    # Test tools, CI only
└── pyproject.toml       # Slim manifest — core installed from git
```

There is no `marketforge` source here: the API and the worker load it from the installed core package. Two files are still copied by hand from core, `api/main.py` and `api/security.py`, and CI fails if they differ from the pinned commit. `worker.py` differs from core's on purpose: do not copy it.

---

## Core Dependency

All agent, graph, NLP, and ML code is installed directly from the `marketforge-ai` git repository — pinned to a specific commit hash (not a branch), declared exactly once:

```txt
# requirements.txt
marketforge-ai @ git+https://github.com/Viraj97-SL/marketforge-ai.git@<commit-hash>
```

`pyproject.toml` deliberately does **not** redeclare this dependency. It used to, pinned to a branch name — that duplicate declaration silently drifted stale and broke every Railway build (see Recent Updates, 2026-09-03) until it was removed. `sync-repos.sh` (in `marketforge-ai`) keeps the commit hash current whenever files are synced between the two repos.

### Locked versions

The image and CI install `requirements-lock.txt` with hashes required and the CPU build of PyTorch, then the core package from its pinned commit with `--no-deps`. Building one commit twice therefore gives the same versions.

After changing `requirements.txt` or `pyproject.toml`, or after moving the core pin to a commit with other dependencies, run this and commit the result (CI fails if the lock is out of date):

```bash
pip install uv==0.11.32
python scripts/ci/lock.py            # keeps every locked version that still fits
python scripts/ci/lock.py --upgrade  # or: move everything to the newest versions
```

---

## API Endpoints

All user-facing inputs pass through the LangGraph Department 8 security graph (`run_security_check()`) before any LLM call. All endpoints are rate-limited via Redis.

| Method | Path | Rate limit | Description |
|---|---|---|---|
| `GET` | `/api/v1/health` | 60/min | System status, data freshness, job count |
| `GET` | `/api/v1/market/snapshot` | 100/min | Latest weekly snapshot: skills, salary, sponsorship |
| `GET` | `/api/v1/market/skills` | 100/min | Skill demand index by role category |
| `GET` | `/api/v1/market/salary` | 100/min | Salary p25/p50/p75 benchmarks |
| `GET` | `/api/v1/market/trending` | 100/min | Rising / declining skills week-on-week |
| `GET` | `/api/v1/jobs` | 60/min | Browse indexed roles (filter by role, work model, visa) |
| `GET` | `/api/v1/market/snapshot-history` | 100/min | Weekly snapshot history (job count + salary time-series) |
| `GET` | `/api/v1/market/external/vacancy-trend` | 100/min | Real ONS vacancy trend (external, government-sourced) |
| `GET` | `/api/v1/market/external/sponsor-verification` | 100/min | Home Office sponsor register cross-check |
| `GET` | `/api/v1/market/external/salary-benchmark` | 100/min | ONS ASHE salary benchmark by occupation |
| `GET` | `/api/v1/market/external/graduate-outcomes` | 100/min | DfE graduate employment outcomes |
| `GET` | `/api/v1/market/entry-level/skill-shift` | 100/min | Entry-level vs experienced skill demand comparison |
| `GET` | `/api/v1/market/entry-level/universal-skills` | 100/min | Skills common across all entry-level roles |
| `GET` | `/api/v1/market/entry-level/company-mix` | 100/min | Company-type mix hiring entry-level AI/ML roles |
| `GET` | `/api/v1/market/cities` | 100/min | Cities with the most adverts |
| `GET` | `/api/v1/market/research` | 100/min | Recent papers on topics that UK adverts name |
| `POST` | `/api/v1/career/analyse` | 5/min, 20/day | SBERT semantic match + Gemini 3.8 Flash career narrative |
| `POST` | `/api/v1/career/cv-analyse` | 3/hour | PDF/DOCX upload → ATS score + GDPR-compliant gap plan |
| `POST` | `/mcp` | 300/min | Market tools for Claude (MCP) |
| `GET` | `/metrics` | 10/min, bearer token | Prometheus metrics. 404 without `METRICS_TOKEN` |

### CV Analyser — what happens on POST `/cv-analyse`

```
1. Rate limit check (3/IP/hour)
2. Input validation (injection defence via LangGraph security graph)
3. GDPR consent gate (403 if consent=false)
4. File security scan (magic bytes, PDF JS, AV signatures)
5. In-memory parse (PDF: pdfplumber → pypdf; DOCX: python-docx)
6. PII scrub (email, UK phone, NI number, postcode, DOB, address)
7. ATS scoring (5 dimensions, deterministic, no LLM)
8. ML gap analysis (demand × salary × recency scoring)
9. Gemini 3.5 Flash-Lite gap plan (seeded with ML-ranked buckets only)
10. Output guardrails → return CVAnalysisReport (data_retained=False)
```

No CV text, extracted data, or PII is written to the database at any step.

---

## Security Middleware

`SecurityMiddleware` in `api/security.py` runs on every request before routing:

- **Per-IP rate limiting** via Redis sliding window: see the table above; the values are settings (`API_RATE_*`), listed in the core README
- **Slow request detection**: logs `security.slow_request` warning for responses exceeding 10 seconds with path, hashed address and duration
- **CORS**: `ALLOWED_ORIGINS` env var (defaults to `*` if unset)
- **Security headers**: `X-Content-Type-Options`, `X-Frame-Options`, `X-XSS-Protection`
- **Input validation**: all user text fields pass through `validate_input()` from the LangGraph security graph before any LLM call — catches prompt injection, oversized payloads, and content policy violations

---

## Pipeline Worker

`worker.py` runs as a separate Railway service. Railway starts it on Tuesday and Thursday at 07:00 UTC with `--run-now ingest`. It then runs the other jobs that are overdue, except `cache`, reports each one to Telegram, and exits. Without `--run-now` it stays running and uses the schedule below.

### Schedule (UTC)

| Job | Cron | What runs |
|---|---|---|
| `ingest` | Tue + Thu 07:00 | `run_data_collection_pipeline()` → NLP extraction → `run_market_analysis_pipeline()` → Redis cache invalidation |
| `analysis` | Mon 07:00 | `run_market_analysis_pipeline()` only (weekly snapshot, no scrape) |
| `retrain` | Sun 02:00 | `run_ml_pipeline()` — PSI drift check → retrain if drift exceeds threshold |
| `external_stats` | 1st of the month 03:00 | ONS, Home Office and DfE figures |
| `research` | after `ingest`, when a week is due | Recent arXiv papers, at most $0.05 a run |
| `cache` | every 6h | Redis dashboard cache refresh |

### Manual trigger

```bash
# Trigger specific job immediately (exits after completion)
python worker.py --run-now ingest
python worker.py --run-now analysis
python worker.py --run-now retrain
python worker.py --run-now cache

# Or set env var in Railway to run on next deploy and auto-clear:
# RUN_NOW_ON_START=ingest
```

---

## Railway Deployment

Two Railway services are deployed from this single repo:

| Service | Start command | Notes |
|---|---|---|
| `api` | `gunicorn api.main:app -w 2 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:$PORT` | 2 workers; SBERT model pre-warmed at startup lifespan |
| `worker` (named `friendly-energy`) | `python worker.py --run-now ingest` | Railway starts it on a cron schedule, and it exits when the run is done |

### Service settings (Railway dashboard, Settings → Deploy)

Railway stops reading `railway.toml` on 2027-01-01, so these values are kept in the dashboard. Set them again if the API service is ever recreated:

| Setting of the API service | Value |
|---|---|
| Healthcheck path | `/api/v1/health` |
| Healthcheck timeout | 120 seconds |
| Restart policy | On failure, at most 5 retries |

The `Dockerfile` in the root is found automatically. The worker's start command and cron schedule are in the dashboard too.

Both services share the same PostgreSQL and Redis addons; Railway injects `DATABASE_URL` and `REDIS_URL` automatically.

### How the SBERT model is handled

The `sentence-transformers/all-MiniLM-L6-v2` model (~80 MB) is lazy-loaded as a process-level singleton. With 2 gunicorn workers, each worker loads its own copy on first use. To prevent the cold-start latency (25–35 seconds) from timing out browser connections, the model is now **pre-warmed at startup lifespan** — both workers have the model ready before the first request is served:

```python
@asynccontextmanager
async def lifespan(app):
    await asyncio.to_thread(_get_sbert)   # warm both workers at startup
    logger.info("sbert.warmed")
    yield
```

### Environment variables (set in Railway dashboard)

| Variable | Source | Required |
|---|---|---|
| `DATABASE_URL` | Auto-injected by Railway PostgreSQL addon | Yes |
| `DATABASE_URL_SYNC` | Manually set: same host/db as DATABASE_URL but `postgresql+psycopg2://` prefix | Yes |
| `REDIS_URL` | Auto-injected by Railway Redis addon | Yes |
| `GEMINI_API_KEY` | Google AI Studio | Yes |
| `LANGCHAIN_API_KEY` | LangSmith | For tracing |
| `LANGCHAIN_TRACING_V2` | `true` traces pipeline runs. Always off in the API | No |
| `LANGCHAIN_PROJECT` | `marketforge-ai` | For tracing |
| `ADZUNA_APP_ID` + `ADZUNA_APP_KEY` | Adzuna developer portal | Yes |
| `REED_API_KEY` | Reed developer portal | Yes |
| `TAVILY_API_KEY` | Tavily | For research dept |
| `TELEGRAM_BOT_TOKEN` + `TELEGRAM_CHAT_ID` | Your Telegram bot | Worker, for alerts |
| `METRICS_TOKEN` | A long random value | API, for `/metrics` |
| `API_LLM_DAILY_BUDGET_USD` | Default `1.00` | No |
| `MCP_ENABLED` | Default `true` | No |
| `ENVIRONMENT` | `production` | Yes |
| `LOG_LEVEL` | `INFO` | Yes |
| `LOG_FORMAT` | `json` | Yes |
| `ALLOWED_ORIGINS` | Comma-separated Vercel URLs | Recommended |

---

## Database Schema

All tables live in the `market` schema in PostgreSQL:

| Table | Purpose | Key constraint |
|---|---|---|
| `market.jobs` | Raw + enriched job postings | `ON CONFLICT(job_id) DO UPDATE SET scraped_at` |
| `market.job_skills` | Extracted skills per job | PK `(job_id, skill)` |
| `market.seen_jobs` | Cross-run dedup store | PK `dedup_hash`, TTL-gated |
| `market.weekly_snapshots` | Aggregated market stats | PK `(week_start, role_category)` |
| `market.pipeline_runs` | Telemetry per worker run | — |
| `market.agent_state` | Adaptive params per agent | — |
| `market.job_sources`, `market.job_weeks` | Which source showed a job, and in which weeks | — |
| `market.company_boards` | Company job boards and their status | — |
| `market.alert_log` | Problems found by the checks | — |

`dedup_hash` is SHA-256[:16] of `(title.lower(), company.lower(), location.lower())`.

Market analysis time window: `WHERE scraped_at >= week_start` where `week_start = date.today() - timedelta(days=date.today().weekday())` (Monday of current week). Each run refreshes `scraped_at` for every job it sees again, so jobs that are still online stay in the window.

---

## Local Development

```bash
git clone https://github.com/Viraj97-SL/marketforge-backend.git
cd marketforge-backend

python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # macOS / Linux

pip install -r requirements.txt   # includes the core package and the spaCy model
pip install -e ".[dev]"
```

Create `.env`:

```env
DATABASE_URL=postgresql+asyncpg://marketforge:marketforge@localhost:5432/marketforge
DATABASE_URL_SYNC=postgresql+psycopg2://marketforge:marketforge@localhost:5432/marketforge
REDIS_URL=redis://localhost:6379/0
GEMINI_API_KEY=your_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_PROJECT=marketforge-ai
ADZUNA_APP_ID=...
ADZUNA_APP_KEY=...
REED_API_KEY=...
ENVIRONMENT=development
```

Start local PostgreSQL + Redis:

```bash
docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=marketforge -e POSTGRES_USER=marketforge -e POSTGRES_DB=marketforge postgres:16
docker run -d -p 6379:6379 redis:7
```

Bootstrap the database:

```bash
python scripts/bootstrap.py
```

Run the API:

```bash
uvicorn api.main:app --reload --port 8000
# → http://localhost:8000/docs
```

Run a one-shot pipeline:

```bash
python worker.py --run-now ingest
```

---

## Observability

**LangSmith**: Set `LANGCHAIN_TRACING_V2=true` + `LANGCHAIN_API_KEY` to automatically trace every `graph.ainvoke()` call to [studio.langsmith.com](https://studio.langsmith.com) → Projects → marketforge-ai. Every node's input and output is captured with timing.

**Prometheus**: `GET /metrics` (requires `METRICS_TOKEN` Bearer header in production). Exposes per-endpoint request count, latency histograms, and error rates.

**structlog**: All logs are structured JSON (`LOG_FORMAT=json` in production). Key log events:
- `api.startup` — service boot with dialect and version
- `sbert.warmed` — SBERT model pre-warm complete at startup
- `cv.endpoint.complete` — session token, ATS score, grade, ML gap count
- `security.slow_request` — path, duration ms for requests > 10s
- `worker.ingest.start` / `worker.ingest.done` — pipeline run telemetry

---

## Author

**Viraj Bulugahapitiya** · AI Engineer · MSc Data Science, University of Hertfordshire (2026)

[marketforge.digital](https://marketforge.digital) · [GitHub](https://github.com/Viraj97-SL)
