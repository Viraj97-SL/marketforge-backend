# MarketForge AI Backend — Railway Production Dockerfile
FROM python:3.11-slim AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Ensure local src/ takes precedence over pip-installed marketforge-ai package
ENV PYTHONPATH=/app/src

# Copy deps first for layer caching

# uv lives in its own environment, so nothing it needs ends up next to the app.
# Compile to bytecode at build time, as pip does: it keeps start-up fast.
ENV UV_COMPILE_BYTECODE=1 UV_NO_CACHE=1 UV_TORCH_BACKEND=cpu
COPY requirements-build.txt .
RUN python -m venv /opt/uv \
    && /opt/uv/bin/pip install --no-cache-dir --require-hashes -r requirements-build.txt \
    && ln -s /opt/uv/bin/uv /usr/local/bin/uv

# Every package, including the spaCy model, at the locked version and hash.
COPY requirements-lock.txt .
RUN uv pip install --system --require-hashes --build-constraints requirements-build.txt \
    -r requirements-lock.txt

# The core package comes from a commit, which has no hash, so it is installed on
# its own. Its dependencies are in the lock. (tr: the file may have CRLF endings.)
COPY requirements.txt .
RUN uv pip install --system --no-deps --build-constraints requirements-build.txt \
    "$(grep '^marketforge-ai @' requirements.txt | tr -d '\r')"

# Download the model at build time (avoids cold-start delays)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')" \
    || echo "[WARN] SBERT unavailable"

# Copy source
COPY . .
RUN uv pip install --system --no-deps --build-constraints requirements-build.txt -e .

# Bootstrap DB schema (idempotent)
RUN python scripts/bootstrap.py || echo "[WARN] Bootstrap deferred to first start"

# Shell form so Railway's $PORT env var is expanded at runtime
CMD ["/bin/sh", "-c", "gunicorn api.main:app -w 2 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:${PORT:-8000} --timeout 120 --graceful-timeout 30"]
