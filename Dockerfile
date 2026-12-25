# MarketForge AI Backend — Railway Production Dockerfile
# Pinned by digest, so that a rebuild gives the same system. Dependabot proposes updates.
FROM python:3.11-slim@sha256:460ebf263e489b10d56154d7e3f4380623a3dbbb28c1c71d49a0a9766864801d AS base

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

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

# The model is part of the image, which avoids cold-start delays. A failed download
# fails the build, so an image without it is never released.
ENV HF_HOME=/opt/models
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy source
COPY . .
RUN uv pip install --system --no-deps --build-constraints requirements-build.txt -e .

# Checks that the tables and the skill taxonomy can be created. The build has no
# database, so this uses a local SQLite file. The app creates its own tables on start.
RUN DATABASE_URL_SYNC=sqlite:////tmp/build.db REDIS_URL= GEMINI_API_KEY= python scripts/bootstrap.py \
    && rm -f /tmp/build.db

# The app runs without root rights. It can write to its home, /tmp, the model cache and
# the two folders that the core package keeps next to the installed packages.
RUN useradd --create-home --uid 10001 app \
    && python -c "from marketforge.config import settings as s; print(s.DATA_DIR, s.OUTPUT_DIR)" \
        | tail -n 1 | xargs chown -R app:app "$HF_HOME"
USER app

# Shell form so Railway's $PORT env var is expanded at runtime
CMD ["/bin/sh", "-c", "gunicorn api.main:app -w 2 -k uvicorn.workers.UvicornWorker --bind 0.0.0.0:${PORT:-8000} --timeout 120 --graceful-timeout 30"]
