# marketforge-backend — Files to Copy from marketforge-ai

Copy these files/folders from `marketforge-ai` into this repo:

## Source code
- `api/main.py`, `api/security.py` — FastAPI app; CI fails if they differ from the pinned core commit
- `scripts/bootstrap.py` — DB schema initialiser

## Keep in this repo (already here)
- `worker.py` — APScheduler pipeline worker; differs from core's on purpose, so never copy it
- `requirements.txt` — holds the core commit pin; `requirements-lock.txt` is generated from it
- `Dockerfile`
- `railway.toml`
- `pyproject.toml`
- `.gitignore`

## Do NOT copy (showcase-only, not needed for production)
- `src/` — the core package is installed from its pinned commit
- `airflow/` — replaced by worker.py APScheduler
- `mlflow/` — MLflow tracking not needed in stripped version
- `notebooks/` — development only
- `tests/` — run locally, not deployed
- `docker-compose.yml` — Railway provides postgres+redis
- `dashboard/` — frontend is separate repo

## After copying, install and test locally:
```bash
pip install -r requirements.txt
python scripts/bootstrap.py
uvicorn api.main:app --reload
```
