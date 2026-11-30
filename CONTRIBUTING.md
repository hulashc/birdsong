# Running locally

## Prerequisites
- Python 3.11–3.13 (CI covers 3.11, the Render target, and 3.13)
- Any static file server for the frontend

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

`requirements.txt` holds runtime dependencies only; `requirements-dev.txt` adds pytest
and ruff and installs both. Render installs only the runtime file.

## Backend

```bash
uvicorn api.main:app --reload
# API docs: http://localhost:8000/docs
```

`.env` is loaded automatically — copy `.env.example` and add `GROQ_API_KEY` to enable the
LLM endpoints. Without it they return 503 and the rest of the API works normally.

On Windows, `.\run.ps1` does the same thing using `.venv`.

## Frontend

A plain ES-module site with no build step. Serve the repo root:

```bash
python -m http.server 5173
```

Then open `http://localhost:5173/index.html?api=http://localhost:8000`.

The `?api=` parameter points the page at your local backend and is remembered for the
session. Without it the page uses the published API. It is the only place the backend URL
is configured.

## Rebuilding the data

```bash
python scripts/download_birds.py          # fetch audio + regenerate
python scripts/download_birds.py --no-process   # fetch only
python process_birds.py                   # regenerate from birds/ as-is
```

`process_birds.py` fits **one** StandardScaler + PCA across every species and projects
all of them through it. Both passes are required — see the module docstring. Audio and
`birdsong_data.json` are both tracked and must be committed together, since the data file
is only meaningful for the recordings it was built from.

## Tests and linting

```bash
pytest -v
ruff check .
ruff check . --fix
```

`pyproject.toml` sets `pythonpath`, so `PYTHONPATH` is not needed.

If you change feature extraction or the projection maths in `api/pipeline.py`, rebuild
the data file and re-run the suite: several tests assert properties of the shipped
`birdsong_data.json`, including that an uploaded reference recording still ranks as
itself.

## Deployment (Render)

1. Push to GitHub — Render auto-deploys from `render.yaml`.
2. `BIRDSONG_DATA_PATH` defaults to the repo-relative `birdsong_data.json`, which is
   tracked, so no disk or upload step is needed.
3. Set `GROQ_API_KEY` in the Render dashboard (it is `sync: false` and deliberately not
   in the repo).
4. Set `BIRDSONG_ALLOWED_ORIGINS` to wherever the frontend is published. CORS is not a
   wildcard, because these endpoints spend the Groq quota.
5. Optionally add a cron job hitting `/health` every 14 minutes to avoid free-tier
   spin-down, which otherwise makes the first upload wait for a cold start.
