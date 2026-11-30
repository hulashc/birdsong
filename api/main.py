"""
Birdsong FastAPI backend.

Endpoints
---------
GET  /health             – liveness probe
GET  /api/species        – list all species with metadata
POST /api/process        – upload audio → manifold in the shared PCA basis
POST /api/describe       – classification result → LLM species description
POST /api/search         – natural language query → ranked species
POST /api/chat           – conversational birdsong assistant

The published demo itself needs no backend: it renders birdsong_data.json
directly and classifies in the browser with src/knn.js, which is valid because
every species already shares one PCA basis.

Uploads are different. Reproducing librosa's MFCC, chroma and onset features
in JavaScript closely enough to project through that shared basis proved
impractical — the two implementations compute genuinely different features,
with the spectral columns alone differing by a factor of ~11,000 — so an
upload is extracted here and returned already projected into the shared basis.
src/features.js remains as a local fallback for when this service is
unreachable, and its output is labelled approximate because it is not
comparable with the stored species.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from api import __version__, llm
from api.pipeline import process_audio
from api.store import SpeciesStore

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Load .env before anything reads os.environ. api.llm reads GROQ_API_KEY
# lazily, so it picks up whatever this puts in place.
load_dotenv()

DATA_PATH = Path(os.environ.get("BIRDSONG_DATA_PATH", "birdsong_data.json"))

# Browsers enforce CORS, so a wildcard here lets any page spend this service's
# Groq quota. Override with a comma-separated BIRDSONG_ALLOWED_ORIGINS.
_DEFAULT_ALLOWED_ORIGINS = (
    "https://hulashc.github.io",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)
_origins_env = os.environ.get("BIRDSONG_ALLOWED_ORIGINS", "")
ALLOWED_ORIGINS = [o.strip() for o in _origins_env.split(",") if o.strip()] or list(
    _DEFAULT_ALLOWED_ORIGINS
)

# Maximum chat turns to keep in context (prevents token limit crashes)
_MAX_CHAT_HISTORY = 10


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Birdsong API",
    description="Species index and LLM intelligence for the acoustic manifold",
    version=__version__,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

store = SpeciesStore(DATA_PATH)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class DescribeMatch(BaseModel):
    """One entry from the browser-side classifier's ranked output."""
    species: str
    similarity_pct: float
    rank: int | None = None
    distance: float | None = None


class DescribeRequest(BaseModel):
    """Send the classifier's output directly to get an LLM description."""
    species: str                      # top-ranked species name
    matches: list[DescribeMatch]      # full ranked result


class SearchRequest(BaseModel):
    """Natural language bird search."""
    query: str


class ChatMessage(BaseModel):
    role: str   # 'user' or 'assistant'
    content: str


class ChatRequest(BaseModel):
    """Multi-turn conversation. history[-1] is the latest user message."""
    history: list[ChatMessage]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _llm_check() -> None:
    """Raise 503 if the Groq API key is not configured."""
    if not llm.available():
        raise HTTPException(
            503,
            "LLM not available — set the GROQ_API_KEY environment variable "
            "(in .env locally, or in the Render dashboard when deployed)",
        )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", tags=["ops"])
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "version": __version__,
        "species_loaded": str(len(store)),
        "llm": "ready" if llm.available() else "not configured",
    }


@app.get("/api/species", tags=["data"])
def list_species() -> list[dict[str, Any]]:
    return store.list_metadata()


MAX_UPLOAD_BYTES = 50 * 1024 * 1024
ALLOWED_SUFFIXES = {".mp3", ".wav", ".ogg", ".oga", ".flac"}


@app.post("/api/process", tags=["audio"])
async def process(
    file: UploadFile = File(...),
    duration: float = 10.0,
) -> JSONResponse:
    """Upload audio → manifold projected into the shared PCA basis.

    Returning coordinates in the *stored* basis is the point of this endpoint:
    it is what makes an uploaded recording directly comparable with the species
    already in birdsong_data.json, both for the 3D overlay and for kNN.
    """
    duration = min(max(duration, 1.0), 60.0)

    suffix = Path(file.filename or "upload").suffix.lower() or ".wav"
    if suffix not in ALLOWED_SUFFIXES:
        raise HTTPException(415, f"Unsupported audio format: {suffix}")

    # tmp_path is created inside the try so that every exit path — including
    # the 413 below, which previously escaped before any cleanup existed —
    # runs the finally block.
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = tmp.name
            total = 0
            while chunk := await file.read(1 << 20):
                total += len(chunk)
                if total > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "File too large (max 50 MB)")
                tmp.write(chunk)

        species_name = Path(file.filename or "upload").stem.lower().replace(" ", "_")
        try:
            manifold = process_audio(
                tmp_path,
                species=species_name,
                duration=duration,
                basis=store.basis,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(500, f"Processing failed: {exc}") from exc
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    # Tells the client whether these coordinates may be compared with the
    # stored species, or are only meaningful on their own.
    manifold["basis"] = "shared" if store.basis else "local"
    return JSONResponse(content=manifold)


@app.post("/api/describe", tags=["llm"])
async def describe(body: DescribeRequest) -> dict[str, str]:
    """
    Takes the browser classifier's output and returns an LLM-generated
    natural language description of the top species.
    """
    _llm_check()
    matches = [m.model_dump() for m in body.matches]
    try:
        text = await llm.describe(body.species, matches)
    except Exception as exc:
        raise HTTPException(502, f"LLM error: {exc}") from exc
    return {"species": body.species, "description": text}


@app.post("/api/search", tags=["llm"])
async def search(body: SearchRequest) -> list[dict[str, Any]]:
    """
    Natural language search over the species database.

    Example queries:
      - "birds that sing at dawn"
      - "melodic woodland birds"
      - "find me something similar to a robin"
    """
    _llm_check()
    species_names = [s["species"] for s in store.list_metadata()]
    try:
        results = await llm.search(body.query, species_names)
    except Exception as exc:
        raise HTTPException(502, f"LLM error: {exc}") from exc
    return results


@app.post("/api/chat", tags=["llm"])
async def chat(body: ChatRequest) -> dict[str, str]:
    """
    Multi-turn conversational birdsong assistant.

    Send the full conversation history each time. The assistant has context of
    all species in the database. History is capped at the last 10 turns to stay
    within token limits.

    Example body:
    {
      "history": [
        {"role": "user", "content": "What makes a blackbird's song distinctive?"}
      ]
    }
    """
    _llm_check()
    species_names = [s["species"] for s in store.list_metadata()]
    # Cap history to prevent token limit crashes on long conversations
    history = [m.model_dump() for m in body.history[-_MAX_CHAT_HISTORY:]]
    try:
        reply = await llm.chat(history, species_names)
    except Exception as exc:
        raise HTTPException(502, f"LLM error: {exc}") from exc
    return {"role": "assistant", "content": reply}
