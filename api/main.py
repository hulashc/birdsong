"""
Birdsong FastAPI backend.

Endpoints
---------
GET  /health             – liveness probe
GET  /api/species        – list all species with metadata
POST /api/describe       – classification result → LLM species description
POST /api/search         – natural language query → ranked species
POST /api/chat           – conversational birdsong assistant

Audio feature extraction, PCA projection and classification all run in the
browser (``src/features.js``, ``src/knn.js``) so the published demo needs no
backend. See AUDIT.md decision D-2. The server's role is the species index
plus the LLM endpoints.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from api import __version__, llm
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
