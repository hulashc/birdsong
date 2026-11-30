"""Endpoint tests.

The API had no test coverage at all before this: no TestClient, nothing
exercising the upload guards, the history cap, or the 503/422 boundaries.
"""

from __future__ import annotations

import io
import json
import math
import struct
import wave

import pytest
from fastapi.testclient import TestClient

from api import llm, main


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def no_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)


@pytest.fixture
def with_api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-key-not-real")


def _wav_bytes(duration: float = 2.0, sr: int = 22050) -> bytes:
    buf = io.BytesIO()
    n = int(sr * duration)
    frames = b"".join(
        struct.pack("<h", int(16000 * math.sin(2 * math.pi * 440 * i / sr)))
        for i in range(n)
    )
    with wave.open(buf, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(frames)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# ops / data
# ---------------------------------------------------------------------------

def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "version" in body
    assert body["llm"] in {"ready", "not configured"}


def test_health_reports_llm_state_from_live_env(client, monkeypatch):
    """The key is read per call, so health must track the current environment.

    It used to be captured at import, which made a .env loaded afterwards
    invisible.
    """
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert client.get("/health").json()["llm"] == "not configured"

    monkeypatch.setenv("GROQ_API_KEY", "something")
    assert client.get("/health").json()["llm"] == "ready"


def test_list_species(client):
    r = client.get("/api/species")
    assert r.status_code == 200
    names = [s["species"] for s in r.json()]
    # The version 2 envelope keys must never appear as species.
    assert "basis" not in names
    assert "version" not in names
    assert names == sorted(names)


def test_deleted_endpoints_are_gone(client):
    """/api/classify was removed; the browser classifies locally."""
    assert client.post("/api/classify", json={}).status_code == 404


# ---------------------------------------------------------------------------
# /api/process
# ---------------------------------------------------------------------------

def test_process_rejects_unsupported_format(client):
    r = client.post(
        "/api/process",
        files={"file": ("notes.txt", b"not audio", "text/plain")},
    )
    assert r.status_code == 415


def test_process_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1024)
    r = client.post(
        "/api/process",
        files={"file": ("big.wav", _wav_bytes(duration=1.0), "audio/wav")},
    )
    assert r.status_code == 413


def test_process_oversized_upload_leaves_no_temp_file(client, monkeypatch, tmp_path):
    """The 413 path must still clean up its temp file (B3).

    The rejection used to be raised inside the NamedTemporaryFile block,
    before the try/finally that owned the unlink.
    """
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 1024)
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))

    r = client.post(
        "/api/process",
        files={"file": ("big.wav", _wav_bytes(duration=1.0), "audio/wav")},
    )
    assert r.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_process_rejects_too_short_audio(client):
    r = client.post(
        "/api/process",
        files={"file": ("tiny.wav", _wav_bytes(duration=0.01), "audio/wav")},
    )
    assert r.status_code == 422


def test_process_returns_manifold_in_shared_basis(client):
    r = client.post(
        "/api/process",
        files={"file": ("tone.wav", _wav_bytes(duration=2.0), "audio/wav")},
    )
    assert r.status_code == 200
    m = r.json()
    for key in ("species", "sr", "t", "xyz", "energy", "spectral_centroid", "basis"):
        assert key in m
    assert m["species"] == "tone"
    assert len(m["xyz"]) == len(m["t"]) == len(m["energy"])
    assert all(len(p) == 3 for p in m["xyz"])
    # The real data file ships a basis, so uploads are comparable.
    assert m["basis"] == ("shared" if main.store.basis else "local")


def test_process_round_trip_self_classifies():
    """An uploaded reference recording must rank as itself.

    This is the end-to-end proof that uploads land in the stored basis — the
    property that was broken while each species had its own PCA.
    """
    from pathlib import Path

    birds = sorted(Path("birds").glob("robin.*"))
    if not birds:
        pytest.skip("reference audio not present")

    client = TestClient(main.app)
    with open(birds[0], "rb") as fh:
        r = client.post("/api/process", files={"file": (birds[0].name, fh, "audio/mpeg")})
    assert r.status_code == 200

    top = main.store.classify(r.json(), k=3)
    assert top[0]["species"] == "robin"
    assert top[0]["similarity_pct"] >= 95


# ---------------------------------------------------------------------------
# LLM endpoints
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/chat", {"history": [{"role": "user", "content": "hi"}]}),
        ("/api/search", {"query": "dawn singers"}),
        (
            "/api/describe",
            {"species": "robin", "matches": [{"species": "robin", "similarity_pct": 99}]},
        ),
    ],
)
def test_llm_endpoints_503_without_key(client, no_api_key, path, payload):
    r = client.post(path, json=payload)
    assert r.status_code == 503
    assert "GROQ_API_KEY" in r.json()["detail"]


def test_describe_rejects_malformed_matches(client, with_api_key):
    """A match without similarity_pct is a 422, not a 502 (D11).

    It used to reach llm.describe and raise KeyError, surfacing to the caller
    as an opaque "LLM error".
    """
    r = client.post(
        "/api/describe",
        json={"species": "robin", "matches": [{"species": "robin"}]},
    )
    assert r.status_code == 422


def test_chat_caps_history(client, with_api_key, monkeypatch):
    """Only the last _MAX_CHAT_HISTORY turns are forwarded."""
    seen = {}

    async def fake_chat(history, species_context):
        seen["n"] = len(history)
        seen["last"] = history[-1]["content"]
        return "ok"

    monkeypatch.setattr(llm, "chat", fake_chat)

    history = [{"role": "user", "content": f"msg{i}"} for i in range(40)]
    r = client.post("/api/chat", json={"history": history})

    assert r.status_code == 200
    assert seen["n"] == main._MAX_CHAT_HISTORY
    assert seen["last"] == "msg39"


def test_chat_surfaces_llm_failure_as_502(client, with_api_key, monkeypatch):
    async def boom(history, species_context):
        raise RuntimeError("upstream exploded")

    monkeypatch.setattr(llm, "chat", boom)
    r = client.post("/api/chat", json={"history": [{"role": "user", "content": "x"}]})
    assert r.status_code == 502
    assert "upstream exploded" in r.json()["detail"]


def test_search_passes_through_validated_results(client, with_api_key, monkeypatch):
    async def fake_search(query, species_list):
        return [{"species": "robin", "relevance_pct": 90, "reason": "because"}]

    monkeypatch.setattr(llm, "search", fake_search)
    r = client.post("/api/search", json={"query": "garden birds"})
    assert r.status_code == 200
    assert r.json()[0]["species"] == "robin"


# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------

def test_cors_is_not_a_wildcard():
    """The Groq-spending endpoints must not be callable from any origin."""
    assert "*" not in main.ALLOWED_ORIGINS


def test_cors_allows_configured_origin(client):
    origin = main.ALLOWED_ORIGINS[0]
    r = client.options(
        "/api/chat",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r.headers.get("access-control-allow-origin") == origin


def test_cors_rejects_unknown_origin(client):
    r = client.options(
        "/api/chat",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert r.headers.get("access-control-allow-origin") != "https://evil.example"


# ---------------------------------------------------------------------------
# Data file contract
# ---------------------------------------------------------------------------

def test_shipped_data_file_is_version_2_with_basis():
    """The committed data file must carry the shared basis the UI relies on."""
    with open("birdsong_data.json", encoding="utf-8") as fh:
        data = json.load(fh)

    assert data["version"] == 2
    assert set(data) == {"version", "basis", "species"}
    basis = data["basis"]
    assert len(basis["components"]) == 3
    assert basis["coord_scale"] > 0
    assert len(basis["mean"]) == len(basis["scale"]) == 57
    assert len(data["species"]) > 0
