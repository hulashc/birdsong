"""Unit tests for api/llm.py.

Covers the response parsing, retry scope and key handling that previously had
no tests at all.
"""

from __future__ import annotations

import httpx
import pytest

from api import llm


@pytest.fixture(autouse=True)
def fast_sleep(monkeypatch):
    """Retries sleep for seconds; tests should not."""
    async def _no_sleep(_seconds):
        return None

    monkeypatch.setattr(llm.asyncio, "sleep", _no_sleep)


@pytest.fixture
def api_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "sk-secret-value")


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"{self.status_code} error",
                request=httpx.Request("POST", llm.GROQ_URL),
                response=httpx.Response(self.status_code),
            )


def _install_client(monkeypatch, behaviours):
    """Replace httpx.AsyncClient; `behaviours` is a list of responses/exceptions."""
    calls = {"n": 0}
    queue = list(behaviours)

    class _FakeClient:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, *a, **kw):
            calls["n"] += 1
            item = queue.pop(0) if queue else queue_default
            if isinstance(item, Exception):
                raise item
            return item

    queue_default = _FakeResponse(200, {"choices": [{"message": {"content": "ok"}}]})
    monkeypatch.setattr(llm.httpx, "AsyncClient", _FakeClient)
    return calls


def _ok(content: str) -> _FakeResponse:
    return _FakeResponse(200, {"choices": [{"message": {"content": content}}]})


# ---------------------------------------------------------------------------
# Key handling
# ---------------------------------------------------------------------------

def test_available_reads_env_lazily(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert llm.available() is False
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert llm.available() is True


def test_sanitise_error_redacts_key(api_key):
    msg = llm._sanitise_error("request failed for sk-secret-value at url")
    assert "sk-secret-value" not in msg
    assert "[REDACTED]" in msg


def test_sanitise_error_redacts_bearer_header():
    msg = llm._sanitise_error("Authorization: Bearer abc.def.ghi failed")
    assert "abc.def.ghi" not in msg


async def test_call_without_key_raises(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GROQ_API_KEY not set"):
        await llm._call_groq([{"role": "user", "content": "hi"}])


# ---------------------------------------------------------------------------
# Retry scope (D9)
# ---------------------------------------------------------------------------

async def test_transport_error_is_retried(api_key, monkeypatch):
    """Timeouts are transient and should use the remaining attempts.

    The bare `except Exception` used to re-raise immediately, so only HTTP 429
    was ever actually retried.
    """
    calls = _install_client(
        monkeypatch,
        [httpx.ConnectTimeout("timed out"), _ok("recovered")],
    )
    assert await llm._call_groq([{"role": "user", "content": "hi"}]) == "recovered"
    assert calls["n"] == 2


async def test_rate_limit_is_retried(api_key, monkeypatch):
    calls = _install_client(monkeypatch, [_FakeResponse(429), _ok("after wait")])
    assert await llm._call_groq([{"role": "user", "content": "hi"}]) == "after wait"
    assert calls["n"] == 2


async def test_client_error_fails_fast(api_key, monkeypatch):
    """A 400 will never succeed on retry, so it must not burn attempts."""
    calls = _install_client(monkeypatch, [_FakeResponse(400)])
    with pytest.raises(RuntimeError):
        await llm._call_groq([{"role": "user", "content": "hi"}])
    assert calls["n"] == 1


async def test_server_error_is_retried_then_reported(api_key, monkeypatch):
    calls = _install_client(
        monkeypatch,
        [_FakeResponse(500), _FakeResponse(500), _FakeResponse(500)],
    )
    with pytest.raises(RuntimeError):
        await llm._call_groq([{"role": "user", "content": "hi"}])
    assert calls["n"] == llm._MAX_RETRIES


async def test_malformed_success_response_is_not_retried(api_key, monkeypatch):
    calls = _install_client(monkeypatch, [_FakeResponse(200, {"unexpected": True})])
    with pytest.raises(RuntimeError, match="Unexpected response"):
        await llm._call_groq([{"role": "user", "content": "hi"}])
    assert calls["n"] == 1


# ---------------------------------------------------------------------------
# search parsing (B7)
# ---------------------------------------------------------------------------

def test_normalise_species():
    assert llm._normalise_species("Great Tit") == "great_tit"
    assert llm._normalise_species("  ROBIN  ") == "robin"


async def test_search_normalises_returned_names(api_key, monkeypatch):
    """A title-cased reply must come back in canonical form.

    It used to be validated after normalisation but emitted raw, so "Great Tit"
    passed and was returned in a form no downstream lookup would match.
    """
    _install_client(
        monkeypatch,
        [_ok('[{"species": "Great Tit", "relevance_pct": 88, "reason": "loud"}]')],
    )
    results = await llm.search("loud birds", ["great_tit", "robin"])
    assert results == [
        {"species": "great_tit", "relevance_pct": 88, "reason": "loud"}
    ]


async def test_search_strips_markdown_fence(api_key, monkeypatch):
    _install_client(
        monkeypatch,
        [_ok('```json\n[{"species": "robin", "relevance_pct": 70, "reason": "r"}]\n```')],
    )
    results = await llm.search("q", ["robin"])
    assert len(results) == 1
    assert results[0]["species"] == "robin"


async def test_search_drops_unknown_species(api_key, monkeypatch):
    _install_client(
        monkeypatch,
        [_ok('[{"species": "pterodactyl", "relevance_pct": 99, "reason": "no"}]')],
    )
    assert await llm.search("q", ["robin"]) == []


async def test_search_sorts_by_relevance(api_key, monkeypatch):
    _install_client(
        monkeypatch,
        [_ok(
            '[{"species": "robin", "relevance_pct": 40, "reason": "a"},'
            ' {"species": "wren", "relevance_pct": 95, "reason": "b"}]'
        )],
    )
    results = await llm.search("q", ["robin", "wren"])
    assert [r["species"] for r in results] == ["wren", "robin"]


async def test_search_raises_on_invalid_json(api_key, monkeypatch):
    _install_client(monkeypatch, [_ok("I'm afraid I can't do that")])
    with pytest.raises(RuntimeError, match="invalid JSON"):
        await llm.search("q", ["robin"])


# ---------------------------------------------------------------------------
# describe
# ---------------------------------------------------------------------------

async def test_describe_builds_prompt_from_matches(api_key, monkeypatch):
    _install_client(monkeypatch, [_ok("A fine bird.")])
    text = await llm.describe(
        "robin",
        [{"species": "robin", "similarity_pct": 99.4}],
    )
    assert text == "A fine bird."
