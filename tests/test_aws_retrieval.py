import asyncio
import importlib
import io
import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from api import titan


def test_titan_api_key_path_uses_expected_model_and_dimensions(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-key")
    monkeypatch.setenv("BEDROCK_REGION", "ap-south-1")
    response = io.BytesIO(json.dumps({"embedding": [0.5] * 1024}).encode())
    open_url = MagicMock(return_value=response)
    monkeypatch.setattr(titan, "urlopen", open_url)
    assert len(titan.embed("synthetic question")) == 1024
    request = open_url.call_args.args[0]
    assert request.full_url == "https://bedrock-runtime.ap-south-1.amazonaws.com/model/amazon.titan-embed-text-v2%3A0/invoke"
    assert json.loads(request.data)["dimensions"] == 1024
    assert request.get_header("Authorization") == "Bearer test-key"


def test_titan_rejects_wrong_dimensions(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "test-key")
    monkeypatch.setattr(titan, "urlopen", lambda *a, **kw: io.BytesIO(b'{"embedding": [1]}'))
    with pytest.raises(RuntimeError, match="invalid Titan embedding"):
        titan.embed("synthetic question")


def load_api(monkeypatch, vector_client=None, model_client=None):
    sys.modules.pop("api.main", None)
    api = importlib.import_module("api.main")
    api.vector_client = vector_client
    api.openai_client = model_client or SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=MagicMock(return_value=SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="A grounded answer."))]))
    )))
    api.AUTH_MODE = "api-key"
    monkeypatch.setattr(api, "load_public_resume", lambda: {
        "personal": {"name": "Sample Person", "title": "Engineer", "summary": "Builds APIs."},
        "projects": [{"title": "Example Project", "description": "A public sample project."}],
    })
    monkeypatch.setattr(api, "load_published_notes", lambda: {
        "example-note": {"slug": "example-note", "title": "Example note", "category": "Builds", "date": "2025-01-02", "summary": "A sample note", "body": "A safe note.", "minutes": 4, "sources": []}
    })
    monkeypatch.setattr(api, "embed_query", lambda _q: [0.125] * 1024)
    return api


def test_resume_query_uses_public_structured_context_without_vector_access(monkeypatch):
    vectors = MagicMock()
    api = load_api(monkeypatch, vectors)
    result = asyncio.run(api.query_rag(api.QueryRequest(q="What project was built?")))
    assert result["answer"] == "A grounded answer."
    assert result["sources"][0]["id"] == "resume:public"
    vectors.query_vectors.assert_not_called()
    message = api.openai_client.chat.completions.create.call_args.kwargs["messages"][1]["content"]
    assert "Example Project" in message
    assert "contact" not in message.lower()


def test_note_query_filters_and_returns_only_published_note_sources(monkeypatch):
    vectors = MagicMock()
    vectors.get_index.return_value = {"index": {"dataType": "float32", "dimension": 1024, "distanceMetric": "cosine"}}
    api = load_api(monkeypatch, vectors)
    note = api.load_published_notes()["example-note"]
    vectors.query_vectors.return_value = {"vectors": [
        {"key": "note:example-note", "distance": 0.12, "metadata": {"kind": "field-note", "slug": "example-note", "text": api.public_note_text(note), "revision": api.public_note_revision(note), "title": note["title"], "category": note["category"], "date": note["date"]}},
        {"key": "resume:project", "distance": 0.01, "metadata": {"kind": "resume", "slug": "project", "text": "Must not be cited."}},
        {"key": "note:unpublished", "distance": 0.02, "metadata": {"kind": "field-note", "slug": "unpublished", "text": "Not in the publication bundle."}},
    ]}
    result = asyncio.run(api.query_rag(api.QueryRequest(q="What do the Field Notes say?")))
    assert [source["id"] for source in result["sources"]] == ["note:example-note"]
    assert result["sources"][0]["slug"] == "example-note"
    call = vectors.query_vectors.call_args.kwargs
    assert call["vectorBucketName"] == "portfolio-field-notes"
    assert call["indexName"] == "portfolio-titan-v2"
    assert call["filter"] == {"kind": {"$eq": "field-note"}}
    assert call["queryVector"] == {"float32": [0.125] * 1024}


def test_note_query_with_empty_index_is_safe_and_never_calls_chat(monkeypatch):
    vectors = MagicMock()
    vectors.get_index.return_value = {"index": {"dataType": "float32", "dimension": 1024, "distanceMetric": "cosine"}}
    vectors.query_vectors.return_value = {"vectors": []}
    api = load_api(monkeypatch, vectors)
    with pytest.raises(api.HTTPException) as exc:
        asyncio.run(api.query_rag(api.QueryRequest(q="Summarize the Field Notes")))
    assert exc.value.status_code == 503
    api.openai_client.chat.completions.create.assert_not_called()


def test_forged_note_key_and_metadata_are_not_citations(monkeypatch):
    vectors = MagicMock()
    vectors.get_index.return_value = {"index": {"dataType": "float32", "dimension": 1024, "distanceMetric": "cosine"}}
    vectors.query_vectors.return_value = {"vectors": [
        {"key": "note:example-note", "distance": 0.1, "metadata": {"kind": "field-note", "slug": "other-note", "text": "Injected text."}},
    ]}
    api = load_api(monkeypatch, vectors)
    with pytest.raises(api.HTTPException) as exc:
        asyncio.run(api.query_rag(api.QueryRequest(q="Tell me about the journal notes")))
    assert exc.value.status_code == 503
    api.openai_client.chat.completions.create.assert_not_called()


def test_api_bounds_requests_and_uses_safe_error_response(monkeypatch):
    api = load_api(monkeypatch)
    client = TestClient(api.app)
    assert client.get("/api/health").json() == {"status": "ok"}
    assert client.post("/api/query", json={"q": "SYNTHETIC_SECRET_SENTINEL" * 60}).status_code == 400
    api._daily_requests.clear()
    monkeypatch.setattr(api, "query_rag", lambda _req: None)
    # Exercise the actual route with a tiny async response.
    async def answer(_req):
        return {"answer": "ok", "sources": []}
    monkeypatch.setattr(api, "query_rag", answer)
    for _ in range(api.MAX_DAILY_REQUESTS):
        assert client.post("/api/query", json={"q": "resume"}).status_code == 200
    limited = client.post("/api/query", json={"q": "resume"})
    assert limited.status_code == 429
    assert limited.json()["detail"]["code"] == "daily_limit"


def test_oversized_and_invalid_request_bodies_are_bounded_and_never_echo_or_log(caplog, monkeypatch):
    api = load_api(monkeypatch)
    client = TestClient(api.app)
    sentinel = "SYNTHETIC_SECRET_SENTINEL"
    oversized = client.post("/api/query", content=b"{" + b"x" * (api.MAX_BODY_BYTES + 1))
    invalid = client.post("/api/query", content=("{" + sentinel).encode(), headers={"content-type": "application/json"})
    invalid_model = client.post("/api/query", json={"q": sentinel * 60})
    assert oversized.status_code == 413
    assert invalid.status_code == 400
    assert invalid_model.status_code == 400
    for response in (oversized, invalid, invalid_model):
        assert sentinel not in response.text
    assert sentinel not in caplog.text


def test_dynamodb_daily_limiter_is_atomic_and_explicitly_fail_closed(monkeypatch):
    api = load_api(monkeypatch)
    calls = []

    class FakeDynamo:
        def update_item(self, **kwargs):
            calls.append(kwargs)

    limiter = api.DynamoDailyLimiter("portfolio-daily-limit", client=FakeDynamo())
    limiter.consume("2026-12-30")
    call = calls[0]
    assert call["TableName"] == "portfolio-daily-limit"
    assert call["Key"] == {"pk": {"S": "DAY#2026-12-30"}}
    assert call["ConditionExpression"] == "attribute_not_exists(#count) OR #count < :limit"

    monkeypatch.setenv("RATE_LIMIT_MODE", "dynamodb")
    monkeypatch.delenv("RATE_LIMIT_TABLE", raising=False)
    response = TestClient(api.app).post("/api/query", json={"q": "résumé"})
    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "rate_limit_unavailable"

    monkeypatch.delenv("RATE_LIMIT_MODE", raising=False)
    monkeypatch.setenv("APP_ENV", "production")
    production_response = TestClient(api.app).post("/api/query", json={"q": "résumé"})
    assert production_response.status_code == 503
    assert production_response.json()["detail"]["code"] == "rate_limit_unavailable"
    monkeypatch.setenv("RATE_LIMIT_MODE", "local")
    production_local = TestClient(api.app).post("/api/query", json={"q": "résumé"})
    assert production_local.status_code == 503


def test_dynamodb_limiter_returns_daily_limit_without_querying(monkeypatch):
    api = load_api(monkeypatch)

    class Capped:
        def consume(self, _today):
            raise api.DailyLimitReached

    monkeypatch.setenv("RATE_LIMIT_MODE", "dynamodb")
    monkeypatch.setenv("RATE_LIMIT_TABLE", "portfolio-daily-limit")
    monkeypatch.setattr(api, "get_dynamo_limiter", lambda: Capped())
    response = TestClient(api.app).post("/api/query", json={"q": "résumé"})
    assert response.status_code == 429
    assert response.json()["detail"]["code"] == "daily_limit"
    api.openai_client.chat.completions.create.assert_not_called()


def test_provider_error_does_not_leak_exception_message(monkeypatch):
    api = load_api(monkeypatch)
    api.openai_client.chat.completions.create.side_effect = RuntimeError("SECRET proxy=https://user:pass@example.invalid token=abcd")
    with pytest.raises(api.HTTPException) as exc:
        asyncio.run(api.query_rag(api.QueryRequest(q="Tell me about the résumé")))
    assert exc.value.status_code == 502
    assert "SECRET" not in str(exc.value.detail)
    assert "example.invalid" not in str(exc.value.detail)
