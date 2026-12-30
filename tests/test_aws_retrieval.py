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


def test_titan_uses_sigv4_sdk_request_even_when_bearer_secret_exists(monkeypatch):
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "SENTINEL_DO_NOT_USE")
    monkeypatch.setenv("BEDROCK_REGION", "ap-south-1")
    body = io.BytesIO(json.dumps({"embedding": [0.5] * 1024}).encode())
    client = MagicMock()
    client.invoke_model.return_value = {"body": body}
    monkeypatch.setattr(titan, "_client", client)
    assert len(titan.embed("synthetic question")) == 1024
    call = client.invoke_model.call_args.kwargs
    assert call["modelId"] == "amazon.titan-embed-text-v2:0"
    assert call["contentType"] == "application/json"
    assert json.loads(call["body"]) == {"inputText": "synthetic question", "dimensions": 1024, "normalize": True}
    assert "SENTINEL_DO_NOT_USE" not in repr(call)


def test_titan_rejects_wrong_dimensions(monkeypatch):
    client = MagicMock()
    client.invoke_model.return_value = {"body": io.BytesIO(b'{"embedding": [1]}')}
    monkeypatch.setattr(titan, "_client", client)
    with pytest.raises(RuntimeError, match="invalid Titan embedding"):
        titan.embed("synthetic question")


def load_api(monkeypatch, vector_client=None, model_client=None):
    sys.modules.pop("api.main", None)
    api = importlib.import_module("api.main")
    api.vector_client = vector_client
    api.bedrock_runtime_client = model_client or SimpleNamespace(converse=MagicMock(return_value={
        "stopReason": "end_turn", "output": {"message": {"content": [{"text": "A grounded answer."}]}}
    }))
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
    message = api.bedrock_runtime_client.converse.call_args.kwargs["messages"][0]["content"][0]["text"]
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
    api.bedrock_runtime_client.converse.assert_not_called()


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
    api.bedrock_runtime_client.converse.assert_not_called()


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
    api.bedrock_runtime_client.converse.assert_not_called()


def test_provider_error_does_not_leak_exception_message(monkeypatch):
    api = load_api(monkeypatch)
    api.bedrock_runtime_client.converse.side_effect = RuntimeError("SECRET proxy=https://user:pass@example.invalid token=abcd")
    with pytest.raises(api.HTTPException) as exc:
        asyncio.run(api.query_rag(api.QueryRequest(q="Tell me about the résumé")))
    assert exc.value.status_code == 502
    assert "SECRET" not in str(exc.value.detail)
    assert "example.invalid" not in str(exc.value.detail)


def test_bedrock_403_is_safe_and_does_not_attempt_an_alternate_model(monkeypatch):
    from botocore.exceptions import ClientError

    api = load_api(monkeypatch)
    api.bedrock_runtime_client.converse.side_effect = ClientError(
        {"Error": {"Code": "AccessDeniedException", "Message": "SYNTHETIC_SECRET_SENTINEL"},
         "ResponseMetadata": {"HTTPStatusCode": 403}},
        "Converse",
    )
    with pytest.raises(api.HTTPException) as exc:
        asyncio.run(api.query_rag(api.QueryRequest(q="According to the résumé, what is the title?")))
    assert exc.value.status_code == 502
    assert "SYNTHETIC_SECRET_SENTINEL" not in str(exc.value.detail)
    assert api.bedrock_runtime_client.converse.call_count == 1


def test_gpt_oss_converse_shape_uses_low_reasoning_and_discards_reasoning_blocks(monkeypatch):
    api = load_api(monkeypatch)
    api.CHAT_MODEL = "openai.gpt-oss-20b-1:0"
    api.bedrock_runtime_client.converse.return_value = {
        "stopReason": "end_turn",
        "output": {"message": {"content": [
            {"reasoningContent": {"reasoningText": {"text": "PRIVATE_REASONING_SENTINEL"}}},
            {"text": "The public résumé says four years."},
        ]}},
    }
    answer = api.ask_model("How many years?", "Experience: four years")
    call = api.bedrock_runtime_client.converse.call_args.kwargs
    assert call["modelId"] == "openai.gpt-oss-20b-1:0"
    assert call["inferenceConfig"] == {"maxTokens": 384, "temperature": 0}
    assert call["additionalModelRequestFields"] == {"reasoning_effort": "low"}
    assert answer == "The public résumé says four years."
    assert "PRIVATE_REASONING_SENTINEL" not in answer
    assert api.bedrock_runtime_client.converse.call_count == 1


@pytest.mark.parametrize("response", [
    {"stopReason": "max_tokens", "output": {"message": {"content": [{"text": "partial"}]}}},
    {"stopReason": "end_turn", "output": {"message": {"content": []}}},
    {"stopReason": "end_turn", "output": {"message": {"content": [{"reasoningContent": {"text": "only reasoning"}}]}}},
])
def test_incomplete_or_reasoning_only_converse_fails_without_fallback(monkeypatch, response):
    api = load_api(monkeypatch)
    api.bedrock_runtime_client.converse.return_value = response
    with pytest.raises(ValueError, match="incomplete|Empty model response"):
        api.ask_model("question", "public context")
    assert api.bedrock_runtime_client.converse.call_count == 1


def test_bearer_secret_does_not_change_chat_auth_or_leak(monkeypatch):
    api = load_api(monkeypatch)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "SYNTHETIC_BEARER_SENTINEL")
    api.ask_model("question", "public context")
    call = api.bedrock_runtime_client.converse.call_args.kwargs
    assert call["modelId"] == "openai.gpt-oss-20b-1:0"
    assert "SYNTHETIC_BEARER_SENTINEL" not in repr(call)


def test_bedrock_runtime_client_uses_standard_sdk_session(monkeypatch):
    api = load_api(monkeypatch)
    api.bedrock_runtime_client = None
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "SYNTHETIC_BEARER_SENTINEL")
    session = MagicMock()
    client = object()
    session.client.return_value = client
    monkeypatch.setattr(api.boto3, "Session", lambda: session)

    assert api.get_bedrock_runtime_client() is client
    session.client.assert_called_once()
    args, kwargs = session.client.call_args
    assert args == ("bedrock-runtime",)
    assert kwargs["region_name"] == api.REGION
    assert "SYNTHETIC_BEARER_SENTINEL" not in repr((args, kwargs))
