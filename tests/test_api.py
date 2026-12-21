from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_health_and_metrics(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["indexed_documents"] == 0
    assert body["backends"]["vector_store"] == "memory"
    assert body["backends"]["cache"] == "memory"
    assert body["dependencies"] == {"vector_store": True, "cache": True}

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "rag_documents_indexed 0" in metrics_resp.text
    assert "rag_http_requests_total" in metrics_resp.text


def test_ingest_get_delete_document_lifecycle(client: TestClient) -> None:
    ingest = client.post(
        "/documents",
        json={
            "documents": [
                {
                    "id": "policy-1",
                    "text": "A política de segurança corporativa exige autenticação multifator.",
                    "metadata": {"source": "security", "department": "it"},
                }
            ]
        },
    )
    assert ingest.status_code == 201
    assert ingest.json() == {"ingested": 1, "chunks_created": 1, "total_documents": 1}

    fetched = client.get("/documents/policy-1")
    assert fetched.status_code == 200
    assert fetched.json()["id"] == "policy-1"
    assert fetched.json()["metadata"]["department"] == "it"

    deleted = client.delete("/documents/policy-1")
    assert deleted.status_code == 200
    assert deleted.json() == {"id": "policy-1", "deleted": True, "total_documents": 0}

    missing = client.get("/documents/policy-1")
    assert missing.status_code == 404
    assert client.delete("/documents/policy-1").status_code == 404


def test_ingest_with_chunking(client: TestClient) -> None:
    long_text = " ".join(
        f"Sentença corporativa número {i} sobre arquitetura de segurança e conformidade."
        for i in range(1, 20)
    )
    response = client.post(
        "/documents",
        json={
            "chunk": True,
            "documents": [{"id": "handbook", "text": long_text, "metadata": {"dept": "sec"}}],
        },
    )
    assert response.status_code == 201
    data = response.json()
    assert data["ingested"] == 1
    assert data["chunks_created"] > 1
    assert data["total_documents"] == data["chunks_created"]

    chunk_doc = client.get("/documents/handbook:chunk-0")
    assert chunk_doc.status_code == 200
    assert chunk_doc.json()["metadata"]["parent_id"] == "handbook"


def test_hybrid_search_accent_insensitive_and_metadata_filter(client: TestClient) -> None:
    client.post(
        "/documents",
        json={
            "documents": [
                {
                    "id": "it-1",
                    "text": "A política de segurança corporativa exige autenticação multifator.",
                    "metadata": {"department": "it"},
                },
                {
                    "id": "hr-1",
                    "text": "O manual de segurança no trabalho trata de ergonomia e férias.",
                    "metadata": {"department": "hr"},
                },
            ]
        },
    )
    response = client.post(
        "/search",
        json={"query": "seguranca corporativa", "top_k": 5, "filters": {"department": "it"}},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["cache_hit"] is False
    assert len(body["results"]) == 1
    assert body["results"][0]["id"] == "it-1"
    assert body["results"][0]["scores"] is not None


def test_semantic_cache_hit_filter_isolation_and_clear(client: TestClient) -> None:
    client.post(
        "/documents",
        json={
            "documents": [
                {"id": "1", "text": "manual de férias do RH", "metadata": {"dept": "hr"}},
                {"id": "2", "text": "manual de férias de engenharia", "metadata": {"dept": "eng"}},
            ]
        },
    )
    first = client.post("/search", json={"query": "manual de férias", "filters": {"dept": "hr"}})
    assert first.json()["cache_hit"] is False
    assert [r["id"] for r in first.json()["results"]] == ["1"]

    # Same query without accent should hit semantic cache for same filter
    second = client.post("/search", json={"query": "manual de ferias", "filters": {"dept": "hr"}})
    assert second.json()["cache_hit"] is True
    assert [r["id"] for r in second.json()["results"]] == ["1"]

    # Different filter must NOT hit the previous cached result
    other_filter = client.post(
        "/search", json={"query": "manual de férias", "filters": {"dept": "eng"}}
    )
    assert other_filter.json()["cache_hit"] is False
    assert [r["id"] for r in other_filter.json()["results"]] == ["2"]

    # Manual cache clear
    cleared = client.delete("/cache")
    assert cleared.status_code == 200
    assert cleared.json() == {"cleared": True}

    after_clear = client.post(
        "/search", json={"query": "manual de férias", "filters": {"dept": "hr"}}
    )
    assert after_clear.json()["cache_hit"] is False


def test_cache_keeps_results_for_larger_follow_up_request(client: TestClient) -> None:
    client.post(
        "/documents",
        json={
            "documents": [
                {"id": "3", "text": "alpha beta", "metadata": {}},
                {"id": "4", "text": "alpha gamma", "metadata": {}},
            ]
        },
    )
    client.post("/search", json={"query": "alpha", "top_k": 1})
    response = client.post("/search", json={"query": "alpha", "top_k": 2})
    assert len(response.json()["results"]) == 2
    assert response.json()["cache_hit"] is True


def test_ask_rag_endpoint_returns_grounded_citations(client: TestClient) -> None:
    client.post(
        "/documents",
        json={
            "documents": [
                {
                    "id": "sre-1",
                    "text": (
                        "Snapshots horários do Qdrant garantem RPO de 15 minutos "
                        "e RTO de 30 minutos."
                    ),
                    "metadata": {"team": "sre"},
                }
            ]
        },
    )
    response = client.post("/ask", json={"query": "Qual é o RPO do Qdrant?", "top_k": 2})
    assert response.status_code == 200
    body = response.json()
    assert "[1]" in body["answer"]
    assert "RPO" in body["answer"]
    assert body["provider"] == "extractive"
    assert len(body["citations"]) == 1
    assert body["citations"][0]["document_id"] == "sre-1"
    assert body["cache_hit"] is False

    # Follow-up ask reuses semantic cache
    cached_resp = client.post("/ask", json={"query": "Qual e o RPO do Qdrant?", "top_k": 2})
    assert cached_resp.status_code == 200
    assert cached_resp.json()["cache_hit"] is True


def test_validation_errors_and_request_id_sanitization(client: TestClient) -> None:
    assert client.post("/search", json={"query": "   "}).status_code == 422
    assert client.post("/search", json={"query": "ok", "unknown": 1}).status_code == 422
    assert client.post("/documents", json={"documents": []}).status_code == 422

    # Valid X-Request-ID is echoed back
    valid = client.get("/health", headers={"X-Request-ID": "trace-abc_123"})
    assert valid.headers["X-Request-ID"] == "trace-abc_123"

    # Malicious / newline X-Request-ID is replaced with a fresh UUID
    malicious = client.get("/health", headers={"X-Request-ID": "bad id with spaces\r\n"})
    assert malicious.headers["X-Request-ID"] != "bad id with spaces\r\n"
    assert len(malicious.headers["X-Request-ID"]) == 36


def test_api_key_authentication_and_rate_limiting() -> None:
    protected_settings = Settings(
        app_env="test",
        api_key="super-secret-key",
        rate_limit_requests_per_minute=2,
    )
    protected_client = TestClient(create_app(settings=protected_settings))

    # Health bypasses auth and rate limit
    assert protected_client.get("/health").status_code == 200

    # Missing or invalid API key rejected
    assert protected_client.post("/search", json={"query": "test"}).status_code == 401
    assert (
        protected_client.post(
            "/search", json={"query": "test"}, headers={"X-API-Key": "wrong"}
        ).status_code
        == 401
    )

    # Third non-health request hits sliding-window rate limiter (limit=2)
    throttled = protected_client.post(
        "/search", json={"query": "test"}, headers={"X-API-Key": "super-secret-key"}
    )
    assert throttled.status_code == 429
    assert "Retry-After" in throttled.headers
