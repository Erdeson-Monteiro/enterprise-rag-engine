import io
from typing import Any

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.config import Settings
from app.main import create_app


def _make_minimal_pdf() -> bytes:
    """Build a tiny valid single-page PDF with readable text for upload tests."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=200)
    # Inject a simple text stream directly onto the blank page
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
    )
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 20 100 Td (Politica de seguranca MFA corporativa) Tj ET")
    page[NameObject("/Contents")] = writer._add_object(stream)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_health_and_prometheus_histograms(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["indexed_documents"] == 0
    assert body["backends"]["vector_store"] == "memory"
    assert body["backends"]["embeddings"] == "lexical_hash"
    assert body["dependencies"] == {"vector_store": True, "cache": True, "rate_limit": True}

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "rag_documents_indexed 0" in metrics_resp.text
    assert 'rag_cache_hits_total{kind="search"}' in metrics_resp.text
    assert 'rag_cache_hits_total{kind="ask"}' in metrics_resp.text
    assert "rag_http_request_duration_seconds_bucket{" in metrics_resp.text
    assert 'le="+Inf"' in metrics_resp.text


def test_chunk_lifecycle_reindex_and_parent_delete_leaves_zero_orphans(
    client: TestClient,
) -> None:
    """Regression test: reindexing a chunked doc with fewer chunks must remove stale tail chunks,
    and DELETE /documents/{parent_id} must remove every derived chunk cleanly.
    """
    long_text = " ".join(
        f"Sentença corporativa número {i} sobre arquitetura de segurança e conformidade antiga."
        for i in range(1, 20)
    )
    first = client.post(
        "/documents",
        json={
            "chunk": True,
            "documents": [{"id": "manual", "text": long_text, "metadata": {"dept": "sec"}}],
        },
    )
    assert first.status_code == 201
    initial_chunks = first.json()["chunks_created"]
    assert initial_chunks >= 3
    assert first.json()["total_documents"] == initial_chunks
    assert client.get("/documents/manual:chunk-0").status_code == 200

    # Reindex the SAME document with much shorter text (1 chunk) — old tail chunks MUST be removed!
    short = client.post(
        "/documents",
        json={
            "chunk": True,
            "documents": [
                {
                    "id": "manual",
                    "text": "Nova política enxuta sobre autenticação FIDO2.",
                    "metadata": {"dept": "sec"},
                }
            ],
        },
    )
    assert short.status_code == 201
    assert short.json() == {"ingested": 1, "chunks_created": 1, "total_documents": 1}
    assert client.get("/documents/manual:chunk-1").status_code == 404

    # Reindex back to multiple chunks and delete via parent ID
    client.post(
        "/documents",
        json={
            "chunk": True,
            "documents": [{"id": "manual", "text": long_text, "metadata": {"dept": "sec"}}],
        },
    )
    deleted = client.delete("/documents/manual")
    assert deleted.status_code == 200
    assert deleted.json() == {
        "id": "manual",
        "deleted": True,
        "deleted_chunks": initial_chunks,
        "total_documents": 0,
    }
    assert client.delete("/documents/manual").status_code == 404


def test_document_upload_markdown_pdf_and_error_handling(client: TestClient) -> None:
    md_resp = client.post(
        "/documents/upload",
        files={"file": ("runbook.md", b"# Runbook SEV1\nAbrir sala de crise em 5 minutos.")},
        data={"document_id": "rb-sev1", "metadata_json": '{"team": "sre"}', "chunk": "true"},
    )
    assert md_resp.status_code == 201
    assert md_resp.json()["ingested"] == 1
    doc = client.get("/documents/rb-sev1")
    assert doc.status_code == 200
    assert doc.json()["metadata"]["team"] == "sre"
    assert doc.json()["metadata"]["filename"] == "runbook.md"

    pdf_bytes = _make_minimal_pdf()
    pdf_resp = client.post(
        "/documents/upload",
        files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
        data={"document_id": "pdf-mfa", "chunk": "false"},
    )
    assert pdf_resp.status_code == 201
    assert "MFA" in client.get("/documents/pdf-mfa").json()["text"]

    bad_ext = client.post(
        "/documents/upload",
        files={"file": ("malware.exe", b"MZ\x90\x00")},
    )
    assert bad_ext.status_code == 415


def test_hybrid_dense_sparse_search_and_metadata_filter(client: TestClient) -> None:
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
    for mode in ("hybrid", "dense", "sparse"):
        response = client.post(
            "/search",
            json={
                "query": "seguranca corporativa",
                "mode": mode,
                "top_k": 5,
                "filters": {"department": "it"},
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert len(body["results"]) == 1
        assert body["results"][0]["id"] == "it-1"


def test_semantic_cache_filter_isolation_and_clear(client: TestClient) -> None:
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

    second = client.post("/search", json={"query": "manual de ferias", "filters": {"dept": "hr"}})
    assert second.json()["cache_hit"] is True

    other_filter = client.post(
        "/search", json={"query": "manual de férias", "filters": {"dept": "eng"}}
    )
    assert other_filter.json()["cache_hit"] is False
    assert [r["id"] for r in other_filter.json()["results"]] == ["2"]

    assert client.delete("/cache").json() == {"cleared": True}
    after_clear = client.post(
        "/search", json={"query": "manual de férias", "filters": {"dept": "hr"}}
    )
    assert after_clear.json()["cache_hit"] is False


def test_ask_caches_llm_answer_and_stream_emits_sse(client: TestClient) -> None:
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
    first = client.post("/ask", json={"query": "Qual é o RPO do Qdrant?", "top_k": 2})
    assert first.status_code == 200
    body = first.json()
    assert "[1]" in body["answer"]
    assert body["cache_hit"] is False
    assert body["llm_called"] is True

    # Follow-up ask hits answer cache and SKIPS the LLM call
    second = client.post("/ask", json={"query": "Qual e o RPO do Qdrant?", "top_k": 2})
    assert second.status_code == 200
    assert second.json()["cache_hit"] is True
    assert second.json()["llm_called"] is False

    # SSE streaming endpoint emits sources, token, and done events
    stream_resp = client.post(
        "/ask/stream",
        json={"query": "Qual é o RTO do Qdrant?", "top_k": 2},
    )
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers["content-type"]
    text = stream_resp.text
    assert "event: sources" in text
    assert "event: token" in text
    assert "event: done" in text


def test_validation_errors_and_request_id_sanitization(client: TestClient) -> None:
    assert client.post("/search", json={"query": "   "}).status_code == 422
    assert client.post("/search", json={"query": "ok", "unknown": 1}).status_code == 422
    assert client.post("/documents", json={"documents": []}).status_code == 422

    valid = client.get("/health", headers={"X-Request-ID": "trace-abc_123"})
    assert valid.headers["X-Request-ID"] == "trace-abc_123"

    malicious = client.get("/health", headers={"X-Request-ID": "bad id\r\n"})
    assert len(malicious.headers["X-Request-ID"]) == 36


def test_api_key_auth_and_proxy_aware_rate_limiting() -> None:
    protected_settings = Settings(
        app_env="test",
        embedding_provider="lexical_hash",
        sparse_provider="lexical_tf",
        reranker_provider="lexical",
        api_key="super-secret-key",
        trust_proxy_headers=True,
        rate_limit_requests_per_minute=2,
    )
    with TestClient(create_app(settings=protected_settings)) as protected:
        assert protected.get("/health").status_code == 200
        assert protected.post("/search", json={"query": "test"}).status_code == 401

        headers_a: dict[str, Any] = {
            "X-API-Key": "super-secret-key",
            "X-Forwarded-For": "203.0.113.10, 10.0.0.1",
        }
        headers_b: dict[str, Any] = {
            "X-API-Key": "super-secret-key",
            "X-Forwarded-For": "203.0.113.20, 10.0.0.1",
        }

        assert protected.post("/search", json={"query": "a"}, headers=headers_a).status_code == 200
        assert protected.post("/search", json={"query": "a"}, headers=headers_a).status_code == 200
        # Client A is now rate limited
        throttled = protected.post("/search", json={"query": "a"}, headers=headers_a)
        assert throttled.status_code == 429
        assert "Retry-After" in throttled.headers

        # Client B behind the same proxy still has its own independent quota
        assert protected.post("/search", json={"query": "a"}, headers=headers_b).status_code == 200
