"""HTTP behavior: contracts, limits, authentication and degraded dependencies."""

import json
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app import __version__
from app.cache import RedisCacheBackend, SemanticCache
from app.embeddings import LexicalHashEmbedding
from app.schemas import MAX_INGEST_CHARS
from app.security import RedisRateLimiter
from app.stores import QdrantVectorStore
from tests.conftest import ClientFactory
from tests.doubles import FlakyQdrant, ScriptedLLM, UnreachableRedis, offline_settings
from tests.test_ingestion import make_pdf

JSON = {"Content-Type": "application/json"}


def ingest(client: TestClient, **documents: str) -> None:
    payload = [{"id": key, "text": text} for key, text in documents.items()]
    assert client.post("/documents", json={"documents": payload}).status_code == 201


def upload(client: TestClient, name: str, content: bytes, **form: str) -> Any:
    return client.post("/documents/upload", files={"file": (name, content)}, data=form)


# Documents


def test_document_lifecycle(client: TestClient) -> None:
    long_text = "Sentença do manual de segurança. " * 40
    document = {"id": "handbook/security.md", "text": long_text, "metadata": {"team": "sec"}}

    created = client.post("/documents", json={"documents": [document]}).json()
    chunks = created["chunks_created"]
    assert created == {"ingested": 1, "chunks_created": chunks, "total_chunks": chunks}
    assert chunks > 2

    whole = client.get("/documents/handbook/security.md").json()
    assert whole["metadata"] == {"team": "sec"}
    assert len(whole["chunks"]) == chunks
    part = client.get("/documents/handbook/security.md:chunk-1").json()
    assert part["chunks"] == [whole["chunks"][1]]
    assert part["metadata"]["parent_id"] == "handbook/security.md"

    short = client.post("/documents", json={"documents": [document | {"text": "Nova versão."}]})
    assert short.json()["total_chunks"] == 1
    assert client.get("/documents/handbook/security.md:chunk-1").status_code == 404

    deleted = client.delete("/documents/handbook/security.md")
    assert deleted.json() == {"id": document["id"], "deleted_chunks": 1, "total_chunks": 0}
    assert client.delete("/documents/handbook/security.md").status_code == 404


@pytest.mark.parametrize(
    "documents",
    [
        [],
        [{"id": "a", "text": "  "}],
        [{"id": "x" * 129, "text": "texto"}],
        [{"id": "a:chunk-0", "text": "texto"}],
        [{"id": "a", "text": "um"}, {"id": "a", "text": "dois"}],
        [{"id": "a", "text": "texto", "metadata": {'bad"key': "v"}}],
        [{"id": "a", "text": "texto", "metadata": {"parent_id": "b"}}],
        [{"id": "a", "text": "texto", "metadata": {"key": "v" * 1001}}],
        [{"id": "a", "text": "texto", "metadata": {str(i): "v" for i in range(33)}}],
        [{"id": f"d{i}", "text": "x" * (MAX_INGEST_CHARS // 2 + 1)} for i in range(2)],
    ],
    ids=[
        "empty batch",
        "blank text",
        "long id",
        "reserved id",
        "duplicate ids",
        "invalid metadata key",
        "reserved metadata key",
        "long metadata value",
        "too many metadata keys",
        "too much text",
    ],
)
def test_invalid_documents_are_refused(client: TestClient, documents: list[Any]) -> None:
    assert client.post("/documents", json={"documents": documents}).status_code == 422
    assert client.get("/health").json()["indexed_chunks"] == 0


def test_long_id_can_be_chunked(client: TestClient) -> None:
    document_id = "x" * 128
    ingest(client, **{document_id: "Frase longa o bastante. " * 40})

    assert client.get(f"/documents/{document_id}:chunk-1").status_code == 200


def test_upload_extracts_and_indexes_files(client: TestClient) -> None:
    markdown = upload(
        client,
        "runbook.md",
        b"# SEV1\nAbrir sala de crise.",
        document_id="sev1",
        metadata_json='{"team": "sre", "page": 3}',
    )
    pdf = upload(client, "policy.pdf", make_pdf("Politica de MFA"))

    assert (markdown.status_code, pdf.status_code) == (201, 201)
    assert client.get("/documents/sev1").json()["metadata"] == {
        "filename": "runbook.md",
        "team": "sre",
        "page": "3",
    }
    assert client.get("/documents/policy.pdf").json()["chunks"][0]["text"] == "Politica de MFA"


@pytest.mark.parametrize(
    ("name", "content", "form", "status"),
    [
        ("a.exe", b"MZ", {}, 415),
        ("a.pdf", b"%PDF-1.4 garbage", {}, 422),
        ("a.txt", b"", {}, 422),
        ("a.txt", b"x" * 2000, {}, 413),
        ("a.txt", b"texto", {"document_id": "x" * 129}, 422),
        ("a.txt", b"texto", {"metadata_json": "{"}, 422),
        ("a.txt", b"texto", {"metadata_json": "[]"}, 422),
    ],
)
def test_invalid_uploads_are_client_errors(
    make_client: ClientFactory, name: str, content: bytes, form: dict[str, str], status: int
) -> None:
    client = make_client(offline_settings(max_upload_bytes=1024))

    assert upload(client, name, content, **form).status_code == status


def test_text_larger_than_a_document_is_refused(client: TestClient) -> None:
    assert upload(client, "a.txt", b"x" * (MAX_INGEST_CHARS + 1)).status_code == 413


def test_ingestion_does_not_block_other_requests(make_client: ClientFactory) -> None:
    started, release = threading.Event(), threading.Event()

    class SlowEmbedder(LexicalHashEmbedding):
        def embed_batch(self, texts: list[str]) -> list[list[float]]:
            started.set()
            assert release.wait(10)
            return super().embed_batch(texts)

    client = make_client(embedder=SlowEmbedder())
    responses: list[int] = []
    slow = threading.Thread(
        target=lambda: responses.append(upload(client, "a.txt", b"texto").status_code)
    )
    slow.start()
    assert started.wait(10)

    assert client.get("/health/live").status_code == 200  # Answers while the upload is running.

    release.set()
    slow.join(10)
    assert responses == [201]


# Search and answers


def test_search_explains_scores(client: TestClient) -> None:
    ingest(client, mfa="A VPN exige autenticação multifator.", ferias="Férias no portal Gente.")

    best = client.post("/search", json={"query": "autenticação VPN"}).json()["results"][0]
    assert best["id"] == "mfa"
    assert set(best["scores"]) == {"vector", "lexical", "fused", "rerank"}


@pytest.mark.parametrize(
    "invalid",
    [
        {"query": " "},
        {"query": "a", "top_k": 101},
        {"query": "a", "mode": "fuzzy"},
        {"query": "a", "filters": {'bad"key': "v"}},
        {"query": "a", "unknown": 1},
    ],
)
def test_invalid_searches_are_refused(client: TestClient, invalid: dict[str, Any]) -> None:
    assert client.post("/search", json=invalid).status_code == 422


def test_cache_never_answers_about_another_error_code(make_client: ClientFactory) -> None:
    class SameVectorEmbedder(LexicalHashEmbedding):
        """Worst case of a real model: both questions get the same embedding."""

        def embed_query(self, text: str) -> list[float]:
            return super().embed_query("o que significa o erro")

    client = make_client(embedder=SameVectorEmbedder())
    ingest(client, e42="Erro ERR-5042: gateway fora.", e48="Erro ERR-5048: pool esgotado.")

    first = client.post("/ask", json={"query": "o que é ERR-5042", "top_k": 1}).json()
    second = client.post("/ask", json={"query": "o que é ERR-5048", "top_k": 1}).json()
    repeated = client.post("/ask", json={"query": "o que é o ERR-5048", "top_k": 1}).json()

    assert "gateway" in first["answer"]
    assert "pool" in second["answer"]
    assert not second["cache_hit"]
    assert repeated["cache_hit"]


@pytest.mark.parametrize("change", ["update", "delete", "clear"])
def test_changes_to_the_corpus_invalidate_the_cache(client: TestClient, change: str) -> None:
    ingest(client, prazo="O prazo é de 30 dias.")
    question = {"query": "qual é o prazo"}
    client.post("/search", json=question)
    assert client.post("/search", json=question).json()["cache_hit"]

    if change == "update":
        ingest(client, prazo="O prazo é de 45 dias.")
    elif change == "delete":
        client.delete("/documents/prazo")
    else:
        assert client.delete("/cache").json() == {"cleared": True}

    after = client.post("/search", json=question).json()
    assert not after["cache_hit"]
    expected = {"update": ["O prazo é de 45 dias."], "delete": []}
    assert [r["text"] for r in after["results"]] == expected.get(change, ["O prazo é de 30 dias."])


def test_cache_can_be_disabled(make_client: ClientFactory) -> None:
    client = make_client(offline_settings(cache_backend="none"))
    ingest(client, prazo="O prazo é de 30 dias.")

    for _ in range(2):
        assert not client.post("/search", json={"query": "prazo"}).json()["cache_hit"]


def test_stream_is_server_sent_events(client: TestClient) -> None:
    ingest(client, backup="O backup roda às 02h.")

    response = client.post("/ask/stream", json={"query": "quando roda o backup"})

    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["X-Accel-Buffering"] == "no"
    assert response.text.startswith("event: sources\n")
    assert "event: done\n" in response.text


# Authentication, limits and headers


def test_api_key_protects_everything_but_operations(make_client: ClientFactory) -> None:
    client = make_client(offline_settings(api_key="chave-secreta"))
    question = {"query": "teste"}

    assert client.get("/health").status_code == 200
    assert client.post("/search", json=question).status_code == 401
    for key, status in (("errada", 401), ("não-ascii", 401), ("chave-secreta", 200)):
        headers = {b"X-API-Key": key.encode()}
        assert client.post("/search", json=question, headers=headers).status_code == status


def test_every_data_route_requires_the_api_key(make_client: ClientFactory) -> None:
    client = make_client(offline_settings(api_key="chave-secreta"))
    paths = client.get("/openapi.json").json()["paths"]

    unprotected = {
        path
        for path, methods in paths.items()
        for spec in methods.values()
        if "security" not in spec
    }

    assert unprotected == {"/health", "/health/live", "/metrics"}


def test_rate_limit_ignores_forged_addresses(make_client: ClientFactory) -> None:
    client = make_client(
        offline_settings(trust_proxy_headers=True, rate_limit_requests_per_minute=2)
    )

    def ask(forwarded_for: str) -> Any:
        return client.post(
            "/search", json={"query": "a"}, headers={"X-Forwarded-For": forwarded_for}
        )

    responses = [ask(f"1.1.1.{i}, 203.0.113.7") for i in range(4)]
    assert [response.status_code for response in responses] == [200, 200, 429, 429]
    assert responses[0].headers["X-RateLimit-Remaining"] == "1"
    assert int(responses[2].headers["Retry-After"]) >= 1

    assert ask("203.0.113.8").status_code == 200
    assert client.get("/health", headers={"X-Forwarded-For": "203.0.113.7"}).status_code == 200


def test_excess_requests_are_rejected_even_when_every_worker_is_busy(
    make_client: ClientFactory,
) -> None:
    workers = 40  # Size of the thread pool that runs the endpoints.
    release, busy = threading.Event(), threading.Semaphore(0)

    class StuckEmbedder(LexicalHashEmbedding):
        def embed_query(self, text: str) -> list[float]:
            busy.release()
            release.wait(10)
            return super().embed_query(text)

    client = make_client(
        offline_settings(rate_limit_requests_per_minute=workers), embedder=StuckEmbedder()
    )

    def search() -> int:
        return client.post("/search", json={"query": "a"}).status_code

    with ThreadPoolExecutor(workers + 1) as pool:
        running = [pool.submit(search) for _ in range(workers)]
        assert all(busy.acquire(timeout=10) for _ in range(workers))
        try:
            assert pool.submit(search).result(timeout=3) == 429
        finally:
            release.set()
        assert {future.result(timeout=10) for future in running} == {200}


@pytest.mark.parametrize("path", ["/search", "/documents/upload"])
@pytest.mark.parametrize("declares_length", [True, False])
def test_oversized_bodies_are_cut_off(
    make_client: ClientFactory, path: str, declares_length: bool
) -> None:
    client = make_client(offline_settings(max_request_bytes=10_000))
    sent = 0

    def body() -> Iterator[bytes]:
        nonlocal sent
        for _ in range(100):
            sent += 1000
            yield b" " * 1000

    content_type = "multipart/form-data; boundary=x" if "upload" in path else "application/json"
    response = client.post(
        path,
        content=b" " * 100_000 if declares_length else body(),
        headers={"Content-Type": content_type},
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "The request body exceeds 10000 bytes."


def test_request_id_is_echoed_and_cors_covers_error_responses(make_client: ClientFactory) -> None:
    client = make_client(offline_settings(api_key="k", cors_origins="https://app.test"))

    response = client.post(
        "/search",
        json={"query": "a"},
        headers={"X-Request-ID": "trace-1", "Origin": "https://app.test"},
    )

    assert response.status_code == 401
    assert response.headers["X-Request-ID"] == "trace-1"
    assert response.headers["Access-Control-Allow-Origin"] == "https://app.test"


def test_root_redirects_to_the_documentation(client: TestClient) -> None:
    assert client.get("/", follow_redirects=False).headers["location"] == "/docs"


# Degraded dependencies


def make_flaky_client(make_client: ClientFactory) -> tuple[TestClient, FlakyQdrant]:
    qdrant = FlakyQdrant()
    store = QdrantVectorStore(
        qdrant, collection="docs", vector_size=384, embedding_model="lexical_hash", embedded=True
    )
    return make_client(store=store), qdrant


def test_health_reports_version_and_backends(client: TestClient) -> None:
    body = client.get("/health").json()

    assert body["status"] == "ok"
    assert body["version"] == __version__
    assert body["dependencies"] == {"vector_store": True, "cache": True, "rate_limit": True}
    assert body["backends"]["embeddings"] == "lexical_hash"


def test_vector_store_outage_is_visible_and_retryable(make_client: ClientFactory) -> None:
    client, qdrant = make_flaky_client(make_client)
    qdrant.down = True

    search = client.post("/search", json={"query": "a"})
    assert search.status_code == 503
    assert search.headers["Retry-After"] == "5"
    assert search.json()["detail"] == "vector_store unavailable: ResponseHandlingException"

    health = client.get("/health")
    assert (health.status_code, health.json()["status"]) == (503, "unavailable")
    assert client.get("/health/live").status_code == 200

    metrics = client.get("/metrics")
    assert metrics.status_code == 200
    assert "rag_vector_store_up 0.0" in metrics.text
    assert 'rag_dependency_errors_total{dependency="vector_store"} 1.0' in metrics.text


def test_failed_ingest_keeps_the_document_searchable(make_client: ClientFactory) -> None:
    client, qdrant = make_flaky_client(make_client)
    ingest(client, prazo="O prazo é de 30 dias.")

    qdrant.broken_operations = {"upsert"}
    update = {"documents": [{"id": "prazo", "text": "O prazo é de 45 dias."}]}
    assert client.post("/documents", json=update).status_code == 503

    results = client.post("/search", json={"query": "prazo"}).json()["results"]
    assert [result["text"] for result in results] == ["O prazo é de 30 dias."]


def test_deletion_that_finishes_after_its_timeout_leaves_nothing_cached(
    make_client: ClientFactory,
) -> None:
    client, qdrant = make_flaky_client(make_client)
    ingest(client, prazo="O prazo é de 30 dias.")
    question = {"query": "qual é o prazo"}
    client.post("/search", json=question)

    qdrant.slow_operations.add("delete")
    assert client.delete("/documents/prazo").status_code == 503
    assert not client.post("/search", json=question).json()["cache_hit"]

    qdrant.finish_slow_operations()
    assert client.delete("/documents/prazo").status_code == 404
    assert client.post("/search", json=question).json()["results"] == []


def test_redis_outage_degrades_but_keeps_answering(make_client: ClientFactory) -> None:
    redis: Any = UnreachableRedis()
    client = make_client(
        cache=SemanticCache(RedisCacheBackend(redis, vector_size=384)),
        rate_limiter=RedisRateLimiter(redis),
    )
    ingest(client, backup="O backup roda às 02h.")

    assert client.post("/search", json={"query": "backup"}).json()["results"]
    health = client.get("/health")
    assert (health.status_code, health.json()["status"]) == (200, "degraded")


def test_llm_outage_is_retryable_and_streams_an_error(make_client: ClientFactory) -> None:
    client = make_client(llm=ScriptedLLM(fail_after=0))
    ingest(client, backup="O backup roda às 02h.")
    question = {"query": "quando roda o backup"}

    assert client.post("/ask", json=question).status_code == 503
    assert "event: error\n" in client.post("/ask/stream", json=question).text


# Observability


def test_unexpected_errors_are_logged_counted_and_traceable(
    make_client: ClientFactory, capsys: pytest.CaptureFixture[str]
) -> None:
    class BrokenEmbedder(LexicalHashEmbedding):
        def embed_query(self, text: str) -> list[float]:
            raise RuntimeError("boom")

    client = make_client(embedder=BrokenEmbedder())
    response = client.post("/search", json={"query": "a"}, headers={"X-Request-ID": "trace-9"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal server error.", "request_id": "trace-9"}
    assert 'path="/search",status="500"} 1.0' in client.get("/metrics").text

    logs = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    error = next(entry for entry in logs if entry["level"] == "ERROR")
    assert error["request_id"] == "trace-9"
    assert "RuntimeError: boom" in error["exception"]
    access = next(entry for entry in logs if entry["message"] == "http_request")
    assert (access["path"], access["status_code"]) == ("/search", 500)


def test_metrics_do_not_grow_with_what_clients_invent(client: TestClient) -> None:
    def visit_and_measure(paths: range) -> str:
        for i in paths:
            client.get(f"/invented/{i}")
            client.get(f"/documents/{i}")
            client.request(f"INVENTED{i}", "/search")
        client.get("/metrics")
        return client.get("/metrics").text

    before = visit_and_measure(range(1))
    after = visit_and_measure(range(1, 50))

    assert len(after.splitlines()) == len(before.splitlines())
    assert 'path="unmatched",status="404"} 50.0' in after
    assert 'path="/documents/{document_id:path}",status="404"} 50.0' in after
