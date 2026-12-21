import os
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.embeddings import FastEmbedDenseEmbedding, cosine_similarity
from app.main import create_app

pytestmark = pytest.mark.integration


def _integration_settings(collection_name: str, rate_limit: int = 100) -> Settings:
    return Settings(
        app_env="integration-test",
        vector_store_backend="qdrant",
        cache_backend="redis",
        rate_limit_backend="redis",
        embedding_provider="fastembed",
        sparse_provider="fastembed_bm25",
        reranker_provider="lexical",
        llm_provider="extractive",
        qdrant_host=os.getenv("QDRANT_HOST", "localhost"),
        qdrant_port=int(os.getenv("QDRANT_PORT", "6333")),
        qdrant_collection=collection_name,
        redis_host=os.getenv("REDIS_HOST", "localhost"),
        redis_port=int(os.getenv("REDIS_PORT", "6379")),
        semantic_cache_threshold=0.92,
        trust_proxy_headers=True,
        rate_limit_requests_per_minute=rate_limit,
    )


def test_real_multilingual_embeddings_understand_portuguese_synonyms() -> None:
    embedder = FastEmbedDenseEmbedding()
    v_ferias = embedder.embed_query("como pedir férias")
    v_solicitar = embedder.embed_query("como solicitar férias")
    v_descanso = embedder.embed_query("como solicitar descanso anual")
    v_unrelated = embedder.embed_query("erro ERR-5048 esgotamento pool PgBouncer")
    v_rh = embedder.embed_query("política de férias do RH")
    v_ti = embedder.embed_query("política de férias do TI")

    # Near-paraphrase crosses cache threshold (0.92); zero-overlap synonym clearly beats unrelated
    assert cosine_similarity(v_ferias, v_solicitar) > 0.92
    assert cosine_similarity(v_ferias, v_descanso) > cosine_similarity(v_ferias, v_unrelated) + 0.25
    # Distinct departments remain below default semantic cache threshold (0.92)
    assert cosine_similarity(v_rh, v_ti) < 0.92


def test_live_qdrant_hybrid_chunk_lifecycle_and_redisearch_knn_cache() -> None:
    collection = f"it_rag_{uuid4().hex[:8]}"
    settings = _integration_settings(collection_name=collection, rate_limit=50)

    with TestClient(create_app(settings=settings)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["dependencies"] == {
            "vector_store": True,
            "cache": True,
            "rate_limit": True,
        }

        # 1. Ingest documents including a multi-chunk manual
        long_manual = " ".join(
            f"Capítulo {i}: procedimentos de auditoria interna e conformidade fiscal da empresa."
            for i in range(1, 20)
        )
        ingest = client.post(
            "/documents",
            json={
                "chunk": True,
                "documents": [
                    {
                        "id": "hr-ferias",
                        "text": (
                            "Colaboradores CLT têm direito a 30 dias de descanso anual remunerado "
                            "após 12 meses, solicitando no portal Gente com 30 dias de aviso."
                        ),
                        "metadata": {"department": "hr"},
                    },
                    {
                        "id": "sre-err-5048",
                        "text": (
                            "Erro ERR-5048 indica esgotamento do pool PgBouncer no Postgres "
                            "primário. Verificar transações ociosas."
                        ),
                        "metadata": {"department": "sre"},
                    },
                    {
                        "id": "manual-auditoria",
                        "text": long_manual,
                        "metadata": {"department": "legal"},
                    },
                ],
            },
        )
        assert ingest.status_code == 201
        total_before = ingest.json()["total_documents"]
        assert total_before >= 5

        # 2. Pure semantic paraphrase query hits real Qdrant dense + sparse RRF
        search_1 = client.post(
            "/search",
            json={"query": "como pedir férias remuneradas CLT", "top_k": 3},
        )
        assert search_1.status_code == 200
        assert search_1.json()["cache_hit"] is False
        assert search_1.json()["results"][0]["id"] == "hr-ferias"

        # 3. Exact technical error code query hits via Qdrant native sparse BM25
        err_search = client.post(
            "/search",
            json={"query": "ERR-5048 PgBouncer", "top_k": 3, "filters": {"department": "sre"}},
        )
        assert err_search.status_code == 200
        assert err_search.json()["results"][0]["id"] == "sre-err-5048"

        # 4. Real Portuguese synonym paraphrase hits RediSearch HNSW KNN cache (single round-trip)
        search_2 = client.post(
            "/search",
            json={"query": "como solicitar férias remuneradas CLT", "top_k": 3},
        )
        assert search_2.status_code == 200
        assert search_2.json()["cache_hit"] is True

        # 5. /ask caches the full LLM answer in RediSearch and skips generation on hit
        ask_1 = client.post("/ask", json={"query": "O que significa o erro ERR-5048?", "top_k": 2})
        assert ask_1.status_code == 200
        assert ask_1.json()["cache_hit"] is False
        assert ask_1.json()["llm_called"] is True

        ask_2 = client.post("/ask", json={"query": "O que significa o erro ERR-5048?", "top_k": 2})
        assert ask_2.status_code == 200
        assert ask_2.json()["cache_hit"] is True
        assert ask_2.json()["llm_called"] is False

        # 6. Chunk reindexing removes stale tail chunks in Qdrant (zero orphans!)
        reindex = client.post(
            "/documents",
            json={
                "chunk": True,
                "documents": [
                    {
                        "id": "manual-auditoria",
                        "text": "Versão resumida única de auditoria.",
                        "metadata": {"department": "legal"},
                    }
                ],
            },
        )
        assert reindex.status_code == 201
        assert reindex.json()["total_documents"] == 3

        # 7. DELETE /documents/{parent_id} removes the document in Qdrant cleanly
        deleted = client.delete("/documents/manual-auditoria")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
        assert deleted.json()["total_documents"] == 2

        client.delete("/cache")


def test_live_redis_distributed_rate_limiter() -> None:
    collection = f"it_rl_{uuid4().hex[:8]}"
    client_ip = f"198.51.100.{uuid4().int % 250 + 1}"
    headers = {"X-Forwarded-For": client_ip}
    settings = _integration_settings(collection_name=collection, rate_limit=2)
    with TestClient(create_app(settings=settings)) as client:
        assert client.post("/search", json={"query": "q"}, headers=headers).status_code == 200
        assert client.post("/search", json={"query": "q"}, headers=headers).status_code == 200
        throttled = client.post("/search", json={"query": "q"}, headers=headers)
        assert throttled.status_code == 429
        assert "Retry-After" in throttled.headers
