"""The parts that only real servers can prove: Qdrant, RediSearch and the ONNX models.

Run `docker compose up -d qdrant redis` and then `make test-integration`.
"""

import os
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from redis import Redis

from app.cache import CacheEntry, RedisCacheBackend, SemanticCache
from app.config import Settings
from app.embeddings import LexicalHashEmbedding, LexicalSparseEmbedding
from app.redis_client import build_redis_client
from app.security import RedisRateLimiter
from app.stores import (
    Chunk,
    IncompatibleCollectionError,
    IndexedChunk,
    QdrantVectorStore,
    build_vector_store,
)
from tests.conftest import ClientFactory
from tests.doubles import offline_settings

pytestmark = pytest.mark.integration

# Read at import time, because a fixture hides the environment from the tests.
SERVERS: dict[str, Any] = {
    "qdrant_host": os.getenv("QDRANT_HOST", "localhost"),
    "qdrant_port": int(os.getenv("QDRANT_PORT", "6333")),
    "redis_host": os.getenv("REDIS_HOST", "localhost"),
    "redis_port": int(os.getenv("REDIS_PORT", "6379")),
}
MODELS_DIR = os.getenv("FASTEMBED_CACHE_DIR")


@pytest.fixture
def settings() -> Iterator[Settings]:
    settings = offline_settings(
        **SERVERS,
        vector_store_backend="qdrant",
        cache_backend="redis",
        rate_limit_backend="redis",
        qdrant_collection=f"it_{uuid4().hex[:8]}",
        fastembed_cache_dir=MODELS_DIR,
    )
    yield settings
    QdrantClient(host=settings.qdrant_host, port=settings.qdrant_port).delete_collection(
        settings.qdrant_collection
    )


@pytest.fixture
def redis(settings: Settings) -> Iterator[Redis]:
    client = build_redis_client(settings)
    yield client
    client.close()


@pytest.fixture
def store(settings: Settings) -> QdrantVectorStore:
    return open_store(settings)


def open_store(settings: Settings, model: str = "model-a", size: int = 64) -> QdrantVectorStore:
    return build_vector_store(settings, vector_size=size, embedding_model=model)


def indexed(chunk_id: str, text: str, parent: str | None = None, **metadata: str) -> IndexedChunk:
    return IndexedChunk(
        Chunk(chunk_id, parent or chunk_id, text, metadata),
        LexicalHashEmbedding(64).embed_query(text),
        LexicalSparseEmbedding().embed_query(text),
    )


def test_full_stack_with_the_real_models(make_client: ClientFactory, settings: Settings) -> None:
    production_like = settings.model_copy(
        update={
            "embedding_provider": "fastembed",
            "sparse_provider": "fastembed_bm25",
            "reranker_provider": "fastembed",
        }
    )
    client = make_client(production_like)
    documents = [
        {"id": "ferias", "text": "Colaboradores CLT têm direito a 30 dias de férias por ano."},
        {"id": "err-5042", "text": "ERR-5042 indica falha no gateway de pagamento."},
        {"id": "err-5048", "text": "ERR-5048 indica esgotamento do pool do PgBouncer."},
    ]
    assert client.post("/documents", json={"documents": documents}).status_code == 201
    assert client.get("/health").json()["status"] == "ok"

    def ask(query: str) -> dict[str, Any]:
        body: dict[str, Any] = client.post("/ask", json={"query": query}).json()
        return body

    paraphrase = ask("quanto tempo de descanso anual tem um funcionário?")
    assert paraphrase["sources"][0]["id"] == "ferias"

    assert ask("o que significa o erro ERR-5042")["sources"][0]["id"] == "err-5042"
    other_code = ask("o que significa o erro ERR-5048")
    assert other_code["sources"][0]["id"] == "err-5048"
    assert not other_code["cache_hit"]
    assert ask("o que é o erro ERR-5048")["cache_hit"]

    assert ask("qual a capital da Mongólia")["sources"] == []


def test_replace_filters_and_ranking_on_a_real_server(store: QdrantVectorStore) -> None:
    store.replace(["doc"], [indexed(f"doc:chunk-{i}", f"parte {i}", "doc") for i in range(200)])
    store.replace(["doc"], [indexed("doc", "versão final", **{"cost.center": "it"})])
    store.replace(["mfa"], [indexed("mfa", "autenticação multifator", **{"cost.center": "sec"})])

    assert store.count() == 2
    assert [chunk.text for chunk in store.get("doc")] == ["versão final"]

    query = indexed("query", "autenticação multifator")
    hits = store.search(
        dense_vector=query.dense_vector,
        sparse_vector=query.sparse_vector,
        top_k=5,
        filters={"cost.center": "sec"},
    )
    assert [hit.chunk.id for hit in hits] == ["mfa"]
    assert hits[0].score == 1.0
    assert hits[0].vector_score == pytest.approx(1.0, abs=1e-3)


def test_collection_built_with_another_model_is_refused(
    store: QdrantVectorStore, settings: Settings
) -> None:
    store.replace(["a"], [indexed("a", "alfa")])

    open_store(settings)
    with pytest.raises(IncompatibleCollectionError):
        open_store(settings, model="model-b")
    with pytest.raises(IncompatibleCollectionError):
        open_store(settings, size=128)


def test_replicas_can_start_at_the_same_time(settings: Settings) -> None:
    with ThreadPoolExecutor(4) as pool:
        stores = list(pool.map(lambda _: open_store(settings), range(4)))

    assert all(store.healthcheck() for store in stores)


def test_cache_finds_neighbors_expires_and_survives_a_redis_restart(redis: Redis) -> None:
    namespace = f"it:{uuid4().hex[:8]}"
    backend = RedisCacheBackend(redis, vector_size=2, ttl_seconds=60, namespace=namespace)
    version = backend.version()
    backend.put(CacheEntry("scope", "perto", [1.0, 0.0], "a"))
    backend.put(CacheEntry("scope", "longe", [0.0, 1.0], "b"))
    backend.put(CacheEntry("other", "outro escopo", [1.0, 0.0], "c"))

    matches = backend.nearest("scope", [0.9, 0.1], 5)
    assert [match.payload for match in matches] == ["a", "b"]
    assert matches[0].similarity == pytest.approx(0.9939, abs=1e-3)
    keys = list(redis.scan_iter(f"{namespace}:2:*"))
    assert len(keys) == 3
    assert all(0 < redis.ttl(key) <= 60 for key in keys)

    # What a restart without persistence leaves behind: no keys and no index.
    redis.execute_command("FT.DROPINDEX", f"idx:{namespace}:2", "DD")  # type: ignore[no-untyped-call]
    redis.delete(f"{namespace}:version")
    assert backend.nearest("scope", [1.0, 0.0], 5) == []
    assert backend.version() != version
    backend.put(CacheEntry("scope", "depois", [1.0, 0.0], "d"))
    assert [match.payload for match in backend.nearest("scope", [1.0, 0.0], 5)] == ["d"]

    redis.execute_command("FT.DROPINDEX", f"idx:{namespace}:2", "DD")  # type: ignore[no-untyped-call]


def test_cache_invalidation_reaches_every_replica(redis: Redis) -> None:
    namespace = f"it:{uuid4().hex[:8]}"
    first, second = (
        SemanticCache(RedisCacheBackend(redis, vector_size=2, ttl_seconds=60, namespace=namespace))
        for _ in range(2)
    )
    first.put("ask", "prazo", [1.0, 0.0], "30 dias", version=first.version(), params={})
    assert second.get("ask", "prazo", [1.0, 0.0], version=second.version(), params={}) == "30 dias"

    first.invalidate()

    assert second.get("ask", "prazo", [1.0, 0.0], version=second.version(), params={}) is None
    redis.execute_command("FT.DROPINDEX", f"idx:{namespace}:2", "DD")  # type: ignore[no-untyped-call]


def test_rate_limit_is_exact_across_concurrent_replicas(settings: Settings) -> None:
    client_key = uuid4().hex
    replicas = [
        RedisRateLimiter(build_redis_client(settings), requests_per_minute=10) for _ in range(4)
    ]
    barrier = threading.Barrier(16)

    def burst(worker: int) -> int:
        barrier.wait()
        return sum(replicas[worker % 4].allow(client_key).allowed for _ in range(5))

    with ThreadPoolExecutor(16) as pool:
        assert sum(pool.map(burst, range(16))) == 10


def test_api_survives_a_server_without_the_search_module(
    make_client: ClientFactory, settings: Settings
) -> None:
    class PlainRedis:
        """Redis without RediSearch: every FT command is unknown."""

        def __init__(self, client: Redis) -> None:
            self._client = client

        def __getattr__(self, name: str) -> Any:
            return getattr(self._client, name)

        def execute_command(self, *args: Any) -> Any:
            return self._client.execute_command("NOT." + str(args[0]), *args[1:])  # type: ignore[no-untyped-call]

    plain: Any = PlainRedis(build_redis_client(settings))
    client = make_client(settings, cache=SemanticCache(RedisCacheBackend(plain, vector_size=384)))
    client.post("/documents", json={"documents": [{"id": "a", "text": "backup às 02h"}]})

    for _ in range(2):
        response = client.post("/search", json={"query": "backup"})
        assert response.status_code == 200
        assert not response.json()["cache_hit"]


def test_openapi_client_flow_through_every_backend(
    make_client: ClientFactory, settings: Settings
) -> None:
    client: TestClient = make_client(settings)
    document = {"id": "manual", "text": "Frase do manual de auditoria. " * 40}
    created = client.post("/documents", json={"documents": [document]}).json()
    assert created["chunks_created"] > 1

    first = client.post("/search", json={"query": "manual de auditoria"}).json()
    second = client.post("/search", json={"query": "Manual de Auditoria"}).json()
    assert not first["cache_hit"]
    assert second["cache_hit"]
    assert second["results"] == first["results"]

    deleted = client.delete("/documents/manual").json()
    assert deleted == {
        "id": "manual",
        "deleted_chunks": created["chunks_created"],
        "total_chunks": 0,
    }
    assert client.post("/search", json={"query": "manual de auditoria"}).json()["results"] == []
