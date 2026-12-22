import threading
from typing import Any, Literal

import httpx
import pytest
from qdrant_client.http import models as qmodels
from qdrant_client.http.exceptions import UnexpectedResponse

from app.embeddings import LexicalHashEmbedding, LexicalSparseEmbedding
from app.resilience import DependencyError
from app.stores import (
    Chunk,
    FusionConfig,
    IncompatibleCollectionError,
    IndexedChunk,
    QdrantVectorStore,
    SearchHit,
)
from tests.doubles import FlakyQdrant

DENSE = LexicalHashEmbedding(size=64)
SPARSE = LexicalSparseEmbedding()


def make_store(client: Any = None, **options: Any) -> QdrantVectorStore:
    arguments: dict[str, Any] = {
        "collection": "docs",
        "vector_size": 64,
        "embedding_model": "model-a",
        "embedded": True,
    }
    return QdrantVectorStore(client or FlakyQdrant(), **(arguments | options))


def indexed(chunk_id: str, text: str, parent: str | None = None, **metadata: str) -> IndexedChunk:
    return IndexedChunk(
        chunk=Chunk(chunk_id, parent or chunk_id, text, metadata),
        dense_vector=DENSE.embed_query(text),
        sparse_vector=SPARSE.embed_query(text),
    )


def search(store: QdrantVectorStore, query: str, top_k: int = 5, **options: Any) -> list[SearchHit]:
    arguments: dict[str, Any] = {
        "dense_vector": DENSE.embed_query(query),
        "sparse_vector": SPARSE.embed_query(query),
    }
    return store.search(top_k=top_k, **(arguments | options))


def test_replace_drops_the_chunks_a_document_no_longer_has() -> None:
    store = make_store()
    store.replace(
        ["manual"], [indexed(f"manual:chunk-{i}", f"parte {i}", "manual") for i in (0, 1)]
    )
    store.replace(["other"], [indexed("other", "outro documento")])

    store.replace(["manual"], [indexed("manual", "versão curta")])

    assert [chunk.text for chunk in store.get("manual")] == ["versão curta"]
    assert store.get("manual:chunk-1") == []
    assert store.count() == 2


def test_failed_replace_keeps_the_previous_version() -> None:
    client = FlakyQdrant()
    store = make_store(client)
    store.replace(["policy"], [indexed("policy", "versão antiga")])

    client.broken_operations = {"upsert"}
    with pytest.raises(DependencyError, match="vector_store unavailable"):
        store.replace(["policy"], [indexed("policy", "versão nova")])

    assert [chunk.text for chunk in store.get("policy")] == ["versão antiga"]


def test_large_documents_are_written_and_read_in_order() -> None:
    store = make_store()
    total = 300  # More than one upsert batch and more than one scroll page.
    store.replace(
        ["big"],
        [
            indexed(f"big:chunk-{i}", f"parte {i}", "big", chunk_index=str(i))
            for i in reversed(range(total))
        ],
    )

    assert [chunk.text for chunk in store.get("big")] == [f"parte {i}" for i in range(total)]


def test_delete_removes_one_chunk_or_the_whole_document() -> None:
    store = make_store()
    store.replace(["doc"], [indexed(f"doc:chunk-{i}", f"parte {i}", "doc") for i in range(3)])

    assert store.delete("doc:chunk-1") == 1
    assert store.delete("doc") == 2
    assert store.delete("doc") == 0
    assert store.count() == 0


@pytest.mark.parametrize("strategy", ["rrf", "weighted"])
def test_hybrid_search_explains_each_signal(strategy: Literal["rrf", "weighted"]) -> None:
    store = make_store(fusion=FusionConfig(strategy=strategy))
    store.replace(
        ["mfa", "ferias"],
        [indexed("mfa", "autenticação multifator na VPN"), indexed("ferias", "férias do RH")],
    )

    best, other = search(store, "autenticação multifator")

    assert best.chunk.id == "mfa"
    assert best.score > other.score
    assert best.lexical_score == 1.0
    assert best.vector_score is not None
    assert 0 < best.vector_score < 1
    assert other.lexical_score is None  # It shares no term with the query.


@pytest.mark.parametrize("rrf_k", [2, 60])
def test_rrf_score_reflects_the_configured_k(rrf_k: int) -> None:
    store = make_store(fusion=FusionConfig(rrf_k=rrf_k))
    store.replace(["a", "b"], [indexed("a", "alfa beta gama"), indexed("b", "alfa delta")])

    first, second = search(store, "alfa beta gama")

    assert first.score == 1.0  # First in both lists.
    assert second.score == pytest.approx(rrf_k / (rrf_k + 1), abs=1e-5)  # Second in both.


def test_single_signal_search_uses_only_that_signal() -> None:
    store = make_store()
    store.replace(["a"], [indexed("a", "alfa beta")])

    [dense] = search(store, "alfa", sparse_vector=None)
    [sparse] = search(store, "alfa", dense_vector=None)

    assert dense.vector_score == dense.score
    assert dense.lexical_score is None
    assert sparse.lexical_score == sparse.score
    assert sparse.vector_score is None


def test_query_without_words_falls_back_to_the_dense_signal() -> None:
    store = make_store()
    store.replace(["a", "punctuation"], [indexed("a", "alfa"), indexed("punctuation", "!!! ???")])

    assert search(store, "???", dense_vector=DENSE.embed_query("alfa"))[0].chunk.id == "a"
    assert search(store, "???", dense_vector=None) == []


@pytest.mark.parametrize("key", ["department", "cost.center", "área"])
def test_filters_match_metadata_keys_exactly(key: str) -> None:
    store = make_store()
    store.replace(
        ["a", "b"], [indexed("a", "alfa", **{key: "it"}), indexed("b", "alfa", **{key: "hr"})]
    )

    assert [hit.chunk.id for hit in search(store, "alfa", filters={key: "it"})] == ["a"]


def test_reopening_a_collection_requires_the_same_embedding_model() -> None:
    client = FlakyQdrant()
    make_store(client).replace(["a"], [indexed("a", "alfa")])

    make_store(client)
    with pytest.raises(IncompatibleCollectionError, match=r"'model-a'.*'model-b'"):
        make_store(client, embedding_model="model-b")
    with pytest.raises(IncompatibleCollectionError, match="128 dimensions"):
        make_store(client, vector_size=128)


def test_collections_from_other_applications_are_refused() -> None:
    client = FlakyQdrant()
    client.create_collection(
        "docs", vectors_config=qmodels.VectorParams(size=64, distance=qmodels.Distance.COSINE)
    )

    with pytest.raises(IncompatibleCollectionError, match="named vectors"):
        make_store(client)


@pytest.mark.parametrize(
    ("status", "expected"), [(500, DependencyError), (400, UnexpectedResponse)]
)
def test_only_server_failures_are_reported_as_an_outage(
    status: int, expected: type[Exception]
) -> None:
    client = FlakyQdrant()
    store = make_store(client)
    client.error = UnexpectedResponse(status, "reason", b"", httpx.Headers())
    client.down = True

    with pytest.raises(expected):
        store.count()


def test_healthcheck_reports_an_unreachable_server() -> None:
    client = FlakyQdrant()
    store = make_store(client)
    assert store.healthcheck()

    client.down = True
    assert not store.healthcheck()


def test_embedded_mode_supports_concurrent_reads_and_writes() -> None:
    store = make_store()
    failures: list[Exception] = []

    def work(worker: int) -> None:
        try:
            for i in range(15):
                store.replace([f"{worker}-{i}"], [indexed(f"{worker}-{i}", f"alfa {i}")])
                search(store, "alfa")
        except Exception as exc:
            failures.append(exc)

    threads = [threading.Thread(target=work, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    assert store.count() == 90
