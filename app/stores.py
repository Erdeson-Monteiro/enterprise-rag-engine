import re
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from threading import RLock
from typing import Any, Literal, Protocol

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from app.config import Settings
from app.embeddings import SparseVectorData
from app.resilience import DependencyError

SearchMode = Literal["hybrid", "dense", "sparse"]

_POINT_ID_NAMESPACE = uuid.UUID("7f3b5c4d-4d2e-4f8f-92b7-8d6a3e1c4b22")
_PLAIN_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_UPSERT_BATCH_SIZE = 128
_SCROLL_PAGE_SIZE = 256


@dataclass(frozen=True)
class Chunk:
    id: str
    parent_id: str
    text: str
    metadata: dict[str, str]


@dataclass(frozen=True)
class IndexedChunk:
    chunk: Chunk
    dense_vector: list[float]
    sparse_vector: SparseVectorData


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float
    vector_score: float | None
    lexical_score: float | None


@dataclass(frozen=True)
class FusionConfig:
    strategy: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = 60
    vector_weight: float = 0.65
    lexical_weight: float = 0.35


class IncompatibleCollectionError(RuntimeError):
    """The Qdrant collection was built with another embedding model or vector layout."""


class VectorStore(Protocol):
    def replace(self, parent_ids: Sequence[str], chunks: Sequence[IndexedChunk]) -> None:
        """Make `chunks` the whole content of `parent_ids`, dropping what they had before."""
        ...

    def get(self, document_id: str) -> list[Chunk]:
        """Return one chunk by its id, or every chunk of a parent document in order."""
        ...

    def delete(self, document_id: str) -> int: ...

    def search(
        self,
        *,
        dense_vector: list[float] | None,
        sparse_vector: SparseVectorData | None,
        top_k: int,
        filters: dict[str, str] | None = None,
    ) -> list[SearchHit]:
        """Search with the given signals, fusing them when both are present."""
        ...

    def count(self) -> int: ...

    def healthcheck(self) -> bool: ...

    def close(self) -> None: ...


class QdrantVectorStore:
    """Hybrid dense + BM25 search executed by Qdrant.

    HNSW, IDF and rank fusion run inside Qdrant, so API replicas hold no index state. The same
    code serves a remote server and the embedded in-process mode used in development, tests and
    offline evaluation.
    """

    def __init__(
        self,
        client: Any,
        *,
        collection: str,
        vector_size: int,
        embedding_model: str,
        fusion: FusionConfig | None = None,
        metadata_indexes: Sequence[str] = (),
        embedded: bool = False,
    ) -> None:
        self._client = _SerializedClient(client) if embedded else client
        self._collection = collection
        self._vector_size = vector_size
        self._embedding_model = embedding_model
        self._fusion = fusion or FusionConfig()
        with _translate_errors():
            self._ensure_collection()
            self._verify_compatibility()
            if not embedded:  # The embedded mode has no payload indexes.
                for field in ("doc_id", "parent_id", *map(_metadata_path, metadata_indexes)):
                    self._client.create_payload_index(
                        self._collection, field, qmodels.PayloadSchemaType.KEYWORD, wait=True
                    )

    def _ensure_collection(self) -> None:
        if self._client.collection_exists(self._collection):
            return
        try:
            self._client.create_collection(
                self._collection,
                vectors_config={
                    "dense": qmodels.VectorParams(
                        size=self._vector_size, distance=qmodels.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    "sparse": qmodels.SparseVectorParams(modifier=qmodels.Modifier.IDF)
                },
            )
        except UnexpectedResponse as exc:
            if exc.status_code != 409:  # 409: another replica created it first.
                raise

    def _verify_compatibility(self) -> None:
        """Refuse to mix vectors from different models, which would silently ruin relevance."""
        params = self._client.get_collection(self._collection).config.params
        dense = params.vectors.get("dense") if isinstance(params.vectors, dict) else None
        if dense is None or "sparse" not in (params.sparse_vectors or {}):
            raise IncompatibleCollectionError(
                f"Collection '{self._collection}' lacks the 'dense' and 'sparse' named vectors."
            )
        sample, _ = self._client.scroll(self._collection, limit=1, with_payload=True)
        stored_model = (sample[0].payload or {}).get("embedding_model") if sample else None
        if dense.size != self._vector_size or stored_model not in (None, self._embedding_model):
            raise IncompatibleCollectionError(
                f"Collection '{self._collection}' stores {dense.size}-dimensional vectors from "
                f"'{stored_model or 'unknown model'}', but the active model is "
                f"'{self._embedding_model}' ({self._vector_size} dimensions). Point "
                "QDRANT_COLLECTION to a new collection and ingest the documents again."
            )

    def replace(self, parent_ids: Sequence[str], chunks: Sequence[IndexedChunk]) -> None:
        """Write the new chunks first and only then drop the stale ones.

        A failure halfway leaves outdated chunks behind until the ingest is retried, but a
        document never disappears. Concurrent updates to the same document are not serialized.
        """
        points = [self._to_point(item) for item in chunks]
        with _translate_errors():
            for start in range(0, len(points), _UPSERT_BATCH_SIZE):
                batch = points[start : start + _UPSERT_BATCH_SIZE]
                self._client.upsert(self._collection, points=batch, wait=True)
            stale = qmodels.Filter(
                must=[_match_any("parent_id", parent_ids)],
                must_not=[qmodels.HasIdCondition(has_id=[point.id for point in points])],
            )
            self._client.delete(
                self._collection, points_selector=qmodels.FilterSelector(filter=stale), wait=True
            )

    def get(self, document_id: str) -> list[Chunk]:
        chunks: list[Chunk] = []
        offset = None
        with _translate_errors():
            while True:
                records, offset = self._client.scroll(
                    self._collection,
                    scroll_filter=_owned_by(document_id),
                    limit=_SCROLL_PAGE_SIZE,
                    offset=offset,
                    with_payload=True,
                )
                chunks.extend(_to_chunk(record.payload) for record in records)
                if offset is None:
                    break
        exact = [chunk for chunk in chunks if chunk.id == document_id]
        return exact or sorted(chunks, key=lambda c: int(c.metadata.get("chunk_index", 0)))

    def delete(self, document_id: str) -> int:
        selector = _owned_by(document_id)
        with _translate_errors():
            matched = self._client.count(self._collection, count_filter=selector, exact=True).count
            if matched:
                self._client.delete(
                    self._collection,
                    points_selector=qmodels.FilterSelector(filter=selector),
                    wait=True,
                )
        return int(matched)

    def search(
        self,
        *,
        dense_vector: list[float] | None,
        sparse_vector: SparseVectorData | None,
        top_k: int,
        filters: dict[str, str] | None = None,
    ) -> list[SearchHit]:
        query_filter = _metadata_filter(filters)
        sparse = (
            qmodels.SparseVector(indices=sparse_vector.indices, values=sparse_vector.values)
            if sparse_vector is not None and sparse_vector.indices
            else None
        )
        if dense_vector is None or sparse is None:
            signal, query = ("dense", dense_vector) if sparse is None else ("sparse", sparse)
            return self._search_single(signal, query, query_filter, top_k) if query else []
        if self._fusion.strategy == "rrf":
            return self._search_rrf(dense_vector, sparse, query_filter, top_k)
        return self._search_weighted(dense_vector, sparse, query_filter, top_k)

    def _search_single(
        self, signal: str, query: Any, query_filter: qmodels.Filter | None, top_k: int
    ) -> list[SearchHit]:
        request = _signal_request(signal, query, query_filter, top_k, with_payload=True)
        [points] = self._query([request])
        scores = _cosine_scores(points) if signal == "dense" else _relative_scores(points)
        return [
            SearchHit(
                chunk=_to_chunk(point.payload),
                score=scores[point.id],
                vector_score=scores[point.id] if signal == "dense" else None,
                lexical_score=scores[point.id] if signal == "sparse" else None,
            )
            for point in points
        ]

    def _search_rrf(
        self,
        dense: list[float],
        sparse: qmodels.SparseVector,
        query_filter: qmodels.Filter | None,
        top_k: int,
    ) -> list[SearchHit]:
        """Fuse on the server and fetch both signals in the same call to explain the ranking."""
        limit = _candidate_limit(top_k)
        fused_request = qmodels.QueryRequest(
            prefetch=[
                qmodels.Prefetch(query=dense, using="dense", filter=query_filter, limit=limit),
                qmodels.Prefetch(query=sparse, using="sparse", filter=query_filter, limit=limit),
            ],
            query=qmodels.RrfQuery(rrf=qmodels.Rrf(k=self._fusion.rrf_k)),
            limit=top_k,
            with_payload=True,
        )
        fused, by_dense, by_sparse = self._query(
            [
                fused_request,
                _signal_request("dense", dense, query_filter, limit),
                _signal_request("sparse", sparse, query_filter, limit),
            ]
        )
        vector_scores, lexical_scores = _cosine_scores(by_dense), _relative_scores(by_sparse)
        # Qdrant ranks from 0, so 2/k is the score of a chunk that tops both lists.
        best_possible = 2 / self._fusion.rrf_k
        return [
            SearchHit(
                chunk=_to_chunk(point.payload),
                score=round(min(1.0, point.score / best_possible), 6),
                vector_score=vector_scores.get(point.id),
                lexical_score=lexical_scores.get(point.id),
            )
            for point in fused
        ]

    def _search_weighted(
        self,
        dense: list[float],
        sparse: qmodels.SparseVector,
        query_filter: qmodels.Filter | None,
        top_k: int,
    ) -> list[SearchHit]:
        limit = _candidate_limit(top_k)
        by_dense, by_sparse = self._query(
            [
                _signal_request("dense", dense, query_filter, limit, with_payload=True),
                _signal_request("sparse", sparse, query_filter, limit, with_payload=True),
            ]
        )
        vector_scores, lexical_scores = _cosine_scores(by_dense), _relative_scores(by_sparse)
        vector_weight, lexical_weight = self._fusion.vector_weight, self._fusion.lexical_weight
        total_weight = (vector_weight + lexical_weight) or 1.0
        hits = [
            SearchHit(
                chunk=_to_chunk(payload),
                score=round(
                    (
                        vector_weight * vector_scores.get(point_id, 0.0)
                        + lexical_weight * lexical_scores.get(point_id, 0.0)
                    )
                    / total_weight,
                    6,
                ),
                vector_score=vector_scores.get(point_id),
                lexical_score=lexical_scores.get(point_id),
            )
            for point_id, payload in {p.id: p.payload for p in (*by_dense, *by_sparse)}.items()
        ]
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:top_k]

    def count(self) -> int:
        with _translate_errors():
            return int(self._client.count(self._collection, exact=True).count)

    def healthcheck(self) -> bool:
        try:
            with _translate_errors():
                return bool(self._client.collection_exists(self._collection))
        except DependencyError:
            return False

    def close(self) -> None:
        self._client.close()

    def _query(self, requests: list[qmodels.QueryRequest]) -> list[list[Any]]:
        with _translate_errors():
            responses = self._client.query_batch_points(self._collection, requests=requests)
        return [response.points for response in responses]

    def _to_point(self, item: IndexedChunk) -> qmodels.PointStruct:
        vectors: dict[str, Any] = {"dense": item.dense_vector}
        if item.sparse_vector.indices:
            vectors["sparse"] = qmodels.SparseVector(
                indices=item.sparse_vector.indices, values=item.sparse_vector.values
            )
        return qmodels.PointStruct(
            id=str(uuid.uuid5(_POINT_ID_NAMESPACE, item.chunk.id)),
            vector=vectors,
            payload={
                "doc_id": item.chunk.id,
                "parent_id": item.chunk.parent_id,
                "text": item.chunk.text,
                "metadata": item.chunk.metadata,
                "embedding_model": self._embedding_model,
            },
        )


class _SerializedClient:
    """Run one call at a time, because the embedded Qdrant client is not thread-safe."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._lock = RLock()

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._client, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return method(*args, **kwargs)

        return call


@contextmanager
def _translate_errors() -> Iterator[None]:
    """Turn connectivity and server failures into DependencyError; let 4xx surface as bugs."""
    try:
        yield
    except UnexpectedResponse as exc:
        if exc.status_code is not None and exc.status_code < 500:
            raise
        raise DependencyError("vector_store", f"HTTP {exc.status_code}") from exc
    except (ResponseHandlingException, httpx.HTTPError) as exc:
        raise DependencyError("vector_store", type(exc).__name__) from exc


def _signal_request(
    signal: str,
    query: Any,
    query_filter: qmodels.Filter | None,
    limit: int,
    *,
    with_payload: bool = False,
) -> qmodels.QueryRequest:
    return qmodels.QueryRequest(
        query=query, using=signal, filter=query_filter, limit=limit, with_payload=with_payload
    )


def _candidate_limit(top_k: int) -> int:
    """How many results each signal contributes to the fusion."""
    return max(top_k * 3, 30)


def _cosine_scores(points: Sequence[Any]) -> dict[Any, float]:
    return {point.id: round(max(0.0, point.score), 6) for point in points}


def _relative_scores(points: Sequence[Any]) -> dict[Any, float]:
    """BM25 has no upper bound, so scale it by the best match of this query."""
    best = max((point.score for point in points), default=0.0) or 1.0
    return {point.id: round(max(0.0, point.score) / best, 6) for point in points}


def _to_chunk(payload: dict[str, Any] | None) -> Chunk:
    data = payload or {}
    return Chunk(
        id=str(data["doc_id"]),
        parent_id=str(data["parent_id"]),
        text=str(data["text"]),
        metadata=dict(data.get("metadata") or {}),
    )


def _metadata_path(key: str) -> str:
    """Quote keys holding dots or accents, which Qdrant would otherwise parse as a nested path."""
    return f"metadata.{key}" if _PLAIN_KEY_RE.match(key) else f'metadata."{key}"'


def _metadata_filter(filters: dict[str, str] | None) -> qmodels.Filter | None:
    if not filters:
        return None
    return qmodels.Filter(
        must=[
            qmodels.FieldCondition(key=_metadata_path(k), match=qmodels.MatchValue(value=v))
            for k, v in filters.items()
        ]
    )


def _match_any(key: str, values: Sequence[str]) -> qmodels.FieldCondition:
    return qmodels.FieldCondition(key=key, match=qmodels.MatchAny(any=list(values)))


def _owned_by(document_id: str) -> qmodels.Filter:
    """Match a chunk by its own id or every chunk of a parent document."""
    return qmodels.Filter(
        should=[_match_any("doc_id", [document_id]), _match_any("parent_id", [document_id])]
    )


def build_vector_store(
    settings: Settings, *, vector_size: int, embedding_model: str
) -> QdrantVectorStore:
    embedded = settings.vector_store_backend == "memory"
    if embedded:
        client = QdrantClient(location=":memory:")
    else:
        api_key = settings.qdrant_api_key
        client = QdrantClient(
            url=settings.qdrant_url or f"http://{settings.qdrant_host}:{settings.qdrant_port}",
            api_key=api_key.get_secret_value() if api_key is not None else None,
            timeout=10,
        )
    return QdrantVectorStore(
        client,
        collection=settings.qdrant_collection,
        vector_size=vector_size,
        embedding_model=embedding_model,
        fusion=FusionConfig(
            strategy=settings.fusion_strategy,
            rrf_k=settings.rrf_k,
            vector_weight=settings.hybrid_vector_weight,
            lexical_weight=settings.hybrid_lexical_weight,
        ),
        metadata_indexes=settings.qdrant_metadata_indexes,
        embedded=embedded,
    )
