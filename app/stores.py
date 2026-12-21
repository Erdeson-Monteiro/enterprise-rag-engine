import math
import uuid
from collections import Counter
from dataclasses import dataclass
from threading import RLock
from typing import Any, Literal, Protocol

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import Settings
from app.embeddings import SparseVectorData, cosine_similarity
from app.schemas import Document
from app.text import tokenize

_POINT_ID_NAMESPACE = uuid.UUID("7f3b5c4d-4d2e-4f8f-92b7-8d6a3e1c4b22")


@dataclass
class IndexedDocument:
    document: Document
    parent_id: str
    dense_vector: list[float]
    sparse_vector: SparseVectorData


@dataclass
class HybridSearchHit:
    document: Document
    score: float
    vector_score: float
    lexical_score: float


class VectorStore(Protocol):
    def upsert(self, documents: list[IndexedDocument]) -> None: ...

    def get(self, document_id: str) -> IndexedDocument | None: ...

    def delete(self, document_id: str) -> int: ...

    def delete_by_parent(self, parent_id: str) -> int: ...

    def search(
        self,
        *,
        query_text: str,
        dense_vector: list[float],
        sparse_vector: SparseVectorData,
        top_k: int,
        filters: dict[str, str] | None = None,
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
        fusion_strategy: Literal["rrf", "weighted"] = "rrf",
        vector_weight: float = 0.65,
        lexical_weight: float = 0.35,
        rrf_k: int = 60,
    ) -> list[HybridSearchHit]: ...

    def count(self) -> int: ...

    def healthcheck(self) -> bool: ...

    def close(self) -> None: ...


def matches_filters(metadata: dict[str, str], filters: dict[str, str] | None) -> bool:
    if not filters:
        return True
    return all(metadata.get(key) == value for key, value in filters.items())


def document_id_to_point_id(document_id: str) -> str:
    """Map arbitrary string document IDs to deterministic UUIDv5 IDs required by Qdrant."""
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, document_id))


class InMemoryVectorStore:
    """In-memory dense + BM25 hybrid store for fast offline unit tests and local evaluation.

    Locks strictly guard local dict mutations and snapshots—never network or model calls.
    """

    def __init__(self) -> None:
        self._items: dict[str, IndexedDocument] = {}
        self._doc_term_freqs: dict[str, Counter[str]] = {}
        self._doc_lengths: dict[str, int] = {}
        self._doc_freq: Counter[str] = Counter()
        self._avgdl: float = 0.0
        self._lock = RLock()

    def upsert(self, documents: list[IndexedDocument]) -> None:
        if not documents:
            return
        with self._lock:
            for item in documents:
                self._items[item.document.id] = item
            self._rebuild_bm25()

    def get(self, document_id: str) -> IndexedDocument | None:
        with self._lock:
            return self._items.get(document_id)

    def delete(self, document_id: str) -> int:
        with self._lock:
            to_remove = [
                key
                for key, item in self._items.items()
                if key == document_id or item.parent_id == document_id
            ]
            for key in to_remove:
                self._items.pop(key, None)
            if to_remove:
                self._rebuild_bm25()
            return len(to_remove)

    def delete_by_parent(self, parent_id: str) -> int:
        with self._lock:
            to_remove = [
                key
                for key, item in self._items.items()
                if item.parent_id == parent_id or key == parent_id
            ]
            for key in to_remove:
                self._items.pop(key, None)
            if to_remove:
                self._rebuild_bm25()
            return len(to_remove)

    def search(
        self,
        *,
        query_text: str,
        dense_vector: list[float],
        sparse_vector: SparseVectorData,
        top_k: int,
        filters: dict[str, str] | None = None,
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
        fusion_strategy: Literal["rrf", "weighted"] = "rrf",
        vector_weight: float = 0.65,
        lexical_weight: float = 0.35,
        rrf_k: int = 60,
    ) -> list[HybridSearchHit]:
        with self._lock:
            if not self._items:
                return []
            snapshot_items = {
                doc_id: item
                for doc_id, item in self._items.items()
                if matches_filters(item.document.metadata, filters)
            }
            total_docs = len(self._items)
            avgdl = self._avgdl
            doc_freq = dict(self._doc_freq)
            term_freqs = {doc_id: self._doc_term_freqs[doc_id] for doc_id in snapshot_items}
            doc_lengths = {doc_id: self._doc_lengths[doc_id] for doc_id in snapshot_items}

        if not snapshot_items:
            return []

        dense_scores: dict[str, float] = {}
        if mode in {"hybrid", "dense"}:
            for doc_id, item in snapshot_items.items():
                dense_scores[doc_id] = max(0.0, cosine_similarity(dense_vector, item.dense_vector))

        lexical_scores: dict[str, float] = {}
        if mode in {"hybrid", "sparse"} and avgdl > 0.0:
            q_tokens = tokenize(query_text)
            if q_tokens:
                k1, b = 1.2, 0.75
                for doc_id in snapshot_items:
                    tf_map = term_freqs[doc_id]
                    dl = doc_lengths[doc_id]
                    score = 0.0
                    for token in q_tokens:
                        tf = tf_map.get(token, 0)
                        if tf == 0:
                            continue
                        df = doc_freq.get(token, 0)
                        # Lucene / Qdrant smooth BM25 IDF (always positive even when N <= 2)
                        idf = math.log((total_docs - df + 0.5) / (df + 0.5) + 1.0)
                        denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                        score += idf * ((tf * (k1 + 1.0)) / denom)
                    if score > 0.0:
                        lexical_scores[doc_id] = score

        docs = {doc_id: item.document for doc_id, item in snapshot_items.items()}
        return _fuse_hits(
            docs=docs,
            dense_scores=dense_scores,
            lexical_scores=lexical_scores,
            mode=mode,
            fusion_strategy=fusion_strategy,
            vector_weight=vector_weight,
            lexical_weight=lexical_weight,
            rrf_k=rrf_k,
            top_k=top_k,
        )

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def healthcheck(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def _rebuild_bm25(self) -> None:
        self._doc_term_freqs = {}
        self._doc_lengths = {}
        self._doc_freq = Counter()
        total_len = 0
        for doc_id, item in self._items.items():
            tokens = tokenize(item.document.text)
            tf = Counter(tokens)
            self._doc_term_freqs[doc_id] = tf
            self._doc_lengths[doc_id] = len(tokens)
            total_len += len(tokens)
            for unique_token in tf:
                self._doc_freq[unique_token] += 1
        self._avgdl = (total_len / len(self._items)) if self._items else 0.0


class QdrantVectorStore:
    """Server-side hybrid Dense + Sparse (BM25 IDF) Qdrant store.

    Zero in-process BM25 and zero full-collection scroll on startup: both HNSW dense
    similarity and sparse BM25 IDF ranking execute natively inside Qdrant, making the API
    safe for horizontal scaling and multi-worker deployments.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection_name: str = "enterprise_documents",
        vector_size: int = 384,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self._collection = collection_name
        self._vector_size = vector_size
        self._client = (
            client
            if client is not None
            else QdrantClient(host=host, port=port, api_key=api_key, timeout=10)
        )
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config={
                    "dense": qmodels.VectorParams(
                        size=self._vector_size,
                        distance=qmodels.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": qmodels.SparseVectorParams(
                        modifier=qmodels.Modifier.IDF,
                    )
                },
            )
            self._ensure_payload_indexes()

    def _ensure_payload_indexes(self) -> None:
        for field in ("doc_id", "parent_id"):
            try:
                self._client.create_payload_index(
                    collection_name=self._collection,
                    field_name=field,
                    field_schema=qmodels.PayloadSchemaType.KEYWORD,
                    wait=True,
                )
            except Exception:
                # Some fake or older Qdrant instances may skip explicit payload index calls.
                continue

    def upsert(self, documents: list[IndexedDocument]) -> None:
        if not documents:
            return
        points: list[qmodels.PointStruct] = []
        for item in documents:
            vectors: dict[str, Any] = {"dense": item.dense_vector}
            if item.sparse_vector.indices:
                vectors["sparse"] = qmodels.SparseVector(
                    indices=item.sparse_vector.indices,
                    values=item.sparse_vector.values,
                )
            points.append(
                qmodels.PointStruct(
                    id=document_id_to_point_id(item.document.id),
                    vector=vectors,
                    payload={
                        "doc_id": item.document.id,
                        "parent_id": item.parent_id,
                        "text": item.document.text,
                        "metadata": item.document.metadata,
                    },
                )
            )
        self._client.upsert(collection_name=self._collection, points=points, wait=True)

    def get(self, document_id: str) -> IndexedDocument | None:
        records = self._client.retrieve(
            collection_name=self._collection,
            ids=[document_id_to_point_id(document_id)],
            with_payload=True,
            with_vectors=True,
        )
        if not records:
            return None
        return self._record_to_indexed(records[0])

    def delete(self, document_id: str) -> int:
        selector_filter = qmodels.Filter(
            should=[
                qmodels.FieldCondition(
                    key="doc_id",
                    match=qmodels.MatchValue(value=document_id),
                ),
                qmodels.FieldCondition(
                    key="parent_id",
                    match=qmodels.MatchValue(value=document_id),
                ),
            ]
        )
        matched = int(
            self._client.count(
                collection_name=self._collection,
                count_filter=selector_filter,
                exact=True,
            ).count
        )
        if matched == 0:
            return 0
        self._client.delete(
            collection_name=self._collection,
            points_selector=qmodels.FilterSelector(filter=selector_filter),
            wait=True,
        )
        return matched

    def delete_by_parent(self, parent_id: str) -> int:
        return self.delete(parent_id)

    def search(
        self,
        *,
        query_text: str,
        dense_vector: list[float],
        sparse_vector: SparseVectorData,
        top_k: int,
        filters: dict[str, str] | None = None,
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
        fusion_strategy: Literal["rrf", "weighted"] = "rrf",
        vector_weight: float = 0.65,
        lexical_weight: float = 0.35,
        rrf_k: int = 60,
    ) -> list[HybridSearchHit]:
        query_filter = _build_qdrant_filter(filters)
        has_sparse = bool(sparse_vector.indices)

        if mode == "sparse":
            if not has_sparse:
                return []
            resp = self._client.query_points(
                collection_name=self._collection,
                query=qmodels.SparseVector(
                    indices=sparse_vector.indices,
                    values=sparse_vector.values,
                ),
                using="sparse",
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
            return self._points_to_single_signal_hits(resp.points, signal="lexical")

        if mode == "dense" or not has_sparse:
            resp = self._client.query_points(
                collection_name=self._collection,
                query=dense_vector,
                using="dense",
                query_filter=query_filter,
                limit=top_k,
                with_payload=True,
            )
            return self._points_to_single_signal_hits(resp.points, signal="vector")

        candidate_limit = max(top_k * 3, 30)

        if fusion_strategy == "rrf":
            # Native Qdrant server-side Dense + Sparse RRF fusion in a single RPC
            resp = self._client.query_points(
                collection_name=self._collection,
                prefetch=[
                    qmodels.Prefetch(
                        query=dense_vector,
                        using="dense",
                        filter=query_filter,
                        limit=candidate_limit,
                    ),
                    qmodels.Prefetch(
                        query=qmodels.SparseVector(
                            indices=sparse_vector.indices,
                            values=sparse_vector.values,
                        ),
                        using="sparse",
                        filter=query_filter,
                        limit=candidate_limit,
                    ),
                ],
                query=qmodels.FusionQuery(fusion=qmodels.Fusion.RRF),
                limit=top_k,
                with_payload=True,
            )
            hits: list[HybridSearchHit] = []
            for point in resp.points:
                doc = self._payload_to_document(point.payload)
                if doc is None:
                    continue
                score = round(max(0.0, float(point.score)), 6)
                hits.append(
                    HybridSearchHit(
                        document=doc,
                        score=score,
                        vector_score=score,
                        lexical_score=score,
                    )
                )
            return hits

        # Weighted fusion via a single batched RPC for exact per-signal score breakdowns
        batch_responses = self._client.query_batch_points(
            collection_name=self._collection,
            requests=[
                qmodels.QueryRequest(
                    query=dense_vector,
                    using="dense",
                    filter=query_filter,
                    limit=candidate_limit,
                    with_payload=True,
                ),
                qmodels.QueryRequest(
                    query=qmodels.SparseVector(
                        indices=sparse_vector.indices,
                        values=sparse_vector.values,
                    ),
                    using="sparse",
                    filter=query_filter,
                    limit=candidate_limit,
                    with_payload=True,
                ),
            ],
        )
        dense_points = batch_responses[0].points
        sparse_points = batch_responses[1].points

        docs: dict[str, Document] = {}
        dense_scores: dict[str, float] = {}
        lexical_scores: dict[str, float] = {}

        for point in dense_points:
            doc = self._payload_to_document(point.payload)
            if doc is not None:
                docs[doc.id] = doc
                dense_scores[doc.id] = max(0.0, float(point.score))

        for point in sparse_points:
            doc = self._payload_to_document(point.payload)
            if doc is not None:
                docs[doc.id] = doc
                lexical_scores[doc.id] = max(0.0, float(point.score))

        return _fuse_hits(
            docs=docs,
            dense_scores=dense_scores,
            lexical_scores=lexical_scores,
            mode="hybrid",
            fusion_strategy="weighted",
            vector_weight=vector_weight,
            lexical_weight=lexical_weight,
            rrf_k=rrf_k,
            top_k=top_k,
        )

    def count(self) -> int:
        result = self._client.count(collection_name=self._collection, exact=True)
        return int(result.count)

    def healthcheck(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception:
            return False

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            return None

    def _points_to_single_signal_hits(
        self, points: list[Any], *, signal: Literal["vector", "lexical"]
    ) -> list[HybridSearchHit]:
        max_raw = max((max(0.0, float(p.score)) for p in points), default=0.0)
        hits: list[HybridSearchHit] = []
        for point in points:
            doc = self._payload_to_document(point.payload)
            if doc is None:
                continue
            raw = max(0.0, float(point.score))
            if signal == "lexical":
                norm = (raw / max_raw) if max_raw > 0 else 0.0
                hits.append(
                    HybridSearchHit(
                        document=doc,
                        score=round(norm, 6),
                        vector_score=0.0,
                        lexical_score=round(norm, 6),
                    )
                )
            else:
                hits.append(
                    HybridSearchHit(
                        document=doc,
                        score=round(raw, 6),
                        vector_score=round(raw, 6),
                        lexical_score=0.0,
                    )
                )
        return hits

    @staticmethod
    def _payload_to_document(payload: dict[str, Any] | None) -> Document | None:
        if not payload or "doc_id" not in payload or "text" not in payload:
            return None
        return Document(
            id=str(payload["doc_id"]),
            text=str(payload["text"]),
            metadata=dict(payload.get("metadata") or {}),
        )

    @classmethod
    def _record_to_indexed(cls, record: Any) -> IndexedDocument | None:
        payload = record.payload or {}
        doc = cls._payload_to_document(payload)
        if doc is None:
            return None
        dense_vec: list[float] = []
        sparse_vec = SparseVectorData(indices=[], values=[])
        if isinstance(record.vector, dict):
            raw_dense = record.vector.get("dense")
            if isinstance(raw_dense, list):
                dense_vec = [float(v) for v in raw_dense]
            raw_sparse = record.vector.get("sparse")
            if raw_sparse is not None and hasattr(raw_sparse, "indices"):
                sparse_vec = SparseVectorData(
                    indices=[int(i) for i in raw_sparse.indices],
                    values=[float(v) for v in raw_sparse.values],
                )
        elif isinstance(record.vector, list):
            dense_vec = [float(v) for v in record.vector]

        parent_id = str(payload.get("parent_id") or doc.id)
        return IndexedDocument(
            document=doc,
            parent_id=parent_id,
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
        )


def _fuse_hits(
    *,
    docs: dict[str, Document],
    dense_scores: dict[str, float],
    lexical_scores: dict[str, float],
    mode: Literal["hybrid", "dense", "sparse"],
    fusion_strategy: Literal["rrf", "weighted"],
    vector_weight: float,
    lexical_weight: float,
    rrf_k: int,
    top_k: int,
) -> list[HybridSearchHit]:
    if not docs:
        return []

    max_lex = max(lexical_scores.values(), default=0.0)

    if mode == "dense":
        hits = [
            HybridSearchHit(
                document=doc,
                score=round(dense_scores.get(doc_id, 0.0), 6),
                vector_score=round(dense_scores.get(doc_id, 0.0), 6),
                lexical_score=0.0,
            )
            for doc_id, doc in docs.items()
        ]
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]

    if mode == "sparse":
        hits = []
        for doc_id, raw_lex in lexical_scores.items():
            norm_lex = (raw_lex / max_lex) if max_lex > 0 else 0.0
            hits.append(
                HybridSearchHit(
                    document=docs[doc_id],
                    score=round(norm_lex, 6),
                    vector_score=0.0,
                    lexical_score=round(norm_lex, 6),
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]

    if fusion_strategy == "rrf":
        dense_rank = {
            doc_id: rank
            for rank, (doc_id, _) in enumerate(
                sorted(dense_scores.items(), key=lambda pair: pair[1], reverse=True),
                start=1,
            )
        }
        lex_rank = {
            doc_id: rank
            for rank, (doc_id, score) in enumerate(
                sorted(lexical_scores.items(), key=lambda pair: pair[1], reverse=True),
                start=1,
            )
            if score > 0.0
        }
        max_possible = (1.0 / (rrf_k + 1)) * 2.0
        hits = []
        for doc_id, doc in docs.items():
            rrf_raw = 0.0
            if doc_id in dense_rank:
                rrf_raw += 1.0 / (rrf_k + dense_rank[doc_id])
            if doc_id in lex_rank:
                rrf_raw += 1.0 / (rrf_k + lex_rank[doc_id])
            fused = rrf_raw / max_possible if max_possible > 0 else 0.0
            norm_lex = (lexical_scores.get(doc_id, 0.0) / max_lex) if max_lex > 0 else 0.0
            hits.append(
                HybridSearchHit(
                    document=doc,
                    score=round(fused, 6),
                    vector_score=round(dense_scores.get(doc_id, 0.0), 6),
                    lexical_score=round(norm_lex, 6),
                )
            )
        hits.sort(key=lambda item: item.score, reverse=True)
        return hits[:top_k]

    total_w = vector_weight + lexical_weight
    w_vec = vector_weight / total_w if total_w > 0 else 0.5
    w_lex = lexical_weight / total_w if total_w > 0 else 0.5

    hits = []
    for doc_id, doc in docs.items():
        vec = dense_scores.get(doc_id, 0.0)
        norm_lex = (lexical_scores.get(doc_id, 0.0) / max_lex) if max_lex > 0 else 0.0
        fused = w_vec * vec + w_lex * norm_lex
        hits.append(
            HybridSearchHit(
                document=doc,
                score=round(fused, 6),
                vector_score=round(vec, 6),
                lexical_score=round(norm_lex, 6),
            )
        )
    hits.sort(key=lambda item: item.score, reverse=True)
    return hits[:top_k]


def _build_qdrant_filter(filters: dict[str, str] | None) -> qmodels.Filter | None:
    if not filters:
        return None
    conditions: list[qmodels.Condition] = [
        qmodels.FieldCondition(
            key=f"metadata.{key}",
            match=qmodels.MatchValue(value=value),
        )
        for key, value in filters.items()
    ]
    return qmodels.Filter(must=conditions)


def build_vector_store(settings: Settings, vector_size: int | None = None) -> VectorStore:
    if settings.vector_store_backend == "qdrant":
        return QdrantVectorStore(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name=settings.qdrant_collection,
            vector_size=vector_size or settings.vector_size,
            api_key=settings.qdrant_api_key,
        )
    return InMemoryVectorStore()
