import uuid
from dataclasses import dataclass
from threading import RLock
from typing import Any, Protocol

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import Settings
from app.embeddings import cosine_similarity
from app.schemas import Document

_POINT_ID_NAMESPACE = uuid.UUID("7f3b5c4d-4d2e-4f8f-92b7-8d6a3e1c4b22")


@dataclass
class IndexedDocument:
    document: Document
    vector: list[float]


class VectorStore(Protocol):
    def upsert(self, documents: list[IndexedDocument]) -> None: ...

    def get(self, document_id: str) -> IndexedDocument | None: ...

    def delete(self, document_id: str) -> bool: ...

    def list_all(self) -> list[IndexedDocument]: ...

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, str] | None = None,
    ) -> list[tuple[Document, float]]: ...

    def count(self) -> int: ...

    def healthcheck(self) -> bool: ...


def matches_filters(metadata: dict[str, str], filters: dict[str, str] | None) -> bool:
    if not filters:
        return True
    return all(metadata.get(key) == value for key, value in filters.items())


def document_id_to_point_id(document_id: str) -> str:
    """Map arbitrary document string IDs to deterministic UUIDv5 IDs required by Qdrant."""
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, document_id))


class InMemoryVectorStore:
    """Thread-safe in-memory vector store for fast local runs and unit tests."""

    def __init__(self) -> None:
        self._items: dict[str, IndexedDocument] = {}
        self._lock = RLock()

    def upsert(self, documents: list[IndexedDocument]) -> None:
        with self._lock:
            for item in documents:
                self._items[item.document.id] = item

    def get(self, document_id: str) -> IndexedDocument | None:
        with self._lock:
            return self._items.get(document_id)

    def delete(self, document_id: str) -> bool:
        with self._lock:
            return self._items.pop(document_id, None) is not None

    def list_all(self) -> list[IndexedDocument]:
        with self._lock:
            return list(self._items.values())

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, str] | None = None,
    ) -> list[tuple[Document, float]]:
        with self._lock:
            scored: list[tuple[Document, float]] = []
            for item in self._items.values():
                if not matches_filters(item.document.metadata, filters):
                    continue
                score = cosine_similarity(query_vector, item.vector)
                scored.append((item.document, score))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def count(self) -> int:
        with self._lock:
            return len(self._items)

    def healthcheck(self) -> bool:
        return True


class QdrantVectorStore:
    """Production Qdrant vector store with automatic collection bootstrap and metadata filters."""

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
            else QdrantClient(host=host, port=port, api_key=api_key, timeout=5)
        )
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=qmodels.VectorParams(
                    size=self._vector_size,
                    distance=qmodels.Distance.COSINE,
                ),
            )

    def upsert(self, documents: list[IndexedDocument]) -> None:
        if not documents:
            return
        points = [
            qmodels.PointStruct(
                id=document_id_to_point_id(item.document.id),
                vector=item.vector,
                payload={
                    "doc_id": item.document.id,
                    "text": item.document.text,
                    "metadata": item.document.metadata,
                },
            )
            for item in documents
        ]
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
        record = records[0]
        return self._record_to_indexed(record)

    def delete(self, document_id: str) -> bool:
        existing = self.get(document_id)
        if existing is None:
            return False
        self._client.delete(
            collection_name=self._collection,
            points_selector=qmodels.PointIdsList(points=[document_id_to_point_id(document_id)]),
            wait=True,
        )
        return True

    def list_all(self) -> list[IndexedDocument]:
        items: list[IndexedDocument] = []
        offset: Any = None
        while True:
            records, next_offset = self._client.scroll(
                collection_name=self._collection,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for record in records:
                indexed = self._record_to_indexed(record)
                if indexed is not None:
                    items.append(indexed)
            if next_offset is None:
                break
            offset = next_offset
        return items

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, str] | None = None,
    ) -> list[tuple[Document, float]]:
        query_filter = _build_qdrant_filter(filters)
        response = self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        results: list[tuple[Document, float]] = []
        for point in response.points:
            payload = point.payload or {}
            document = Document(
                id=str(payload["doc_id"]),
                text=str(payload["text"]),
                metadata=dict(payload.get("metadata") or {}),
            )
            results.append((document, float(point.score)))
        return results

    def count(self) -> int:
        result = self._client.count(collection_name=self._collection, exact=True)
        return int(result.count)

    def healthcheck(self) -> bool:
        try:
            self._client.get_collections()
            return True
        except Exception:
            return False

    @staticmethod
    def _record_to_indexed(record: Any) -> IndexedDocument | None:
        payload = record.payload or {}
        if "doc_id" not in payload or "text" not in payload:
            return None
        vector = record.vector if isinstance(record.vector, list) else []
        document = Document(
            id=str(payload["doc_id"]),
            text=str(payload["text"]),
            metadata=dict(payload.get("metadata") or {}),
        )
        return IndexedDocument(document=document, vector=[float(v) for v in vector])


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


def build_vector_store(settings: Settings) -> VectorStore:
    if settings.vector_store_backend == "qdrant":
        return QdrantVectorStore(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            collection_name=settings.qdrant_collection,
            vector_size=settings.vector_size,
            api_key=settings.qdrant_api_key,
        )
    return InMemoryVectorStore()
