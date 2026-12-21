from types import SimpleNamespace
from typing import Any

from app.embeddings import SparseVectorData, cosine_similarity
from app.schemas import Document
from app.stores import (
    IndexedDocument,
    InMemoryVectorStore,
    QdrantVectorStore,
    document_id_to_point_id,
)


class FakeQdrantClient:
    """Fake QdrantClient verifying named dense+sparse vectors, RRF prefetch, batch, and filters."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.points: dict[str, dict[str, Any]] = {}
        self.payload_indexes: list[str] = []
        self.used_prefetch_rrf = False

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(
        self,
        collection_name: str,
        vectors_config: Any,
        sparse_vectors_config: Any = None,
    ) -> None:
        self.collections[collection_name] = {
            "vectors": vectors_config,
            "sparse": sparse_vectors_config,
        }

    def create_payload_index(
        self, collection_name: str, field_name: str, field_schema: Any, wait: bool = True
    ) -> None:
        self.payload_indexes.append(field_name)

    def upsert(self, collection_name: str, points: list[Any], wait: bool = True) -> None:
        for point in points:
            self.points[str(point.id)] = {
                "id": str(point.id),
                "vector": point.vector,
                "payload": dict(point.payload),
            }

    def retrieve(
        self,
        collection_name: str,
        ids: list[str],
        with_payload: bool = True,
        with_vectors: bool = True,
    ) -> list[Any]:
        records = []
        for point_id in ids:
            item = self.points.get(str(point_id))
            if item is not None:
                records.append(SimpleNamespace(**item))
        return records

    def _matches_filter(self, payload: dict[str, Any], flt: Any) -> bool:
        if flt is None:
            return True
        if getattr(flt, "must", None):
            for cond in flt.must:
                if not self._matches_condition(payload, cond):
                    return False
        should = getattr(flt, "should", None)
        return not should or any(self._matches_condition(payload, cond) for cond in should)

    @staticmethod
    def _matches_condition(payload: dict[str, Any], cond: Any) -> bool:
        if cond.key.startswith("metadata."):
            key = cond.key.removeprefix("metadata.")
            return bool(payload.get("metadata", {}).get(key) == cond.match.value)
        return bool(payload.get(cond.key) == cond.match.value)

    def count(self, collection_name: str, count_filter: Any = None, exact: bool = True) -> Any:
        total = sum(
            1
            for item in self.points.values()
            if self._matches_filter(item["payload"], count_filter)
        )
        return SimpleNamespace(count=total)

    def delete(self, collection_name: str, points_selector: Any, wait: bool = True) -> None:
        flt = getattr(points_selector, "filter", None)
        if flt is not None:
            to_del = [
                pid
                for pid, item in self.points.items()
                if self._matches_filter(item["payload"], flt)
            ]
            for pid in to_del:
                self.points.pop(pid, None)
            return
        for pid in points_selector.points:
            self.points.pop(str(pid), None)

    def query_points(
        self,
        collection_name: str,
        query: Any = None,
        using: str | None = None,
        prefetch: list[Any] | None = None,
        query_filter: Any = None,
        limit: int = 5,
        with_payload: bool = True,
    ) -> Any:
        if prefetch is not None:
            self.used_prefetch_rrf = True
            # Score using dense prefetch + sparse prefetch RRF
            dense_pf = prefetch[0]
            return self._score_dense(dense_pf.query, dense_pf.filter, limit)
        if using == "sparse":
            return self._score_sparse(query, query_filter, limit)
        return self._score_dense(query, query_filter, limit)

    def query_batch_points(self, collection_name: str, requests: list[Any]) -> list[Any]:
        return [
            self.query_points(
                collection_name=collection_name,
                query=req.query,
                using=req.using,
                query_filter=req.filter,
                limit=req.limit,
                with_payload=True,
            )
            for req in requests
        ]

    def _score_dense(self, query_vec: list[float], flt: Any, limit: int) -> Any:
        scored = []
        for item in self.points.values():
            if not self._matches_filter(item["payload"], flt):
                continue
            score = cosine_similarity(query_vec, item["vector"]["dense"])
            scored.append(SimpleNamespace(id=item["id"], score=score, payload=item["payload"]))
        scored.sort(key=lambda p: p.score, reverse=True)
        return SimpleNamespace(points=scored[:limit])

    def _score_sparse(self, sparse_q: Any, flt: Any, limit: int) -> Any:
        q_map = dict(zip(sparse_q.indices, sparse_q.values, strict=True))
        scored = []
        for item in self.points.values():
            if not self._matches_filter(item["payload"], flt):
                continue
            doc_sparse = item["vector"].get("sparse")
            if doc_sparse is None:
                continue
            d_map = dict(zip(doc_sparse.indices, doc_sparse.values, strict=True))
            score = sum(val * d_map.get(idx, 0.0) for idx, val in q_map.items())
            if score > 0:
                scored.append(SimpleNamespace(id=item["id"], score=score, payload=item["payload"]))
        scored.sort(key=lambda p: p.score, reverse=True)
        return SimpleNamespace(points=scored[:limit])

    def get_collections(self) -> Any:
        return SimpleNamespace(collections=list(self.collections))

    def close(self) -> None:
        return None


def test_in_memory_vector_store_crud_filters_and_parent_deletion() -> None:
    store = InMemoryVectorStore()
    store.upsert(
        [
            IndexedDocument(
                document=Document(
                    id="doc:chunk-0", text="alpha security", metadata={"env": "prod"}
                ),
                parent_id="doc",
                dense_vector=[1.0, 0.0],
                sparse_vector=SparseVectorData(indices=[1], values=[1.0]),
            ),
            IndexedDocument(
                document=Document(id="doc:chunk-1", text="beta security", metadata={"env": "prod"}),
                parent_id="doc",
                dense_vector=[0.8, 0.2],
                sparse_vector=SparseVectorData(indices=[2], values=[1.0]),
            ),
            IndexedDocument(
                document=Document(id="other", text="other doc", metadata={"env": "dev"}),
                parent_id="other",
                dense_vector=[0.0, 1.0],
                sparse_vector=SparseVectorData(indices=[3], values=[1.0]),
            ),
        ]
    )
    assert store.count() == 3
    hits = store.search(
        query_text="alpha security",
        dense_vector=[1.0, 0.0],
        sparse_vector=SparseVectorData(indices=[1], values=[1.0]),
        top_k=5,
        filters={"env": "prod"},
    )
    assert [h.document.id for h in hits] == ["doc:chunk-0", "doc:chunk-1"]

    # Deleting parent ID removes all chunks belonging to "doc"
    assert store.delete("doc") == 2
    assert store.count() == 1


def test_qdrant_vector_store_native_hybrid_rrf_weighted_and_parent_delete() -> None:
    fake = FakeQdrantClient()
    store = QdrantVectorStore(collection_name="docs", vector_size=2, client=fake)

    assert "dense" in fake.collections["docs"]["vectors"]
    assert "sparse" in fake.collections["docs"]["sparse"]
    assert "parent_id" in fake.payload_indexes
    assert store.healthcheck() is True

    store.upsert(
        [
            IndexedDocument(
                document=Document(id="handbook:chunk-0", text="MFA VPN", metadata={"dept": "it"}),
                parent_id="handbook",
                dense_vector=[1.0, 0.0],
                sparse_vector=SparseVectorData(indices=[10], values=[2.0]),
            ),
            IndexedDocument(
                document=Document(id="handbook:chunk-1", text="SSO Okta", metadata={"dept": "it"}),
                parent_id="handbook",
                dense_vector=[0.9, 0.1],
                sparse_vector=SparseVectorData(indices=[20], values=[1.5]),
            ),
            IndexedDocument(
                document=Document(id="hr-1", text="Férias CLT", metadata={"dept": "hr"}),
                parent_id="hr-1",
                dense_vector=[0.0, 1.0],
                sparse_vector=SparseVectorData(indices=[30], values=[1.0]),
            ),
        ]
    )
    assert store.count() == 3
    assert document_id_to_point_id("handbook:chunk-0") in fake.points

    # Native Qdrant Prefetch + RRF
    rrf_hits = store.search(
        query_text="MFA",
        dense_vector=[1.0, 0.0],
        sparse_vector=SparseVectorData(indices=[10], values=[1.0]),
        top_k=5,
        filters={"dept": "it"},
        mode="hybrid",
        fusion_strategy="rrf",
    )
    assert fake.used_prefetch_rrf is True
    assert len(rrf_hits) == 2
    assert rrf_hits[0].document.id == "handbook:chunk-0"

    # Weighted batched mode & sparse-only mode
    weighted_hits = store.search(
        query_text="MFA",
        dense_vector=[1.0, 0.0],
        sparse_vector=SparseVectorData(indices=[10], values=[1.0]),
        top_k=5,
        mode="hybrid",
        fusion_strategy="weighted",
    )
    assert weighted_hits[0].document.id == "handbook:chunk-0"

    sparse_hits = store.search(
        query_text="MFA",
        dense_vector=[1.0, 0.0],
        sparse_vector=SparseVectorData(indices=[10], values=[1.0]),
        top_k=5,
        mode="sparse",
    )
    assert [h.document.id for h in sparse_hits] == ["handbook:chunk-0"]

    # Deleting by parent_id deletes both chunks in one filter operation
    assert store.delete("handbook") == 2
    assert store.count() == 1
    assert store.delete("handbook") == 0
