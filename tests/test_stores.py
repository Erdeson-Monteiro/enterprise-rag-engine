from types import SimpleNamespace
from typing import Any

from app.embeddings import cosine_similarity
from app.schemas import Document
from app.stores import (
    IndexedDocument,
    InMemoryVectorStore,
    QdrantVectorStore,
    document_id_to_point_id,
)


class FakeQdrantClient:
    """In-memory QdrantClient fake verifying collection bootstrap, filters, and CRUD."""

    def __init__(self) -> None:
        self.collections: set[str] = set()
        self.points: dict[str, dict[str, Any]] = {}

    def collection_exists(self, collection_name: str) -> bool:
        return collection_name in self.collections

    def create_collection(self, collection_name: str, vectors_config: Any) -> None:
        self.collections.add(collection_name)

    def upsert(self, collection_name: str, points: list[Any], wait: bool = True) -> None:
        for point in points:
            self.points[str(point.id)] = {
                "id": str(point.id),
                "vector": list(point.vector),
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

    def delete(self, collection_name: str, points_selector: Any, wait: bool = True) -> None:
        for point_id in points_selector.points:
            self.points.pop(str(point_id), None)

    def scroll(
        self,
        collection_name: str,
        limit: int = 256,
        offset: Any = None,
        with_payload: bool = True,
        with_vectors: bool = True,
    ) -> tuple[list[Any], None]:
        return [SimpleNamespace(**item) for item in self.points.values()], None

    def query_points(
        self,
        collection_name: str,
        query: list[float],
        query_filter: Any = None,
        limit: int = 5,
        with_payload: bool = True,
    ) -> Any:
        scored = []
        for item in self.points.values():
            if query_filter is not None:
                metadata = item["payload"].get("metadata", {})
                matched = True
                for cond in query_filter.must:
                    key = cond.key.removeprefix("metadata.")
                    if metadata.get(key) != cond.match.value:
                        matched = False
                        break
                if not matched:
                    continue
            score = cosine_similarity(query, item["vector"])
            scored.append(SimpleNamespace(id=item["id"], score=score, payload=item["payload"]))
        scored.sort(key=lambda point: point.score, reverse=True)
        return SimpleNamespace(points=scored[:limit])

    def count(self, collection_name: str, exact: bool = True) -> Any:
        return SimpleNamespace(count=len(self.points))

    def get_collections(self) -> Any:
        return SimpleNamespace(collections=list(self.collections))


def test_in_memory_vector_store_crud_and_filtering() -> None:
    store = InMemoryVectorStore()
    doc1 = IndexedDocument(
        document=Document(id="a", text="first", metadata={"env": "prod"}),
        vector=[1.0, 0.0],
    )
    doc2 = IndexedDocument(
        document=Document(id="b", text="second", metadata={"env": "dev"}),
        vector=[0.0, 1.0],
    )
    store.upsert([doc1, doc2])
    assert store.count() == 2
    assert store.get("a") is not None

    hits = store.search([1.0, 0.0], top_k=5, filters={"env": "prod"})
    assert len(hits) == 1
    assert hits[0][0].id == "a"

    assert store.delete("a") is True
    assert store.delete("a") is False
    assert store.count() == 1


def test_qdrant_vector_store_bootstrap_uuid_mapping_and_filters() -> None:
    fake_client = FakeQdrantClient()
    store = QdrantVectorStore(
        collection_name="test_docs",
        vector_size=2,
        client=fake_client,
    )
    assert "test_docs" in fake_client.collections
    assert store.healthcheck() is True

    store.upsert(
        [
            IndexedDocument(
                document=Document(id="policy-mfa", text="MFA obrigatório", metadata={"dept": "it"}),
                vector=[1.0, 0.0],
            ),
            IndexedDocument(
                document=Document(id="hr-ferias", text="Férias anuais", metadata={"dept": "hr"}),
                vector=[0.0, 1.0],
            ),
        ]
    )

    assert store.count() == 2
    assert document_id_to_point_id("policy-mfa") in fake_client.points
    fetched = store.get("policy-mfa")
    assert fetched is not None
    assert fetched.document.id == "policy-mfa"

    hits = store.search([1.0, 0.0], top_k=5, filters={"dept": "it"})
    assert len(hits) == 1
    assert hits[0][0].id == "policy-mfa"

    assert len(store.list_all()) == 2
    assert store.delete("policy-mfa") is True
    assert store.delete("policy-mfa") is False
    assert store.count() == 1
