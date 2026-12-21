from typing import Literal

from app.embeddings import (
    Embedder,
    LexicalHashBaseline,
    LexicalSparseBaseline,
    SparseEmbedder,
)
from app.reranker import Reranker
from app.schemas import Document, ScoreBreakdown, SearchResult
from app.stores import IndexedDocument, InMemoryVectorStore, VectorStore
from app.text import chunk_text


class HybridSearchEngine:
    """Lock-free hybrid retrieval engine delegating dense + sparse storage to VectorStore.

    - Zero locks around network or model inference calls (embed, store, reranker).
    - Atomic chunk lifecycle: reindexing a parent document cleans up previous chunks before
      inserting new ones, and deleting by parent ID removes all derived chunks cleanly.
    """

    def __init__(
        self,
        vector_size: int = 384,
        embedder: Embedder | None = None,
        sparse_embedder: SparseEmbedder | None = None,
        store: VectorStore | None = None,
        reranker: Reranker | None = None,
        fusion_strategy: Literal["rrf", "weighted"] = "rrf",
        vector_weight: float = 0.65,
        lexical_weight: float = 0.35,
        rrf_k: int = 60,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> None:
        self.embedder: Embedder = embedder or LexicalHashBaseline(vector_size)
        self.sparse_embedder: SparseEmbedder = sparse_embedder or LexicalSparseBaseline()
        self.store: VectorStore = store or InMemoryVectorStore()
        self.reranker: Reranker | None = reranker
        self.fusion_strategy = fusion_strategy
        self.vector_weight = vector_weight
        self.lexical_weight = lexical_weight
        self.rrf_k = rrf_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def upsert(self, documents: list[Document], chunk: bool = False) -> int:
        """Index or replace documents (and their chunks) atomically without orphan chunks."""
        expanded = self._expand_documents(documents, chunk=chunk)
        if not expanded:
            return 0

        texts = [doc.text for doc, _ in expanded]
        dense_vectors = self.embedder.embed_batch(texts)
        sparse_vectors = self.sparse_embedder.embed_batch(texts)

        indexed = [
            IndexedDocument(
                document=doc,
                parent_id=parent_id,
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
            )
            for (doc, parent_id), dense_vec, sparse_vec in zip(
                expanded, dense_vectors, sparse_vectors, strict=True
            )
        ]

        # Remove stale previous versions / orphan chunks for each incoming parent document ID
        seen_parents: set[str] = set()
        for doc in documents:
            if doc.id not in seen_parents:
                self.store.delete_by_parent(doc.id)
                seen_parents.add(doc.id)

        self.store.upsert(indexed)
        return len(indexed)

    def get(self, document_id: str) -> Document | None:
        item = self.store.get(document_id)
        return item.document if item is not None else None

    def delete(self, document_id: str) -> int:
        """Delete a document or all chunks belonging to a parent document ID."""
        return self.store.delete(document_id)

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        mode: Literal["hybrid", "dense", "sparse"] = "hybrid",
        filters: dict[str, str] | None = None,
        min_score: float = 0.0,
        use_reranker: bool = True,
    ) -> list[SearchResult]:
        dense_vec = self.embedder.embed_query(query)
        sparse_vec = self.sparse_embedder.embed_query(query)
        candidate_pool = (
            max(top_k * 3, 15) if (use_reranker and self.reranker is not None) else top_k
        )

        hits = self.store.search(
            query_text=query,
            dense_vector=dense_vec,
            sparse_vector=sparse_vec,
            top_k=candidate_pool,
            filters=filters,
            mode=mode,
            fusion_strategy=self.fusion_strategy,
            vector_weight=self.vector_weight,
            lexical_weight=self.lexical_weight,
            rrf_k=self.rrf_k,
        )
        if not hits:
            return []

        candidates = [
            SearchResult(
                id=hit.document.id,
                text=hit.document.text,
                score=hit.score,
                metadata=hit.document.metadata,
                scores=ScoreBreakdown(
                    vector=hit.vector_score,
                    lexical=hit.lexical_score,
                    fused=hit.score,
                ),
            )
            for hit in hits
        ]

        if use_reranker and self.reranker is not None:
            ranked = self.reranker.rerank(query, candidates, top_k=top_k)
        else:
            ranked = candidates[:top_k]

        if min_score > 0.0:
            ranked = [result for result in ranked if result.score >= min_score]
        return ranked

    @property
    def document_count(self) -> int:
        return self.store.count()

    def healthcheck(self) -> bool:
        return self.store.healthcheck()

    def close(self) -> None:
        self.store.close()

    def _expand_documents(
        self, documents: list[Document], *, chunk: bool
    ) -> list[tuple[Document, str]]:
        expanded: list[tuple[Document, str]] = []
        for doc in documents:
            if not chunk:
                expanded.append((doc, doc.id))
                continue
            parts = chunk_text(doc.text, self.chunk_size, self.chunk_overlap)
            if len(parts) <= 1:
                expanded.append((doc, doc.id))
                continue
            for idx, part in enumerate(parts):
                metadata = {
                    **doc.metadata,
                    "parent_id": doc.id,
                    "chunk_index": str(idx),
                    "total_chunks": str(len(parts)),
                }
                expanded.append(
                    (Document(id=f"{doc.id}:chunk-{idx}", text=part, metadata=metadata), doc.id)
                )
        return expanded
