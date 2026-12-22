from app.embeddings import Embedder, SparseEmbedder
from app.observability import Metrics
from app.reranker import Reranker
from app.schemas import Document, ScoreBreakdown, SearchResult
from app.stores import Chunk, IndexedChunk, SearchMode, VectorStore
from app.text import chunk_text


class HybridSearchEngine:
    """Turn documents into indexed chunks and queries into ranked chunks."""

    def __init__(
        self,
        *,
        store: VectorStore,
        embedder: Embedder,
        sparse_embedder: SparseEmbedder,
        reranker: Reranker | None = None,
        rerank_candidates: int = 20,
        chunk_size: int = 400,
        chunk_overlap: int = 60,
        metrics: Metrics | None = None,
    ) -> None:
        self.embedder = embedder
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates
        self._store = store
        self._sparse_embedder = sparse_embedder
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._metrics = metrics or Metrics()

    def upsert(self, documents: list[Document], *, chunk: bool = True) -> int:
        """Index documents, replacing any previous version. Returns the number of chunks."""
        chunks = [part for document in documents for part in self._split(document, chunk=chunk)]
        texts = [part.text for part in chunks]
        with self._metrics.stage("embed_documents"):
            dense_vectors = self.embedder.embed_batch(texts)
            sparse_vectors = self._sparse_embedder.embed_batch(texts)
        self._store.replace(
            [document.id for document in documents],
            [
                IndexedChunk(part, dense, sparse)
                for part, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True)
            ],
        )
        return len(chunks)

    def get(self, document_id: str) -> list[Chunk]:
        return self._store.get(document_id)

    def delete(self, document_id: str) -> int:
        """Delete one chunk, or every chunk when given a document id."""
        return self._store.delete(document_id)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
        filters: dict[str, str] | None = None,
        use_reranker: bool = True,
        dense_vector: list[float] | None = None,
    ) -> list[SearchResult]:
        """Return the `top_k` best chunks. Pass `dense_vector` to reuse a query embedding."""
        reranker = self.reranker if use_reranker else None
        if mode != "sparse" and dense_vector is None:
            dense_vector = self.embedder.embed_query(query)
        with self._metrics.stage("retrieve"):
            hits = self._store.search(
                dense_vector=dense_vector if mode != "sparse" else None,
                sparse_vector=self._sparse_embedder.embed_query(query) if mode != "dense" else None,
                top_k=max(top_k, self.rerank_candidates) if reranker is not None else top_k,
                filters=filters,
            )
        results = [
            SearchResult(
                id=hit.chunk.id,
                text=hit.chunk.text,
                score=hit.score,
                metadata=hit.chunk.metadata,
                scores=ScoreBreakdown(
                    vector=hit.vector_score, lexical=hit.lexical_score, fused=hit.score
                ),
            )
            for hit in hits
        ]
        if reranker is None:
            return results
        with self._metrics.stage("rerank"):
            return reranker.rerank(query, results, top_k)

    def count(self) -> int:
        return self._store.count()

    def healthcheck(self) -> bool:
        return self._store.healthcheck()

    def close(self) -> None:
        self._store.close()

    def _split(self, document: Document, *, chunk: bool) -> list[Chunk]:
        parts = (
            chunk_text(document.text, self._chunk_size, self._chunk_overlap)
            if chunk
            else [document.text]
        )
        if len(parts) == 1:
            return [Chunk(document.id, document.id, parts[0], document.metadata)]
        return [
            Chunk(
                id=f"{document.id}:chunk-{index}",
                parent_id=document.id,
                text=part,
                metadata={
                    **document.metadata,
                    "parent_id": document.id,
                    "chunk_index": str(index),
                    "total_chunks": str(len(parts)),
                },
            )
            for index, part in enumerate(parts)
        ]
