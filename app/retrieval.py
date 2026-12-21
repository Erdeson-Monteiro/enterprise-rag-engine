from threading import RLock
from typing import Literal

from rank_bm25 import BM25Okapi

from app.embeddings import Embedder, HashEmbedding
from app.reranker import LexicalCrossReranker, Reranker
from app.schemas import Document, ScoreBreakdown, SearchResult
from app.stores import IndexedDocument, InMemoryVectorStore, VectorStore, matches_filters
from app.text import chunk_text, tokenize


class HybridSearchEngine:
    """Hybrid retrieval engine combining dense vector similarity, BM25 lexical ranking,
    configurable score fusion (Weighted / RRF), metadata filtering, and reranking.
    """

    def __init__(
        self,
        vector_size: int = 384,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        reranker: Reranker | None = None,
        fusion_strategy: Literal["rrf", "weighted"] = "weighted",
        vector_weight: float = 0.65,
        lexical_weight: float = 0.35,
        rrf_k: int = 60,
        chunk_size: int = 500,
        chunk_overlap: int = 80,
    ) -> None:
        self.embedder: Embedder = embedder or HashEmbedding(vector_size)
        self.store: VectorStore = store or InMemoryVectorStore()
        self.reranker: Reranker | None = (
            reranker if reranker is not None else LexicalCrossReranker()
        )
        self.fusion_strategy = fusion_strategy
        self.vector_weight = vector_weight
        self.lexical_weight = lexical_weight
        self.rrf_k = rrf_k
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self._lock = RLock()
        self._bm25: BM25Okapi | None = None
        self._lexical_docs: dict[str, Document] = {}
        self._lexical_ids: list[str] = []
        self._sync_lexical_index()

    def upsert(self, documents: list[Document], chunk: bool = False) -> int:
        """Index documents (optionally chunked) into both vector and lexical indexes.

        Returns the total number of indexed document chunks written.
        """
        expanded = self._expand_documents(documents) if chunk else list(documents)
        if not expanded:
            return 0

        vectors = self.embedder.embed_batch([doc.text for doc in expanded])
        indexed = [
            IndexedDocument(document=doc, vector=vector)
            for doc, vector in zip(expanded, vectors, strict=True)
        ]

        with self._lock:
            self.store.upsert(indexed)
            for item in indexed:
                self._lexical_docs[item.document.id] = item.document
            self._rebuild_bm25()

        return len(indexed)

    def get(self, document_id: str) -> Document | None:
        with self._lock:
            item = self.store.get(document_id)
            return item.document if item is not None else None

    def delete(self, document_id: str) -> bool:
        with self._lock:
            deleted = self.store.delete(document_id)
            if deleted:
                self._lexical_docs.pop(document_id, None)
                self._rebuild_bm25()
            return deleted

    def search(
        self,
        query: str,
        top_k: int = 5,
        filters: dict[str, str] | None = None,
        min_score: float = 0.0,
        use_reranker: bool = True,
    ) -> list[SearchResult]:
        with self._lock:
            if not self._lexical_docs:
                return []

            query_vector = self.embedder.embed(query)
            candidate_pool = max(top_k * 4, 25)
            vector_hits = self.store.search(query_vector, top_k=candidate_pool, filters=filters)
            lexical_scores = self._lexical_scores(query, filters=filters)

            docs_by_id: dict[str, Document] = {}
            vector_scores: dict[str, float] = {}
            for doc, vscore in vector_hits:
                docs_by_id[doc.id] = doc
                vector_scores[doc.id] = max(0.0, float(vscore))

            for doc_id in lexical_scores:
                if doc_id not in docs_by_id and doc_id in self._lexical_docs:
                    docs_by_id[doc_id] = self._lexical_docs[doc_id]

            if not docs_by_id:
                return []

            fused_results = self._fuse_scores(docs_by_id, vector_scores, lexical_scores)

        if use_reranker and self.reranker is not None:
            ranked = self.reranker.rerank(query, fused_results[:candidate_pool], top_k=top_k)
        else:
            ranked = fused_results[:top_k]

        if min_score > 0.0:
            ranked = [result for result in ranked if result.score >= min_score]
        return ranked

    @property
    def document_count(self) -> int:
        with self._lock:
            return self.store.count()

    def healthcheck(self) -> bool:
        return self.store.healthcheck()

    def _expand_documents(self, documents: list[Document]) -> list[Document]:
        expanded: list[Document] = []
        for doc in documents:
            parts = chunk_text(doc.text, self.chunk_size, self.chunk_overlap)
            if len(parts) <= 1:
                expanded.append(doc)
                continue
            for idx, part in enumerate(parts):
                metadata = {
                    **doc.metadata,
                    "parent_id": doc.id,
                    "chunk_index": str(idx),
                    "total_chunks": str(len(parts)),
                }
                expanded.append(Document(id=f"{doc.id}:chunk-{idx}", text=part, metadata=metadata))
        return expanded

    def _fuse_scores(
        self,
        docs_by_id: dict[str, Document],
        vector_scores: dict[str, float],
        lexical_scores: dict[str, float],
    ) -> list[SearchResult]:
        if self.fusion_strategy == "rrf":
            return self._fuse_rrf(docs_by_id, vector_scores, lexical_scores)
        return self._fuse_weighted(docs_by_id, vector_scores, lexical_scores)

    def _fuse_weighted(
        self,
        docs_by_id: dict[str, Document],
        vector_scores: dict[str, float],
        lexical_scores: dict[str, float],
    ) -> list[SearchResult]:
        max_bm25 = max(lexical_scores.values(), default=0.0)
        total_weight = self.vector_weight + self.lexical_weight
        w_vec = self.vector_weight / total_weight if total_weight > 0 else 0.5
        w_lex = self.lexical_weight / total_weight if total_weight > 0 else 0.5

        results: list[SearchResult] = []
        for doc_id, doc in docs_by_id.items():
            vec = vector_scores.get(doc_id, 0.0)
            lex_raw = lexical_scores.get(doc_id, 0.0)
            lex_norm = (lex_raw / max_bm25) if max_bm25 > 0 else 0.0
            fused = w_vec * vec + w_lex * lex_norm
            results.append(
                SearchResult(
                    id=doc.id,
                    text=doc.text,
                    score=round(fused, 6),
                    metadata=doc.metadata,
                    scores=ScoreBreakdown(
                        vector=round(vec, 6),
                        lexical=round(lex_norm, 6),
                        fused=round(fused, 6),
                    ),
                )
            )
        results.sort(key=lambda item: item.score, reverse=True)
        return results

    def _fuse_rrf(
        self,
        docs_by_id: dict[str, Document],
        vector_scores: dict[str, float],
        lexical_scores: dict[str, float],
    ) -> list[SearchResult]:
        vec_rank = {
            doc_id: rank
            for rank, (doc_id, _) in enumerate(
                sorted(vector_scores.items(), key=lambda pair: pair[1], reverse=True),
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
        max_possible = (1.0 / (self.rrf_k + 1)) * 2.0
        max_bm25 = max(lexical_scores.values(), default=0.0)

        results: list[SearchResult] = []
        for doc_id, doc in docs_by_id.items():
            rrf_raw = 0.0
            if doc_id in vec_rank:
                rrf_raw += 1.0 / (self.rrf_k + vec_rank[doc_id])
            if doc_id in lex_rank:
                rrf_raw += 1.0 / (self.rrf_k + lex_rank[doc_id])
            fused = rrf_raw / max_possible if max_possible > 0 else 0.0
            lex_norm = (lexical_scores.get(doc_id, 0.0) / max_bm25) if max_bm25 > 0 else 0.0
            results.append(
                SearchResult(
                    id=doc.id,
                    text=doc.text,
                    score=round(fused, 6),
                    metadata=doc.metadata,
                    scores=ScoreBreakdown(
                        vector=round(vector_scores.get(doc_id, 0.0), 6),
                        lexical=round(lex_norm, 6),
                        fused=round(fused, 6),
                    ),
                )
            )
        results.sort(key=lambda item: item.score, reverse=True)
        return results

    def _sync_lexical_index(self) -> None:
        """Bootstrap BM25 index from any pre-existing documents in persistent vector storage."""
        try:
            existing = self.store.list_all()
        except Exception:
            existing = []
        self._lexical_docs = {item.document.id: item.document for item in existing}
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        self._lexical_ids = list(self._lexical_docs.keys())
        corpus = [tokenize(self._lexical_docs[doc_id].text) for doc_id in self._lexical_ids]
        # Avoid ZeroDivisionError inside BM25Okapi when every document produces 0 tokens
        has_tokens = any(tokens for tokens in corpus)
        self._bm25 = BM25Okapi(corpus) if has_tokens else None

    def _lexical_scores(
        self, query: str, filters: dict[str, str] | None = None
    ) -> dict[str, float]:
        if self._bm25 is None:
            return {}
        query_tokens = tokenize(query)
        if not query_tokens:
            return {}
        raw_scores = self._bm25.get_scores(query_tokens)
        scores: dict[str, float] = {}
        for doc_id, score in zip(self._lexical_ids, raw_scores, strict=True):
            doc = self._lexical_docs[doc_id]
            if not matches_filters(doc.metadata, filters):
                continue
            value = max(0.0, float(score))
            if value > 0.0:
                scores[doc_id] = value
        return scores
