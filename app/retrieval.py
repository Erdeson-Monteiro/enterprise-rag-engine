from dataclasses import dataclass
from typing import Protocol

from rank_bm25 import BM25Okapi

from app.embeddings import HashEmbedding, cosine_similarity
from app.schemas import Document, SearchResult


class VectorStore(Protocol):
    def upsert(self, documents: list[Document]) -> None: ...


@dataclass
class IndexedDocument:
    document: Document
    vector: list[float]


class HybridSearchEngine:
    def __init__(self, vector_size: int = 384) -> None:
        self.embedder = HashEmbedding(vector_size)
        self.documents: dict[str, IndexedDocument] = {}
        self._bm25: BM25Okapi | None = None
        self._tokens: list[list[str]] = []

    def upsert(self, documents: list[Document]) -> None:
        for document in documents:
            self.documents[document.id] = IndexedDocument(
                document=document,
                vector=self.embedder.embed(document.text),
            )
        self._rebuild_lexical_index()

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        if not self.documents:
            return []
        query_vector = self.embedder.embed(query)
        ids = list(self.documents)
        vector_scores = {
            document_id: cosine_similarity(query_vector, self.documents[document_id].vector)
            for document_id in ids
        }
        lexical_scores = self._lexical_scores(query)
        max_bm25 = max(lexical_scores.values(), default=0.0)
        results = []
        for document_id in ids:
            lexical = lexical_scores.get(document_id, 0.0)
            normalized_lexical = lexical / max_bm25 if max_bm25 > 0 else 0.0
            score = 0.65 * vector_scores[document_id] + 0.35 * normalized_lexical
            document = self.documents[document_id].document
            results.append(SearchResult(id=document.id, text=document.text, score=score, metadata=document.metadata))
        return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]

    def _rebuild_lexical_index(self) -> None:
        self._tokens = [document.document.text.lower().split() for document in self.documents.values()]
        self._bm25 = BM25Okapi(self._tokens) if self._tokens else None

    def _lexical_scores(self, query: str) -> dict[str, float]:
        if self._bm25 is None:
            return {}
        scores = self._bm25.get_scores(query.lower().split())
        return {document_id: float(score) for document_id, score in zip(self.documents, scores, strict=True)}
