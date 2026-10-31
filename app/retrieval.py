import re
import unicodedata
from dataclasses import dataclass
from threading import RLock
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
        self._lock = RLock()

    def upsert(self, documents: list[Document]) -> None:
        with self._lock:
            for document in documents:
                self.documents[document.id] = IndexedDocument(
                    document=document,
                    vector=self.embedder.embed(document.text),
                )
            self._rebuild_lexical_index()

    def search(self, query: str, top_k: int) -> list[SearchResult]:
        with self._lock:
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
                results.append(
                    SearchResult(
                        id=document.id,
                        text=document.text,
                        score=round(score, 6),
                        metadata=document.metadata,
                    )
                )
            return sorted(results, key=lambda result: result.score, reverse=True)[:top_k]

    @property
    def document_count(self) -> int:
        with self._lock:
            return len(self.documents)

    def _rebuild_lexical_index(self) -> None:
        self._tokens = [
            self._tokenize(document.document.text) for document in self.documents.values()
        ]
        self._bm25 = BM25Okapi(self._tokens) if self._tokens else None

    def _lexical_scores(self, query: str) -> dict[str, float]:
        if self._bm25 is None:
            return {}
        scores = self._bm25.get_scores(self._tokenize(query))
        return {
            document_id: float(score)
            for document_id, score in zip(self.documents, scores, strict=True)
        }

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        normalized = unicodedata.normalize("NFKD", text)
        without_accents = "".join(char for char in normalized if not unicodedata.combining(char))
        return re.findall(r"\w+", without_accents.casefold())
