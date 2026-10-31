from dataclasses import dataclass
from threading import RLock

from app.embeddings import HashEmbedding, cosine_similarity
from app.schemas import SearchResult


@dataclass
class CacheEntry:
    vector: list[float]
    results: list[SearchResult]


class SemanticCache:
    def __init__(self, threshold: float = 0.92, vector_size: int = 384) -> None:
        self.threshold = threshold
        self.embedder = HashEmbedding(vector_size)
        self.entries: dict[str, CacheEntry] = {}
        self._lock = RLock()

    def get(self, query: str) -> list[SearchResult] | None:
        with self._lock:
            vector = self.embedder.embed(query)
            best = (
                max(
                    (cosine_similarity(vector, entry.vector), entry.results)
                    for entry in self.entries.values()
                )
                if self.entries
                else (0.0, None)
            )
            return best[1] if best[0] >= self.threshold else None

    def set(self, query: str, results: list[SearchResult]) -> None:
        if not results:
            return
        with self._lock:
            self.entries[query] = CacheEntry(self.embedder.embed(query), results)

    def clear(self) -> None:
        with self._lock:
            self.entries.clear()
