import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Any, Protocol

from redis import Redis

from app.config import Settings
from app.embeddings import Embedder, HashEmbedding, cosine_similarity
from app.schemas import SearchResult


@dataclass
class CacheEntry:
    key: str
    filter_signature: str
    vector: list[float]
    results: list[SearchResult]
    expires_at: float


class CacheBackend(Protocol):
    def iter_by_filter(self, filter_signature: str) -> list[CacheEntry]: ...

    def put(self, entry: CacheEntry) -> None: ...

    def touch(self, key: str) -> None: ...

    def clear(self) -> None: ...

    def healthcheck(self) -> bool: ...


class InMemoryCacheBackend:
    """Thread-safe LRU + TTL in-memory backend for semantic cache."""

    def __init__(self, max_entries: int = 1000) -> None:
        self._max_entries = max_entries
        self._entries: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = RLock()

    def iter_by_filter(self, filter_signature: str) -> list[CacheEntry]:
        now = time.monotonic()
        with self._lock:
            expired = [key for key, entry in self._entries.items() if entry.expires_at <= now]
            for key in expired:
                self._entries.pop(key, None)
            return [
                entry
                for entry in self._entries.values()
                if entry.filter_signature == filter_signature
            ]

    def put(self, entry: CacheEntry) -> None:
        with self._lock:
            self._entries[entry.key] = entry
            self._entries.move_to_end(entry.key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def touch(self, key: str) -> None:
        with self._lock:
            if key in self._entries:
                self._entries.move_to_end(key)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def healthcheck(self) -> bool:
        return True


class RedisCacheBackend:
    """Distributed Redis backend for semantic cache with TTL and filter scoping."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        ttl_seconds: int = 3600,
        namespace: str = "rag:scache",
        client: Any | None = None,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._namespace = namespace
        self._client = (
            client
            if client is not None
            else Redis(
                host=host,
                port=port,
                db=db,
                password=password,
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            )
        )

    def _redis_key(self, filter_signature: str, entry_key: str) -> str:
        return f"{self._namespace}:{filter_signature}:{entry_key}"

    def iter_by_filter(self, filter_signature: str) -> list[CacheEntry]:
        pattern = f"{self._namespace}:{filter_signature}:*"
        entries: list[CacheEntry] = []
        for redis_key in self._client.scan_iter(match=pattern):
            raw = self._client.get(redis_key)
            if not isinstance(raw, str | bytes) or not raw:
                continue
            payload = json.loads(raw)
            results = [SearchResult.model_validate(item) for item in payload["results"]]
            entries.append(
                CacheEntry(
                    key=payload["key"],
                    filter_signature=filter_signature,
                    vector=payload["vector"],
                    results=results,
                    expires_at=float("inf"),
                )
            )
        return entries

    def put(self, entry: CacheEntry) -> None:
        payload = json.dumps(
            {
                "key": entry.key,
                "vector": entry.vector,
                "results": [item.model_dump() for item in entry.results],
            }
        )
        self._client.set(
            self._redis_key(entry.filter_signature, entry.key),
            payload,
            ex=self._ttl_seconds,
        )

    def touch(self, key: str) -> None:
        # TTL refresh is handled via Redis EX on write; no extra round-trip needed on read.
        return None

    def clear(self) -> None:
        pattern = f"{self._namespace}:*"
        keys = list(self._client.scan_iter(match=pattern))
        if keys:
            self._client.delete(*keys)

    def healthcheck(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False


class SemanticCache:
    """Filter-aware semantic cache using vector cosine similarity with tie-safe lookup."""

    def __init__(
        self,
        threshold: float = 0.92,
        vector_size: int = 384,
        embedder: Embedder | None = None,
        backend: CacheBackend | None = None,
        ttl_seconds: int = 3600,
        max_entries: int = 1000,
    ) -> None:
        self.threshold = threshold
        self.embedder = embedder or HashEmbedding(vector_size)
        self.backend = backend or InMemoryCacheBackend(max_entries=max_entries)
        self.ttl_seconds = ttl_seconds
        self._lock = RLock()
        self.hits = 0
        self.misses = 0

    def get(
        self,
        query: str,
        filters: dict[str, str] | None = None,
        use_reranker: bool = True,
    ) -> list[SearchResult] | None:
        signature = _filter_signature(filters, use_reranker)
        query_vector = self.embedder.embed(query)
        candidates = self.backend.iter_by_filter(signature)
        if not candidates:
            with self._lock:
                self.misses += 1
            return None

        best_score = -1.0
        best_entry: CacheEntry | None = None
        for entry in candidates:
            score = cosine_similarity(query_vector, entry.vector)
            if score > best_score:
                best_score = score
                best_entry = entry

        if best_entry is not None and best_score >= self.threshold:
            self.backend.touch(best_entry.key)
            with self._lock:
                self.hits += 1
            return best_entry.results

        with self._lock:
            self.misses += 1
        return None

    def set(
        self,
        query: str,
        results: list[SearchResult],
        filters: dict[str, str] | None = None,
        use_reranker: bool = True,
    ) -> None:
        if not results:
            return
        signature = _filter_signature(filters, use_reranker)
        entry_key = hashlib.blake2b(f"{signature}:{query}".encode(), digest_size=12).hexdigest()
        entry = CacheEntry(
            key=entry_key,
            filter_signature=signature,
            vector=self.embedder.embed(query),
            results=results,
            expires_at=time.monotonic() + self.ttl_seconds,
        )
        self.backend.put(entry)

    def clear(self) -> None:
        self.backend.clear()

    def healthcheck(self) -> bool:
        return self.backend.healthcheck()


def _filter_signature(filters: dict[str, str] | None, use_reranker: bool) -> str:
    canonical = json.dumps(
        {"filters": sorted((filters or {}).items()), "rerank": use_reranker},
        separators=(",", ":"),
    )
    return hashlib.blake2b(canonical.encode("utf-8"), digest_size=8).hexdigest()


def build_semantic_cache(settings: Settings, embedder: Embedder) -> SemanticCache:
    backend: CacheBackend
    if settings.cache_backend == "redis":
        backend = RedisCacheBackend(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
        )
    else:
        backend = InMemoryCacheBackend(max_entries=settings.semantic_cache_max_entries)

    return SemanticCache(
        threshold=settings.semantic_cache_threshold,
        vector_size=embedder.dimension,
        embedder=embedder,
        backend=backend,
        ttl_seconds=settings.semantic_cache_ttl_seconds,
        max_entries=settings.semantic_cache_max_entries,
    )
