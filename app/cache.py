import contextlib
import hashlib
import json
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass
from threading import RLock
from typing import Any, Literal, Protocol

from redis import Redis

from app.config import Settings
from app.embeddings import Embedder, LexicalHashBaseline, cosine_similarity
from app.schemas import AskResponse, SearchResult

CacheKind = Literal["search", "ask"]


@dataclass
class CacheRecord:
    key: str
    cache_kind: CacheKind
    filter_signature: str
    vector: list[float]
    payload: str
    expires_at: float


class CacheBackend(Protocol):
    def search_nearest(
        self,
        *,
        vector: list[float],
        filter_signature: str,
        cache_kind: CacheKind,
    ) -> tuple[float, str, str] | None: ...

    def put(self, record: CacheRecord) -> None: ...

    def touch(self, key: str) -> None: ...

    def clear(self) -> None: ...

    def healthcheck(self) -> bool: ...

    def close(self) -> None: ...


class InMemoryCacheBackend:
    """Thread-safe LRU + TTL in-memory backend for fast offline unit tests."""

    def __init__(self, max_entries: int = 1000) -> None:
        self._max_entries = max_entries
        self._entries: OrderedDict[str, CacheRecord] = OrderedDict()
        self._lock = RLock()

    def search_nearest(
        self,
        *,
        vector: list[float],
        filter_signature: str,
        cache_kind: CacheKind,
    ) -> tuple[float, str, str] | None:
        now = time.monotonic()
        with self._lock:
            expired = [key for key, entry in self._entries.items() if entry.expires_at <= now]
            for key in expired:
                self._entries.pop(key, None)

            best_score = -1.0
            best_entry: CacheRecord | None = None
            for entry in self._entries.values():
                if entry.filter_signature != filter_signature or entry.cache_kind != cache_kind:
                    continue
                score = cosine_similarity(vector, entry.vector)
                if score > best_score:
                    best_score = score
                    best_entry = entry

            if best_entry is None:
                return None
            return best_score, best_entry.payload, best_entry.key

    def put(self, record: CacheRecord) -> None:
        with self._lock:
            self._entries[record.key] = record
            self._entries.move_to_end(record.key)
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

    def close(self) -> None:
        return None


class RedisVectorCacheBackend:
    """O(log N) RediSearch HNSW vector semantic cache backend (single round-trip KNN lookup).

    Uses Redis Stack RediSearch FT.CREATE / FT.SEARCH KNN with TAG pre-filtering by
    (filter_sig, cache_kind) and native key TTL expiration—zero SCAN/GET N+1 loops.
    """

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        vector_size: int = 384,
        ttl_seconds: int = 3600,
        namespace: str = "rag:scache",
        index_name: str = "idx:rag_scache",
        client: Any | None = None,
    ) -> None:
        self._vector_size = vector_size
        self._ttl_seconds = ttl_seconds
        self._namespace = namespace
        self._index_name = index_name
        self._client = (
            client
            if client is not None
            else Redis(
                host=host,
                port=port,
                db=db,
                password=password,
                decode_responses=False,
                socket_connect_timeout=3,
                socket_timeout=3,
            )
        )
        self._ensure_index()

    def _ensure_index(self) -> None:
        try:
            self._client.execute_command("FT.INFO", self._index_name)
        except Exception:
            self._client.execute_command(
                "FT.CREATE",
                self._index_name,
                "ON",
                "HASH",
                "PREFIX",
                "1",
                f"{self._namespace}:",
                "SCHEMA",
                "filter_sig",
                "TAG",
                "cache_kind",
                "TAG",
                "embedding",
                "VECTOR",
                "HNSW",
                "6",
                "TYPE",
                "FLOAT32",
                "DIM",
                str(self._vector_size),
                "DISTANCE_METRIC",
                "COSINE",
            )

    def search_nearest(
        self,
        *,
        vector: list[float],
        filter_signature: str,
        cache_kind: CacheKind,
    ) -> tuple[float, str, str] | None:
        vec_bytes = _pack_float32(vector)
        query_expr = (
            f"(@filter_sig:{{{filter_signature}}} @cache_kind:{{{cache_kind}}})"
            "=>[KNN 1 @embedding $vec AS dist]"
        )
        raw_reply = self._client.execute_command(
            "FT.SEARCH",
            self._index_name,
            query_expr,
            "PARAMS",
            "2",
            "vec",
            vec_bytes,
            "SORTBY",
            "dist",
            "RETURN",
            "2",
            "payload",
            "dist",
            "DIALECT",
            "2",
        )
        if not raw_reply or int(raw_reply[0]) == 0 or len(raw_reply) < 3:
            return None

        doc_key = _decode_str(raw_reply[1])
        fields = raw_reply[2]
        field_map: dict[str, bytes | str] = {}
        for idx in range(0, len(fields) - 1, 2):
            field_map[_decode_str(fields[idx])] = fields[idx + 1]

        if "payload" not in field_map or "dist" not in field_map:
            return None

        dist = float(_decode_str(field_map["dist"]))
        similarity = max(-1.0, min(1.0, 1.0 - dist))
        payload = _decode_str(field_map["payload"])
        return similarity, payload, doc_key

    def put(self, record: CacheRecord) -> None:
        redis_key = f"{self._namespace}:{record.cache_kind}:{record.filter_signature}:{record.key}"
        pipe = self._client.pipeline(transaction=False)
        pipe.hset(
            redis_key,
            mapping={
                "filter_sig": record.filter_signature,
                "cache_kind": record.cache_kind,
                "embedding": _pack_float32(record.vector),
                "payload": record.payload.encode("utf-8"),
            },
        )
        pipe.expire(redis_key, self._ttl_seconds)
        pipe.execute()

    def touch(self, key: str) -> None:
        return None

    def clear(self) -> None:
        with contextlib.suppress(Exception):
            self._client.execute_command("FT.DROPINDEX", self._index_name, "DD")
        self._ensure_index()

    def healthcheck(self) -> bool:
        try:
            return bool(self._client.ping())
        except Exception:
            return False

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            return None


class SemanticCache:
    """Filter-scoped semantic cache for retrieval results (/search) and RAG answers (/ask).

    Lock-free across embedding and Redis network calls; counters are updated atomically.
    """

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
        self.embedder = embedder or LexicalHashBaseline(vector_size)
        self.backend = backend or InMemoryCacheBackend(max_entries=max_entries)
        self.ttl_seconds = ttl_seconds
        self._counter_lock = RLock()
        self.search_hits = 0
        self.search_misses = 0
        self.ask_hits = 0
        self.ask_misses = 0

    @property
    def hits(self) -> int:
        with self._counter_lock:
            return self.search_hits + self.ask_hits

    @property
    def misses(self) -> int:
        with self._counter_lock:
            return self.search_misses + self.ask_misses

    def get_search(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        filters: dict[str, str] | None = None,
        use_reranker: bool = True,
    ) -> list[SearchResult] | None:
        signature = _filter_signature(mode=mode, filters=filters, use_reranker=use_reranker)
        query_vector = self.embedder.embed_query(query)
        match = self.backend.search_nearest(
            vector=query_vector,
            filter_signature=signature,
            cache_kind="search",
        )
        if match is not None and match[0] >= self.threshold:
            self.backend.touch(match[2])
            with self._counter_lock:
                self.search_hits += 1
            raw_items = json.loads(match[1])
            return [SearchResult.model_validate(item) for item in raw_items]

        with self._counter_lock:
            self.search_misses += 1
        return None

    def set_search(
        self,
        query: str,
        results: list[SearchResult],
        *,
        mode: str = "hybrid",
        filters: dict[str, str] | None = None,
        use_reranker: bool = True,
    ) -> None:
        if not results:
            return
        signature = _filter_signature(mode=mode, filters=filters, use_reranker=use_reranker)
        entry_key = hashlib.blake2b(
            f"search:{signature}:{query}".encode(), digest_size=12
        ).hexdigest()
        payload = json.dumps([item.model_dump() for item in results], ensure_ascii=False)
        self.backend.put(
            CacheRecord(
                key=entry_key,
                cache_kind="search",
                filter_signature=signature,
                vector=self.embedder.embed_query(query),
                payload=payload,
                expires_at=time.monotonic() + self.ttl_seconds,
            )
        )

    def get_ask(
        self,
        query: str,
        *,
        mode: str = "hybrid",
        filters: dict[str, str] | None = None,
        use_reranker: bool = True,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> AskResponse | None:
        signature = _filter_signature(
            mode=mode,
            filters=filters,
            use_reranker=use_reranker,
            top_k=top_k,
            min_score=min_score,
        )
        query_vector = self.embedder.embed_query(query)
        match = self.backend.search_nearest(
            vector=query_vector,
            filter_signature=signature,
            cache_kind="ask",
        )
        if match is not None and match[0] >= self.threshold:
            self.backend.touch(match[2])
            with self._counter_lock:
                self.ask_hits += 1
            return AskResponse.model_validate_json(match[1])

        with self._counter_lock:
            self.ask_misses += 1
        return None

    def set_ask(
        self,
        query: str,
        response: AskResponse,
        *,
        mode: str = "hybrid",
        filters: dict[str, str] | None = None,
        use_reranker: bool = True,
        top_k: int = 3,
        min_score: float = 0.0,
    ) -> None:
        if not response.sources:
            return
        signature = _filter_signature(
            mode=mode,
            filters=filters,
            use_reranker=use_reranker,
            top_k=top_k,
            min_score=min_score,
        )
        entry_key = hashlib.blake2b(f"ask:{signature}:{query}".encode(), digest_size=12).hexdigest()
        self.backend.put(
            CacheRecord(
                key=entry_key,
                cache_kind="ask",
                filter_signature=signature,
                vector=self.embedder.embed_query(query),
                payload=response.model_dump_json(),
                expires_at=time.monotonic() + self.ttl_seconds,
            )
        )

    def clear(self) -> None:
        self.backend.clear()

    def healthcheck(self) -> bool:
        return self.backend.healthcheck()

    def close(self) -> None:
        self.backend.close()


def _pack_float32(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _decode_str(value: bytes | str) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _filter_signature(
    *,
    mode: str,
    filters: dict[str, str] | None,
    use_reranker: bool,
    top_k: int | None = None,
    min_score: float | None = None,
) -> str:
    canonical = json.dumps(
        {
            "mode": mode,
            "filters": sorted((filters or {}).items()),
            "rerank": use_reranker,
            "top_k": top_k,
            "min_score": min_score,
        },
        separators=(",", ":"),
    )
    return hashlib.blake2b(canonical.encode("utf-8"), digest_size=8).hexdigest()


def build_semantic_cache(settings: Settings, embedder: Embedder) -> SemanticCache:
    backend: CacheBackend
    if settings.cache_backend == "redis":
        backend = RedisVectorCacheBackend(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password,
            vector_size=embedder.dimension,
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
