import hashlib
import json
import logging
import struct
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from threading import RLock
from typing import Any, Literal, Protocol, TypeVar
from uuid import uuid4

from redis import Redis
from redis.exceptions import RedisError, ResponseError

from app.config import Settings
from app.embeddings import cosine_similarity
from app.observability import Metrics
from app.query_guard import changes_meaning
from app.redis_client import build_redis_client
from app.resilience import CircuitBreaker

logger = logging.getLogger(__name__)

CacheKind = Literal["search", "ask"]
T = TypeVar("T")

# The closest entry may be refused by the guard while the second or third one is a valid match.
_NEIGHBORS = 5


@dataclass(frozen=True)
class CacheEntry:
    scope: str
    query: str
    vector: list[float]
    payload: str


@dataclass(frozen=True)
class CacheMatch:
    similarity: float
    query: str
    payload: str


class CacheBackend(Protocol):
    def version(self) -> str:
        """Return the current corpus version, shared by every replica."""
        ...

    def bump_version(self) -> None:
        """Start a new corpus version, which makes every existing entry unreachable."""
        ...

    def nearest(self, scope: str, vector: list[float], limit: int) -> list[CacheMatch]:
        """Return the entries of `scope` closest to `vector`, best first."""
        ...

    def put(self, entry: CacheEntry) -> None: ...

    def healthcheck(self) -> bool: ...

    def close(self) -> None: ...


class InMemoryCacheBackend:
    """Bounded per-process backend for development and tests."""

    def __init__(self, *, max_entries: int = 1000, ttl_seconds: int = 3600) -> None:
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._entries: OrderedDict[tuple[str, str], tuple[float, CacheEntry]] = OrderedDict()
        self._version = uuid4().hex
        self._lock = RLock()

    def version(self) -> str:
        return self._version

    def bump_version(self) -> None:
        with self._lock:
            self._entries.clear()
            self._version = uuid4().hex

    def nearest(self, scope: str, vector: list[float], limit: int) -> list[CacheMatch]:
        now = time.monotonic()
        with self._lock:
            candidates = [
                entry
                for expires_at, entry in self._entries.values()
                if entry.scope == scope and expires_at > now
            ]
        matches = [
            CacheMatch(cosine_similarity(vector, entry.vector), entry.query, entry.payload)
            for entry in candidates
        ]
        return sorted(matches, key=lambda match: match.similarity, reverse=True)[:limit]

    def put(self, entry: CacheEntry) -> None:
        key = (entry.scope, entry.query)
        with self._lock:
            self._entries[key] = (time.monotonic() + self._ttl_seconds, entry)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)

    def healthcheck(self) -> bool:
        return True

    def close(self) -> None:
        return None


class RedisCacheBackend:
    """RediSearch HNSW backend: one KNN query filtered by scope, with native key expiration."""

    def __init__(
        self,
        client: Redis,
        *,
        vector_size: int,
        ttl_seconds: int = 3600,
        namespace: str = "rag:cache",
    ) -> None:
        self._client = client
        self._vector_size = vector_size
        self._ttl_seconds = ttl_seconds
        self._version_key = f"{namespace}:version"
        # HNSW indexes have a fixed dimension, so each vector size gets its own.
        self._prefix = f"{namespace}:{vector_size}:"
        self._index = f"idx:{namespace}:{vector_size}"
        self._index_ready = False

    def version(self) -> str:
        current = self._client.get(self._version_key)
        if current is None:
            self._client.set(self._version_key, uuid4().hex, nx=True)
            current = self._client.get(self._version_key)
        return _decode(current)

    def bump_version(self) -> None:
        self._client.set(self._version_key, uuid4().hex)

    def nearest(self, scope: str, vector: list[float], limit: int) -> list[CacheMatch]:
        self._ensure_index()
        try:
            reply = self._command(
                "FT.SEARCH",
                self._index,
                f"(@scope:{{{scope}}})=>[KNN {limit} @embedding $vector AS distance]",
                *("PARAMS", 2, "vector", _pack(vector)),
                *("SORTBY", "distance"),
                *("RETURN", 3, "query", "payload", "distance"),
                *("LIMIT", 0, limit),
                *("DIALECT", 2),
            )
        except ResponseError as exc:
            if "no such index" not in str(exc).lower():
                raise
            self._index_ready = False  # Redis restarted empty; the next call recreates it.
            return []

        matches = []
        for fields in reply[2::2]:
            values = dict(zip(fields[::2], fields[1::2], strict=True)) if fields else {}
            if len(values) == 3 and None not in values.values():  # Skip keys expiring right now.
                matches.append(
                    CacheMatch(
                        similarity=1.0 - float(values[b"distance"]),
                        query=_decode(values[b"query"]),
                        payload=_decode(values[b"payload"]),
                    )
                )
        return matches

    def put(self, entry: CacheEntry) -> None:
        self._ensure_index()
        key = self._prefix + _digest(entry.scope, entry.query)
        pipe = self._client.pipeline(transaction=True)
        pipe.hset(
            key,
            mapping={
                "scope": entry.scope,
                "query": entry.query,
                "payload": entry.payload,
                "embedding": _pack(entry.vector),
            },
        )
        pipe.expire(key, self._ttl_seconds)
        pipe.execute()

    def healthcheck(self) -> bool:
        try:
            return bool(self._client.ping())
        except RedisError:
            return False

    def close(self) -> None:
        self._client.close()

    def _command(self, *args: Any) -> Any:
        return self._client.execute_command(*args)  # type: ignore[no-untyped-call]

    def _ensure_index(self) -> None:
        if self._index_ready:
            return
        try:
            self._command(
                *("FT.CREATE", self._index, "ON", "HASH", "PREFIX", 1, self._prefix),
                *("SCHEMA", "scope", "TAG"),
                *("embedding", "VECTOR", "HNSW", 6, "TYPE", "FLOAT32"),
                *("DIM", self._vector_size, "DISTANCE_METRIC", "COSINE"),
            )
        except ResponseError as exc:
            if "already exists" not in str(exc).lower():
                raise
        self._index_ready = True


class SemanticCache:
    """Reuse the result of a near-identical query without serving a stale or mismatched one.

    - An entry is only visible to requests with the same parameters, pipeline configuration and
      corpus version. Requests pin the version before searching, so a slow request that started
      before an ingest cannot publish outdated results after it.
    - Similarity alone does not grant a hit; see `app.query_guard`.
    - The cache is an optimization: while its backend is down, every request is a miss.
    """

    def __init__(
        self,
        backend: CacheBackend,
        *,
        threshold: float = 0.92,
        fingerprint: str = "",
        metrics: Metrics | None = None,
    ) -> None:
        self._backend = backend
        self._threshold = threshold
        self._fingerprint = fingerprint
        self._metrics = metrics or Metrics()
        self._breaker = CircuitBreaker()
        # Counters instead of a flag, so an invalidation that succeeds cannot clear the pending
        # state of another one that failed at the same time.
        self._requested_invalidations = 0
        self._applied_invalidations = 0

    def version(self) -> str | None:
        """Return the corpus version to pin for one request, or None to bypass the cache."""

        def read() -> str:
            requested = self._requested_invalidations
            if self._applied_invalidations != requested:
                self._backend.bump_version()
                self._applied_invalidations = requested
            return self._backend.version()

        return self._attempt(read)

    def get(
        self,
        kind: CacheKind,
        query: str,
        vector: list[float],
        *,
        version: str | None,
        params: Mapping[str, Any],
    ) -> str | None:
        payload = None
        if version is not None:
            scope = self._scope(kind, version, params)
            matches = self._attempt(lambda: self._backend.nearest(scope, vector, _NEIGHBORS))
            payload = self._select(kind, query, matches or [])
        counter = self._metrics.cache_misses if payload is None else self._metrics.cache_hits
        counter.labels(kind=kind).inc()
        return payload

    def put(
        self,
        kind: CacheKind,
        query: str,
        vector: list[float],
        payload: str,
        *,
        version: str | None,
        params: Mapping[str, Any],
    ) -> None:
        if version is None:
            return
        entry = CacheEntry(self._scope(kind, version, params), query, vector, payload)
        self._attempt(lambda: self._backend.put(entry))

    def invalidate(self) -> None:
        """Hide every entry. If the backend is down, this happens before it is used again."""
        self._requested_invalidations += 1
        self.version()

    def healthcheck(self) -> bool:
        return self._backend.healthcheck()

    def close(self) -> None:
        self._backend.close()

    def _select(self, kind: CacheKind, query: str, matches: list[CacheMatch]) -> str | None:
        for match in matches:
            if match.similarity < self._threshold:
                break
            if not changes_meaning(query, match.query):
                return match.payload
            self._metrics.cache_rejections.labels(kind=kind).inc()
        return None

    def _scope(self, kind: CacheKind, version: str, params: Mapping[str, Any]) -> str:
        return _digest(kind, version, self._fingerprint, json.dumps(params, sort_keys=True))

    def _attempt(self, operation: Callable[[], T]) -> T | None:
        if self._breaker.is_open:
            return None
        try:
            return operation()
        except RedisError as exc:
            self._breaker.trip()
            self._metrics.dependency_errors.labels(dependency="cache").inc()
            logger.warning("semantic_cache_bypassed", extra={"error": type(exc).__name__})
            return None


def _digest(*parts: str) -> str:
    return hashlib.blake2b("\x1f".join(parts).encode(), digest_size=16).hexdigest()


def _pack(vector: list[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *vector)


def _decode(value: Any) -> str:
    return value.decode() if isinstance(value, bytes) else str(value)


def build_semantic_cache(
    settings: Settings, *, vector_size: int, fingerprint: str, metrics: Metrics
) -> SemanticCache:
    backend: CacheBackend
    if settings.cache_backend == "redis":
        backend = RedisCacheBackend(
            build_redis_client(settings),
            vector_size=vector_size,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
        )
    else:  # A cache that holds no entries behaves exactly like having none.
        enabled = settings.cache_backend == "memory"
        backend = InMemoryCacheBackend(
            max_entries=settings.semantic_cache_max_entries if enabled else 0,
            ttl_seconds=settings.semantic_cache_ttl_seconds,
        )
    return SemanticCache(
        backend,
        threshold=settings.semantic_cache_threshold,
        fingerprint=fingerprint,
        metrics=metrics,
    )
