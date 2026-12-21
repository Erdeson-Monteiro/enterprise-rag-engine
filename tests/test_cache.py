import time

from app.cache import InMemoryCacheBackend, RedisCacheBackend, SemanticCache
from app.schemas import SearchResult


class FakeRedis:
    """Minimal in-memory Redis stand-in covering scan_iter, get, set, delete, ping."""

    def __init__(self) -> None:
        self.data: dict[str, str] = {}

    def scan_iter(self, match: str = "*"):
        prefix = match.rstrip("*")
        return [key for key in list(self.data) if key.startswith(prefix)]

    def get(self, key: str) -> str | None:
        return self.data.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        self.data[key] = value
        return True

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            if self.data.pop(key, None) is not None:
                removed += 1
        return removed

    def ping(self) -> bool:
        return True


def _sample_result(doc_id: str) -> list[SearchResult]:
    return [SearchResult(id=doc_id, text=f"text {doc_id}", score=0.9, metadata={})]


def test_semantic_cache_tie_breaking_does_not_raise_type_error() -> None:
    """Regression test: orthogonal cached queries with equal 0.0 similarity must not crash."""
    cache = SemanticCache(threshold=0.92, vector_size=64)
    cache.set("alpha", _sample_result("1"))
    cache.set("beta", _sample_result("2"))

    # Query completely unrelated to both cached keys produces tie scores
    assert cache.get("zzzzzz") is None
    assert cache.misses == 1
    assert cache.hits == 0


def test_semantic_cache_ttl_expiration() -> None:
    backend = InMemoryCacheBackend(max_entries=10)
    cache = SemanticCache(threshold=0.9, vector_size=64, backend=backend, ttl_seconds=1)
    cache.set("manual de ferias", _sample_result("1"))
    assert cache.get("manual de ferias") is not None

    # Force expiry on stored entry
    for entry in backend._entries.values():
        entry.expires_at = time.monotonic() - 1.0
    assert cache.get("manual de ferias") is None


def test_semantic_cache_lru_eviction() -> None:
    backend = InMemoryCacheBackend(max_entries=2)
    cache = SemanticCache(threshold=0.95, vector_size=64, backend=backend)
    cache.set("query one", _sample_result("1"))
    cache.set("query two", _sample_result("2"))
    # Access "query one" so "query two" becomes least-recently used
    assert cache.get("query one") is not None

    cache.set("query three", _sample_result("3"))
    assert len(backend._entries) == 2
    assert cache.get("query two") is None
    assert cache.get("query one") is not None


def test_redis_cache_backend_roundtrip_and_clear() -> None:
    fake_redis = FakeRedis()
    backend = RedisCacheBackend(client=fake_redis, ttl_seconds=60)
    cache = SemanticCache(threshold=0.92, vector_size=64, backend=backend)

    assert cache.healthcheck() is True
    cache.set("politica seguranca", _sample_result("sec-1"), filters={"dept": "it"})

    hit = cache.get("política segurança", filters={"dept": "it"})
    assert hit is not None
    assert hit[0].id == "sec-1"

    # Different filter signature does not collide
    assert cache.get("política segurança", filters={"dept": "hr"}) is None

    cache.clear()
    assert cache.get("politica seguranca", filters={"dept": "it"}) is None
