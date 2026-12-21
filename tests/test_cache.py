import struct
import time
from typing import Any

from app.cache import InMemoryCacheBackend, RedisVectorCacheBackend, SemanticCache
from app.embeddings import cosine_similarity
from app.schemas import AskResponse, Citation, SearchResult
from app.security import InMemoryRateLimiter, RedisRateLimiter


class FakeRedisStack:
    """In-memory fake implementing RediSearch FT.CREATE / FT.INFO / FT.SEARCH KNN + ZSET ops."""

    def __init__(self) -> None:
        self.indexes: set[str] = set()
        self.hashes: dict[str, dict[str, Any]] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.commands_executed: list[str] = []

    def execute_command(self, cmd: str, *args: Any) -> Any:
        self.commands_executed.append(cmd)
        if cmd == "FT.INFO":
            if args[0] not in self.indexes:
                raise RuntimeError("Unknown index name")
            return ["index_name", args[0]]
        if cmd == "FT.CREATE":
            self.indexes.add(args[0])
            return b"OK"
        if cmd == "FT.DROPINDEX":
            self.indexes.discard(args[0])
            self.hashes.clear()
            return b"OK"
        if cmd == "FT.SEARCH":
            query_expr = str(args[1])
            vec_bytes = args[args.index("vec") + 1]
            dim = len(vec_bytes) // 4
            query_vec = list(struct.unpack(f"<{dim}f", vec_bytes))

            best_key = None
            best_dist = 999.0
            best_payload = None
            for key, mapping in self.hashes.items():
                fsig = mapping["filter_sig"]
                ckind = mapping["cache_kind"]
                if f"@filter_sig:{{{fsig}}}" not in query_expr:
                    continue
                if f"@cache_kind:{{{ckind}}}" not in query_expr:
                    continue
                stored_vec = list(struct.unpack(f"<{dim}f", mapping["embedding"]))
                dist = 1.0 - cosine_similarity(query_vec, stored_vec)
                if dist < best_dist:
                    best_dist = dist
                    best_key = key
                    best_payload = mapping["payload"]

            if best_key is None:
                return [0]
            return [
                1,
                best_key.encode("utf-8"),
                [b"payload", best_payload, b"dist", str(best_dist).encode("utf-8")],
            ]
        raise NotImplementedError(cmd)

    def pipeline(self, transaction: bool = True) -> "FakeRedisPipeline":
        return FakeRedisPipeline(self)

    def zrange(self, key: str, start: int, end: int, withscores: bool = False) -> list[Any]:
        items = sorted(self.zsets.get(key, {}).items(), key=lambda pair: pair[1])
        sliced = items[start : end + 1 if end >= 0 else None]
        return sliced if withscores else [k for k, _ in sliced]

    def ping(self) -> bool:
        return True

    def close(self) -> None:
        return None


class FakeRedisPipeline:
    def __init__(self, parent: FakeRedisStack) -> None:
        self._parent = parent
        self._ops: list[Any] = []

    def hset(self, key: str, mapping: dict[str, Any]) -> "FakeRedisPipeline":
        self._ops.append(("hset", key, mapping))
        return self

    def expire(self, key: str, ttl: int) -> "FakeRedisPipeline":
        self._ops.append(("expire", key, ttl))
        return self

    def zremrangebyscore(self, key: str, min_s: float, max_s: float) -> "FakeRedisPipeline":
        self._ops.append(("zrem", key, min_s, max_s))
        return self

    def zcard(self, key: str) -> "FakeRedisPipeline":
        self._ops.append(("zcard", key))
        return self

    def zadd(self, key: str, mapping: dict[str, float]) -> "FakeRedisPipeline":
        self._ops.append(("zadd", key, mapping))
        return self

    def pexpire(self, key: str, ms: int) -> "FakeRedisPipeline":
        self._ops.append(("pexpire", key, ms))
        return self

    def execute(self) -> list[Any]:
        results: list[Any] = []
        for op in self._ops:
            kind = op[0]
            if kind == "hset":
                self._parent.hashes[op[1]] = dict(op[2])
                results.append(1)
            elif kind in {"expire", "pexpire"}:
                results.append(True)
            elif kind == "zrem":
                zset = self._parent.zsets.get(op[1], {})
                removed = [m for m, s in zset.items() if op[2] <= s <= op[3]]
                for m in removed:
                    zset.pop(m, None)
                results.append(len(removed))
            elif kind == "zcard":
                results.append(len(self._parent.zsets.get(op[1], {})))
            elif kind == "zadd":
                zset = self._parent.zsets.setdefault(op[1], {})
                zset.update(op[2])
                results.append(len(op[2]))
        self._ops.clear()
        return results


def _sample_result(doc_id: str) -> list[SearchResult]:
    return [SearchResult(id=doc_id, text=f"text {doc_id}", score=0.9, metadata={})]


def test_semantic_cache_tie_breaking_does_not_raise_type_error() -> None:
    cache = SemanticCache(threshold=0.92, vector_size=64)
    cache.set_search("alpha", _sample_result("1"))
    cache.set_search("beta", _sample_result("2"))
    assert cache.get_search("zzzzzz") is None
    assert cache.search_misses == 1
    assert cache.search_hits == 0


def test_semantic_cache_ttl_and_lru_eviction() -> None:
    backend = InMemoryCacheBackend(max_entries=2)
    cache = SemanticCache(threshold=0.95, vector_size=64, backend=backend, ttl_seconds=10)
    cache.set_search("query one", _sample_result("1"))
    cache.set_search("query two", _sample_result("2"))
    assert cache.get_search("query one") is not None

    # Adding a third entry evicts LRU ("query two")
    cache.set_search("query three", _sample_result("3"))
    assert cache.get_search("query two") is None
    assert cache.get_search("query one") is not None

    # Force expiry
    for entry in backend._entries.values():
        entry.expires_at = time.monotonic() - 1.0
    assert cache.get_search("query one") is None


def test_redis_vector_cache_uses_single_ft_search_knn_for_search_and_ask() -> None:
    fake_redis = FakeRedisStack()
    backend = RedisVectorCacheBackend(client=fake_redis, vector_size=64, ttl_seconds=60)
    cache = SemanticCache(threshold=0.90, vector_size=64, backend=backend)

    assert "FT.CREATE" in fake_redis.commands_executed
    assert cache.healthcheck() is True

    # Search cache round-trip with filter isolation
    cache.set_search("politica seguranca", _sample_result("sec-1"), filters={"dept": "it"})
    hit = cache.get_search("política segurança", filters={"dept": "it"})
    assert hit is not None
    assert hit[0].id == "sec-1"
    assert cache.get_search("política segurança", filters={"dept": "hr"}) is None
    assert "FT.SEARCH" in fake_redis.commands_executed

    # Ask answer cache round-trip
    ask_resp = AskResponse(
        answer="Use MFA [1].",
        citations=[Citation(index=1, document_id="sec-1", score=0.9, metadata={})],
        sources=_sample_result("sec-1"),
        provider="extractive",
    )
    cache.set_ask("preciso de mfa?", ask_resp)
    cached_ask = cache.get_ask("preciso de mfa?")
    assert cached_ask is not None
    assert cached_ask.answer == "Use MFA [1]."

    cache.clear()
    assert cache.get_search("politica seguranca", filters={"dept": "it"}) is None
    assert cache.get_ask("preciso de mfa?") is None


def test_in_memory_and_redis_rate_limiters() -> None:
    mem = InMemoryRateLimiter(requests_per_minute=2, window_seconds=0.05)
    assert mem.allow("ip-1")[0] is True
    assert mem.allow("ip-1")[0] is True
    assert mem.allow("ip-1")[0] is False
    time.sleep(0.06)
    mem._prune_idle_buckets(time.monotonic() - 0.05)
    assert "ip-1" not in mem._buckets

    fake_redis = FakeRedisStack()
    dist = RedisRateLimiter(client=fake_redis, requests_per_minute=2, window_seconds=60.0)
    assert dist.healthcheck() is True
    assert dist.allow("10.0.0.1")[0] is True
    assert dist.allow("10.0.0.1")[0] is True
    allowed, remaining, retry_after = dist.allow("10.0.0.1")
    assert allowed is False
    assert remaining == 0
    assert retry_after >= 1
