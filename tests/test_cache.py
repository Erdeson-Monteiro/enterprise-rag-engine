import time
from typing import Any

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError

from app.cache import CacheEntry, InMemoryCacheBackend, RedisCacheBackend, SemanticCache
from app.observability import Metrics
from tests.doubles import UnreachableRedis

PARAMS = {"top_k": 5}


def put(cache: SemanticCache, query: str, vector: list[float], payload: str, **scope: Any) -> None:
    arguments: dict[str, Any] = {"version": cache.version(), "params": PARAMS} | scope
    cache.put("search", query, vector, payload, **arguments)


def get(cache: SemanticCache, query: str, vector: list[float], **scope: Any) -> str | None:
    arguments: dict[str, Any] = {"version": cache.version(), "params": PARAMS} | scope
    return cache.get("search", query, vector, **arguments)


def test_similar_query_reuses_the_entry() -> None:
    cache = SemanticCache(InMemoryCacheBackend(), threshold=0.9)
    put(cache, "como pedir férias", [1.0, 0.0], "resultado")

    assert get(cache, "como solicitar férias", [0.95, 0.31]) == "resultado"
    assert get(cache, "como pedir reembolso", [0.0, 1.0]) is None


def test_similar_query_about_another_subject_is_refused() -> None:
    metrics = Metrics()
    cache = SemanticCache(InMemoryCacheBackend(), metrics=metrics)
    put(cache, "o que é o erro ERR-5042", [1.0, 0.0], "gateway")

    assert get(cache, "o que é o erro ERR-5048", [1.0, 0.0]) is None
    assert 'rag_cache_guard_rejections_total{kind="search"} 1.0' in metrics.render().decode()


def test_valid_neighbor_is_found_behind_a_refused_one() -> None:
    cache = SemanticCache(InMemoryCacheBackend(), threshold=0.9)
    put(cache, "prazo da CVE-2025-7712", [1.0, 0.0], "errado")
    put(cache, "qual o prazo da CVE-2025-8841", [0.99, 0.14], "certo")

    assert get(cache, "prazo da CVE-2025-8841", [1.0, 0.0]) == "certo"


def test_entries_are_isolated_by_kind_parameters_and_configuration() -> None:
    backend = InMemoryCacheBackend()
    cache = SemanticCache(backend, fingerprint="model-a")
    put(cache, "férias", [1.0], "resultado")

    assert get(cache, "férias", [1.0]) == "resultado"
    assert get(cache, "férias", [1.0], params={"top_k": 1}) is None
    assert cache.get("ask", "férias", [1.0], version=cache.version(), params=PARAMS) is None
    assert get(SemanticCache(backend, fingerprint="model-b"), "férias", [1.0]) is None


def test_result_computed_before_an_update_is_never_served_after_it() -> None:
    cache = SemanticCache(InMemoryCacheBackend())
    pinned = cache.version()  # A slow request starts...
    cache.invalidate()  # ...the corpus changes...
    put(cache, "férias", [1.0], "desatualizado", version=pinned)  # ...and only then it finishes.

    assert get(cache, "férias", [1.0]) is None


def test_memory_backend_expires_and_evicts_the_oldest_entries() -> None:
    backend = InMemoryCacheBackend(max_entries=2, ttl_seconds=1)
    for name in ("a", "b", "c"):
        backend.put(CacheEntry("scope", name, [1.0], name))
    assert {match.payload for match in backend.nearest("scope", [1.0], 5)} == {"b", "c"}

    time.sleep(1.05)
    assert backend.nearest("scope", [1.0], 5) == []


def test_unreachable_redis_means_cache_misses_without_repeated_timeouts() -> None:
    redis, metrics = UnreachableRedis(), Metrics()
    cache = SemanticCache(RedisCacheBackend(redis, vector_size=2), metrics=metrics)  # type: ignore[arg-type]

    for _ in range(5):
        put(cache, "férias", [1.0, 0.0], "resultado")
        assert get(cache, "férias", [1.0, 0.0]) is None

    assert redis.attempts == 1  # The circuit breaker skips the other nine.
    assert 'rag_dependency_errors_total{dependency="cache"} 1.0' in metrics.render().decode()
    assert not cache.healthcheck()


def refuse_connection() -> None:
    raise RedisConnectionError


def test_invalidation_missed_during_an_outage_runs_before_the_cache_is_used_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = InMemoryCacheBackend()
    cache = SemanticCache(backend)
    monkeypatch.setattr(cache._breaker, "_cooldown_seconds", 0.0)
    put(cache, "férias", [1.0], "desatualizado")

    with monkeypatch.context() as outage:
        outage.setattr(backend, "bump_version", refuse_connection)
        cache.invalidate()

    assert get(cache, "férias", [1.0]) is None


def test_failed_invalidation_is_not_hidden_by_a_simultaneous_one_that_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = InMemoryCacheBackend()
    cache = SemanticCache(backend)
    monkeypatch.setattr(cache._breaker, "_cooldown_seconds", 0.0)
    change_version = backend.bump_version

    def change_version_while_another_ingest_fails() -> None:
        change_version()
        cache.put(
            "search", "férias", [1.0], "desatualizado", version=backend.version(), params=PARAMS
        )
        monkeypatch.setattr(backend, "bump_version", refuse_connection)
        cache.invalidate()
        monkeypatch.setattr(backend, "bump_version", change_version)

    monkeypatch.setattr(backend, "bump_version", change_version_while_another_ingest_fails)
    cache.invalidate()

    assert get(cache, "férias", [1.0]) is None
