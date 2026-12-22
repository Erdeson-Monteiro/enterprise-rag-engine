import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import fakeredis
import pytest
from fastapi import Request

from app.observability import Metrics
from app.security import (
    InMemoryRateLimiter,
    RedisRateLimiter,
    extract_client_ip,
    sanitize_request_id,
)
from tests.doubles import UnreachableRedis


def make_request(*forwarded_for: str) -> Request:
    headers = [(b"x-forwarded-for", value.encode()) for value in forwarded_for]
    return Request({"type": "http", "headers": headers, "client": ("10.0.0.9", 1234)})


@pytest.mark.parametrize(
    ("forwarded_for", "hops", "expected"),
    [
        (["203.0.113.7"], 0, "10.0.0.9"),  # Headers are ignored unless a proxy is trusted.
        ([], 1, "10.0.0.9"),
        (["203.0.113.7"], 1, "203.0.113.7"),
        (["1.1.1.1, 203.0.113.7"], 1, "203.0.113.7"),  # The client forged the first entry.
        (["1.1.1.1", "203.0.113.7"], 1, "203.0.113.7"),  # The same, in two headers.
        (["1.1.1.1, 203.0.113.7, 10.0.0.1"], 2, "203.0.113.7"),
        (["203.0.113.7"], 2, "10.0.0.9"),  # Fewer hops than configured: do not trust it.
        (["203.0.113.7:5555"], 1, "203.0.113.7"),
        (["2001:DB8::1"], 1, "2001:db8::1"),
        (["not-an-ip"], 1, "10.0.0.9"),
    ],
)
def test_client_ip_comes_from_the_trusted_side_of_the_header(
    forwarded_for: list[str], hops: int, expected: str
) -> None:
    assert extract_client_ip(make_request(*forwarded_for), trusted_hops=hops) == expected


def test_request_id_is_kept_only_when_safe_to_log() -> None:
    assert sanitize_request_id("trace-abc_123") == "trace-abc_123"
    for unsafe in (None, "", "has space", "line\nbreak", "x" * 65):
        assert len(sanitize_request_id(unsafe)) == 36


@pytest.fixture(params=["memory", "redis"])
def limiter(request: pytest.FixtureRequest) -> Any:
    if request.param == "memory":
        return InMemoryRateLimiter(3, window_seconds=0.3)
    return RedisRateLimiter(fakeredis.FakeRedis(), requests_per_minute=3, window_seconds=0.3)


def test_limiter_blocks_over_the_limit_and_recovers_after_the_window(limiter: Any) -> None:
    assert [limiter.allow("a").remaining for _ in range(3)] == [2, 1, 0]

    blocked = limiter.allow("a")
    assert not blocked.allowed
    assert blocked.retry_after == 1
    assert limiter.allow("b").allowed

    time.sleep(0.35)
    assert limiter.allow("a").allowed


def test_limiter_never_exceeds_the_limit_under_concurrency() -> None:
    server = fakeredis.FakeServer()
    limiters = [
        RedisRateLimiter(fakeredis.FakeRedis(server=server), requests_per_minute=10)
        for _ in range(4)  # Four replicas sharing the same Redis.
    ]

    with ThreadPoolExecutor(16) as pool:
        decisions = list(pool.map(lambda i: limiters[i % 4].allow("a"), range(80)))

    assert sum(decision.allowed for decision in decisions) == 10


def test_limiter_still_limits_while_redis_is_unreachable() -> None:
    redis, metrics = UnreachableRedis(), Metrics()
    limiter = RedisRateLimiter(redis, requests_per_minute=2, metrics=metrics)  # type: ignore[arg-type]

    assert [limiter.allow("a").allowed for _ in range(4)] == [True, True, False, False]
    assert redis.attempts <= 5  # A single request reached Redis; the breaker skipped the rest.
    assert "rag_dependency_errors_total" in metrics.render().decode()
    assert not limiter.healthcheck()


def test_memory_limiter_tracks_a_bounded_number_of_clients() -> None:
    limiter = InMemoryRateLimiter(1, max_clients=100)

    for i in range(1000):
        limiter.allow(f"client-{i}")

    assert len(limiter._buckets) <= 100
    assert not limiter.allow("client-999").allowed
