import hmac
import logging
import math
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from ipaddress import ip_address
from threading import RLock
from typing import Protocol
from uuid import uuid4

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader
from pydantic import SecretStr
from redis import Redis
from redis.exceptions import RedisError

from app.config import Settings
from app.observability import Metrics
from app.redis_client import build_redis_client
from app.resilience import CircuitBreaker

logger = logging.getLogger(__name__)

_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")
_IPV4_WITH_PORT_RE = re.compile(r"([0-9.]+):\d+")


def sanitize_request_id(raw_value: str | None) -> str:
    """Accept a safe client-provided id or mint a new one, so it can go straight into logs."""
    if raw_value and _REQUEST_ID_RE.fullmatch(raw_value):
        return raw_value
    return str(uuid4())


def extract_client_ip(request: Request, *, trusted_hops: int = 0) -> str:
    """Resolve the client address behind `trusted_hops` reverse proxies.

    Each proxy appends the address it saw to X-Forwarded-For, so only the last `trusted_hops`
    entries are reliable. Everything to their left was sent by the client and can be forged to
    get a fresh rate limit on every request.
    """
    peer = request.client.host if request.client else "unknown"
    if trusted_hops == 0:
        return peer
    hops = ",".join(request.headers.getlist("X-Forwarded-For")).split(",")
    if len(hops) < trusted_hops:
        return peer
    candidate = _IPV4_WITH_PORT_RE.sub(r"\1", hops[-trusted_hops].strip())
    try:
        return str(ip_address(candidate))
    except ValueError:
        return peer


def build_api_key_dependency(expected: SecretStr | None) -> Callable[[str | None], None]:
    """Return a dependency that enforces X-API-Key when a key is configured."""
    scheme = APIKeyHeader(name="X-API-Key", auto_error=False)

    def verify_api_key(provided: str | None = Security(scheme)) -> None:
        if expected is None:
            return
        # Compared as bytes because compare_digest rejects non-ASCII strings.
        if not hmac.compare_digest((provided or "").encode(), expected.get_secret_value().encode()):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key.")

    return verify_api_key


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    remaining: int = 0
    retry_after: int = 0


class RateLimiter(Protocol):
    @property
    def limit(self) -> int: ...

    def allow(self, client_key: str) -> RateLimitDecision: ...

    def healthcheck(self) -> bool: ...

    def close(self) -> None: ...


class InMemoryRateLimiter:
    """Sliding-window limiter local to this process, with bounded memory."""

    def __init__(
        self,
        requests_per_minute: int = 120,
        window_seconds: float = 60.0,
        max_clients: int = 10_000,
    ) -> None:
        self._limit = requests_per_minute
        self._window_seconds = window_seconds
        self._max_clients = max_clients
        self._buckets: dict[str, deque[float]] = {}
        self._lock = RLock()

    @property
    def limit(self) -> int:
        return self._limit

    def allow(self, client_key: str) -> RateLimitDecision:
        now = time.monotonic()
        cutoff = now - self._window_seconds
        with self._lock:
            if client_key not in self._buckets and len(self._buckets) >= self._max_clients:
                self._evict(cutoff)
            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self._limit:
                retry_after = math.ceil(self._window_seconds - (now - bucket[0]))
                return RateLimitDecision(allowed=False, retry_after=max(1, retry_after))
            bucket.append(now)
            return RateLimitDecision(allowed=True, remaining=self._limit - len(bucket))

    def healthcheck(self) -> bool:
        return True

    def close(self) -> None:
        return None

    def _evict(self, cutoff: float) -> None:
        """Drop idle clients, or the oldest tracked ones when every client is active."""
        for key in [key for key, bucket in self._buckets.items() if bucket[-1] <= cutoff]:
            del self._buckets[key]
        while len(self._buckets) >= self._max_clients:
            del self._buckets[next(iter(self._buckets))]


class RedisRateLimiter:
    """Sliding-window limiter shared by every replica through a Redis sorted set.

    While Redis is unreachable it falls back to a local window. Requests keep flowing and each
    replica still enforces the limit on its own.
    """

    def __init__(
        self,
        client: Redis,
        *,
        requests_per_minute: int = 120,
        window_seconds: float = 60.0,
        namespace: str = "rag:rate",
        metrics: Metrics | None = None,
    ) -> None:
        self._client = client
        self._limit = requests_per_minute
        self._window_seconds = window_seconds
        self._namespace = namespace
        self._metrics = metrics or Metrics()
        self._breaker = CircuitBreaker()
        self._fallback = InMemoryRateLimiter(requests_per_minute, window_seconds)

    @property
    def limit(self) -> int:
        return self._limit

    def allow(self, client_key: str) -> RateLimitDecision:
        if not self._breaker.is_open:
            try:
                return self._allow(client_key)
            except RedisError as exc:
                self._breaker.trip()
                self._metrics.dependency_errors.labels(dependency="rate_limiter").inc()
                logger.warning("rate_limiter_degraded", extra={"error": type(exc).__name__})
        return self._fallback.allow(client_key)

    def _allow(self, client_key: str) -> RateLimitDecision:
        now_ms = time.time_ns() // 1_000_000
        window_ms = int(self._window_seconds * 1000)
        key = f"{self._namespace}:{client_key}"
        member = f"{now_ms}:{uuid4().hex}"

        # Each request registers itself and reads its position in a single transaction. Reading
        # the count first and adding afterwards would let concurrent requests exceed the limit.
        pipe = self._client.pipeline(transaction=True)
        pipe.zremrangebyscore(key, 0, now_ms - window_ms)
        pipe.zadd(key, {member: now_ms})
        pipe.zcard(key)
        pipe.zrange(key, 0, 0, withscores=True)
        pipe.pexpire(key, window_ms)
        _, _, count, oldest, _ = pipe.execute()
        if count <= self._limit:
            return RateLimitDecision(allowed=True, remaining=self._limit - count)

        self._client.zrem(key, member)
        retry_after = math.ceil((oldest[0][1] + window_ms - now_ms) / 1000)
        return RateLimitDecision(allowed=False, retry_after=max(1, retry_after))

    def healthcheck(self) -> bool:
        try:
            return bool(self._client.ping())
        except RedisError:
            return False

    def close(self) -> None:
        self._client.close()


def build_rate_limiter(settings: Settings, metrics: Metrics) -> RateLimiter:
    limit = settings.rate_limit_requests_per_minute
    if settings.rate_limit_backend == "redis":
        return RedisRateLimiter(
            build_redis_client(settings), requests_per_minute=limit, metrics=metrics
        )
    return InMemoryRateLimiter(limit)
