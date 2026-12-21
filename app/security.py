import hmac
import re
import time
from collections import deque
from collections.abc import Callable
from threading import RLock
from typing import Any, Protocol
from uuid import uuid4

from fastapi import Header, HTTPException, Request, status
from redis import Redis

from app.config import Settings

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def sanitize_request_id(raw_value: str | None) -> str:
    """Accept safe client-provided request IDs or mint a fresh UUID4 to prevent log injection."""
    if raw_value and _REQUEST_ID_RE.match(raw_value):
        return raw_value
    return str(uuid4())


def extract_client_ip(request: Request, *, trust_proxy_headers: bool = False) -> str:
    """Resolve client IP with optional X-Forwarded-For support behind reverse proxies."""
    if trust_proxy_headers:
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            first_hop = forwarded.split(",")[0].strip()
            if first_hop:
                return first_hop
        real_ip = request.headers.get("X-Real-IP")
        if real_ip and real_ip.strip():
            return real_ip.strip()
    return request.client.host if request.client else "unknown"


class RateLimiter(Protocol):
    @property
    def limit(self) -> int: ...

    def allow(self, client_key: str) -> tuple[bool, int, int]: ...

    def healthcheck(self) -> bool: ...

    def close(self) -> None: ...


class InMemoryRateLimiter:
    """Thread-safe sliding-window rate limiter with idle-bucket eviction (bounded memory)."""

    def __init__(
        self,
        requests_per_minute: int = 120,
        window_seconds: float = 60.0,
        max_clients: int = 10_000,
    ) -> None:
        self._limit = requests_per_minute
        self.window_seconds = window_seconds
        self._max_clients = max_clients
        self._buckets: dict[str, deque[float]] = {}
        self._lock = RLock()
        self._ops = 0

    @property
    def limit(self) -> int:
        return self._limit

    def allow(self, client_key: str) -> tuple[bool, int, int]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            self._ops += 1
            if self._ops % 128 == 0 or len(self._buckets) > self._max_clients:
                self._prune_idle_buckets(cutoff)

            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self._limit:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, 0, retry_after

            bucket.append(now)
            remaining = max(0, self._limit - len(bucket))
            return True, remaining, 0

    def _prune_idle_buckets(self, cutoff: float) -> None:
        stale = [key for key, bucket in self._buckets.items() if not bucket or bucket[-1] <= cutoff]
        for key in stale:
            self._buckets.pop(key, None)

    def healthcheck(self) -> bool:
        return True

    def close(self) -> None:
        return None


class RedisRateLimiter:
    """Distributed Redis sorted-set sliding-window rate limiter safe across workers/replicas."""

    def __init__(
        self,
        host: str = "localhost",
        port: int = 6379,
        db: int = 0,
        password: str | None = None,
        requests_per_minute: int = 120,
        window_seconds: float = 60.0,
        namespace: str = "rag:rl",
        client: Any | None = None,
    ) -> None:
        self._limit = requests_per_minute
        self.window_seconds = window_seconds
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

    @property
    def limit(self) -> int:
        return self._limit

    def allow(self, client_key: str) -> tuple[bool, int, int]:
        now_ms = int(time.time() * 1000)
        window_ms = int(self.window_seconds * 1000)
        cutoff_ms = now_ms - window_ms
        redis_key = f"{self._namespace}:{client_key}"
        member = f"{now_ms}:{uuid4().hex[:8]}"

        pipe = self._client.pipeline(transaction=True)
        pipe.zremrangebyscore(redis_key, 0, cutoff_ms)
        pipe.zcard(redis_key)
        _, current_count = pipe.execute()

        if int(current_count) >= self._limit:
            oldest = self._client.zrange(redis_key, 0, 0, withscores=True)
            if isinstance(oldest, list) and oldest:
                oldest_ms = int(oldest[0][1])
                retry_after = max(1, int((window_ms - (now_ms - oldest_ms)) / 1000) + 1)
            else:
                retry_after = 1
            return False, 0, retry_after

        write_pipe = self._client.pipeline(transaction=True)
        write_pipe.zadd(redis_key, {member: now_ms})
        write_pipe.pexpire(redis_key, window_ms + 1000)
        write_pipe.execute()

        remaining = max(0, self._limit - int(current_count) - 1)
        return True, remaining, 0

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


def build_rate_limiter(settings: Settings) -> RateLimiter:
    if settings.rate_limit_backend == "redis":
        return RedisRateLimiter(
            host=settings.redis_host,
            port=settings.redis_port,
            db=settings.redis_db,
            password=settings.redis_password,
            requests_per_minute=settings.rate_limit_requests_per_minute,
        )
    return InMemoryRateLimiter(requests_per_minute=settings.rate_limit_requests_per_minute)


def build_api_key_dependency(expected_api_key: str | None) -> Callable[[str | None], None]:
    """Return a FastAPI dependency enforcing X-API-Key when configured."""

    def verify_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> None:
        if not expected_api_key:
            return
        if not x_api_key or not hmac.compare_digest(x_api_key, expected_api_key):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing API key.",
            )

    return verify_api_key
