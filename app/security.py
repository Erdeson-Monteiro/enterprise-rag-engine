import hmac
import re
import time
from collections import deque
from collections.abc import Callable
from threading import RLock
from uuid import uuid4

from fastapi import Header, HTTPException, status

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def sanitize_request_id(raw_value: str | None) -> str:
    """Accept safe client-provided request IDs or mint a fresh UUID4 to prevent log injection."""
    if raw_value and _REQUEST_ID_RE.match(raw_value):
        return raw_value
    return str(uuid4())


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding-window rate limiter."""

    def __init__(self, requests_per_minute: int = 120, window_seconds: float = 60.0) -> None:
        self.limit = requests_per_minute
        self.window_seconds = window_seconds
        self._buckets: dict[str, deque[float]] = {}
        self._lock = RLock()

    def allow(self, client_key: str) -> tuple[bool, int, int]:
        """Check request quota and return (allowed, remaining, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._buckets.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()

            if len(bucket) >= self.limit:
                retry_after = max(1, int(self.window_seconds - (now - bucket[0])) + 1)
                return False, 0, retry_after

            bucket.append(now)
            remaining = max(0, self.limit - len(bucket))
            return True, remaining, 0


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
