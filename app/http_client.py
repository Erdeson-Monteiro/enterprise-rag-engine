import time
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

import httpx

from app.resilience import DependencyError

T = TypeVar("T")

_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})
_RETRYABLE_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError)
_MAX_DELAY_SECONDS = 8.0


class ProviderClient:
    """Pooled HTTP client for model providers, with bounded retries on transient failures.

    Read timeouts are not retried: the provider may still be processing, and billing, the call.
    """

    def __init__(
        self,
        dependency: str,
        base_url: str,
        *,
        api_key: str | None = None,
        timeout: float = 20.0,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._dependency = dependency
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"} if api_key else None,
            timeout=timeout,
            transport=transport,
        )

    def post(self, path: str, payload: dict[str, Any], parse: Callable[[Any], T]) -> T:
        """Send a request and return `parse(body)`, turning any failure into DependencyError."""
        attempt = 0
        while True:
            try:
                response = self._client.post(path, json=payload)
                response.raise_for_status()
                return parse(response.json())
            except httpx.HTTPError as exc:
                if attempt >= self._max_retries or not _is_transient(exc):
                    raise DependencyError(self._dependency, _describe(exc)) from exc
                time.sleep(self._delay(attempt, exc))
                attempt += 1
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                raise DependencyError(self._dependency, "unexpected response format") from exc

    def stream_lines(self, path: str, payload: dict[str, Any]) -> Iterator[str]:
        """Yield non-empty response lines. Never retried: part of the answer may be out already."""
        try:
            with self._client.stream("POST", path, json=payload) as response:
                response.raise_for_status()
                yield from filter(None, response.iter_lines())
        except httpx.HTTPError as exc:
            raise DependencyError(self._dependency, _describe(exc)) from exc

    def close(self) -> None:
        self._client.close()

    def _delay(self, attempt: int, exc: httpx.HTTPError) -> float:
        delay = self._backoff_seconds * 2**attempt
        if isinstance(exc, httpx.HTTPStatusError):
            retry_after = exc.response.headers.get("Retry-After", "")
            if retry_after.isdigit():
                delay = max(delay, float(retry_after))
        return min(delay, _MAX_DELAY_SECONDS)


def _is_transient(exc: httpx.HTTPError) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUS
    return isinstance(exc, _RETRYABLE_ERRORS)


def _describe(exc: httpx.HTTPError) -> str:
    # Upstream bodies are left out on purpose, since they may echo prompts or credentials.
    if isinstance(exc, httpx.HTTPStatusError):
        return f"HTTP {exc.response.status_code}"
    return type(exc).__name__
