"""Test doubles shared by the suite."""

from collections.abc import Callable, Iterator
from functools import partial
from typing import Any

import httpx
from qdrant_client import QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException
from redis.exceptions import ConnectionError as RedisConnectionError

from app.config import Settings
from app.http_client import ProviderClient
from app.resilience import DependencyError
from app.schemas import ScoreBreakdown, SearchResult


def offline_settings(**overrides: Any) -> Settings:
    """Settings that need no network, no model download and no local .env file."""
    values: dict[str, Any] = {
        "app_env": "test",
        "embedding_provider": "lexical_hash",
        "sparse_provider": "lexical_tf",
        "reranker_provider": "lexical",
        "rate_limit_requests_per_minute": 1000,
    }
    return Settings(_env_file=None, **(values | overrides))


def make_result(document_id: str, text: str = "texto", score: float = 0.9) -> SearchResult:
    return SearchResult(
        id=document_id, text=text, score=score, metadata={}, scores=ScoreBreakdown(fused=score)
    )


class FlakyQdrant:
    """Embedded Qdrant that can fail like a remote server, fully or per operation."""

    def __init__(self) -> None:
        self.down = False
        self.broken_operations: set[str] = set()
        self.slow_operations: set[str] = set()  # They time out and only take effect later.
        self._unfinished: list[Callable[[], Any]] = []
        self.error: Exception = ResponseHandlingException(httpx.ConnectError("refused"))
        self._client = QdrantClient(location=":memory:")

    def finish_slow_operations(self) -> None:
        self.slow_operations.clear()
        while self._unfinished:
            self._unfinished.pop(0)()

    def __getattr__(self, name: str) -> Any:
        method = getattr(self._client, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            if name != "close" and (self.down or name in self.broken_operations):
                raise self.error
            if name in self.slow_operations:
                self._unfinished.append(partial(method, *args, **kwargs))
                raise self.error
            return method(*args, **kwargs)

        return call


class UnreachableRedis:
    """Redis client whose every command fails, counting the attempts."""

    def __init__(self) -> None:
        self.attempts = 0

    def __getattr__(self, name: str) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            if name == "close":
                return None
            if name == "pipeline":
                return self
            self.attempts += 1
            raise RedisConnectionError("connection refused")

        return call


class ScriptedLLM:
    """External LLM that answers with fixed tokens and can fail before or during the answer."""

    name = "scripted"
    is_external = True

    def __init__(self, tokens: tuple[str, ...] = ("Resposta ", "[1]."), fail_after: int = -1):
        self.calls = 0
        self.tokens = tokens
        self.fail_after = fail_after

    def generate(self, query: str, sources: list[SearchResult]) -> str:
        return "".join(self.stream(query, sources))

    def stream(self, query: str, sources: list[SearchResult]) -> Iterator[str]:
        self.calls += 1
        for position, token in enumerate(self.tokens):
            if position == self.fail_after:
                raise DependencyError("llm", "HTTP 500")
            yield token


def provider_client(
    handler: Callable[[httpx.Request], httpx.Response], *, max_retries: int = 2
) -> ProviderClient:
    """HTTP client of a model provider answered by `handler` instead of the network."""
    return ProviderClient(
        "llm",
        "http://provider.test/v1",
        api_key="test-key",
        max_retries=max_retries,
        backoff_seconds=0,
        transport=httpx.MockTransport(handler),
    )
