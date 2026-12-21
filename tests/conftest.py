from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


@pytest.fixture
def settings() -> Settings:
    return Settings(
        app_env="test",
        vector_store_backend="memory",
        cache_backend="memory",
        rate_limit_backend="memory",
        embedding_provider="lexical_hash",
        sparse_provider="lexical_tf",
        reranker_provider="lexical",
        llm_provider="extractive",
        rate_limit_requests_per_minute=1000,
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    with TestClient(create_app(settings=settings)) as test_client:
        yield test_client
