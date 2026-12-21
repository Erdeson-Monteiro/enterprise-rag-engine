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
        embedding_provider="hash",
        llm_provider="extractive",
        rate_limit_requests_per_minute=1000,
    )


@pytest.fixture
def client(settings: Settings) -> TestClient:
    return TestClient(create_app(settings=settings))
