from collections.abc import Callable, Iterator
from contextlib import ExitStack
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from tests.doubles import offline_settings

ClientFactory = Callable[..., TestClient]


@pytest.fixture(autouse=True)
def _ignore_local_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


@pytest.fixture
def make_client() -> Iterator[ClientFactory]:
    """Start applications with the given components and stop them after the test."""
    with ExitStack() as running:

        def factory(settings: Settings | None = None, **components: Any) -> TestClient:
            app = create_app(settings or offline_settings(), **components)
            return running.enter_context(TestClient(app, raise_server_exceptions=False))

        yield factory


@pytest.fixture
def client(make_client: ClientFactory) -> TestClient:
    return make_client()
