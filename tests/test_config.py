from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings
from tests.doubles import offline_settings

ENV_EXAMPLE = Path(__file__).parents[1] / ".env.example"


def test_env_example_is_a_valid_configuration() -> None:
    settings = Settings(_env_file=ENV_EXAMPLE)

    assert settings.cors_origins == ["http://localhost:3000", "http://localhost:5173"]
    assert settings.api_key is None


def test_env_example_documents_every_setting_with_its_default() -> None:
    documented = {
        line.split("=")[0].lstrip("# ").lower()
        for line in ENV_EXAMPLE.read_text().splitlines()
        if "=" in line
    }

    assert documented >= set(Settings.model_fields)
    assert Settings(_env_file=ENV_EXAMPLE) == Settings(_env_file=None)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("https://a.com, https://b.com", ["https://a.com", "https://b.com"]),
        ('["https://a.com"]', ["https://a.com"]),
        ("", []),
    ],
)
def test_lists_accept_comma_separated_and_json_values(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: list[str]
) -> None:
    monkeypatch.setenv("CORS_ORIGINS", raw)

    assert Settings(_env_file=None).cors_origins == expected


def test_production_requires_an_api_key_or_an_explicit_opt_out() -> None:
    with pytest.raises(ValidationError, match="API_KEY is required"):
        offline_settings(app_env="production")

    assert offline_settings(app_env="production", api_key="secret").api_key is not None
    assert offline_settings(app_env="production", allow_anonymous=True).api_key is None


def test_unknown_environment_name_is_refused() -> None:
    # "prod" must not silently skip the production checks.
    with pytest.raises(ValidationError, match="app_env"):
        offline_settings(app_env="prod")


def test_overlap_is_limited_to_half_of_the_chunk() -> None:
    assert offline_settings(chunk_size=100, chunk_overlap=50).chunk_overlap == 50
    with pytest.raises(ValidationError, match="CHUNK_OVERLAP"):
        offline_settings(chunk_size=100, chunk_overlap=51)


def test_secrets_do_not_leak_when_settings_are_printed() -> None:
    settings = offline_settings(api_key="super-secret", redis_password="super-secret")

    assert "super-secret" not in repr(settings)
