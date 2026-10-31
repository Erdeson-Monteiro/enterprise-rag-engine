from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    openai_api_key: str | None = None
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "enterprise_documents"
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0
    semantic_cache_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    vector_size: int = Field(default=384, ge=8)

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
