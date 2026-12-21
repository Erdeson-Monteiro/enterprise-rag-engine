from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Enterprise RAG Engine"
    app_version: str = "1.0.0"
    app_env: str = "development"
    log_level: str = "INFO"

    # CORS, Proxy & Security
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )
    api_key: str | None = None
    trust_proxy_headers: bool = False
    rate_limit_backend: Literal["memory", "redis"] = "memory"
    rate_limit_requests_per_minute: int = Field(default=120, ge=1, le=100_000)

    # Storage & Cache Backends
    vector_store_backend: Literal["memory", "qdrant"] = "memory"
    cache_backend: Literal["memory", "redis"] = "memory"

    # ML Providers (FastEmbed ONNX neural models by default; lexical baselines for fast unit tests)
    embedding_provider: Literal["fastembed", "lexical_hash", "openai", "ollama"] = "fastembed"
    sparse_provider: Literal["fastembed_bm25", "lexical_tf"] = "fastembed_bm25"
    reranker_provider: Literal["fastembed", "lexical", "none"] = "fastembed"
    llm_provider: Literal["extractive", "openai", "ollama"] = "extractive"

    # FastEmbed local ONNX models (multilingual PT-BR support, zero API keys required)
    fastembed_dense_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    fastembed_sparse_model: str = "Qdrant/bm25"
    fastembed_bm25_language: str = "portuguese"
    fastembed_reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"
    fastembed_cache_dir: str | None = None
    vector_size: int = Field(default=384, ge=8, le=4096)

    # OpenAI / OpenAI-compatible provider
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    # Ollama local provider
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_chat_model: str = "llama3.2"
    provider_timeout_seconds: float = Field(default=20.0, ge=1.0, le=120.0)

    # Qdrant
    qdrant_host: str = "localhost"
    qdrant_port: int = Field(default=6333, ge=1, le=65535)
    qdrant_collection: str = "enterprise_documents"
    qdrant_api_key: str | None = None

    # Redis Stack (RediSearch HNSW vector cache + distributed rate limiting)
    redis_host: str = "localhost"
    redis_port: int = Field(default=6379, ge=1, le=65535)
    redis_db: int = Field(default=0, ge=0, le=15)
    redis_password: str | None = None

    # Retrieval & Chunking
    fusion_strategy: Literal["rrf", "weighted"] = "rrf"
    hybrid_vector_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    hybrid_lexical_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    chunk_size: int = Field(default=500, ge=50, le=8000)
    chunk_overlap: int = Field(default=80, ge=0, le=2000)
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)

    # Semantic Cache
    semantic_cache_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    semantic_cache_max_entries: int = Field(default=1000, ge=1, le=100_000)
    semantic_cache_ttl_seconds: int = Field(default=3600, ge=1, le=604_800)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator(
        "api_key",
        "openai_api_key",
        "qdrant_api_key",
        "redis_password",
        "fastembed_cache_dir",
        mode="before",
    )
    @classmethod
    def empty_secret_to_none(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
