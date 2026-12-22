import json
from functools import lru_cache
from typing import Annotated, Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# NoDecode hands the raw string to our validator. Without it pydantic-settings insists on JSON
# and a plain "http://a,http://b" value stops the application from starting.
CommaSeparated = Annotated[list[str], NoDecode]


class Settings(BaseSettings):
    app_name: str = "Enterprise RAG Engine"
    app_env: Literal["development", "test", "staging", "production"] = "development"
    log_level: str = "INFO"

    # Security & proxy
    api_key: SecretStr | None = None
    allow_anonymous: bool = False
    cors_origins: CommaSeparated = Field(
        default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"]
    )
    trust_proxy_headers: bool = False
    trusted_proxy_hops: int = Field(default=1, ge=1, le=10)
    rate_limit_backend: Literal["memory", "redis"] = "memory"
    rate_limit_requests_per_minute: int = Field(default=120, ge=1, le=100_000)
    max_request_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=200 * 1024 * 1024)
    max_upload_bytes: int = Field(default=5 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)

    # Storage & cache backends
    vector_store_backend: Literal["memory", "qdrant"] = "memory"
    cache_backend: Literal["memory", "redis", "none"] = "memory"

    # Model providers. The lexical ones need no download and exist for tests and smoke runs.
    embedding_provider: Literal["fastembed", "lexical_hash", "openai", "ollama"] = "fastembed"
    sparse_provider: Literal["fastembed_bm25", "lexical_tf"] = "fastembed_bm25"
    reranker_provider: Literal["fastembed", "lexical", "none"] = "fastembed"
    llm_provider: Literal["extractive", "openai", "ollama"] = "extractive"

    # FastEmbed local ONNX models
    fastembed_dense_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    fastembed_sparse_model: str = "Qdrant/bm25"
    fastembed_bm25_language: str = "portuguese"
    fastembed_reranker_model: str = "BAAI/bge-reranker-v2-m3-int8"
    fastembed_cache_dir: str | None = None
    vector_size: int = Field(default=384, ge=8, le=4096)

    # OpenAI-compatible provider
    openai_api_key: SecretStr | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_embedding_model: str = "text-embedding-3-small"
    openai_chat_model: str = "gpt-4o-mini"

    # Ollama provider
    ollama_base_url: str = "http://localhost:11434"
    ollama_embedding_model: str = "nomic-embed-text"
    ollama_chat_model: str = "llama3.2"

    # Shared by the HTTP providers above
    llm_temperature: float | None = Field(default=0.1, ge=0.0, le=2.0)
    provider_timeout_seconds: float = Field(default=20.0, ge=1.0, le=300.0)
    provider_max_retries: int = Field(default=2, ge=0, le=5)

    # Qdrant (QDRANT_URL wins over host/port and is the way to use HTTPS)
    qdrant_url: str | None = None
    qdrant_host: str = "localhost"
    qdrant_port: int = Field(default=6333, ge=1, le=65535)
    qdrant_collection: str = "enterprise_documents"
    qdrant_api_key: SecretStr | None = None
    qdrant_metadata_indexes: CommaSeparated = Field(default_factory=list)

    # Redis (REDIS_URL wins over the individual fields and is the way to use TLS)
    redis_url: SecretStr | None = None
    redis_host: str = "localhost"
    redis_port: int = Field(default=6379, ge=1, le=65535)
    redis_db: int = Field(default=0, ge=0, le=15)
    redis_password: SecretStr | None = None

    # Retrieval, reranking & chunking
    fusion_strategy: Literal["rrf", "weighted"] = "rrf"
    hybrid_vector_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    hybrid_lexical_weight: float = Field(default=0.35, ge=0.0, le=1.0)
    rrf_k: int = Field(default=60, ge=1, le=1000)
    rerank_candidates: int = Field(default=20, ge=1, le=200)
    ask_min_score: float = Field(default=0.01, ge=0.0, le=1.0)
    chunk_size: int = Field(default=400, ge=50, le=8000)
    chunk_overlap: int = Field(default=60, ge=0, le=2000)

    # Semantic cache
    semantic_cache_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    semantic_cache_max_entries: int = Field(default=1000, ge=1, le=100_000)
    semantic_cache_ttl_seconds: int = Field(default=3600, ge=1, le=604_800)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("cors_origins", "qdrant_metadata_indexes", mode="before")
    @classmethod
    def split_comma_separated(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        if value.lstrip().startswith("["):
            return json.loads(value)
        return [item.strip() for item in value.split(",") if item.strip()]

    @field_validator(
        "api_key",
        "openai_api_key",
        "qdrant_api_key",
        "qdrant_url",
        "redis_url",
        "redis_password",
        "fastembed_cache_dir",
        "llm_temperature",
        mode="before",
    )
    @classmethod
    def blank_to_none(cls, value: Any) -> Any:
        return None if isinstance(value, str) and not value.strip() else value

    @model_validator(mode="after")
    def check_consistency(self) -> "Settings":
        if self.app_env == "production" and self.api_key is None and not self.allow_anonymous:
            raise ValueError(
                "API_KEY is required when APP_ENV=production. Set ALLOW_ANONYMOUS=true only if "
                "another layer (gateway, service mesh) already authenticates every request."
            )
        if self.chunk_overlap > self.chunk_size // 2:
            raise ValueError("CHUNK_OVERLAP cannot exceed half of CHUNK_SIZE")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
