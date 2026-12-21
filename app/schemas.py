from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Document(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "id": "policy-mfa-1",
                "text": (
                    "A política de segurança corporativa exige autenticação multifator (MFA) "
                    "em todos os sistemas críticos."
                ),
                "metadata": {"source": "security", "department": "it"},
            }
        },
    )

    id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=1, max_length=100_000)
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("id", "text")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > 32:
            raise ValueError("metadata cannot exceed 32 keys")
        return {k.strip(): v.strip() for k, v in value.items() if k.strip()}


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[Document] = Field(min_length=1, max_length=250)
    chunk: bool = Field(
        default=False,
        description="Split long documents into sentence-aware overlapping chunks before indexing.",
    )


class IngestResponse(BaseModel):
    ingested: int
    chunks_created: int
    total_documents: int


class DocumentResponse(BaseModel):
    id: str
    text: str
    metadata: dict[str, str]


class DeleteDocumentResponse(BaseModel):
    id: str
    deleted: bool
    deleted_chunks: int
    total_documents: int


class SearchRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "query": "como solicitar descanso anual remunerado",
                "top_k": 5,
                "mode": "hybrid",
                "filters": {"department": "hr"},
                "use_reranker": True,
            }
        },
    )

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=100)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    filters: dict[str, str] | None = Field(
        default=None,
        description="Exact-match metadata filters applied to both dense and sparse retrieval.",
    )
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    use_reranker: bool = True

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value

    @field_validator("filters")
    @classmethod
    def clean_filters(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return None
        cleaned = {k.strip(): v.strip() for k, v in value.items() if k.strip() and v.strip()}
        return cleaned or None


class ScoreBreakdown(BaseModel):
    vector: float
    lexical: float
    fused: float
    rerank: float | None = None


class SearchResult(BaseModel):
    id: str
    text: str
    score: float
    metadata: dict[str, str]
    scores: ScoreBreakdown | None = None


class SearchResponse(BaseModel):
    results: list[SearchResult]
    cache_hit: bool = False
    latency_ms: float = 0.0


class AskRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "query": "Qual é a política de autenticação para sistemas críticos?",
                "top_k": 3,
                "filters": {"department": "security"},
            }
        },
    )

    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=3, ge=1, le=20)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    filters: dict[str, str] | None = None
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)
    use_reranker: bool = True

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("query must not be blank")
        return value

    @field_validator("filters")
    @classmethod
    def clean_filters(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return None
        cleaned = {k.strip(): v.strip() for k, v in value.items() if k.strip() and v.strip()}
        return cleaned or None


class Citation(BaseModel):
    index: int
    document_id: str
    score: float
    metadata: dict[str, str]


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    sources: list[SearchResult]
    cache_hit: bool = False
    llm_called: bool = True
    provider: str
    latency_ms: float = 0.0


class CacheClearResponse(BaseModel):
    cleared: bool


class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    indexed_documents: int
    backends: dict[str, str]
    dependencies: dict[str, bool]
