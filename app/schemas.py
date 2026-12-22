import re
from collections import Counter
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Ingestion is synchronous, so a request is limited to what gets embedded before clients time out.
MAX_INGEST_CHARS = 500_000
MAX_METADATA_KEYS = 32
CHUNK_METADATA_KEYS = frozenset({"parent_id", "chunk_index", "total_chunks"})

_CHUNK_ID_RE = re.compile(r":chunk-\d+$")
_METADATA_KEY_RE = re.compile(r'^[^"\\\x00-\x1f]{1,64}$')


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
    text: str = Field(min_length=1, max_length=MAX_INGEST_CHARS)
    metadata: dict[str, str] = Field(default_factory=dict)

    @field_validator("id", "text")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("id")
    @classmethod
    def reject_reserved_ids(cls, value: str) -> str:
        if _CHUNK_ID_RE.search(value):
            raise ValueError("ids ending in ':chunk-<n>' are reserved for generated chunks")
        return value

    @field_validator("metadata")
    @classmethod
    def validate_metadata(cls, value: dict[str, str]) -> dict[str, str]:
        if len(value) > MAX_METADATA_KEYS:
            raise ValueError(f"metadata cannot exceed {MAX_METADATA_KEYS} keys")
        cleaned = {key.strip(): item.strip() for key, item in value.items() if key.strip()}
        if reserved := sorted(CHUNK_METADATA_KEYS & cleaned.keys()):
            raise ValueError(f"metadata keys reserved for generated chunks: {reserved}")
        for key, item in cleaned.items():
            if not _METADATA_KEY_RE.match(key):
                raise ValueError(
                    "metadata keys must have at most 64 characters and no quotes or backslashes"
                )
            if len(item) > 1000:
                raise ValueError(f"metadata value for '{key}' exceeds 1000 characters")
        return cleaned


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    documents: list[Document] = Field(min_length=1, max_length=250)
    chunk: bool = Field(
        default=True,
        description=(
            "Split documents longer than CHUNK_SIZE. Disable only for texts that fit the embedding "
            "model, which ignores whatever exceeds its input size."
        ),
    )

    @model_validator(mode="after")
    def validate_batch(self) -> "IngestRequest":
        repeated = [key for key, n in Counter(doc.id for doc in self.documents).items() if n > 1]
        if repeated:
            raise ValueError(f"duplicate document ids in the same request: {repeated[:5]}")
        if sum(len(doc.text) for doc in self.documents) > MAX_INGEST_CHARS:
            raise ValueError(f"a request cannot exceed {MAX_INGEST_CHARS} characters of text")
        return self


class IngestResponse(BaseModel):
    ingested: int = Field(description="Documents received in this request.")
    chunks_created: int = Field(description="Chunks written for those documents.")
    total_chunks: int = Field(description="Chunks now stored in the collection.")


class ChunkResponse(BaseModel):
    id: str
    text: str


class DocumentResponse(BaseModel):
    id: str
    metadata: dict[str, str]
    chunks: list[ChunkResponse]


class DeleteDocumentResponse(BaseModel):
    id: str
    deleted_chunks: int
    total_chunks: int


class RetrievalRequest(BaseModel):
    """Parameters shared by /search and /ask."""

    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    filters: dict[str, str] | None = Field(
        default=None,
        max_length=MAX_METADATA_KEYS,
        description="Exact-match metadata filters. All of them must match.",
    )
    use_reranker: bool = True

    @field_validator("query")
    @classmethod
    def strip_query(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("filters")
    @classmethod
    def clean_filters(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        cleaned = {key.strip(): item.strip() for key, item in (value or {}).items()}
        if not all(_METADATA_KEY_RE.match(key) for key in cleaned):
            raise ValueError("invalid filter key")
        return cleaned or None


class SearchRequest(RetrievalRequest):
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

    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
        description=(
            "Results to return. Above RERANK_CANDIDATES the cross-encoder has to score more "
            "chunks and the latency grows in proportion."
        ),
    )
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class AskRequest(RetrievalRequest):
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

    top_k: int = Field(default=3, ge=1, le=20)
    min_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum source score. Defaults to ASK_MIN_SCORE when the cross-encoder runs, so "
            "questions the corpus cannot answer get no sources instead of irrelevant ones."
        ),
    )


class ScoreBreakdown(BaseModel):
    """Per-signal scores in [0, 1]. Null means the signal did not select this chunk."""

    vector: float | None = Field(default=None, description="Cosine similarity.")
    lexical: float | None = Field(default=None, description="BM25, relative to the best match.")
    fused: float = Field(description="Score after combining both signals.")
    rerank: float | None = Field(default=None, description="Cross-encoder relevance.")


class SearchResult(BaseModel):
    id: str
    text: str
    score: float
    metadata: dict[str, str]
    scores: ScoreBreakdown


class SearchResponse(BaseModel):
    results: list[SearchResult]
    cache_hit: bool = False
    latency_ms: float = 0.0


class Citation(BaseModel):
    index: int = Field(description="Number used in the answer text, as in [1].")
    document_id: str
    score: float
    metadata: dict[str, str]


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(description="Sources the answer actually cites.")
    sources: list[SearchResult] = Field(description="Every chunk given to the LLM.")
    cache_hit: bool = False
    llm_called: bool = Field(description="Whether this request called an external LLM.")
    provider: str
    latency_ms: float = 0.0


class CacheClearResponse(BaseModel):
    cleared: bool


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded", "unavailable"]
    version: str
    environment: str
    indexed_chunks: int | None
    backends: dict[str, str]
    dependencies: dict[str, bool]


class ErrorResponse(BaseModel):
    detail: str
    request_id: str | None = None
