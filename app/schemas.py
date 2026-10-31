from pydantic import BaseModel, Field


class Document(BaseModel):
    id: str
    text: str = Field(min_length=1)
    metadata: dict[str, str] = Field(default_factory=dict)


class IngestRequest(BaseModel):
    documents: list[Document] = Field(min_length=1)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=100)


class SearchResult(BaseModel):
    id: str
    text: str
    score: float
    metadata: dict[str, str]


class SearchResponse(BaseModel):
    results: list[SearchResult]
    cache_hit: bool = False
