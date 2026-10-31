from fastapi import FastAPI

from app.cache import SemanticCache
from app.config import get_settings
from app.retrieval import HybridSearchEngine
from app.schemas import IngestRequest, SearchRequest, SearchResponse

settings = get_settings()
engine = HybridSearchEngine(settings.vector_size)
cache = SemanticCache(settings.semantic_cache_threshold, settings.vector_size)

app = FastAPI(title="Enterprise RAG Engine", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "environment": settings.app_env}


@app.post("/documents")
def ingest(request: IngestRequest) -> dict[str, int]:
    engine.upsert(request.documents)
    cache.entries.clear()
    return {"ingested": len(request.documents)}


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    cached = cache.get(request.query)
    if cached is not None:
        return SearchResponse(results=cached[: request.top_k], cache_hit=True)
    results = engine.search(request.query, request.top_k)
    cache.set(request.query, results)
    return SearchResponse(results=results)
