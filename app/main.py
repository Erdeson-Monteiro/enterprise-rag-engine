import logging
import time
from collections.abc import Callable
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

from app.cache import SemanticCache
from app.config import get_settings
from app.retrieval import HybridSearchEngine
from app.schemas import HealthResponse, IngestRequest, IngestResponse, SearchRequest, SearchResponse

logger = logging.getLogger("enterprise_rag_engine")


def create_app() -> FastAPI:
    settings = get_settings()
    engine = HybridSearchEngine(settings.vector_size)
    cache = SemanticCache(settings.semantic_cache_threshold, settings.vector_size)
    application = FastAPI(
        title="Enterprise RAG Engine",
        version="0.1.0",
        description="Hybrid retrieval API with deterministic local embeddings and semantic caching.",
        docs_url="/docs",
        redoc_url="/redoc",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000", "http://localhost:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_context(request: Request, call_next: Callable):
        request_id = request.headers.get("X-Request-ID", str(uuid4()))
        started = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "%s %s %s %.2fms",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started) * 1000,
        )
        return response

    @application.get("/health", response_model=HealthResponse, tags=["operations"])
    def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            environment=settings.app_env,
            indexed_documents=engine.document_count,
        )

    @application.post(
        "/documents", response_model=IngestResponse, status_code=201, tags=["documents"]
    )
    def ingest(request: IngestRequest) -> IngestResponse:
        engine.upsert(request.documents)
        cache.clear()
        return IngestResponse(
            ingested=len(request.documents), total_documents=engine.document_count
        )

    @application.post("/search", response_model=SearchResponse, tags=["search"])
    def search(request: SearchRequest) -> SearchResponse:
        cached = cache.get(request.query)
        if cached is not None:
            return SearchResponse(results=cached[: request.top_k], cache_hit=True)
        results = engine.search(request.query, 100)
        cache.set(request.query, results)
        return SearchResponse(results=results[: request.top_k])

    return application


app = create_app()
