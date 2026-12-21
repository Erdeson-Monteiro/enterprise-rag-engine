import time
from collections.abc import Awaitable, Callable

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse

from app.cache import SemanticCache, build_semantic_cache
from app.config import Settings, get_settings
from app.embeddings import Embedder, build_embedder
from app.generation import LLMProvider, RAGPipeline, build_llm_provider
from app.observability import MetricsRegistry, configure_logging
from app.reranker import LexicalCrossReranker, Reranker
from app.retrieval import HybridSearchEngine
from app.schemas import (
    AskRequest,
    AskResponse,
    CacheClearResponse,
    DeleteDocumentResponse,
    DocumentResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
)
from app.security import (
    SlidingWindowRateLimiter,
    build_api_key_dependency,
    sanitize_request_id,
)
from app.stores import VectorStore, build_vector_store


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    store: VectorStore | None = None,
    cache: SemanticCache | None = None,
    reranker: Reranker | None = None,
    llm_provider: LLMProvider | None = None,
) -> FastAPI:
    active_settings = settings or get_settings()
    logger = configure_logging(active_settings.log_level)

    active_embedder = embedder or build_embedder(active_settings)
    active_store = store or build_vector_store(active_settings)
    active_reranker = reranker if reranker is not None else LexicalCrossReranker()
    active_cache = cache or build_semantic_cache(active_settings, active_embedder)
    active_llm = llm_provider or build_llm_provider(active_settings)

    engine = HybridSearchEngine(
        vector_size=active_embedder.dimension,
        embedder=active_embedder,
        store=active_store,
        reranker=active_reranker,
        fusion_strategy=active_settings.fusion_strategy,
        vector_weight=active_settings.hybrid_vector_weight,
        lexical_weight=active_settings.hybrid_lexical_weight,
        rrf_k=active_settings.rrf_k,
        chunk_size=active_settings.chunk_size,
        chunk_overlap=active_settings.chunk_overlap,
    )
    rag_pipeline = RAGPipeline(engine=engine, cache=active_cache, llm=active_llm)
    metrics = MetricsRegistry()
    rate_limiter = SlidingWindowRateLimiter(
        requests_per_minute=active_settings.rate_limit_requests_per_minute
    )
    require_api_key = build_api_key_dependency(active_settings.api_key)

    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description=(
            "Enterprise-grade hybrid retrieval, reranking, semantic caching, "
            "and grounded RAG generation API."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=active_settings.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_context_and_rate_limit(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = sanitize_request_id(request.headers.get("X-Request-ID"))
        started = time.perf_counter()

        # Operational probe endpoints bypass rate limiting
        path = request.url.path
        if path not in {"/health", "/metrics"}:
            client_ip = request.client.host if request.client else "unknown"
            allowed, remaining, retry_after = rate_limiter.allow(client_ip)
            if not allowed:
                duration_s = time.perf_counter() - started
                metrics.record_http_request(request.method, path, 429, duration_s)
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded. Retry later."},
                    headers={
                        "X-Request-ID": request_id,
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(rate_limiter.limit),
                        "X-RateLimit-Remaining": "0",
                    },
                )
        else:
            remaining = rate_limiter.limit

        response: Response = await call_next(request)
        duration_s = time.perf_counter() - started
        duration_ms = round(duration_s * 1000, 2)

        response.headers["X-Request-ID"] = request_id
        response.headers["X-RateLimit-Limit"] = str(rate_limiter.limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)

        metrics.record_http_request(request.method, path, response.status_code, duration_s)
        logger.info(
            "http_request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @application.get("/health", response_model=HealthResponse, tags=["operations"])
    def health() -> HealthResponse:
        vector_ok = engine.healthcheck()
        cache_ok = active_cache.healthcheck()
        overall = "ok" if (vector_ok and cache_ok) else "degraded"
        return HealthResponse(
            status=overall,
            version=active_settings.app_version,
            environment=active_settings.app_env,
            indexed_documents=engine.document_count,
            backends={
                "vector_store": active_settings.vector_store_backend,
                "cache": active_settings.cache_backend,
                "embeddings": active_settings.embedding_provider,
                "llm": active_llm.name,
                "fusion": active_settings.fusion_strategy,
            },
            dependencies={
                "vector_store": vector_ok,
                "cache": cache_ok,
            },
        )

    @application.get(
        "/metrics",
        response_class=PlainTextResponse,
        tags=["operations"],
    )
    def prometheus_metrics() -> PlainTextResponse:
        body = metrics.render_prometheus(
            indexed_documents=engine.document_count,
            cache_hits=active_cache.hits,
            cache_misses=active_cache.misses,
        )
        return PlainTextResponse(content=body, media_type="text/plain; version=0.0.4")

    @application.post(
        "/documents",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
        dependencies=[Depends(require_api_key)],
    )
    def ingest(request: IngestRequest) -> IngestResponse:
        chunks_created = engine.upsert(request.documents, chunk=request.chunk)
        active_cache.clear()
        metrics.increment("rag_ingest_documents_total", len(request.documents))
        metrics.increment("rag_ingest_chunks_total", chunks_created)
        return IngestResponse(
            ingested=len(request.documents),
            chunks_created=chunks_created,
            total_documents=engine.document_count,
        )

    @application.get(
        "/documents/{document_id}",
        response_model=DocumentResponse,
        tags=["documents"],
        dependencies=[Depends(require_api_key)],
    )
    def get_document(document_id: str) -> DocumentResponse:
        doc = engine.get(document_id)
        if doc is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )
        return DocumentResponse(id=doc.id, text=doc.text, metadata=doc.metadata)

    @application.delete(
        "/documents/{document_id}",
        response_model=DeleteDocumentResponse,
        tags=["documents"],
        dependencies=[Depends(require_api_key)],
    )
    def delete_document(document_id: str) -> DeleteDocumentResponse:
        deleted = engine.delete(document_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )
        active_cache.clear()
        return DeleteDocumentResponse(
            id=document_id,
            deleted=True,
            total_documents=engine.document_count,
        )

    @application.post(
        "/search",
        response_model=SearchResponse,
        tags=["search"],
        dependencies=[Depends(require_api_key)],
    )
    def search(request: SearchRequest) -> SearchResponse:
        started = time.perf_counter()
        metrics.increment("rag_search_queries_total")

        cached = active_cache.get(
            request.query,
            filters=request.filters,
            use_reranker=request.use_reranker,
        )
        if cached is not None:
            filtered = [item for item in cached if item.score >= request.min_score][: request.top_k]
            return SearchResponse(
                results=filtered,
                cache_hit=True,
                latency_ms=round((time.perf_counter() - started) * 1000, 3),
            )

        results = engine.search(
            request.query,
            top_k=100,
            filters=request.filters,
            min_score=0.0,
            use_reranker=request.use_reranker,
        )
        active_cache.set(
            request.query,
            results,
            filters=request.filters,
            use_reranker=request.use_reranker,
        )
        filtered = [item for item in results if item.score >= request.min_score][: request.top_k]
        return SearchResponse(
            results=filtered,
            cache_hit=False,
            latency_ms=round((time.perf_counter() - started) * 1000, 3),
        )

    @application.post(
        "/ask",
        response_model=AskResponse,
        tags=["rag"],
        dependencies=[Depends(require_api_key)],
    )
    def ask(request: AskRequest) -> AskResponse:
        metrics.increment("rag_ask_queries_total")
        return rag_pipeline.ask(request)

    @application.delete(
        "/cache",
        response_model=CacheClearResponse,
        tags=["operations"],
        dependencies=[Depends(require_api_key)],
    )
    def clear_cache() -> CacheClearResponse:
        active_cache.clear()
        return CacheClearResponse(cleared=True)

    return application


app = create_app()
