import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse

from app.cache import SemanticCache, build_semantic_cache
from app.config import Settings, get_settings
from app.embeddings import Embedder, SparseEmbedder, build_embedder, build_sparse_embedder
from app.generation import LLMProvider, RAGPipeline, build_llm_provider
from app.ingestion import UnsupportedFileError, extract_text_from_file
from app.observability import MetricsRegistry, configure_logging
from app.reranker import Reranker, build_reranker
from app.retrieval import HybridSearchEngine
from app.schemas import (
    AskRequest,
    AskResponse,
    CacheClearResponse,
    DeleteDocumentResponse,
    Document,
    DocumentResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
)
from app.security import (
    RateLimiter,
    build_api_key_dependency,
    build_rate_limiter,
    extract_client_ip,
    sanitize_request_id,
)
from app.stores import VectorStore, build_vector_store


@dataclass
class AppRuntime:
    settings: Settings
    embedder: Embedder
    sparse_embedder: SparseEmbedder
    store: VectorStore
    cache: SemanticCache
    reranker: Reranker | None
    llm: LLMProvider
    engine: HybridSearchEngine
    rag_pipeline: RAGPipeline
    rate_limiter: RateLimiter
    metrics: MetricsRegistry

    def close(self) -> None:
        self.engine.close()
        self.cache.close()
        self.rate_limiter.close()


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    sparse_embedder: SparseEmbedder | None = None,
    store: VectorStore | None = None,
    cache: SemanticCache | None = None,
    reranker: Reranker | None = None,
    llm_provider: LLMProvider | None = None,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    active_settings = settings or get_settings()
    logger = configure_logging(active_settings.log_level)
    require_api_key = build_api_key_dependency(active_settings.api_key)

    def _build_runtime() -> AppRuntime:
        active_embedder = embedder or build_embedder(active_settings)
        active_sparse = sparse_embedder or build_sparse_embedder(active_settings)
        active_store = store or build_vector_store(
            active_settings, vector_size=active_embedder.dimension
        )
        active_reranker = reranker if reranker is not None else build_reranker(active_settings)
        active_cache = cache or build_semantic_cache(active_settings, active_embedder)
        active_llm = llm_provider or build_llm_provider(active_settings)
        active_rate_limiter = rate_limiter or build_rate_limiter(active_settings)
        metrics = MetricsRegistry()

        engine = HybridSearchEngine(
            vector_size=active_embedder.dimension,
            embedder=active_embedder,
            sparse_embedder=active_sparse,
            store=active_store,
            reranker=active_reranker,
            fusion_strategy=active_settings.fusion_strategy,
            vector_weight=active_settings.hybrid_vector_weight,
            lexical_weight=active_settings.hybrid_lexical_weight,
            rrf_k=active_settings.rrf_k,
            chunk_size=active_settings.chunk_size,
            chunk_overlap=active_settings.chunk_overlap,
        )
        rag_pipeline = RAGPipeline(
            engine=engine,
            cache=active_cache,
            llm=active_llm,
            metrics=metrics,
        )
        return AppRuntime(
            settings=active_settings,
            embedder=active_embedder,
            sparse_embedder=active_sparse,
            store=active_store,
            cache=active_cache,
            reranker=active_reranker,
            llm=active_llm,
            engine=engine,
            rag_pipeline=rag_pipeline,
            rate_limiter=active_rate_limiter,
            metrics=metrics,
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        runtime = _build_runtime()
        app.state.runtime = runtime
        try:
            yield
        finally:
            runtime.close()

    def get_runtime(request: Request) -> AppRuntime:
        runtime: AppRuntime | None = getattr(request.app.state, "runtime", None)
        if runtime is None:
            runtime = _build_runtime()
            request.app.state.runtime = runtime
        return runtime

    application = FastAPI(
        title=active_settings.app_name,
        version=active_settings.app_version,
        description=(
            "Hybrid dense+sparse retrieval (Qdrant native RRF), Cross-Encoder reranking, "
            "RediSearch HNSW semantic caching, document upload, and streaming RAG API."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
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
        runtime = get_runtime(request)
        path = request.url.path

        if path not in {"/health", "/metrics"}:
            client_ip = extract_client_ip(
                request, trust_proxy_headers=active_settings.trust_proxy_headers
            )
            allowed, remaining, retry_after = runtime.rate_limiter.allow(client_ip)
            if not allowed:
                duration_s = time.perf_counter() - started
                runtime.metrics.record_http_request(request.method, path, 429, duration_s)
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Rate limit exceeded. Retry later."},
                    headers={
                        "X-Request-ID": request_id,
                        "Retry-After": str(retry_after),
                        "X-RateLimit-Limit": str(runtime.rate_limiter.limit),
                        "X-RateLimit-Remaining": "0",
                    },
                )
        else:
            remaining = runtime.rate_limiter.limit

        response: Response = await call_next(request)
        duration_s = time.perf_counter() - started
        duration_ms = round(duration_s * 1000, 2)

        response.headers["X-Request-ID"] = request_id
        response.headers["X-RateLimit-Limit"] = str(runtime.rate_limiter.limit)
        response.headers["X-RateLimit-Remaining"] = str(remaining)

        runtime.metrics.record_http_request(request.method, path, response.status_code, duration_s)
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
    def health(runtime: AppRuntime = Depends(get_runtime)) -> HealthResponse:
        vector_ok = runtime.engine.healthcheck()
        cache_ok = runtime.cache.healthcheck()
        rate_limit_ok = runtime.rate_limiter.healthcheck()
        overall = "ok" if (vector_ok and cache_ok and rate_limit_ok) else "degraded"
        return HealthResponse(
            status=overall,
            version=runtime.settings.app_version,
            environment=runtime.settings.app_env,
            indexed_documents=runtime.engine.document_count,
            backends={
                "vector_store": runtime.settings.vector_store_backend,
                "cache": runtime.settings.cache_backend,
                "rate_limit": runtime.settings.rate_limit_backend,
                "embeddings": runtime.embedder.provider_name,
                "sparse": runtime.sparse_embedder.provider_name,
                "reranker": runtime.reranker.provider_name if runtime.reranker else "none",
                "llm": runtime.llm.name,
                "fusion": runtime.settings.fusion_strategy,
            },
            dependencies={
                "vector_store": vector_ok,
                "cache": cache_ok,
                "rate_limit": rate_limit_ok,
            },
        )

    @application.get("/metrics", response_class=PlainTextResponse, tags=["operations"])
    def prometheus_metrics(runtime: AppRuntime = Depends(get_runtime)) -> PlainTextResponse:
        body = runtime.metrics.render_prometheus(
            indexed_documents=runtime.engine.document_count,
            search_cache_hits=runtime.cache.search_hits,
            search_cache_misses=runtime.cache.search_misses,
            ask_cache_hits=runtime.cache.ask_hits,
            ask_cache_misses=runtime.cache.ask_misses,
        )
        return PlainTextResponse(content=body, media_type="text/plain; version=0.0.4")

    @application.post(
        "/documents",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
        dependencies=[Depends(require_api_key)],
    )
    def ingest(
        request: IngestRequest, runtime: AppRuntime = Depends(get_runtime)
    ) -> IngestResponse:
        chunks_created = runtime.engine.upsert(request.documents, chunk=request.chunk)
        runtime.cache.clear()
        runtime.metrics.increment("rag_ingest_documents_total", len(request.documents))
        runtime.metrics.increment("rag_ingest_chunks_total", chunks_created)
        return IngestResponse(
            ingested=len(request.documents),
            chunks_created=chunks_created,
            total_documents=runtime.engine.document_count,
        )

    @application.post(
        "/documents/upload",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
        dependencies=[Depends(require_api_key)],
    )
    async def upload_document(
        file: UploadFile = File(...),
        document_id: str | None = Form(default=None),
        metadata_json: str = Form(default="{}"),
        chunk: bool = Form(default=True),
        runtime: AppRuntime = Depends(get_runtime),
    ) -> IngestResponse:
        filename = file.filename or "upload.txt"
        raw_bytes = await file.read()
        if len(raw_bytes) > runtime.settings.max_upload_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds max size of {runtime.settings.max_upload_bytes} bytes.",
            )

        try:
            extracted_text = extract_text_from_file(filename, raw_bytes)
        except UnsupportedFileError as exc:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=str(exc),
            ) from exc

        try:
            parsed_meta = json.loads(metadata_json)
            if not isinstance(parsed_meta, dict):
                raise ValueError("metadata_json must be a JSON object")
            metadata = {str(k): str(v) for k, v in parsed_meta.items()}
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Invalid metadata_json: {exc}",
            ) from exc

        metadata.setdefault("filename", filename)
        resolved_id = (document_id or filename).strip()
        document = Document(id=resolved_id, text=extracted_text, metadata=metadata)
        chunks_created = runtime.engine.upsert([document], chunk=chunk)
        runtime.cache.clear()
        runtime.metrics.increment("rag_ingest_documents_total", 1)
        runtime.metrics.increment("rag_ingest_chunks_total", chunks_created)
        return IngestResponse(
            ingested=1,
            chunks_created=chunks_created,
            total_documents=runtime.engine.document_count,
        )

    @application.get(
        "/documents/{document_id}",
        response_model=DocumentResponse,
        tags=["documents"],
        dependencies=[Depends(require_api_key)],
    )
    def get_document(
        document_id: str, runtime: AppRuntime = Depends(get_runtime)
    ) -> DocumentResponse:
        doc = runtime.engine.get(document_id)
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
    def delete_document(
        document_id: str, runtime: AppRuntime = Depends(get_runtime)
    ) -> DeleteDocumentResponse:
        deleted_chunks = runtime.engine.delete(document_id)
        if deleted_chunks == 0:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )
        runtime.cache.clear()
        return DeleteDocumentResponse(
            id=document_id,
            deleted=True,
            deleted_chunks=deleted_chunks,
            total_documents=runtime.engine.document_count,
        )

    @application.post(
        "/search",
        response_model=SearchResponse,
        tags=["search"],
        dependencies=[Depends(require_api_key)],
    )
    def search(
        request: SearchRequest, runtime: AppRuntime = Depends(get_runtime)
    ) -> SearchResponse:
        started = time.perf_counter()
        runtime.metrics.increment("rag_search_queries_total")

        cached = runtime.cache.get_search(
            request.query,
            mode=request.mode,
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

        results = runtime.engine.search(
            request.query,
            top_k=100,
            mode=request.mode,
            filters=request.filters,
            min_score=0.0,
            use_reranker=request.use_reranker,
        )
        runtime.cache.set_search(
            request.query,
            results,
            mode=request.mode,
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
    def ask(request: AskRequest, runtime: AppRuntime = Depends(get_runtime)) -> AskResponse:
        runtime.metrics.increment("rag_ask_queries_total")
        return runtime.rag_pipeline.ask(request)

    @application.post(
        "/ask/stream",
        tags=["rag"],
        dependencies=[Depends(require_api_key)],
    )
    def ask_stream(
        request: AskRequest, runtime: AppRuntime = Depends(get_runtime)
    ) -> StreamingResponse:
        runtime.metrics.increment("rag_ask_queries_total")
        return StreamingResponse(
            runtime.rag_pipeline.ask_stream(request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @application.delete(
        "/cache",
        response_model=CacheClearResponse,
        tags=["operations"],
        dependencies=[Depends(require_api_key)],
    )
    def clear_cache(runtime: AppRuntime = Depends(get_runtime)) -> CacheClearResponse:
        runtime.cache.clear()
        return CacheClearResponse(cleared=True)

    return application


app = create_app()
