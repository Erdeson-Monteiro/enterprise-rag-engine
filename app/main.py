import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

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
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import ValidationError

from app import __version__
from app.cache import SemanticCache, build_semantic_cache
from app.config import Settings, get_settings
from app.embeddings import Embedder, SparseEmbedder, build_embedder, build_sparse_embedder
from app.generation import SYSTEM_PROMPT, LLMProvider, build_llm_provider
from app.ingestion import (
    DocumentTooLargeError,
    UnreadableFileError,
    UnsupportedFileError,
    extract_text,
)
from app.middleware import RequestContextMiddleware
from app.observability import Metrics, configure_logging, request_id_var
from app.pipeline import RAGPipeline
from app.reranker import Reranker, build_reranker
from app.resilience import DependencyError
from app.retrieval import HybridSearchEngine
from app.schemas import (
    CHUNK_METADATA_KEYS,
    MAX_INGEST_CHARS,
    AskRequest,
    AskResponse,
    CacheClearResponse,
    ChunkResponse,
    DeleteDocumentResponse,
    Document,
    DocumentResponse,
    ErrorResponse,
    HealthResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
)
from app.security import RateLimiter, build_api_key_dependency, build_rate_limiter
from app.stores import VectorStore, build_vector_store

logger = logging.getLogger(__name__)

_DESCRIPTION = (
    "Hybrid dense + BM25 retrieval on Qdrant, cross-encoder reranking, semantic caching and "
    "answers with citations."
)


@dataclass(frozen=True)
class AppRuntime:
    """Everything a request needs, built once at startup."""

    engine: HybridSearchEngine
    pipeline: RAGPipeline
    cache: SemanticCache
    rate_limiter: RateLimiter
    metrics: Metrics
    backends: dict[str, str]
    closeables: tuple[Any, ...]

    def close(self) -> None:
        for resource in self.closeables:
            close = getattr(resource, "close", None)
            if close is not None:
                close()


def get_runtime(request: Request) -> AppRuntime:
    runtime: AppRuntime = request.app.state.runtime
    return runtime


Runtime = Annotated[AppRuntime, Depends(get_runtime)]


def create_app(
    settings: Settings | None = None,
    *,
    embedder: Embedder | None = None,
    sparse_embedder: SparseEmbedder | None = None,
    store: VectorStore | None = None,
    cache: SemanticCache | None = None,
    reranker: Reranker | None = None,
    llm: LLMProvider | None = None,
    rate_limiter: RateLimiter | None = None,
) -> FastAPI:
    """Build the application. Components not given are built from the settings at startup."""
    active = settings or get_settings()
    configure_logging(active.log_level)

    def build_runtime() -> AppRuntime:
        metrics = Metrics()
        dense = embedder or build_embedder(active)
        sparse = sparse_embedder or build_sparse_embedder(active)
        ranker = reranker or build_reranker(active)
        generator = llm or build_llm_provider(active)
        backends = {
            "vector_store": active.vector_store_backend,
            "cache": active.cache_backend,
            "rate_limit": active.rate_limit_backend,
            "embeddings": dense.provider_name,
            "sparse": sparse.provider_name,
            "reranker": ranker.provider_name if ranker is not None else "none",
            "llm": generator.name,
            "fusion": active.fusion_strategy,
        }
        engine = HybridSearchEngine(
            store=store
            or build_vector_store(
                active, vector_size=dense.dimension, embedding_model=dense.provider_name
            ),
            embedder=dense,
            sparse_embedder=sparse,
            reranker=ranker,
            rerank_candidates=active.rerank_candidates,
            chunk_size=active.chunk_size,
            chunk_overlap=active.chunk_overlap,
            metrics=metrics,
        )
        semantic_cache = cache or build_semantic_cache(
            active,
            vector_size=dense.dimension,
            fingerprint=_pipeline_fingerprint(active, backends),
            metrics=metrics,
        )
        limiter = rate_limiter or build_rate_limiter(active, metrics)
        return AppRuntime(
            engine=engine,
            pipeline=RAGPipeline(
                engine=engine,
                cache=semantic_cache,
                llm=generator,
                metrics=metrics,
                ask_min_score=active.ask_min_score,
            ),
            cache=semantic_cache,
            rate_limiter=limiter,
            metrics=metrics,
            backends=backends,
            closeables=(engine, semantic_cache, limiter, dense, generator),
        )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.runtime = build_runtime()
        logger.info("startup_complete", extra={"backends": app.state.runtime.backends})
        try:
            yield
        finally:
            app.state.runtime.close()

    app = FastAPI(
        title=active.app_name,
        version=__version__,
        description=_DESCRIPTION,
        lifespan=lifespan,
        license_info={"name": "MIT", "identifier": "MIT"},
    )
    # The last middleware added runs first, so 429 and 500 responses also carry CORS headers.
    app.add_middleware(RequestContextMiddleware, settings=active)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=active.cors_origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
        expose_headers=[
            "Retry-After",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "X-Request-ID",
        ],
    )
    app.add_exception_handler(DependencyError, _handle_dependency_error)
    _register_operations(app, active)
    _register_api(app, active)
    return app


def _pipeline_fingerprint(settings: Settings, backends: dict[str, str]) -> str:
    """Identify what shapes a cached result, so a config change never reuses old entries."""
    options = settings.model_dump(
        include={
            "fusion_strategy",
            "rrf_k",
            "hybrid_vector_weight",
            "hybrid_lexical_weight",
            "rerank_candidates",
            "llm_temperature",
            "qdrant_collection",
        }
    )
    return json.dumps([backends, options, SYSTEM_PROMPT], sort_keys=True)


async def _handle_dependency_error(request: Request, exc: Exception) -> JSONResponse:
    dependency = getattr(exc, "dependency", "unknown")
    get_runtime(request).metrics.dependency_errors.labels(dependency=dependency).inc()
    logger.warning("dependency_error", extra={"error": str(exc)})
    return JSONResponse(
        {"detail": str(exc), "request_id": request_id_var.get()},
        status.HTTP_503_SERVICE_UNAVAILABLE,
        headers={"Retry-After": "5"},
    )


def _register_operations(app: FastAPI, settings: Settings) -> None:
    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/health/live", tags=["operations"])
    async def liveness() -> dict[str, str]:
        """Tell whether the process is up. Checks no dependency."""
        return {"status": "ok"}

    @app.get(
        "/health",
        response_model=HealthResponse,
        responses={503: {"model": HealthResponse, "description": "Vector store unavailable"}},
        tags=["operations"],
    )
    def readiness(response: Response, runtime: Runtime) -> HealthResponse:
        """Report dependencies. Only the vector store is essential; the others can degrade."""
        dependencies = {
            "vector_store": runtime.engine.healthcheck(),
            "cache": runtime.cache.healthcheck(),
            "rate_limit": runtime.rate_limiter.healthcheck(),
        }
        chunks = _count_chunks(runtime) if dependencies["vector_store"] else None
        if chunks is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return HealthResponse(
            status="unavailable"
            if chunks is None
            else ("ok" if all(dependencies.values()) else "degraded"),
            version=__version__,
            environment=settings.app_env,
            indexed_chunks=chunks,
            backends=runtime.backends,
            dependencies=dependencies,
        )

    @app.get("/metrics", tags=["operations"])
    def metrics(runtime: Runtime) -> Response:
        """Prometheus metrics. They stay available while the vector store is down."""
        chunks = _count_chunks(runtime)
        runtime.metrics.vector_store_up.set(chunks is not None)
        if chunks is not None:
            runtime.metrics.indexed_chunks.set(chunks)
        return Response(runtime.metrics.render(), media_type=CONTENT_TYPE_LATEST)


def _register_api(app: FastAPI, settings: Settings) -> None:
    protected: dict[str, Any] = {
        "dependencies": [Depends(build_api_key_dependency(settings.api_key))],
        "responses": {
            401: {"model": ErrorResponse, "description": "Invalid or missing API key"},
            429: {"model": ErrorResponse, "description": "Rate limit exceeded"},
            503: {"model": ErrorResponse, "description": "A dependency is unavailable"},
        },
    }

    @app.post(
        "/documents",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
        **protected,
    )
    def ingest(request: IngestRequest, runtime: Runtime) -> IngestResponse:
        """Index documents, replacing the previous version of the ones that already exist."""
        return _ingest(runtime, request.documents, chunk=request.chunk)

    # A plain `def` runs in the thread pool, so parsing and embedding never block the event loop.
    @app.post(
        "/documents/upload",
        response_model=IngestResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["documents"],
        **protected,
    )
    def upload_document(
        runtime: Runtime,
        file: Annotated[UploadFile, File(description="PDF, Markdown or plain text.")],
        document_id: Annotated[str | None, Form(description="Defaults to the file name.")] = None,
        metadata_json: Annotated[str, Form(description="JSON object of string values.")] = "{}",
        chunk: Annotated[bool, Form()] = True,
    ) -> IngestResponse:
        """Extract the text of a file and index it."""
        filename = file.filename or "upload.txt"
        content = file.file.read(settings.max_upload_bytes + 1)
        if len(content) > settings.max_upload_bytes:
            raise HTTPException(
                status.HTTP_413_CONTENT_TOO_LARGE,
                f"The file exceeds {settings.max_upload_bytes} bytes.",
            )
        try:
            text = extract_text(filename, content, max_chars=MAX_INGEST_CHARS)
        except UnsupportedFileError as exc:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc)) from exc
        except DocumentTooLargeError as exc:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, str(exc)) from exc
        except UnreadableFileError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc

        metadata = {"filename": filename, **_parse_metadata(metadata_json)}
        try:
            document = Document(id=document_id or filename, text=text, metadata=metadata)
        except ValidationError as exc:
            raise RequestValidationError(
                exc.errors(include_url=False, include_context=False)
            ) from exc
        return _ingest(runtime, [document], chunk=chunk)

    # The `path` converter accepts ids with slashes, such as "handbook/security.md".
    @app.get(
        "/documents/{document_id:path}",
        response_model=DocumentResponse,
        tags=["documents"],
        **protected,
    )
    def get_document(document_id: str, runtime: Runtime) -> DocumentResponse:
        """Return a document with all its chunks, or a single chunk when given a chunk id."""
        chunks = runtime.engine.get(document_id)
        if not chunks:
            raise _not_found(document_id)
        metadata = chunks[0].metadata
        if chunks[0].id != document_id:
            metadata = {k: v for k, v in metadata.items() if k not in CHUNK_METADATA_KEYS}
        return DocumentResponse(
            id=document_id,
            metadata=metadata,
            chunks=[ChunkResponse(id=chunk.id, text=chunk.text) for chunk in chunks],
        )

    @app.delete(
        "/documents/{document_id:path}",
        response_model=DeleteDocumentResponse,
        tags=["documents"],
        **protected,
    )
    def delete_document(document_id: str, runtime: Runtime) -> DeleteDocumentResponse:
        """Delete a document with all its chunks, or a single chunk when given a chunk id."""
        try:
            deleted = runtime.engine.delete(document_id)
        finally:
            # Whatever the outcome: a deletion that timed out may still finish, and the retry
            # that finds nothing left to delete is the last chance to drop cached copies.
            runtime.cache.invalidate()
        if deleted == 0:
            raise _not_found(document_id)
        return DeleteDocumentResponse(
            id=document_id, deleted_chunks=deleted, total_chunks=runtime.engine.count()
        )

    @app.post("/search", response_model=SearchResponse, tags=["search"], **protected)
    def search(request: SearchRequest, runtime: Runtime) -> SearchResponse:
        """Return the most relevant chunks with a score per signal."""
        return runtime.pipeline.search(request)

    @app.post("/ask", response_model=AskResponse, tags=["rag"], **protected)
    def ask(request: AskRequest, runtime: Runtime) -> AskResponse:
        """Answer a question with citations to the indexed documents."""
        return runtime.pipeline.ask(request)

    @app.post("/ask/stream", response_class=StreamingResponse, tags=["rag"], **protected)
    def ask_stream(request: AskRequest, runtime: Runtime) -> StreamingResponse:
        """Answer as Server-Sent Events: `sources`, `token` (repeated) and `done` or `error`."""
        return StreamingResponse(
            runtime.pipeline.ask_stream(request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.delete("/cache", response_model=CacheClearResponse, tags=["operations"], **protected)
    def clear_cache(runtime: Runtime) -> CacheClearResponse:
        """Make every cached result unreachable. Entries are freed when their TTL expires."""
        runtime.cache.invalidate()
        return CacheClearResponse(cleared=True)


def _ingest(runtime: AppRuntime, documents: list[Document], *, chunk: bool) -> IngestResponse:
    try:
        created = runtime.engine.upsert(documents, chunk=chunk)
    finally:
        # Also after a failure, because part of the documents may already have been replaced.
        runtime.cache.invalidate()
    runtime.metrics.ingested_documents.inc(len(documents))
    runtime.metrics.ingested_chunks.inc(created)
    return IngestResponse(
        ingested=len(documents), chunks_created=created, total_chunks=runtime.engine.count()
    )


def _parse_metadata(raw: str) -> dict[str, str]:
    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "metadata_json is not valid JSON."
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT, "metadata_json must be a JSON object."
        )
    return {str(key): str(value) for key, value in parsed.items()}


def _count_chunks(runtime: AppRuntime) -> int | None:
    try:
        return runtime.engine.count()
    except DependencyError:
        return None


def _not_found(document_id: str) -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, f"Document '{document_id}' not found.")


app = create_app()
