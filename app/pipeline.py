import json
import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter

from app.cache import SemanticCache
from app.generation import NO_CONTEXT_ANSWER, LLMProvider, cited_sources, to_citations
from app.observability import Metrics
from app.resilience import DependencyError
from app.retrieval import HybridSearchEngine
from app.schemas import (
    AskRequest,
    AskResponse,
    RetrievalRequest,
    SearchRequest,
    SearchResponse,
    SearchResult,
)

logger = logging.getLogger(__name__)

_RESULTS = TypeAdapter(list[SearchResult])


@dataclass(frozen=True)
class _QueryContext:
    """Values computed once per request: the query embedding and the pinned corpus version."""

    vector: list[float]
    version: str | None


class RAGPipeline:
    """Search and question answering on top of the engine, the semantic cache and the LLM."""

    def __init__(
        self,
        *,
        engine: HybridSearchEngine,
        cache: SemanticCache,
        llm: LLMProvider,
        metrics: Metrics | None = None,
        ask_min_score: float = 0.0,
    ) -> None:
        self._engine = engine
        self._cache = cache
        self._llm = llm
        self._metrics = metrics or Metrics()
        self._ask_min_score = ask_min_score

    def search(self, request: SearchRequest) -> SearchResponse:
        started = time.perf_counter()
        self._metrics.queries.labels(endpoint="search").inc()
        context = self._open(request.query)
        results, cache_hit = self._retrieve(request, context, request.top_k, request.min_score)
        return SearchResponse(results=results, cache_hit=cache_hit, latency_ms=_elapsed_ms(started))

    def ask(self, request: AskRequest) -> AskResponse:
        started = time.perf_counter()
        self._metrics.queries.labels(endpoint="ask").inc()
        context = self._open(request.query)
        cached = self._cached_answer(request, context, started)
        if cached is not None:
            return cached
        sources = self._sources(request, context)
        if not sources:
            return self._unanswered(started)
        with self._metrics.stage("generate"):
            self._count_llm_call()
            answer = self._llm.generate(request.query, sources)
        return self._complete(request, context, sources, answer, started)

    def ask_stream(self, request: AskRequest) -> Iterator[str]:
        """Answer as Server-Sent Events: `sources`, then `token`s, then `done` or `error`.

        Retrieval runs before the first event, so its failures still become HTTP errors.
        """
        started = time.perf_counter()
        self._metrics.queries.labels(endpoint="ask_stream").inc()
        context = self._open(request.query)
        response = self._cached_answer(request, context, started)
        if response is None:
            sources = self._sources(request, context)
            if sources:
                return self._stream_answer(request, context, sources, started)
            response = self._unanswered(started)
        return self._replay(response)

    def _open(self, query: str) -> _QueryContext:
        # The version comes first: results found after an ingest may be stored under the old
        # version, where nobody reads them, but never the other way around.
        version = self._cache.version()
        with self._metrics.stage("embed_query"):
            vector = self._engine.embedder.embed_query(query)
        return _QueryContext(vector=vector, version=version)

    def _retrieve(
        self, request: RetrievalRequest, context: _QueryContext, top_k: int, min_score: float
    ) -> tuple[list[SearchResult], bool]:
        """Return the visible results and whether they came from the cache.

        The reranker scores `depth` chunks anyway, so all of them are cached and any request
        with a smaller `top_k` can reuse the entry.
        """
        depth = max(top_k, self._engine.rerank_candidates)
        params = {**_retrieval_params(request), "depth": depth}
        payload = self._cache.get(
            "search", request.query, context.vector, version=context.version, params=params
        )
        if payload is not None:
            results = _RESULTS.validate_json(payload)
        else:
            results = self._engine.search(
                request.query,
                top_k=depth,
                mode=request.mode,
                filters=request.filters,
                use_reranker=request.use_reranker,
                dense_vector=context.vector,
            )
            self._cache.put(
                "search",
                request.query,
                context.vector,
                _RESULTS.dump_json(results).decode(),
                version=context.version,
                params=params,
            )
        visible = [result for result in results if result.score >= min_score][:top_k]
        return visible, payload is not None

    def _sources(self, request: AskRequest, context: _QueryContext) -> list[SearchResult]:
        sources, _ = self._retrieve(request, context, request.top_k, self._min_score(request))
        return sources

    def _min_score(self, request: AskRequest) -> float:
        if request.min_score is not None:
            return request.min_score
        reranker = self._engine.reranker if request.use_reranker else None
        # Fusion scores only rank results against each other, so no cutoff applies to them.
        return self._ask_min_score if reranker is not None and reranker.is_calibrated else 0.0

    def _cached_answer(
        self, request: AskRequest, context: _QueryContext, started: float
    ) -> AskResponse | None:
        payload = self._cache.get(
            "ask",
            request.query,
            context.vector,
            version=context.version,
            params=self._ask_params(request),
        )
        if payload is None:
            return None
        cached = AskResponse.model_validate_json(payload)
        if cached.llm_called:
            self._metrics.llm_calls_saved.inc()
        return cached.model_copy(
            update={"cache_hit": True, "llm_called": False, "latency_ms": _elapsed_ms(started)}
        )

    def _complete(
        self,
        request: AskRequest,
        context: _QueryContext,
        sources: list[SearchResult],
        answer: str,
        started: float,
    ) -> AskResponse:
        answer = answer.strip()
        if not answer:
            raise DependencyError("llm", "empty answer")
        response = AskResponse(
            answer=answer,
            citations=cited_sources(answer, sources),
            sources=sources,
            llm_called=self._llm.is_external,
            provider=self._llm.name,
            latency_ms=_elapsed_ms(started),
        )
        self._cache.put(
            "ask",
            request.query,
            context.vector,
            response.model_dump_json(),
            version=context.version,
            params=self._ask_params(request),
        )
        return response

    def _unanswered(self, started: float) -> AskResponse:
        self._metrics.unanswered.inc()
        return AskResponse(
            answer=NO_CONTEXT_ANSWER,
            citations=[],
            sources=[],
            llm_called=False,
            provider=self._llm.name,
            latency_ms=_elapsed_ms(started),
        )

    def _stream_answer(
        self,
        request: AskRequest,
        context: _QueryContext,
        sources: list[SearchResult],
        started: float,
    ) -> Iterator[str]:
        yield self._sources_event(sources, cache_hit=False)
        parts: list[str] = []
        try:
            with self._metrics.stage("generate"):
                self._count_llm_call()
                for token in self._llm.stream(request.query, sources):
                    parts.append(token)
                    yield _event("token", {"text": token})
            response = self._complete(request, context, sources, "".join(parts), started)
        except DependencyError as exc:
            # The HTTP status is already out, so the failure has to travel inside the stream.
            self._metrics.dependency_errors.labels(dependency=exc.dependency).inc()
            logger.warning("stream_interrupted", extra={"error": str(exc)})
            yield _event("error", {"detail": str(exc)})
            return
        yield _done_event(response)

    def _replay(self, response: AskResponse) -> Iterator[str]:
        yield self._sources_event(response.sources, cache_hit=response.cache_hit)
        yield _event("token", {"text": response.answer})
        yield _done_event(response)

    def _sources_event(self, sources: list[SearchResult], *, cache_hit: bool) -> str:
        return _event(
            "sources",
            {
                "sources": [source.model_dump() for source in to_citations(sources)],
                "cache_hit": cache_hit,
                "provider": self._llm.name,
            },
        )

    def _count_llm_call(self) -> None:
        if self._llm.is_external:
            self._metrics.llm_calls.inc()

    def _ask_params(self, request: AskRequest) -> dict[str, Any]:
        return {
            **_retrieval_params(request),
            "top_k": request.top_k,
            "min_score": self._min_score(request),
        }


def _retrieval_params(request: RetrievalRequest) -> dict[str, Any]:
    return {
        "mode": request.mode,
        "filters": request.filters,
        "use_reranker": request.use_reranker,
    }


def _done_event(response: AskResponse) -> str:
    return _event(
        "done",
        {
            "citations": [citation.model_dump() for citation in response.citations],
            "llm_called": response.llm_called,
            "latency_ms": response.latency_ms,
        },
    )


def _event(name: str, data: dict[str, Any]) -> str:
    return f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)
