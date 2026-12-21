import json
import time
from collections.abc import Iterator
from typing import Protocol

import httpx

from app.cache import SemanticCache
from app.config import Settings
from app.observability import MetricsRegistry
from app.retrieval import HybridSearchEngine
from app.schemas import AskRequest, AskResponse, Citation, SearchResult
from app.text import split_sentences, tokenize

_SYSTEM_PROMPT = (
    "You are an enterprise RAG assistant. Answer strictly based on the provided context "
    "snippets. Cite sources inline using [1], [2], etc. If the context does not contain "
    "sufficient information, state that clearly without fabricating facts."
)
_NO_CONTEXT_ANSWER = "Não encontrei contexto relevante na base indexada para responder à consulta."


class LLMProvider(Protocol):
    @property
    def name(self) -> str: ...

    def generate(self, query: str, contexts: list[SearchResult]) -> str: ...

    def stream(self, query: str, contexts: list[SearchResult]) -> Iterator[str]: ...


class ExtractiveLLMProvider:
    """Zero-dependency grounded answer synthesizer with inline source citations.

    Deterministic offline fallback when OpenAI or Ollama is not configured.
    """

    @property
    def name(self) -> str:
        return "extractive"

    def generate(self, query: str, contexts: list[SearchResult]) -> str:
        if not contexts:
            return _NO_CONTEXT_ANSWER

        query_tokens = set(tokenize(query))
        selected: list[str] = []

        for idx, ctx in enumerate(contexts, start=1):
            sentences = split_sentences(ctx.text) or [ctx.text]
            best_sentence = max(
                sentences,
                key=lambda sentence: (
                    len(query_tokens & set(tokenize(sentence))) / max(1, len(query_tokens))
                    if query_tokens
                    else 0.0
                ),
            )
            selected.append(f"{best_sentence} [{idx}]")

        return " ".join(selected)

    def stream(self, query: str, contexts: list[SearchResult]) -> Iterator[str]:
        answer = self.generate(query, contexts)
        words = answer.split(" ")
        for idx, word in enumerate(words):
            yield word if idx == 0 else f" {word}"


class OpenAILLMProvider:
    """OpenAI-compatible chat completion provider with sync and SSE streaming support."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 20.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = client

    @property
    def name(self) -> str:
        return f"openai:{self._model}"

    def generate(self, query: str, contexts: list[SearchResult]) -> str:
        if not contexts:
            return _NO_CONTEXT_ANSWER

        payload = {
            "model": self._model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _format_rag_prompt(query, contexts)},
            ],
        }
        headers = self._headers()
        if self._client is not None:
            response = self._client.post(
                f"{self._base_url}/chat/completions", json=payload, headers=headers
            )
        else:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(
                    f"{self._base_url}/chat/completions", json=payload, headers=headers
                )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return str(content).strip()

    def stream(self, query: str, contexts: list[SearchResult]) -> Iterator[str]:
        if not contexts:
            yield _NO_CONTEXT_ANSWER
            return

        payload = {
            "model": self._model,
            "temperature": 0.1,
            "stream": True,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _format_rag_prompt(query, contexts)},
            ],
        }
        headers = self._headers()
        if self._client is not None:
            with self._client.stream(
                "POST", f"{self._base_url}/chat/completions", json=payload, headers=headers
            ) as response:
                response.raise_for_status()
                yield from _parse_openai_sse(response)
            return

        with (
            httpx.Client(timeout=self._timeout) as client,
            client.stream(
                "POST", f"{self._base_url}/chat/completions", json=payload, headers=headers
            ) as response,
        ):
            response.raise_for_status()
            yield from _parse_openai_sse(response)

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }


class OllamaLLMProvider:
    """Local Ollama chat generation provider with sync and NDJSON streaming support."""

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        timeout: float = 20.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = client

    @property
    def name(self) -> str:
        return f"ollama:{self._model}"

    def generate(self, query: str, contexts: list[SearchResult]) -> str:
        if not contexts:
            return _NO_CONTEXT_ANSWER

        payload = {
            "model": self._model,
            "stream": False,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _format_rag_prompt(query, contexts)},
            ],
        }
        if self._client is not None:
            response = self._client.post(f"{self._base_url}/api/chat", json=payload)
        else:
            with httpx.Client(timeout=self._timeout) as client:
                response = client.post(f"{self._base_url}/api/chat", json=payload)
        response.raise_for_status()
        content = response.json()["message"]["content"]
        return str(content).strip()

    def stream(self, query: str, contexts: list[SearchResult]) -> Iterator[str]:
        if not contexts:
            yield _NO_CONTEXT_ANSWER
            return

        payload = {
            "model": self._model,
            "stream": True,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": _format_rag_prompt(query, contexts)},
            ],
        }
        if self._client is not None:
            with self._client.stream("POST", f"{self._base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                yield from _parse_ollama_ndjson(resp)
            return

        with (
            httpx.Client(timeout=self._timeout) as client,
            client.stream("POST", f"{self._base_url}/api/chat", json=payload) as resp,
        ):
            resp.raise_for_status()
            yield from _parse_ollama_ndjson(resp)


class RAGPipeline:
    """End-to-end RAG pipeline with full LLM answer semantic caching and SSE streaming."""

    def __init__(
        self,
        engine: HybridSearchEngine,
        cache: SemanticCache,
        llm: LLMProvider,
        metrics: MetricsRegistry | None = None,
    ) -> None:
        self.engine = engine
        self.cache = cache
        self.llm = llm
        self.metrics = metrics

    def ask(self, request: AskRequest) -> AskResponse:
        started = time.perf_counter()

        cached_answer = self.cache.get_ask(
            request.query,
            mode=request.mode,
            filters=request.filters,
            use_reranker=request.use_reranker,
            top_k=request.top_k,
            min_score=request.min_score,
        )
        if cached_answer is not None:
            if self.metrics is not None:
                self.metrics.increment("rag_llm_calls_saved_total")
            return cached_answer.model_copy(
                update={
                    "cache_hit": True,
                    "llm_called": False,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 3),
                }
            )

        sources = self._retrieve_sources(request)
        if self.metrics is not None:
            self.metrics.increment("rag_llm_calls_total")
        answer = self.llm.generate(request.query, sources)
        citations = _build_citations(sources)
        latency_ms = round((time.perf_counter() - started) * 1000, 3)

        response = AskResponse(
            answer=answer,
            citations=citations,
            sources=sources,
            cache_hit=False,
            llm_called=True,
            provider=self.llm.name,
            latency_ms=latency_ms,
        )
        self.cache.set_ask(
            request.query,
            response,
            mode=request.mode,
            filters=request.filters,
            use_reranker=request.use_reranker,
            top_k=request.top_k,
            min_score=request.min_score,
        )
        return response

    def ask_stream(self, request: AskRequest) -> Iterator[str]:
        """Yield Server-Sent Events: metadata/sources, token chunks, and completion summary."""
        started = time.perf_counter()

        cached_answer = self.cache.get_ask(
            request.query,
            mode=request.mode,
            filters=request.filters,
            use_reranker=request.use_reranker,
            top_k=request.top_k,
            min_score=request.min_score,
        )
        if cached_answer is not None:
            if self.metrics is not None:
                self.metrics.increment("rag_llm_calls_saved_total")
            yield _sse_event(
                "sources",
                {
                    "citations": [c.model_dump() for c in cached_answer.citations],
                    "cache_hit": True,
                    "llm_called": False,
                    "provider": cached_answer.provider,
                },
            )
            yield _sse_event("token", {"text": cached_answer.answer})
            yield _sse_event(
                "done",
                {"latency_ms": round((time.perf_counter() - started) * 1000, 3)},
            )
            return

        sources = self._retrieve_sources(request)
        citations = _build_citations(sources)
        yield _sse_event(
            "sources",
            {
                "citations": [c.model_dump() for c in citations],
                "cache_hit": False,
                "llm_called": True,
                "provider": self.llm.name,
            },
        )

        if self.metrics is not None:
            self.metrics.increment("rag_llm_calls_total")

        collected: list[str] = []
        for chunk in self.llm.stream(request.query, sources):
            collected.append(chunk)
            yield _sse_event("token", {"text": chunk})

        full_answer = "".join(collected).strip()
        latency_ms = round((time.perf_counter() - started) * 1000, 3)

        response = AskResponse(
            answer=full_answer,
            citations=citations,
            sources=sources,
            cache_hit=False,
            llm_called=True,
            provider=self.llm.name,
            latency_ms=latency_ms,
        )
        self.cache.set_ask(
            request.query,
            response,
            mode=request.mode,
            filters=request.filters,
            use_reranker=request.use_reranker,
            top_k=request.top_k,
            min_score=request.min_score,
        )
        yield _sse_event("done", {"latency_ms": latency_ms})

    def _retrieve_sources(self, request: AskRequest) -> list[SearchResult]:
        cached_search = self.cache.get_search(
            request.query,
            mode=request.mode,
            filters=request.filters,
            use_reranker=request.use_reranker,
        )
        if cached_search is not None:
            return [item for item in cached_search if item.score >= request.min_score][
                : request.top_k
            ]

        full_results = self.engine.search(
            request.query,
            top_k=100,
            mode=request.mode,
            filters=request.filters,
            min_score=0.0,
            use_reranker=request.use_reranker,
        )
        self.cache.set_search(
            request.query,
            full_results,
            mode=request.mode,
            filters=request.filters,
            use_reranker=request.use_reranker,
        )
        return [item for item in full_results if item.score >= request.min_score][: request.top_k]


def _build_citations(sources: list[SearchResult]) -> list[Citation]:
    return [
        Citation(
            index=idx,
            document_id=source.id,
            score=source.score,
            metadata=source.metadata,
        )
        for idx, source in enumerate(sources, start=1)
    ]


def _format_rag_prompt(query: str, contexts: list[SearchResult]) -> str:
    blocks = [
        f"[{idx}] (id={ctx.id}, score={ctx.score}) {ctx.text}"
        for idx, ctx in enumerate(contexts, start=1)
    ]
    context_text = "\n".join(blocks)
    return f"Context:\n{context_text}\n\nQuestion: {query}\nAnswer:"


def _sse_event(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _parse_openai_sse(response: httpx.Response) -> Iterator[str]:
    for line in response.iter_lines():
        if not line or not line.startswith("data:"):
            continue
        payload = line.removeprefix("data:").strip()
        if payload == "[DONE]":
            break
        chunk = json.loads(payload)
        delta = chunk["choices"][0].get("delta", {})
        content = delta.get("content")
        if content:
            yield str(content)


def _parse_ollama_ndjson(response: httpx.Response) -> Iterator[str]:
    for line in response.iter_lines():
        if not line:
            continue
        chunk = json.loads(line)
        content = chunk.get("message", {}).get("content")
        if content:
            yield str(content)
        if chunk.get("done"):
            break


def build_llm_provider(settings: Settings) -> LLMProvider:
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai")
        return OpenAILLMProvider(
            api_key=settings.openai_api_key,
            model=settings.openai_chat_model,
            base_url=settings.openai_base_url,
            timeout=settings.provider_timeout_seconds,
        )
    if settings.llm_provider == "ollama":
        return OllamaLLMProvider(
            model=settings.ollama_chat_model,
            base_url=settings.ollama_base_url,
            timeout=settings.provider_timeout_seconds,
        )
    return ExtractiveLLMProvider()
