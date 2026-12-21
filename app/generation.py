import time
from typing import Protocol

import httpx

from app.cache import SemanticCache
from app.config import Settings
from app.retrieval import HybridSearchEngine
from app.schemas import AskRequest, AskResponse, Citation, SearchResult
from app.text import split_sentences, tokenize

_SYSTEM_PROMPT = (
    "You are an enterprise RAG assistant. Answer strictly based on the provided context "
    "snippets. Cite sources inline using [1], [2], etc. If the context does not contain "
    "sufficient information, state that clearly without fabricating facts."
)


class LLMProvider(Protocol):
    @property
    def name(self) -> str: ...

    def generate(self, query: str, contexts: list[SearchResult]) -> str: ...


class ExtractiveLLMProvider:
    """Zero-dependency grounded answer synthesizer with inline source citations.

    Selects the highest-overlap sentences from retrieved documents so /ask works
    deterministically offline and in CI without requiring an external LLM API key.
    """

    @property
    def name(self) -> str:
        return "extractive"

    def generate(self, query: str, contexts: list[SearchResult]) -> str:
        if not contexts:
            return "Não encontrei contexto relevante na base indexada para responder à consulta."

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


class OpenAILLMProvider:
    """OpenAI-compatible chat completion provider for grounded RAG generation."""

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 15.0,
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
            return "Não encontrei contexto relevante na base indexada para responder à consulta."

        user_prompt = _format_rag_prompt(query, contexts)
        payload = {
            "model": self._model,
            "temperature": 0.1,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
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


class OllamaLLMProvider:
    """Local Ollama chat generation provider for self-hosted enterprise RAG."""

    def __init__(
        self,
        model: str = "llama3.2",
        base_url: str = "http://localhost:11434",
        timeout: float = 15.0,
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
            return "Não encontrei contexto relevante na base indexada para responder à consulta."

        user_prompt = _format_rag_prompt(query, contexts)
        payload = {
            "model": self._model,
            "stream": False,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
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


class RAGPipeline:
    """End-to-end Retrieval-Augmented Generation pipeline with semantic cache and citations."""

    def __init__(
        self,
        engine: HybridSearchEngine,
        cache: SemanticCache,
        llm: LLMProvider,
    ) -> None:
        self.engine = engine
        self.cache = cache
        self.llm = llm

    def ask(self, request: AskRequest) -> AskResponse:
        started = time.perf_counter()
        cached = self.cache.get(
            request.query,
            filters=request.filters,
            use_reranker=request.use_reranker,
        )
        cache_hit = cached is not None

        if cached is not None:
            sources = [item for item in cached if item.score >= request.min_score][: request.top_k]
        else:
            full_results = self.engine.search(
                request.query,
                top_k=100,
                filters=request.filters,
                min_score=0.0,
                use_reranker=request.use_reranker,
            )
            self.cache.set(
                request.query,
                full_results,
                filters=request.filters,
                use_reranker=request.use_reranker,
            )
            sources = [item for item in full_results if item.score >= request.min_score][
                : request.top_k
            ]

        answer = self.llm.generate(request.query, sources)
        citations = [
            Citation(
                index=idx,
                document_id=source.id,
                score=source.score,
                metadata=source.metadata,
            )
            for idx, source in enumerate(sources, start=1)
        ]
        latency_ms = round((time.perf_counter() - started) * 1000, 3)

        return AskResponse(
            answer=answer,
            citations=citations,
            sources=sources,
            cache_hit=cache_hit,
            provider=self.llm.name,
            latency_ms=latency_ms,
        )


def _format_rag_prompt(query: str, contexts: list[SearchResult]) -> str:
    blocks = [
        f"[{idx}] (id={ctx.id}, score={ctx.score}) {ctx.text}"
        for idx, ctx in enumerate(contexts, start=1)
    ]
    context_text = "\n".join(blocks)
    return f"Context:\n{context_text}\n\nQuestion: {query}\nAnswer:"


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
