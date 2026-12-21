from collections.abc import Iterator

import httpx
import pytest

from app.cache import SemanticCache
from app.config import Settings
from app.embeddings import OllamaEmbedding, OpenAIEmbedding, build_embedder
from app.generation import (
    ExtractiveLLMProvider,
    OllamaLLMProvider,
    OpenAILLMProvider,
    RAGPipeline,
    build_llm_provider,
)
from app.retrieval import HybridSearchEngine
from app.schemas import AskRequest, Document, SearchResult


class CountingLLM:
    """Test double that counts generate() invocations to verify semantic answer caching."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def name(self) -> str:
        return "counting-llm"

    def generate(self, query: str, contexts: list[SearchResult]) -> str:
        self.calls += 1
        return f"Resposta #{self.calls} baseada em {contexts[0].id} [1]."

    def stream(self, query: str, contexts: list[SearchResult]) -> Iterator[str]:
        yield self.generate(query, contexts)


def _sample_contexts() -> list[SearchResult]:
    return [
        SearchResult(
            id="sec-mfa",
            text="A política exige autenticação multifator (MFA) na VPN. Evite senhas fracas.",
            score=0.91,
            metadata={"department": "security"},
        )
    ]


def test_extractive_llm_provider_generate_and_stream() -> None:
    provider = ExtractiveLLMProvider()
    assert provider.name == "extractive"
    answer = provider.generate("autenticação multifator VPN", _sample_contexts())
    assert "[1]" in answer
    assert "MFA" in answer

    streamed = "".join(provider.stream("autenticação multifator VPN", _sample_contexts()))
    assert streamed == answer

    empty = provider.generate("qualquer coisa", [])
    assert "Não encontrei contexto relevante" in empty


def test_rag_pipeline_skips_llm_on_semantic_answer_cache_hit() -> None:
    engine = HybridSearchEngine(vector_size=64)
    engine.upsert([Document(id="sec-1", text="MFA é obrigatório na VPN corporativa", metadata={})])
    cache = SemanticCache(threshold=0.90, vector_size=64)
    llm = CountingLLM()
    pipeline = RAGPipeline(engine=engine, cache=cache, llm=llm)

    first = pipeline.ask(AskRequest(query="MFA obrigatório na VPN?"))
    assert first.cache_hit is False
    assert first.llm_called is True
    assert llm.calls == 1

    # Second equivalent query hits ask cache and does NOT invoke llm.generate() again!
    second = pipeline.ask(AskRequest(query="MFA obrigatorio na VPN?"))
    assert second.cache_hit is True
    assert second.llm_called is False
    assert second.answer == first.answer
    assert llm.calls == 1


def test_openai_embedding_and_llm_sync_and_stream_via_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [3.0, 4.0]}]})
        if request.url.path.endswith("/chat/completions"):
            if b'"stream": true' in request.content or b'"stream":true' in request.content:
                sse_body = (
                    'data: {"choices":[{"delta":{"content":"MFA "}}]}\n\n'
                    'data: {"choices":[{"delta":{"content":"[1]."}}]}\n\n'
                    "data: [DONE]\n\n"
                )
                return httpx.Response(200, text=sse_body)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "MFA é obrigatório na VPN [1]."}}]},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        embedder = OpenAIEmbedding(api_key="test-key", dimension=2, client=client)
        assert embedder.embed("mfa") == pytest.approx([0.6, 0.8])

        llm = OpenAILLMProvider(api_key="test-key", model="gpt-4o-mini", client=client)
        assert llm.name == "openai:gpt-4o-mini"
        expected_ans = "MFA é obrigatório na VPN [1]."
        assert llm.generate("Preciso de MFA?", _sample_contexts()) == expected_ans
        assert "".join(llm.stream("Preciso de MFA?", _sample_contexts())) == "MFA [1]."


def test_ollama_embedding_and_llm_sync_and_stream_via_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/embed"):
            return httpx.Response(200, json={"embeddings": [[0.0, 5.0]]})
        if request.url.path.endswith("/api/chat"):
            if b'"stream": true' in request.content or b'"stream":true' in request.content:
                ndjson = (
                    '{"message":{"content":"Use MFA "},"done":false}\n'
                    '{"message":{"content":"[1]."},"done":true}\n'
                )
                return httpx.Response(200, text=ndjson)
            return httpx.Response(200, json={"message": {"content": "Use MFA na VPN [1]."}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        embedder = OllamaEmbedding(model="nomic-embed-text", dimension=2, client=client)
        assert embedder.embed("vpn") == pytest.approx([0.0, 1.0])

        llm = OllamaLLMProvider(model="llama3.2", client=client)
        assert llm.name == "ollama:llama3.2"
        assert llm.generate("VPN?", _sample_contexts()) == "Use MFA na VPN [1]."
        assert "".join(llm.stream("VPN?", _sample_contexts())) == "Use MFA [1]."


def test_provider_factories_require_api_key_for_openai() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_embedder(Settings(embedding_provider="openai", openai_api_key=""))

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_llm_provider(Settings(llm_provider="openai", openai_api_key=""))
