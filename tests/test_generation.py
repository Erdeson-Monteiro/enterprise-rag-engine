import httpx
import pytest

from app.config import Settings
from app.embeddings import OllamaEmbedding, OpenAIEmbedding, build_embedder
from app.generation import (
    ExtractiveLLMProvider,
    OllamaLLMProvider,
    OpenAILLMProvider,
    build_llm_provider,
)
from app.schemas import SearchResult


def _sample_contexts() -> list[SearchResult]:
    return [
        SearchResult(
            id="sec-mfa",
            text="A política exige autenticação multifator (MFA) na VPN. Evite senhas fracas.",
            score=0.91,
            metadata={"department": "security"},
        )
    ]


def test_extractive_llm_provider_cites_sources_and_handles_empty_context() -> None:
    provider = ExtractiveLLMProvider()
    assert provider.name == "extractive"
    answer = provider.generate("autenticação multifator VPN", _sample_contexts())
    assert "[1]" in answer
    assert "MFA" in answer

    empty = provider.generate("qualquer coisa", [])
    assert "Não encontrei contexto relevante" in empty


def test_openai_embedding_and_llm_providers_via_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/embeddings"):
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [3.0, 4.0]}]},
            )
        if request.url.path.endswith("/chat/completions"):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": "MFA é obrigatório na VPN [1]."}}]},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        embedder = OpenAIEmbedding(api_key="test-key", dimension=2, client=client)
        vector = embedder.embed("mfa")
        assert vector == pytest.approx([0.6, 0.8])

        llm = OpenAILLMProvider(api_key="test-key", model="gpt-4o-mini", client=client)
        assert llm.name == "openai:gpt-4o-mini"
        answer = llm.generate("Preciso de MFA?", _sample_contexts())
        assert answer == "MFA é obrigatório na VPN [1]."


def test_ollama_embedding_and_llm_providers_via_mock_transport() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/api/embed"):
            return httpx.Response(200, json={"embeddings": [[0.0, 5.0]]})
        if request.url.path.endswith("/api/chat"):
            return httpx.Response(200, json={"message": {"content": "Use MFA na VPN [1]."}})
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        embedder = OllamaEmbedding(model="nomic-embed-text", dimension=2, client=client)
        assert embedder.embed("vpn") == pytest.approx([0.0, 1.0])

        llm = OllamaLLMProvider(model="llama3.2", client=client)
        assert llm.name == "ollama:llama3.2"
        assert llm.generate("VPN?", _sample_contexts()) == "Use MFA na VPN [1]."


def test_provider_factories_require_api_key_for_openai() -> None:
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_embedder(Settings(embedding_provider="openai", openai_api_key=""))

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_llm_provider(Settings(llm_provider="openai", openai_api_key=""))
