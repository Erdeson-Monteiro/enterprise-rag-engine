"""Retrieval engine and RAG pipeline, with real components and lexical models."""

import json
from collections.abc import Iterator
from typing import Any

import pytest

from app.cache import InMemoryCacheBackend, SemanticCache
from app.embeddings import LexicalHashEmbedding, LexicalSparseEmbedding
from app.generation import NO_CONTEXT_ANSWER, ExtractiveProvider, LLMProvider
from app.observability import Metrics
from app.pipeline import RAGPipeline
from app.reranker import Reranker
from app.resilience import DependencyError
from app.retrieval import HybridSearchEngine
from app.schemas import AskRequest, Document, SearchRequest, SearchResult
from app.stores import QdrantVectorStore
from tests.doubles import FlakyQdrant, ScriptedLLM

DOCUMENTS = [
    Document(id="mfa", text="A VPN corporativa exige MFA.", metadata={"team": "sec"}),
    Document(id="ferias", text="Férias são pedidas no portal Gente.", metadata={"team": "hr"}),
    Document(id="backup", text="O backup do banco roda às 02h.", metadata={"team": "sre"}),
]


class CountingEmbedder(LexicalHashEmbedding):
    def __init__(self) -> None:
        super().__init__(size=128)
        self.queries = 0

    def embed_query(self, text: str) -> list[float]:
        self.queries += 1
        return super().embed_query(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [LexicalHashEmbedding.embed_query(self, text) for text in texts]


class FixedScoreReranker:
    """Calibrated reranker that gives every candidate the same relevance."""

    provider_name = "fixed"
    is_calibrated = True

    def __init__(self, relevance: float) -> None:
        self.relevance = relevance
        self.candidates_seen: list[int] = []

    def rerank(self, query: str, candidates: list[SearchResult], top_k: int) -> list[SearchResult]:
        self.candidates_seen.append(len(candidates))
        return [c.model_copy(update={"score": self.relevance}) for c in candidates[:top_k]]


def make_engine(
    documents: list[Document] = DOCUMENTS, *, reranker: Reranker | None = None, **options: Any
) -> HybridSearchEngine:
    embedder = CountingEmbedder()
    store = QdrantVectorStore(
        FlakyQdrant(), collection="docs", vector_size=128, embedding_model="m", embedded=True
    )
    engine = HybridSearchEngine(
        store=store,
        embedder=embedder,
        sparse_embedder=LexicalSparseEmbedding(),
        reranker=reranker,
        **options,
    )
    engine.upsert(documents)
    return engine


def make_pipeline(
    engine: HybridSearchEngine | None = None, llm: LLMProvider | None = None, **options: Any
) -> RAGPipeline:
    return RAGPipeline(
        engine=engine or make_engine(),
        cache=SemanticCache(InMemoryCacheBackend()),
        llm=llm or ExtractiveProvider(),
        **options,
    )


def parse_events(stream: Iterator[str]) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in "".join(stream).strip().split("\n\n"):
        name, data = block.split("\n")
        events.append((name.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_long_documents_are_indexed_as_traceable_chunks() -> None:
    engine = make_engine([Document(id="manual", text="Frase do manual. " * 60)], chunk_size=200)

    chunks = engine.get("manual")

    assert len(chunks) > 3
    assert chunks[2].id == "manual:chunk-2"
    assert chunks[2].metadata == {
        "parent_id": "manual",
        "chunk_index": "2",
        "total_chunks": str(len(chunks)),
    }


@pytest.mark.parametrize("mode", ["hybrid", "dense", "sparse"])
def test_every_mode_finds_the_document_and_applies_filters(mode: Any) -> None:
    engine = make_engine()

    assert engine.search("backup do banco", mode=mode, top_k=1)[0].id == "backup"
    filtered = engine.search("backup do banco", mode=mode, filters={"team": "hr"})
    assert {result.id for result in filtered} <= {"ferias"}


def test_reranker_scores_a_bounded_number_of_candidates() -> None:
    reranker = FixedScoreReranker(0.9)
    documents = [Document(id=f"d{i}", text=f"política número {i}") for i in range(60)]
    engine = make_engine(documents, reranker=reranker, rerank_candidates=20)

    make_pipeline(engine).search(SearchRequest(query="política", top_k=5))

    assert reranker.candidates_seen == [20]


def test_query_is_embedded_once_per_request() -> None:
    engine = make_engine()
    embedder = engine.embedder
    assert isinstance(embedder, CountingEmbedder)
    pipeline = make_pipeline(engine)

    pipeline.search(SearchRequest(query="backup do banco"))
    assert embedder.queries == 1
    pipeline.ask(AskRequest(query="quem exige MFA"))
    assert embedder.queries == 2


def test_cached_results_serve_smaller_requests_and_the_ask_endpoint() -> None:
    metrics = Metrics()
    pipeline = make_pipeline(metrics=metrics)
    first = pipeline.search(SearchRequest(query="backup do banco", top_k=3))

    second = pipeline.search(SearchRequest(query="Backup do banco", top_k=1))
    pipeline.ask(AskRequest(query="backup do banco"))

    assert not first.cache_hit
    assert second.cache_hit
    assert second.results == first.results[:1]


def test_min_score_filters_results_without_a_separate_cache_entry() -> None:
    pipeline = make_pipeline()
    everything = pipeline.search(SearchRequest(query="backup do banco"))

    best_only = pipeline.search(SearchRequest(query="backup do banco", min_score=1.0))

    assert len(everything.results) == 3
    assert best_only.cache_hit
    assert [result.id for result in best_only.results] == ["backup"]


def test_answer_cites_only_the_sources_it_used() -> None:
    response = make_pipeline(llm=ScriptedLLM(("O backup roda às 02h ", "[1]."))).ask(
        AskRequest(query="quando roda o backup do banco")
    )

    assert response.answer == "O backup roda às 02h [1]."
    assert [citation.document_id for citation in response.citations] == ["backup"]
    assert len(response.sources) == 3
    assert response.llm_called


def test_repeated_question_skips_the_llm() -> None:
    llm, metrics = ScriptedLLM(), Metrics()
    pipeline = make_pipeline(llm=llm, metrics=metrics)

    first = pipeline.ask(AskRequest(query="Quando roda o backup?"))
    second = pipeline.ask(AskRequest(query="quando roda o backup"))

    assert (llm.calls, first.llm_called, second.llm_called) == (1, True, False)
    assert second.cache_hit
    assert second.answer == first.answer
    assert "rag_llm_calls_saved_total 1.0" in metrics.render().decode()


def test_local_extraction_is_not_reported_as_an_llm_call() -> None:
    assert not make_pipeline().ask(AskRequest(query="backup do banco")).llm_called


@pytest.mark.parametrize(
    ("relevance", "request_options", "answered"),
    [
        (0.001, {}, False),  # Below ASK_MIN_SCORE: nothing in the corpus answers it.
        (0.5, {}, True),
        (0.001, {"min_score": 0.0}, True),  # The request wins over the default.
        (0.5, {"min_score": 0.9}, False),
        (0.001, {"use_reranker": False}, True),  # Fusion scores are not absolute relevance.
    ],
)
def test_questions_without_relevant_sources_do_not_reach_the_llm(
    relevance: float, request_options: dict[str, Any], answered: bool
) -> None:
    llm = ScriptedLLM()
    engine = make_engine(reranker=FixedScoreReranker(relevance))
    pipeline = make_pipeline(engine, llm, ask_min_score=0.01)

    response = pipeline.ask(AskRequest(query="qual a capital da Mongólia", **request_options))

    assert llm.calls == int(answered)
    assert (response.answer == NO_CONTEXT_ANSWER) is not answered
    assert bool(response.sources) is answered


def test_empty_llm_answer_is_an_error_and_is_not_cached() -> None:
    llm = ScriptedLLM((" ",))
    pipeline = make_pipeline(llm=llm)

    for _ in range(2):
        with pytest.raises(DependencyError, match="empty answer"):
            pipeline.ask(AskRequest(query="backup"))
    assert llm.calls == 2


def test_stream_delivers_sources_tokens_and_citations_then_replays_from_cache() -> None:
    llm = ScriptedLLM(("O backup ", "roda às 02h [1]."))
    pipeline = make_pipeline(llm=llm)
    request = AskRequest(query="quando roda o backup do banco")

    live = parse_events(pipeline.ask_stream(request))
    replay = parse_events(pipeline.ask_stream(request))

    assert [name for name, _ in live] == ["sources", "token", "token", "done"]
    assert live[0][1]["sources"][0]["document_id"] == "backup"
    assert live[-1][1]["citations"][0]["index"] == 1
    assert live[-1][1]["llm_called"] is True

    assert [name for name, _ in replay] == ["sources", "token", "done"]
    assert replay[0][1]["cache_hit"] is True
    assert replay[1][1]["text"] == "O backup roda às 02h [1]."
    assert llm.calls == 1


@pytest.mark.parametrize("fail_after", [0, 1])
def test_failure_during_the_stream_is_reported_and_never_cached(fail_after: int) -> None:
    llm = ScriptedLLM(("parcial ", "[1]."), fail_after=fail_after)
    pipeline = make_pipeline(llm=llm)
    request = AskRequest(query="quando roda o backup")

    events = parse_events(pipeline.ask_stream(request))
    assert events[-1] == ("error", {"detail": "llm unavailable: HTTP 500"})
    assert "done" not in dict(events)

    llm.fail_after = -1
    assert dict(parse_events(pipeline.ask_stream(request)))["done"]["llm_called"] is True


def test_stream_without_relevant_sources_says_so() -> None:
    engine = make_engine(reranker=FixedScoreReranker(0.0))
    events = parse_events(
        make_pipeline(engine, ask_min_score=0.01).ask_stream(AskRequest(query="Mongólia"))
    )

    assert dict(events)["sources"]["sources"] == []
    assert dict(events)["token"]["text"] == NO_CONTEXT_ANSWER
