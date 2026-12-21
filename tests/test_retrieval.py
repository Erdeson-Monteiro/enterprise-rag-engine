from types import SimpleNamespace
from typing import Any

import pytest

from app.embeddings import (
    FastEmbedDenseEmbedding,
    FastEmbedSparseEmbedding,
    LexicalHashBaseline,
    cosine_similarity,
)
from app.reranker import FastEmbedCrossEncoderReranker, LexicalCrossReranker
from app.retrieval import HybridSearchEngine
from app.schemas import Document, SearchResult
from app.text import chunk_text, normalize_text, tokenize
from eval.evaluate import run_benchmark


class FakeDenseModel:
    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[3.0, 4.0] for _ in texts]

    def query_embed(self, queries: list[str]) -> list[list[float]]:
        return [[0.6, 0.8] for _ in queries]


class FakeSparseModel:
    def embed(self, texts: list[str]) -> list[Any]:
        return [SimpleNamespace(indices=[10, 20], values=[1.5, 0.5]) for _ in texts]

    def query_embed(self, queries: list[str]) -> list[Any]:
        return [SimpleNamespace(indices=[10], values=[1.0]) for _ in queries]


class FakeCrossEncoder:
    def rerank(self, query: str, documents: list[str]) -> list[float]:
        # Higher logit for documents mentioning "FIDO2"
        return [3.0 if "FIDO2" in doc else -2.0 for doc in documents]


def test_normalize_and_tokenize_strip_accents() -> None:
    expected = "seguranca corporativa e essencial!"
    assert normalize_text("Segurança Corporativa É Essencial!") == expected
    assert tokenize("Política de Férias — Ação") == ["politica", "de", "ferias", "acao"]


def test_lexical_hash_baseline_is_deterministic_and_accent_invariant() -> None:
    embedder = LexicalHashBaseline(size=128)
    v1 = embedder.embed("Política de segurança corporativa")
    v2 = embedder.embed("politica de seguranca corporativa")
    assert len(v1) == 128
    assert cosine_similarity(v1, v2) == pytest.approx(1.0, abs=1e-6)


def test_fastembed_wrappers_normalize_vectors_and_calibrate_logits() -> None:
    dense = FastEmbedDenseEmbedding(model=FakeDenseModel())
    assert dense.dimension == 2
    assert dense.embed("hello") == pytest.approx([0.6, 0.8])
    assert dense.embed_query("hello") == pytest.approx([0.6, 0.8])

    sparse = FastEmbedSparseEmbedding(model=FakeSparseModel())
    sv = sparse.embed("hello")
    assert sv.indices == [10, 20]
    assert sv.values == [1.5, 0.5]

    reranker = FastEmbedCrossEncoderReranker(model=FakeCrossEncoder())
    candidates = [
        SearchResult(id="1", text="Senha simples sem token", score=0.8, metadata={}),
        SearchResult(id="2", text="Acesso com chave FIDO2 obrigatória", score=0.5, metadata={}),
    ]
    ranked = reranker.rerank("chave FIDO2", candidates, top_k=2)
    assert ranked[0].id == "2"
    assert 0.9 < ranked[0].score < 1.0
    assert 0.0 < ranked[1].score < 0.2


def test_cosine_similarity_raises_on_dimension_mismatch() -> None:
    with pytest.raises(ValueError, match="dimension mismatch"):
        cosine_similarity([1.0, 0.0], [1.0])


def test_chunk_text_splits_long_document_with_overlap() -> None:
    text = (
        "Primeira sentença sobre políticas de acesso. "
        "Segunda sentença sobre autenticação multifator obrigatória. "
        "Terceira sentença sobre auditoria de logs corporativos."
    )
    chunks = chunk_text(text, chunk_size=80, chunk_overlap=20)
    assert len(chunks) >= 2
    assert all(len(chunk) <= 80 for chunk in chunks)


def test_bm25_handles_punctuation_only_documents_without_crashing() -> None:
    engine = HybridSearchEngine(vector_size=64)
    engine.upsert([Document(id="punct", text="!!! ??? ---", metadata={})])
    results = engine.search("seguranca", top_k=5)
    assert isinstance(results, list)


def test_rrf_and_weighted_fusion_rank_relevant_document_first() -> None:
    docs = [
        Document(id="1", text="Manual de férias e descanso anual do RH", metadata={"dept": "hr"}),
        Document(
            id="2",
            text="Política de segurança exige autenticação multifator MFA",
            metadata={"dept": "it"},
        ),
    ]
    for strategy in ("weighted", "rrf"):
        engine = HybridSearchEngine(
            vector_size=128,
            fusion_strategy=strategy,
            reranker=LexicalCrossReranker(),
        )
        engine.upsert(docs)
        results = engine.search("autenticacao multifator MFA", top_k=2)
        assert results[0].id == "2"
        assert results[0].scores is not None
        assert results[0].scores.rerank is not None


def test_offline_evaluation_benchmark_runs_cleanly_on_hard_dataset() -> None:
    reports = run_benchmark(provider="lexical_hash")
    assert len(reports) == 5
    for report in reports:
        assert report.queries == 48
        assert "semantic_paraphrase" in report.by_category_r1
        assert "exact_technical" in report.by_category_r1
        assert "hard_negative" in report.by_category_r1
