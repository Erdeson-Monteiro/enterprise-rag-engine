import pytest

from app.embeddings import HashEmbedding, cosine_similarity
from app.reranker import LexicalCrossReranker
from app.retrieval import HybridSearchEngine
from app.schemas import Document
from app.text import chunk_text, normalize_text, tokenize
from eval.evaluate import run_benchmark


def test_normalize_and_tokenize_strip_accents() -> None:
    expected = "seguranca corporativa e essencial!"
    assert normalize_text("Segurança Corporativa É Essencial!") == expected
    assert tokenize("Política de Férias — Ação") == ["politica", "de", "ferias", "acao"]


def test_hash_embedding_is_deterministic_and_accent_invariant() -> None:
    embedder = HashEmbedding(size=128)
    v1 = embedder.embed("Política de segurança corporativa")
    v2 = embedder.embed("politica de seguranca corporativa")
    assert len(v1) == 128
    assert cosine_similarity(v1, v2) == pytest.approx(1.0, abs=1e-6)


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


def test_offline_evaluation_benchmark_runs_cleanly() -> None:
    reports = run_benchmark()
    assert len(reports) == 6
    hybrid_reranked = next(r for r in reports if r.mode == "Hybrid (Weighted) + Reranker")
    assert hybrid_reranked.recall_at_1 >= 0.9
    assert hybrid_reranked.mrr_at_5 >= 0.9
