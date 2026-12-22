"""Benchmark of retrieval, abstention and cache safety on the same code the API runs.

Models, fusion and cutoffs come from the environment, as in the API, so a configuration can be
evaluated before it goes live. Vectors stay in an embedded Qdrant that is discarded at the end.
"""

import argparse
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from app.cache import InMemoryCacheBackend, SemanticCache
from app.config import Settings
from app.embeddings import (
    Embedder,
    SparseEmbedder,
    build_embedder,
    build_sparse_embedder,
    cosine_similarity,
)
from app.reranker import Reranker, build_reranker
from app.retrieval import HybridSearchEngine
from app.schemas import AskRequest, Document, SearchResult
from app.stores import SearchMode, build_vector_store

DATASET_PATH = Path(__file__).with_name("dataset.json")
OFFLINE_MODELS = {
    "embedding_provider": "lexical_hash",
    "sparse_provider": "lexical_tf",
    "reranker_provider": "lexical",
}
_DEPTH = 5


@dataclass(frozen=True)
class Models:
    dense: Embedder
    sparse: SparseEmbedder
    reranker: Reranker | None


@dataclass(frozen=True)
class Mode:
    label: str
    search: SearchMode
    fusion: Literal["rrf", "weighted"] = "rrf"
    rerank: bool = False


MODES = (
    Mode("BM25", "sparse"),
    Mode("Denso", "dense"),
    Mode("Híbrido (ponderado)", "hybrid", fusion="weighted"),
    Mode("Híbrido (RRF)", "hybrid"),
    Mode("Híbrido (RRF) + cross-encoder", "hybrid", rerank=True),
)


@dataclass(frozen=True)
class RetrievalReport:
    mode: str
    recall_at_1: float
    interval_at_1: tuple[float, float]
    recall_at_3: float
    recall_at_5: float
    mrr: float
    ndcg: float
    recall_at_1_by_category: dict[str, float]
    p50_ms: float
    p95_ms: float


@dataclass(frozen=True)
class AbstentionReport:
    """What `/ask` does with ASK_MIN_SCORE, when a calibrated reranker is active."""

    answerable: int
    answerable_kept: int
    unanswerable: int
    unanswerable_refused: int


@dataclass(frozen=True)
class CacheReport:
    """Hits among pairs with the same answer (wanted) and with different answers (wrong)."""

    same_answer: int
    hits: int
    different_answer: int
    wrong_hits_without_guard: int
    wrong_hits: int


@dataclass(frozen=True)
class Benchmark:
    settings: Settings
    retrieval: list[RetrievalReport]
    abstention: AbstentionReport | None
    cache: CacheReport


def run_benchmark(settings: Settings, dataset_path: Path = DATASET_PATH) -> Benchmark:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    documents = [Document.model_validate(item) for item in data["documents"]]
    queries: list[dict[str, Any]] = data["queries"]
    models = Models(
        build_embedder(settings), build_sparse_embedder(settings), build_reranker(settings)
    )

    retrieval: list[RetrievalReport] = []
    abstention = None
    for mode in MODES:
        if mode.rerank and models.reranker is None:
            continue
        engine = _build_engine(settings, models, mode)
        try:
            engine.upsert(documents)
            rankings, latencies = _search_all(engine, mode, [q["query"] for q in queries])
            retrieval.append(_score_rankings(mode.label, queries, rankings, latencies))
            if mode.rerank and models.reranker is not None and models.reranker.is_calibrated:
                refusals, _ = _search_all(engine, mode, data["unanswerable_queries"])
                abstention = _score_abstention(settings, queries, rankings, refusals)
        finally:
            engine.close()
    return Benchmark(
        settings, retrieval, abstention, _score_cache(settings, models.dense, data["cache_pairs"])
    )


def _build_engine(settings: Settings, models: Models, mode: Mode) -> HybridSearchEngine:
    isolated = settings.model_copy(
        update={"vector_store_backend": "memory", "fusion_strategy": mode.fusion}
    )
    return HybridSearchEngine(
        store=build_vector_store(
            isolated,
            vector_size=models.dense.dimension,
            embedding_model=models.dense.provider_name,
        ),
        embedder=models.dense,
        sparse_embedder=models.sparse,
        reranker=models.reranker,
        rerank_candidates=settings.rerank_candidates,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )


def _search_all(
    engine: HybridSearchEngine, mode: Mode, queries: list[str]
) -> tuple[list[list[SearchResult]], list[float]]:
    rankings, latencies = [], []
    for query in queries:
        started = time.perf_counter()
        rankings.append(
            engine.search(query, top_k=_DEPTH, mode=mode.search, use_reranker=mode.rerank)
        )
        latencies.append((time.perf_counter() - started) * 1000)
    return rankings, latencies


def _score_rankings(
    label: str,
    queries: list[dict[str, Any]],
    rankings: list[list[SearchResult]],
    latencies: list[float],
) -> RetrievalReport:
    relevance = [
        relevance_of(ranking, set(query["relevant_ids"]))
        for query, ranking in zip(queries, rankings, strict=True)
    ]
    hits_at_1 = [any(flags[:1]) for flags in relevance]
    by_category: dict[str, list[bool]] = defaultdict(list)
    for query, hit in zip(queries, hits_at_1, strict=True):
        by_category[query["category"]].append(hit)
    ideal = [min(len(query["relevant_ids"]), _DEPTH) for query in queries]
    return RetrievalReport(
        mode=label,
        recall_at_1=statistics.mean(hits_at_1),
        interval_at_1=wilson_interval(sum(hits_at_1), len(hits_at_1)),
        recall_at_3=statistics.mean(any(flags[:3]) for flags in relevance),
        recall_at_5=statistics.mean(any(flags) for flags in relevance),
        mrr=statistics.mean(map(reciprocal_rank, relevance)),
        ndcg=statistics.mean(map(ndcg, relevance, ideal)),
        recall_at_1_by_category={key: statistics.mean(v) for key, v in sorted(by_category.items())},
        p50_ms=statistics.median(latencies),
        p95_ms=statistics.quantiles(latencies, n=20)[-1],
    )


def _score_abstention(
    settings: Settings,
    queries: list[dict[str, Any]],
    rankings: list[list[SearchResult]],
    unanswerable_rankings: list[list[SearchResult]],
) -> AbstentionReport:
    sources_per_question = AskRequest.model_fields["top_k"].default

    def sources(ranking: list[SearchResult]) -> list[SearchResult]:
        return [r for r in ranking[:sources_per_question] if r.score >= settings.ask_min_score]

    kept = [
        any(relevance_of(sources(ranking), set(query["relevant_ids"])))
        for query, ranking in zip(queries, rankings, strict=True)
    ]
    refused = [not sources(ranking) for ranking in unanswerable_rankings]
    return AbstentionReport(len(kept), sum(kept), len(refused), sum(refused))


def _score_cache(
    settings: Settings, embedder: Embedder, pairs: dict[str, list[tuple[str, str]]]
) -> CacheReport:
    def is_hit(first: str, second: str) -> bool:
        cache = SemanticCache(InMemoryCacheBackend(), threshold=settings.semantic_cache_threshold)
        version = cache.version()
        cache.put("ask", first, embedder.embed_query(first), "answer", version=version, params={})
        vector = embedder.embed_query(second)
        return cache.get("ask", second, vector, version=version, params={}) is not None

    def is_similar(first: str, second: str) -> bool:
        similarity = cosine_similarity(embedder.embed_query(first), embedder.embed_query(second))
        return similarity >= settings.semantic_cache_threshold

    same, different = pairs["same_answer"], pairs["different_answer"]
    return CacheReport(
        same_answer=len(same),
        hits=sum(is_hit(*pair) for pair in same),
        different_answer=len(different),
        wrong_hits_without_guard=sum(is_similar(*pair) for pair in different),
        wrong_hits=sum(is_hit(*pair) for pair in different),
    )


def relevance_of(ranking: list[SearchResult], relevant_ids: set[str]) -> list[bool]:
    """Tell which results belong to a relevant document, counting chunks as their document."""
    return [(r.metadata.get("parent_id") or r.id) in relevant_ids for r in ranking]


def reciprocal_rank(relevance: list[bool]) -> float:
    return next((1 / rank for rank, hit in enumerate(relevance, start=1) if hit), 0.0)


def ndcg(relevance: list[bool], ideal_hits: int) -> float:
    gain = sum(1 / math.log2(rank + 1) for rank, hit in enumerate(relevance, start=1) if hit)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return gain / ideal if ideal else 0.0


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval of a proportion, reliable for small samples and extreme values."""
    proportion = successes / total
    spread = z * z / total
    center = proportion + spread / 2
    margin = z * math.sqrt((proportion * (1 - proportion) + spread / 4) / total)
    return max(0.0, (center - margin) / (1 + spread)), min(1.0, (center + margin) / (1 + spread))


def format_markdown(benchmark: Benchmark) -> str:
    settings = benchmark.settings
    categories = list(benchmark.retrieval[0].recall_at_1_by_category)
    headers = [
        "Modo",
        "Recall@1 (IC 95%)",
        "Recall@3",
        "Recall@5",
        "MRR@5",
        "nDCG@5",
        *(f"R@1 `{category}`" for category in categories),
        "p50 (ms)",
        "p95 (ms)",
    ]
    lines = [
        f"RRF_K={settings.rrf_k} · RERANK_CANDIDATES={settings.rerank_candidates} · "
        f"CHUNK_SIZE={settings.chunk_size} · ASK_MIN_SCORE={settings.ask_min_score} · "
        f"SEMANTIC_CACHE_THRESHOLD={settings.semantic_cache_threshold}",
        "",
        f"| {' | '.join(headers)} |",
        f"|---|{'---:|' * (len(headers) - 1)}",
    ]
    for report in benchmark.retrieval:
        low, high = report.interval_at_1
        cells = [
            report.mode,
            f"{report.recall_at_1:.3f} ({low:.2f} a {high:.2f})",
            *(f"{value:.3f}" for value in (report.recall_at_3, report.recall_at_5)),
            *(f"{value:.3f}" for value in (report.mrr, report.ndcg)),
            *(f"{report.recall_at_1_by_category[category]:.3f}" for category in categories),
            f"{report.p50_ms:.0f}",
            f"{report.p95_ms:.0f}",
        ]
        lines.append(f"| {' | '.join(cells)} |")

    if (abstention := benchmark.abstention) is not None:
        lines += [
            "",
            f"- Perguntas com resposta que mantêm a fonte certa no `/ask`: "
            f"{abstention.answerable_kept} de {abstention.answerable}",
            f"- Perguntas sem resposta recusadas sem chamar o LLM: "
            f"{abstention.unanswerable_refused} de {abstention.unanswerable}",
        ]
    cache = benchmark.cache
    lines += [
        "",
        f"- Cache, pares com a mesma resposta: {cache.hits} de {cache.same_answer} acertos",
        f"- Cache, pares com respostas diferentes: {cache.wrong_hits} de {cache.different_answer} "
        f"respostas trocadas ({cache.wrong_hits_without_guard} sem a verificação léxica)",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--offline",
        action="store_true",
        help="use the lexical models: fast and without downloads, but not semantic",
    )
    parser.add_argument(
        "--min-recall-at-1",
        type=float,
        default=0.0,
        help="exit with an error if the best mode scores below this value",
    )
    parser.add_argument(
        "--max-wrong-cache-hits",
        type=int,
        help="exit with an error if the cache mixes up more pairs than this",
    )
    args = parser.parse_args()

    settings = Settings()
    if args.offline:
        settings = settings.model_copy(update=OFFLINE_MODELS)
    benchmark = run_benchmark(settings)
    print(format_markdown(benchmark))

    best = max(report.recall_at_1 for report in benchmark.retrieval)
    if best < args.min_recall_at_1:
        sys.exit(f"Recall@1 {best:.3f} is below the minimum of {args.min_recall_at_1:.3f}")
    wrong_hits = benchmark.cache.wrong_hits
    if args.max_wrong_cache_hits is not None and wrong_hits > args.max_wrong_cache_hits:
        sys.exit(f"{wrong_hits} wrong cache hits, above the limit of {args.max_wrong_cache_hits}")


if __name__ == "__main__":
    main()
