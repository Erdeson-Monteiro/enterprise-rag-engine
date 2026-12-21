import argparse
import json
import math
import statistics
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.embeddings import (
    Embedder,
    FastEmbedDenseEmbedding,
    FastEmbedSparseEmbedding,
    LexicalHashBaseline,
    LexicalSparseBaseline,
    SparseEmbedder,
)
from app.reranker import FastEmbedCrossEncoderReranker, LexicalCrossReranker, Reranker
from app.retrieval import HybridSearchEngine
from app.schemas import Document

DATASET_PATH = Path(__file__).with_name("dataset.json")


@dataclass
class EvaluationReport:
    mode: str
    queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    p50_ms: float
    p95_ms: float
    by_category_r1: dict[str, float]


def evaluate_mode(
    mode_label: str,
    documents: list[Document],
    queries: list[dict[str, object]],
    *,
    embedder: Embedder,
    sparse_embedder: SparseEmbedder,
    reranker: Reranker | None,
    search_mode: Literal["hybrid", "dense", "sparse"],
    fusion_strategy: Literal["rrf", "weighted"] = "rrf",
    use_reranker: bool = False,
) -> EvaluationReport:
    engine = HybridSearchEngine(
        vector_size=embedder.dimension,
        embedder=embedder,
        sparse_embedder=sparse_embedder,
        reranker=reranker if use_reranker else None,
        fusion_strategy=fusion_strategy,
    )
    engine.upsert(documents)

    r1_hits = 0
    r3_hits = 0
    r5_hits = 0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    latencies: list[float] = []
    cat_hits: dict[str, int] = defaultdict(int)
    cat_totals: dict[str, int] = defaultdict(int)

    for item in queries:
        query_text = str(item["query"])
        category = str(item.get("category", "general"))
        relevant = set(item["relevant_ids"])  # type: ignore[arg-type]

        started = time.perf_counter()
        results = engine.search(
            query_text,
            top_k=5,
            mode=search_mode,
            use_reranker=use_reranker,
        )
        latencies.append((time.perf_counter() - started) * 1000)

        ranked_ids = [result.id for result in results]
        cat_totals[category] += 1
        if any(doc_id in relevant for doc_id in ranked_ids[:1]):
            r1_hits += 1
            cat_hits[category] += 1
        if any(doc_id in relevant for doc_id in ranked_ids[:3]):
            r3_hits += 1
        if any(doc_id in relevant for doc_id in ranked_ids[:5]):
            r5_hits += 1

        reciprocal_rank = 0.0
        dcg = 0.0
        for rank, doc_id in enumerate(ranked_ids[:5], start=1):
            if doc_id in relevant:
                if reciprocal_rank == 0.0:
                    reciprocal_rank = 1.0 / rank
                dcg += 1.0 / math.log2(rank + 1)

        ideal_hits = min(len(relevant), 5)
        idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
        mrr_sum += reciprocal_rank
        ndcg_sum += (dcg / idcg) if idcg > 0 else 0.0

    total = max(1, len(queries))
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, math.ceil(0.95 * len(sorted_lat)) - 1)
    by_category_r1 = {
        cat: cat_hits[cat] / max(1, count) for cat, count in sorted(cat_totals.items())
    }

    return EvaluationReport(
        mode=mode_label,
        queries=len(queries),
        recall_at_1=r1_hits / total,
        recall_at_3=r3_hits / total,
        recall_at_5=r5_hits / total,
        mrr_at_5=mrr_sum / total,
        ndcg_at_5=ndcg_sum / total,
        p50_ms=statistics.median(sorted_lat),
        p95_ms=sorted_lat[p95_idx],
        by_category_r1=by_category_r1,
    )


def run_benchmark(
    dataset_path: Path = DATASET_PATH,
    *,
    provider: Literal["fastembed", "lexical_hash"] = "fastembed",
    dense_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    reranker_model: str = "BAAI/bge-reranker-v2-m3-int8",
) -> list[EvaluationReport]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    documents = [Document.model_validate(item) for item in raw["documents"]]
    queries: list[dict[str, object]] = raw["queries"]

    embedder: Embedder
    sparse_embedder: SparseEmbedder
    reranker: Reranker
    if provider == "fastembed":
        embedder = FastEmbedDenseEmbedding(model_name=dense_model)
        sparse_embedder = FastEmbedSparseEmbedding()
        reranker = FastEmbedCrossEncoderReranker(model_name=reranker_model)
    else:
        embedder = LexicalHashBaseline(384)
        sparse_embedder = LexicalSparseBaseline()
        reranker = LexicalCrossReranker()

    configs: list[
        tuple[str, Literal["hybrid", "dense", "sparse"], Literal["rrf", "weighted"], bool]
    ] = [
        ("BM25-only (Sparse)", "sparse", "rrf", False),
        ("Dense-only (Vector)", "dense", "rrf", False),
        ("Hybrid (Weighted)", "hybrid", "weighted", False),
        ("Hybrid (RRF)", "hybrid", "rrf", False),
        ("Hybrid (RRF) + Cross-Encoder", "hybrid", "rrf", True),
    ]

    return [
        evaluate_mode(
            label,
            documents,
            queries,
            embedder=embedder,
            sparse_embedder=sparse_embedder,
            reranker=reranker,
            search_mode=search_mode,
            fusion_strategy=strategy,
            use_reranker=use_reranker,
        )
        for label, search_mode, strategy, use_reranker in configs
    ]


def format_markdown_table(reports: list[EvaluationReport]) -> str:
    categories = sorted(reports[0].by_category_r1.keys()) if reports else []
    cat_headers = " | ".join(f"R@1 ({cat})" for cat in categories)
    cat_sep = "|".join("---:" for _ in categories)

    header = (
        f"| Modo | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | "
        f"{cat_headers} | p50 (ms) | p95 (ms) |\n"
        f"|---|---:|---:|---:|---:|---:|{cat_sep}|---:|---:|"
    )
    rows = []
    for r in reports:
        cat_vals = " | ".join(f"{r.by_category_r1.get(cat, 0.0):.3f}" for cat in categories)
        rows.append(
            f"| {r.mode} | {r.recall_at_1:.3f} | {r.recall_at_3:.3f} | "
            f"{r.recall_at_5:.3f} | {r.mrr_at_5:.3f} | {r.ndcg_at_5:.3f} | "
            f"{cat_vals} | {r.p50_ms:.2f} | {r.p95_ms:.2f} |"
        )
    return "\n".join([header, *rows])


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval and reranking quality.")
    parser.add_argument(
        "--provider",
        choices=["fastembed", "lexical_hash"],
        default="fastembed",
        help="Embedding/reranker provider (default: fastembed multilingual ONNX models).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_PATH,
        help="Path to JSON benchmark dataset.",
    )
    args = parser.parse_args()
    reports = run_benchmark(dataset_path=args.dataset, provider=args.provider)
    print(format_markdown_table(reports))


if __name__ == "__main__":
    main()
