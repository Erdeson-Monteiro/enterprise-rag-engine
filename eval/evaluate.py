import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from app.reranker import LexicalCrossReranker, Reranker
from app.retrieval import HybridSearchEngine
from app.schemas import Document

DATASET_PATH = Path(__file__).with_name("dataset.json")


@dataclass
class EvaluationReport:
    mode: str
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    ndcg_at_5: float
    p50_ms: float
    p95_ms: float


def evaluate_mode(
    mode: str,
    documents: list[Document],
    queries: list[dict[str, object]],
    *,
    fusion_strategy: Literal["rrf", "weighted"] = "weighted",
    vector_weight: float = 0.65,
    lexical_weight: float = 0.35,
    use_reranker: bool = True,
) -> EvaluationReport:
    reranker: Reranker | None = LexicalCrossReranker() if use_reranker else None
    engine = HybridSearchEngine(
        vector_size=384,
        reranker=reranker,
        fusion_strategy=fusion_strategy,
        vector_weight=vector_weight,
        lexical_weight=lexical_weight,
    )
    engine.upsert(documents)

    r1_hits = 0
    r3_hits = 0
    r5_hits = 0
    mrr_sum = 0.0
    ndcg_sum = 0.0
    latencies: list[float] = []

    for item in queries:
        query_text = str(item["query"])
        relevant = set(item["relevant_ids"])  # type: ignore[arg-type]

        started = time.perf_counter()
        results = engine.search(query_text, top_k=5, use_reranker=use_reranker)
        latencies.append((time.perf_counter() - started) * 1000)

        ranked_ids = [result.id for result in results]
        if any(doc_id in relevant for doc_id in ranked_ids[:1]):
            r1_hits += 1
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

    return EvaluationReport(
        mode=mode,
        recall_at_1=r1_hits / total,
        recall_at_3=r3_hits / total,
        recall_at_5=r5_hits / total,
        mrr_at_5=mrr_sum / total,
        ndcg_at_5=ndcg_sum / total,
        p50_ms=statistics.median(sorted_lat),
        p95_ms=sorted_lat[p95_idx],
    )


def run_benchmark(dataset_path: Path = DATASET_PATH) -> list[EvaluationReport]:
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    documents = [Document.model_validate(item) for item in raw["documents"]]
    queries: list[dict[str, object]] = raw["queries"]

    configs: list[tuple[str, Literal["rrf", "weighted"], float, float, bool]] = [
        ("Vector-only", "weighted", 1.0, 0.0, False),
        ("BM25-only", "weighted", 0.0, 1.0, False),
        ("Hybrid (Weighted)", "weighted", 0.65, 0.35, False),
        ("Hybrid (RRF)", "rrf", 0.65, 0.35, False),
        ("Hybrid (Weighted) + Reranker", "weighted", 0.65, 0.35, True),
        ("Hybrid (RRF) + Reranker", "rrf", 0.65, 0.35, True),
    ]

    return [
        evaluate_mode(
            name,
            documents,
            queries,
            fusion_strategy=strategy,
            vector_weight=w_vec,
            lexical_weight=w_lex,
            use_reranker=use_rerank,
        )
        for name, strategy, w_vec, w_lex, use_rerank in configs
    ]


def format_markdown_table(reports: list[EvaluationReport]) -> str:
    header = (
        "| Modo | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | p50 (ms) | p95 (ms) |\n"
        "|---|---:|---:|---:|---:|---:|---:|---:|"
    )
    rows = [
        (
            f"| {r.mode} | {r.recall_at_1:.3f} | {r.recall_at_3:.3f} | "
            f"{r.recall_at_5:.3f} | {r.mrr_at_5:.3f} | {r.ndcg_at_5:.3f} | "
            f"{r.p50_ms:.3f} | {r.p95_ms:.3f} |"
        )
        for r in reports
    ]
    return "\n".join([header, *rows])


def main() -> None:
    reports = run_benchmark()
    print(format_markdown_table(reports))


if __name__ == "__main__":
    main()
