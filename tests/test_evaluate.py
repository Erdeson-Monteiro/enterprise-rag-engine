import json
from pathlib import Path

import pytest

from eval.evaluate import (
    DATASET_PATH,
    OFFLINE_MODELS,
    format_markdown,
    main,
    ndcg,
    reciprocal_rank,
    relevance_of,
    run_benchmark,
    wilson_interval,
)
from tests.doubles import make_result, offline_settings


def test_ranking_metrics() -> None:
    assert reciprocal_rank([False, True, True]) == 0.5
    assert reciprocal_rank([False, False]) == 0.0
    assert ndcg([True, False], ideal_hits=1) == 1.0
    assert ndcg([False, True], ideal_hits=1) == pytest.approx(0.6309, abs=1e-4)


def test_chunks_count_as_their_document() -> None:
    chunk = make_result("manual:chunk-3").model_copy(update={"metadata": {"parent_id": "manual"}})

    assert relevance_of([chunk, make_result("other")], {"manual"}) == [True, False]


@pytest.mark.parametrize(
    ("successes", "total", "expected"),
    [(47, 48, (0.891, 0.996)), (48, 48, (0.926, 1.0)), (0, 48, (0.0, 0.074))],
)
def test_wilson_interval(successes: int, total: int, expected: tuple[float, float]) -> None:
    assert wilson_interval(successes, total) == pytest.approx(expected, abs=1e-3)


def test_dataset_references_existing_documents_and_has_no_duplicates() -> None:
    data = json.loads(Path(DATASET_PATH).read_text(encoding="utf-8"))
    ids = [document["id"] for document in data["documents"]]
    questions = [query["query"] for query in data["queries"]] + data["unanswerable_queries"]

    assert len(set(ids)) == len(ids)
    assert len(set(questions)) == len(questions)
    assert {i for query in data["queries"] for i in query["relevant_ids"]} <= set(ids)


def test_benchmark_covers_every_mode() -> None:
    benchmark = run_benchmark(offline_settings().model_copy(update=OFFLINE_MODELS))

    assert len(benchmark.retrieval) == 5
    assert all(0 < r.recall_at_1 <= r.recall_at_3 <= r.recall_at_5 for r in benchmark.retrieval)
    assert benchmark.abstention is None  # The lexical reranker has no absolute scale.
    assert benchmark.cache.wrong_hits <= benchmark.cache.wrong_hits_without_guard
    assert "| BM25 |" in format_markdown(benchmark)


def test_command_line_gate_fails_below_the_minimum(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["evaluate", "--offline", "--min-recall-at-1", "0.99"])

    with pytest.raises(SystemExit, match=r"below the minimum of 0\.990"):
        main()
    assert "Recall@1" in capsys.readouterr().out
