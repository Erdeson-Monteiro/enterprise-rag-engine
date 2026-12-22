import json
import logging
from collections.abc import Mapping
from contextlib import AbstractContextManager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    disable_created_metrics,
    generate_latest,
)

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)

_HTTP_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
_STANDARD_LOG_FIELDS = frozenset(vars(logging.makeLogRecord({}))) | {"message", "asctime"}
# Reranking and generation take seconds, so the buckets reach well past the usual web latencies.
_LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)

disable_created_metrics()  # type: ignore[no-untyped-call]


class JsonLogFormatter(logging.Formatter):
    """One JSON object per line, with the request id and any `extra` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if (request_id := request_id_var.get()) is not None:
            payload["request_id"] = request_id
        payload |= {k: v for k, v in vars(record).items() if k not in _STANDARD_LOG_FIELDS}
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Send application and server logs to stderr as JSON.

    Uvicorn's access log is dropped because the middleware already logs every request.
    """
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    for name in ("app", "uvicorn"):
        logger = logging.getLogger(name)
        logger.handlers = [handler]
        logger.propagate = False
        logger.setLevel(level.upper())
    access_logger = logging.getLogger("uvicorn.access")
    access_logger.handlers = []
    access_logger.propagate = False


class Metrics:
    """Prometheus metrics of one application instance."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.http_requests = Counter(
            "rag_http_requests",
            "HTTP requests by route template.",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.http_duration = Histogram(
            "rag_http_request_duration_seconds",
            "HTTP request duration, including streamed bodies.",
            ["method", "path"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.stage_duration = Histogram(
            "rag_stage_duration_seconds",
            "Duration of each pipeline stage.",
            ["stage"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.cache_hits = self._counter("rag_cache_hits", "Semantic cache hits.", "kind")
        self.cache_misses = self._counter("rag_cache_misses", "Semantic cache misses.", "kind")
        self.cache_rejections = self._counter(
            "rag_cache_guard_rejections",
            "Similar entries refused because the queries differ in a critical term.",
            "kind",
        )
        self.dependency_errors = self._counter(
            "rag_dependency_errors", "Failed calls to external dependencies.", "dependency"
        )
        self.queries = self._counter("rag_queries", "Queries received.", "endpoint")
        self.unanswered = self._counter("rag_unanswered", "Questions without relevant sources.")
        self.llm_calls = self._counter("rag_llm_calls", "Calls to an external LLM.")
        self.llm_calls_saved = self._counter(
            "rag_llm_calls_saved", "LLM calls avoided by the answer cache."
        )
        self.ingested_documents = self._counter("rag_ingested_documents", "Documents ingested.")
        self.ingested_chunks = self._counter("rag_ingested_chunks", "Chunks written.")
        self.indexed_chunks = Gauge(
            "rag_indexed_chunks", "Chunks stored in the collection.", registry=self.registry
        )
        self.vector_store_up = Gauge(
            "rag_vector_store_up", "Whether the vector store answers.", registry=self.registry
        )

    def stage(self, name: str) -> AbstractContextManager[Any]:
        return self.stage_duration.labels(stage=name).time()

    def render(self) -> bytes:
        return generate_latest(self.registry)

    def _counter(self, name: str, description: str, *labels: str) -> Counter:
        return Counter(name, description, labels, registry=self.registry)


def request_labels(scope: Mapping[str, Any]) -> tuple[str, str]:
    """Return the method and route template, never raw client input, to bound the series."""
    method = scope["method"] if scope["method"] in _HTTP_METHODS else "other"
    route_path = getattr(scope.get("route"), "path", None)
    return method, route_path if isinstance(route_path, str) else "unmatched"
