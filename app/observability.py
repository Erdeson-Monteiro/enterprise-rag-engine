import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from threading import RLock

_LATENCY_BUCKETS: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)


class JsonLogFormatter(logging.Formatter):
    """Structured JSON log formatter for cloud-native observability pipelines."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key in ("request_id", "method", "path", "status_code", "duration_ms"):
            value = getattr(record, key, None)
            if value is not None:
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("enterprise_rag_engine")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


class MetricsRegistry:
    """Thread-safe Prometheus exposition registry with real latency histograms (p50/p95/p99)."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._http_requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._http_duration_sum: dict[tuple[str, str], float] = defaultdict(float)
        self._http_duration_count: dict[tuple[str, str], int] = defaultdict(int)
        self._http_duration_buckets: dict[tuple[str, str, str], int] = defaultdict(int)
        self._counters: dict[str, int] = defaultdict(int)

    def record_http_request(
        self, method: str, path: str, status_code: int, duration_seconds: float
    ) -> None:
        with self._lock:
            self._http_requests[(method, path, str(status_code))] += 1
            self._http_duration_sum[(method, path)] += duration_seconds
            self._http_duration_count[(method, path)] += 1
            for bound in _LATENCY_BUCKETS:
                if duration_seconds <= bound:
                    self._http_duration_buckets[(method, path, str(bound))] += 1
            self._http_duration_buckets[(method, path, "+Inf")] += 1

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def render_prometheus(
        self,
        *,
        indexed_documents: int,
        search_cache_hits: int,
        search_cache_misses: int,
        ask_cache_hits: int,
        ask_cache_misses: int,
    ) -> str:
        lines: list[str] = [
            "# HELP rag_documents_indexed Current number of indexed document chunks.",
            "# TYPE rag_documents_indexed gauge",
            f"rag_documents_indexed {indexed_documents}",
            "# HELP rag_cache_hits_total Total semantic cache hits by endpoint kind.",
            "# TYPE rag_cache_hits_total counter",
            f'rag_cache_hits_total{{kind="search"}} {search_cache_hits}',
            f'rag_cache_hits_total{{kind="ask"}} {ask_cache_hits}',
            "# HELP rag_cache_misses_total Total semantic cache misses by endpoint kind.",
            "# TYPE rag_cache_misses_total counter",
            f'rag_cache_misses_total{{kind="search"}} {search_cache_misses}',
            f'rag_cache_misses_total{{kind="ask"}} {ask_cache_misses}',
        ]
        with self._lock:
            for counter_name in sorted(self._counters):
                lines.append(f"# TYPE {counter_name} counter")
                lines.append(f"{counter_name} {self._counters[counter_name]}")

            if self._http_requests:
                lines.append("# HELP rag_http_requests_total Total HTTP requests processed.")
                lines.append("# TYPE rag_http_requests_total counter")
                for (method, path, status), count in sorted(self._http_requests.items()):
                    labels = f'method="{method}",path="{path}",status="{status}"'
                    lines.append(f"rag_http_requests_total{{{labels}}} {count}")

            if self._http_duration_count:
                lines.append(
                    "# HELP rag_http_request_duration_seconds HTTP latency histogram in seconds."
                )
                lines.append("# TYPE rag_http_request_duration_seconds histogram")
                for (method, path), total in sorted(self._http_duration_sum.items()):
                    count = self._http_duration_count[(method, path)]
                    base_labels = f'method="{method}",path="{path}"'
                    for bound in (*[str(b) for b in _LATENCY_BUCKETS], "+Inf"):
                        val = self._http_duration_buckets[(method, path, bound)]
                        lbl = f'{base_labels},le="{bound}"'
                        lines.append(f"rag_http_request_duration_seconds_bucket{{{lbl}}} {val}")
                    lines.append(
                        f"rag_http_request_duration_seconds_sum{{{base_labels}}} {total:.6f}"
                    )
                    lines.append(
                        f"rag_http_request_duration_seconds_count{{{base_labels}}} {count}"
                    )

        return "\n".join(lines) + "\n"
