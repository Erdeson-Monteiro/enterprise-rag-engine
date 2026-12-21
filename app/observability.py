import json
import logging
from collections import defaultdict
from datetime import UTC, datetime
from threading import RLock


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
    """Thread-safe Prometheus exposition registry without external client overhead."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._http_requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._http_duration_sum: dict[tuple[str, str], float] = defaultdict(float)
        self._http_duration_count: dict[tuple[str, str], int] = defaultdict(int)
        self._counters: dict[str, int] = defaultdict(int)

    def record_http_request(
        self, method: str, path: str, status_code: int, duration_seconds: float
    ) -> None:
        with self._lock:
            self._http_requests[(method, path, str(status_code))] += 1
            self._http_duration_sum[(method, path)] += duration_seconds
            self._http_duration_count[(method, path)] += 1

    def increment(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self._counters[name] += amount

    def render_prometheus(self, indexed_documents: int, cache_hits: int, cache_misses: int) -> str:
        lines: list[str] = [
            "# HELP rag_documents_indexed Current number of indexed document chunks.",
            "# TYPE rag_documents_indexed gauge",
            f"rag_documents_indexed {indexed_documents}",
            "# HELP rag_cache_hits_total Total semantic cache hits.",
            "# TYPE rag_cache_hits_total counter",
            f"rag_cache_hits_total {cache_hits}",
            "# HELP rag_cache_misses_total Total semantic cache misses.",
            "# TYPE rag_cache_misses_total counter",
            f"rag_cache_misses_total {cache_misses}",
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
                lines.append("# HELP rag_http_request_duration_seconds Total HTTP latency summary.")
                lines.append("# TYPE rag_http_request_duration_seconds summary")
                for (method, path), total in sorted(self._http_duration_sum.items()):
                    count = self._http_duration_count[(method, path)]
                    labels = f'method="{method}",path="{path}"'
                    lines.append(f"rag_http_request_duration_seconds_sum{{{labels}}} {total:.6f}")
                    lines.append(f"rag_http_request_duration_seconds_count{{{labels}}} {count}")

        return "\n".join(lines) + "\n"
