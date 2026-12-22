import time


class DependencyError(RuntimeError):
    """An external dependency (vector store, LLM or embedding API) failed or timed out.

    The API maps it to HTTP 503, so clients can tell "retry later" apart from a bug (HTTP 500).
    """

    def __init__(self, dependency: str, reason: str) -> None:
        super().__init__(f"{dependency} unavailable: {reason}")
        self.dependency = dependency


class CircuitBreaker:
    """Skip a failing dependency for a cooldown instead of paying its timeout on every request."""

    def __init__(self, cooldown_seconds: float = 5.0) -> None:
        self._cooldown_seconds = cooldown_seconds
        self._open_until = 0.0

    @property
    def is_open(self) -> bool:
        return time.monotonic() < self._open_until

    def trip(self) -> None:
        self._open_until = time.monotonic() + self._cooldown_seconds
