import logging
import time

from anyio import CapacityLimiter, to_thread
from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings
from app.observability import request_id_var, request_labels
from app.security import extract_client_ip, sanitize_request_id

logger = logging.getLogger(__name__)

_UNLIMITED_PATHS = frozenset({"/health", "/health/live", "/metrics"})


class RequestContextMiddleware:
    """Request id, body size limit, rate limit, metrics and access log for every request.

    It is plain ASGI, not BaseHTTPMiddleware, so durations include streamed bodies and unhandled
    exceptions are logged and counted like any other response.
    """

    def __init__(self, app: ASGIApp, *, settings: Settings) -> None:
        self._app = app
        self._max_request_bytes = settings.max_request_bytes
        self._trusted_hops = settings.trusted_proxy_hops if settings.trust_proxy_headers else 0
        # Its own threads: the shared pool may be full of slow searches, which is precisely when
        # excess requests must be turned away quickly.
        self._threads = CapacityLimiter(8)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        started = time.perf_counter()
        request = Request(scope)
        request_id = sanitize_request_id(request.headers.get("X-Request-ID"))
        context_token = request_id_var.set(request_id)
        response_headers = {"X-Request-ID": request_id}
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        response_started = False
        received_bytes = 0

        async def send_with_headers(message: Message) -> None:
            nonlocal response_started, status_code
            if message["type"] == "http.response.start":
                response_started = True
                status_code = message["status"]
                MutableHeaders(scope=message).update(response_headers)
            await send(message)

        async def receive_limited() -> Message:
            nonlocal received_bytes
            message = await receive()
            received_bytes += len(message.get("body", b""))
            if received_bytes > self._max_request_bytes:
                raise HTTPException(
                    status.HTTP_413_CONTENT_TOO_LARGE,
                    f"The request body exceeds {self._max_request_bytes} bytes.",
                )
            return message

        try:
            rejection = await self._check_rate_limit(request, response_headers)
            if rejection is not None:
                await rejection(scope, receive, send_with_headers)
            else:
                await self._app(scope, receive_limited, send_with_headers)
        except Exception:
            logger.exception("unhandled_error")
            if response_started:
                raise
            error = {"detail": "Internal server error.", "request_id": request_id}
            await JSONResponse(error, status_code)(scope, receive, send_with_headers)
        finally:
            duration = time.perf_counter() - started
            method, path = request_labels(scope)
            metrics = request.app.state.runtime.metrics
            metrics.http_requests.labels(method, path, status_code).inc()
            metrics.http_duration.labels(method, path).observe(duration)
            logger.info(
                "http_request",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": status_code,
                    "duration_ms": round(duration * 1000, 2),
                },
            )
            request_id_var.reset(context_token)

    async def _check_rate_limit(
        self, request: Request, response_headers: dict[str, str]
    ) -> JSONResponse | None:
        if request.url.path in _UNLIMITED_PATHS:
            return None
        limiter = request.app.state.runtime.rate_limiter
        client_ip = extract_client_ip(request, trusted_hops=self._trusted_hops)
        # The Redis limiter does network I/O, which must not block the event loop.
        decision = await to_thread.run_sync(limiter.allow, client_ip, limiter=self._threads)
        response_headers["X-RateLimit-Limit"] = str(limiter.limit)
        response_headers["X-RateLimit-Remaining"] = str(decision.remaining)
        if decision.allowed:
            return None
        response_headers["Retry-After"] = str(decision.retry_after)
        return JSONResponse(
            {"detail": "Rate limit exceeded. Retry later."}, status.HTTP_429_TOO_MANY_REQUESTS
        )
