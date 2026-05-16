"""logging_middleware.py — Structured request/response logging middleware."""
from __future__ import annotations
import logging
import time
import uuid
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = logging.getLogger("api.access")


class LoggingMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        request_id = headers.get(b"x-request-id", b"").decode() or str(uuid.uuid4())[:8]
        method = scope.get("method", "")
        path = scope.get("path", "")
        t0 = time.monotonic()
        logger.info(
            "→ %s %s request_id=%s",
            method, path, request_id,
        )

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                elapsed = round((time.monotonic() - t0) * 1000, 1)
                logger.info(
                    "← %s %s %d %.1fms request_id=%s",
                    method, path, message["status"], elapsed, request_id,
                )
                response_headers = MutableHeaders(scope=message)
                response_headers["X-Request-ID"] = request_id
                response_headers["X-Processing-Time-Ms"] = str(elapsed)
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            logger.exception("Unhandled error request_id=%s", request_id)
            raise
