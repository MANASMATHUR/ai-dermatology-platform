"""logging_middleware.py — Structured request/response logging middleware."""
from __future__ import annotations
import logging
import time
import uuid
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("api.access")


class LoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]
        t0 = time.monotonic()
        logger.info(
            "→ %s %s request_id=%s",
            request.method, request.url.path, request_id,
        )
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception("Unhandled error request_id=%s: %s", request_id, exc)
            raise
        elapsed = round((time.monotonic() - t0) * 1000, 1)
        logger.info(
            "← %s %s %d %.1fms request_id=%s",
            request.method, request.url.path, response.status_code, elapsed, request_id,
        )
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Processing-Time-Ms"] = str(elapsed)
        return response
