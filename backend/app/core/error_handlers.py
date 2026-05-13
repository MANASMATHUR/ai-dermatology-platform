"""error_handlers.py — FastAPI exception handlers for structured error responses."""
from __future__ import annotations
import logging
import uuid

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from backend.app.core.exceptions import AppError

logger = logging.getLogger(__name__)


def _request_id(request: Request) -> str:
    return request.headers.get("X-Request-ID", str(uuid.uuid4())[:8])


def _error_response(request: Request, status_code: int, error_code: str, message: str, details: dict | None = None) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "success": False,
            "error": {"code": error_code, "message": message, "details": details or {}},
            "meta": {"request_id": _request_id(request)},
        },
    )


def register_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        logger.warning("AppError [%s]: %s", exc.error_code, exc.message)
        return _error_response(request, exc.status_code, exc.error_code, exc.message, exc.details)

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return _error_response(request, exc.status_code, "HTTP_ERROR", str(exc.detail))

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        def _safe(err: dict) -> dict:
            ctx = err.get("ctx")
            if ctx and "error" in ctx and not isinstance(ctx["error"], (str, int, float, bool, type(None))):
                err = {**err, "ctx": {**ctx, "error": str(ctx["error"])}}
            return err
        details = {"errors": [_safe(e) for e in exc.errors()]}
        return _error_response(request, status.HTTP_422_UNPROCESSABLE_ENTITY, "VALIDATION_ERROR", "Request validation failed", details)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled exception: %s", exc)
        return _error_response(request, 500, "INTERNAL_ERROR", "An unexpected error occurred")
