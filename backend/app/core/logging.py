"""logging.py — Structured logging configuration."""
from __future__ import annotations
import logging
import sys

from backend.app.core.config import settings

_CONFIGURED = False


def configure_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return
    _CONFIGURED = True

    level = logging.DEBUG if settings.DEBUG else logging.INFO
    fmt = "[%(asctime)s] %(levelname)-8s %(name)s — %(message)s"

    logging.basicConfig(
        level=level,
        format=fmt,
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    # Quiet noisy third-party loggers
    for noisy in ("uvicorn.access", "motor", "httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
