"""Namespaced loggers for ``backend.app.ai``."""
from __future__ import annotations

import logging


def get_ai_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"ai.{name}")
