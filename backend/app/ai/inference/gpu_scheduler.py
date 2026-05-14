"""Placeholder GPU scheduling (serial execution for now)."""
from __future__ import annotations

import threading
from typing import Callable, TypeVar

T = TypeVar("T")

_lock = threading.Lock()


def run_exclusive(fn: Callable[[], T]) -> T:
    with _lock:
        return fn()
