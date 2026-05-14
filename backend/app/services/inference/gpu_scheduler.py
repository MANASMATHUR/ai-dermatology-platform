"""inference/gpu_scheduler.py — Placeholder GPU scheduling hook (CPU-safe default)."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator


@contextmanager
def acquire_inference_slot(name: str = "default") -> Iterator[None]:
    """No-op context manager; extend later for CUDA stream pools or batch queues."""
    _ = name
    yield None
