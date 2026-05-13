"""index_manager.py — Vector index lifecycle management."""
from __future__ import annotations
import logging

from backend.app.db.vector_client import get_client

logger = logging.getLogger("database.vector_db.index_manager")

# Logical index namespaces
INDEXES = ["products", "reviews", "ingredients", "user_memory", "medical_safety"]


def get_index_stats() -> dict:
    client = get_client()
    return {"total_vectors": client.count(), "indexes": INDEXES, "backend": "in-memory"}


def clear_index() -> None:
    """Clear all vectors (dev/test use only)."""
    client = get_client()
    client._store.clear()
    logger.info("Vector index cleared")
