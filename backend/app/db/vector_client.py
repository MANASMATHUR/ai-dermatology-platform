"""vector_client.py — Vector DB abstraction with in-memory fallback for development."""
from __future__ import annotations
import logging
from typing import Any

logger = logging.getLogger("db.vector")


class VectorClient:
    """
    Minimal vector DB interface. In development, uses an in-memory list.
    Swap backend by subclassing or replacing _backend.
    """

    def __init__(self):
        self._store: list[dict] = []  # in-memory fallback

    def upsert(self, id: str, vector: list[float], metadata: dict | None = None) -> bool:
        """Store a vector with metadata. Returns True on success."""
        try:
            self._store = [e for e in self._store if e["id"] != id]
            self._store.append({"id": id, "vector": vector, "metadata": metadata or {}})
            return True
        except Exception as exc:
            logger.warning("VectorClient upsert failed: %s", exc)
            return False

    def query(self, vector: list[float], top_k: int = 5, filter: dict | None = None) -> list[dict[str, Any]]:
        """Return top_k nearest neighbours by cosine similarity (in-memory fallback)."""
        if not self._store:
            return []
        try:
            import math

            def cosine(a: list[float], b: list[float]) -> float:
                dot = sum(x * y for x, y in zip(a, b))
                na = math.sqrt(sum(x * x for x in a))
                nb = math.sqrt(sum(x * x for x in b))
                return dot / (na * nb) if na and nb else 0.0

            scored = [
                {"id": e["id"], "score": cosine(vector, e["vector"]), "metadata": e["metadata"]}
                for e in self._store
            ]
            scored.sort(key=lambda x: x["score"], reverse=True)
            return scored[:top_k]
        except Exception as exc:
            logger.warning("VectorClient query failed: %s", exc)
            return []

    def delete(self, id: str) -> bool:
        before = len(self._store)
        self._store = [e for e in self._store if e["id"] != id]
        return len(self._store) < before

    def count(self) -> int:
        return len(self._store)

    def ping(self) -> bool:
        return True  # in-memory always available


# Module-level singleton (in-memory dev fallback)
_client: VectorClient | None = None


def get_client() -> VectorClient:
    global _client
    if _client is None:
        _client = VectorClient()
        logger.info("VectorClient initialised (in-memory fallback)")
    return _client


def ping() -> bool:
    return get_client().ping()
