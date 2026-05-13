"""similarity_search.py — Similarity search over the VectorClient."""
from __future__ import annotations
from typing import Any

from backend.app.db.vector_client import get_client
from backend.app.database.vector_db.embeddings import embed_text


def search(query: str, top_k: int = 5, filter: dict | None = None) -> list[dict[str, Any]]:
    """Embed query text and return top_k nearest results."""
    vector = embed_text(query)
    return get_client().query(vector, top_k=top_k, filter=filter)


def search_by_vector(vector: list[float], top_k: int = 5) -> list[dict[str, Any]]:
    return get_client().query(vector, top_k=top_k)
