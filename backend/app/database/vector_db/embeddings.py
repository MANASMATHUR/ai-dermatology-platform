"""embeddings.py — Text embedding helpers with graceful fallback."""
from __future__ import annotations
import hashlib
import logging
from typing import Any

logger = logging.getLogger("database.vector_db.embeddings")


def embed_text(text: str) -> list[float]:
    """
    Produce a deterministic pseudo-embedding from text.
    Replace with a real model (sentence-transformers, OpenAI, etc.) when available.
    """
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        _model = SentenceTransformer("all-MiniLM-L6-v2")
        return _model.encode(text).tolist()
    except ImportError:
        pass
    except Exception as exc:
        logger.warning("SentenceTransformer failed, using hash fallback: %s", exc)

    # Hash-based 128-dim fallback (deterministic, not semantic)
    digest = hashlib.sha256(text.encode()).digest()
    vec = [(b / 127.5) - 1.0 for b in digest]  # 32 floats
    # Pad to 128 dims by repeating
    while len(vec) < 128:
        vec.extend(vec[:128 - len(vec)])
    return vec[:128]


def embed_batch(texts: list[str]) -> list[list[float]]:
    return [embed_text(t) for t in texts]
