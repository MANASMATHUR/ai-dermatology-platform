"""Face-specific quality hints (not clinical)."""
from __future__ import annotations

from typing import Any


def summarize_face_quality(face_block: dict[str, Any]) -> dict:
    bbox = face_block.get("bbox")
    return {
        "face_visible": bbox is not None,
        "multi_face": bool(face_block.get("multi_face")),
        "side_face_likely": bool(face_block.get("side_face_likely")),
    }
