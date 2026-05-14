"""Typed-ish schema keys for merged skin scan JSON."""
from __future__ import annotations

TOP_LEVEL_KEYS = frozenset(
    {
        "scan_id",
        "status",
        "quality",
        "face",
        "skin",
        "acne",
        "pigmentation",
        "aging",
        "skin_tone",
        "summary",
        "assets",
        "disclaimer",
        "request_id",
    }
)
