"""product_reaction_timeline.py — Build a timeline of product reactions."""
from __future__ import annotations
from typing import Any


def build_reaction_timeline(reactions: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Sort reaction records by date and return a structured timeline.

    Each reaction dict should have: product_name, reaction, severity, date.
    """
    sorted_reactions = sorted(reactions, key=lambda r: r.get("date") or "")
    return {
        "count": len(sorted_reactions),
        "timeline": sorted_reactions,
        "disclaimer": "AI-estimated timeline based on user-reported reactions — not a clinical record.",
    }


def reactions_for_product(
    reactions: list[dict[str, Any]], product_name: str
) -> list[dict[str, Any]]:
    """Return all reactions for a specific product."""
    return [r for r in reactions if r.get("product_name", "").lower() == product_name.lower()]
