"""product_reaction_memory.py — Track and recall product reactions from user history."""
from __future__ import annotations
from typing import Any


def record_reaction(
    product_name: str,
    reaction: str,
    severity: str = "mild",
    date: str | None = None,
) -> dict[str, Any]:
    """
    Build a structured reaction record for storage.

    Args:
        product_name: Name of the product.
        reaction: Description of the reaction (e.g. "redness", "breakout").
        severity: "mild" | "moderate" | "severe".
        date: ISO date string when reaction occurred.

    Returns:
        JSON-safe reaction record dict.
    """
    return {
        "product_name": product_name,
        "reaction": reaction,
        "severity": severity,
        "date": date,
        "note": "User-reported reaction — not a clinical diagnosis.",
    }


def find_reactions(
    reactions: list[dict[str, Any]],
    product_name: str | None = None,
    min_severity: str | None = None,
) -> list[dict[str, Any]]:
    """
    Filter reaction records by product name and/or minimum severity.

    Severity order: mild < moderate < severe.
    """
    _order = {"mild": 0, "moderate": 1, "severe": 2}
    min_level = _order.get(min_severity or "mild", 0)

    results = []
    for r in reactions:
        if product_name and r.get("product_name", "").lower() != product_name.lower():
            continue
        if _order.get(r.get("severity", "mild"), 0) < min_level:
            continue
        results.append(r)
    return results


def summarize_reactions(reactions: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Summarize reaction history: count by severity, list of problematic products.
    """
    counts: dict[str, int] = {"mild": 0, "moderate": 0, "severe": 0}
    products: set[str] = set()
    for r in reactions:
        sev = r.get("severity", "mild")
        counts[sev] = counts.get(sev, 0) + 1
        if r.get("product_name"):
            products.add(r["product_name"])

    return {
        "total_reactions": len(reactions),
        "by_severity": counts,
        "products_with_reactions": sorted(products),
        "has_severe": counts.get("severe", 0) > 0,
        "disclaimer": "AI-estimated summary based on user-reported data — not a clinical assessment.",
    }
