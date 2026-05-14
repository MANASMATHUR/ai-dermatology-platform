"""skin_history_tracker.py — Append and retrieve skin history entries."""
from __future__ import annotations
from typing import Any
import time


def create_entry(
    date: str | None = None,
    issues: list[str] | None = None,
    products: list[str] | None = None,
    notes: str | None = None,
) -> dict[str, Any]:
    """Create a timestamped skin history entry."""
    return {
        "date": date or time.strftime("%Y-%m-%d"),
        "issues": issues or [],
        "products": products or [],
        "notes": notes,
    }


def build_history_log(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Sort entries by date and return a structured log."""
    sorted_entries = sorted(entries, key=lambda e: e.get("date") or "")
    return {
        "count": len(sorted_entries),
        "entries": sorted_entries,
        "disclaimer": "AI-estimated history log based on user-reported data.",
    }
