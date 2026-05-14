"""prescription_timeline.py — Build a timeline of dermatologist prescriptions."""
from __future__ import annotations
from typing import Any


def build_prescription_timeline(
    prescriptions: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build a sorted timeline from a list of prescription records.

    Each prescription dict should have:
        - "medication": str
        - "prescribed_by": str (optional)
        - "start_date": str (ISO date, optional)
        - "end_date": str (ISO date, optional)
        - "condition": str (optional — user-entered condition label)
        - "outcome": str (optional)

    Returns:
        JSON-safe timeline dict.
    """
    if not prescriptions:
        return {"timeline": [], "count": 0}

    # Sort by start_date if available
    sorted_rx = sorted(
        prescriptions,
        key=lambda r: r.get("start_date") or "",
        reverse=False,
    )

    timeline = []
    for rx in sorted_rx:
        timeline.append({
            "medication": rx.get("medication", "unknown"),
            "prescribed_by": rx.get("prescribed_by"),
            "start_date": rx.get("start_date"),
            "end_date": rx.get("end_date"),
            "condition": rx.get("condition"),
            "outcome": rx.get("outcome"),
            "note": "User-reported prescription record — not a verified medical record.",
        })

    return {
        "timeline": timeline,
        "count": len(timeline),
        "disclaimer": "AI-estimated summary of user-reported prescriptions — not a clinical record.",
    }


def active_prescriptions(prescriptions: list[dict[str, Any]], as_of_date: str | None = None) -> list[dict[str, Any]]:
    """Return prescriptions with no end_date (assumed still active)."""
    return [rx for rx in prescriptions if not rx.get("end_date")]
