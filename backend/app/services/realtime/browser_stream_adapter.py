"""browser_stream_adapter.py — Adapt frame payloads for browser WebSocket clients."""
from __future__ import annotations
from typing import Any


# Browser clients receive full results but with overlay metadata included
BROWSER_INCLUDE_OVERLAY = True


def adapt_for_browser(
    frame_result: dict[str, Any],
    include_overlay: bool = BROWSER_INCLUDE_OVERLAY,
) -> dict[str, Any]:
    """
    Enrich frame result with browser-specific overlay metadata.

    Args:
        frame_result: Full frame analysis result dict.
        include_overlay: Whether to include overlay rendering hints.

    Returns:
        JSON-safe dict with browser-specific additions.
    """
    result = dict(frame_result)

    if include_overlay:
        from backend.app.services.realtime.realtime_overlay_generator import generate_overlay
        result["overlay"] = generate_overlay(
            face_bbox=result.get("face_bbox"),
            quality_score=float(result.get("quality_score", 0.0)),
            issues=result.get("issues", []),
            guidance=result.get("guidance", []),
            pose=result.get("pose"),
            capture_progress=result.get("capture"),
        )

    # Browser clients get full precision
    return result


def format_browser_event(event_type: str, data: dict[str, Any]) -> dict[str, Any]:
    """
    Wrap data in a standard browser event envelope.

    Args:
        event_type: Event name string.
        data: Payload dict.

    Returns:
        JSON-safe event dict.
    """
    return {"event": event_type, **data}
