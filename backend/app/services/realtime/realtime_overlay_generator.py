"""realtime_overlay_generator.py — Generate overlay metadata for real-time scan UI."""
from __future__ import annotations
from typing import Any


def generate_overlay(
    face_bbox: list[int] | None,
    quality_score: float,
    issues: list[str],
    guidance: list[str],
    pose: dict[str, Any] | None = None,
    capture_progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build overlay metadata for the client UI to render on top of the camera feed.

    Returns JSON-safe dict describing:
      - Face bounding box rectangle
      - Quality indicator color
      - Guidance text
      - Pose indicator
      - Capture progress
    """
    # Quality color: green / yellow / red
    if quality_score >= 0.7 and not issues:
        color = "green"
    elif quality_score >= 0.4:
        color = "yellow"
    else:
        color = "red"

    overlay: dict[str, Any] = {
        "face_rect": face_bbox,
        "quality_color": color,
        "quality_score": round(quality_score, 3),
        "issues": issues,
        "guidance_text": guidance[0] if guidance else None,
        "all_guidance": guidance,
    }

    if pose:
        overlay["pose_indicator"] = {
            "yaw": pose.get("yaw"),
            "pitch": pose.get("pitch"),
            "roll": pose.get("roll"),
            "frontal": pose.get("frontal", False),
        }

    if capture_progress:
        overlay["capture_progress"] = capture_progress

    return overlay
