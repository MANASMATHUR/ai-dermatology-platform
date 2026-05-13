"""capture_guidance_generator.py — Generate user-facing capture guidance messages."""
from __future__ import annotations
from typing import Any

# Human-readable messages for each guidance code
_MESSAGES: dict[str, str] = {
    "hold_still": "Hold still and keep the camera steady.",
    "improve_lighting": "Move to a brighter area or turn on more lights.",
    "reduce_lighting": "Reduce direct light or move away from bright sources.",
    "move_closer": "Move closer to the camera so your face fills the frame.",
    "move_farther": "Move farther from the camera.",
    "look_straight": "Look straight at the camera.",
    "turn_left": "Turn your head slightly to the left.",
    "turn_right": "Turn your head slightly to the right.",
    "tilt_up": "Tilt your head slightly upward.",
    "tilt_down": "Tilt your head slightly downward.",
    "remove_mask_or_hand": "Remove any mask, hand, or object covering your face.",
    "remove_glasses_if_possible": "If possible, remove glasses for a clearer scan.",
    "no_face_detected": "No face detected. Position your face in the center of the frame.",
    "face_covered": "Your face appears partially covered. Please uncover your face.",
    "blurry": "Image is blurry. Hold the camera steady.",
    "too_dark": "Image is too dark. Improve lighting.",
    "overexposed": "Image is overexposed. Reduce direct light.",
    "face_too_small": "Move closer so your face fills more of the frame.",
    "face_too_large": "Move farther back.",
}

_PRIORITY_ORDER = [
    "no_face_detected",
    "face_covered",
    "remove_mask_or_hand",
    "improve_lighting",
    "reduce_lighting",
    "too_dark",
    "overexposed",
    "blurry",
    "hold_still",
    "move_closer",
    "move_farther",
    "face_too_small",
    "face_too_large",
    "look_straight",
    "turn_left",
    "turn_right",
    "tilt_up",
    "tilt_down",
    "remove_glasses_if_possible",
]


def generate_guidance(
    issues: list[str],
    guidance_codes: list[str] | None = None,
    max_messages: int = 3,
) -> dict[str, Any]:
    """
    Convert issue/guidance codes into prioritized, human-readable messages.

    Args:
        issues: List of issue codes from quality gate / occlusion detector.
        guidance_codes: Optional explicit guidance codes to include.
        max_messages: Maximum number of messages to return.

    Returns:
        JSON-safe dict with messages list and primary message.
    """
    all_codes = list(dict.fromkeys((guidance_codes or []) + issues))  # deduplicate, preserve order

    # Sort by priority
    def priority(code: str) -> int:
        try:
            return _PRIORITY_ORDER.index(code)
        except ValueError:
            return 999

    sorted_codes = sorted(all_codes, key=priority)[:max_messages]
    messages = [_MESSAGES.get(code, code.replace("_", " ").capitalize()) for code in sorted_codes]

    return {
        "primary_message": messages[0] if messages else "Position your face in the frame.",
        "messages": messages,
        "codes": sorted_codes,
        "ready": len(all_codes) == 0,
    }
