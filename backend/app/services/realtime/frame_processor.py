"""frame_processor.py — Lightweight per-frame analysis for real-time scanning."""
from __future__ import annotations
import base64
import hashlib
import logging
import time
from typing import Any

import cv2
import numpy as np

from .quality_gate import run_quality_gate

logger = logging.getLogger(__name__)

# Throttle: run heavy inference at most every N frames
INFERENCE_THROTTLE_FRAMES = 5


def decode_frame(data: str | bytes) -> np.ndarray | None:
    """
    Decode a frame from base64 string or raw bytes to BGR numpy array.
    Returns None on failure.
    """
    try:
        if isinstance(data, str):
            # Strip data URI prefix if present
            if "," in data:
                data = data.split(",", 1)[1]
            raw = base64.b64decode(data)
        else:
            raw = data
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img
    except Exception as exc:
        logger.warning("Frame decode failed: %s", exc)
        return None


def frame_hash(image_bgr: np.ndarray) -> str:
    """Compute a fast perceptual hash for cache deduplication."""
    small = cv2.resize(image_bgr, (16, 16))
    return hashlib.md5(small.tobytes()).hexdigest()


def process_frame(
    image_bgr: np.ndarray,
    frame_index: int = 0,
    frame_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Run the lightweight real-time frame analysis pipeline:
      1. Quality gate (blur + lighting + face size)
      2. Face detection
      3. Pose estimation
      4. Throttled lightweight skin analysis (every N frames)

    Args:
        image_bgr: Decoded BGR frame.
        frame_index: Frame counter for throttling.
        frame_cache: Optional dict for caching repeated frames.

    Returns:
        JSON-safe frame analysis result.
    """
    if image_bgr is None or image_bgr.size == 0:
        return {"error": "empty_frame", "pass": False}

    t0 = time.monotonic()

    # Cache check
    fhash = frame_hash(image_bgr)
    if frame_cache is not None and fhash in frame_cache:
        cached = dict(frame_cache[fhash])
        cached["cached"] = True
        return cached

    # Face detection (lightweight)
    from backend.app.services.face_acquisition.face_detector import detect_face_bbox
    face_result = detect_face_bbox(image_bgr)
    bbox = face_result.get("bbox")

    # Quality gate
    quality = run_quality_gate(image_bgr, face_bbox=bbox)

    result: dict[str, Any] = {
        "pass": quality["pass"],
        "quality_score": quality["quality_score"],
        "issues": quality["issues"],
        "guidance": quality["guidance"],
        "blur_score": quality["blur_score"],
        "brightness": quality["brightness"],
        "face_detected": bbox is not None,
        "face_bbox": bbox,
        "face_confidence": face_result.get("confidence"),
        "cached": False,
    }

    if not quality["pass"]:
        result["processing_ms"] = round((time.monotonic() - t0) * 1000, 1)
        return result

    # Pose estimation (only when face detected)
    pose: dict[str, Any] = {}
    if bbox is not None:
        from backend.app.services.face_acquisition.pose_estimator import estimate_pose
        from backend.app.services.face_acquisition.landmark_extractor import extract_landmarks
        lm_result = extract_landmarks(image_bgr)
        landmarks = lm_result.get("landmarks")
        if landmarks:
            pose = estimate_pose(image_bgr.shape, landmarks)
    result["pose"] = pose

    # Throttled lightweight skin analysis
    skin_analysis: dict[str, Any] = {}
    if frame_index % INFERENCE_THROTTLE_FRAMES == 0 and bbox is not None:
        x1, y1, x2, y2 = bbox
        face_crop = image_bgr[max(0, y1):y2, max(0, x1):x2]
        if face_crop.size > 0:
            from backend.app.services.detection.redness.redness_map import analyze_redness
            from backend.app.services.detection.texture.skin_texture_score import compute_texture_score
            from backend.app.services.ethnicity.skin_tone_classifier import classify_skin_tone
            skin_analysis = {
                "redness": analyze_redness(face_crop),
                "texture": compute_texture_score(face_crop),
                "skin_tone": classify_skin_tone(face_crop),
            }
    result["skin_analysis"] = skin_analysis
    result["processing_ms"] = round((time.monotonic() - t0) * 1000, 1)
    result["disclaimer"] = "AI-estimated visual indicators — not a clinical diagnosis."

    if frame_cache is not None:
        frame_cache[fhash] = result

    return result
