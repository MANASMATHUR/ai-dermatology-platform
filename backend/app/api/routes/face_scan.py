"""face_scan.py — POST /api/v1/scan/quality-check and POST /api/v1/scan/prepare."""
from __future__ import annotations
import base64
import logging
from typing import Any

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.services.face_acquisition.face_detector import detect_face_bbox
from backend.app.services.face_acquisition.blur_detector import compute_blur_score
from backend.app.services.face_acquisition.lighting_checker import check_lighting
from backend.app.services.face_acquisition.pose_estimator import estimate_pose
from backend.app.services.face_acquisition.landmark_extractor import extract_landmarks
from backend.app.services.face_acquisition.occlusion_detector import detect_occlusions
from backend.app.services.face_acquisition.frame_quality import assess_frame_quality
from backend.app.services.face_acquisition.capture_guidance_generator import generate_guidance
from backend.app.services.preprocessing.image_normalization import normalize_image
from backend.app.services.preprocessing.illumination_correction import correct_illumination
from backend.app.services.preprocessing.color_consistency import correct_white_balance
from backend.app.services.preprocessing.shadow_removal import remove_shadows
from backend.app.services.preprocessing.skin_tone_calibration import calibrate_skin_tone
from backend.app.services.preprocessing.compression_guard import guard_image

logger = logging.getLogger("api.face_scan")
router = APIRouter(prefix="/api/v1/scan", tags=["face-scan"])


class ImagePayload(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded JPEG or PNG image")


class PreparePayload(BaseModel):
    image_base64: str = Field(..., description="Base64-encoded JPEG or PNG image")
    apply_illumination_correction: bool = True
    apply_white_balance: bool = True
    apply_shadow_removal: bool = False


def _decode_image(image_base64: str) -> np.ndarray:
    """Decode base64 image to BGR numpy array. Raises HTTPException on failure."""
    try:
        if "," in image_base64:
            image_base64 = image_base64.split(",", 1)[1]
        raw = base64.b64decode(image_base64)
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ValueError("imdecode returned None")
        return img
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid image: {exc}") from exc


@router.post("/quality-check", summary="Check face image quality")
async def quality_check(payload: ImagePayload) -> dict[str, Any]:
    """
    Run face quality checks on a submitted image.

    Returns structured quality report including:
    - Face detection result
    - Blur score
    - Lighting assessment
    - Pose estimation
    - Occlusion check
    - Composite quality score (0–100)
    - Capture guidance messages

    **Not a medical diagnosis.**
    """
    image_bgr = _decode_image(payload.image_base64)

    # Compression guard
    compression = guard_image(image_bgr)
    if not compression.get("pass", True):
        return {
            "success": False,
            "quality_score": 0,
            "issues": ["image_quality_too_low"],
            "guidance": generate_guidance(["image_quality_too_low"]),
            "compression": compression,
            "disclaimer": "Not a medical diagnosis.",
        }

    # Face detection
    face_result = detect_face_bbox(image_bgr)
    bbox = face_result.get("bbox")

    # Frame quality (blur + lighting)
    quality = assess_frame_quality(image_bgr)
    issues: list[str] = list(quality.get("issues", []))

    # Pose
    pose: dict[str, Any] = {}
    landmarks_result: dict[str, Any] = {}
    if bbox is not None:
        landmarks_result = extract_landmarks(image_bgr)
        landmarks = landmarks_result.get("landmarks")
        if landmarks:
            pose = estimate_pose(image_bgr.shape, landmarks)
        if not pose.get("frontal", True):
            issues.append("not_frontal")

    # Occlusion
    occlusion = detect_occlusions(image_bgr, face_bbox=bbox)
    issues.extend(occlusion.get("issues", []))

    # Composite quality score 0–100
    raw_score = quality.get("quality_score", 0.0)
    face_penalty = 0.0 if bbox is not None else 0.3
    occlusion_penalty = 0.2 if occlusion.get("occlusion_detected") else 0.0
    final_score = max(0.0, raw_score - face_penalty - occlusion_penalty)
    quality_score_100 = round(final_score * 100, 1)

    guidance = generate_guidance(issues)

    return {
        "success": True,
        "quality_score": quality_score_100,
        "pass": quality_score_100 >= 50 and bbox is not None,
        "face_detected": bbox is not None,
        "face_bbox": bbox,
        "face_confidence": face_result.get("confidence"),
        "blur_score": quality.get("blur_score"),
        "lighting": quality.get("lighting"),
        "pose": pose,
        "occlusion": occlusion,
        "issues": issues,
        "guidance": guidance,
        "landmark_count": landmarks_result.get("landmark_count", 0),
        "disclaimer": "Not a medical diagnosis.",
    }


@router.post("/prepare", summary="Preprocess image for analysis pipeline")
async def prepare_image(payload: PreparePayload) -> dict[str, Any]:
    """
    Run the preprocessing pipeline on a submitted image:
    1. Compression guard
    2. Illumination correction (CLAHE)
    3. White balance correction
    4. Shadow removal (optional)
    5. Skin tone calibration
    6. Face detection and crop metadata

    Returns preprocessing metadata. The processed image is NOT returned
    in the response to keep payloads small — use the upload endpoint to
    store images for analysis.

    **Not a medical diagnosis.**
    """
    image_bgr = _decode_image(payload.image_base64)

    # Compression guard
    compression = guard_image(image_bgr)

    processed = image_bgr.copy()

    if payload.apply_illumination_correction:
        processed = correct_illumination(processed)

    if payload.apply_white_balance:
        processed = correct_white_balance(processed)

    if payload.apply_shadow_removal:
        processed = remove_shadows(processed)

    # Face detection on processed image
    face_result = detect_face_bbox(processed)
    bbox = face_result.get("bbox")

    # Skin tone calibration
    skin_tone: dict[str, Any] = {}
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        face_crop = processed[max(0, y1):y2, max(0, x1):x2]
        if face_crop.size > 0:
            skin_tone = calibrate_skin_tone(face_crop)

    # Final quality check on processed image
    quality = assess_frame_quality(processed)

    return {
        "success": True,
        "preprocessing_applied": {
            "illumination_correction": payload.apply_illumination_correction,
            "white_balance": payload.apply_white_balance,
            "shadow_removal": payload.apply_shadow_removal,
        },
        "compression": compression,
        "face_detected": bbox is not None,
        "face_bbox": bbox,
        "skin_tone_calibration": skin_tone,
        "quality_after_preprocessing": {
            "quality_score": round(quality.get("quality_score", 0.0) * 100, 1),
            "blur_score": quality.get("blur_score"),
            "issues": quality.get("issues", []),
        },
        "image_shape": list(image_bgr.shape),
        "disclaimer": "Not a medical diagnosis.",
    }
