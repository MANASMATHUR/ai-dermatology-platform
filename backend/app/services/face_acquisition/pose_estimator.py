"""pose_estimator.py — Head pose estimation from facial landmarks."""
from __future__ import annotations
import logging
from typing import Any
import numpy as np

logger = logging.getLogger(__name__)

# 3D model points for solvePnP (generic face model)
_MODEL_POINTS = np.array([
    (0.0, 0.0, 0.0),        # Nose tip
    (0.0, -330.0, -65.0),   # Chin
    (-225.0, 170.0, -135.0), # Left eye corner
    (225.0, 170.0, -135.0),  # Right eye corner
    (-150.0, -150.0, -125.0), # Left mouth corner
    (150.0, -150.0, -125.0),  # Right mouth corner
], dtype=np.float64)

# MediaPipe landmark indices for the 6 model points above
_LANDMARK_INDICES = [1, 152, 263, 33, 287, 57]


def estimate_pose(
    image_shape: tuple[int, int],
    landmarks_normalized: list[tuple[float, float]],
) -> dict[str, Any]:
    """
    Estimate yaw, pitch, roll from 6 facial landmarks using solvePnP.
    Returns JSON-safe dict with angles in degrees.
    """
    if not landmarks_normalized or len(landmarks_normalized) < max(_LANDMARK_INDICES) + 1:
        return {"error": "insufficient_landmarks", "yaw": None, "pitch": None, "roll": None}

    try:
        import cv2
        h, w = image_shape[:2]
        focal = w
        cam_matrix = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1))

        image_pts = np.array(
            [(landmarks_normalized[i][0] * w, landmarks_normalized[i][1] * h) for i in _LANDMARK_INDICES],
            dtype=np.float64,
        )

        success, rvec, tvec = cv2.solvePnP(_MODEL_POINTS, image_pts, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)
        if not success:
            return {"error": "solvePnP_failed", "yaw": None, "pitch": None, "roll": None}

        rmat, _ = cv2.Rodrigues(rvec)
        sy = float(np.sqrt(rmat[0, 0] ** 2 + rmat[1, 0] ** 2))
        pitch = float(np.degrees(np.arctan2(-rmat[2, 0], sy)))
        yaw = float(np.degrees(np.arctan2(rmat[1, 0], rmat[0, 0])))
        roll = float(np.degrees(np.arctan2(rmat[2, 1], rmat[2, 2])))

        return {
            "yaw": round(yaw, 2),
            "pitch": round(pitch, 2),
            "roll": round(roll, 2),
            "frontal": abs(yaw) < 20 and abs(pitch) < 20,
        }
    except Exception as exc:
        logger.exception("Pose estimation failed")
        return {"error": str(exc), "yaw": None, "pitch": None, "roll": None}
