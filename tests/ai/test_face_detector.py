from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.app.ai.face.face_detector import detect_face_bbox


def test_blank_image_not_detected():
    img = np.zeros((200, 200, 3), dtype=np.uint8)
    r = detect_face_bbox(img)
    assert r["method"] == "not_detected"
    assert r["bbox"] is None
    assert r["confidence"] == 0.0
    assert "error" in r


def test_synthetic_face_like_no_crash():
    img = np.full((199, 199, 3), (180, 150, 120), dtype=np.uint8)
    cv2.ellipse(img, (99, 110), (60, 75), 0, 0, 360, (200, 170, 140), -1)
    r = detect_face_bbox(img)
    for k in ("bbox", "confidence", "method", "error"):
        assert k in r
    assert r["method"] in (
        "mediapipe_face_detection",
        "mediapipe_facemesh",
        "opencv_haar",
        "not_detected",
    )


@pytest.mark.parametrize("shape", [(10, 10, 3), (400, 400, 3)])
def test_face_detector_keys_always_present(shape):
    img = np.full(shape, 127, dtype=np.uint8)
    r = detect_face_bbox(img)
    assert set(r.keys()) >= {"bbox", "confidence", "method", "multi_face", "side_face_likely", "error", "num_faces"}
