from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.app.ai.face.face_detector import (
    _filter_haar_face_candidates,
    _resolve_face_candidates,
    detect_face_bbox,
)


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
        "opencv_haar_filtered",
        "not_detected",
    )


@pytest.mark.parametrize("shape", [(10, 10, 3), (400, 400, 3)])
def test_face_detector_keys_always_present(shape):
    img = np.full(shape, 127, dtype=np.uint8)
    r = detect_face_bbox(img)
    assert set(r.keys()) >= {"bbox", "confidence", "method", "multi_face", "side_face_likely", "error", "num_faces"}


def test_weak_haar_extra_rectangle_is_ignored_for_multi_face():
    r = _resolve_face_candidates(
        [
            {"bbox": [180, 90, 340, 270], "confidence": 0.46, "method": "opencv_haar"},
            {"bbox": [20, 20, 82, 82], "confidence": 0.46, "method": "opencv_haar"},
        ],
        640,
        480,
        method="opencv_haar",
    )

    assert r["bbox"] == [180, 90, 340, 270]
    assert r["multi_face"] is False
    assert r["num_faces"] == 1
    assert r["debug"]["raw_face_count"] == 2
    assert r["debug"]["filtered_face_count"] == 1
    assert "possible_extra_face_ignored" in r["debug"]["warnings"]


def test_strong_separate_secondary_face_counts_as_multi_face():
    r = _resolve_face_candidates(
        [
            {"bbox": [160, 80, 360, 300], "confidence": 0.72, "method": "opencv_haar"},
            {"bbox": [410, 95, 575, 285], "confidence": 0.66, "method": "opencv_haar"},
        ],
        640,
        480,
        method="opencv_haar",
    )

    assert r["multi_face"] is True
    assert r["num_faces"] == 2
    assert r["debug"]["secondary_face_bboxes"] == [[410, 95, 575, 285]]
    assert r["debug"]["multi_face_decision_reason"] == "strong_separate_secondary_faces"


def test_haar_geometry_filter_keeps_real_second_face_without_confidence_gate():
    faces = np.array(
        [
            [160, 80, 200, 220],
            [410, 95, 165, 190],
            [15, 15, 45, 45],
        ]
    )

    filtered = _filter_haar_face_candidates(faces, 640, 480)

    assert filtered["raw_face_count"] == 3
    assert filtered["filtered_face_count"] == 2
    assert filtered["ignored_face_count"] == 1
    assert filtered["primary_bbox"] == [160, 80, 360, 300]
    assert filtered["secondary_bboxes"] == [[410, 95, 575, 285]]
    assert filtered["multi_face_decision_reason"] == "filtered_haar_candidates"
