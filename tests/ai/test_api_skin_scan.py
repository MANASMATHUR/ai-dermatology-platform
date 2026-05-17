from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
from httpx import ASGITransport, AsyncClient

from backend.app.main import app
from backend.app.ai.pipelines.skin_scan_pipeline import SkinScanPipeline


def _jpeg_bytes(value: int = 128) -> bytes:
    image = np.full((480, 480, 3), value, dtype=np.uint8)
    image[120:360, 140:340] = value + 20
    ok, buf = cv2.imencode(".jpg", image)
    assert ok
    return buf.tobytes()


@pytest.mark.asyncio
async def test_live_skin_scan_rejects_insufficient_frames():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/analyze/skin/live-scan",
            files=[
                ("frames", ("front.jpg", _jpeg_bytes(), "image/jpeg")),
                ("frames", ("left.jpg", _jpeg_bytes(), "image/jpeg")),
            ],
            data={"steps": json.dumps(["front", "left"])},
        )
    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["scan_type"] == "live_multi_angle"
    assert "insufficient_frames" in body["reason_codes"]
    assert "request_id" in body


@pytest.mark.asyncio
async def test_live_skin_scan_rejects_unsupported_file():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/analyze/skin/live-scan",
            files=[
                ("frames", ("front.txt", b"not an image", "text/plain")),
                ("frames", ("left.jpg", _jpeg_bytes(), "image/jpeg")),
                ("frames", ("right.jpg", _jpeg_bytes(), "image/jpeg")),
            ],
            data={"steps": json.dumps(["front", "left", "right"])},
        )
    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["scan_type"] == "live_multi_angle"
    assert body["rejection_type"] == "unsupported_file_type"
    assert body["reason_codes"] == ["unsupported_file_type"]


@pytest.mark.asyncio
async def test_live_skin_scan_success_multipart_shape(monkeypatch: pytest.MonkeyPatch):
    def fake_analyze_live_skin_scan(frames, steps, metadata):
        return {
            "success": True,
            "status": "success",
            "scan_type": "live_multi_angle",
            "scan_id": metadata["request_id"],
            "request_id": metadata["request_id"],
            "frames_used": len(frames),
            "frames_rejected": 0,
            "coverage": {"front": True, "left": True, "right": True, "coverage_score": 75},
            "image_quality": {"level": "pass", "passed": True, "reason_codes": [], "per_frame": []},
            "face": {"multi_face": False, "primary_bbox": [1, 1, 10, 10], "pose_summary": {}, "per_frame": []},
            "analysis": {
                "acne": {"score": 10, "status": "low", "method": "test"},
                "pigmentation": {"score": 12, "status": "low", "method": "test"},
                "oiliness": {"score": 15, "status": "low", "method": "test"},
                "dryness": {"score": 20, "status": "low", "method": "test"},
                "redness": {"score": 9, "status": "low", "method": "test"},
                "pores": {"score": 18, "status": "low", "method": "test"},
                "aging": {"score": 11, "status": "low", "method": "test"},
                "skin_tone": {"status": "estimated", "method": "test"},
            },
            "masks": {},
            "heatmaps": {},
            "recommendations": [],
            "disclaimer": "AI-estimated visual indicators only. Not a medical diagnosis.",
        }

    monkeypatch.setattr(
        "backend.app.api.v1.endpoints.skin_analysis.analyze_live_skin_scan",
        fake_analyze_live_skin_scan,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/api/v1/analyze/skin/live-scan",
            files=[
                ("frames", ("front.jpg", _jpeg_bytes(), "image/jpeg")),
                ("frames", ("left.jpg", _jpeg_bytes(), "image/jpeg")),
                ("frames", ("right.jpg", _jpeg_bytes(), "image/jpeg")),
            ],
            data={"steps": json.dumps(["front", "left", "right"]), "metadata": json.dumps({"source": "test"})},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["success"] is True
    assert body["scan_type"] == "live_multi_angle"
    assert body["frames_used"] == 3
    assert body["coverage"]["coverage_score"] == 75
    assert body["analysis"]["oiliness"]["method"] == "test"
    assert "AI-estimated visual indicators only" in body["disclaimer"]


def test_normalized_analysis_returns_numeric_acne_zero_for_no_detections():
    analysis = SkinScanPipeline._analysis_summary(
        {
            "acne_report": {
                "status": "success",
                "method": "yolov8n_detection_unet_refinement",
                "lesion_like_count": 0,
                "detections": [],
                "confidence": 0.85,
            }
        },
        {"passed": True, "scores": {"blur_0_100": 90}},
    )
    acne = analysis["acne"]
    assert acne["status"] == "success"
    assert acne["score"] == 0
    assert acne["severity"] == "none"
    assert "No strong acne-like" in acne["summary"]


def test_fine_line_fallback_caps_low_confidence_score():
    analysis = SkinScanPipeline._analysis_summary(
        {
            "wrinkle_report": {
                "status": "opencv_texture_analysis",
                "method": "opencv_texture_analysis",
                "line_density": 0.5,
                "confidence": 0.3,
                "region_scores": {},
            }
        },
        {"passed": True, "scores": {"blur_0_100": 90}},
    )
    assert analysis["aging"]["score"] <= 55
    assert analysis["aging"]["confidence"] == 0.3


def test_overall_score_inverts_condition_severity_scores():
    analysis = {
        "acne": {"score": 50},
        "pigmentation": {"score": 0},
        "redness": {"score": 0},
        "dryness": {"score": 0},
        "oiliness": {"score": 0},
        "pores": {"score": 0},
        "aging": {"score": 0},
        "image_quality": {"score": 100},
    }
    assert SkinScanPipeline._overall_score(analysis) == 90.0


def test_response_schema_contains_new_sections():
    analysis = SkinScanPipeline._analysis_summary(
        {
            "acne_report": {"status": "success", "score": 0, "confidence": 0.8},
            "pigmentation_report": {"status": "heuristic_lab_analysis", "affected_area_ratio": 0.02, "confidence": 0.5},
            "oiliness_report": {"status": "hsv_lab_specular_analysis", "shine_area_ratio": 0.01, "confidence": 0.4},
            "dryness_report": {"status": "opencv_texture_roughness_analysis", "roughness_area_ratio": 0.01, "confidence": 0.4},
            "redness_report": {"status": "hsv_lab_redness_analysis", "redness_area_ratio": 0.01, "confidence": 0.4},
            "pore_report": {"status": "opencv_texture_analysis", "visibility_area_ratio": 0.01, "confidence": 0.4},
            "wrinkle_report": {"status": "opencv_texture_analysis", "line_density": 0.01, "confidence": 0.4, "region_scores": {"cheek": 1}},
            "skin_tone_report": {"status": "calibrated_color_estimate", "ita": 22.0, "monk_tone_estimate": 5, "fitzpatrick_estimate": "III-IV", "confidence": 0.7},
        },
        {"passed": True, "scores": {"blur_0_100": 90}},
    )
    for key in ("oiliness", "dryness", "redness", "pores"):
        assert key in analysis
        assert isinstance(analysis[key]["score"], float)
    assert analysis["skin_tone"]["ita"] == 22.0
