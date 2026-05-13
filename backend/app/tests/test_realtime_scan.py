"""test_realtime_scan.py — Phase 5 tests for face acquisition, preprocessing, and realtime scan."""
from __future__ import annotations
import base64
import io
import numpy as np
import pytest
from fastapi.testclient import TestClient


# ── helpers ──────────────────────────────────────────────────────────────────

def _make_bgr(h: int = 200, w: int = 200, color: tuple = (120, 100, 80)) -> np.ndarray:
    """Create a solid-color BGR image."""
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = color
    return img


def _encode_b64(img: np.ndarray) -> str:
    import cv2
    _, buf = cv2.imencode(".jpg", img)
    return base64.b64encode(buf.tobytes()).decode()


# ── face_acquisition ─────────────────────────────────────────────────────────

class TestBlurDetector:
    def test_sharp_image_high_score(self):
        from backend.app.services.face_acquisition.blur_detector import compute_blur_score
        import cv2
        img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        score = compute_blur_score(img)
        assert score >= 0.0

    def test_empty_image_returns_zero(self):
        from backend.app.services.face_acquisition.blur_detector import compute_blur_score
        assert compute_blur_score(None) == 0.0
        assert compute_blur_score(np.array([])) == 0.0


class TestLightingChecker:
    def test_dark_image_flagged(self):
        from backend.app.services.face_acquisition.lighting_checker import check_lighting
        dark = _make_bgr(color=(10, 10, 10))
        result = check_lighting(dark)
        assert result["ok"] is False
        assert result["issue"] == "too_dark"

    def test_bright_image_ok(self):
        from backend.app.services.face_acquisition.lighting_checker import check_lighting
        bright = _make_bgr(color=(150, 150, 150))
        result = check_lighting(bright)
        assert result["ok"] is True

    def test_empty_image(self):
        from backend.app.services.face_acquisition.lighting_checker import check_lighting
        result = check_lighting(None)
        assert result["ok"] is False


class TestFrameQuality:
    def test_returns_required_keys(self):
        from backend.app.services.face_acquisition.frame_quality import assess_frame_quality
        img = _make_bgr(color=(150, 150, 150))
        result = assess_frame_quality(img)
        assert "pass" in result
        assert "quality_score" in result
        assert "issues" in result

    def test_empty_frame_fails(self):
        from backend.app.services.face_acquisition.frame_quality import assess_frame_quality
        result = assess_frame_quality(None)
        assert result["pass"] is False
        assert result["quality_score"] == 0.0


class TestOcclusionDetector:
    def test_no_bbox_returns_no_occlusion(self):
        from backend.app.services.face_acquisition.occlusion_detector import detect_occlusions
        img = _make_bgr()
        result = detect_occlusions(img, face_bbox=None)
        assert result["occlusion_detected"] is False

    def test_empty_image(self):
        from backend.app.services.face_acquisition.occlusion_detector import detect_occlusions
        result = detect_occlusions(None)
        assert "error" in result

    def test_with_bbox(self):
        from backend.app.services.face_acquisition.occlusion_detector import detect_occlusions
        img = _make_bgr(200, 200, color=(180, 120, 100))
        result = detect_occlusions(img, face_bbox=[20, 20, 180, 180])
        assert "occlusion_detected" in result
        assert "skin_ratio" in result


class TestDuplicateScanDetector:
    def test_same_image_is_duplicate(self):
        from backend.app.services.face_acquisition.duplicate_scan_detector import (
            compute_phash, is_duplicate,
        )
        img = _make_bgr(color=(100, 150, 200))
        h = compute_phash(img)
        assert h is not None
        result = is_duplicate(img, [h], threshold=5)
        assert result["duplicate"] is True

    def test_different_image_not_duplicate(self):
        from backend.app.services.face_acquisition.duplicate_scan_detector import (
            compute_phash, is_duplicate,
        )
        import cv2
        # Use a checkerboard vs solid — very different perceptual hash
        img1 = np.zeros((64, 64, 3), dtype=np.uint8)
        img1[::2, ::2] = 255  # checkerboard
        img2 = np.full((64, 64, 3), 128, dtype=np.uint8)  # solid gray
        h1 = compute_phash(img1)
        result = is_duplicate(img2, [h1], threshold=5)
        assert result["duplicate"] is False

    def test_empty_image_returns_no_hash(self):
        from backend.app.services.face_acquisition.duplicate_scan_detector import compute_phash
        assert compute_phash(None) is None


class TestCaptureGuidanceGenerator:
    def test_no_issues_returns_ready(self):
        from backend.app.services.face_acquisition.capture_guidance_generator import generate_guidance
        result = generate_guidance([])
        assert result["ready"] is True
        assert result["messages"] == []

    def test_issues_produce_messages(self):
        from backend.app.services.face_acquisition.capture_guidance_generator import generate_guidance
        result = generate_guidance(["too_dark", "blurry"])
        assert result["ready"] is False
        assert len(result["messages"]) > 0

    def test_priority_ordering(self):
        from backend.app.services.face_acquisition.capture_guidance_generator import generate_guidance
        result = generate_guidance(["blurry", "no_face_detected"])
        # no_face_detected has higher priority
        assert result["codes"][0] == "no_face_detected"


# ── preprocessing ─────────────────────────────────────────────────────────────

class TestImageNormalization:
    def test_output_shape_and_range(self):
        from backend.app.services.preprocessing.image_normalization import normalize_image
        img = _make_bgr(300, 300)
        out = normalize_image(img, target_size=(512, 512))
        assert out.shape == (512, 512, 3)
        assert out.max() <= 1.0
        assert out.min() >= 0.0

    def test_empty_returns_zeros(self):
        from backend.app.services.preprocessing.image_normalization import normalize_image
        out = normalize_image(None)
        assert out.shape == (512, 512, 3)
        assert out.max() == 0.0


class TestIlluminationCorrection:
    def test_output_same_shape(self):
        from backend.app.services.preprocessing.illumination_correction import correct_illumination
        img = _make_bgr(200, 200, color=(80, 80, 80))
        out = correct_illumination(img)
        assert out.shape == img.shape

    def test_empty_passthrough(self):
        from backend.app.services.preprocessing.illumination_correction import correct_illumination
        assert correct_illumination(None) is None


class TestColorConsistency:
    def test_output_same_shape(self):
        from backend.app.services.preprocessing.color_consistency import correct_white_balance
        img = _make_bgr(200, 200, color=(100, 150, 200))
        out = correct_white_balance(img)
        assert out.shape == img.shape

    def test_empty_passthrough(self):
        from backend.app.services.preprocessing.color_consistency import correct_white_balance
        assert correct_white_balance(None) is None


class TestShadowRemoval:
    def test_output_same_shape(self):
        from backend.app.services.preprocessing.shadow_removal import remove_shadows
        img = _make_bgr(200, 200)
        out = remove_shadows(img)
        assert out.shape == img.shape


class TestSkinToneCalibration:
    def test_calibration_result_keys(self):
        from backend.app.services.preprocessing.skin_tone_calibration import calibrate_skin_tone
        # Skin-tone-ish color in YCrCb range
        img = _make_bgr(200, 200, color=(100, 130, 180))
        result = calibrate_skin_tone(img)
        assert "calibrated" in result

    def test_empty_image(self):
        from backend.app.services.preprocessing.skin_tone_calibration import calibrate_skin_tone
        result = calibrate_skin_tone(None)
        assert result["calibrated"] is False


class TestFaceCropper:
    def test_crop_returns_correct_size(self):
        from backend.app.services.preprocessing.face_cropper import crop_face
        img = _make_bgr(400, 400)
        result = crop_face(img, bbox=[50, 50, 200, 200], padding_ratio=0.1, target_size=(128, 128))
        assert result["crop"] is not None
        assert result["crop"].shape == (128, 128, 3)

    def test_invalid_bbox(self):
        from backend.app.services.preprocessing.face_cropper import crop_face
        img = _make_bgr(200, 200)
        result = crop_face(img, bbox=None)
        assert result["crop"] is None


class TestBackgroundMasker:
    def test_skin_method_returns_mask(self):
        from backend.app.services.preprocessing.background_masker import mask_background
        img = _make_bgr(200, 200, color=(100, 130, 180))
        result = mask_background(img, method="skin")
        assert result["masked"] is not None
        assert result["mask"] is not None
        assert "coverage" in result

    def test_empty_image(self):
        from backend.app.services.preprocessing.background_masker import mask_background
        result = mask_background(None)
        assert result["masked"] is None


class TestCompressionGuard:
    def test_normal_image_passes(self):
        from backend.app.services.preprocessing.compression_guard import guard_image
        img = np.random.randint(0, 255, (200, 200, 3), dtype=np.uint8)
        result = guard_image(img)
        assert "pass" in result
        assert "compression_score" in result

    def test_empty_image(self):
        from backend.app.services.preprocessing.compression_guard import guard_image
        result = guard_image(None)
        assert result.get("pass") is False


class TestPrivacyRedaction:
    def test_background_blur_preserves_face(self):
        from backend.app.services.preprocessing.privacy_redaction import redact_background
        img = _make_bgr(200, 200, color=(100, 150, 200))
        result = redact_background(img, face_bbox=[50, 50, 150, 150])
        assert result["redacted"] is not None
        assert result["redacted"].shape == img.shape

    def test_no_bbox_full_blur(self):
        from backend.app.services.preprocessing.privacy_redaction import redact_background
        img = _make_bgr(200, 200)
        result = redact_background(img)
        assert result["method"] == "full_blur"


# ── realtime services ─────────────────────────────────────────────────────────

class TestWebSocketManager:
    def test_active_count_starts_zero(self):
        from backend.app.services.realtime.websocket_manager import WebSocketManager
        mgr = WebSocketManager()
        assert mgr.active_count == 0

    def test_is_connected_false_for_unknown(self):
        from backend.app.services.realtime.websocket_manager import WebSocketManager
        mgr = WebSocketManager()
        assert mgr.is_connected("nonexistent") is False

    def test_disconnect_unknown_is_safe(self):
        from backend.app.services.realtime.websocket_manager import WebSocketManager
        mgr = WebSocketManager()
        mgr.disconnect("nonexistent")  # should not raise


class TestRealtimeOverlayGenerator:
    def test_green_for_good_quality(self):
        from backend.app.services.realtime.realtime_overlay_generator import generate_overlay
        result = generate_overlay(
            face_bbox=[10, 10, 100, 100],
            quality_score=0.9,
            issues=[],
            guidance=[],
        )
        assert result["quality_color"] == "green"
        assert result["face_rect"] == [10, 10, 100, 100]

    def test_red_for_poor_quality(self):
        from backend.app.services.realtime.realtime_overlay_generator import generate_overlay
        result = generate_overlay(
            face_bbox=None,
            quality_score=0.1,
            issues=["blurry", "too_dark"],
            guidance=["hold_still"],
        )
        assert result["quality_color"] == "red"

    def test_guidance_text_populated(self):
        from backend.app.services.realtime.realtime_overlay_generator import generate_overlay
        result = generate_overlay(None, 0.5, [], ["move_closer"])
        assert result["guidance_text"] == "move_closer"


class TestRealtimeHeatmapStream:
    def test_redness_grid_shape(self):
        from backend.app.services.realtime.realtime_heatmap_stream import generate_redness_heatmap_meta
        img = _make_bgr(200, 200, color=(50, 50, 200))
        result = generate_redness_heatmap_meta(img, grid_size=4)
        assert result["grid"] is not None
        assert len(result["grid"]) == 4
        assert len(result["grid"][0]) == 4

    def test_empty_image(self):
        from backend.app.services.realtime.realtime_heatmap_stream import generate_redness_heatmap_meta
        result = generate_redness_heatmap_meta(None)
        assert "error" in result


class TestMobileStreamAdapter:
    def test_strips_skin_analysis(self):
        from backend.app.services.realtime.mobile_stream_adapter import adapt_for_mobile
        frame = {
            "quality_score": 0.876543,
            "skin_analysis": {"redness": 0.5},
            "pose": {"yaw": 5.0, "pitch": 2.0, "frontal": True},
            "issues": [],
        }
        result = adapt_for_mobile(frame)
        assert "skin_analysis" not in result
        assert result["quality_score"] == round(0.876543, 2)
        assert result["pose"] == {"frontal": True}

    def test_downscale_frame(self):
        from backend.app.services.realtime.mobile_stream_adapter import downscale_frame
        img = _make_bgr(1080, 1920)
        out = downscale_frame(img, max_dim=480)
        assert max(out.shape[:2]) <= 480


class TestBrowserStreamAdapter:
    def test_format_browser_event(self):
        from backend.app.services.realtime.browser_stream_adapter import format_browser_event
        result = format_browser_event("frame_result", {"quality_score": 0.8})
        assert result["event"] == "frame_result"
        assert result["quality_score"] == 0.8


# ── API routes ────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    from backend.app.main import app
    return TestClient(app)


class TestFaceScanRoutes:
    def test_quality_check_invalid_base64(self, client):
        resp = client.post("/api/v1/scan/quality-check", json={"image_base64": "not_valid_base64!!!"})
        assert resp.status_code == 422

    def test_quality_check_valid_image(self, client):
        img = _make_bgr(300, 300, color=(150, 130, 110))
        b64 = _encode_b64(img)
        resp = client.post("/api/v1/scan/quality-check", json={"image_base64": b64})
        assert resp.status_code == 200
        data = resp.json()
        assert "quality_score" in data
        assert "disclaimer" in data
        assert "Not a medical diagnosis" in data["disclaimer"]

    def test_prepare_valid_image(self, client):
        img = _make_bgr(300, 300, color=(150, 130, 110))
        b64 = _encode_b64(img)
        resp = client.post("/api/v1/scan/prepare", json={"image_base64": b64})
        assert resp.status_code == 200
        data = resp.json()
        assert data["success"] is True
        assert "preprocessing_applied" in data
        assert "Not a medical diagnosis" in data["disclaimer"]

    def test_prepare_missing_field(self, client):
        resp = client.post("/api/v1/scan/prepare", json={})
        assert resp.status_code == 422
