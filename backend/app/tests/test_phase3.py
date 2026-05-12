"""
test_phase3.py — CI-safe tests for Phase 3 Track A/B/C.
No GPU, no model files, no real datasets required.
"""
import numpy as np
import pytest


# ── helpers ──────────────────────────────────────────────────────────────────

def _solid_bgr(h: int = 100, w: int = 100, b: int = 120, g: int = 100, r: int = 80) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = b
    img[:, :, 1] = g
    img[:, :, 2] = r
    return img


# ── Track A: redness ─────────────────────────────────────────────────────────

def test_redness_map_returns_score():
    from backend.app.services.detection.redness.redness_map import analyze_redness
    result = analyze_redness(_solid_bgr())
    assert "redness_score" in result
    assert result["redness_score"] is not None
    assert 0.0 <= result["redness_score"] <= 1.0


def test_redness_map_empty_image():
    from backend.app.services.detection.redness.redness_map import analyze_redness
    result = analyze_redness(np.array([]))
    assert result["redness_score"] is None


def test_barrier_damage_returns_score():
    from backend.app.services.detection.redness.barrier_damage import estimate_barrier_damage
    result = estimate_barrier_damage(_solid_bgr(), redness_score=0.3)
    assert "barrier_damage_score" in result
    assert result["barrier_damage_score"] is not None


def test_inflammation_detector():
    from backend.app.services.detection.redness.inflammation_detector import detect_inflammation
    result = detect_inflammation(_solid_bgr())
    assert "inflammation_likelihood" in result


# ── Track A: texture ─────────────────────────────────────────────────────────

def test_dryness_detection():
    from backend.app.services.detection.texture.dryness_detection import detect_dryness
    result = detect_dryness(_solid_bgr())
    assert "dryness_score" in result
    assert "oiliness_score" in result
    assert result["dryness_score"] is not None


def test_roughness_analysis():
    from backend.app.services.detection.texture.roughness_analysis import analyze_roughness
    result = analyze_roughness(_solid_bgr())
    assert "roughness_score" in result
    assert 0.0 <= result["roughness_score"] <= 1.0


def test_texture_score():
    from backend.app.services.detection.texture.skin_texture_score import compute_texture_score
    result = compute_texture_score(_solid_bgr())
    assert "texture_score" in result
    assert result["texture_score"] is not None


def test_pore_analysis():
    from backend.app.services.detection.texture.pore_analysis import analyze_pores
    result = analyze_pores(_solid_bgr())
    assert "pore_visibility_score" in result


# ── Track A: skin tone ────────────────────────────────────────────────────────

def test_skin_tone_classifier():
    from backend.app.services.ethnicity.skin_tone_classifier import classify_skin_tone
    result = classify_skin_tone(_solid_bgr(r=180, g=140, b=120))
    assert "fitzpatrick_type" in result
    assert result["fitzpatrick_type"] in ("I", "II", "III", "IV", "V", "VI")


def test_melanin_index():
    from backend.app.services.ethnicity.melanin_calibration import estimate_melanin_index
    result = estimate_melanin_index(_solid_bgr())
    assert "melanin_index" in result
    assert result["melanin_index"] is not None


def test_adaptive_thresholds():
    from backend.app.services.ethnicity.adaptive_thresholds import get_adaptive_thresholds
    for ftype in ("I", "II", "III", "IV", "V", "VI", "unknown"):
        result = get_adaptive_thresholds(ftype)
        assert "threshold_multipliers" in result


# ── Track A: face acquisition ─────────────────────────────────────────────────

def test_blur_detector():
    from backend.app.services.face_acquisition.blur_detector import compute_blur_score, is_blurry
    img = _solid_bgr()
    score = compute_blur_score(img)
    assert isinstance(score, float)
    assert score >= 0.0
    assert isinstance(is_blurry(img), bool)


def test_lighting_checker_dark():
    from backend.app.services.face_acquisition.lighting_checker import check_lighting
    dark = np.zeros((100, 100, 3), dtype=np.uint8)
    result = check_lighting(dark)
    assert result["ok"] is False
    assert result["issue"] == "too_dark"


def test_lighting_checker_ok():
    from backend.app.services.face_acquisition.lighting_checker import check_lighting
    normal = np.full((100, 100, 3), 128, dtype=np.uint8)
    result = check_lighting(normal)
    assert result["ok"] is True


def test_segmentation_postprocess():
    from backend.app.services.segmentation.segmentation_postprocess import postprocess_mask, mask_to_summary
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[20:80, 20:80] = 255
    cleaned = postprocess_mask(mask)
    assert cleaned.shape == mask.shape
    summary = mask_to_summary(cleaned, "skin")
    assert "coverage_pct" in summary
    assert summary["coverage_pct"] > 0


def test_pigmentation_detector():
    from backend.app.services.detection.pigmentation.pigmentation_detector import detect_pigmentation
    result = detect_pigmentation(_solid_bgr())
    assert "pigmentation_score" in result
    assert result["pigmentation_score"] is not None


# ── Track B: metrics ──────────────────────────────────────────────────────────

def test_compute_iou():
    from training.evaluation.metrics import compute_iou
    pred = np.zeros((10, 10), dtype=np.int32)
    gt = np.zeros((10, 10), dtype=np.int32)
    pred[2:5, 2:5] = 1
    gt[2:5, 2:5] = 1
    result = compute_iou(pred, gt, num_classes=2)
    assert result["mean_iou"] == 1.0


def test_compute_dice():
    from training.evaluation.metrics import compute_dice
    pred = np.zeros((10, 10), dtype=np.int32)
    gt = np.zeros((10, 10), dtype=np.int32)
    result = compute_dice(pred, gt, num_classes=2)
    assert "mean_dice" in result


def test_compute_pixel_accuracy():
    from training.evaluation.metrics import compute_pixel_accuracy
    pred = np.array([[0, 1], [1, 0]])
    gt = np.array([[0, 1], [1, 0]])
    assert compute_pixel_accuracy(pred, gt) == 1.0


def test_iou_box():
    from training.evaluation.metrics import iou_box
    assert iou_box([0, 0, 2, 2], [0, 0, 2, 2]) == pytest.approx(1.0, abs=1e-4)
    assert iou_box([0, 0, 1, 1], [2, 2, 3, 3]) == pytest.approx(0.0, abs=1e-4)


def test_format_epoch_summary():
    from training.evaluation.metrics import format_epoch_summary
    result = format_epoch_summary(1, 0.5, {"mean_iou": 0.75})
    assert result["epoch"] == 1
    assert result["train_loss"] == 0.5
    assert result["mean_iou"] == 0.75


def test_dataset_loader_missing_dir_raises():
    from training.datasets.loaders.acne_dataset import AcneDetectionDataset
    with pytest.raises(FileNotFoundError):
        AcneDetectionDataset(images_dir="/nonexistent/images", labels_dir="/nonexistent/labels")


def test_segmentation_dataset_missing_dir_raises():
    from training.datasets.loaders.segmentation_dataset import SegmentationDataset
    with pytest.raises(FileNotFoundError):
        SegmentationDataset(images_dir="/nonexistent/images", masks_dir="/nonexistent/masks")


def test_pigmentation_dataset_missing_dir_raises():
    from training.datasets.loaders.pigmentation_dataset import PigmentationDataset
    with pytest.raises(FileNotFoundError):
        PigmentationDataset(root_dir="/nonexistent/root")


def test_acne_trainer_missing_config_raises():
    from training.trainers.acne_trainer import train_acne_detector
    with pytest.raises(FileNotFoundError):
        train_acne_detector("/nonexistent/config.yaml")


def test_segmentation_trainer_missing_config_raises():
    from training.trainers.segmentation_trainer import train_segmentation_model
    with pytest.raises(FileNotFoundError):
        train_segmentation_model("/nonexistent/config.yaml")


def test_pigmentation_trainer_missing_config_raises():
    from training.trainers.pigmentation_trainer import train_pigmentation_classifier
    with pytest.raises(FileNotFoundError):
        train_pigmentation_classifier("/nonexistent/config.yaml")


def test_export_onnx_missing_model_raises():
    from backend.scripts.export_onnx import export_yolo_to_onnx
    with pytest.raises(FileNotFoundError):
        export_yolo_to_onnx("/nonexistent/model.pt", ".")


def test_trt_missing_onnx_raises():
    from backend.scripts.optimize_tensorrt import optimize_onnx_to_trt
    with pytest.raises(FileNotFoundError):
        optimize_onnx_to_trt("/nonexistent/model.onnx", "/tmp/out.trt")


# ── Track C: quality gate ─────────────────────────────────────────────────────

def test_quality_gate_pass():
    from backend.app.services.realtime.quality_gate import run_quality_gate
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    # Add some texture so blur score is non-trivial
    img[50:150, 50:150] = 200
    result = run_quality_gate(img, face_bbox=[40, 40, 160, 160])
    assert "pass" in result
    assert "quality_score" in result
    assert isinstance(result["issues"], list)


def test_quality_gate_dark_fails():
    from backend.app.services.realtime.quality_gate import run_quality_gate
    dark = np.zeros((200, 200, 3), dtype=np.uint8)
    result = run_quality_gate(dark)
    assert result["pass"] is False
    assert "too_dark" in result["issues"]


def test_quality_gate_no_face():
    from backend.app.services.realtime.quality_gate import run_quality_gate
    img = np.full((200, 200, 3), 128, dtype=np.uint8)
    result = run_quality_gate(img, face_bbox=None)
    assert "no_face_detected" in result["issues"]


# ── Track C: capture guidance ─────────────────────────────────────────────────

def test_capture_session_lifecycle():
    from backend.app.services.realtime.capture_guidance import CaptureSession, check_angle_match
    session = CaptureSession(required_angles=["front", "left"])
    assert session.current_angle == "front"
    assert not session.complete
    session.mark_captured("front")
    assert session.current_angle == "left"
    session.mark_captured("left")
    assert session.complete


def test_check_angle_match_front():
    from backend.app.services.realtime.capture_guidance import check_angle_match
    assert check_angle_match(0.0, 0.0, "front") is True
    assert check_angle_match(45.0, 0.0, "front") is False


def test_get_pose_guidance():
    from backend.app.services.realtime.capture_guidance import get_pose_guidance
    guidance = get_pose_guidance(0.0, 0.0, "left")
    assert "turn_left" in guidance


def test_capture_session_to_dict():
    from backend.app.services.realtime.capture_guidance import CaptureSession
    session = CaptureSession(required_angles=["front"])
    d = session.to_dict()
    assert "current_angle" in d
    assert "guidance" in d
    assert "progress" in d


# ── Track C: frame processor ──────────────────────────────────────────────────

def test_decode_frame_from_bytes():
    import cv2
    from backend.app.services.realtime.frame_processor import decode_frame
    img = np.full((50, 50, 3), 128, dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    result = decode_frame(buf.tobytes())
    assert result is not None
    assert result.shape[2] == 3


def test_decode_frame_invalid():
    from backend.app.services.realtime.frame_processor import decode_frame
    result = decode_frame(b"not_an_image")
    assert result is None


def test_frame_hash_consistent():
    from backend.app.services.realtime.frame_processor import frame_hash
    img = _solid_bgr()
    assert frame_hash(img) == frame_hash(img)


# ── Track C: session manager ──────────────────────────────────────────────────

def test_session_create_and_get():
    from backend.app.services.realtime.scan_session_manager import create_session, get_session, close_session
    session = create_session(user_id="test_user")
    sid = session["session_id"]
    assert sid
    retrieved = get_session(sid)
    assert retrieved is not None
    assert retrieved["session_id"] == sid
    close_session(sid)
    assert get_session(sid) is None


def test_session_update():
    from backend.app.services.realtime.scan_session_manager import create_session, update_session, get_session, close_session
    session = create_session()
    sid = session["session_id"]
    updated = update_session(sid, {"frames_processed": 10})
    assert updated["frames_processed"] == 10
    close_session(sid)


def test_session_missing_returns_none():
    from backend.app.services.realtime.scan_session_manager import get_session
    assert get_session("nonexistent-session-id") is None


# ── FastAPI app import ────────────────────────────────────────────────────────

def test_app_imports_cleanly():
    from backend.app.main import app
    assert app is not None


@pytest.mark.asyncio
async def test_root_endpoint():
    from httpx import AsyncClient, ASGITransport
    from backend.app.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/")
    assert resp.status_code == 200
