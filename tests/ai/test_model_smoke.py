from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from backend.app.ai.classifiers.skin_type_lightgbm import SkinTypeLightGBM
from backend.app.ai.inference.model_loader import pick_device, resolve_for_task
from backend.app.ai.models.detection.yolo_acne_detector import YOLOAcneDetector
from backend.app.ai.models.segmentation.unet_skin_segmenter import UNetSkinSegmenter
from backend.app.ai.utils.json_utils import json_safe


def _synthetic_safe_skin_image(size: int = 640) -> np.ndarray:
    image = np.full((size, size, 3), 132, dtype=np.uint8)
    image[size // 4 : size * 3 // 4, size // 3 : size * 2 // 3] = (120, 150, 176)
    return image


def _assert_json_safe(payload: dict[str, Any]) -> dict[str, Any]:
    safe = json_safe(payload)
    json.dumps(safe)
    assert _find_absolute_path_leak(safe) is None
    return safe


def _find_absolute_path_leak(value: Any) -> str | None:
    if isinstance(value, dict):
        for item in value.values():
            leaked = _find_absolute_path_leak(item)
            if leaked is not None:
                return leaked
    elif isinstance(value, list):
        for item in value:
            leaked = _find_absolute_path_leak(item)
            if leaked is not None:
                return leaked
    elif isinstance(value, str):
        path = Path(value)
        if path.is_absolute() or value.startswith(("/home/", "/tmp/", "/var/", "/Users/")):
            return value
    return None


def _assert_confidence_or_documented_absence(value: Any) -> None:
    if value is None:
        return
    assert isinstance(value, int | float)
    assert 0.0 <= float(value) <= 1.0


def test_yolo_acne_detector_smoke_registry_artifact_cpu_json_safe() -> None:
    resolved = resolve_for_task("acne_detection")
    if resolved.runtime == "none":
        pytest.skip("acne_detection has no trained registry artifact")
    pytest.importorskip("ultralytics", reason="ultralytics runtime is required for YOLO smoke inference")
    assert resolved.runtime == "pytorch"
    assert resolved.path is not None
    assert resolved.path.is_file()
    assert resolved.path.stat().st_size > 0
    assert resolved.framework.lower() in {"yolo", "yolov8n"}
    assert resolved.config.get("classes")
    assert str(pick_device()) == "cpu"

    output = YOLOAcneDetector().predict(_synthetic_safe_skin_image())
    safe = _assert_json_safe(output)

    assert safe["status"] == "success"
    assert isinstance(safe["detections"], list)
    _assert_confidence_or_documented_absence(safe.get("confidence"))
    for detection in safe["detections"]:
        assert set(detection) >= {"bbox_xyxy", "confidence", "class_id", "label"}
        _assert_confidence_or_documented_absence(detection["confidence"])


def test_skin_type_lightgbm_smoke_registry_artifact_cpu_json_safe() -> None:
    resolved = resolve_for_task("skin_type_classification")
    if resolved.runtime == "none":
        pytest.skip("skin_type_classification has no trained registry artifact")
    pytest.importorskip("lightgbm", reason="lightgbm runtime is required for skin type smoke inference")
    assert resolved.runtime == "lightgbm"
    assert resolved.path is not None
    assert resolved.path.is_file()
    assert resolved.path.stat().st_size > 0
    assert resolved.framework.lower() == "lightgbm"
    assert resolved.config.get("classes")
    assert str(pick_device()) == "cpu"

    metadata_path = Path(resolved.config["metadata_path"])
    if not metadata_path.is_absolute():
        metadata_path = Path.cwd() / metadata_path
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_names = metadata["feature_names"]
    features = {name: 0.0 for name in feature_names}
    features.update(
        {
            "rgb_b_mean": 122.0,
            "rgb_g_mean": 148.0,
            "rgb_r_mean": 176.0,
            "hsv_s_mean": 38.0,
            "hsv_v_mean": 176.0,
            "lab_l_mean": 62.0,
            "shine_area_ratio": 0.02,
            "roughness_mean_abs_laplacian": 0.01,
            "texture_local_std_mean": 0.02,
        }
    )

    output = SkinTypeLightGBM().predict(features)
    safe = _assert_json_safe(output)

    assert safe["status"] == "success"
    assert safe["model_status"]["status"] == "model_loaded"
    assert safe["skin_type_estimate"] in resolved.config["classes"]
    _assert_confidence_or_documented_absence(safe["confidence"])
    assert set(safe["features_used"]) == set(feature_names)


def test_unet_skin_segmentation_smoke_if_registry_artifact_available() -> None:
    resolved = resolve_for_task("skin_segmentation")
    if resolved.runtime == "none":
        pytest.skip("skin_segmentation has no trained registry artifact")
    if resolved.runtime == "onnx":
        pytest.importorskip("onnxruntime", reason="onnxruntime is required for U-Net smoke inference")
    assert resolved.runtime in {"onnx", "pytorch", "tensorrt"}
    assert resolved.path is not None
    assert resolved.path.is_file()
    assert resolved.path.stat().st_size > 0
    assert resolved.framework.lower() == "unet"
    assert resolved.config.get("classes")
    assert str(pick_device()) == "cpu"

    output = UNetSkinSegmenter().segment(_synthetic_safe_skin_image(256), face_bbox=[72, 48, 184, 218])
    safe = _assert_json_safe(output)

    assert safe["status"] == "success"
    assert safe["model_status"] == "loaded"
    assert safe["method"] == "unet_onnx"
    _assert_confidence_or_documented_absence(safe["confidence"])
    assert isinstance(safe["mask"], list)
