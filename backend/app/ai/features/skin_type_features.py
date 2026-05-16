"""Visual feature extraction for the skin type LightGBM model."""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def image_files(root: Path) -> list[Path]:
    return sorted(path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def skin_type_feature_names() -> list[str]:
    names: list[str] = []
    for prefix, channels in (
        ("rgb", ("b", "g", "r")),
        ("hsv", ("h", "s", "v")),
        ("lab", ("l", "a", "b")),
    ):
        for channel in channels:
            names.extend([f"{prefix}_{channel}_{stat}" for stat in ("mean", "std", "p10", "p50", "p90")])
    names.extend(
        [
            "gray_mean",
            "gray_std",
            "gray_p10",
            "gray_p50",
            "gray_p90",
            "laplacian_var",
            "sobel_mean",
            "sobel_std",
            "edge_density",
            "roughness_mean_abs_laplacian",
            "roughness_laplacian_p90",
            "texture_local_std_mean",
            "texture_local_std_std",
            "texture_local_std_p90",
            "shine_area_ratio",
            "shine_v_mean",
            "shine_s_mean",
            "specular_lab_l_mean",
            "specular_lab_l_p90",
        ]
    )
    return names


def _channel_stats(prefix: str, image: np.ndarray, names: Iterable[str], out: dict[str, float]) -> None:
    for index, channel in enumerate(names):
        values = image[:, :, index].astype(np.float32)
        out[f"{prefix}_{channel}_mean"] = float(np.mean(values))
        out[f"{prefix}_{channel}_std"] = float(np.std(values))
        out[f"{prefix}_{channel}_p10"] = float(np.percentile(values, 10))
        out[f"{prefix}_{channel}_p50"] = float(np.percentile(values, 50))
        out[f"{prefix}_{channel}_p90"] = float(np.percentile(values, 90))


def extract_skin_type_features_from_bgr(image_bgr: np.ndarray) -> dict[str, float]:
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected a BGR image with 3 channels")
    resized = cv2.resize(image_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)

    features: dict[str, float] = {}
    _channel_stats("rgb", resized, ("b", "g", "r"), features)
    _channel_stats("hsv", hsv, ("h", "s", "v"), features)
    _channel_stats("lab", lab, ("l", "a", "b"), features)

    features["gray_mean"] = float(np.mean(gray))
    features["gray_std"] = float(np.std(gray))
    features["gray_p10"] = float(np.percentile(gray, 10))
    features["gray_p50"] = float(np.percentile(gray, 50))
    features["gray_p90"] = float(np.percentile(gray, 90))

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    sobel_mag = cv2.magnitude(sobel_x, sobel_y)
    edges = cv2.Canny(gray.astype(np.uint8), 60, 160)
    local_mean = cv2.blur(gray, (9, 9))
    local_sq_mean = cv2.blur(gray * gray, (9, 9))
    local_std = np.sqrt(np.maximum(local_sq_mean - local_mean * local_mean, 0.0))

    abs_lap = np.abs(lap)
    features["laplacian_var"] = float(np.var(lap))
    features["sobel_mean"] = float(np.mean(sobel_mag))
    features["sobel_std"] = float(np.std(sobel_mag))
    features["edge_density"] = float(np.mean(edges > 0))
    features["roughness_mean_abs_laplacian"] = float(np.mean(abs_lap))
    features["roughness_laplacian_p90"] = float(np.percentile(abs_lap, 90))
    features["texture_local_std_mean"] = float(np.mean(local_std))
    features["texture_local_std_std"] = float(np.std(local_std))
    features["texture_local_std_p90"] = float(np.percentile(local_std, 90))

    v = hsv[:, :, 2].astype(np.float32)
    s = hsv[:, :, 1].astype(np.float32)
    l_chan = lab[:, :, 0].astype(np.float32)
    shine_mask = (v >= np.percentile(v, 92)) & (s <= np.percentile(s, 35)) & (l_chan >= np.percentile(l_chan, 85))
    if np.any(shine_mask):
        features["shine_v_mean"] = float(np.mean(v[shine_mask]))
        features["shine_s_mean"] = float(np.mean(s[shine_mask]))
        features["specular_lab_l_mean"] = float(np.mean(l_chan[shine_mask]))
        features["specular_lab_l_p90"] = float(np.percentile(l_chan[shine_mask], 90))
    else:
        features["shine_v_mean"] = 0.0
        features["shine_s_mean"] = 0.0
        features["specular_lab_l_mean"] = 0.0
        features["specular_lab_l_p90"] = 0.0
    features["shine_area_ratio"] = float(np.mean(shine_mask))

    return {name: float(features[name]) for name in skin_type_feature_names()}


def extract_skin_type_features_from_path(path: Path) -> dict[str, float]:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path.name}")
    return extract_skin_type_features_from_bgr(image)


def feature_schema_metadata() -> dict[str, Any]:
    return {
        "feature_names": skin_type_feature_names(),
        "feature_groups": {
            "lab_color_statistics": [name for name in skin_type_feature_names() if name.startswith("lab_")],
            "hsv_color_statistics": [name for name in skin_type_feature_names() if name.startswith("hsv_")],
            "rgb_statistics": [name for name in skin_type_feature_names() if name.startswith("rgb_")],
            "texture_features": [
                "gray_mean",
                "gray_std",
                "gray_p10",
                "gray_p50",
                "gray_p90",
                "laplacian_var",
                "sobel_mean",
                "sobel_std",
                "texture_local_std_mean",
                "texture_local_std_std",
                "texture_local_std_p90",
            ],
            "edge_roughness_features": [
                "edge_density",
                "roughness_mean_abs_laplacian",
                "roughness_laplacian_p90",
            ],
            "shine_specular_features": [
                "shine_area_ratio",
                "shine_v_mean",
                "shine_s_mean",
                "specular_lab_l_mean",
                "specular_lab_l_p90",
            ],
        },
    }
