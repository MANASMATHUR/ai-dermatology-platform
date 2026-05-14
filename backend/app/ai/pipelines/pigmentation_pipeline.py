"""Pigmentation visual indicators — LAB/HSV, tone-normalized; YOLO optional."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.inference.model_loader import resolve_for_task, try_load_yolo
from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("pigmentation")


def run_pigmentation_analysis(image_bgr: np.ndarray, regions: dict[str, Any], scan_dir: Path) -> dict[str, Any]:
    resolved = resolve_for_task("pigmentation_detection")
    model = try_load_yolo(resolved) if resolved.runtime == "pytorch" else None
    if model is not None:
        try:
            results = model.predict(source=image_bgr, verbose=False)
            dets: list[dict[str, Any]] = []
            for r in results:
                if r.boxes is None:
                    continue
                for b in r.boxes:
                    xyxy = b.xyxy[0].tolist()
                    conf = float(b.conf[0]) if b.conf is not None else 0.0
                    cls = int(b.cls[0]) if b.cls is not None else -1
                    dets.append({"bbox_xyxy": [int(x) for x in xyxy], "confidence": round(conf, 4), "class_id": cls})
            return {
                "status": "success",
                "method": "yolo",
                "model_status": "loaded",
                "detections": dets,
                "region_scores": {},
            }
        except Exception:
            logger.exception("pigmentation_yolo_failed")
    return classical_pigmentation(image_bgr, regions, scan_dir)


def classical_pigmentation(image_bgr: np.ndarray, regions: dict[str, Any], scan_dir: Path) -> dict[str, Any]:
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    L = lab[:, :, 0].astype(np.float32)
    base = float(np.median(L))
    delta = np.clip(np.abs(L - base), 0, 80)
    heat = cv2.normalize(delta, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    from backend.app.ai.visualization.heatmap_writer import write_heatmap_png

    hp = write_heatmap_png(scan_dir / "pigmentation_heatmap.png", heat)
    h, w = image_bgr.shape[:2]
    region_scores: dict[str, float] = {}
    reg_map = regions.get("regions") if isinstance(regions, dict) else {}
    if isinstance(reg_map, dict):
        for name, box in reg_map.items():
            if not isinstance(box, dict):
                continue
            x1, y1, x2, y2 = int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            region_scores[name] = round(float(np.mean(delta[y1:y2, x1:x2])), 3)
    return {
        "status": "partial",
        "method": "classical_cv_fallback",
        "model_status": "model_not_loaded",
        "indicators": {
            "uneven_luminance_proxy": round(float(np.std(L) / 25.0), 3),
            "label": "AI-estimated uneven tone / PIH-like contrast proxy — not diagnosis.",
        },
        "region_scores": region_scores,
        "heatmap_path": hp,
    }
