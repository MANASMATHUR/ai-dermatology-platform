"""Acne visual indicators — YOLO if weights exist; else classical proxy (no fake boxes)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.app.ai.inference.model_loader import resolve_for_task, try_load_yolo
from backend.app.ai.utils.logging import get_ai_logger

logger = get_ai_logger("acne")


def run_acne_analysis(image_bgr: np.ndarray, regions: dict[str, Any], scan_dir: Path) -> dict[str, Any]:
    resolved = resolve_for_task("acne_detection")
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
                "severity": _severity_from_detections(dets),
                "region_counts": {},
            }
        except Exception:
            logger.exception("acne_yolo_failed")
    return classical_acne_proxy(image_bgr, regions, scan_dir)


def classical_acne_proxy(image_bgr: np.ndarray, regions: dict[str, Any], scan_dir: Path) -> dict[str, Any]:
    h, w = image_bgr.shape[:2]
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    a = lab[:, :, 1].astype(np.float32)
    bch = lab[:, :, 2].astype(np.float32)
    high_a = (a > np.percentile(a, 92)).astype(np.uint8) * 255
    heat = cv2.normalize(high_a, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    heat_path = scan_dir / "acne_heatmap.png"
    from backend.app.ai.visualization.heatmap_writer import write_heatmap_png

    hp = write_heatmap_png(heat_path, heat)
    region_counts: dict[str, int] = {}
    reg_map = regions.get("regions") if isinstance(regions, dict) else {}
    if isinstance(reg_map, dict):
        for name, box in reg_map.items():
            if not isinstance(box, dict):
                continue
            x1, y1, x2, y2 = int(box["x1"]), int(box["y1"]), int(box["x2"]), int(box["y2"])
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = high_a[y1:y2, x1:x2]
            region_counts[name] = int(np.sum(crop > 200) // 50)
    score = int(max(0, min(100, round(float(np.mean(a)) * 0.35))))
    return {
        "status": "partial",
        "method": "classical_cv_fallback",
        "model_status": "model_not_loaded",
        "detections": [],
        "severity": {"overall_visual_proxy_0_100": score, "label": "AI-estimated redness / texture proxy — not lesion count."},
        "region_counts": region_counts,
        "heatmap_path": hp,
    }


def _severity_from_detections(dets: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(dets)
    return {"lesion_like_detections": n, "overall_visual_proxy_0_100": int(max(0, min(100, n * 8)))}
