"""End-to-end skin scan orchestration (sync) — JSON-safe output."""
from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np

from backend.app.ai.config.model_paths import generated_scans_dir
from backend.app.ai.face.face_detector import detect_face_bbox
from backend.app.ai.face.landmark_detector import detect_landmarks
from backend.app.ai.face.region_mapper import build_region_map
from backend.app.ai.pipelines.acne_pipeline import run_acne_analysis
from backend.app.ai.pipelines.aging_pipeline import run_aging_analysis
from backend.app.ai.pipelines.pigmentation_pipeline import run_pigmentation_analysis
from backend.app.ai.pipelines.skin_tone_pipeline import run_skin_tone_analysis
from backend.app.ai.quality.image_quality import evaluate_image_quality
from backend.app.ai.reports.disclaimer import DISCLAIMER
from backend.app.ai.reports.report_merger import merge_summary
from backend.app.ai.segmentation.skin_segmenter import segment_skin
from backend.app.ai.utils.json_utils import json_safe
from backend.app.ai.utils.logging import get_ai_logger
from backend.app.ai.visualization.mask_writer import write_mask_png

logger = get_ai_logger("skin_scan_pipeline")


class SkinScanPipeline:
    """Runs quality → face → segmentation → visual-indicator modules."""

    def analyze(
        self,
        image: np.ndarray,
        user_id: str | None = None,
        scan_id: str | None = None,
        metadata: dict | None = None,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        meta = dict(metadata or {})
        sid = (scan_id or meta.get("scan_id") or str(uuid.uuid4())).strip().replace("/", "_")[:64]
        scan_dir = generated_scans_dir(sid)

        face_det = detect_face_bbox(image)
        quality = evaluate_image_quality(image, face_detection=face_det)

        allow_no_face = bool(meta.get("allow_no_face"))
        if allow_no_face and quality.get("level") == "fail":
            reasons = set(quality.get("reason_codes") or [])
            hard = {
                "resolution_too_low",
                "resolution_too_large",
                "face_not_visible",
                "multiple_faces",
                "side_face",
                "extreme_blur",
                "empty_image",
            }
            hard_hits = reasons & hard
            if hard_hits == {"face_not_visible"}:
                quality = {
                    **quality,
                    "level": "warning",
                    "passed": True,
                    "reason_codes": ["face_not_visible_bypassed_for_local_test"],
                    "face": {**(quality.get("face") or {}), "local_no_face_bypass": True},
                }

        if quality.get("level") == "fail":
            return json_safe(
                {
                    "scan_id": sid,
                    "request_id": meta.get("request_id", sid),
                    "status": "failed",
                    "quality": quality,
                    "face": {},
                    "skin": {},
                    "acne": {},
                    "pigmentation": {},
                    "aging": {},
                    "skin_tone": {},
                    "summary": {
                        "overall_skin_score": 0,
                        "primary_concerns": quality.get("reason_codes", []),
                        "confidence": 0.0,
                        "explanation": "Image quality below minimum gate.",
                    },
                    "assets": {
                        "skin_mask_url": None,
                        "acne_heatmap_url": None,
                        "pigmentation_heatmap_url": None,
                        "aging_overlay_url": None,
                    },
                    "disclaimer": DISCLAIMER,
                    "user_id": user_id,
                    "timings_ms": {"total_ms": round((time.perf_counter() - t0) * 1000, 2)},
                }
            )

        bbox = face_det.get("bbox")
        lm = detect_landmarks(image, bbox)
        regions = build_region_map(lm)

        skin_raw = segment_skin(image, bbox)
        skin_mask = skin_raw.pop("mask", None)
        skin_mask_path: str | None = None
        if isinstance(skin_mask, np.ndarray) and skin_mask.size:
            skin_mask_path = write_mask_png(scan_dir / "skin_mask.png", skin_mask)
        skin_out = {**skin_raw, "mask_path": skin_mask_path}

        acne = run_acne_analysis(image, regions, scan_dir)
        pig = run_pigmentation_analysis(image, regions, scan_dir)
        aging = run_aging_analysis(image, bbox, scan_dir)
        tone = run_skin_tone_analysis(image, bbox)

        parts = {"acne": acne, "pigmentation": pig, "aging": aging, "skin_tone": tone, "skin": skin_out}
        summary = merge_summary(parts)

        assets = {
            "skin_mask_url": skin_mask_path,
            "acne_heatmap_url": acne.get("heatmap_path") if isinstance(acne, dict) else None,
            "pigmentation_heatmap_url": pig.get("heatmap_path") if isinstance(pig, dict) else None,
            "aging_overlay_url": aging.get("overlay_path") if isinstance(aging, dict) else None,
        }

        overall_status = "success"
        if quality.get("level") == "warning":
            overall_status = "partial"
        if bbox is not None and isinstance(lm, dict) and not lm.get("available") and overall_status == "success":
            overall_status = "partial"
        for block in (acne, pig, aging, tone, skin_out):
            if isinstance(block, dict) and block.get("status") == "partial":
                overall_status = "partial"
            if isinstance(block, dict) and block.get("status") == "failed":
                overall_status = "failed"

        out = {
            "scan_id": sid,
            "request_id": meta.get("request_id", sid),
            "status": overall_status,
            "quality": quality,
            "face": {
                "bbox": bbox,
                "confidence": face_det.get("confidence"),
                "method": face_det.get("method"),
                "multi_face": face_det.get("multi_face"),
                "side_face_likely": face_det.get("side_face_likely"),
                "error": face_det.get("error"),
                "landmarks": lm,
                "regions": regions,
            },
            "skin": skin_out,
            "acne": acne,
            "pigmentation": pig,
            "aging": aging,
            "skin_tone": tone,
            "summary": summary,
            "assets": assets,
            "disclaimer": DISCLAIMER,
            "user_id": user_id,
            "module_status": {
                "acne": acne.get("model_status") if isinstance(acne, dict) else "unknown",
                "pigmentation": pig.get("model_status") if isinstance(pig, dict) else "unknown",
                "skin_segmentation": skin_out.get("model_status"),
                "aging": aging.get("model_status") if isinstance(aging, dict) else "unknown",
                "skin_tone": tone.get("model_status") if isinstance(tone, dict) else "unknown",
            },
            "timings_ms": {"total_ms": round((time.perf_counter() - t0) * 1000, 2)},
        }
        logger.info("skin_scan_done scan_id=%s status=%s", sid, overall_status)
        return json_safe(out)
