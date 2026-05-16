from __future__ import annotations

import numpy as np

from backend.app.ai.pipelines.product_match_pipeline import ProductMatchPipeline
from backend.app.ai.pipelines.routine_recommendation_pipeline import RoutineRecommendationPipeline
from backend.app.ai.pipelines.skin_scan_pipeline import SkinScanPipeline


def test_final_skin_scan_contract_no_weights_no_fake_predictions(tmp_path, monkeypatch):
    import backend.app.ai.config.model_paths as mp
    from backend.app.ai.models.detection.yolo_acne_detector import YOLOAcneDetector

    def _gen(sid: str):
        d = tmp_path / sid
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _missing_acne_model(self, image_bgr):
        return {
            "status": "model_not_available",
            "model_name": self.model_name,
            "missing_weight_path": "models/weights/acne/yolo_acne.pt",
            "detections": [],
            "confidence": None,
        }

    monkeypatch.setattr(mp, "generated_scans_dir", _gen)
    monkeypatch.setattr(YOLOAcneDetector, "predict", _missing_acne_model)
    img = np.full((512, 512, 3), 142, dtype=np.uint8)
    img[96:430, 136:376] = 166
    out = SkinScanPipeline().analyze(img, user_id="u", scan_id="contract_scan", metadata={"allow_no_face": True})
    required = {
        "scan_id",
        "request_id",
        "image_quality",
        "face_detection",
        "skin_mask_quality",
        "facial_regions",
        "acne_report",
        "pigmentation_report",
        "pih_report",
        "melasma_report",
        "uv_damage_visual_report",
        "wrinkle_report",
        "pore_report",
        "oiliness_report",
        "dryness_report",
        "redness_report",
        "skin_tone_report",
        "skin_type_report",
        "recommended_next_steps",
        "disclaimer",
        "masks",
        "heatmaps",
    }
    assert required <= set(out)
    assert out["acne_report"]["model_status"]["status"] == "model_not_available"
    assert out["acne_report"]["detections"] == []
    assert not any(str(v).startswith("/home/") for v in out["masks"].values() if isinstance(v, str))

    section_keys = (
        "acne_report",
        "pigmentation_report",
        "pih_report",
        "melasma_report",
        "uv_damage_visual_report",
        "wrinkle_report",
        "pore_report",
        "oiliness_report",
        "dryness_report",
        "redness_report",
        "skin_tone_report",
        "skin_type_report",
    )
    allowed_statuses = {"ok", "partial", "model_not_available", "insufficient_quality"}
    for key in section_keys:
        section = out[key]
        assert section["report_status"] in allowed_statuses
        assert section["explanation"]
        assert "not a medical diagnosis" in section["disclaimer"]
        assert section["result_type"] in {"model", "heuristic", "rule", "mixed", "unavailable"}


def test_product_match_pipeline_rules():
    out = ProductMatchPipeline().analyze(
        product_name="Example",
        ingredients_text="Water, Niacinamide, Fragrance, Isopropyl Myristate",
        context={"avoid_ingredients": ["fragrance"]},
    )
    assert out["status"] == "success"
    assert out["result"]["decision"] in {"avoid", "caution"}
    assert "fragrance" in out["result"]["conflicts"]


def test_routine_recommendation_pipeline_schema():
    out = RoutineRecommendationPipeline().recommend(
        {
            "dryness_report": {"roughness_area_ratio": 0.05},
            "oiliness_report": {"shine_area_ratio": 0.01},
            "redness_report": {"redness_area_ratio": 0.04},
            "pigmentation_report": {"affected_area_ratio": 0.04},
        }
    )
    assert out["morning_routine"]
    assert out["night_routine"]
    assert out["patch_test_warning"]
    assert out["model_status"]["status"] == "model_not_available"
