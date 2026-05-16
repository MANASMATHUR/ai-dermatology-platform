from __future__ import annotations

import numpy as np

from backend.app.ai.pipelines.skin_scan_pipeline import SkinScanPipeline


def test_skin_scan_pipeline_no_weights_no_crash(tmp_path, monkeypatch):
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
    img = np.full((120, 120, 3), 130, dtype=np.uint8)
    img[40:80, 40:80] = 90
    out = SkinScanPipeline().analyze(img, user_id="u", scan_id="tscan", metadata={})
    assert out["scan_id"] == "tscan"
    assert out["status"] in ("success", "partial", "failed")
    assert out["skin"].get("model_status") == "model_not_loaded"
    assert out["acne"].get("model_status") == "model_not_loaded"
    assert "disclaimer" in out
    required = (
        "scan_id",
        "status",
        "quality",
        "face",
        "skin",
        "acne",
        "pigmentation",
        "aging",
        "skin_tone",
        "summary",
        "assets",
        "disclaimer",
    )
    for k in required:
        assert k in out
    assert out["acne"].get("method") == "classical_cv_fallback"
    assert out["pigmentation"].get("method") == "classical_cv_fallback"
    assert out["skin_tone"].get("method") == "classical_cv_fallback"
