"""test_skin_analysis.py — Phase 6 tests for face analyzer pipeline and analysis API."""
from __future__ import annotations
import base64
import numpy as np
import pytest
from fastapi.testclient import TestClient


def _bgr(h=200, w=200, color=(120, 100, 80)):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = color
    return img


def _b64(img):
    import cv2
    _, buf = cv2.imencode(".jpg", img)
    return base64.b64encode(buf.tobytes()).decode()


# ── dermatologist_escalation ──────────────────────────────────────────────────

class TestDermatologistEscalation:
    def test_no_escalation_for_low_scores(self):
        from backend.app.services.detection.face_analyzer.dermatologist_escalation import check_escalation
        result = check_escalation({"acne": {"severity_score": 0.1}, "redness": {"redness_score": 0.1}})
        assert result["needed"] is False
        assert result["triggers"] == []

    def test_escalation_for_high_redness(self):
        from backend.app.services.detection.face_analyzer.dermatologist_escalation import check_escalation
        result = check_escalation({"redness": {"redness_score": 0.9, "barrier_damage_score": 0.1}})
        assert result["needed"] is True
        assert len(result["triggers"]) > 0

    def test_escalation_for_high_acne(self):
        from backend.app.services.detection.face_analyzer.dermatologist_escalation import check_escalation
        result = check_escalation({"acne": {"severity_score": 0.8}})
        assert result["needed"] is True

    def test_escalation_message_present_when_needed(self):
        from backend.app.services.detection.face_analyzer.dermatologist_escalation import check_escalation
        result = check_escalation({"acne": {"severity_score": 0.9}})
        assert result["message"] is not None
        assert "dermatologist" in result["message"].lower()

    def test_empty_indicators_no_escalation(self):
        from backend.app.services.detection.face_analyzer.dermatologist_escalation import check_escalation
        result = check_escalation({})
        assert result["needed"] is False


# ── face_symmetry_analyzer ────────────────────────────────────────────────────

class TestFaceSymmetryAnalyzer:
    def test_insufficient_landmarks(self):
        from backend.app.services.detection.face_analyzer.face_symmetry_analyzer import analyze_symmetry
        result = analyze_symmetry(None)
        assert result["symmetry_score"] is None
        assert "error" in result

    def test_too_few_landmarks(self):
        from backend.app.services.detection.face_analyzer.face_symmetry_analyzer import analyze_symmetry
        result = analyze_symmetry([(0.5, 0.5)] * 10)
        assert result["symmetry_score"] is None

    def test_symmetric_landmarks_high_score(self):
        from backend.app.services.detection.face_analyzer.face_symmetry_analyzer import analyze_symmetry
        # 468 landmarks all at center → perfectly symmetric
        lm = [(0.5, float(i) / 468) for i in range(468)]
        result = analyze_symmetry(lm, image_width=100, image_height=100)
        assert result["symmetry_score"] is not None
        assert 0.0 <= result["symmetry_score"] <= 1.0


# ── visual_indicator_merger ───────────────────────────────────────────────────

class TestVisualIndicatorMerger:
    def _merge(self, **overrides):
        from backend.app.services.detection.face_analyzer.visual_indicator_merger import merge_indicators
        defaults = dict(
            face={}, quality={"quality_score": 80}, skin_tone={}, regions={},
            acne={}, pigmentation={}, aging={}, redness={}, texture={},
            glow={}, symmetry={}, lips={}, beard={}, hairline={}, heatmaps={},
        )
        defaults.update(overrides)
        return merge_indicators(**defaults)

    def test_output_has_required_keys(self):
        result = self._merge()
        assert result["analysis_type"] == "AI-estimated visual indicators"
        assert result["medical_disclaimer"] == "Not a medical diagnosis."
        assert "indicators" in result
        assert "confidence" in result

    def test_confidence_derived_from_quality(self):
        result = self._merge(quality={"quality_score": 80})
        assert result["confidence"] == pytest.approx(0.8, abs=0.01)

    def test_all_indicator_keys_present(self):
        result = self._merge()
        ind = result["indicators"]
        for key in ("acne", "pigmentation", "aging", "redness", "texture", "glow"):
            assert key in ind

    def test_json_safe_no_numpy(self):
        import json
        result = self._merge(redness={"redness_score": np.float32(0.3)})
        # Should not raise
        json.dumps(result)


# ── skin_condition_summary ────────────────────────────────────────────────────

class TestSkinConditionSummary:
    def test_no_indicators_returns_no_significant(self):
        from backend.app.services.detection.face_analyzer.skin_condition_summary import generate_summary
        merged = {"indicators": {}}
        result = generate_summary(merged)
        assert "No significant" in result["summary"]

    def test_high_acne_mentioned_in_summary(self):
        from backend.app.services.detection.face_analyzer.skin_condition_summary import generate_summary
        merged = {"indicators": {"acne": {"severity_score": 0.9}}}
        result = generate_summary(merged)
        assert "acne" in result["summary"].lower()

    def test_levels_dict_present(self):
        from backend.app.services.detection.face_analyzer.skin_condition_summary import generate_summary
        result = generate_summary({"indicators": {}})
        assert "levels" in result
        assert "disclaimer" in result

    def test_disclaimer_present(self):
        from backend.app.services.detection.face_analyzer.skin_condition_summary import generate_summary
        result = generate_summary({"indicators": {}})
        assert "not a medical diagnosis" in result["disclaimer"].lower()


# ── ai_review_ready_report ────────────────────────────────────────────────────

class TestAiReviewReadyReport:
    def _merged(self):
        from backend.app.services.detection.face_analyzer.visual_indicator_merger import merge_indicators
        return merge_indicators(
            face={}, quality={"quality_score": 75}, skin_tone={}, regions={},
            acne={}, pigmentation={}, aging={}, redness={"redness_score": 0.2},
            texture={}, glow={}, symmetry={}, lips={}, beard={}, hairline={}, heatmaps={},
        )

    def test_report_has_contract_keys(self):
        from backend.app.services.detection.face_analyzer.ai_review_ready_report import build_report
        report = build_report(self._merged(), request_id="test123")
        for key in ("analysis_type", "medical_disclaimer", "confidence", "quality",
                    "face", "skin_tone", "regions", "indicators", "heatmaps",
                    "recommendations", "dermatologist_escalation"):
            assert key in report, f"Missing key: {key}"

    def test_medical_disclaimer_correct(self):
        from backend.app.services.detection.face_analyzer.ai_review_ready_report import build_report
        report = build_report(self._merged())
        assert report["medical_disclaimer"] == "Not a medical diagnosis."

    def test_escalation_structure(self):
        from backend.app.services.detection.face_analyzer.ai_review_ready_report import build_report
        report = build_report(self._merged())
        esc = report["dermatologist_escalation"]
        assert "needed" in esc

    def test_request_id_embedded(self):
        from backend.app.services.detection.face_analyzer.ai_review_ready_report import build_report
        report = build_report(self._merged(), request_id="abc123")
        assert report["request_id"] == "abc123"


# ── face_analysis_pipeline ────────────────────────────────────────────────────

class TestFaceAnalysisPipeline:
    def test_empty_image_rejected(self):
        from backend.app.services.detection.face_analyzer.face_analysis_pipeline import run_face_analysis_pipeline
        result = run_face_analysis_pipeline(None)
        assert result["status"] == "rejected"

    def test_valid_image_returns_complete(self):
        from backend.app.services.detection.face_analyzer.face_analysis_pipeline import run_face_analysis_pipeline
        img = _bgr(300, 300, color=(150, 120, 100))
        result = run_face_analysis_pipeline(img, request_id="test")
        assert result["status"] == "complete"

    def test_output_contract_keys(self):
        from backend.app.services.detection.face_analyzer.face_analysis_pipeline import run_face_analysis_pipeline
        img = _bgr(300, 300, color=(150, 120, 100))
        result = run_face_analysis_pipeline(img)
        for key in ("analysis_type", "medical_disclaimer", "confidence", "quality",
                    "face", "skin_tone", "regions", "indicators", "heatmaps",
                    "recommendations", "dermatologist_escalation"):
            assert key in result, f"Missing key: {key}"

    def test_analysis_type_correct(self):
        from backend.app.services.detection.face_analyzer.face_analysis_pipeline import run_face_analysis_pipeline
        img = _bgr(200, 200)
        result = run_face_analysis_pipeline(img)
        assert result["analysis_type"] == "AI-estimated visual indicators"

    def test_medical_disclaimer_present(self):
        from backend.app.services.detection.face_analyzer.face_analysis_pipeline import run_face_analysis_pipeline
        img = _bgr(200, 200)
        result = run_face_analysis_pipeline(img)
        assert result["medical_disclaimer"] == "Not a medical diagnosis."

    def test_indicators_has_required_sub_keys(self):
        from backend.app.services.detection.face_analyzer.face_analysis_pipeline import run_face_analysis_pipeline
        img = _bgr(200, 200)
        result = run_face_analysis_pipeline(img)
        ind = result["indicators"]
        for key in ("acne", "pigmentation", "aging", "redness", "texture", "glow"):
            assert key in ind

    def test_json_serializable(self):
        import json
        from backend.app.services.detection.face_analyzer.face_analysis_pipeline import run_face_analysis_pipeline
        img = _bgr(200, 200)
        result = run_face_analysis_pipeline(img)
        json.dumps(result)  # must not raise

    def test_escalation_structure(self):
        from backend.app.services.detection.face_analyzer.face_analysis_pipeline import run_face_analysis_pipeline
        img = _bgr(200, 200)
        result = run_face_analysis_pipeline(img)
        esc = result["dermatologist_escalation"]
        assert "needed" in esc

    def test_recommendations_list(self):
        from backend.app.services.detection.face_analyzer.face_analysis_pipeline import run_face_analysis_pipeline
        img = _bgr(200, 200)
        result = run_face_analysis_pipeline(img)
        assert isinstance(result["recommendations"], list)
        assert len(result["recommendations"]) > 0


# ── API route ─────────────────────────────────────────────────────────────────

@pytest.fixture
def client():
    from backend.app.main import app
    return TestClient(app)


class TestAnalysisRoute:
    def test_face_analysis_valid_image(self, client):
        img = _bgr(300, 300, color=(150, 120, 100))
        b64 = _b64(img)
        resp = client.post("/api/v1/analysis/face", json={"image_base64": b64})
        assert resp.status_code == 200
        data = resp.json()
        assert data["analysis_type"] == "AI-estimated visual indicators"
        assert data["medical_disclaimer"] == "Not a medical diagnosis."

    def test_face_analysis_missing_field(self, client):
        resp = client.post("/api/v1/analysis/face", json={})
        assert resp.status_code == 422

    def test_face_analysis_invalid_base64(self, client):
        resp = client.post("/api/v1/analysis/face", json={"image_base64": "!!!notbase64!!!"})
        assert resp.status_code == 422

    def test_face_analysis_has_escalation(self, client):
        img = _bgr(300, 300, color=(150, 120, 100))
        b64 = _b64(img)
        resp = client.post("/api/v1/analysis/face", json={"image_base64": b64})
        assert resp.status_code == 200
        data = resp.json()
        assert "dermatologist_escalation" in data
        assert "needed" in data["dermatologist_escalation"]
