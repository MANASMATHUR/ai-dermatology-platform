from __future__ import annotations

from backend.app.ai.recommendations import SkincareRecommender


def test_skincare_recommender_generates_safe_schema():
    out = SkincareRecommender().recommend(
        {
            "acne": {"status": "success", "details": {"lesion_like_count": 2}},
            "pigmentation": {"status": "heuristic_lab_analysis", "score": 14},
            "aging": {"status": "opencv_texture_analysis", "score": 35},
            "skin_tone": {"status": "calibrated_color_estimate", "details": {"fitzpatrick_estimate": "IV-V"}},
            "climate": "Indian hot humid climate",
        }
    )

    assert out["recommendation_status"] == "generated"
    assert out["recommendations"]
    assert out["routine"]["morning"]
    assert out["routine"]["night"]
    assert out["ingredient_guidance"]["helpful"]
    assert out["disclaimer"] == "AI-estimated skincare guidance only. Not a medical diagnosis."
    body = str(out).lower()
    assert "prescription" not in body
    assert "fairness" in body
    assert "whitening claims" in body
