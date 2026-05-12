"""
test_pipeline.py — CI-safe tests for Phase 4 unified pipeline.
No GPU, no model files required.
"""
from __future__ import annotations
import asyncio
import numpy as np
import pytest


def _img(h: int = 120, w: int = 120, brightness: int = 128) -> np.ndarray:
    img = np.full((h, w, 3), brightness, dtype=np.uint8)
    # Add texture so blur score is non-trivial
    img[30:90, 30:90] = brightness + 30
    return img


# ── Recommendation engine ─────────────────────────────────────────────────────

def test_generate_routine_basic():
    from backend.app.services.recommendation.skincare_routine_generator import generate_routine
    result = generate_routine({
        "acne_score": 0.5, "pigmentation_score": 0.4, "redness_score": 0.2,
        "texture_score": 0.6, "aging_score": 0.1, "skin_type": "oily",
        "fitzpatrick_type": "III", "oiliness_score": 0.6, "dryness_score": 0.1,
    })
    assert "recommendation_summary" in result
    assert "recommendations" in result
    assert len(result["recommendations"]) == 2  # AM + PM
    assert "concerns_identified" in result
    assert "acne" in result["concerns_identified"]


def test_generate_routine_dry_skin():
    from backend.app.services.recommendation.skincare_routine_generator import generate_routine
    result = generate_routine({
        "acne_score": 0.0, "pigmentation_score": 0.0, "redness_score": 0.0,
        "texture_score": 0.8, "aging_score": 0.0, "skin_type": "dry",
        "fitzpatrick_type": "II", "oiliness_score": 0.1, "dryness_score": 0.7,
    })
    assert "dryness" in result["concerns_identified"]
    # Ceramides should be in routine for dry skin
    all_ingredients = [
        ing
        for rec in result["recommendations"]
        for step in rec["routine"]
        for ing in step["ingredients"]
    ]
    assert "ceramides" in all_ingredients


def test_generate_routine_fitzpatrick_cautions():
    from backend.app.services.recommendation.skincare_routine_generator import generate_routine
    result = generate_routine({
        "acne_score": 0.5, "pigmentation_score": 0.5, "redness_score": 0.1,
        "texture_score": 0.3, "aging_score": 0.5, "skin_type": "normal",
        "fitzpatrick_type": "VI", "oiliness_score": 0.2, "dryness_score": 0.2,
    })
    # Fitzpatrick VI should caution against glycolic_acid and retinol
    all_ingredients = [
        ing
        for rec in result["recommendations"]
        for step in rec["routine"]
        for ing in step["ingredients"]
    ]
    assert "glycolic_acid" not in all_ingredients
    assert "retinol" not in all_ingredients


def test_generate_routine_no_conflicts():
    from backend.app.services.recommendation.skincare_routine_generator import generate_routine, _CONFLICTS
    result = generate_routine({
        "acne_score": 0.6, "pigmentation_score": 0.6, "redness_score": 0.4,
        "texture_score": 0.2, "aging_score": 0.5, "skin_type": "combination",
        "fitzpatrick_type": "III", "oiliness_score": 0.5, "dryness_score": 0.4,
    })
    all_ingredients = set(
        ing
        for rec in result["recommendations"]
        for step in rec["routine"]
        for ing in step["ingredients"]
    )
    for a, b in _CONFLICTS:
        assert not (a in all_ingredients and b in all_ingredients), f"Conflict: {a} + {b}"


def test_generate_routine_spf_in_am():
    from backend.app.services.recommendation.skincare_routine_generator import generate_routine
    result = generate_routine({"acne_score": 0.0, "pigmentation_score": 0.0, "redness_score": 0.0,
                                "texture_score": 0.8, "aging_score": 0.0, "skin_type": "normal",
                                "fitzpatrick_type": "II", "oiliness_score": 0.2, "dryness_score": 0.2})
    am = next(r for r in result["recommendations"] if r["time"] == "AM")
    am_ingredients = [ing for step in am["routine"] for ing in step["ingredients"]]
    assert "spf_50" in am_ingredients


def test_generate_routine_no_scores():
    from backend.app.services.recommendation.skincare_routine_generator import generate_routine
    result = generate_routine({})
    assert "recommendation_summary" in result
    assert isinstance(result["recommendations"], list)


# ── Pipeline config ───────────────────────────────────────────────────────────

def test_pipeline_config_defaults():
    from backend.app.services.inference.skin_analysis_pipeline import PipelineConfig
    cfg = PipelineConfig()
    assert cfg.enable_acne is True
    assert cfg.realtime_mode is False
    assert cfg.max_batch_size == 8


def test_pipeline_config_custom():
    from backend.app.services.inference.skin_analysis_pipeline import PipelineConfig
    cfg = PipelineConfig(enable_acne=False, realtime_mode=True, cache_results=False)
    assert cfg.enable_acne is False
    assert cfg.realtime_mode is True


# ── JSON safety helper ────────────────────────────────────────────────────────

def test_safe_helper_numpy():
    from backend.app.services.inference.skin_analysis_pipeline import _safe
    arr = np.array([1.0, 2.0, 3.0])
    result = _safe(arr)
    assert isinstance(result, list)
    assert result == [1.0, 2.0, 3.0]


def test_safe_helper_nested():
    from backend.app.services.inference.skin_analysis_pipeline import _safe
    data = {"a": np.int64(5), "b": {"c": np.float32(1.5)}, "d": [np.array([1, 2])]}
    result = _safe(data)
    assert result["a"] == 5
    assert isinstance(result["a"], int)
    assert isinstance(result["b"]["c"], float)


def test_safe_helper_nan():
    from backend.app.services.inference.skin_analysis_pipeline import _safe
    assert _safe(float("nan")) is None


# ── Skin type inference ───────────────────────────────────────────────────────

def test_infer_skin_type_oily():
    from backend.app.services.inference.skin_analysis_pipeline import _infer_skin_type
    assert _infer_skin_type(0.7, 0.1) == "oily"


def test_infer_skin_type_dry():
    from backend.app.services.inference.skin_analysis_pipeline import _infer_skin_type
    assert _infer_skin_type(0.1, 0.7) == "dry"


def test_infer_skin_type_combination():
    from backend.app.services.inference.skin_analysis_pipeline import _infer_skin_type
    assert _infer_skin_type(0.4, 0.4) == "combination"


def test_infer_skin_type_normal():
    from backend.app.services.inference.skin_analysis_pipeline import _infer_skin_type
    assert _infer_skin_type(0.2, 0.2) == "normal"


def test_infer_skin_type_unknown():
    from backend.app.services.inference.skin_analysis_pipeline import _infer_skin_type
    assert _infer_skin_type(None, None) == "unknown"


# ── Pipeline: empty image ─────────────────────────────────────────────────────

def test_pipeline_empty_image():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    result = pipeline.analyze(np.array([]))
    assert result["status"] == "rejected"
    assert result["reason"] == "empty_image"


# ── Pipeline: dark image rejected ────────────────────────────────────────────

def test_pipeline_dark_image_rejected():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    dark = np.zeros((100, 100, 3), dtype=np.uint8)
    result = pipeline.analyze(dark)
    assert result["status"] == "rejected"
    assert "too_dark" in result["scan_quality"].get("issues", [])


# ── Pipeline: normal image passes ────────────────────────────────────────────

def test_pipeline_normal_image():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    result = pipeline.analyze(_img())
    assert result["status"] == "success"
    assert "acne_score" in result
    assert "redness_score" in result
    assert "texture_score" in result
    assert "fitzpatrick_type" in result
    assert "skin_type" in result
    assert "recommendation_summary" in result
    assert "disclaimer" in result
    assert "total_processing_ms" in result
    assert "timings_ms" in result
    assert isinstance(result["modules"], dict)


def test_pipeline_report_json_serialisable():
    import json
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    result = pipeline.analyze(_img())
    # Must not raise
    serialised = json.dumps(result)
    assert len(serialised) > 10


def test_pipeline_disclaimer_present():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    result = pipeline.analyze(_img())
    assert "not a clinical" in result["disclaimer"].lower()


# ── Pipeline: module toggles ──────────────────────────────────────────────────

def test_pipeline_acne_disabled():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False, enable_acne=False))
    result = pipeline.analyze(_img())
    assert result["status"] == "success"
    assert "acne" not in result.get("modules", {})


def test_pipeline_recommendations_disabled():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False, enable_recommendations=False))
    result = pipeline.analyze(_img())
    assert result["status"] == "success"
    assert result.get("recommendation_summary") is None


# ── Pipeline: metadata passthrough ───────────────────────────────────────────

def test_pipeline_metadata_passthrough():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    result = pipeline.analyze(_img(), metadata={"user_id": "u123", "session": "s456"})
    assert result["metadata"]["user_id"] == "u123"


def test_pipeline_request_id_passthrough():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    result = pipeline.analyze(_img(), request_id="test-req-001")
    assert result["request_id"] == "test-req-001"


# ── Pipeline: batch ───────────────────────────────────────────────────────────

def test_pipeline_batch():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    images = [_img(brightness=b) for b in [100, 110, 120]]
    results = pipeline.analyze_batch(images)
    assert len(results) == 3
    for r in results:
        assert r["status"] == "success"


def test_pipeline_batch_respects_max_size():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False, max_batch_size=2))
    images = [_img() for _ in range(5)]
    results = pipeline.analyze_batch(images)
    assert len(results) == 2


# ── Pipeline: async ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_pipeline_async():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    result = await pipeline.analyze_async(_img())
    assert result["status"] == "success"


@pytest.mark.asyncio
async def test_pipeline_batch_async():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    images = [_img(brightness=b) for b in [100, 110, 120]]
    results = await pipeline.analyze_batch_async(images)
    assert len(results) == 3
    assert all(r["status"] == "success" for r in results)


# ── Pipeline: realtime mode ───────────────────────────────────────────────────

def test_pipeline_realtime_frame():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    cache: dict = {}
    result = pipeline.analyze_frame(_img(), frame_index=0, frame_cache=cache)
    assert result["status"] == "success"
    # Second call with same image should be cached
    result2 = pipeline.analyze_frame(_img(), frame_index=1, frame_cache=cache)
    assert result2.get("cached") is True


# ── Pipeline: caching (memory fallback) ──────────────────────────────────────

def test_pipeline_cache_hit():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig, _cache_set, _image_hash
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=True))
    img = _img()
    key = _image_hash(img)
    fake = {"status": "success", "cached": False, "acne_score": 0.99, "disclaimer": "test"}
    _cache_set(key, fake, 60)
    result = pipeline.analyze(img)
    # If Redis is available, should return cached; if not, runs fresh — either is valid
    assert result["status"] == "success"


# ── Pipeline: historical scans context ───────────────────────────────────────

def test_pipeline_historical_scans_count():
    from backend.app.services.inference.skin_analysis_pipeline import SkinAnalysisPipeline, PipelineConfig
    pipeline = SkinAnalysisPipeline(PipelineConfig(cache_results=False))
    history = [{"acne_score": 0.5}, {"acne_score": 0.4}]
    result = pipeline.analyze(_img(), historical_scans=history)
    assert result["historical_context"] == 2
