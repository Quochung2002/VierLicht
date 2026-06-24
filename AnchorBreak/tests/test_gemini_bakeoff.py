"""Tests for Gemini probe error classification and bake-off ranking."""

from anchorbreak.bakeoff_ranking import BakeoffRunMetrics, rank_models
from anchorbreak.gemini_probe import GeminiProbeResult, _classify_gemini_error, probe_is_runnable


def test_classify_quota_zero():
    exc = Exception(
        "429 RESOURCE_EXHAUSTED free_tier_input_token_count, limit: 0, model: gemini-3.1-pro"
    )
    status, exists, quota = _classify_gemini_error(exc)
    assert status == "quota_zero"
    assert exists is True
    assert quota is False


def test_classify_model_not_found():
    exc = Exception("404 NOT_FOUND model gemini-unknown")
    status, exists, quota = _classify_gemini_error(exc)
    assert status == "model_not_found"
    assert exists is False


def test_probe_is_runnable_only_when_available_and_valid():
    ok = GeminiProbeResult(
        model_id="gemini-3-flash-preview",
        model_exists=True,
        free_quota_available=True,
        request_succeeded=True,
        latency_seconds=1.0,
        schema_valid=True,
        status="available",
    )
    bad = GeminiProbeResult(
        model_id="gemini-3.1-pro-preview",
        model_exists=True,
        free_quota_available=False,
        request_succeeded=False,
        latency_seconds=1.0,
        schema_valid=False,
        status="quota_zero",
    )
    assert probe_is_runnable(ok)
    assert not probe_is_runnable(bad)


def test_rank_prefers_validity_over_final_score():
    better = BakeoffRunMetrics(
        model_id="gemini-a",
        structured_output_validity=1.0,
        patch_application_success=0.9,
        compile_success=0.9,
        protected_path_compliance=1.0,
        hypothesis_family_diversity=4,
        counter_hypothesis_family_switching=1.0,
        latency_seconds=30.0,
        final_mock_score=0.5,
        probe_latency_seconds=1.0,
    )
    worse = BakeoffRunMetrics(
        model_id="gemini-b",
        structured_output_validity=0.5,
        patch_application_success=1.0,
        compile_success=1.0,
        protected_path_compliance=1.0,
        hypothesis_family_diversity=5,
        counter_hypothesis_family_switching=1.0,
        latency_seconds=10.0,
        final_mock_score=0.95,
        probe_latency_seconds=1.0,
    )
    ranked = rank_models([worse, better])
    assert ranked[0].model_id == "gemini-a"
