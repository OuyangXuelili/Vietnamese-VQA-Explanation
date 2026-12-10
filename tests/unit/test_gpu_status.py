from vqa_explanation.demo.gpu_status import exception_status, provider_status, status_payload


def test_provider_status_never_calls_unknown_false_ready_quota():
    result = provider_status(
        {"schema": "vqa_demo_health_v1", "ready": False, "mode": "results_only"},
        expected_models={"m0", "m1"},
    )
    assert result["status"] == "results_only"
    assert result["quota"]["status"] == "unknown"


def test_provider_status_accepts_explicit_quota_exhaustion():
    result = provider_status(
        {
            "ready": False,
            "status": "unavailable",
            "reason": "quota_exhausted",
            "quota": {"status": "exhausted", "reset_at": "2026-12-06T00:00:00Z"},
        },
        expected_models={"m0"},
    )
    assert result["status"] == "quota_exhausted"
    assert result["quota"]["reset_at"].endswith("Z")


def test_provider_status_rejects_live_registry_mismatch():
    result = provider_status(
        {"ready": True, "models": ["m0"]},
        expected_models={"m0", "m1"},
    )
    assert result["status"] == "error"
    assert result["reason"] == "registry_mismatch"


def test_exception_status_only_claims_quota_from_explicit_provider_text():
    assert exception_status(RuntimeError("GPU quota exhausted"))["status"] == "quota_exhausted"


def test_unconfigured_backend_has_unknown_quota():
    result = status_payload("configuration_missing", "backend_not_configured", "Chưa nối GPU.")
    assert result["quota"] == {"status": "unknown", "remaining_seconds": None, "reset_at": None}
