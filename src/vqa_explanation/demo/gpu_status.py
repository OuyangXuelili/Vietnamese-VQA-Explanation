"""Normalize GPU availability into a small, explicit runtime status contract."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

GPU_STATUSES = {
    "live",
    "checking",
    "results_only",
    "configuration_missing",
    "queued",
    "quota_exhausted",
    "unavailable",
    "error",
}
QUOTA_STATUSES = {"available", "exhausted", "unknown"}


def checked_at() -> str:
    return datetime.now(timezone.utc).isoformat()


def quota_info(value: Any = None) -> dict[str, Any]:
    """Keep only provider quota fields that are safe to show in the UI."""
    if not isinstance(value, dict):
        return {"status": "unknown", "remaining_seconds": None, "reset_at": None}
    status = value.get("status")
    if status not in QUOTA_STATUSES:
        status = "unknown"
    remaining = value.get("remaining_seconds")
    if not isinstance(remaining, (int, float)) or remaining < 0:
        remaining = None
    reset = value.get("reset_at")
    if not isinstance(reset, str) or not reset.strip():
        reset = None
    return {"status": status, "remaining_seconds": remaining, "reset_at": reset}


def status_payload(
    status: str,
    reason: str,
    message: str,
    *,
    quota: Any = None,
    checked: str | None = None,
) -> dict[str, Any]:
    if status not in GPU_STATUSES:
        status = "error"
    return {
        "status": status,
        "reason": reason,
        "message": message,
        "checked_at": checked if isinstance(checked, str) and checked else checked_at(),
        "quota": quota_info(quota),
    }


def provider_status(value: Any, *, expected_models: set[str]) -> dict[str, Any]:
    """Validate a remote health response without turning false readiness into quota."""
    if not isinstance(value, dict):
        return status_payload("unavailable", "invalid_health_response",
                              "Dịch vụ GPU trả về trạng thái không hợp lệ.")
    raw_status = value.get("status")
    raw_quota = quota_info(value.get("quota"))
    reason = value.get("reason") if isinstance(value.get("reason"), str) else ""
    message = value.get("message") if isinstance(value.get("message"), str) else ""
    models = value.get("models")
    if value.get("ready") is True and (
        not isinstance(models, list) or set(models) != expected_models
    ):
        return status_payload("error", "registry_mismatch",
                              "Phiên GPU không khớp danh sách mô hình của dự án.",
                              checked=value.get("checked_at"))
    if raw_quota["status"] == "exhausted":
        return status_payload("quota_exhausted", reason or "quota_exhausted",
                              message or "Đã hết hạn mức GPU của dịch vụ.",
                              quota=raw_quota, checked=value.get("checked_at"))
    if value.get("ready") is True:
        return status_payload("live", reason or "service_ready",
                              message or "GPU sẵn sàng để hỏi ảnh mới.",
                              quota=raw_quota, checked=value.get("checked_at"))
    if raw_status in GPU_STATUSES and raw_status != "live":
        return status_payload(raw_status, reason or raw_status,
                              message or "GPU hiện chưa nhận câu hỏi mới.",
                              quota=raw_quota, checked=value.get("checked_at"))
    if value.get("mode") == "results_only":
        return status_payload("results_only", reason or "provider_results_only",
                              message or "Chỉ xem được kết quả đã lưu.",
                              quota=raw_quota, checked=value.get("checked_at"))
    if reason in {"quota_exhausted", "quota", "rate_limited"}:
        return status_payload("quota_exhausted", reason,
                              message or "Đã hết hạn mức GPU của dịch vụ.",
                              quota={**raw_quota, "status": "exhausted"},
                              checked=value.get("checked_at"))
    return status_payload("unavailable", reason or "provider_not_ready",
                          message or "Dịch vụ GPU chưa sẵn sàng.",
                          quota=raw_quota, checked=value.get("checked_at"))


def exception_status(error: BaseException) -> dict[str, Any]:
    """Classify explicit provider errors while leaving unknown failures conservative."""
    text = str(error).lower()
    code = getattr(error, "status_code", None) or getattr(error, "code", None)
    if code in {402, 429} or any(token in text for token in (
        "quota", "rate limit", "rate_limit", "exhausted", "limit exceeded",
        "compute credits",
    )):
        return status_payload("quota_exhausted", "provider_quota_exhausted",
                              "Đã hết hạn mức GPU của dịch vụ.",
                              quota={"status": "exhausted"})
    if any(token in text for token in ("queue", "queued", "pending")):
        return status_payload("queued", "provider_queue", "GPU đang chờ lượt xử lý.")
    if any(token in text for token in ("unauthorized", "forbidden", "token", "secret")):
        return status_payload("configuration_missing", "provider_auth",
                              "Thiếu quyền hoặc cấu hình để nối GPU.")
    return status_payload("unavailable", "provider_error", "Dịch vụ GPU chưa phản hồi.")

