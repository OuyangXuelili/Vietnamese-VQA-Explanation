import { describe, expect, it } from "vitest";
import { gpuStatusView } from "./gpu-status";

const base = {
  schema: "vqa_workspace_v1",
  ready: false,
  mode: "results_only" as const,
  research_available: true,
  model_revision: null,
  models: [],
};

describe("GPU status view", () => {
  it("states that the quota is exhausted only when the provider says so", () => {
    const view = gpuStatusView({
      ...base,
      status: "quota_exhausted",
      message: "Đã hết hạn mức GPU của dịch vụ.",
      quota: { status: "exhausted" },
    });
    expect(view.label).toBe("Hết hạn mức GPU");
    expect(view.quotaLabel).toBe("Hạn mức: đã hết");
    expect(view.canInfer).toBe(false);
  });

  it("keeps an unconfigured service distinct from quota exhaustion", () => {
    const view = gpuStatusView({
      ...base,
      status: "configuration_missing",
      message: "Chưa nối phiên GPU.",
      quota: { status: "unknown" },
    });
    expect(view.label).toBe("Chưa kết nối GPU");
    expect(view.quotaLabel).toBe("");
  });

  it("shows the user's own running request as busy, not ready", () => {
    const view = gpuStatusView({ ...base, status: "live", ready: true }, true);
    expect(view.label).toBe("GPU đang trả lời");
    expect(view.tone).toBe("pending");
    expect(gpuStatusView({ ...base, status: "live", ready: true }).label).toBe("GPU sẵn sàng");
  });

  it("shows the last check time when the API provides one", () => {
    const view = gpuStatusView({
      ...base,
      status: "queued",
      checked_at: "2026-12-05T10:20:30Z",
      quota: { status: "available", remaining_seconds: 90 },
    });
    expect(view.label).toBe("GPU đang chờ lượt");
    expect(view.quotaLabel).toBe("Còn khoảng 2 phút");
    expect(view.checkedAt).toBeTruthy();
  });
  it("báo GPU đang bận khi máy chủ đang chạy một lượt", () => {
    const live = { ...base, ready: true, mode: "live" as const, status: "live" as const };
    expect(gpuStatusView(live).label).toBe("GPU sẵn sàng");
    const busy = gpuStatusView({ ...live, busy: true });
    expect(busy.label).toBe("GPU đang bận");
    expect(busy.canInfer).toBe(true);
  });
});
