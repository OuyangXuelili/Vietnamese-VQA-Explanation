import type { GpuStatus, Health } from "./contracts";

export type GpuStatusView = {
  label: string;
  detail: string;
  tone: "live" | "pending" | "muted" | "warning" | "error";
  canInfer: boolean;
  quotaLabel: string;
  checkedAt: string | null;
};

function statusOf(health: Health | null): GpuStatus {
  if (!health) return "unavailable";
  if (health.status) return health.status;
  return health.ready ? "live" : "results_only";
}

function formatRemaining(seconds: number | null | undefined): string | null {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return null;
  const rounded = Math.ceil(seconds / 60);
  if (rounded < 60) return `Còn khoảng ${rounded} phút`;
  const hours = Math.floor(rounded / 60);
  const minutes = rounded % 60;
  return minutes ? `Còn khoảng ${hours} giờ ${minutes} phút` : `Còn khoảng ${hours} giờ`;
}

function formatCheckedAt(value: string | undefined): string | null {
  if (!value) return null;
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return null;
  return new Intl.DateTimeFormat("vi-VN", {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  }).format(date);
}

/** ownBusy: trang này đang chờ GPU trả lời câu hỏi của chính người dùng. */
export function gpuStatusView(health: Health | null, ownBusy = false): GpuStatusView {
  const status = statusOf(health);
  const quota = health?.quota;
  let view: Omit<GpuStatusView, "quotaLabel" | "checkedAt">;
  switch (status) {
    case "live":
      view = ownBusy
        ? { label: "GPU đang trả lời", detail: "GPU đang trả lời câu hỏi bạn vừa gửi.", tone: "pending", canInfer: true }
        : health?.busy
        ? { label: "GPU đang bận", detail: "GPU đang trả lời một câu hỏi; câu mới cần đợi lượt này xong.", tone: "pending", canInfer: true }
        : { label: "GPU sẵn sàng", detail: health?.message || "Có thể hỏi ảnh mới.", tone: "live", canInfer: true };
      break;
    case "checking":
      view = { label: "Đang kiểm tra GPU", detail: health?.message || "Đang kiểm tra phiên xử lý.", tone: "pending", canInfer: false };
      break;
    case "queued":
      view = { label: "GPU đang chờ lượt", detail: health?.message || "Phiên đang chờ tài nguyên xử lý.", tone: "pending", canInfer: false };
      break;
    case "quota_exhausted":
      view = { label: "Hết hạn mức GPU", detail: health?.message || "Dịch vụ đã báo hết hạn mức GPU.", tone: "warning", canInfer: false };
      break;
    case "configuration_missing":
      view = { label: "Chưa kết nối GPU", detail: health?.message || "Chưa kết nối phiên GPU hoặc còn thiếu quyền truy cập.", tone: "warning", canInfer: false };
      break;
    case "error":
      view = { label: "Lỗi kiểm tra GPU", detail: health?.message || "Không xác định được trạng thái GPU.", tone: "error", canInfer: false };
      break;
    case "unavailable":
      view = { label: "GPU chưa sẵn sàng", detail: health?.message || "Dịch vụ GPU chưa phản hồi.", tone: "muted", canInfer: false };
      break;
    case "results_only":
    default:
      view = { label: "Chỉ xem kết quả", detail: health?.message || "Có thể xem kết quả đã lưu.", tone: "muted", canInfer: false };
      break;
  }
  const quotaLabel = quota?.status === "exhausted"
    ? "Hạn mức: đã hết"
    : quota?.status === "available"
      ? (formatRemaining(quota.remaining_seconds) || "Hạn mức: đang có")
      : "";
  return { ...view, quotaLabel, checkedAt: formatCheckedAt(health?.checked_at) };
}
