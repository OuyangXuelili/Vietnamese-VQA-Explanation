import type { ModelId, ResearchCase, ResearchGroup } from "./contracts";

export const METRICS = [
  { key: "exact_match", label: "EM", name: "Khớp chính xác đáp án" },
  { key: "token_f1", label: "Token F1", name: "Trùng từ với đáp án" },
  { key: "rouge_l", label: "ROUGE-L", name: "Trùng chuỗi với lời giải thích" },
  { key: "bertscore", label: "BERTScore", name: "Gần nghĩa với lời giải thích" },
] as const;
export type MetricKey = (typeof METRICS)[number]["key"];

export const MODEL_NOTES: Record<ModelId, string> = {
  m0: "Mô hình gốc Qwen2.5-VL-3B, chưa tinh chỉnh.",
  m1: "Tinh chỉnh có giám sát trên toàn bộ tập huấn luyện ViVQA-X.",
  m2: "Từ M1, học tiếp có giám sát trên câu trả lời được chọn (chosen).",
  m3: "Từ M1, tối ưu theo cặp câu trả lời ưu tiên (DPO).",
  m4: "Như M3, thêm hàm mất mát NLL trên token đáp án để giữ đáp án.",
};

const number = (digits: number) =>
  new Intl.NumberFormat("vi-VN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });

export function formatMetric(value: number | undefined, digits = 3): string {
  return typeof value === "number" && Number.isFinite(value)
    ? number(digits).format(value)
    : "—";
}

/**
 * Ghi chú hiển thị cho từng nhóm. Nội dung giữ đúng ghi chú trong gói kết quả đã khóa
 * (configs/demo/comparison.yaml), chỉ viết lại bằng lời dễ đọc; nhóm lạ dùng ghi chú gốc.
 */
const GROUP_NOTES: Record<string, string> = {
  main_seed42:
    "M2 và M3 huấn luyện với seed 42, tốc độ học 1e-5. Bảng không gộp ba seed và không gộp "
    + "lần đối chứng với tốc độ học 5e-6. Số liệu đánh giá chạy ở FP16; trang Hỏi ảnh mới "
    + "chạy ở FP32 đã nghiệm thu.",
  answer_preservation:
    "M1, M3 và M4 được chạy lại trong cùng một lượt với cấu hình FP16 cũ (legacy_fp16). "
    + "M4 chỉ có một seed và mới đánh giá trên validation, chưa có kết quả test. Bảng và ví "
    + "dụ không trộn với nhóm nghiên cứu chính.",
};

export function groupNote(group: { id: string; note: string }): string {
  return GROUP_NOTES[group.id] ?? group.note;
}

/** Mô hình có điểm cao nhất của từng chỉ số trong một nhóm (có thể đồng hạng). */
export function bestModels(group: ResearchGroup): Record<MetricKey, ModelId[]> {
  const result = {} as Record<MetricKey, ModelId[]>;
  for (const { key } of METRICS) {
    const values = group.models
      .map((m) => ({ id: m.id, value: m.metrics[key] }))
      .filter((m): m is { id: ModelId; value: number } =>
        typeof m.value === "number" && Number.isFinite(m.value));
    const top = Math.max(...values.map((m) => m.value));
    // So ở độ chính xác đang hiển thị để không tô hai số trông như nhau theo hai cách.
    result[key] = values
      .filter((m) => formatMetric(m.value) === formatMetric(top))
      .map((m) => m.id);
  }
  return result;
}

/** Câu tóm tắt lấy trực tiếp từ bảng chỉ số, không thêm nhận định ngoài dữ liệu. */
export function leaderSummary(group: ResearchGroup): string {
  const best = bestModels(group);
  const byModel = new Map<ModelId, string[]>();
  for (const { key, label } of METRICS) {
    if (best[key].length !== 1) continue;
    const id = best[key][0];
    byModel.set(id, [...(byModel.get(id) ?? []), label]);
  }
  if (!byModel.size) return "Các mô hình đồng hạng ở mọi chỉ số.";
  const label = (id: ModelId) => group.models.find((m) => m.id === id)?.label ?? id;
  return group.models
    .filter((m) => byModel.has(m.id))
    .map((m) => [m.id, byModel.get(m.id)!] as const)
    .map(([id, metrics]) => `${label(id)} cao nhất ở ${joinVi(metrics)}`)
    .join("; ") + ".";
}

function joinVi(items: string[]): string {
  return items.length < 2
    ? items.join("")
    : `${items.slice(0, -1).join(", ")} và ${items.at(-1)}`;
}

export function matches(item: ResearchCase, model: ModelId): boolean | undefined {
  const value = item.outputs[model]?.scores?.exact_match;
  return typeof value === "number" ? value === 1 : undefined;
}

export type CaseFilter = {
  id: string;
  label: string;
  test: (item: ResearchCase) => boolean;
};

/** Bộ lọc theo kết quả khớp đáp án (EM) của các mô hình trong cùng nhóm. */
export function caseFilters(group: ResearchGroup): CaseFilter[] {
  const ids = group.models.map((m) => m.id);
  const name = (id: ModelId) => id.toUpperCase();
  const all = (item: ResearchCase) => ids.map((id) => matches(item, id));
  const filters: CaseFilter[] = [
    { id: "all", label: "Tất cả ví dụ", test: () => true },
    {
      id: "differ",
      label: "Có mô hình khớp, có mô hình không",
      test: (item) => new Set(all(item)).size > 1,
    },
    {
      id: "none",
      label: "Không mô hình nào khớp",
      test: (item) => all(item).every((v) => v === false),
    },
    {
      id: "every",
      label: "Mọi mô hình đều khớp",
      test: (item) => all(item).every((v) => v === true),
    },
  ];
  const base: ModelId = ids.includes("m1") ? "m1" : ids[0];
  for (const id of ids.filter((k) => k !== base)) {
    filters.push(
      {
        id: `${base}-not-${id}`,
        label: `${name(base)} khớp, ${name(id)} không khớp`,
        test: (item) => matches(item, base) === true && matches(item, id) === false,
      },
      {
        id: `${id}-not-${base}`,
        label: `${name(id)} khớp, ${name(base)} không khớp`,
        test: (item) => matches(item, id) === true && matches(item, base) === false,
      },
    );
  }
  return filters;
}

export type View = "results" | "examples" | "ask" | "method";
export type Route = { view: View; group?: string; question?: string };

const SLUGS: Record<View, string> = {
  results: "ket-qua",
  examples: "vi-du",
  ask: "hoi-anh",
  method: "phuong-phap",
};

export function routeHash(route: Route): string {
  const parts = [SLUGS[route.view]];
  if (route.view === "results" && route.group) parts.push(route.group);
  if (route.view === "examples" && route.group) {
    parts.push(route.group);
    if (route.question) parts.push(route.question);
  }
  return `#${parts.map(encodeURIComponent).join("/")}`;
}

export function parseRoute(hash: string): Route | null {
  const [slug, group, question] = hash
    .replace(/^#\/?/, "")
    .split("/")
    .map((part) => {
      try {
        return decodeURIComponent(part);
      } catch {
        return "";
      }
    });
  const view = (Object.keys(SLUGS) as View[]).find((key) => SLUGS[key] === slug);
  if (!view) return null;
  return { view, group: group || undefined, question: question || undefined };
}
