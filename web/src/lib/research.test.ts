import { describe, expect, it } from "vitest";
import type { ResearchCase, ResearchGroup } from "./contracts";
import { bestModels, caseFilters, formatMetric, leaderSummary, parseRoute, routeHash } from "./research";

const output = (answer: string, em: number) => ({
  answer, explanation: "", raw_output: "", format_valid: true, latency_seconds: 1,
  scores: { exact_match: em, token_f1: em, rouge_l: 0.5, bertscore: 0.8 },
});
const item = (id: string, m1: number, m3: number): ResearchCase => ({
  question_id: id, image_id: id, question: id, image: "", reference_answer: "a",
  reference_explanations: [], original_image_sha256: "", image_is_preview: true,
  outputs: { m1: output("a", m1), m3: output("b", m3) },
});
const model = (id: "m1" | "m3", metrics: Record<string, number>) => ({
  id, label: id.toUpperCase(), method: "", metrics, identity: {}, protocol: {},
});
const group: ResearchGroup = {
  id: "g", title: "Nhóm", note: "", n: 3, n_images: 3,
  models: [
    model("m1", { exact_match: 0.7104, token_f1: 0.7, rouge_l: 0.4, bertscore: 0.8 }),
    model("m3", { exact_match: 0.7096, token_f1: 0.8, rouge_l: 0.4, bertscore: 0.7 }),
  ],
  cases: [item("1", 1, 0), item("2", 0, 1), item("3", 1, 1)],
};

describe("Bảng kết quả", () => {
  it("coi hai số làm tròn bằng nhau là đồng hạng", () => {
    expect(formatMetric(0.7104)).toBe("0,710");
    expect(bestModels(group).exact_match).toEqual(["m1", "m3"]);
    expect(bestModels(group).token_f1).toEqual(["m3"]);
  });
  it("tóm tắt chỉ nêu chỉ số có một mô hình dẫn đầu", () => {
    expect(leaderSummary(group)).toBe("M1 cao nhất ở BERTScore; M3 cao nhất ở Token F1.");
  });
});

describe("Lọc ví dụ", () => {
  const count = (id: string) =>
    group.cases.filter(caseFilters(group).find((f) => f.id === id)!.test).length;
  it("đếm theo kết quả khớp đáp án của từng mô hình", () => {
    expect(count("all")).toBe(3);
    expect(count("differ")).toBe(2);
    expect(count("every")).toBe(1);
    expect(count("none")).toBe(0);
    expect(count("m1-not-m3")).toBe(1);
    expect(count("m3-not-m1")).toBe(1);
  });
});

describe("Liên kết trang", () => {
  it("giữ nhóm và câu hỏi trong địa chỉ", () => {
    const hash = routeHash({ view: "examples", group: "main_seed42", question: "q 1" });
    expect(hash).toBe("#vi-du/main_seed42/q%201");
    expect(parseRoute(hash)).toEqual({ view: "examples", group: "main_seed42", question: "q 1" });
  });
  it("bỏ qua địa chỉ không phải trang của ứng dụng", () => {
    expect(parseRoute("#khac")).toBeNull();
    expect(parseRoute("")).toBeNull();
    expect(routeHash({ view: "ask", group: "g" })).toBe("#hoi-anh");
  });
});
