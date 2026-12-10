import { describe, expect, it } from "vitest";
import {
  canExport,
  canCompare,
  exportHtml,
  exportJson,
  badScript,
  validPrediction,
  sameInferenceRuntime,
} from "./session";
import type { ImageInput, Prediction, Session, Turn } from "./contracts";

const image: ImageInput = {
  src: "data:image/png;base64,YQ==",
  name: "ảnh.png",
  sha256: "a".repeat(64),
  preview: false,
};
const turn: Turn = {
  id: "turn",
  question: "Cái gì?",
  image,
  models: ["m1"],
  source: "live",
  status: "done",
  results: [
    {
      model: "m1",
      label: "M1",
      status: "ok",
      answer: "ghế",
      explanation: "Người ngồi trên ghế.",
      raw_output: "Đáp án: ghế",
      format_valid: true,
      latency_seconds: 1,
    },
  ],
};
const session: Session = {
  id: "session",
  title: "Câu hỏi",
  turns: [turn],
  image,
  draft: "",
};
const prediction: Prediction = {
  schema: "vqa_workspace_prediction_v1",
  request_id: "request",
  question: turn.question,
  image_sha256: image.sha256,
  models: ["m1"],
  results: turn.results,
  runtime: {},
};

describe("Liên kết kết quả với đúng đầu vào", () => {
  it("chỉ chấp nhận kết quả khớp ảnh, câu hỏi và thứ tự mô hình", () => {
    expect(validPrediction(prediction, turn.question, image, ["m1"])).toBe(
      true,
    );
    for (const change of [
      { image_sha256: "b".repeat(64) },
      { question: "Khác" },
      { models: ["m3"] },
      { results: [] },
      { results: [{ ...turn.results[0], model: "m4" }] },
      { results: [{ ...turn.results[0], raw_output: null }] },
    ]) {
      expect(
        validPrediction({ ...prediction, ...change }, turn.question, image, [
          "m1",
        ]),
      ).toBe(false);
    }
  });
  it("giữ được lỗi riêng của một mô hình", () => {
    expect(
      validPrediction(
        {
          ...prediction,
          results: [{ model: "m1", label: "M1", status: "error", error: "GPU bận" }],
        },
        turn.question,
        image,
        ["m1"],
      ),
    ).toBe(true);
  });
  it("khóa đối chiếu khi đã thay ảnh hoặc đang nhập câu mới", () => {
    expect(canCompare(session, turn)).toBe(true);
    expect(canCompare({ ...session, draft: "Câu mới" }, turn)).toBe(false);
    expect(
      canCompare({ ...session, image: { ...image, sha256: "other" } }, turn),
    ).toBe(false);
    expect(canCompare(session, { ...turn, status: "pending" })).toBe(false);
  });
  it("đối chiếu theo model, adapter và giao thức, độc lập thứ tự khóa JSON", () => {
    const config = { model_id: "base", model_revision: "r1", models: { m1: { hash: "a" } },
      inference_protocol: { length: 128, sampling: false }, demo_decoding: { profile: "original" } };
    expect(sameInferenceRuntime(config, { ...config, inference_protocol: { sampling: false, length: 128 } })).toBe(true);
    for (const change of [{ model_revision: "r2" }, { models: { m1: { hash: "b" } } },
      { inference_protocol: { length: 64 } }, { demo_decoding: {} }]) {
      expect(sameInferenceRuntime(config, { ...config, ...change })).toBe(false);
    }
    expect(sameInferenceRuntime({}, {})).toBe(false);
  });
});
describe("Bảo toàn dữ liệu xuất", () => {
  it("vẫn lưu được kết quả trước đó khi câu hỏi cuối bị lỗi", () => {
    const failed: Turn = { ...turn, id: "failed", status: "error", results: [], error: "GPU bận" };
    expect(canExport({ ...session, turns: [turn, failed] })).toBe(true);
    expect(canExport({ ...session, turns: [failed] })).toBe(false);
    expect(canExport({ ...session, draft: "Chưa gửi" })).toBe(false);
    expect(canExport({ ...session, image: { ...image, sha256: "new" } })).toBe(false);
  });
  it("JSON giữ raw, hash từng ảnh và nguồn kết quả", () => {
    const second = {
      ...turn,
      id: "second",
      image: { ...image, sha256: "b".repeat(64) },
    };
    const value = JSON.parse(exportJson({ ...session, turns: [turn, second] }));
    expect(
      value.turns.map((t: { image: { sha256: string } }) => t.image.sha256),
    ).toEqual([image.sha256, second.image.sha256]);
    expect(value.turns[0].results[0].raw_output).toBe(
      turn.results[0].raw_output,
    );
    expect(value.turns[0].source).toBe("live");
    expect(value.turns[0].image.src).toBeUndefined();
  });
  it("HTML escape văn bản và loại nguồn ảnh không hợp lệ", () => {
    const html = exportHtml({
      ...session,
      title: "<script>bad</script>",
      turns: [
        {
          ...turn,
          question: '<img src=x onerror="bad()">',
          image: { ...image, src: '" onerror="bad()' },
          results: [
            { ...turn.results[0], raw_output: "</pre><script>bad()</script>" },
          ],
        },
      ],
    });
    expect(html).not.toContain("<script>");
    expect(html).toContain("&lt;script&gt;");
    expect(html).toContain('src=""');
    expect(html).toContain(image.sha256);
  });
  it("chỉ đánh dấu chữ lỗi, không sửa dữ liệu nguồn", () => {
    expect(badScript("cái ghế màu xanh")).toBe(false);
    expect(badScript("ghế �")).toBe(true);
    expect(badScript("\u4e00")).toBe(true);
    expect(turn.results[0].answer).toBe("ghế");
  });
});
