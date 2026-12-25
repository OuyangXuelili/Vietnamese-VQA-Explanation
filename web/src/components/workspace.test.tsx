import React, { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Workspace from "./workspace";
import { download, readImage } from "@/lib/session";

vi.mock("@/lib/session", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/session")>()),
  download: vi.fn(),
  readImage: vi.fn(async (file: File) => ({
    src: "data:image/png;base64,YQ==",
    name: file.name,
    sha256: file.name === "one.png" ? "a".repeat(64) : "b".repeat(64),
    preview: false,
  })),
}));
const output = {
  answer: "ghế",
  explanation: "Người ngồi trên ghế.",
  raw_output: "Đáp án: ghế",
  format_valid: true,
  latency_seconds: 1,
};
const research = {
  schema: "fixture",
  sample: { count: 1, seed: 42, split: "validation" },
  provenance: {},
  groups: [
    {
      id: "main",
      title: "Nghiên cứu chính",
      note: "Kết quả đã lưu",
      n: 1,
      n_images: 1,
      models: [
        {
          id: "m1",
          label: "M1 · SFT",
          method: "SFT",
          metrics: { exact_match: 0.7, token_f1: 0.75, rouge_l: 0.44, bertscore: 0.82 },
          identity: {},
          protocol: {},
        },
        {
          id: "m3",
          label: "M3 · DPO",
          method: "DPO",
          metrics: { exact_match: 0.69, token_f1: 0.74, rouge_l: 0.36, bertscore: 0.8 },
          identity: {},
          protocol: {},
        },
      ],
      cases: [
        {
          question_id: "1",
          image_id: "1",
          question: "Người ngồi ở đâu?",
          image: "data:image/png;base64,YQ==",
          reference_answer: "ghế",
          reference_explanations: ["Người ngồi trên ghế", "Có một chiếc ghế dưới người"],
          original_image_sha256: "c".repeat(64),
          image_is_preview: true,
          outputs: {
            m1: { ...output, scores: { exact_match: 1, token_f1: 1, rouge_l: 0.5, bertscore: 0.9 } },
            m3: { ...output, answer: "sofa", scores: { exact_match: 0, token_f1: 0, rouge_l: 0.3, bertscore: 0.7 } },
          },
        },
        {
          question_id: "2",
          image_id: "2",
          question: "Có mấy con mèo?",
          image: "data:image/png;base64,YQ==",
          reference_answer: "2",
          reference_explanations: ["Có hai con mèo"],
          original_image_sha256: "d".repeat(64),
          image_is_preview: true,
          outputs: {
            m1: { ...output, answer: "2", scores: { exact_match: 1, token_f1: 1, rouge_l: 1, bertscore: 1 } },
            m3: { ...output, answer: "2", scores: { exact_match: 1, token_f1: 1, rouge_l: 1, bertscore: 1 } },
          },
        },
      ],
    },
  ],
};
let root: Root;
let container: HTMLDivElement;
let requests: Record<string, unknown>[];
let responder: (body: Record<string, unknown>) => Promise<Response>;
let gpuReady: boolean;
let healthFailures = 0;
const runtime = {
  model_id: "fixture", model_revision: "v1", models: { m1: { adapter_files: { weights: "hash" } } },
  inference_protocol: { max_new_tokens: 128 }, demo_decoding: { profile: "original" },
};
const json = (value: unknown, status = 200) =>
  new Response(JSON.stringify(value), {
    status,
    headers: { "Content-Type": "application/json" },
  });
function reply(body: Record<string, unknown>) {
  return json({
    schema: "vqa_workspace_prediction_v1",
    request_id: "request",
    question: body.question,
    image_sha256: (body.models as string[]).length ? "a".repeat(64) : "",
    models: body.models,
    runtime,
    results: (body.models as string[]).map((model) => ({
      model,
      label: model,
      status: "ok",
      ...output,
    })),
  });
}
async function settle() {
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
}
function button(label: string) {
  const b = Array.from(container.querySelectorAll("button")).find(
    (el) =>
      el.textContent?.trim() === label ||
      el.getAttribute("aria-label") === label,
  );
  if (!b) throw new Error(`Missing button ${label}`);
  return b;
}
async function click(label: string) {
  await act(async () => {
    button(label).click();
  });
  await settle();
}
async function mount() {
  await act(async () => root.unmount());
  root = createRoot(container);
  await act(async () => root.render(<Workspace />));
  await settle();
}
async function attach(name = "one.png") {
  const input =
    container.querySelector<HTMLInputElement>('input[type="file"]')!;
  Object.defineProperty(input, "files", {
    configurable: true,
    value: [new File(["a"], name, { type: "image/png" })],
  });
  await act(async () => {
    input.dispatchEvent(new Event("change", { bubbles: true }));
  });
  await settle();
}
async function draft(text: string) {
  const input = container.querySelector<HTMLTextAreaElement>("textarea")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(
      HTMLTextAreaElement.prototype,
      "value",
    )!.set!.call(input, text);
    input.dispatchEvent(new Event("input", { bubbles: true }));
  });
}

beforeEach(async () => {
  Object.assign(globalThis, { IS_REACT_ACT_ENVIRONMENT: true });
  Element.prototype.scrollIntoView = vi.fn();
  window.history.replaceState(null, "", "/");
  requests = [];
  gpuReady = true;
  healthFailures = 0;
  responder = async (body) => reply(body);
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init?: RequestInit) => {
      if (url === "/api/health" && healthFailures > 0) {
        healthFailures -= 1;
        throw new TypeError("Failed to fetch");
      }
      if (url === "/api/health")
        return json({
          schema: "vqa_workspace_v1",
          ready: gpuReady,
          mode: gpuReady ? "live" : "results_only",
          status: gpuReady ? "live" : "configuration_missing",
          message: gpuReady ? "GPU sẵn sàng để hỏi ảnh mới." : "Chưa nối phiên GPU.",
          quota: { status: "unknown" },
          checked_at: "2026-12-05T10:20:30Z",
          models: [],
          research_available: true,
        });
      if (url === "/api/research") return json(research);
      const body = JSON.parse(String(init?.body));
      requests.push(body);
      return responder(body);
    }),
  );
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  await act(async () => {
    root.render(<Workspace />);
  });
  await settle();
});
afterEach(async () => {
  await act(async () => root.unmount());
  container.remove();
  vi.unstubAllGlobals();
});

describe("Luồng hỏi ảnh", () => {
  async function enter() {
    await act(async () => {
      container.querySelector("textarea")!.dispatchEvent(
        new KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }),
      );
    });
    await settle();
  }
  it("đợi ảnh thay thế trước khi gửi bằng phím Enter", async () => {
    await attach();
    await draft("Ảnh nào?");
    let finish!: (image: Awaited<ReturnType<typeof readImage>>) => void;
    vi.mocked(readImage).mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    await attach("two.png");
    expect(button("Gửi câu hỏi").disabled).toBe(true);
    await enter();
    expect(requests).toHaveLength(0);
    await act(async () => finish({ name: "two.png", sha256: "a".repeat(64), src: "data:image/png;base64,Yg==", preview: false }));
    await enter();
    expect(requests.map(r => r.image_base64)).toEqual(["Yg=="]);
  });
  it("không dùng lại ảnh cũ khi tệp thay thế bị lỗi", async () => {
    await attach();
    await draft("Kiểm ảnh mới");
    vi.mocked(readImage).mockRejectedValueOnce(new Error("Tệp ảnh bị lỗi"));
    await attach("two.png");
    await enter();
    expect(container.querySelector(".input-error")?.textContent).toContain("Tệp ảnh bị lỗi");
    expect(container.querySelector("textarea")!.value).toBe("Kiểm ảnh mới");
    expect(requests).toHaveLength(0);
    expect(button("Gửi câu hỏi").disabled).toBe(true);
  });
  it("trang hỏi ảnh không trộn ví dụ đã lưu; trang Ví dụ hiện tham chiếu và điểm", async () => {
    expect(container.querySelector(".thread img")).toBeNull();
    expect(container.querySelector("#image-panel img")).toBeNull();
    expect(container.querySelector("textarea")!.getAttribute("rows")).toBe("1");
    await click("Ví dụ");
    expect(container.querySelector("textarea")).toBeNull();
    expect(container.querySelector("#case-question")?.textContent).toBe("Người ngồi ở đâu?");
    expect([...container.querySelectorAll(".reference-list li")].map(li => li.textContent))
      .toEqual(["Người ngồi trên ghế", "Có một chiếc ghế dưới người"]);
    expect([...container.querySelectorAll(".sheet-answer")].map(p => p.textContent))
      .toEqual(["ghế", "ghế", "sofa"]);
    expect([...container.querySelectorAll(".match")].map(m => m.textContent))
      .toEqual(["Khớp đáp án", "Không khớp"]);
    expect(window.location.hash).toBe("#vi-du/main");
    await click("Ví dụ sau");
    expect(container.querySelector("#case-question")?.textContent).toBe("Có mấy con mèo?");
    expect(window.location.hash).toBe("#vi-du/main/2");
    expect(requests).toHaveLength(0);
  });
  it("lọc ví dụ theo mô hình khớp đáp án", async () => {
    await click("Ví dụ");
    const select = container.querySelector<HTMLSelectElement>(".filter-field select")!;
    expect(select.querySelector('option[value="m1-not-m3"]')?.textContent).toBe("M1 khớp, M3 không khớp (1)");
    await act(async () => {
      select.value = "every";
      select.dispatchEvent(new Event("change", { bubbles: true }));
    });
    await settle();
    expect(container.querySelector("#case-question")?.textContent).toBe("Có mấy con mèo?");
    expect(button("Ví dụ sau").disabled).toBe(true);
  });
  it("mở thẳng một ví dụ từ liên kết", async () => {
    window.history.replaceState(null, "", "#vi-du/main/2");
    await mount();
    expect(container.querySelector("#case-question")?.textContent).toBe("Có mấy con mèo?");
    expect(container.querySelector('nav[aria-label="Điều hướng chính"] [aria-current="page"]')?.textContent)
      .toBe("Ví dụ");
  });
  it("trang Kết quả tô số cao nhất và tóm tắt từ chính bảng chỉ số", async () => {
    await click("Kết quả");
    const validation = container.querySelector("#validation-title")!.parentElement!;
    expect(validation.querySelector(".summary-line")?.textContent)
      .toBe("M1 · SFT cao nhất ở EM, Token F1, ROUGE-L và BERTScore.");
    expect(validation.querySelectorAll(".metric-best")).toHaveLength(4);
    expect(validation.querySelector(".metric-best")?.textContent).toContain("70,00");
    const test = container.querySelector("#final-test-title")!.parentElement!;
    expect(test.querySelectorAll("[role=row]")).toHaveLength(5);
    expect(test.textContent).toContain("70,17");
    const human = container.querySelector("#final-human-title")!.parentElement!;
    expect(human.textContent).toContain("−0,015 [−0,090; +0,070]");
    expect(human.textContent).toContain("−8,0 [−14,5; −1,5]");
    expect(container.querySelector("#final-pairs-title")!.parentElement!.textContent)
      .toContain("142 cặp");
    await click("Xem 1 ví dụ của nhóm này");
    expect(container.querySelector("#case-question")).not.toBeNull();
  });
  it.each(["drop", "paste"])("đính kèm ảnh bằng %s và giữ câu nháp khi bỏ ảnh", async (type) => {
    await draft("Có gì trong ảnh?");
    const event = new Event(type, { bubbles: true, cancelable: true });
    Object.defineProperty(event, type === "drop" ? "dataTransfer" : "clipboardData", {
      value: { files: [new File(["one"], "one.png", { type: "image/png" })] },
    });
    await act(async () => { container.querySelector("textarea")!.dispatchEvent(event); });
    await settle();
    expect(event.defaultPrevented).toBe(true);
    expect(container.querySelector(".composer .attachment-chip img")).not.toBeNull();
    expect(button("Gửi câu hỏi").disabled).toBe(false);
    await click("Bỏ ảnh đang chọn");
    expect(container.querySelector("textarea")!.value).toBe("Có gì trong ảnh?");
    expect(button("Gửi câu hỏi").disabled).toBe(true);
  });
  it("không có GPU thì mở trang Kết quả, trang hỏi ảnh giữ câu nháp và không gửi", async () => {
    gpuReady = false;
    await mount();
    expect(container.querySelector("#results-title")?.textContent).toBe("Kết quả nghiên cứu");
    await click("Hỏi ảnh mới");
    expect(container.querySelector(".empty-chat h2")?.textContent).toBe("Cần GPU để hỏi ảnh mới");
    await attach();
    await draft("Câu đang nhập");
    await enter();
    expect(button("Gửi câu hỏi").disabled).toBe(true);
    expect(container.querySelector("textarea")!.value).toBe("Câu đang nhập");
    expect(requests).toHaveLength(0);
    await click("Xem ví dụ đã lưu");
    expect(container.querySelector("#case-question")).not.toBeNull();
  });
  it("lần nạp đầu không phản hồi thì tự thử lại, không kẹt ở màn hình kết nối", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      healthFailures = 2;
      await mount();
      expect(container.querySelector(".loading-panel")?.textContent).toBe("Đang kết nối dịch vụ…");
      await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
      await act(async () => { await vi.advanceTimersByTimeAsync(3000); });
      expect(container.querySelector(".loading-panel")).toBeNull();
      expect(container.querySelector(".connection")?.textContent).toContain("GPU sẵn sàng");
      expect(container.querySelector(".load-alert")).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });
  it("hiển thị trạng thái cấu hình và dữ liệu hạn mức trong thanh trạng thái", async () => {
    gpuReady = false;
    await mount();
    expect(container.querySelector(".connection")?.textContent).toContain("Chưa kết nối GPU");
    expect(container.querySelector(".connection")?.textContent).not.toContain("Hạn mức");
    expect(container.textContent).not.toContain("GPU chưa sẵn sàng để hỏi ảnh mới.");
  });
  it("thử lại tại đúng lượt, giữ nháp và thứ tự sau khi mô hình lỗi", async () => {
    responder = async body => {
      const value = await reply(body).json();
      return json({ ...value, results: [{ model: "m1", label: "M1", status: "error", error: "GPU bận" }] });
    };
    await attach();
    await draft("Câu một");
    await click("Gửi câu hỏi");
    expect(button("JSON").disabled).toBe(true);
    expect(container.querySelector(".turn-error")?.textContent).toContain("GPU bận");
    responder = async body => reply(body);
    await draft("Câu hai");
    await click("Gửi câu hỏi");
    await draft("Nháp ba");
    await click("Thử lại câu này");
    expect(container.querySelector("textarea")!.value).toBe("Nháp ba");
    expect([...container.querySelectorAll(".user-message p")].map(p => p.textContent)).toEqual(["Câu một", "Câu hai"]);
    expect(requests[2]).toEqual(requests[0]);
  });
  it("giữ nguyên kết quả trước khi dịch vụ đổi cấu hình giải mã", async () => {
    await attach();
    await draft("Cùng ảnh?");
    await click("Gửi câu hỏi");
    await click("Đối chiếu");
    responder = async body => {
      const value = await reply(body).json();
      return json({ ...value, runtime: { ...runtime, demo_decoding: { profile: "latin_script_v1" } } });
    };
    await click("Chạy đối chiếu");
    expect(container.textContent).toContain("cấu hình suy luận");
    expect(container.querySelectorAll(".comparison-results .result-card")).toHaveLength(1);
    await click("JSON");
    expect(JSON.parse(vi.mocked(download).mock.calls.at(-1)![0]).turns[0].models).toEqual(["m1"]);
  });
  it("giữ kết quả thành công và chỉ chạy lại mô hình lỗi của nhóm", async () => {
    await attach();
    await draft("Ảnh này có gì?");
    await click("Gửi câu hỏi");
    await click("Đối chiếu");
    responder = async body => {
      const value = await reply(body).json();
      value.results[0] = { model: "m3", label: "M3", status: "error", error: "M3 bận" };
      return json(value);
    };
    await click("Chạy đối chiếu");
    expect(container.querySelector(".comparison-results .error-text")?.textContent).toBe("M3 bận");
    expect(button("JSON").disabled).toBe(false);
    responder = async body => reply(body);
    await click("Chạy đối chiếu");
    expect(requests.at(-1)?.models).toEqual(["m3"]);
    expect(container.querySelectorAll(".comparison-results .answer")).toHaveLength(3);
    expect(container.querySelector(".compare-button")).toBeNull();
  });
  it("báo lỗi có thể thử lại khi kết quả thiếu nhãn", async () => {
    responder = async body => {
      const value = await reply(body).json();
      delete value.results[0].label;
      return json(value);
    };
    await attach();
    await draft("Câu một");
    await click("Gửi câu hỏi");
    expect(container.querySelector(".turn-error")).not.toBeNull();
    expect(button("Thử lại câu này").disabled).toBe(false);
  });
  it("đổi khung bằng phím mũi tên và giữ focus ở tab đang chọn", async () => {
    const imageTab = container.querySelector<HTMLButtonElement>("#image-tab")!;
    await act(async () => {
      imageTab.focus();
      imageTab.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", bubbles: true }));
    });
    const compareTab = container.querySelector<HTMLButtonElement>("#compare-tab")!;
    expect(compareTab.getAttribute("aria-selected")).toBe("true");
    expect(document.activeElement).toBe(compareTab);
    expect(imageTab.tabIndex).toBe(-1);
  });
  it("gửi ảnh gốc và giữ câu hỏi khi thử lại sau lỗi", async () => {
    let fail = true;
    responder = async (body) =>
      fail ? json({ detail: "GPU bận" }, 409) : reply(body);
    await attach();
    await draft("Người ngồi ở đâu?");
    await click("Gửi câu hỏi");
    expect(container.textContent).toContain("GPU bận");
    fail = false;
    await click("Thử lại câu này");
    expect(requests).toHaveLength(2);
    expect(requests[0]).toEqual(requests[1]);
    expect(requests[0]).toEqual({
      image_base64: "YQ==",
      question: "Người ngồi ở đâu?",
      models: ["m1"],
    });
    expect(container.querySelectorAll(".turn")).toHaveLength(1);
    expect(container.querySelector(".answer")?.textContent).toBe("ghế");
  });
  it("bỏ kết quả đến muộn sau khi chuyển sang cuộc trò chuyện mới", async () => {
    let resolve!: (value: Response) => void;
    responder = () =>
      new Promise((r) => {
        resolve = r;
      });
    await attach();
    await draft("Câu cũ");
    await click("Gửi câu hỏi");
    await click("Cuộc trò chuyện mới");
    await act(async () => {
      resolve(reply(requests[0]));
    });
    await settle();
    expect(container.querySelectorAll(".turn")).toHaveLength(0);
    expect(container.querySelector(".empty-chat")).not.toBeNull();
  });
  it("từ chối kết quả có hash ảnh khác", async () => {
    responder = async (body) => {
      const p = await reply(body).json();
      return json({ ...p, image_sha256: "wrong" });
    };
    await attach();
    await draft("Câu hỏi");
    await click("Gửi câu hỏi");
    expect(container.textContent).toContain("Kết quả không khớp");
    expect(container.querySelector(".answer")).toBeNull();
  });
  it("đối chiếu giữ câu đã gửi và không chạy lại M1 thành công", async () => {
    await attach();
    await draft("Câu hỏi ban đầu");
    await click("Gửi câu hỏi");
    await click("Đối chiếu");
    await click("Chạy đối chiếu");
    expect(requests[1].question).toBe("Câu hỏi ban đầu");
    expect(requests[1].models).toEqual(["m3", "m4"]);
    expect(
      container.querySelectorAll(".comparison-results .result-card"),
    ).toHaveLength(3);
    await click("JSON");
    const saved = JSON.parse(vi.mocked(download).mock.calls.at(-1)![0]);
    expect(saved.turns[0].models).toEqual(["m1", "m3", "m4"]);
    expect(saved.turns[0].results.map((r: {model: string}) => r.model)).toEqual(["m1", "m3", "m4"]);
    await draft("Câu chưa gửi");
    expect(container.querySelector(".compare-button")).toBeNull();
  });
  it("thay ảnh nháp khóa xuất kết quả cũ", async () => {
    await attach();
    await draft("Câu hỏi");
    await click("Gửi câu hỏi");
    await attach("two.png");
    expect(button("JSON").disabled).toBe(true);
    const thumbnails =
      container.querySelectorAll<HTMLImageElement>(".user-message img");
    expect(thumbnails).toHaveLength(1);
    expect(thumbnails[0].alt).toContain("Câu hỏi");
  });
});
