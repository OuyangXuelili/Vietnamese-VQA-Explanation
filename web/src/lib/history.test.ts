import { describe, expect, it } from "vitest";
import type { Turn } from "./contracts";
import { HISTORY_LIMIT, historyEntry, historySession, trimHistory, validEntry } from "./history";
import { canCompare } from "./session";

const turn: Turn = {
  id: "t1",
  question: "Con vật này là gì?",
  image: { src: "data:image/png;base64,AAAA", name: "meo.png", sha256: "a".repeat(64), preview: false },
  models: ["m1"],
  results: [{ model: "m1", label: "M1 · SFT", status: "ok", answer: "mèo", explanation: "có tai nhọn" }],
  status: "done",
  source: "live",
  metadata: { requests: [] },
};

describe("lịch sử trong trình duyệt", () => {
  it("chỉ giữ ảnh thu nhỏ và hash, không giữ ảnh gốc", () => {
    const entry = historyEntry(turn, "data:image/jpeg;base64,BBBB", new Date("2026-12-09T01:00:00Z"));
    expect(entry.image).toEqual({ thumbnail: "data:image/jpeg;base64,BBBB", sha256: "a".repeat(64), name: "meo.png" });
    expect(JSON.stringify(entry)).not.toContain("AAAA");
    expect(entry.saved_at).toBe("2026-12-09T01:00:00.000Z");
  });

  it("mở lại là kết quả đã lưu, ảnh xem trước, không đối chiếu thêm được", () => {
    const session = historySession(historyEntry(turn, "data:image/jpeg;base64,CC"));
    const saved = session.turns[0];
    expect(saved.source).toBe("saved");
    expect(saved.image.preview).toBe(true);
    expect(saved.metadata?.saved_at).toBeTruthy();
    expect(canCompare(session, saved)).toBe(false);
  });

  it("giữ mới nhất trước và cắt theo giới hạn", () => {
    const entries = Array.from({ length: HISTORY_LIMIT + 3 }, (_, i) => ({
      ...historyEntry({ ...turn, id: `t${i}` }, "data:image/jpeg;base64,x", new Date(Date.UTC(2026, 11, 1, 0, i))),
    }));
    const { keep, drop } = trimHistory(entries);
    expect(keep).toHaveLength(HISTORY_LIMIT);
    expect(keep[0].id).toBe(`t${HISTORY_LIMIT + 2}`);
    expect(drop).toEqual(["t2", "t1", "t0"]);
  });
  it("bỏ qua mục hỏng thay vì làm sập trang", () => {
    const good = historyEntry(turn, "data:image/jpeg;base64,x");
    expect(validEntry(good)).toBe(true);
    expect(validEntry({ ...good, results: [] })).toBe(false);
    expect(validEntry({ ...good, models: ["m9"] })).toBe(false);
    expect(validEntry({ ...good, image: { ...good.image, thumbnail: "javascript:alert(1)" } })).toBe(false);
    expect(validEntry(null)).toBe(false);
    expect(trimHistory([good, { ...good, id: "bad", saved_at: "x" }]).keep.map((e) => e.id)).toEqual(["t1"]);
  });
});
