import { MODEL_IDS, type ModelId, type ModelResult, type Session, type Turn } from "./contracts";
import { newSession } from "./session";

/** Lượt hỏi đã xong, lưu trong trình duyệt. Không giữ ảnh gốc, chỉ ảnh thu nhỏ và hash. */
export type HistoryEntry = {
  id: string;
  saved_at: string;
  question: string;
  image: { thumbnail: string; sha256: string; name: string };
  models: ModelId[];
  results: ModelResult[];
  metadata?: Record<string, unknown>;
};

export const HISTORY_LIMIT = 20;
const DB = "vqa-history";
const STORE = "turns";

export function historyEntry(turn: Turn, thumbnail: string, savedAt = new Date()): HistoryEntry {
  return {
    id: turn.id,
    saved_at: savedAt.toISOString(),
    question: turn.question,
    image: { thumbnail, sha256: turn.image.sha256, name: turn.image.name },
    models: turn.models,
    results: turn.results,
    metadata: turn.metadata,
  };
}

/** Mở lại một lượt cũ để xem: ảnh là bản thu nhỏ nên không thể gửi suy luận lại. */
export function historySession(entry: HistoryEntry): Session {
  const image = {
    src: entry.image.thumbnail,
    name: entry.image.name,
    sha256: entry.image.sha256,
    preview: true,
  };
  return {
    ...newSession(),
    title: entry.question,
    image,
    turns: [{
      id: entry.id,
      question: entry.question,
      image,
      models: entry.models,
      results: entry.results,
      status: "done",
      source: "saved",
      metadata: { ...entry.metadata, saved_at: entry.saved_at },
    }],
  };
}

/** Bỏ qua mục hỏng hoặc từ phiên bản cũ thay vì làm hỏng trang. */
export function validEntry(value: unknown): value is HistoryEntry {
  if (!value || typeof value !== "object") return false;
  const e = value as HistoryEntry;
  const known = (m: unknown) => (MODEL_IDS as readonly unknown[]).includes(m);
  return (
    typeof e.id === "string" &&
    typeof e.question === "string" &&
    typeof e.saved_at === "string" && !Number.isNaN(Date.parse(e.saved_at)) &&
    !!e.image && typeof e.image.thumbnail === "string" &&
    e.image.thumbnail.startsWith("data:image/") &&
    typeof e.image.sha256 === "string" && typeof e.image.name === "string" &&
    Array.isArray(e.models) && e.models.length > 0 && e.models.every(known) &&
    Array.isArray(e.results) &&
    e.models.every((m) => e.results.some((r) => r && r.model === m))
  );
}

/** Sắp xếp mới nhất trước và giữ tối đa HISTORY_LIMIT lượt. */
export function trimHistory(entries: HistoryEntry[]): { keep: HistoryEntry[]; drop: string[] } {
  const sorted = entries.filter(validEntry).sort((a, b) => b.saved_at.localeCompare(a.saved_at));
  return {
    keep: sorted.slice(0, HISTORY_LIMIT),
    drop: [
      ...sorted.slice(HISTORY_LIMIT).map((e) => e.id),
      ...(entries as unknown[]).flatMap((e) => {
        const id = (e as { id?: unknown } | null)?.id;
        return !validEntry(e) && typeof id === "string" ? [id] : [];
      }),
    ],
  };
}

export function historySupported(): boolean {
  return typeof indexedDB !== "undefined";
}

function open(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB, 1);
    request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: "id" });
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function run<T>(mode: IDBTransactionMode, work: (store: IDBObjectStore) => IDBRequest<T> | void) {
  const db = await open();
  try {
    return await new Promise<T | undefined>((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const request = work(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(request ? request.result : undefined);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error);
    });
  } finally {
    db.close();
  }
}

export async function listHistory(): Promise<HistoryEntry[]> {
  if (!historySupported()) return [];
  const all = (await run<HistoryEntry[]>("readonly", (s) => s.getAll())) ?? [];
  return trimHistory(all).keep;
}

export async function saveHistory(entry: HistoryEntry): Promise<HistoryEntry[]> {
  if (!historySupported()) return [];
  await run("readwrite", (s) => { s.put(entry); });
  const all = (await run<HistoryEntry[]>("readonly", (s) => s.getAll())) ?? [];
  const { keep, drop } = trimHistory(all);
  if (drop.length) await run("readwrite", (s) => { drop.forEach((id) => s.delete(id)); });
  return keep;
}

export async function clearHistory(): Promise<void> {
  if (!historySupported()) return;
  await run("readwrite", (s) => { s.clear(); });
}

/** Ảnh thu nhỏ JPEG cạnh dài tối đa 320px để lịch sử nhẹ. */
export async function thumbnail(src: string, size = 320): Promise<string> {
  const image = new Image();
  image.src = src;
  await image.decode();
  const scale = Math.min(1, size / Math.max(image.naturalWidth, image.naturalHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
  canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Canvas unavailable");
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL("image/jpeg", 0.8);
}
