"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  MODEL_IDS,
  type Health,
  type ModelId,
  type ResearchData,
  type Session,
  type Turn,
} from "./contracts";
import {
  canCompare,
  newSession,
  readImage,
  sameInferenceRuntime,
  validPrediction,
} from "./session";
import { gpuStatusView } from "./gpu-status";
import { parseRoute, routeHash, type Route } from "./research";
import {
  clearHistory,
  historyEntry,
  historySession,
  historySupported,
  listHistory,
  saveHistory,
  thumbnail,
  type HistoryEntry,
} from "./history";

async function readResponse(response: Response) {
  if (!response.ok) {
    const value = await response.json().catch(() => null);
    throw new Error(
      typeof value?.detail === "string"
        ? value.detail
        : "Không kết nối được dịch vụ. Hãy thử lại.",
    );
  }
  return response.json();
}

const LOAD_TIMEOUT_MS = 15000;
const LOAD_RETRIES = 4;
const LOAD_RETRY_MS = 3000;

/** fetch JSON có hạn chờ; huỷ theo signal của trang hoặc khi hết hạn. */
async function fetchWithin(url: string, signal?: AbortSignal) {
  const limit = new AbortController();
  const timer = setTimeout(() => limit.abort(new DOMException("timeout", "TimeoutError")),
    LOAD_TIMEOUT_MS);
  const stop = () => limit.abort(signal?.reason);
  signal?.addEventListener("abort", stop);
  try {
    return await fetch(url, { signal: limit.signal, cache: "no-store" }).then(readResponse);
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", stop);
  }
}

export function useWorkspace() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [active, setActive] = useState("");
  // null: chưa biết GPU có sẵn hay không, nên chưa chọn trang mặc định.
  const [route, setRoute] = useState<Route | null>(null);
  const [health, setHealth] = useState<Health | null>(null);
  const [data, setData] = useState<ResearchData | null>(null);
  const [loadError, setLoadError] = useState("");
  const [inputError, setInputError] = useState("");
  const [compareError, setCompareError] = useState("");
  const [model, setModel] = useState<ModelId>("m1");
  const [selected, setSelected] = useState<ModelId[]>(["m1", "m3", "m4"]);
  const [rightTab, setRightTab] = useState<"image" | "compare">("image");
  const [busy, setBusy] = useState(false);
  const [readingImage, setReadingImage] = useState(false);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [historyError, setHistoryError] = useState("");
  const pendingImage = useRef(false);
  const file = useRef<HTMLInputElement>(null);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const threadEnd = useRef<HTMLDivElement>(null);
  const controller = useRef<AbortController | null>(null);
  const epoch = useRef(0);
  const session = sessions.find((s) => s.id === active);
  const last = session?.turns.at(-1);
  const canInfer = gpuStatusView(health).canInfer;

  const navigate = useCallback((next: Route) => {
    setRoute(next);
    const hash = routeHash(next);
    if (window.location.hash !== hash) window.history.pushState(null, "", hash);
  }, []);
  // Trang mặc định: hỏi ảnh khi GPU sẵn sàng, ngược lại là kết quả đã lưu.
  const chooseDefault = useCallback((ready: boolean) => {
    setRoute((current) => current ?? { view: ready ? "ask" : "results" });
  }, []);

  // Proxy của Colab đôi khi không trả lời yêu cầu đầu tiên: mỗi lần gọi có hạn chờ,
  // lỗi thì tự thử lại vài lần trước khi báo lỗi cho người dùng.
  const loaded = useRef(false);
  const load = useCallback(async (signal?: AbortSignal, attempt = 0) => {
    try {
      const status = await fetchWithin("/api/health", signal);
      if (signal?.aborted) return;
      setHealth(status);
      chooseDefault(gpuStatusView(status).canInfer);
      if (status.research_available) {
        const research = await fetchWithin("/api/research", signal);
        if (signal?.aborted) return;
        setData(research);
      } else setData(null);
      loaded.current = true;
      setLoadError("");
    } catch (e) {
      if (signal?.aborted) return;
      if (attempt < LOAD_RETRIES) {
        setTimeout(() => { if (!signal?.aborted) void load(signal, attempt + 1); },
          LOAD_RETRY_MS);
        return;
      }
      setLoadError(
        e instanceof Error && e.name !== "TimeoutError" && e.name !== "AbortError"
          ? e.message
          : "Dịch vụ chưa phản hồi. Hãy thử kết nối lại.",
      );
      chooseDefault(false);
    }
  }, [chooseDefault]);
  useEffect(() => {
    const initial = newSession();
    setSessions([initial]);
    setActive(initial.id);
    listHistory().then(setHistory).catch(() =>
      setHistoryError("Trình duyệt không cho lưu lịch sử; hãy xuất JSON hoặc HTML để giữ kết quả."));
    const fromHash = parseRoute(window.location.hash);
    if (fromHash) setRoute(fromHash);
    const onPop = () => {
      const next = parseRoute(window.location.hash);
      if (next) setRoute(next);
    };
    window.addEventListener("popstate", onPop);
    const c = new AbortController();
    void load(c.signal);
    // Lần nạp đầu thất bại thì lượt kiểm tra định kỳ nạp lại cả dữ liệu, không chỉ trạng thái.
    const timer = setInterval(() => (loaded.current
      ? refreshHealth(c.signal)
      : void load(c.signal, LOAD_RETRIES)), 30000);
    return () => {
      c.abort();
      controller.current?.abort();
      clearInterval(timer);
      window.removeEventListener("popstate", onPop);
    };
  }, [load]);
  useEffect(() => {
    const thread = threadEnd.current?.parentElement;
    if (thread) thread.scrollTop = last ? thread.scrollHeight : 0;
  }, [last?.status, active]);

  const update = (id: string, change: (s: Session) => Session) =>
    setSessions((old) => old.map((s) => (s.id === id ? change(s) : s)));
  function cancelWaiting() {
    epoch.current++;
    controller.current?.abort();
    controller.current = null;
    setCompareError("");
    pendingImage.current = false;
    setReadingImage(false);
    setBusy(false);
    setSessions((old) =>
      old.map((s) => ({
        ...s,
        turns: s.turns.map((t) =>
          t.status === "pending"
            ? {
                ...t,
                status: "error",
                error: "Đã dừng chờ. GPU có thể vẫn đang xử lý câu hỏi này.",
              }
            : t,
        ),
      })),
    );
  }
  function chooseSession(id: string) {
    cancelWaiting();
    setActive(id);
    setInputError("");
    setRightTab("image");
  }
  function addSession(value = newSession()) {
    cancelWaiting();
    setSessions((old) => [value, ...old].slice(0, 8));
    setActive(value.id);
    setInputError("");
    setRightTab("image");
  }

  async function attachFiles(files: FileList) {
    if (!files.length || !session || busy) return;
    if (files.length > 1) {
      setInputError("Chỉ chọn một ảnh cho mỗi câu hỏi.");
      return;
    }
    const picked = files[0];
    const id = session.id;
    const token = ++epoch.current;
    pendingImage.current = true;
    setReadingImage(true);
    setCompareError("");
    setInputError("");
    update(id, (s) => ({ ...s, image: undefined }));
    setRightTab("image");
    try {
      const image = await readImage(picked);
      if (token !== epoch.current) return;
      update(id, (s) => ({ ...s, image }));
      setInputError("");
      setRightTab("image");
    } catch (e) {
      if (token === epoch.current) setInputError((e as Error).message);
    } finally {
      if (token === epoch.current) {
        pendingImage.current = false;
        setReadingImage(false);
      }
    }
  }

  async function predict(turn: Turn, isCompare = false, models = turn.models) {
    if (!session || controller.current || pendingImage.current || !canInfer) return;
    const id = session.id;
    const token = ++epoch.current;
    const c = new AbortController();
    controller.current = c;
    setBusy(true);
    setCompareError("");
    setInputError("");
    if (!isCompare) {
      const pending: Turn = { ...turn, status: "pending", error: undefined };
      update(id, (s) => {
        if (s.turns.some((t) => t.id === turn.id)) {
          return { ...s, turns: s.turns.map((t) => t.id === turn.id ? pending : t) };
        }
        return { ...s, draft: "", title: s.turns.length ? s.title : turn.question,
          turns: [...s.turns, pending].slice(-20) };
      });
    }
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        signal: c.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: turn.question,
          image_base64: turn.image.src.split(",")[1],
          models,
        }),
      }).then(readResponse);
      if (token !== epoch.current) return;
      if (!validPrediction(response, turn.question, turn.image, models)) {
        throw new Error(
          "Kết quả không khớp câu hỏi, ảnh hoặc mô hình đã gửi. Hãy gửi lại câu hỏi.",
        );
      }
      const previous = turn.metadata?.requests;
      if (isCompare && (!Array.isArray(previous) ||
          !sameInferenceRuntime(previous.at(-1)?.runtime, response.runtime))) {
        throw new Error("Không thể ghép hai lượt có cấu hình suy luận khác nhau hoặc thiếu thông tin. Hãy gửi lại câu hỏi để bắt đầu lượt đối chiếu mới.");
      }
      const results = isCompare
        ? [...turn.results.filter((r) => !models.includes(r.model)), ...response.results]
            .sort((a, b) => MODEL_IDS.indexOf(a.model) - MODEL_IDS.indexOf(b.model))
        : response.results;
      const answered = results.some((r) => r.status === "ok");
      const finished: Turn = {
        ...turn,
        status: answered ? "done" : "error",
        error: answered ? undefined : results.map((r) => r.label + ": " + r.error).join(" · "),
        models: isCompare ? [...new Set([...turn.models, ...models])] : turn.models,
        results,
        metadata: {
          ...turn.metadata,
          requests: [
            ...(Array.isArray(turn.metadata?.requests) ? turn.metadata.requests : []),
            response,
          ],
        },
      };
      update(id, (s) => ({
        ...s,
        turns: s.turns.map((t) => (t.id === turn.id ? finished : t)),
      }));
      if (answered) void remember(finished);
      if (isCompare) setRightTab("compare");
    } catch (e) {
      if (token !== epoch.current) return;
      const message =
        e instanceof Error ? e.message : "Chưa nhận được câu trả lời.";
      if (isCompare) setCompareError(message);
      else
        update(id, (s) => ({
          ...s,
          turns: s.turns.map((t) =>
            t.id === turn.id ? { ...t, status: "error", error: message } : t,
          ),
        }));
    } finally {
      if (token === epoch.current) {
        setBusy(false);
        controller.current = null;
      }
      // Cập nhật ngay trạng thái GPU (bận/rảnh) thay vì đợi lượt kiểm tra 30 giây.
      refreshHealth();
    }
  }
  function refreshHealth(signal?: AbortSignal) {
    fetch("/api/health", { signal, cache: "no-store" })
      .then(readResponse)
      .then(setHealth)
      .catch(() => {
        if (!signal?.aborted) setHealth(null);
      });
  }
  async function remember(turn: Turn) {
    if (!historySupported()) return;
    try {
      const small = await thumbnail(turn.image.src);
      setHistory(await saveHistory(historyEntry(turn, small)));
      setHistoryError("");
    } catch {
      setHistoryError("Chưa lưu được lượt này vào lịch sử; hãy xuất JSON hoặc HTML để giữ kết quả.");
    }
  }
  function openHistory(entry: HistoryEntry) {
    addSession(historySession(entry));
  }
  async function forgetHistory() {
    try {
      await clearHistory();
      setHistory([]);
    } catch {
      setHistoryError("Không xóa được lịch sử trong trình duyệt.");
    }
  }
  function send() {
    if (!canSend || !session?.image || pendingImage.current || controller.current) return;
    const question = session.draft.trim();
    void predict({
      id: crypto.randomUUID(),
      question,
      image: session.image,
      models: [model],
      results: [],
      status: "pending",
      source: "live",
    });
  }
  function compare() {
    if (
      !session ||
      !last ||
      !canCompare(session, last) ||
      !selected.length ||
      busy
    )
      return;
    if (last.source !== "live") return;
    if (!missingModels.length) {
      setRightTab("compare");
      return;
    }
    if (!canInfer) {
      setInputError("Cần kết nối GPU để chạy thêm mô hình trên ảnh này.");
      return;
    }
    void predict(last, true, missingModels);
  }
  const available = [...MODEL_IDS];
  const comparable = !!session && canCompare(session, last);
  const chosen = selected.filter((id) => available.includes(id));
  const missingModels = chosen.filter((id) => !last?.results.some(r => r.model === id && r.status === "ok"));
  const canSend = !!(canInfer && !busy && !readingImage && session?.draft.trim()
    && session.image && !session.image.preview);
  // Cảnh báo trước khi tải lại/đóng trang nếu sẽ mất kết quả: đang chờ GPU, hoặc
  // trình duyệt không lưu được lịch sử mà vẫn còn lượt hỏi trực tiếp.
  const unsaved = busy || ((!historySupported() || !!historyError)
    && sessions.some((s) => s.turns.some((t) => t.source === "live" && t.status === "done")));
  useEffect(() => {
    if (!unsaved) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = "";
    };
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [unsaved]);

  return {
    sessions,
    active,
    route,
    navigate,
    health,
    data,
    loadError,
    inputError,
    compareError,
    model,
    setModel,
    selected,
    setSelected,
    rightTab,
    setRightTab,
    busy,
    readingImage,
    canSend,
    file,
    textarea,
    threadEnd,
    session,
    last,
    load,
    update,
    cancelWaiting,
    chooseSession,
    addSession,
    history,
    historyError,
    openHistory,
    forgetHistory,
    attachFiles,
    send,
    compare,
    predict,
    available,
    comparable,
    chosen,
    missingModels,
  };
}
