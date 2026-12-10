"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  MODEL_IDS,
  type Health,
  type ModelId,
  type ResearchCase,
  type ResearchData,
  type ResearchGroup,
  type Session,
  type Turn,
} from "./contracts";
import {
  canCompare,
  newSession,
  readImage,
  savedSession,
  sameInferenceRuntime,
  validPrediction,
} from "./session";
import { gpuStatusView } from "./gpu-status";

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

export function useWorkspace() {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [active, setActive] = useState("");
  const [view, setView] = useState<"chat" | "research" | "about">("chat");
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
  const pendingImage = useRef(false);
  const file = useRef<HTMLInputElement>(null);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const threadEnd = useRef<HTMLDivElement>(null);
  const controller = useRef<AbortController | null>(null);
  const epoch = useRef(0);
  const session = sessions.find((s) => s.id === active);
  const last = session?.turns.at(-1);
  const canInfer = gpuStatusView(health).canInfer;

  const load = useCallback(async (signal?: AbortSignal) => {
    try {
      const status = await fetch("/api/health", {
        signal,
        cache: "no-store",
      }).then(readResponse);
      if (signal?.aborted) return;
      setHealth(status);
      if (status.research_available) {
        const research = await fetch("/api/research", {
          signal,
          cache: "no-store",
        }).then(readResponse);
        if (signal?.aborted) return;
        setData(research);
      } else setData(null);
      setLoadError("");
    } catch (e) {
      if (!signal?.aborted)
        setLoadError(
          e instanceof Error ? e.message : "Không tải được dữ liệu.",
        );
    }
  }, []);
  useEffect(() => {
    const initial = newSession();
    setSessions([initial]);
    setActive(initial.id);
    const c = new AbortController();
    void load(c.signal);
    const timer = setInterval(() => {
      fetch("/api/health", { signal: c.signal, cache: "no-store" })
        .then(readResponse)
        .then(setHealth)
        .catch(() => {
          if (!c.signal.aborted) setHealth(null);
        });
    }, 30000);
    return () => {
      c.abort();
      controller.current?.abort();
      clearInterval(timer);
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
    setView("chat");
  }
  function addSession(value = newSession()) {
    cancelWaiting();
    setSessions((old) => [value, ...old].slice(0, 8));
    setActive(value.id);
    setInputError("");
    setView("chat");
    setRightTab("image");
  }
  function openSaved(item: ResearchCase, group: ResearchGroup) {
    addSession(savedSession(item, group));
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
          "Kết quả không khớp câu hỏi, ảnh hoặc mô hình đã gửi. Hãy kiểm tra dịch vụ.",
        );
      }
      const previous = turn.metadata?.requests;
      if (isCompare && (!Array.isArray(previous) ||
          !sameInferenceRuntime(previous.at(-1)?.runtime, response.runtime))) {
        throw new Error("Không thể ghép hai lượt có cấu hình suy luận khác nhau hoặc thiếu thông tin. Hãy gửi lại câu hỏi để bắt đầu lượt đối chiếu mới.");
      }
      const results = isCompare
        ? [...turn.results.filter((r) => !models.includes(r.model)), ...response.results]
        : response.results;
      const answered = results.some((r) => r.status === "ok");
      update(id, (s) => ({
        ...s,
        turns: s.turns.map((t) =>
          t.id === turn.id
            ? {
                ...t,
                status: answered ? "done" : "error",
                error: answered ? undefined : results.map((r) => r.label + ": " + r.error).join(" · "),
                models: isCompare ? [...new Set([...t.models, ...models])] : t.models,
                results,
                metadata: {
                  ...t.metadata,
                  requests: [
                    ...(Array.isArray(t.metadata?.requests)
                      ? t.metadata.requests
                      : []),
                    response,
                  ],
                },
              }
            : t,
        ),
      }));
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
    if (last.source === "saved") {
      setRightTab("compare");
      return;
    }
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
  const available = last?.source === "saved" ? last.models : [...MODEL_IDS];
  const comparable = !!session && canCompare(session, last);
  const chosen = selected.filter((id) => available.includes(id));
  const missingModels = chosen.filter((id) => !last?.results.some(r => r.model === id && r.status === "ok"));
  const canSend = !!(canInfer && !busy && !readingImage && session?.draft.trim()
    && session.image && !session.image.preview);

  return {
    sessions,
    active,
    view,
    setView,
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
    openSaved,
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
