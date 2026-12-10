"use client";

import {
  ArrowDownToLine,
  ArrowUp,
  Check,
  Columns2,
  ImagePlus,
  Image as ImageIcon,
  History,
  MessageSquare,
  Plus,
  RefreshCw,
  ScanEye,
  X,
} from "lucide-react";
import { MODEL_IDS, MODEL_LABELS, type ModelId } from "@/lib/contracts";
import { gpuStatusView } from "@/lib/gpu-status";
import { canExport, download, exportHtml, exportJson } from "@/lib/session";
import { useWorkspace } from "@/lib/use-workspace";
import type { View } from "@/lib/research";
import Examples from "./examples";
import Method from "./method";
import ResultCard from "./result-card";
import Results from "./results";

const NAV: [View, string][] = [
  ["results", "Kết quả"],
  ["examples", "Ví dụ"],
  ["ask", "Hỏi ảnh mới"],
  ["method", "Phương pháp"],
];

export default function Workspace() {
  const {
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
  } = useWorkspace();
  const gpu = gpuStatusView(health);
  const view = route?.view;
  const groupId = route?.group && data?.groups.some((g) => g.id === route.group)
    ? route.group : data?.groups[0]?.id;
  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Đến nội dung chính
      </a>
      <header className="app-header">
        <a href="#ket-qua" className="brand" aria-label="Hỏi đáp ảnh tiếng Việt, trang kết quả"
          onClick={(e) => {
            if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
            e.preventDefault();
            navigate({ view: "results" });
          }}>
          <span className="brand-symbol">
            <ScanEye aria-hidden="true" />
          </span>
          <strong>Hỏi đáp ảnh tiếng Việt<span>VQA có lời giải thích</span></strong>
        </a>
        <nav aria-label="Điều hướng chính">
          {NAV.map(([key, label]) => (
            <button
              key={key}
              aria-current={view === key ? "page" : undefined}
              onClick={() => navigate({ view: key, group: key === "results" || key === "examples" ? groupId : undefined })}
            >
              {label}
            </button>
          ))}
        </nav>
        <button
          type="button"
          className={`connection status-${gpu.tone}`}
          title={`${gpu.detail} ${gpu.quotaLabel}`}
          aria-label={`Trạng thái GPU: ${gpu.label}. ${gpu.detail} ${gpu.quotaLabel}`}
          onClick={() => void load()}
        >
          <i aria-hidden="true" />
          <span className="connection-copy">
            <strong>{gpu.label}</strong>
            <small>
              {[gpu.quotaLabel, gpu.checkedAt && `Kiểm tra lúc ${gpu.checkedAt}`]
                .filter(Boolean).join(" · ")}
            </small>
          </span>
        </button>
      </header>
      {loadError && (
        <div className="load-alert" role="alert">
          {loadError}
          <button onClick={() => void load()}>
            <RefreshCw aria-hidden="true" />
            Thử kết nối lại
          </button>
        </div>
      )}
      <main
        id="main-content"
        className={view === "ask" ? "workbench" : "document-view"}
      >
        {!view && <div className="loading-panel">Đang kết nối dịch vụ…</div>}
        {(view === "results" || view === "examples") && (
          data && groupId ? (
            view === "results" ? (
              <Results
                data={data}
                groupId={groupId}
                onGroup={(id) => navigate({ view: "results", group: id })}
                onExamples={(id) => navigate({ view: "examples", group: id })}
              />
            ) : (
              <Examples
                data={data}
                groupId={groupId}
                questionId={route?.question}
                onRoute={(id, question) => navigate({ view: "examples", group: id, question })}
              />
            )
          ) : (
            <div className="loading-panel">
              {loadError || (health && !health.research_available
                ? "Phiên này chưa có bộ kết quả đã lưu. Mở trang Hỏi ảnh mới nếu GPU đã sẵn sàng."
                : "Đang tải kết quả đã lưu…")}
            </div>
          )
        )}
        {view === "method" && <Method data={data} />}
        {view === "ask" && (
          <>
            <section className="chat-panel" aria-labelledby="chat-title">
              <div className="panel-heading">
                <div>
                  <MessageSquare aria-hidden="true" />
                  <h1 id="chat-title">Hỏi ảnh mới</h1>
                </div>
                <button
                  className="icon-button"
                  onClick={() => addSession()}
                  title="Cuộc trò chuyện mới"
                  aria-label="Cuộc trò chuyện mới"
                >
                  <Plus />
                </button>
              </div>
              <div className="chat-toolbar">
                {sessions.length > 1 && <label className="session-picker">
                  <span className="sr-only">Lịch sử cuộc trò chuyện</span>
                  <select
                    value={active}
                    onChange={(e) => chooseSession(e.target.value)}
                  >
                    {sessions.map((s) => (
                      <option key={s.id} value={s.id}>
                        {s.title}
                      </option>
                    ))}
                  </select>
                </label>}
                <label className="model-picker">
                  <span className="sr-only">Mô hình trả lời</span>
                  <select
                    value={model}
                    disabled={busy}
                    onChange={(e) => setModel(e.target.value as ModelId)}
                  >
                    {MODEL_IDS.map((id) => (
                      <option value={id} key={id}>
                        {MODEL_LABELS[id]}
                      </option>
                    ))}
                  </select>
                </label>
              </div>
              <div
                className="thread"
                aria-label="Nội dung hội thoại"
                aria-busy={busy}
              >
                {!session?.turns.length && (
                  <div className="empty-chat">
                    <MessageSquare aria-hidden="true" />
                    <h2>
                      {!gpu.canInfer ? "Cần GPU để hỏi ảnh mới"
                        : session?.image ? "Đặt câu hỏi về ảnh này" : "Chọn ảnh để bắt đầu"}
                    </h2>
                    <p>
                      {gpu.canInfer
                        ? "Mỗi câu được trả lời trực tiếp trên GPU. Đây không phải kết quả thí nghiệm đã lưu."
                        : gpu.detail}
                    </p>
                    {!gpu.canInfer && data ? (
                      <button className="saved-link" onClick={() => navigate({ view: "examples", group: groupId })}>
                        Xem ví dụ đã lưu
                      </button>
                    ) : null}
                    {history.length > 0 && (
                      <section className="history" aria-labelledby="history-title">
                        <div className="history-head">
                          <h3 id="history-title"><History aria-hidden="true" /> Lượt hỏi gần đây</h3>
                          <button className="text-button" onClick={() => void forgetHistory()}>
                            Xóa lịch sử
                          </button>
                        </div>
                        <ul>
                          {history.map((entry) => (
                            <li key={entry.id}>
                              <button onClick={() => openHistory(entry)}>
                                <img src={entry.image.thumbnail} alt="" />
                                <span>
                                  <strong>{entry.question}</strong>
                                  <small>
                                    {entry.models.map((m) => MODEL_LABELS[m].split(" · ")[0]).join(", ")}
                                    {" · "}
                                    {new Date(entry.saved_at).toLocaleString("vi-VN")}
                                  </small>
                                </span>
                              </button>
                            </li>
                          ))}
                        </ul>
                        <p className="history-note">
                          Lịch sử chỉ lưu trên trình duyệt này, gồm ảnh thu nhỏ và kết quả; muốn hỏi lại cần tải ảnh gốc.
                        </p>
                      </section>
                    )}
                    {historyError && <p className="history-note" role="status">{historyError}</p>}
                  </div>
                )}
                {session?.turns.map((turn) => (
                  <div className="turn" key={turn.id}>
                    <div className="user-message">
                      <img
                        src={turn.image.src}
                        alt={`Ảnh cho câu hỏi: ${turn.question}`}
                      />
                      <div>
                        <small>Bạn</small>
                        <p>{turn.question}</p>
                      </div>
                    </div>
                    {turn.status === "pending" ? (
                      <div className="pending" role="status">
                        <span className="spinner" />
                        Đang đọc ảnh và tạo lời giải thích…
                      </div>
                    ) : turn.status === "error" ? (
                      <div className="turn-error" role="alert">
                        <p>{turn.error}</p>
                        <button
                          className="button secondary"
                          disabled={busy || readingImage || !gpu.canInfer}
                          onClick={() => void predict(turn)}
                        >
                          <RefreshCw aria-hidden="true" />
                          Thử lại câu này
                        </button>
                      </div>
                    ) : (
                      <>
                        <ResultCard
                          result={
                            turn.results.find(
                              (r) => r.model === turn.models[0],
                            ) ?? turn.results[0]
                          }
                        />
                        <div className="turn-footer">
                          <span>
                            {turn.source === "saved"
                              ? typeof turn.metadata?.saved_at === "string"
                                ? `Kết quả đã lưu lúc ${new Date(turn.metadata.saved_at).toLocaleString("vi-VN")}`
                                : "Kết quả đã lưu"
                              : Array.isArray(turn.metadata?.requests)
                                  && (turn.metadata.requests.at(-1) as { cached?: boolean } | undefined)?.cached
                                ? "Suy luận trực tiếp · máy chủ trả lại kết quả đã chạy cho cùng ảnh và câu hỏi"
                                : "Suy luận trực tiếp"}
                          </span>
                          <details>
                            <summary>Thông tin lượt hỏi</summary>
                            <pre>
                              {JSON.stringify(
                                {
                                  image_sha256: turn.image.sha256,
                                  source: turn.source,
                                  ...turn.metadata,
                                },
                                null,
                                2,
                              )}
                            </pre>
                          </details>
                        </div>
                      </>
                    )}
                  </div>
                ))}
                <div ref={threadEnd} />
              </div>
              <div className="composer-area">
                {inputError && (
                  <p className="input-error" id="input-error" role="alert">
                    {inputError}
                  </p>
                )}
                <form
                  className="composer"
                  onDragOver={(e) => {
                    if (e.dataTransfer.types.includes("Files")) e.preventDefault();
                  }}
                  onDrop={(e) => {
                    if (!e.dataTransfer.files.length) return;
                    e.preventDefault();
                    void attachFiles(e.dataTransfer.files);
                  }}
                  onPaste={(e) => {
                    if (!e.clipboardData.files.length) return;
                    e.preventDefault();
                    void attachFiles(e.clipboardData.files);
                  }}
                  onSubmit={(e) => {
                    e.preventDefault();
                    send();
                  }}
                >
                  {session?.image && !session.image.preview && (
                    <div className="attachment-chip">
                      <img src={session.image.src} alt="" />
                      <span>{session.image.name}</span>
                      <button type="button" aria-label="Bỏ ảnh đang chọn" disabled={busy}
                        onClick={() => update(session.id, (s) => ({ ...s, image: undefined }))}>
                        <X aria-hidden="true" />
                      </button>
                    </div>
                  )}
                  <div className="composer-row">
                    <button className="icon-button" type="button" disabled={busy}
                      aria-label="Tải ảnh lên" title="Đính kèm ảnh JPEG hoặc PNG"
                      onClick={() => file.current?.click()}>
                      <ImagePlus aria-hidden="true" />
                    </button>
                    <label htmlFor="question" className="sr-only">
                      Câu hỏi về ảnh
                    </label>
                    <textarea
                      id="question"
                      rows={1}
                      ref={textarea}
                      value={session?.draft ?? ""}
                      maxLength={500}
                      disabled={busy}
                      aria-describedby={
                        inputError ? "input-error" : "composer-hint"
                      }
                      placeholder={
                        session?.image?.preview
                          ? "Tải ảnh gốc để hỏi một câu mới…"
                          : "Hỏi một câu về bức ảnh…"
                      }
                      onChange={(e) => {
                        if (session)
                          update(session.id, (s) => ({
                            ...s,
                            draft: e.target.value,
                          }));
                      }}
                      onKeyDown={(e) => {
                        if (
                          e.key === "Enter" &&
                          !e.shiftKey &&
                          !e.nativeEvent.isComposing
                        ) {
                          e.preventDefault();
                          send();
                        }
                      }}
                    />
                    {busy ? (
                      <button
                        type="button"
                        className="button secondary"
                        onClick={cancelWaiting}
                      >
                        Dừng chờ
                      </button>
                    ) : (
                      <button
                        className="send-button"
                        type="submit"
                        aria-label="Gửi câu hỏi"
                        disabled={!canSend}
                      >
                        <ArrowUp />
                      </button>
                    )}
                  </div>
                </form>
                <p id="composer-hint" className="composer-hint" role="status">
                  {readingImage ? "Đang đọc ảnh mới…"
                    : gpu.canInfer ? "Enter để gửi, Shift + Enter để xuống dòng"
                    : "Chưa gửi được câu hỏi khi chưa có GPU."}
                  {(session?.draft.length ?? 0) >= 450 && <span> · {session?.draft.length}/500</span>}
                </p>
              </div>
            </section>
            <aside
              className="context-panel"
              aria-label="Ảnh và đối chiếu mô hình"
            >
              <div
                className="context-tabs"
                role="tablist"
                aria-label="Nội dung bên phải"
                onKeyDown={(event) => {
                  if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
                  event.preventDefault();
                  const next = event.key === "Home" ? "image" : event.key === "End" ? "compare"
                    : rightTab === "image" ? "compare" : "image";
                  setRightTab(next);
                  document.getElementById(`${next}-tab`)?.focus();
                }}
              >
                <button
                  role="tab"
                  aria-selected={rightTab === "image"}
                  tabIndex={rightTab === "image" ? 0 : -1}
                  id="image-tab"
                  aria-controls="image-panel"
                  onClick={() => setRightTab("image")}
                >
                  <ImageIcon aria-hidden="true" />
                  Ảnh đang xem
                </button>
                <button
                  role="tab"
                  aria-selected={rightTab === "compare"}
                  tabIndex={rightTab === "compare" ? 0 : -1}
                  id="compare-tab"
                  aria-controls="compare-panel"
                  onClick={() => setRightTab("compare")}
                >
                  <Columns2 aria-hidden="true" />
                  Đối chiếu
                </button>
              </div>
              {rightTab === "image" ? (
                <div
                  role="tabpanel"
                  id="image-panel"
                  key={`${session?.id}:${session?.image?.sha256}`}
                  aria-labelledby="image-tab"
                  className="image-tab-body"
                >
                  {readingImage ? (
                    <p className="muted">Đang đọc ảnh mới…</p>
                  ) : session?.image ? (
                    <>
                      <div className="image-caption">
                        <span>
                          {session.image.preview
                            ? "Ảnh thu nhỏ · chỉ xem trước"
                            : "Ảnh gốc đã chọn"}
                        </span>
                        {!busy && (
                          <button onClick={() => file.current?.click()}>
                            Đổi ảnh
                          </button>
                        )}
                      </div>
                      <div className="image-stage">
                        <img src={session.image.src} alt={session.image.name} />
                      </div>
                      <details className="image-details">
                        <summary>Thông tin ảnh</summary>
                        <p>{session.image.name}</p>
                        <code>SHA-256 {session.image.sha256}</code>
                        <p>
                          {session.image.preview
                            ? "Ảnh thu nhỏ chỉ để xem. Tải tệp gốc để hỏi câu mới."
                            : "Ảnh gốc được giữ nguyên khi gửi đến dịch vụ; không dùng thumbnail để suy luận."}
                        </p>
                      </details>
                    </>
                  ) : (
                    <button className="image-placeholder" disabled={busy}
                      onClick={() => file.current?.click()}>
                      <ImagePlus aria-hidden="true" />
                      <strong>Chọn ảnh</strong>
                      <span>JPG hoặc PNG, tối đa 6 MB</span>
                    </button>
                  )}
                </div>
              ) : (
                <div
                  role="tabpanel"
                  id="compare-panel"
                  aria-labelledby="compare-tab"
                  className="compare-tab-body"
                >
                  <div className="compare-heading">
                    <h2>Cùng ảnh, cùng câu hỏi</h2>
                    <p>
                      Đặt các đáp án và lời giải thích cạnh nhau để đối chiếu.
                    </p>
                  </div>
                  <fieldset className="model-options" disabled={busy || readingImage}>
                    <legend>Mô hình đối chiếu</legend>
                    {available.map((id) => (
                      <label key={id}>
                        <input
                          type="checkbox"
                          checked={selected.includes(id)}
                          onChange={(e) =>
                            setSelected((old) =>
                              e.target.checked
                                ? [...old, id]
                                : old.filter((k) => k !== id),
                            )
                          }
                        />
                        <span>
                          <Check aria-hidden="true" />
                          {MODEL_LABELS[id]}
                        </span>
                      </label>
                    ))}
                  </fieldset>
                  {comparable && missingModels.length > 0 && (
                    <button
                      className="button primary compare-button"
                      disabled={!gpu.canInfer || busy || readingImage}
                      onClick={compare}
                    >
                      <Columns2 aria-hidden="true" />
                      {busy ? "Đang đối chiếu…" : "Chạy đối chiếu"}
                    </button>
                  )}
                  {comparable && compareError && <p className="input-error" role="alert">{compareError}</p>}
                  {comparable && !chosen.length && <p className="muted small">Chọn mô hình để xem kết quả.</p>}
                  {comparable && missingModels.length > 0 && !gpu.canInfer &&
                    <p className="muted small">{gpu.detail}</p>}
                  {!comparable && (
                    <p className="muted small">
                      {session?.draft.trim()
                        ? "Gửi câu hỏi đang nhập trước khi đối chiếu."
                        : session?.image?.sha256 !== last?.image.sha256
                          ? "Gửi ảnh mới trước khi đối chiếu."
                          : "Gửi một câu hỏi để bắt đầu đối chiếu."}
                    </p>
                  )}
                  {comparable && last && (
                    <>
                      <div className="compare-question">
                        <small>Ảnh và câu hỏi vừa gửi</small>
                        <p>{last.question}</p>
                      </div>
                      <div className="comparison-results">
                        {last.results
                          .filter((r) => chosen.includes(r.model))
                          .map((r) => (
                            <ResultCard key={r.model} result={r} compact />
                          ))}
                      </div>
                    </>
                  )}
                </div>
              )}
              <div className="context-footer">
                <span>Lưu cuộc trò chuyện</span>
                <button
                  disabled={!session || busy || !canExport(session)}
                  onClick={() =>
                    session &&
                    download(
                      exportJson(session),
                      "application/json",
                      "vqa-hoi-dap.json",
                    )
                  }
                >
                  <ArrowDownToLine aria-hidden="true" />
                  JSON
                </button>
                <button
                  disabled={!session || busy || !canExport(session)}
                  onClick={() =>
                    session &&
                    download(
                      exportHtml(session),
                      "text/html",
                      "vqa-hoi-dap.html",
                    )
                  }
                >
                  <ArrowDownToLine aria-hidden="true" />
                  HTML
                </button>
              </div>
            </aside>
          </>
        )}
      </main>
      <input
        hidden
        type="file"
        ref={file}
        accept="image/jpeg,image/png"
        aria-label="Tệp ảnh JPEG hoặc PNG"
        onChange={(e) => {
          if (e.target.files) void attachFiles(e.target.files);
          e.target.value = "";
        }}
      />
    </div>
  );
}
