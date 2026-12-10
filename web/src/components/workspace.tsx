"use client";

import {
  ArrowDownToLine,
  ArrowUp,
  Check,
  Columns2,
  ImagePlus,
  Image as ImageIcon,
  MessageSquare,
  Plus,
  RefreshCw,
  X,
} from "lucide-react";
import { MODEL_IDS, MODEL_LABELS, type ModelId } from "@/lib/contracts";
import { gpuStatusView } from "@/lib/gpu-status";
import { canExport, download, exportHtml, exportJson } from "@/lib/session";
import { useWorkspace } from "@/lib/use-workspace";
import ResultCard from "./result-card";
import Research from "./research";

export default function Workspace() {
  const {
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
  } = useWorkspace();
  const gpu = gpuStatusView(health);
  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        Đến nội dung chính
      </a>
      <header className="app-header">
        <a href="/" className="brand" aria-label="VQA tiếng Việt, trang chính"
          onClick={(e) => {
            if (e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
            e.preventDefault();
            setView("chat");
          }}>
          <span className="brand-symbol">
            <Columns2 aria-hidden="true" />
          </span>
          <strong>Trợ lý thị giác<span>VQA tiếng Việt</span></strong>
        </a>
        <nav aria-label="Điều hướng chính">
          {(
            [
              ["chat", "Hỏi đáp ảnh"],
              ["research", "Nghiên cứu"],
              ["about", "Về dự án"],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              aria-current={view === key ? "page" : undefined}
              onClick={() => setView(key)}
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
            <small>{gpu.quotaLabel}{gpu.checkedAt ? ` · ${gpu.checkedAt}` : ""}</small>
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
        className={view === "chat" ? "workbench" : "document-view"}
      >
        {view === "research" &&
          (data ? (
            <Research data={data} onOpen={openSaved} />
          ) : (
            <div className="loading-panel">
              {loadError || (health && !health.research_available
                ? "Phiên này chưa có bộ kết quả nghiên cứu."
                : "Đang tải kết quả nghiên cứu…")}
            </div>
          ))}
        {view === "about" && (
          <section className="about-page">
            <p className="eyebrow">Vietnamese VQA Explanation</p>
            <h1>Hỏi về ảnh, hiểu thêm qua lời giải thích</h1>
            <p>
              Hệ thống trả lời câu hỏi tiếng Việt từ một bức ảnh, kèm lời giải
              thích. Dự án so sánh mô hình Qwen2.5-VL-3B-Instruct gốc với các
              phiên bản tinh chỉnh trên ViVQA-X.
            </p>
            <h2>Năm cấu hình, một nơi đối chiếu</h2>
            <dl className="model-guide">
              {MODEL_IDS.map((id) => (
                <div key={id}>
                  <dt>{MODEL_LABELS[id]}</dt>
                  <dd>
                    {
                      {
                        m0: "Mô hình gốc, chưa tinh chỉnh cho dữ liệu dự án.",
                        m1: "Tinh chỉnh có giám sát với đáp án và lời giải thích tiếng Việt.",
                        m2: "Tinh chỉnh tiếp với các phản hồi được chọn.",
                        m3: "Tối ưu theo cặp phản hồi ưu tiên bằng DPO.",
                        m4: "Thử nghiệm DPO kết hợp loss duy trì đáp án; chưa có test xác nhận.",
                      }[id]
                    }
                  </dd>
                </div>
              ))}
            </dl>
            <h2>Cách sử dụng</h2>
            <p>
              Tải JPEG/PNG, chọn mô hình rồi đặt câu hỏi cụ thể. Mỗi lượt hỏi
              dựa trên ảnh và câu hỏi hiện tại; lịch sử hiển thị không được đưa
              vào ngữ cảnh mô hình. Khi GPU chưa kết nối, bạn có thể xem và so
              sánh những kết quả đã lưu.
            </p>
            <h2>Giới hạn cần biết</h2>
            <p>
              Mô hình có thể trả lời sai hoặc giải thích không khớp ảnh. Hệ
              thống chưa nhận diện vùng ảnh, không xác minh sự thật và không
              dùng cho quyết định y tế hay an toàn. Ảnh xem trước trong ví dụ
              không dùng làm đầu vào suy luận mới.
            </p>
            <p className="muted">
              Hội thoại và ảnh tải lên chỉ giữ trong bộ nhớ phiên trình duyệt;
              tải lại trang sẽ xóa lịch sử. Có thể xuất JSON hoặc HTML trước khi
              đóng trang.
            </p>
          </section>
        )}
        {view === "chat" && (
          <>
            <section className="chat-panel" aria-labelledby="chat-title">
              <div className="panel-heading">
                <div>
                  <MessageSquare aria-hidden="true" />
                  <h1 id="chat-title">Hỏi đáp ảnh</h1>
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
                    <h2>{session?.image ? "Đặt câu hỏi về ảnh này" : "Chọn ảnh để bắt đầu"}</h2>
                    {health && !health.ready && data ? (
                      <button className="saved-link" onClick={() => setView("research")}>
                        Khám phá kết quả đã lưu
                      </button>
                    ) : null}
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
                        <small>
                          {turn.source === "saved"
                            ? "Câu hỏi trong bộ validation"
                            : "Bạn"}
                        </small>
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
                              ? "Kết quả đã lưu"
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
                    : gpu.canInfer ? "Enter để gửi · Shift + Enter để xuống dòng"
                    : gpu.detail}
                  {!readingImage && !gpu.canInfer && (
                    <span className="status-meta">{gpu.quotaLabel}{gpu.checkedAt ? ` · Kiểm tra ${gpu.checkedAt}` : ""}</span>
                  )}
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
                            ? "Ảnh ví dụ · chỉ xem trước"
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
                      {session.savedCase && session.image.preview && (
                        <div className="reference-block">
                          <span className="eyebrow">
                            Tham chiếu của bộ dữ liệu
                          </span>
                          <h3>{session.savedCase.reference_answer}</h3>
                          <p>{session.savedCase.reference_explanations[0]}</p>
                        </div>
                      )}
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
                  {last?.source === "live" && comparable && missingModels.length > 0 && (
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
                  {comparable && last?.source === "live" && missingModels.length > 0 && !gpu.canInfer &&
                    <p className="muted small">{gpu.detail}</p>}
                  {!comparable && (
                    <p className="muted small">
                      {session?.draft.trim()
                        ? "Gửi câu hỏi đang nhập trước khi đối chiếu."
                        : session?.image?.sha256 !== last?.image.sha256
                          ? "Gửi ảnh mới trước khi đối chiếu."
                          : "Mở một ví dụ hoặc gửi câu hỏi để bắt đầu."}
                    </p>
                  )}
                  {comparable && last && (
                    <>
                      <div className="compare-question">
                        <small>
                          {last.source === "saved"
                            ? "Kết quả validation đã lưu"
                            : "Ảnh và câu hỏi vừa gửi"}
                        </small>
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
