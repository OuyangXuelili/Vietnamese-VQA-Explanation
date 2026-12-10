import { useState } from "react";
import { ChevronLeft, ChevronRight, Link2 } from "lucide-react";
import type { ResearchData } from "@/lib/contracts";
import { METRICS, caseFilters, formatMetric, matches, routeHash } from "@/lib/research";
import { badScript } from "@/lib/session";
import GroupSwitch from "./group-switch";

export default function Examples({
  data,
  groupId,
  questionId,
  onRoute,
}: {
  data: ResearchData;
  groupId: string;
  questionId?: string;
  onRoute: (groupId: string, questionId?: string) => void;
}) {
  const group = data.groups.find((g) => g.id === groupId) ?? data.groups[0];
  const filters = caseFilters(group);
  const [filterId, setFilterId] = useState("all");
  const [showReference, setShowReference] = useState(true);
  const [copied, setCopied] = useState(false);
  const filter = filters.find((f) => f.id === filterId) ?? filters[0];
  const cases = group.cases.filter(filter.test);
  const index = Math.max(0, cases.findIndex((c) => c.question_id === questionId));
  const item = cases[index];
  const go = (next: number) => {
    const target = cases[next];
    if (target) onRoute(group.id, target.question_id);
    setCopied(false);
  };
  async function copyLink() {
    if (!item) return;
    const url = `${location.origin}${location.pathname}${routeHash({
      view: "examples", group: group.id, question: item.question_id,
    })}`;
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
    } catch {
      window.prompt("Sao chép liên kết ví dụ", url);
    }
  }
  return (
    <section className="page examples-page" aria-labelledby="examples-title">
      <header className="page-intro">
        <h1 id="examples-title">Ví dụ từng câu hỏi</h1>
        <p>
          {data.sample.count} câu chọn ngẫu nhiên (seed {data.sample.seed}) từ
          tập validation. Đây là đầu ra đã lưu của lần đánh giá, không chạy
          suy luận mới.
        </p>
      </header>
      <GroupSwitch
        groups={data.groups}
        value={group.id}
        onChange={(id) => {
          setFilterId("all");
          onRoute(id);
        }}
      />
      <div className="example-toolbar">
        <label className="filter-field">
          <span>Lọc theo kết quả khớp đáp án</span>
          <select
            value={filter.id}
            onChange={(e) => {
              setFilterId(e.target.value);
              const next = filters.find((f) => f.id === e.target.value);
              const first = next && group.cases.find(next.test);
              onRoute(group.id, first?.question_id);
            }}
          >
            {filters.map((f) => (
              <option key={f.id} value={f.id}>
                {f.label} ({group.cases.filter(f.test).length})
              </option>
            ))}
          </select>
        </label>
        {item && (
          <nav className="case-nav" aria-label="Chuyển ví dụ">
            <button
              className="icon-button"
              aria-label="Ví dụ trước"
              disabled={index === 0}
              onClick={() => go(index - 1)}
            >
              <ChevronLeft aria-hidden="true" />
            </button>
            <label className="case-jump">
              <span className="sr-only">Chọn ví dụ</span>
              <select
                value={item.question_id}
                onChange={(e) => onRoute(group.id, e.target.value)}
              >
                {cases.map((c, i) => (
                  <option key={c.question_id} value={c.question_id}>
                    {i + 1}/{cases.length}: {c.question}
                  </option>
                ))}
              </select>
            </label>
            <button
              className="icon-button"
              aria-label="Ví dụ sau"
              disabled={index >= cases.length - 1}
              onClick={() => go(index + 1)}
            >
              <ChevronRight aria-hidden="true" />
            </button>
          </nav>
        )}
      </div>
      <p className="em-note">
        &quot;Khớp đáp án&quot; là trùng khớp chính xác (EM) sau khi bỏ dấu câu và chữ hoa;
        câu trả lời đúng nghĩa nhưng khác từ, ví dụ &quot;có&quot; và &quot;đúng&quot;, vẫn tính là không khớp.
      </p>
      {!item ? (
        <p className="empty-filter">
          Không có ví dụ nào khớp bộ lọc này. Chọn bộ lọc khác để xem tiếp.
        </p>
      ) : (
        <article className="case" aria-labelledby="case-question">
          <div className="case-head">
            <figure className="case-image">
              <img src={item.image} alt={`Ảnh của câu hỏi: ${item.question}`} />
              <figcaption>Ảnh COCO {item.image_id}, bản thu nhỏ để xem</figcaption>
            </figure>
            <div className="case-question">
              <p className="case-count">
                Câu {index + 1} trong {cases.length}
                {filter.id !== "all" ? ` (bộ lọc: ${filter.label})` : ""}
              </p>
              <h2 id="case-question">{item.question}</h2>
              <div className="case-actions">
                <button
                  type="button"
                  className="button secondary"
                  aria-pressed={!showReference}
                  onClick={() => setShowReference((v) => !v)}
                >
                  {showReference ? "Ẩn tham chiếu" : "Hiện tham chiếu"}
                </button>
                <button type="button" className="button secondary" onClick={() => void copyLink()}>
                  <Link2 aria-hidden="true" />
                  {copied ? "Đã sao chép liên kết" : "Sao chép liên kết"}
                </button>
              </div>
            </div>
          </div>
          <div
            className="sheet"
            style={{ ["--columns" as string]: group.models.length + (showReference ? 1 : 0) }}
          >
            <div className="sheet-col sheet-labels" aria-hidden="true">
              <span />
              <span>Đáp án</span>
              <span>Giải thích</span>
              <span>Điểm</span>
            </div>
            {showReference && (
              <section className="sheet-col sheet-reference" aria-label="Tham chiếu của bộ dữ liệu">
                <h3>Tham chiếu</h3>
                <div className="sheet-cell">
                  <span className="cell-label">Đáp án</span>
                  <p className="sheet-answer">{item.reference_answer}</p>
                </div>
                <div className="sheet-cell">
                  <span className="cell-label">Giải thích</span>
                  <ul className="reference-list">
                    {item.reference_explanations.map((text, i) => (
                      <li key={i}>{text}</li>
                    ))}
                  </ul>
                </div>
                <div className="sheet-cell sheet-scores">
                  <span className="cell-label">Điểm</span>
                  <p className="muted">
                    {item.reference_explanations.length} lời giải thích của
                    người gán nhãn
                  </p>
                </div>
              </section>
            )}
            {group.models.map((model) => {
              const out = item.outputs[model.id];
              const hit = matches(item, model.id);
              const brokenAnswer = badScript(out?.answer ?? "");
              const brokenExplanation = badScript(out?.explanation ?? "");
              return (
                <section className="sheet-col" key={model.id} aria-label={model.label}>
                  <h3>
                    {model.label}
                    {hit !== undefined && (
                      <span className={hit ? "match yes" : "match no"}
                        title="Trùng khớp chính xác (EM) với đáp án tham chiếu">
                        {hit ? "Khớp đáp án" : "Không khớp"}
                      </span>
                    )}
                  </h3>
                  {!out ? (
                    <p className="sheet-cell muted">Không có đầu ra cho câu này.</p>
                  ) : (
                    <>
                      <div className="sheet-cell">
                        <span className="cell-label">Đáp án</span>
                        <p className={brokenAnswer ? "sheet-answer error-text" : "sheet-answer"}>
                          {brokenAnswer ? "Đáp án có lỗi ký tự" : out.answer || "Không có đáp án"}
                        </p>
                      </div>
                      <div className="sheet-cell">
                        <span className="cell-label">Giải thích</span>
                        <p className={brokenExplanation ? "error-text" : undefined}>
                          {brokenExplanation
                            ? "Lời giải thích có lỗi ký tự; xem đầu ra gốc."
                            : out.explanation || "Không có lời giải thích."}
                        </p>
                        {out.format_valid === false && (
                          <p className="notice-text">Đầu ra chưa đúng định dạng yêu cầu.</p>
                        )}
                        <details className="raw-detail">
                          <summary>Đầu ra gốc</summary>
                          <pre>{out.raw_output}</pre>
                        </details>
                      </div>
                      <div className="sheet-cell sheet-scores">
                        <span className="cell-label">Điểm</span>
                        <dl>
                          {METRICS.map((m) => (
                            <div key={m.key} title={m.name}>
                              <dt>{m.label}</dt>
                              <dd>{formatMetric(out.scores?.[m.key], m.key === "exact_match" ? 0 : 3)}</dd>
                            </div>
                          ))}
                        </dl>
                      </div>
                    </>
                  )}
                </section>
              );
            })}
          </div>
        </article>
      )}
    </section>
  );
}
