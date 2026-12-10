import type { ModelResult } from "@/lib/contracts";
import { badScript } from "@/lib/session";

export default function ResultCard({
  result,
  compact = false,
}: {
  result: ModelResult;
  compact?: boolean;
}) {
  const invalidAnswer = badScript(result.answer ?? "");
  const invalidExplanation = badScript(result.explanation ?? "");
  return (
    <article className={compact ? "result-card compact" : "result-card"}>
      <div className="result-top">
        <span className="model-mark">{result.model.toUpperCase()}</span>
        <span>{result.label.split(" · ")[1] ?? result.label}</span>
        {typeof result.latency_seconds === "number" && (
          <small>
            {result.latency_seconds.toLocaleString("vi-VN", {
              maximumFractionDigits: 2,
            })}{" "}
            giây
          </small>
        )}
      </div>
      {result.status === "error" ? (
        <p className="error-text">{result.error}</p>
      ) : (
        <>
          <span className="answer-label">Đáp án</span>
          <p className={`answer ${invalidAnswer ? "error-text" : ""}`}>
            {invalidAnswer
              ? "Đáp án có lỗi ký tự"
              : result.answer || "Chưa có đáp án"}
          </p>
          <div className="explanation-block">
            <h3>Giải thích</h3>
            <p className={invalidExplanation ? "error-text" : "explanation"}>
              {invalidExplanation
                ? "Lời giải thích có lỗi ký tự. Xem đầu ra gốc bên dưới."
                : result.explanation || "Chưa có lời giải thích."}
            </p>
          </div>
          {result.format_valid === false && (
            <p className="notice-text">Đầu ra chưa đúng định dạng yêu cầu.</p>
          )}
          {(invalidAnswer || invalidExplanation) && (
            <p className="notice-text">
              Giữ nguyên kết quả gốc trong chi tiết, không tự sửa câu trả lời.
            </p>
          )}
          <details className="raw-detail">
            <summary>Đầu ra gốc</summary>
            <pre>{result.raw_output}</pre>
            {result.warning && <p className="muted">{result.warning}</p>}
            {result.scores && (
              <dl className="score-list">
                {Object.entries(result.scores).map(([key, value]) => (
                  <div key={key}>
                    <dt>{key}</dt>
                    <dd>{value.toFixed(4)}</dd>
                  </div>
                ))}
              </dl>
            )}
          </details>
        </>
      )}
    </article>
  );
}
