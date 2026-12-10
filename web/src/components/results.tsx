import { ArrowRight, Download } from "lucide-react";
import type { ResearchData } from "@/lib/contracts";
import { METRICS, MODEL_NOTES, bestModels, formatMetric, leaderSummary } from "@/lib/research";
import { download } from "@/lib/session";
import GroupSwitch from "./group-switch";

export default function Results({
  data,
  groupId,
  onGroup,
  onExamples,
}: {
  data: ResearchData;
  groupId: string;
  onGroup: (id: string) => void;
  onExamples: (groupId: string) => void;
}) {
  const group = data.groups.find((g) => g.id === groupId) ?? data.groups[0];
  const best = bestModels(group);
  return (
    <section className="page results-page" aria-labelledby="results-title">
      <header className="page-intro">
        <h1 id="results-title">Kết quả trên tập validation</h1>
        <p>
          {group.n.toLocaleString("vi-VN")} câu hỏi trên{" "}
          {group.n_images.toLocaleString("vi-VN")} ảnh COCO, chấm tự động so
          với đáp án và lời giải thích tham chiếu của ViVQA-X.
        </p>
      </header>
      <GroupSwitch groups={data.groups} value={group.id} onChange={onGroup} />
      <p className="group-note">{group.note}</p>
      <p className="summary-line" aria-live="polite">{leaderSummary(group)}</p>
      <div className="metric-table" role="table" aria-label={`Chỉ số trung bình, ${group.title}`}>
        <div className="metric-row metric-head" role="row">
          <span role="columnheader">Mô hình</span>
          {METRICS.map((m) => (
            <span role="columnheader" key={m.key} title={m.name}>
              {m.label}
              <small>{m.name}</small>
            </span>
          ))}
        </div>
        {group.models.map((model) => (
          <div className="metric-row" role="row" key={model.id}>
            <span role="rowheader" className="metric-model">
              <strong>{model.label}</strong>
              <small>{MODEL_NOTES[model.id]}</small>
            </span>
            {METRICS.map((m) => {
              const top = best[m.key].includes(model.id);
              return (
                <span
                  role="cell"
                  key={m.key}
                  data-label={m.label}
                  className={top ? "metric-best" : undefined}
                >
                  {formatMetric(model.metrics[m.key])}
                  {top && <span className="sr-only"> (cao nhất)</span>}
                </span>
              );
            })}
          </div>
        ))}
      </div>
      <p className="table-foot">
        Thang 0–1, làm tròn 3 chữ số; số in đậm là cao nhất của cột. Chỉ số tự
        động không thay cho việc đọc lời giải thích bên cạnh ảnh. Hai nhóm thí
        nghiệm được báo cáo riêng, không gộp số.
      </p>
      <div className="page-actions">
        <button className="button primary" onClick={() => onExamples(group.id)}>
          Xem {data.sample.count} ví dụ của nhóm này
          <ArrowRight aria-hidden="true" />
        </button>
        <button
          className="button secondary"
          onClick={() =>
            download(
              JSON.stringify(data, null, 2),
              "application/json",
              "vqa-ket-qua-nghien-cuu.json",
            )
          }
        >
          <Download aria-hidden="true" />
          Tải dữ liệu kết quả
        </button>
      </div>
    </section>
  );
}
