import { ArrowRight, Download } from "lucide-react";
import type { ResearchData } from "@/lib/contracts";
import {
  METRICS, MODEL_NOTES, bestModels, formatMetric, groupNote, leaderSummary,
} from "@/lib/research";
import { download } from "@/lib/session";
import FinalResults from "./final-results";
import GroupSwitch from "./group-switch";
import FINAL from "@/lib/final-results.json";

const scale100 = (value: number | undefined) =>
  typeof value === "number" ? value * 100 : value;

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
        <h1 id="results-title">Kết quả nghiên cứu</h1>
        <p>
          Kết quả cuối lấy trên tập kiểm tra và từ đánh giá của người chấm. Phần tập validation ở
          cuối trang là nơi chọn checkpoint và cấu hình, nên không dùng để kết luận.
        </p>
      </header>
      <FinalResults />
      <section className="result-block" aria-labelledby="validation-title">
        <h2 id="validation-title">Tập validation · dùng để chọn cấu hình</h2>
        <p className="block-intro">
          {group.n.toLocaleString("vi-VN")} câu hỏi trên{" "}
          {group.n_images.toLocaleString("vi-VN")} ảnh COCO, chấm tự động so với đáp án và lời
          giải thích tham chiếu của ViVQA-X. Chọn nhóm thí nghiệm để xem bảng tương ứng.
        </p>
        <GroupSwitch groups={data.groups} value={group.id} onChange={onGroup} />
        <p className="group-note">{groupNote(group)}</p>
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
                    {formatMetric(scale100(model.metrics[m.key]), 2)}
                    {top && <span className="sr-only"> (cao nhất)</span>}
                  </span>
                );
              })}
            </div>
          ))}
        </div>
        <p className="table-foot">
          Thang 0–100, làm tròn 2 chữ số thập phân; số in đậm là giá trị cao nhất mỗi
          cột. Chỉ số tự động không thay thế việc đọc lời giải thích bên cạnh ảnh. Hai
          nhóm thí nghiệm được báo cáo riêng, không gộp số.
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
                JSON.stringify({ ...data, final_results: FINAL }, null, 2),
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
    </section>
  );
}
