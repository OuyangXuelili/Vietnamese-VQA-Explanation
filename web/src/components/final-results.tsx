import FINAL from "@/lib/final-results.json";

/**
 * Kết quả cuối: tập kiểm tra và đánh giá của người chấm.
 * Số liệu đọc từ final-results.json, do scripts/package_final_results.py tính lại từ
 * các tệp đã khóa (kèm SHA-256 nguồn); không gõ tay số vào giao diện.
 */
const TEST_METRICS = [
  { key: "exact_match", label: "EM", name: "Khớp chính xác đáp án" },
  { key: "token_f1", label: "Token F1", name: "Trùng từ với đáp án" },
  { key: "rouge_l", label: "ROUGE-L", name: "Trùng chuỗi với lời giải thích" },
  { key: "bertscore_f1", label: "BERTScore", name: "Gần nghĩa với lời giải thích" },
] as const;

const HUMAN_COLUMNS = [
  { key: "correct", label: "Đáp án đúng", name: "Trên 200 phản hồi", higher: true },
  { key: "mean_support", label: "Mức hỗ trợ", name: "TB, thang 0–2", higher: true },
  { key: "correct_and_support2", label: "Đúng, hỗ trợ đủ", name: "Đúng và mức 2", higher: true },
  { key: "unsupported_yes", label: "Thiếu căn cứ", name: "Càng ít càng tốt", higher: false },
] as const;

const CONTRAST_COLUMNS = [
  { key: "correct_rate", label: "Đáp án đúng", name: "Điểm phần trăm", percent: true },
  { key: "support", label: "Mức hỗ trợ", name: "Điểm, thang 0–2", percent: false },
  { key: "unsupported_yes_rate", label: "Thiếu căn cứ", name: "Điểm phần trăm", percent: true },
] as const;

const MODEL_NOTES: Record<string, string> = {
  M0: "Mô hình gốc, chưa tinh chỉnh",
  M1: "SFT trên ViVQA-X",
  M2: "Từ M1, SFT trên câu trả lời được chọn",
  M3: "Từ M1, DPO trên cặp ưu tiên",
};

const vi = (value: number, digits: number, sign = false) => {
  const text = new Intl.NumberFormat("vi-VN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  }).format(Number(value.toFixed(digits)) || 0);
  return sign && value > 0 ? `+${text}` : text.replace("-", "−");
};
const count = (value: number) => value.toLocaleString("vi-VN");

function best<T>(rows: T[], value: (row: T) => number, higher = true): Set<T> {
  const top = Math.max(...rows.map((r) => (higher ? value(r) : -value(r))));
  return new Set(rows.filter((r) => (higher ? value(r) : -value(r)) === top));
}

function contrastParts(delta: number, ci: number[], percent: boolean) {
  const scale = percent ? 100 : 1;
  const digits = percent ? 1 : 3;
  const f = (v: number) => vi(v * scale, digits, true);
  return { delta: f(delta), ci: `[${f(ci[0])}; ${f(ci[1])}]` };
}

export default function FinalResults() {
  const { test, human, pairs } = FINAL;
  const kappa = human.agreement;
  const pairShare = (100 * pairs.chosen) / pairs.n;
  return (
    <>
      <section className="result-block" aria-labelledby="final-test-title">
        <h2 id="final-test-title">Tập kiểm tra · chỉ số tự động</h2>
        <p className="block-intro">
          {count(test.n_questions)} câu hỏi trên {count(test.n_images)} ảnh, không dùng khi chọn
          cấu hình. Thang 0–100. M2 và M3 là trung bình ± độ lệch chuẩn qua ba seed (42, 43, 44).
        </p>
        <p className="summary-line">
          SFT (M1) tạo bước tăng lớn nhất so với M0. DPO (M3) tăng ROUGE-L và BERTScore so với M2
          nhưng giảm EM, và vẫn thấp hơn M1 ở hai chỉ số lời giải thích.
        </p>
        <div className="metric-table" role="table" aria-label="Chỉ số trên tập kiểm tra">
          <div className="metric-row metric-head" role="row">
            <span role="columnheader">Mô hình</span>
            {TEST_METRICS.map((m) => (
              <span role="columnheader" key={m.key} title={m.name}>
                {m.label}
                <small>{m.name}</small>
              </span>
            ))}
          </div>
          {test.models.map((model) => (
            <div className="metric-row" role="row" key={model.id}>
              <span role="rowheader" className="metric-model">
                <strong>{model.id}</strong>
                <small>{MODEL_NOTES[model.id]}</small>
              </span>
              {TEST_METRICS.map((m) => {
                const top = best(test.models, (r) => r.mean[m.key]).has(model);
                const sd = model.sd[m.key];
                return (
                  <span role="cell" key={m.key} data-label={m.label}
                    className={top ? "metric-best" : undefined}>
                    {vi(model.mean[m.key], 2)}
                    {typeof sd === "number" && <small className="metric-sd">± {vi(sd, 2)}</small>}
                    {top && <span className="sr-only"> (cao nhất)</span>}
                  </span>
                );
              })}
            </div>
          ))}
        </div>
      </section>

      <section className="result-block" aria-labelledby="final-human-title">
        <h2 id="final-human-title">Người chấm · lời giải thích có bám ảnh không</h2>
        <p className="block-intro">
          {human.n_images} ảnh thuộc tập kiểm tra, mỗi ảnh một câu hỏi. Người chấm xem ảnh, không
          biết phản hồi của mô hình nào và chấm ba tiêu chí: đáp án đúng với ảnh, mức lời giải
          thích hỗ trợ đáp án (0–2) và có chi tiết không thấy trong ảnh. M2 và M3 dùng seed 42.
        </p>
        <p className="summary-line">
          Người chấm không thấy M3 bám ảnh tốt hơn M2. Lời giải thích của M2 và M3 không kém M1,
          dù ROUGE-L và BERTScore thấp hơn.
        </p>
        <div className="metric-table" role="table" aria-label="Kết quả của người chấm">
          <div className="metric-row metric-head" role="row">
            <span role="columnheader">Mô hình</span>
            {HUMAN_COLUMNS.map((c) => (
              <span role="columnheader" key={c.key} title={c.name}>
                {c.label}
                <small>{c.name}</small>
              </span>
            ))}
          </div>
          {human.models.map((model) => (
            <div className="metric-row" role="row" key={model.id}>
              <span role="rowheader" className="metric-model">
                <strong>{model.id}</strong>
                <small>{MODEL_NOTES[model.id]}</small>
              </span>
              {HUMAN_COLUMNS.map((c) => {
                const top = best(human.models, (r) => r[c.key], c.higher).has(model);
                return (
                  <span role="cell" key={c.key} data-label={c.label}
                    className={top ? "metric-best" : undefined}>
                    {c.key === "mean_support" ? vi(model[c.key], 3) : model[c.key]}
                    {top && <span className="sr-only"> (tốt nhất)</span>}
                  </span>
                );
              })}
            </div>
          ))}
        </div>

        <h3 className="block-subtitle">Chênh lệch ghép cặp theo ảnh, khoảng tin cậy 95%</h3>
        <div className="metric-table contrast-table" role="table"
          aria-label="Chênh lệch ghép cặp giữa các mô hình">
          <div className="metric-row metric-head" role="row">
            <span role="columnheader">So sánh</span>
            {CONTRAST_COLUMNS.map((c) => (
              <span role="columnheader" key={c.key}>
                {c.label}
                <small>{c.name}</small>
              </span>
            ))}
          </div>
          {human.contrasts.map((contrast) => (
            <div className="metric-row" role="row" key={contrast.label}>
              <span role="rowheader" className="metric-model">
                <strong>{contrast.label}</strong>
                <small>{contrast.primary ? "So sánh chính, xác định trước" : "So sánh phụ, mô tả"}</small>
              </span>
              {CONTRAST_COLUMNS.map((c) => {
                const m = contrast.metrics[c.key];
                const clear = m.ci95[0] > 0 || m.ci95[1] < 0;
                return (
                  <span role="cell" key={c.key} data-label={c.label}
                    className={clear ? "metric-best" : undefined}>
                    {(() => {
                      const t = contrastParts(m.delta, m.ci95, c.percent);
                      return <>{t.delta} <small className="metric-sd">{t.ci}</small></>;
                    })()}
                    {clear && <span className="sr-only"> (khoảng tin cậy không chứa 0)</span>}
                  </span>
                );
              })}
            </div>
          ))}
        </div>
        <p className="table-foot">
          Số in đậm có khoảng tin cậy không chứa 0. Bootstrap ghép cặp theo ảnh, 2.000 lần lấy mẫu
          lại; khoảng tin cậy phản ánh sai số do mẫu ảnh, không phản ánh dao động giữa các seed.
          Các so sánh dùng nhãn của người chấm thứ nhất. Người chấm thứ hai chấm chồng{" "}
          {human.overlap_images} ảnh để đo độ đồng thuận: kappa {vi(kappa.answer_assessment.kappa, 2)}{" "}
          với tính đúng đáp án, {vi(kappa.explanation_support.kappa, 2)} với mức hỗ trợ và{" "}
          {vi(kappa.unsupported_detail.kappa, 2)} với chi tiết thiếu căn cứ.
        </p>
      </section>

      <section className="result-block" aria-labelledby="final-pairs-title">
        <h2 id="final-pairs-title">Kiểm tra bộ cặp ưu tiên</h2>
        <p className="block-intro">
          Một người chấm độc lập xem {pairs.n}/{count(pairs.total_pairs)} cặp, không biết câu nào
          là câu được chọn (chosen). Người chấm chọn trùng ở {pairs.chosen} cặp (
          {vi(pairShare, 1)}%, khoảng tin cậy 95%: {vi(100 * pairs.wilson95[0], 1)}–
          {vi(100 * pairs.wilson95[1], 1)}%), chọn ngược {pairs.rejected} cặp và đánh giá hòa{" "}
          {pairs.tie} cặp. Điểm bám ảnh trung bình của câu được chọn là{" "}
          {vi(pairs.mean_score_chosen, 2)}, của câu bị loại là {vi(pairs.mean_score_rejected, 2)}.
        </p>
      </section>
    </>
  );
}
