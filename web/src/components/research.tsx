import { useState } from "react";
import { ArrowUpRight, Download } from "lucide-react";
import type {
  ResearchCase,
  ResearchData,
  ResearchGroup,
} from "@/lib/contracts";
import { download } from "@/lib/session";

export default function Research({
  data,
  onOpen,
}: {
  data: ResearchData;
  onOpen: (item: ResearchCase, group: ResearchGroup) => void;
}) {
  const [groupId, setGroupId] = useState(data.groups[0].id);
  const group = data.groups.find((g) => g.id === groupId)!;
  const [caseIndex, setCaseIndex] = useState(0);
  const item = group.cases[caseIndex] ?? group.cases[0];
  return (
    <section className="research-page" aria-labelledby="research-title">
      <div className="page-heading">
        <div>
          <p className="eyebrow">Đánh giá trên validation</p>
          <h1 id="research-title">
            Từ mô hình gốc đến lời giải thích tiếng Việt
          </h1>
          <p className="muted">
            Đối chiếu kết quả theo cùng bộ dữ liệu và giao thức đã lưu.
          </p>
        </div>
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
          Tải dữ liệu
        </button>
      </div>
      <div className="group-tabs" aria-label="Nhóm nghiên cứu">
        {data.groups.map((g) => (
          <button
            key={g.id}
            aria-pressed={g.id === groupId}
            onClick={() => {
              setGroupId(g.id);
              setCaseIndex(0);
            }}
          >
            {g.title}
          </button>
        ))}
      </div>
      <p className="group-note">{group.note}</p>
      <div className="table-panel">
        <div className="section-heading">
          <h2>Kết quả tổng hợp</h2>
          <span>
            {group.n.toLocaleString("vi-VN")} câu ·{" "}
            {group.n_images.toLocaleString("vi-VN")} ảnh
          </span>
        </div>
        <div className="table-scroll">
          <table>
            <caption className="sr-only">
              Chỉ số trung bình, thang điểm từ 0 đến 1
            </caption>
            <thead>
              <tr>
                <th scope="col">Mô hình</th>
                <th scope="col">EM</th>
                <th scope="col">Token F1</th>
                <th scope="col">ROUGE-L</th>
                <th scope="col">BERTScore</th>
              </tr>
            </thead>
            <tbody>
              {group.models.map((m) => (
                <tr key={m.id} className={m.id === "m1" ? "baseline-row" : ""}>
                  <th scope="row">
                    <strong>{m.label}</strong>
                    <small>{m.method}</small>
                  </th>
                  {["exact_match", "token_f1", "rouge_l", "bertscore"].map(
                    (k) => (
                      <td key={k}>{m.metrics[k]?.toFixed(4) ?? "—"}</td>
                    ),
                  )}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="table-foot">
          Thang điểm 0–1. Các chỉ số tự động không thay thế việc đối chiếu lời
          giải thích với ảnh.
        </p>
      </div>
      <div className="research-example">
        <div className="research-image">
          <img src={item.image} alt={`Ảnh validation ${item.image_id}`} />
        </div>
        <div className="research-example-body">
          <p className="eyebrow">Xem từng trường hợp</p>
          <h2>{item.question}</h2>
          <p className="muted">
            Đáp án tham chiếu: <strong>{item.reference_answer}</strong>
          </p>
          <label className="field-label" htmlFor="research-case">
            Ví dụ trong mẫu {data.sample.count} câu · seed {data.sample.seed}
          </label>
          <select
            id="research-case"
            value={caseIndex}
            onChange={(e) => setCaseIndex(Number(e.target.value))}
          >
            {group.cases.map((c, i) => (
              <option value={i} key={c.question_id}>
                {i + 1}. {c.question}
              </option>
            ))}
          </select>
          <button
            className="button primary"
            onClick={() => onOpen(item, group)}
          >
            Mở và đối chiếu
            <ArrowUpRight aria-hidden="true" />
          </button>
          <small className="muted">
            Ảnh xem trước và đầu ra đã lưu; không chạy suy luận mới.
          </small>
        </div>
      </div>
      <details className="provenance">
        <summary>Nguồn dữ liệu và giao thức</summary>
        <p>
          ViVQA-X · ảnh COCO · Qwen2.5-VL-3B-Instruct. Nghiên cứu chính và thử
          nghiệm M4 được trình bày riêng.
        </p>
        <pre>
          {JSON.stringify(
            {
              sample: data.sample,
              models: group.models.map(({ id, identity, protocol }) => ({
                id,
                identity,
                protocol,
              })),
              provenance: data.provenance,
            },
            null,
            2,
          )}
        </pre>
      </details>
    </section>
  );
}
