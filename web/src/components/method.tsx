import { MODEL_IDS, MODEL_LABELS, type ResearchData } from "@/lib/contracts";
import { METRICS, MODEL_NOTES } from "@/lib/research";

function pixels(value: string) {
  const n = Number(value);
  return Number.isFinite(n) && value !== "—" ? n.toLocaleString("vi-VN") : value;
}

function protocolSummary(data: ResearchData | null) {
  const protocol = data?.groups[0]?.models[0]?.protocol;
  if (!protocol) return null;
  const pick = (key: string) => (typeof protocol[key] === "number" || typeof protocol[key] === "string"
    || typeof protocol[key] === "boolean" ? String(protocol[key]) : "—");
  return [
    ["Số token sinh tối đa", pick("max_new_tokens")],
    ["Điểm ảnh tối thiểu / tối đa", `${pixels(pick("min_pixels"))} / ${pixels(pick("max_pixels"))}`],
    ["Lượng tử hóa 4-bit", pick("load_in_4bit") === "true" ? "Có (NF4)" : pick("load_in_4bit")],
    ["Kiểu số thực khi đánh giá", pick("compute_dtype").replace("torch.", "")],
  ];
}

export default function Method({ data }: { data: ResearchData | null }) {
  const protocol = protocolSummary(data);
  return (
    <section className="page method-page" aria-labelledby="method-title">
      <header className="page-intro">
        <h1 id="method-title">Phương pháp</h1>
        <p>
          Hệ thống trả lời câu hỏi tiếng Việt về một bức ảnh và giải thích vì
          sao. Đầu ra luôn có hai phần: đáp án và lời giải thích.
        </p>
      </header>

      <h2>Dữ liệu</h2>
      <p>
        ViVQA-X trên ảnh COCO. Tập train, validation và test được chia theo ảnh,
        để một ảnh không xuất hiện ở hơn một tập. Mọi số trên trang Kết quả lấy từ
        tập validation.
      </p>

      <h2>Năm mô hình</h2>
      <p>
        Tất cả dùng chung Qwen2.5-VL-3B-Instruct lượng tử hóa 4-bit. M0 dùng
        nguyên mô hình gốc; M1 đến M4 khác nhau ở adapter LoRA được huấn luyện.
      </p>
      <dl className="model-guide">
        {MODEL_IDS.map((id) => (
          <div key={id}>
            <dt>{MODEL_LABELS[id]}</dt>
            <dd>{MODEL_NOTES[id]}</dd>
          </div>
        ))}
      </dl>

      <h2>Hai nhóm thí nghiệm</h2>
      <p>
        Nghiên cứu chính so sánh M0 đến M3. Nhóm thử nghiệm nâng cấp so sánh M1, M3 và M4 để
        kiểm tra việc giữ đáp án khi học ưu tiên. Hai nhóm có cấu hình chạy
        khác nhau nên được báo cáo riêng, không gộp số.
      </p>

      <h2>Cách chấm điểm</h2>
      <dl className="model-guide">
        {METRICS.map((m) => (
          <div key={m.key}>
            <dt>{m.label}</dt>
            <dd>{m.name}.</dd>
          </div>
        ))}
      </dl>

      {protocol && (
        <>
          <h2>Cấu hình suy luận khi đánh giá</h2>
          <dl className="model-guide">
            {protocol.map(([label, value]) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
          <p className="muted">
            Trang Hỏi ảnh mới chạy ở FP32, cấu hình đã nghiệm thu trên GPU T4. Số
            liệu đánh giá ở FP16 được giữ nguyên, không trộn với kết quả hỏi trực tiếp.
          </p>
        </>
      )}

      <h2>Giới hạn</h2>
      <p>
        Mô hình có thể trả lời sai hoặc giải thích không khớp ảnh. Hệ thống
        không chỉ ra vùng ảnh, không xác minh sự thật và không dùng cho quyết
        định y tế hay an toàn. Hỏi ảnh mới cần GPU; khi không có GPU, trang chỉ
        hiển thị kết quả đã lưu, không tạo câu trả lời thay thế.
      </p>

      {data && (
        <details className="provenance">
          <summary>Nguồn dữ liệu và mã băm kiểm tra</summary>
          <p>
            Mỗi tệp dự đoán, chỉ số và ảnh mẫu được kiểm tra mã băm SHA-256 trước khi hiển thị.
          </p>
          <pre>
            {JSON.stringify(
              {
                sample: data.sample,
                groups: data.groups.map((g) => ({
                  id: g.id,
                  models: g.models.map(({ id, identity, protocol }) => ({ id, identity, protocol })),
                })),
                provenance: data.provenance,
              },
              null,
              2,
            )}
          </pre>
        </details>
      )}
    </section>
  );
}
