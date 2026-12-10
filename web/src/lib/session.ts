import {
  MODEL_IDS,
  MODEL_LABELS,
  type ImageInput,
  type ModelId,
  type Prediction,
  type ResearchCase,
  type ResearchGroup,
  type Session,
  type Turn,
} from "./contracts";

export function newSession(): Session {
  return {
    id: crypto.randomUUID(),
    title: "Cuộc trò chuyện mới",
    turns: [],
    draft: "",
  };
}
export function savedSession(
  item: ResearchCase,
  group: ResearchGroup,
): Session {
  const image = {
    src: item.image,
    name: `Ảnh ${item.image_id}`,
    sha256: item.original_image_sha256,
    preview: true,
  };
  const models = group.models
    .map((m) => m.id)
    .filter((id) => item.outputs[id])
    .sort((a, b) => Number(b === "m1") - Number(a === "m1"));
  return {
    ...newSession(),
    title: item.question,
    image,
    savedCase: item,
    savedGroup: group,
    turns: [
      {
        id: crypto.randomUUID(),
        question: item.question,
        image,
        models,
        status: "done",
        source: "saved",
        results: models.map((model) => ({
          model,
          label: MODEL_LABELS[model],
          status: "ok",
          ...item.outputs[model]!,
        })),
        metadata: {
          question_id: item.question_id,
          group: group.id,
          model_identities: group.models.map((m) => ({
            id: m.id,
            ...m.identity,
          })),
          protocols: group.models.map((m) => ({ id: m.id, ...m.protocol })),
        },
      },
    ],
  };
}
export function badScript(text: string): boolean {
  return (
    text.includes("\uFFFD") ||
    [...text].some(
      (character) =>
        /\p{Letter}/u.test(character) && !/\p{Script=Latin}/u.test(character),
    )
  );
}
export async function readImage(file: File): Promise<ImageInput> {
  if (
    !["image/jpeg", "image/png"].includes(file.type) ||
    !file.size ||
    file.size > 6 * 1024 ** 2
  ) {
    throw new Error("Chọn ảnh JPEG hoặc PNG, tối đa 6 MB.");
  }
  const buffer = await file.arrayBuffer();
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  const sha256 = Array.from(new Uint8Array(digest), (b) =>
    b.toString(16).padStart(2, "0"),
  ).join("");
  const src = await new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () =>
      reject(new Error("Không đọc được ảnh. Hãy chọn lại tệp."));
    reader.readAsDataURL(file);
  });
  return { src, sha256, name: file.name, preview: false };
}
function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function inferenceIdentity(runtime: unknown): string | undefined {
  if (!isRecord(runtime)) return;
  const { model_id, model_revision, models, inference_protocol, demo_decoding } = runtime;
  if (typeof model_id !== "string" || !model_id || typeof model_revision !== "string" || !model_revision
      || !isRecord(models) || !Object.keys(models).length
      || !isRecord(inference_protocol) || !Object.keys(inference_protocol).length
      || !isRecord(demo_decoding) || typeof demo_decoding.profile !== "string" || !demo_decoding.profile) return;
  return JSON.stringify([model_id, model_revision, models, inference_protocol, demo_decoding],
    (_, value) => isRecord(value)
      ? Object.fromEntries(Object.entries(value).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0))
      : value);
}

export function sameInferenceRuntime(previous: unknown, next: unknown): boolean {
  const identity = inferenceIdentity(previous);
  return identity !== undefined && identity === inferenceIdentity(next);
}

export function validPrediction(
  value: unknown,
  question: string,
  image: ImageInput,
  models: ModelId[],
): value is Prediction {
  if (!value || typeof value !== "object") return false;
  const p = value as Prediction;
  return (
    p.schema === "vqa_workspace_prediction_v1" &&
    typeof p.request_id === "string" &&
    p.question === question &&
    p.image_sha256 === image.sha256 &&
    isRecord(p.runtime) &&
    Array.isArray(p.models) &&
    p.models.join(",") === models.join(",") &&
    Array.isArray(p.results) &&
    p.results.length === models.length &&
    p.results.every(
      (r, i) =>
        r &&
        typeof r === "object" &&
        r.model === models[i] &&
        MODEL_IDS.includes(r.model) &&
        typeof r.label === "string" && r.label.trim().length > 0 &&
        (r.warning === undefined || typeof r.warning === "string") &&
        (r.scores === undefined || (isRecord(r.scores) &&
          Object.values(r.scores).every(n => typeof n === "number" && Number.isFinite(n)))) &&
        (r.status === "error"
          ? typeof r.error === "string" && !!r.error.trim() &&
            (r.answer === undefined || typeof r.answer === "string") &&
            (r.explanation === undefined || typeof r.explanation === "string")
          : r.status === "ok" &&
            typeof r.answer === "string" &&
            typeof r.explanation === "string" &&
            typeof r.raw_output === "string" &&
            typeof r.format_valid === "boolean" &&
            typeof r.latency_seconds === "number" &&
            Number.isFinite(r.latency_seconds)),
    )
  );
}
export function canCompare(session: Session, turn?: Turn): boolean {
  return (
    !!turn &&
    turn.status === "done" &&
    !session.draft.trim() &&
    session.image?.sha256 === turn.image.sha256
  );
}
export function canExport(session: Session): boolean {
  return session.turns.some(turn => turn.status === "done") && !session.draft.trim()
    && session.image?.sha256 === session.turns.at(-1)?.image.sha256;
}
const escape = (value: string) =>
  value.replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ]!,
  );
export function exportJson(session: Session): string {
  return JSON.stringify(
    {
      schema: "vqa_web_conversation_v1",
      title: session.title,
      turns: session.turns
        .filter((t) => t.status !== "pending")
        .map(({ image, ...turn }) => ({
          ...turn,
          image: {
            sha256: image.sha256,
            name: image.name,
            is_preview: image.preview,
          },
        })),
    },
    null,
    2,
  );
}
export function exportHtml(session: Session): string {
  return `<!doctype html><html lang="vi"><meta charset="utf-8"><title>${escape(session.title)}</title>
    <style>body{font:16px/1.65 system-ui;max-width:860px;margin:40px auto;padding:0 20px;color:#192d29}img{max-width:100%;max-height:400px}article{border-top:1px solid #dfe6e1;padding:20px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere}small{color:#60716b}</style>
    <h1>Hỏi đáp ảnh tiếng Việt</h1>${session.turns
      .filter((t) => t.status === "done")
      .map(
        (t) => `
      <article><h2>${escape(t.question)}</h2><small>${t.source === "saved" ? "Kết quả đã lưu" : "Suy luận trực tiếp"} · SHA-256 ${escape(t.image.sha256)}</small>
      <p><img src="${/^data:image\/(jpeg|png);base64,[A-Za-z0-9+/=]+$/.test(t.image.src) ? t.image.src : ""}" alt="Ảnh của câu hỏi"></p>
      ${t.results.map((r) => `<h3>${escape(r.label)}</h3>${r.status === "error" ? `<p>${escape(r.error ?? "Lỗi")}</p>` : `<p>${escape(r.answer ?? "")}</p><p>${escape(r.explanation ?? "")}</p><details><summary>Đầu ra gốc</summary><pre>${escape(r.raw_output ?? "")}</pre></details>`}`).join("")}</article>`,
      )
      .join("")}</html>`;
}
export function download(value: string, type: string, name: string) {
  const url = URL.createObjectURL(new Blob([value], { type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
