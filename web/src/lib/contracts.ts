export const MODEL_IDS = ["m0", "m1", "m2", "m3", "m4"] as const;
export type ModelId = (typeof MODEL_IDS)[number];
export const MODEL_LABELS: Record<ModelId, string> = {
  m0: "M0 · Gốc",
  m1: "M1 · SFT",
  m2: "M2 · SFT chosen",
  m3: "M3 · DPO",
  m4: "M4 · DPO + NLL",
};
export type GpuStatus =
  | "live"
  | "checking"
  | "results_only"
  | "configuration_missing"
  | "queued"
  | "quota_exhausted"
  | "unavailable"
  | "error";
export type Quota = {
  status: "available" | "exhausted" | "unknown";
  remaining_seconds?: number | null;
  reset_at?: string | null;
};
export type Output = {
  answer: string;
  explanation: string;
  raw_output: string;
  format_valid: boolean;
  latency_seconds: number;
  warning?: string;
  scores?: Record<string, number>;
};
export type ModelResult = Partial<Output> & {
  model: ModelId;
  label: string;
  status: "ok" | "error";
  error?: string;
  [key: string]: unknown;
};
export type ResearchCase = {
  question_id: string;
  image_id: string;
  question: string;
  image: string;
  reference_answer: string;
  reference_explanations: string[];
  original_image_sha256: string;
  image_is_preview: boolean;
  outputs: Partial<Record<ModelId, Output>>;
};
export type ResearchGroup = {
  id: string;
  title: string;
  note: string;
  n: number;
  n_images: number;
  models: {
    id: ModelId;
    label: string;
    method: string;
    metrics: Record<string, number>;
    identity: Record<string, unknown>;
    protocol: Record<string, unknown>;
  }[];
  cases: ResearchCase[];
};
export type ResearchData = {
  schema: string;
  sample: { count: number; seed: number; split: string };
  groups: ResearchGroup[];
  provenance: Record<string, unknown>;
};
export type Health = {
  schema: string;
  ready: boolean;
  mode: "live" | "results_only";
  status?: GpuStatus;
  reason?: string;
  message?: string;
  checked_at?: string;
  quota?: Quota;
  research_available: boolean;
  busy?: boolean;
  limits?: { requests_per_minute: number; timeout_seconds: number };
  model_revision: string | null;
  models: { id: ModelId; label: string; experiment_id: string }[];
};
export type Prediction = {
  schema: "vqa_workspace_prediction_v1";
  request_id: string;
  cached?: boolean;
  question: string;
  image_sha256: string;
  models: ModelId[];
  runtime: Record<string, unknown>;
  results: ModelResult[];
};
export type ImageInput = {
  src: string;
  name: string;
  sha256: string;
  preview: boolean;
};
export type Turn = {
  id: string;
  question: string;
  image: ImageInput;
  models: ModelId[];
  status: "pending" | "done" | "error";
  results: ModelResult[];
  source: "live" | "saved";
  error?: string;
  metadata?: Record<string, unknown>;
};
export type Session = {
  id: string;
  title: string;
  turns: Turn[];
  image?: ImageInput;
  draft: string;
};
