"""Serve frozen adapters through one backbone and a shared request lock."""

import hashlib
import json
import threading
from pathlib import Path

from vqa_explanation.demo.service import (
    DemoError,
    LiveService,
    decode_image,
    load_live_service,
    validate_question,
)
from vqa_explanation.inference.output_quality import latin_token_suppression
from vqa_explanation.utils.artifact_identity import adapter_fingerprint
from vqa_explanation.utils.run_provenance import sha256_file

MODEL_IDS = {
    "m0": "M0_PRETRAINED", "m1": "M1_SFT", "m2": "M2_SFT_CHOSEN",
    "m3": "M3_DPO", "m4": "M4_DPO_ANSWER",
}
PROTOCOL_KEYS = (
    "min_pixels", "max_pixels", "max_new_tokens", "load_in_4bit",
    "prompt_sha256", "generation_config",
)


def validate_models(model_ids):
    if (not isinstance(model_ids, (list, tuple)) or not model_ids
            or len(model_ids) > 5 or any(not isinstance(key, str) for key in model_ids)
            or len(set(model_ids)) != len(model_ids)
            or any(key not in MODEL_IDS for key in model_ids)):
        raise DemoError("Chọn từ một đến năm mô hình khác nhau.")
    return model_ids


def asset_path(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Model asset is missing or outside its root")
    return path


def validate_model_assets(root, registry):
    """Check all model identities before loading any weights."""
    if (registry.get("schema") != "vqa_multi_demo_v1"
            or set(registry.get("models", {})) != set(MODEL_IDS)):
        raise ValueError("Require a complete M0–M4 registry")
    manifests, common = {}, None
    for key, expected_id in MODEL_IDS.items():
        entry = registry["models"][key]
        if entry.get("experiment_id") != expected_id:
            raise ValueError(f"Wrong experiment identity: {key}")
        if key == "m0":
            if entry.get("adapter_files"):
                raise ValueError("M0 must not have an adapter")
            continue
        path = asset_path(root, f"{key}/validation_manifest.json")
        if sha256_file(path) != entry["manifest_sha256"]:
            raise ValueError(f"Validation manifest checksum mismatch: {key}")
        manifest = json.loads(path.read_text("utf-8"))
        inputs = manifest["inputs"]
        if (inputs.get("experiment_id") != expected_id
                or inputs.get("split") != "validation"
                or inputs.get("model_id") != registry["model_id"]
                or inputs.get("model_revision") != registry["model_revision"]
                or inputs.get("adapter_files") != entry["adapter_files"]):
            raise ValueError(f"Validation identity mismatch: {key}")
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            asset_path(root, f"{key}/{name}")
        if adapter_fingerprint(Path(root) / key)["files"] != entry["adapter_files"]:
            raise ValueError(f"Adapter checksum mismatch: {key}")
        protocol = {name: manifest["protocol"][name] for name in PROTOCOL_KEYS}
        if common is not None and protocol != common:
            raise ValueError(f"Models require different inference protocols: {key}")
        manifests[key], common = manifest, protocol
    selection = asset_path(root, "m1/selection.json")
    if sha256_file(selection) != registry["selection_sha256"]:
        raise ValueError("M1 selection checksum mismatch")
    return manifests


class MultiModelService:
    mode = "live"

    def __init__(self, m1_service, registry):
        self.runner = m1_service.runner
        self.registry = registry
        self.identity = m1_service.identity
        self.max_new_tokens = m1_service.max_new_tokens
        self.lock = threading.Lock()

    def info(self):
        return {"mode": "live", "models": self.registry["models"],
                "model_id": self.registry["model_id"],
                "model_revision": self.registry["model_revision"],
                "inference_protocol": self.identity["inference_protocol"],
                "demo_decoding": self.identity.get("demo_decoding", {"profile": "original"}),
                "message": "Ảnh mới dùng cấu hình demo FP32. Xem chính sách giải mã trong "
                           "metadata; kết quả benchmark FP16 giữ riêng."}

    def predict_many(self, data, question, model_ids):
        question = validate_question(question)
        validate_models(model_ids)
        decode_image(data)
        if not self.lock.acquire(blocking=False):
            raise DemoError("GPU đang xử lý câu hỏi khác. Hãy thử lại sau.", 409)
        model = self.runner.model
        previous = model.active_adapter
        results = []
        try:
            for key in model_ids:
                entry = self.registry["models"][key]
                identity = {**self.identity, "experiment_id": entry["experiment_id"],
                            "adapter_files": entry.get("adapter_files", {})}
                identity.pop("adapter_sha256", None)
                service = LiveService(self.runner, identity, max_new_tokens=self.max_new_tokens)
                try:
                    if key == "m0":
                        with model.disable_adapter():
                            result = service.predict(data, question)
                    else:
                        model.set_adapter("default" if key == "m1" else key)
                        result = service.predict(data, question)
                    results.append({"model": key, "label": entry["label"],
                                    "status": "ok", **result.to_dict(),
                                    "adapter_files": entry.get("adapter_files", {})})
                except DemoError as error:
                    results.append({"model": key, "label": entry["label"],
                                    "status": "error", "error": str(error),
                                    "status_code": error.status_code})
            return results
        finally:
            try:
                model.set_adapter(previous)
            finally:
                self.lock.release()


def configure_demo_decoding(service, profile):
    if profile == "original":
        return
    if profile != "latin_script_v1":
        raise ValueError("Unknown demo decoding profile")
    runner = service.runner
    generation = runner.model.generation_config
    blocked = latin_token_suppression(runner.processor.tokenizer, runner.model.config.vocab_size)
    blocked = sorted(set(blocked) | set(generation.suppress_tokens or []))
    digest = hashlib.sha256(json.dumps(blocked, separators=(",", ":")).encode()).hexdigest()
    baseline = service.identity["inference_protocol"]
    generation.suppress_tokens = blocked
    actual = runner.protocol_metadata(service.max_new_tokens)
    policy = {"schema": "vqa_demo_decoding_v1", "profile": profile,
              "vocab_size": runner.model.config.vocab_size, "suppressed_count": len(blocked),
              "token_ids_sha256": digest}
    actual["generation_config"]["suppress_tokens"] = {
        "count": len(blocked), "sha256": digest, "rule": profile,
    }
    actual["decoding_constraints"] = policy
    service.identity = {**service.identity, "inference_protocol": actual,
                        "unconstrained_inference_protocol": baseline, "demo_decoding": policy}


def load_multi_live_service(root, registry, *, decoding_profile=None):
    profile = decoding_profile or registry.get("demo_decoding_profile", "original")
    if profile not in {"original", "latin_script_v1"}:
        raise ValueError("Unknown demo decoding profile")
    validate_model_assets(root, registry)
    root = Path(root)
    service = load_live_service(
        root / "m1", root / "m1/selection.json", root / "m1/validation_manifest.json",
        loading_profile={"dtype": "float32", "double_quant": False, "attention": "sdpa"},
    )
    configure_demo_decoding(service, profile)
    for key in ("m2", "m3", "m4"):
        service.runner.model.load_adapter(str(root / key), adapter_name=key, is_trainable=False)
    service.runner.model.set_adapter("default")
    service.runner.model.eval()
    return MultiModelService(service, registry)
