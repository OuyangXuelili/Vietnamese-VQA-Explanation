"""Export resumable predictions for the frozen paired-image diagnostic."""

import importlib.metadata
import platform
import time

from filelock import FileLock

from vqa_explanation.evaluation.contrast_pairs import (
    PROTOCOL_KEYS,
    ordered_views,
    read_json,
    validate_rows,
    write_json,
)
from vqa_explanation.inference.generation_safety import NumericalInferenceError
from vqa_explanation.inference.qwen25_vl import Qwen25VLRunner
from vqa_explanation.utils.environment import project_root
from vqa_explanation.utils.run_provenance import sha256_file, source_fingerprints, utc_now


def export_predictions(args, settings, pairs):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("The contrast study requires a CUDA runtime")
    spec = settings["adapters"][args.role]
    root = args.adapter_root.resolve()
    adapter = (root / spec["path"]).resolve()
    names = {"adapter_config.json", "adapter_model.safetensors"}
    if (not adapter.is_relative_to(root) or spec["files"].keys() != names
            or any(sha256_file(adapter / name) != spec["files"][name] for name in names)
            or (adapter / "adapter_model.bin").exists()):
        raise ValueError(f"Adapter differs from the pinned {args.role} checkpoint")
    expected = settings["protocol"]
    source = project_root()
    identity = {
        "study_sha256": sha256_file(args.config),
        "manifest_sha256": settings["manifest_sha256"],
        "role": args.role, "adapter": spec,
        "source": source_fingerprints(source),
        "python": platform.python_version(),
        "versions": {name: importlib.metadata.version(name) for name in (
            "torch", "transformers", "peft", "bitsandbytes", "pillow",
        )},
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
    }
    items = ordered_views(pairs)
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / f"{args.role}.json"
    with FileLock(str(output) + ".lock", timeout=0):
        state = read_json(output) if output.is_file() else None
        if state and (
            state["identity"] != identity
            or any(state["protocol"].get(k) != expected[k] for k in PROTOCOL_KEYS)
        ):
            raise ValueError("Source, model, data or runtime changed since the previous export")
        rows = state["predictions"] if state else []
        validate_rows(rows, items)
        if len(rows) == len(items):
            print(f"{args.role}: {len(rows)}/{len(items)} already saved")
            return
        torch.manual_seed(settings["seed"])
        runner = Qwen25VLRunner(
            settings["model_id"], settings["model_revision"], adapter_path=str(adapter),
            load_in_4bit=expected["load_in_4bit"], min_pixels=expected["min_pixels"],
            max_pixels=expected["max_pixels"], loading_profile=expected["model_loading"],
        )
        protocol = runner.protocol_metadata(expected["max_new_tokens"])
        if (any(protocol.get(k) != expected[k] for k in PROTOCOL_KEYS)
                or (state and state["protocol"] != protocol)):
            raise ValueError("Loaded generation protocol differs from the pinned settings")
        state = {"identity": identity, "protocol": protocol, "predictions": rows}
        for pair, side, view in items[len(rows):]:
            started = time.perf_counter()
            status, error = "ok", None
            try:
                raw = runner.generate(
                    args.manifest.parent / view["path"], pair["question"],
                    max_new_tokens=expected["max_new_tokens"],
                )
            except NumericalInferenceError as exc:
                status, raw, error = "numerical_error", "", str(exc)
            rows.append({
                "pair_id": pair["pair_id"], "side": side, "image_sha256": view["sha256"],
                "status": status, "raw_output": raw, "error": error,
                "seconds": round(time.perf_counter() - started, 4),
            })
            state["updated_at"] = utc_now()
            write_json(output, state)
            print(f"{args.role} {len(rows)}/{len(items)} {pair['pair_id']} {side} {status}",
                  flush=True)
