"""Checkpoint identity and experiment names shared by project workflows."""

import hashlib
import json
from pathlib import Path

from vqa_explanation.utils.run_provenance import sha256_file

EXPERIMENT_IDS = ("M0_PRETRAINED", "M1_SFT", "M2_SFT_CHOSEN", "M3_DPO")
SUPPORTED_EXPERIMENT_IDS = (*EXPERIMENT_IDS, "M4_DPO_ANSWER", "M2_SFT_REFERENCE")


def adapter_fingerprint(path):
    path = Path(path)
    names = ["adapter_config.json", "adapter_model.safetensors"]
    if any(not (path / name).is_file() or not (path / name).stat().st_size for name in names):
        raise ValueError("M1 adapter needs nonempty config and safetensors weights")
    files = {name: sha256_file(path / name) for name in names}
    return {
        "files": files,
        "sha256": hashlib.sha256(
            json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
