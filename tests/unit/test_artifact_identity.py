import subprocess
import sys

import pytest

from vqa_explanation.training.preference_data import adapter_fingerprint as legacy_fingerprint
from vqa_explanation.utils.artifact_identity import adapter_fingerprint


def test_adapter_identity_matches_existing_checkpoint_contract(tmp_path):
    (tmp_path / "adapter_config.json").write_bytes(b"{}")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"old")
    expected = {
        "files": {
            "adapter_config.json":
                "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
            "adapter_model.safetensors":
                "cba06b5736faf67e54b07b561eae94395e774c517a7d910a54369e1263ccfbd4",
        },
        "sha256": "8ca1e4ddfacf5cf9d6c2fb624c9ef9a0f1e37a829472424ad2680ce87646507f",
    }
    assert adapter_fingerprint(tmp_path) == expected
    assert legacy_fingerprint(tmp_path) == expected


@pytest.mark.parametrize("filename,content", [
    ("adapter_config.json", None), ("adapter_config.json", b""),
    ("adapter_model.safetensors", None), ("adapter_model.safetensors", b""),
])
def test_adapter_identity_rejects_incomplete_checkpoint(tmp_path, filename, content):
    (tmp_path / "adapter_config.json").write_bytes(b"{}")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"old")
    path = tmp_path / filename
    if content is None:
        path.unlink()
    else:
        path.write_bytes(content)
    with pytest.raises(ValueError, match="nonempty"):
        adapter_fingerprint(tmp_path)


def test_artifact_identity_import_has_no_workflow_or_gpu_dependencies():
    code = """
import sys
from vqa_explanation.utils.artifact_identity import adapter_fingerprint
domains = ('vqa_explanation.training', 'vqa_explanation.inference',
           'vqa_explanation.evaluation', 'vqa_explanation.demo')
assert not any(name.startswith(domains) for name in sys.modules)
assert not any(name in sys.modules for name in ('torch', 'transformers', 'peft'))
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True, timeout=30)
