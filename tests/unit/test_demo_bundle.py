import io
import json
from unittest.mock import patch

import pytest
import yaml
from fastapi.testclient import TestClient
from filelock import FileLock, Timeout
from PIL import Image

from scripts import package_demo
from scripts.check_demo_health import check_health
from vqa_explanation.demo.web import create_app
from vqa_explanation.training.preference_data import adapter_fingerprint
from vqa_explanation.utils.run_provenance import sha256_file


@pytest.fixture
def bundle_inputs(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    adapter = source / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text("{}")
    (adapter / "adapter_model.safetensors").write_bytes(b"test weights")
    image = source / "images/example.png"
    image.parent.mkdir()
    Image.new("RGB", (16, 16), "green").save(image)
    record = {"question_id": "q1", "image_id": "i1", "image_path": "images/example.png",
              "split": "validation", "question": "Ảnh màu gì?", "answer": "xanh",
              "explanations": ["ảnh xanh"]}
    annotations = source / "validation.jsonl"
    annotations.write_text(json.dumps(record) + "\n", encoding="utf-8")
    identity = {"experiment_id": "M1_SFT", "adapter": "M1", "seed": 42,
                "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
                "model_revision": "66285546d2b821cf421d4f5eb2576359d3770cd3"}
    protocol = {"min_pixels": 200704, "max_pixels": 200704, "max_new_tokens": 128}
    prediction = {**record, **identity, **protocol, "image_sha256": sha256_file(image),
                  "reference_answer": "xanh", "reference_explanations": ["ảnh xanh"],
                  "prediction_answer": "xanh", "prediction_explanation": "ảnh xanh",
                  "raw_output": "Đáp án: xanh\nGiải thích: ảnh xanh", "format_valid": True,
                  "latency_seconds": 1.2}
    predictions = source / "m1.jsonl"
    predictions.write_text(json.dumps(prediction) + "\n", encoding="utf-8")
    manifest = source / "m1.jsonl.manifest.json"
    manifest.write_text(json.dumps({"inputs": {**identity, "split": "validation",
        "annotations_sha256": sha256_file(annotations), "image_hashes": {"q1": sha256_file(image)},
        "adapter_files": adapter_fingerprint(adapter)["files"]}, "protocol": protocol}),
        encoding="utf-8")
    selection = source / "selection.json"
    selection.write_text(json.dumps({"status": "selected", "selection_split": "validation",
        "model_id": identity["model_id"], "model_revision": identity["model_revision"],
        "adapter": adapter_fingerprint(adapter), "evidence": {
            key: {"sha256": sha256_file(path)} for key, path in (
                ("validation_predictions", predictions), ("validation_manifest", manifest),
                ("validation_annotations", annotations))}}), encoding="utf-8")
    config = source / "demo.yaml"
    config.write_text(yaml.safe_dump({"examples": 1, "predictions": str(predictions),
        "manifest": str(manifest), "annotations": str(annotations), "selection": str(selection)}))
    environment = source / "environment.yaml"
    environment.write_text(yaml.safe_dump({"annotations": str(annotations),
        "image_root": str(source), "run_root": str(source / "runs")}))
    return config, environment, adapter, tmp_path / "portable"


def test_portable_bundle_serves_exact_outputs_and_images(bundle_inputs):
    result = package_demo.package_bundle(*bundle_inputs)
    directory = bundle_inputs[-1]
    assert result["status"] == "assets_verified"
    assert not result["gpu_inference_verified"] and not result["server_deployed"]
    service = package_demo._replay(directory, 1)
    with TestClient(create_app(service, auth=("reader", "password")),
                    base_url="http://127.0.0.1") as client:
        assert client.get("/api/info").status_code == 401
        response = client.get("/api/examples/q1", auth=("reader", "password"))
        assert response.json()["raw_output"] == "Đáp án: xanh\nGiải thích: ảnh xanh"
        image = client.get("/api/examples/q1/image", auth=("reader", "password"))
        assert Image.open(io.BytesIO(image.content)).getpixel((0, 0)) == (0, 128, 0)
        assert client.post("/api/predict", json={}, auth=("reader", "password")).status_code == 409
    assert not (directory / "adapter/optimizer.pt").exists()


def test_bundle_refuses_overwrite_and_concurrent_builder(bundle_inputs):
    with FileLock(str(bundle_inputs[-1]) + ".lock"), pytest.raises(Timeout):
        package_demo.package_bundle(*bundle_inputs)
    assert not bundle_inputs[-1].exists()
    package_demo.package_bundle(*bundle_inputs)
    before = sha256_file(bundle_inputs[-1] / "manifest.json")
    with pytest.raises(FileExistsError):
        package_demo.package_bundle(*bundle_inputs)
    assert sha256_file(bundle_inputs[-1] / "manifest.json") == before


def test_bundle_rejects_wrong_adapter_and_protected_output(bundle_inputs):
    config, env, adapter, output = bundle_inputs
    with pytest.raises(ValueError, match="protected"):
        package_demo.package_bundle(config, env, adapter, adapter / "new")
    (adapter / "adapter_model.safetensors").write_bytes(b"wrong checkpoint")
    with pytest.raises(ValueError, match="Adapter"):
        package_demo.package_bundle(*bundle_inputs)
    assert not output.exists() and not output.with_name(output.name + ".partial").exists()


@pytest.mark.parametrize("change", ["image", "extra_file", "missing_file", "manifest_path"])
def test_verify_rejects_corruption_and_unexpected_content(bundle_inputs, change):
    package_demo.package_bundle(*bundle_inputs)
    directory = bundle_inputs[-1]
    if change == "image":
        (directory / "data/images/example.png").write_bytes(b"changed")
    elif change == "extra_file":
        (directory / ".env").write_text("secret=test")
    elif change == "missing_file":
        (directory / "metadata/validation.jsonl").unlink()
    else:
        path = directory / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["files"]["../outside.txt"] = "bad"
        path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        package_demo.verify_bundle(directory)


def test_copy_failure_never_publishes_partial_bundle(bundle_inputs, monkeypatch):
    def interrupted(*_args):
        raise OSError("copy interrupted")
    monkeypatch.setattr(package_demo.shutil, "copy2", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        package_demo.package_bundle(*bundle_inputs)
    output = bundle_inputs[-1]
    assert not output.exists() and output.with_name(output.name + ".partial").is_dir()
    with pytest.raises(FileExistsError):
        package_demo.package_bundle(*bundle_inputs)


@pytest.mark.parametrize("change", [None, "mode", "model_revision", "experiment_id", "model_id"])
def test_health_requires_expected_identity_and_sends_auth(change):
    info = {"mode": "live", "experiment_id": "M1_SFT",
            "model_id": "Qwen/Qwen2.5-VL-3B-Instruct",
            "model_revision": "66285546d2b821cf421d4f5eb2576359d3770cd3"}
    if change:
        info[change] = "unexpected"
    response = io.BytesIO(json.dumps(info).encode())
    with patch("scripts.check_demo_health.urlopen", return_value=response) as open_url:
        if change:
            with pytest.raises(ValueError, match="differs"):
                check_health("http://127.0.0.1:7860/api/info", "reader", "password")
        else:
            assert check_health("http://127.0.0.1:7860/api/info", "reader", "password")[
                "status"] == "ready"
        assert open_url.call_args.args[0].headers["Authorization"].startswith("Basic ")
    with pytest.raises(ValueError, match="authentication"):
        check_health("http://127.0.0.1:7860/api/info", "reader", "")
