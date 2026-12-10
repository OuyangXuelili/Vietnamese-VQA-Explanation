import base64
import hashlib
import json
import shutil
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from PIL import Image

from vqa_explanation.demo.comparison import ComparisonSite, package_comparison
from vqa_explanation.demo.web import create_app
from vqa_explanation.utils.environment import project_root
from vqa_explanation.utils.run_provenance import sha256_file


@pytest.fixture
def comparison_files(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    shutil.copytree(project_root() / "app/static", root / "app/static")
    records, rows = [], []
    for n, color in enumerate(("green", "blue")):
        image = root / f"{n}.png"
        Image.new("RGB", (16, 16), color).save(image)
        record = {
            "question_id": str(n),
            "image_id": str(n),
            "image_path": image.name,
            "split": "validation",
            "question": "<script>Ảnh màu gì?</script>",
            "answer": color,
            "explanations": ["màu nền"],
        }
        records.append(record)
        rows.append(
            {
                **record,
                "reference_answer": color,
                "reference_explanations": ["màu nền"],
                "prediction_answer": color,
                "prediction_explanation": "màu nền",
                "raw_output": f"Đáp án: {color}\nGiải thích: màu nền",
                "format_valid": True,
                "latency_seconds": 1.0,
                "image_sha256": sha256_file(image),
            }
        )
    annotations = root / "annotations.jsonl"
    annotations.write_text("".join(json.dumps(r) + "\n" for r in records))
    sample = root / "sample.json"
    sample.write_text(
        json.dumps({"split": "validation", "seed": 42, "count": 2, "question_ids": ["0", "1"]})
    )

    def entry(path):
        return {"path": path.name, "sha256": sha256_file(path)}

    models = []
    for mid, eid in [("m0", "M0_PRETRAINED"), ("m1", "M1_SFT")]:
        protocol = {
            "max_new_tokens": 128,
            "compute_dtype": "torch.float16",
            "min_pixels": 1,
            "max_pixels": 1,
        }
        inputs = {
            "experiment_id": eid,
            "adapter": mid,
            "model_id": "fixture",
            "model_revision": "revision",
            "seed": 42,
            "split": "validation",
            "image_hashes": {r["question_id"]: r["image_sha256"] for r in rows},
        }
        prediction = root / f"{mid}.jsonl"
        prediction.write_text(
            "".join(
                json.dumps(
                    {
                        **r,
                        **protocol,
                        **{
                            key: inputs[key]
                            for key in [
                                "experiment_id",
                                "adapter",
                                "model_id",
                                "model_revision",
                                "seed",
                            ]
                        },
                    }
                )
                + "\n"
                for r in rows
            )
        )
        manifest = root / f"{mid}.manifest.json"
        manifest.write_text(json.dumps({"inputs": inputs, "protocol": protocol}))
        sem_protocol = {"model_id": "semantic_fixture"}
        report = {
            "n": 2,
            "split": "validation",
            "predictions_sha256": sha256_file(prediction),
            "exact_match": 1.0,
            "token_f1": 1.0,
            "explanation_rouge_l_f1": 1.0,
            "explanation_bertscore": {
                "status": "scored",
                "n": 2,
                "protocol": sem_protocol,
                "protocol_sha256": hashlib.sha256(
                    json.dumps(sem_protocol, sort_keys=True).encode()
                ).hexdigest(),
                "mean_precision": 1.0,
                "mean_recall": 1.0,
                "mean_f1": 1.0,
                "items": [
                    {
                        "question_id": str(n),
                        "image_id": str(n),
                        "precision": 1.0,
                        "recall": 1.0,
                        "f1": 1.0,
                    }
                    for n in range(2)
                ],
            },
        }
        metrics = root / f"{mid}.metrics.json"
        metrics.write_text(json.dumps(report))
        models.append(
            {
                "id": mid,
                "label": mid,
                "method": "fixture",
                "experiment_id": eid,
                "predictions": entry(prediction),
                "manifest": entry(manifest),
                "metrics": entry(metrics),
            }
        )
    config = {
        "schema": "vqa_comparison_site_v1",
        "annotations": entry(annotations),
        "sample": entry(sample),
        "image_root": ".",
        "groups": [{"id": "main", "title": "Fixture", "note": "Fixture", "models": models}],
    }
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return root, path, config


def test_comparison_export_preserves_raw_and_metrics_and_serves_verified_files(
    comparison_files, tmp_path
):
    root, config_path, _ = comparison_files
    output = tmp_path / "site"
    result = package_comparison(config_path, output, root=root)
    assert result["examples_per_group"] == 2
    data = json.loads((output / "data.json").read_text("utf-8"))
    case = data["groups"][0]["cases"][0]
    assert case["outputs"]["m1"]["raw_output"] == "Đáp án: green\nGiải thích: màu nền"
    assert data["groups"][0]["models"][0]["metrics"]["exact_match"] == 1.0
    standalone = (output / "standalone.html").read_text("utf-8")
    assert "data:image/jpeg;base64," in standalone
    assert "\\u003cscript>" in standalone
    assert "<script>Ảnh" not in standalone
    site = ComparisonSite(output)
    assert site.file("data.json") == output / "data.json"
    with pytest.raises(FileNotFoundError):
        site.file("../config.yaml")
    (output / "data.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        site.file("data.json")


def test_comparison_rejects_changed_source(comparison_files, tmp_path):
    root, path, _ = comparison_files
    (root / "m0.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="checksum"):
        package_comparison(path, tmp_path / "site", root=root)
    assert not (tmp_path / "site").exists()


def test_comparison_rejects_image_changed_after_prediction(comparison_files, tmp_path):
    root, path, _ = comparison_files
    Image.new("RGB", (16, 16), "red").save(root / "0.png")
    with pytest.raises(ValueError, match="image checksum"):
        package_comparison(path, tmp_path / "site", root=root)
    assert not (tmp_path / "site").exists()


def test_comparison_rejects_duplicate_sample_ids(comparison_files, tmp_path):
    root, path, config = comparison_files
    sample = root / "sample.json"
    payload = json.loads(sample.read_text())
    payload["question_ids"] = ["0", "0"]
    sample.write_text(json.dumps(payload))
    config["sample"]["sha256"] = sha256_file(sample)
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="sample"):
        package_comparison(path, tmp_path / "site", root=root)


def test_comparison_rejects_mixed_protocols(comparison_files, tmp_path):
    root, path, config = comparison_files
    manifest_path = root / "m1.manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["protocol"]["compute_dtype"] = "torch.float32"
    manifest_path.write_text(json.dumps(manifest))
    prediction = root / "m1.jsonl"
    rows = [json.loads(line) for line in prediction.read_text().splitlines()]
    for row in rows:
        row["compute_dtype"] = "torch.float32"
    prediction.write_text("".join(json.dumps(r) + "\n" for r in rows))
    metric_path = root / "m1.metrics.json"
    report = json.loads(metric_path.read_text())
    report["predictions_sha256"] = sha256_file(prediction)
    metric_path.write_text(json.dumps(report))
    for key, file in [
        ("manifest", manifest_path),
        ("predictions", prediction),
        ("metrics", metric_path),
    ]:
        config["groups"][0]["models"][1][key]["sha256"] = sha256_file(file)
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="protocols"):
        package_comparison(path, tmp_path / "site", root=root)


@pytest.mark.parametrize(
    "url", ["http://example.com", "https://u:p@example.com", "https://example.com/?token=x"]
)
def test_comparison_rejects_credential_or_insecure_live_link(comparison_files, tmp_path, url):
    root, path, _ = comparison_files
    with pytest.raises(ValueError, match="HTTPS"):
        package_comparison(path, tmp_path / "site", root=root, live_url=url)


def test_comparison_routes_keep_auth_and_reject_file_escape(comparison_files, tmp_path):
    root, path, _ = comparison_files
    output = tmp_path / "site"
    package_comparison(path, output, root=root)

    class Service:
        mode = "live"

        def info(self):
            return {"mode": "live"}

    client = TestClient(create_app(Service(), auth=("vqa", "password"), comparison_dir=output))
    assert client.get("/comparison/").status_code == 401
    assert client.get("/api/info", auth=("vqa", "password")).json()["comparison_available"]
    assert client.get("/comparison/data.json", auth=("vqa", "password")).status_code == 200
    assert client.get("/comparison/missing", auth=("vqa", "password")).status_code == 404
    assert client.get("/comparison/%2e%2e/config.yaml", auth=("vqa", "password")).status_code == 404
    (output / "data.json").write_text("{}")
    assert client.get("/comparison/data.json", auth=("vqa", "password")).status_code == 409


def test_inline_comparison_preserves_results_and_verifies_embedded_images(
    comparison_files, tmp_path
):
    root, path, _ = comparison_files
    output = tmp_path / "site"
    package_comparison(path, output, root=root)
    original = (output / "data.json").read_bytes()
    saved = json.loads(original)
    site = ComparisonSite(output)
    embedded = site.inline_data()
    assert (output / "data.json").read_bytes() == original
    assert embedded["provenance"]["config_sha256"] == sha256_file(path)
    for actual, expected in zip(embedded["groups"], saved["groups"], strict=True):
        assert actual["models"] == expected["models"]
        for a, b in zip(actual["cases"], expected["cases"], strict=True):
            assert a["original_image_sha256"] == Path(b["image"]).stem
            assert a["image_is_preview"] is True
            assert {k: v for k, v in a.items()
                    if k not in {"image", "original_image_sha256", "image_is_preview"}} == {
                k: v for k, v in b.items() if k != "image"
            }
            assert (
                base64.b64decode(a["image"].split(",", 1)[1]) == (output / b["image"]).read_bytes()
            )
    image = output / saved["groups"][0]["cases"][0]["image"]
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        site.inline_data()
