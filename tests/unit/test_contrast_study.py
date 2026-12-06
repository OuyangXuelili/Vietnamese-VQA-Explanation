import sys
from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts import run_contrast_study as contrast
from vqa_explanation.inference import contrast_pairs as inference
from vqa_explanation.utils.environment import project_root
from vqa_explanation.utils.run_provenance import sha256_file


def example_pair():
    return {
        "pair_id": "C01", "category": "color", "question": "Màu gì?",
        "views": [
            {"sha256": "a", "aliases": ["xanh dương", "xanh lam"]},
            {"sha256": "b", "aliases": ["đỏ"]},
        ],
    }


def record(side, digest, raw="", status="ok"):
    return {"pair_id": "C01", "side": side, "image_sha256": digest,
            "status": status, "raw_output": raw}


def test_both_correct_requires_the_right_answer_for_each_image():
    pairs = [example_pair()]
    blue = "Đáp án: Xanh lam.\nGiải thích: Vật có màu xanh lam."
    red = "Đáp án: Đỏ\nGiải thích: Vật có màu đỏ."
    rows = [record("A", "a", blue), record("B", "b", red)]
    contrast.validate_rows(rows, contrast.ordered_views(pairs))
    scores, details = contrast.score_rows(rows, pairs)
    assert scores["all"]["both_correct"] == 1
    assert details["C01"]["answer_changed"]
    rows[1]["raw_output"] = blue
    scores, details = contrast.score_rows(rows, pairs)
    assert scores["all"]["correct"] == 1 and scores["all"]["both_correct"] == 0
    assert not details["C01"]["answer_changed"]
    rows[1] = record("B", "b", status="numerical_error")
    scores, _ = contrast.score_rows(rows, pairs)
    assert scores["all"]["images"] == 2 and scores["all"]["numerical_errors"] == 1


def test_resume_rejects_wrong_side_or_wrong_image():
    items = contrast.ordered_views([example_pair()])
    contrast.validate_rows([record("A", "a")], items)
    with pytest.raises(ValueError, match="frozen image order"):
        contrast.validate_rows([record("B", "b")], items)
    with pytest.raises(ValueError, match="frozen image order"):
        contrast.validate_rows([record("A", "other")], items)


def test_manifest_rejects_a_changed_image(tmp_path):
    rows = []
    for category in contrast.CATEGORIES:
        for number in range(10):
            pair = deepcopy(example_pair())
            pair["pair_id"] = f"{category}-{number}"
            pair["question"] = f"Câu hỏi {pair['pair_id']}?"
            pair["category"] = category
            for side, view in enumerate(pair["views"]):
                name = f"{pair['pair_id']}-{side}"
                image = tmp_path / name
                image.write_bytes(name.encode())
                view.update(path=name, image_id=name, sha256=sha256_file(image))
            rows.append(pair)
    path = tmp_path / "manifest.json"
    contrast.write_json(path, {"schema": "vqa_contrast_pairs_v1", "pairs": rows})
    expected = sha256_file(path)
    assert len(contrast.read_pairs(path, expected)) == 30
    with pytest.raises(ValueError, match="manifest checksum"):
        contrast.read_pairs(path, "invalid")
    image.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed or repeated"):
        contrast.read_pairs(path, expected)


def test_score_requires_complete_runs(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("fixture", encoding="utf-8")
    output = tmp_path
    settings = {
        "adapters": {"m1": {"fixture": "adapter"}}, "manifest_sha256": "fixture",
        "protocol": dict.fromkeys(contrast.PROTOCOL_KEYS, "fixture"),
    }
    identity = {
        "role": "m1", "adapter": settings["adapters"]["m1"],
        "study_sha256": sha256_file(config), "manifest_sha256": "fixture",
    }
    contrast.write_json(output / "m1.json", {
        "identity": identity, "protocol": settings["protocol"], "predictions": [record("A", "a")],
    })
    with pytest.raises(ValueError, match="Incomplete m1: 1/2"):
        contrast.score(SimpleNamespace(config=config, output=output), settings, [example_pair()])
    assert not (output / "scores.json").exists()


def test_comparison_escapes_model_output_and_marks_missing_runs(tmp_path):
    pair = example_pair()
    for index, view in enumerate(pair["views"]):
        image = tmp_path / f"{index}.jpg"
        image.write_bytes(b"fixture image")
        view.update(path=image.name, visual_evidence="Chi tiết trong ảnh.")
    preview = tmp_path / "preview.html"
    contrast.render_comparison(preview, tmp_path, [pair], {}, contrast.CATEGORIES)
    assert "Kết quả M1–M4 đang chờ chạy" in preview.read_text("utf-8")
    report = tmp_path / "report.html"
    rows = [record("A", "a", "<script>alert(1)</script>"), record("B", "b")]
    contrast.render_comparison(report, tmp_path, [pair], {"m1": rows}, contrast.CATEGORIES)
    html = report.read_text("utf-8")
    assert "<summary>M1</summary>" in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>" not in html



@pytest.fixture
def contrast_run(tmp_path, monkeypatch):
    from pathlib import Path

    import yaml

    settings = yaml.safe_load(
        (project_root() / "configs/evaluation/contrast_pairs.yaml").read_text("utf-8")
    )
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        (adapter / name).write_bytes(b"fixture-adapter")
    settings["adapters"]["m1"] = {
        "path": "adapter", "files": {p.name: sha256_file(p) for p in adapter.iterdir()},
    }
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    pair = example_pair()
    for index, view in enumerate(pair["views"]):
        image = tmp_path / f"{index}.jpg"
        image.write_bytes(f"fixture-image-{index}".encode())
        view.update(path=image.name, sha256=sha256_file(image))
    manifest = tmp_path / "manifest.json"
    manifest.write_text("fixture", encoding="utf-8")
    arguments = SimpleNamespace(
        role="m1", config=config, manifest=manifest, output=tmp_path / "predictions",
        adapter_root=tmp_path,
    )
    tracker = {"loads": 0, "images": [], "fail_on": None, "changed_protocol": False}

    class Runner:
        def __init__(self, *args, **kwargs):
            tracker["loads"] += 1

        def protocol_metadata(self, *_):
            protocol = deepcopy(settings["protocol"])
            if tracker["changed_protocol"]:
                protocol["max_new_tokens"] += 1
            return protocol

        def generate(self, image, question, *, max_new_tokens):
            name = Path(image).name
            tracker["images"].append(name)
            if name == tracker["fail_on"]:
                raise RuntimeError("fixture interruption")
            return "Đáp án: đỏ\nGiải thích: Vật có màu đỏ."

    cuda = SimpleNamespace(is_available=lambda: True, get_device_name=lambda: "fixture-gpu")
    torch = SimpleNamespace(cuda=cuda, manual_seed=lambda _: None,
                            version=SimpleNamespace(cuda="fixture-cuda"))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(inference.importlib.metadata, "version", lambda _: "fixture")
    monkeypatch.setattr(inference, "Qwen25VLRunner", Runner)
    return arguments, settings, [pair], tracker


def test_contrast_export_uses_package_root_and_reuses_complete_run(contrast_run):
    args, settings, pairs, tracker = contrast_run
    contrast.run(args, settings, pairs)
    state = contrast.read_json(args.output / "m1.json")
    relative = "src/vqa_explanation/inference/contrast_pairs.py"
    assert state["identity"]["source"][relative] == sha256_file(project_root() / relative)
    assert len(state["predictions"]) == 2
    contrast.run(args, settings, pairs)
    assert tracker["loads"] == 1 and tracker["images"] == ["0.jpg", "1.jpg"]


def test_contrast_export_continues_only_the_unsaved_image(contrast_run):
    args, settings, pairs, tracker = contrast_run
    tracker["fail_on"] = "1.jpg"
    with pytest.raises(RuntimeError, match="interruption"):
        contrast.run(args, settings, pairs)
    path = args.output / "m1.json"
    prefix = contrast.read_json(path)["predictions"]
    assert len(prefix) == 1
    tracker["fail_on"] = None
    contrast.run(args, settings, pairs)
    saved = contrast.read_json(path)["predictions"]
    assert saved[:1] == prefix and len(saved) == 2
    assert tracker["images"] == ["0.jpg", "1.jpg", "1.jpg"]


def test_contrast_export_rejects_a_changed_saved_image_before_model_load(contrast_run):
    args, settings, pairs, tracker = contrast_run
    contrast.run(args, settings, pairs)
    path = args.output / "m1.json"
    saved = contrast.read_json(path)
    saved["predictions"][0]["image_sha256"] = "changed"
    contrast.write_json(path, saved)
    with pytest.raises(ValueError, match="frozen image order"):
        contrast.run(args, settings, pairs)
    assert tracker["loads"] == 1


def test_contrast_export_rejects_changed_generation_settings(contrast_run):
    args, settings, pairs, tracker = contrast_run
    tracker["changed_protocol"] = True
    with pytest.raises(ValueError, match="generation protocol"):
        contrast.run(args, settings, pairs)
    assert not (args.output / "m1.json").exists()
