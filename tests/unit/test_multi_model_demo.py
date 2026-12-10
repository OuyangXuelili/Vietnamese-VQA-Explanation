import builtins
import io
import json
import sys
import zipfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from PIL import Image

from app.space.app import launch_settings, main, source_tree
from app.space.interface import read_request, render_results
from scripts.package_source import ARCHIVE_ROOT
from vqa_explanation.demo.multi_model import MODEL_IDS, MultiModelService, validate_model_assets
from vqa_explanation.demo.service import DemoError
from vqa_explanation.utils.artifact_identity import adapter_fingerprint
from vqa_explanation.utils.run_provenance import sha256_file


def image_bytes():
    stream = io.BytesIO()
    Image.new("RGB", (3, 2)).save(stream, format="PNG")
    return stream.getvalue()


class Model:
    active_adapter = "default"
    disabled = False

    def set_adapter(self, name):
        self.active_adapter = name

    @contextmanager
    def disable_adapter(self):
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False


class Runner:
    def __init__(self):
        self.model = Model()
        self.calls = []
        self.error = None

    def generate(self, path, question, *, max_new_tokens):
        key = "m0" if self.model.disabled else self.model.active_adapter
        self.calls.append((key, question))
        if self.error and key == "m2":
            raise self.error
        return f"Đáp án: {key}\nGiải thích: chi tiết {key}"


@pytest.fixture
def service():
    registry = {"model_id": "backbone", "model_revision": "frozen", "models": {
        key: {"label": key, "experiment_id": exp} for key, exp in MODEL_IDS.items()}}
    m1 = SimpleNamespace(runner=Runner(), identity={"inference_protocol": {"dtype": "float32"}},
                         max_new_tokens=128)
    return MultiModelService(m1, registry)


def test_switches_all_adapters_and_m0_disables_them(service):
    results = service.predict_many(image_bytes(), "Ảnh gì?", list(MODEL_IDS))
    assert [x[0] for x in service.runner.calls] == ["m0", "default", "m2", "m3", "m4"]
    assert [x["experiment_id"] for x in results] == list(MODEL_IDS.values())
    assert all(x["raw_output"].startswith("Đáp án:") for x in results)
    assert service.runner.model.active_adapter == "default"
    assert not service.runner.model.disabled


@pytest.mark.parametrize("selected", [[], ["m9"], ["m1", "m1"], [["m1"]], "m1", None])
def test_bad_selection_never_generates(service, selected):
    with pytest.raises(DemoError):
        service.predict_many(image_bytes(), "Ảnh gì?", selected)
    assert service.runner.calls == []


def test_shared_lock_prevents_adapter_race(service):
    service.lock.acquire()
    try:
        with pytest.raises(DemoError, match="GPU đang xử lý"):
            service.predict_many(image_bytes(), "Ảnh gì?", ["m0"])
    finally:
        service.lock.release()
    assert service.runner.calls == []


def test_partial_model_failure_is_visible_and_other_results_preserved(service):
    service.runner.error = DemoError("Lỗi số học", 503)
    results = service.predict_many(image_bytes(), "Ảnh gì?", ["m2", "m4"])
    assert results[0]["status"] == "error" and "raw_output" not in results[0]
    assert results[1]["status"] == "ok" and "m4" in results[1]["raw_output"]
    assert service.runner.model.active_adapter == "default"


def test_unexpected_failure_restores_adapter_and_unlocks(service):
    service.runner.error = RuntimeError("driver failed")
    with pytest.raises(RuntimeError, match="driver failed"):
        service.predict_many(image_bytes(), "Ảnh gì?", ["m2"])
    assert service.runner.model.active_adapter == "default"
    assert not service.lock.locked()


def test_invalid_image_and_question_never_generate(service):
    for data, question in [(b"broken", "Ảnh gì?"), (image_bytes(), " ")]:
        with pytest.raises(DemoError):
            service.predict_many(data, question, ["m1"])
    assert service.runner.calls == []


def test_request_and_renderer_preserve_text_and_escape_markup(tmp_path, service):
    path = tmp_path / "image.png"
    path.write_bytes(image_bytes())
    data, question, selected = read_request(path, "  Ảnh gì? ", ["m4"])
    result = service.predict_many(data, question, selected)[0]
    result.update(answer="<script>bad</script>", explanation="a & b\nx", raw_output="<raw>")
    rendered = render_results([result])
    assert "<script>" not in rendered and "&lt;script&gt;" in rendered
    assert "a &amp; b\nx" in rendered and "&lt;raw&gt;" in rendered


def test_request_rejects_animated_png_and_preserves_original_rgba(tmp_path):
    image = Image.new("RGBA", (4, 3), "red")
    path = tmp_path / "original.png"
    image.save(path)
    assert read_request(path, "Ảnh gì?", ["m1"])[0] == path.read_bytes()
    image.save(path, save_all=True, append_images=[Image.new("RGBA", (4, 3), "blue")])
    with pytest.raises(DemoError, match="ảnh động"):
        read_request(path, "Ảnh gì?", ["m1"])


def test_local_launch_restricts_public_live_and_does_not_require_hub_token(monkeypatch):
    monkeypatch.delenv("VQA_M1_TOKEN", raising=False)
    assert launch_settings(None, 7860, None, live=True, hosted=False) == {
        "server_name": "127.0.0.1", "server_port": 7860, "auth": None}
    with pytest.raises(ValueError, match="requires VQA_DEMO_PASSWORD"):
        launch_settings("0.0.0.0", 7860, None, live=True, hosted=False)
    assert launch_settings(None, 7860, "password", live=True, hosted=True)["auth"] == (
        "demo", "password")
    assert launch_settings(None, 7860, None, live=False, hosted=True)["server_name"] == "0.0.0.0"
    for port in [0, 65536]:
        with pytest.raises(ValueError, match="Port"):
            launch_settings(None, port, None, live=False, hosted=False)
    with pytest.raises(ValueError, match="password"):
        launch_settings(None, 7860, " ", live=True, hosted=False)


def test_source_checkout_requires_real_project(tmp_path):
    here = tmp_path / "app/space"
    here.mkdir(parents=True)
    with pytest.raises(ValueError, match="complete Space package"):
        source_tree(here)
    (tmp_path / "src/vqa_explanation").mkdir(parents=True)
    assert source_tree(here) == (tmp_path, None)


@pytest.fixture
def assets(tmp_path):
    registry = {"schema": "vqa_multi_demo_v1", "model_id": "base",
                "model_revision": "rev", "models": {}}
    protocol = {"min_pixels": 1, "max_pixels": 1, "max_new_tokens": 128,
                "load_in_4bit": True, "prompt_sha256": "prompt", "generation_config": {}}
    for key, exp in MODEL_IDS.items():
        entry = {"experiment_id": exp, "label": key}
        if key != "m0":
            folder = tmp_path / key
            folder.mkdir()
            (folder / "adapter_config.json").write_text("{}")
            (folder / "adapter_model.safetensors").write_bytes(key.encode())
            entry["adapter_files"] = adapter_fingerprint(folder)["files"]
            manifest = {"inputs": {"experiment_id": exp, "model_id": "base",
                                   "model_revision": "rev", "split": "validation",
                                   "adapter_files": entry["adapter_files"]}, "protocol": protocol}
            path = folder / "validation_manifest.json"
            path.write_text(json.dumps(manifest))
            entry["manifest_sha256"] = sha256_file(path)
        registry["models"][key] = entry
    selection = tmp_path / "m1/selection.json"
    selection.write_text("{}")
    registry["selection_sha256"] = sha256_file(selection)
    return tmp_path, registry


def test_asset_validation_checks_every_model(assets):
    root, registry = assets
    assert set(validate_model_assets(root, registry)) == {"m1", "m2", "m3", "m4"}
    (root / "m3/adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Adapter checksum"):
        validate_model_assets(root, registry)


def test_rejects_manifest_relabel_and_mixed_protocol(assets):
    root, registry = assets
    path = root / "m4/validation_manifest.json"
    manifest = json.loads(path.read_text())
    manifest["inputs"]["experiment_id"] = "M1_SFT"
    path.write_text(json.dumps(manifest))
    registry["models"]["m4"]["manifest_sha256"] = sha256_file(path)
    with pytest.raises(ValueError, match="Validation identity"):
        validate_model_assets(root, registry)
    manifest["inputs"]["experiment_id"] = "M4_DPO_ANSWER"
    manifest["protocol"]["max_new_tokens"] = 256
    path.write_text(json.dumps(manifest))
    registry["models"]["m4"]["manifest_sha256"] = sha256_file(path)
    with pytest.raises(ValueError, match="different inference protocols"):
        validate_model_assets(root, registry)


def test_inspection_validates_assets_without_gradio_or_gpu(assets, monkeypatch, capsys):
    from app.space import app
    from vqa_explanation.demo import multi_model

    root, registry = assets
    config = root / "configs/demo/live_models.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(yaml.safe_dump(registry), encoding="utf-8")
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr(app, "source_tree", lambda here: (root, None))
    monkeypatch.setattr(multi_model, "load_multi_live_service",
                        lambda *args: pytest.fail("Inspection must not load a model"))
    main(["--assets-dir", str(root), "--inspect-assets"])
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "assets_verified" and not result["gpu_inference_verified"]
    assert set(result["models"]) == {"m1", "m2", "m3", "m4"}
    (root / "m2/adapter_model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Adapter checksum"):
        main(["--assets-dir", str(root), "--inspect-assets"])


def test_space_package_rejects_changed_bootstrap(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    from scripts.package_space import SHARED_FILES, SPACE_FILES, package_space

    root, output = tmp_path / "source", tmp_path / "space"
    names = ["src/vqa_explanation/demo/multi_model.py", "src/vqa_explanation/demo/service.py",
             "configs/demo/live_models.yaml",
             "scripts/bootstrap_cloud_source.py", *(f"app/space/{x}" for x in SPACE_FILES),
             *SHARED_FILES]
    manifest = {}
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")
        manifest[name] = sha256_file(path)
    archive = tmp_path / "source.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for name in names:
            bundle.write(root / name, ARCHIVE_ROOT + name)
        bundle.writestr(ARCHIVE_ROOT + "SOURCE_MANIFEST.json", json.dumps(manifest))
    result = package_space(archive, "a" * 40, output, root=root)
    assert result["files"]["bootstrap_cloud_source.py"] == manifest[
        "scripts/bootstrap_cloud_source.py"]
    (root / "scripts/bootstrap_cloud_source.py").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="bootstrap_cloud_source"):
        package_space(archive, "a" * 40, tmp_path / "rejected", root=root)
    (root / "scripts/bootstrap_cloud_source.py").write_text(
        "scripts/bootstrap_cloud_source.py", encoding="utf-8")
    (root / "src/vqa_explanation/demo/service.py").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="demo/service.py"):
        package_space(archive, "a" * 40, tmp_path / "rejected_service", root=root)
    (root / "src/vqa_explanation/demo/service.py").write_text(
        "src/vqa_explanation/demo/service.py", encoding="utf-8")
    (root / "app/static/comparison.js").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="comparison.js"):
        package_space(archive, "a" * 40, tmp_path / "rejected_viewer", root=root)


@pytest.mark.parametrize("packaged,ready", [(False, True), (True, True), (True, False)])
def test_startup_uses_shared_loader_and_initializes_spaces_before_weights(
    assets, monkeypatch, packaged, ready,
):
    from app.space import app, interface
    from vqa_explanation.demo import multi_model

    root, registry = assets
    config = root / "configs/demo/live_models.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(yaml.safe_dump(registry), encoding="utf-8")
    monkeypatch.setattr(sys, "path", sys.path[:])
    deployment = {"assets_repo": "test"} if packaged else None
    monkeypatch.setattr(app, "source_tree", lambda here: (root, deployment))
    if packaged and ready:
        monkeypatch.setenv("VQA_M1_TOKEN", "test-token")
    else:
        monkeypatch.delenv("VQA_M1_TOKEN", raising=False)
    monkeypatch.setenv("VQA_DEMO_PASSWORD", "test-password")
    static = root / "app/static"
    static.mkdir(parents=True)
    for name in ("theme.css", "demo.css", "comparison.css"):
        (static / name).write_text("/* fixture */")
    events, launches = [], []
    original_import = builtins.__import__

    def importing(name, *args, **kwargs):
        if name == "spaces":
            events.append("spaces")
        return original_import(name, *args, **kwargs)

    def load(*args, **kwargs):
        assert kwargs == {"decoding_profile": None}
        if packaged:
            assert "spaces" in events
        events.append("load")
        return SimpleNamespace(predict_many=lambda *args: [])

    def decorate(**kwargs):
        events.append("decorate")
        return lambda fn: fn

    expected_ready = ready

    def create(predict, registry, *, ready, comparison_data, static_dir, runtime_state=None):
        assert ready == expected_ready
        if not ready:
            with pytest.raises(ValueError, match="chưa được kích hoạt"):
                predict(None, "Ảnh gì?", ["m1"])
        return SimpleNamespace(launch=lambda **kwargs: launches.append(kwargs))

    monkeypatch.setattr(builtins, "__import__", importing)
    monkeypatch.setitem(sys.modules, "spaces", SimpleNamespace(GPU=decorate))
    monkeypatch.setitem(sys.modules, "gradio", SimpleNamespace(
        themes=SimpleNamespace(Base=lambda **kwargs: None, Font=lambda name: name),
        Error=ValueError))
    monkeypatch.setitem(sys.modules, "interface", SimpleNamespace(
        create_interface=create, read_request=interface.read_request,
        render_results=interface.render_results, result_payload=interface.result_payload))
    monkeypatch.setattr(app, "download_assets", lambda *args: events.append("download"))
    monkeypatch.setattr(multi_model, "load_multi_live_service", load)
    main([] if packaged else ["--assets-dir", str(root)])
    expected_events = (["spaces", "download", "load", "decorate"] if ready
                       else ["spaces", "decorate"])
    assert events == (expected_events if packaged else ["load"])
    assert launches[0]["server_name"] == ("0.0.0.0" if packaged else "127.0.0.1")
    assert str(root) in launches[0]["blocked_paths"]


def test_packaged_comparison_rejects_missing_or_changed_payload(tmp_path):
    from app.space.app import comparison_payload

    payload = tmp_path / "comparison.json"
    data = {"schema": "vqa_comparison_site_v1", "groups": [{"id": "main"}]}
    payload.write_text(json.dumps(data), encoding="utf-8")
    deployment = {"comparison_sha256": sha256_file(payload)}
    assert comparison_payload(tmp_path, None, deployment) == data
    payload.write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        comparison_payload(tmp_path, None, deployment)
    payload.unlink()
    with pytest.raises(ValueError, match="checksum"):
        comparison_payload(tmp_path, None, deployment)
    assert comparison_payload(tmp_path, None, None) is None


@pytest.mark.parametrize('live', [False, True])
@pytest.mark.parametrize('change', [None, 'ready', 'model_revision', 'models'])
def test_workspace_health_checks_full_registry_and_auth(monkeypatch, live, change):
    from scripts.check_demo_health import check_workspace_health

    info = {'schema': 'vqa_demo_health_v1', 'ready': live,
            'mode': 'live' if live else 'results_only', 'models': list(MODEL_IDS),
            'model_id': 'Qwen/Qwen2.5-VL-3B-Instruct',
            'model_revision': '66285546d2b821cf421d4f5eb2576359d3770cd3'}
    if change == 'ready':
        info['ready'] = not live
    elif change == 'models':
        info['models'] = ['m1']
    elif change:
        info[change] = 'wrong'
    def client(url, auth, verbose):
        assert url == 'http://localhost:7860' and auth == ('demo', 'password')
        return SimpleNamespace(predict=lambda api_name: info)
    monkeypatch.setitem(sys.modules, 'gradio_client', SimpleNamespace(Client=client))
    if change:
        with pytest.raises(ValueError, match='differs'):
            check_workspace_health('http://localhost:7860', 'password', live=live)
    else:
        assert check_workspace_health('http://localhost:7860', 'password', live=live)[
            'models'] == list(MODEL_IDS)


def test_asset_download_uses_immutable_revision_and_verifies_bytes(assets, tmp_path, monkeypatch):
    from app.space.app import download_assets

    original, registry = assets
    calls = []
    def download(repo, name, revision, token):
        assert repo == 'private/assets' and revision == 'a' * 40 and token == 'read-only'
        calls.append(name)
        key = name if '/' in name else 'm1/' + name
        return str(original / key)
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=download))
    deployment = {'assets_repo': 'private/assets', 'assets_revision': 'a' * 40}
    target = tmp_path / 'downloaded'
    download_assets(registry, deployment, target, 'read-only')
    assert len(calls) == 13
    assert set(validate_model_assets(target, registry)) == {'m1', 'm2', 'm3', 'm4'}
    (original / 'm4/adapter_model.safetensors').write_bytes(b'wrong')
    with pytest.raises(ValueError, match='checksum mismatch'):
        download_assets(registry, deployment, tmp_path / 'bad', 'read-only')


def test_demo_decoding_has_explicit_identity_without_editing_the_baseline(monkeypatch):
    from vqa_explanation.demo import multi_model

    generation = SimpleNamespace(suppress_tokens=None)
    runner = SimpleNamespace(model=SimpleNamespace(generation_config=generation,
                              config=SimpleNamespace(vocab_size=10)),
                             processor=SimpleNamespace(tokenizer=object()))
    baseline = {"generation_config": {"suppress_tokens": None}, "prompt_sha256": "frozen"}
    runner.protocol_metadata = lambda n: {"generation_config": {
        "suppress_tokens": list(generation.suppress_tokens)}, "prompt_sha256": "frozen"}
    service = SimpleNamespace(runner=runner, identity={"inference_protocol": baseline},
                              max_new_tokens=128)
    monkeypatch.setattr(multi_model, "latin_token_suppression", lambda *_: [2, 3])
    multi_model.configure_demo_decoding(service, "original")
    assert generation.suppress_tokens is None
    multi_model.configure_demo_decoding(service, "latin_script_v1")
    assert generation.suppress_tokens == [2, 3]
    assert baseline["generation_config"]["suppress_tokens"] is None
    assert service.identity["unconstrained_inference_protocol"] == baseline
    policy = service.identity["demo_decoding"]
    assert policy["suppressed_count"] == 2 and len(policy["token_ids_sha256"]) == 64
    assert service.identity["inference_protocol"]["generation_config"]["suppress_tokens"][
        "sha256"] == policy["token_ids_sha256"]
    with pytest.raises(ValueError, match="Unknown"):
        multi_model.configure_demo_decoding(service, "unverified")


def test_case_export_escapes_html_and_preserves_raw_json():
    from app.space.interface import export_documents
    from vqa_explanation.demo import conversation as chats

    result = {"question": "Ảnh gì?", "image_sha256": "original", "results": [{
        "model": "m1", "label": "M1", "status": "ok", "answer": "ghế",
        "explanation": "<script>giữ nguyên</script>", "raw_output": "<raw>nguyên văn",
        "latency_seconds": 1.25, "warning": ""}]}
    staged = chats.prepare_turn(chats.empty_session(), "missing.jpg", "Ảnh gì?", "m1",
                                attached=True)
    state = chats.complete_turn(staged, result, "m1")
    documents = export_documents(state)
    page = next(body for name, body in documents.items() if name.endswith(".html"))
    raw = next(body for name, body in documents.items() if name.endswith(".json"))
    assert "<script>" not in page and "&lt;script&gt;" in page
    assert json.loads(raw)["answers"][0] == result
    assert "missing.jpg" not in raw


def test_saved_case_export_includes_cached_webp_preview_as_png(tmp_path):
    import base64
    import re
    from io import BytesIO

    from PIL import Image

    from app.space.interface import export_documents
    from vqa_explanation.demo import conversation as chats

    image = tmp_path / "thumbnail.webp"
    Image.new("RGB", (8, 6), "green").save(image)
    case = {"question": "Ảnh gì?", "question_id": "1", "image_id": "2",
            "original_image_sha256": "original", "outputs": {"m1": {
                "answer": "ghế", "explanation": "Có thể ngồi", "raw_output": "gốc",
                "latency_seconds": 1.0}}}
    state = chats.open_example(chats.empty_session(), {"id": "main"}, case, str(image))
    page = next(body for name, body in export_documents(state).items() if name.endswith(".html"))
    encoded = re.search(r"data:image/png;base64,([^\"]+)", page).group(1)
    with Image.open(BytesIO(base64.b64decode(encoded))) as restored:
        assert restored.size == (8, 6)
    assert chats.export_case(state)["answers"][0]["image_sha256"] == "original"
