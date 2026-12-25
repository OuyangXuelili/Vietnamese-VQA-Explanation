import json
import shutil
import sys
import types
import zipfile
from pathlib import Path

import pytest
import yaml

from scripts import package_workspace
from vqa_explanation.demo.multi_model import MODEL_IDS
from vqa_explanation.utils.artifact_identity import adapter_fingerprint
from vqa_explanation.utils.run_provenance import sha256_file


@pytest.fixture
def workspace_release(tmp_path, monkeypatch):
    root = tmp_path / "source"
    original = Path(__file__).resolve().parents[2]
    for name in ("web/out/index.html", "web/out/_next/static/app.js",
                 "src/vqa_explanation/__init__.py", "scripts/run_workspace.py",
                 "requirements-cloud-preference.txt", "requirements-cloud-demo.txt",
                 "pyproject.toml", "README.md"):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    (root / "notebooks").mkdir()
    shutil.copyfile(original / "notebooks/15_demo_react.ipynb",
                    root / "notebooks/15_demo_react.ipynb")
    comparison = tmp_path / "comparison"
    comparison.mkdir()
    names = ["index.html", "data.json", "assets/comparison.js",
             "assets/comparison.css", "assets/demo.css"]
    for name in names:
        path = comparison / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    (comparison / "provenance.json").write_text(json.dumps({
        "schema": "vqa_comparison_site_v1",
        "files": {name: sha256_file(comparison / name) for name in names},
    }), encoding="utf-8")
    assets = tmp_path / "assets"
    registry = {"schema": "vqa_multi_demo_v1", "model_id": "base",
                "model_revision": "revision", "models": {}}
    protocol = {"min_pixels": 1, "max_pixels": 1, "max_new_tokens": 128,
                "load_in_4bit": True, "prompt_sha256": "prompt", "generation_config": {}}
    for key, experiment in MODEL_IDS.items():
        entry = {"experiment_id": experiment, "label": key}
        if key != "m0":
            folder = assets / key
            folder.mkdir(parents=True)
            (folder / "adapter_config.json").write_text("{}", encoding="utf-8")
            (folder / "adapter_model.safetensors").write_bytes(key.encode())
            entry["adapter_files"] = adapter_fingerprint(folder)["files"]
            manifest = {"inputs": {"experiment_id": experiment, "model_id": "base",
                        "model_revision": "revision", "split": "validation",
                        "adapter_files": entry["adapter_files"]}, "protocol": protocol}
            path = folder / "validation_manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            entry["manifest_sha256"] = sha256_file(path)
        registry["models"][key] = entry
    (assets / "m1/selection.json").write_text("{}", encoding="utf-8")
    registry["selection_sha256"] = sha256_file(assets / "m1/selection.json")
    config = root / "configs/demo/live_models.yaml"
    config.parent.mkdir(parents=True)
    config.write_text(yaml.safe_dump(registry), encoding="utf-8")
    archive = tmp_path / "adapters_current.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        for path in sorted(assets.rglob("*")):
            if path.is_file():
                bundle.write(path, path.relative_to(assets).as_posix())
    output = tmp_path / "release/web_current.zip"
    arguments = ["package_workspace.py", str(output), "--comparison", str(comparison),
                 "--assets-zip", str(archive)]
    monkeypatch.setattr(package_workspace, "project_root", lambda: root)
    monkeypatch.setattr(sys, "argv", arguments)
    return output, archive


def test_notebook_pins_both_archives_and_extracts_them(workspace_release, tmp_path):
    output, assets = workspace_release
    package_workspace.main()
    notebook = json.loads(output.with_name("15_demo_react.ipynb").read_text("utf-8"))
    code = "".join(notebook["cells"][1]["source"])
    session = tmp_path / "colab"
    session.mkdir()
    shutil.copyfile(output, session / output.name)
    shutil.copyfile(assets, session / assets.name)
    state = {}
    exec(code.replace("/content", session.as_posix()), state)
    assert state["WEB_SHA256"] == sha256_file(output)
    assert state["ASSETS_SHA256"] == sha256_file(assets)
    assert (state["root"] / "web/out/index.html").is_file()
    assert (state["assets"] / "m4/adapter_model.safetensors").read_bytes() == b"m4"
    with zipfile.ZipFile(output) as bundle:
        assert not any(name.startswith("m1/") for name in bundle.namelist())
    before = sha256_file(output)
    with pytest.raises(SystemExit) as error:
        package_workspace.main()
    assert error.value.code == 2 and sha256_file(output) == before


@pytest.mark.parametrize("source", ["release", "drive_offline", "drive_bad_checksum"])
def test_notebook_bootstrap_fetches_archives(tmp_path, monkeypatch, source):
    original = Path(__file__).resolve().parents[2]
    code = "".join(json.loads(
        (original / "notebooks/15_demo_react.ipynb").read_text(encoding="utf-8")
    )["cells"][1]["source"])
    session = tmp_path / "colab"
    session.mkdir()
    drive_payload = tmp_path / "drive_payload"
    release = drive_payload / "MyDrive/Vietnamese_VQA_NLE/source/releases/final_20261202_complete"
    release.mkdir(parents=True)
    web_archive = release / "workspace_react.zip"
    assets_archive = release / "model_assets.zip"
    with zipfile.ZipFile(web_archive, "w") as archive:
        archive.writestr("web/out/index.html", "fixture")
    with zipfile.ZipFile(assets_archive, "w") as archive:
        archive.writestr("m1/selection.json", "{}")
    code = code.replace(
        "WEB_SHA256 = '6358ff55a902a7ebfdc355a0ae56aa92c5d5313c13dba1cc77bf2c8d398f9cc1'",
        f"WEB_SHA256 = '{sha256_file(web_archive)}'",
    ).replace(
        "ASSETS_SHA256 = '3b0f0fc5ae64e41c7236181c3c5cba6480567cc9aedc2d08bdda7f865d4d7761'",
        f"ASSETS_SHA256 = '{sha256_file(assets_archive)}'",
    ).replace("/content", session.as_posix())

    mounts = []

    def fake_download(url, target):
        assert url.startswith("https://github.com/OuyangXuelili/")
        if source == "drive_offline":
            raise OSError("offline")
        if source == "drive_bad_checksum":
            Path(target).write_bytes(b"corrupt")
        else:
            shutil.copyfile(release / url.rsplit("/", 1)[1], target)

    monkeypatch.setattr("urllib.request.urlretrieve", fake_download)

    class Drive:
        @staticmethod
        def mount(path, **_kwargs):
            mounts.append(path)
            shutil.copytree(drive_payload, session / "drive", dirs_exist_ok=True)

    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab", types.SimpleNamespace(drive=Drive))
    state = {}
    exec(code, state)
    assert (session / "workspace_react.zip").is_file()
    assert (session / "model_assets.zip").is_file()
    assert bool(mounts) == (source != "release")
    assert not list(session.glob("*.part"))


@pytest.mark.parametrize("change", ["wrong_weights", "missing_model", "unexpected_file"])
def test_bad_assets_are_rejected_before_publishing(workspace_release, change):
    output, assets = workspace_release
    with zipfile.ZipFile(assets) as bundle:
        entries = {name: bundle.read(name) for name in bundle.namelist()}
    if change == "wrong_weights":
        entries["m3/adapter_model.safetensors"] = b"wrong checkpoint"
    elif change == "missing_model":
        del entries["m4/validation_manifest.json"]
    else:
        entries["../outside.txt"] = b"unexpected"
    with zipfile.ZipFile(assets, "w") as bundle:
        for name, data in entries.items():
            bundle.writestr(name, data)
    with pytest.raises(ValueError):
        package_workspace.main()
    assert not output.exists() and not output.with_name("15_demo_react.ipynb").exists()


def notebook_cell(index):
    path = Path(__file__).resolve().parents[2] / "notebooks/15_demo_react.ipynb"
    return "".join(json.loads(path.read_text(encoding="utf-8"))["cells"][index]["source"])


@pytest.mark.parametrize("gpu", [True, False])
def test_notebook_prefetches_pinned_backbone_only_with_gpu(tmp_path, monkeypatch, gpu):
    config = tmp_path / "configs/demo/live_models.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("model_id: base\nmodel_revision: pinned\n", encoding="utf-8")
    started, installed = [], []
    monkeypatch.setattr("shutil.which", lambda name: name if gpu else None)
    monkeypatch.setattr("subprocess.Popen", lambda command, **_kw: started.append(command))

    def fake_run(command, **_kwargs):
        if "pip" in command:
            assert started, "Tải mô hình phải bắt đầu trước khi cài thư viện"
            installed.append(command)
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr("subprocess.run", fake_run)
    if not gpu:
        with pytest.raises(RuntimeError, match="T4"):
            exec(notebook_cell(2), {"root": tmp_path})
        assert not started and not installed
        return
    exec(notebook_cell(2), {"root": tmp_path})
    assert started[0][-2:] == ["base", "pinned"] and len(installed) == 1


@pytest.mark.parametrize("download", ["ok", "failed", "timeout"])
def test_notebook_opens_web_even_when_prefetch_fails(tmp_path, monkeypatch, download):
    import io
    import subprocess

    origin = "https://8780-demo.colab.dev"
    shown, commands, stopped = [], [], []

    class Download:
        def wait(self, timeout=None):
            if download == "timeout" and timeout is not None:
                raise subprocess.TimeoutExpired("download", timeout)
            return int(download == "failed")

        def terminate(self):
            stopped.append(True)

    def fake_popen(command, **_kwargs):
        commands.append(command)
        return types.SimpleNamespace(poll=lambda: None)

    colab_output = types.SimpleNamespace(eval_js=lambda _code: origin + "/")
    monkeypatch.setitem(sys.modules, "google", types.ModuleType("google"))
    monkeypatch.setitem(sys.modules, "google.colab",
                        types.SimpleNamespace(output=colab_output))
    monkeypatch.setitem(sys.modules, "IPython", types.ModuleType("IPython"))
    monkeypatch.setitem(sys.modules, "IPython.display",
                        types.SimpleNamespace(HTML=str, display=shown.append))
    monkeypatch.setattr("socket.socket.connect_ex", lambda *_args: 1)
    monkeypatch.setattr("subprocess.Popen", fake_popen)
    monkeypatch.setattr("urllib.request.urlopen", lambda *_args, **_kw: io.BytesIO(
        b'{"mode": "live", "ready": true}'))
    state = {"root": tmp_path, "assets": tmp_path / "assets", "subprocess": subprocess,
             "sys": sys, "model_download": Download()}
    exec(notebook_cell(3), state)
    exec(notebook_cell(3), state)  # Chạy lại ô không được mở thêm một web.
    assert len(commands) == 1 and "--serve-web" in commands[0]
    assert len(shown) == 2 and origin in shown[0] and "MỞ DEMO" in shown[0]
    assert bool(stopped) == (download == "timeout")
