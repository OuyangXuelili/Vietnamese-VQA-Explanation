import hashlib
import json
import sys
import zipfile

import pytest

from scripts import package_source
from scripts.package_source import ARCHIVE_ROOT, source_files, verify_source_archive
from vqa_explanation.utils.run_provenance import source_fingerprints


def _minimum_source(root):
    for name in (
        "pyproject.toml",
        "requirements.txt",
        "scripts/run_pipeline.py",
        "src/vqa_explanation/__init__.py",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name, encoding="utf-8")


@pytest.mark.parametrize(("arguments", "exit_code", "message"), [
    (["--help"], 0, "usage:"),
    (["-h"], 0, "usage:"),
    (["--unknown-option"], 2, "unrecognized arguments:"),
])
def test_cli_help_and_invalid_arguments_do_not_access_project(
    tmp_path, monkeypatch, capsys, arguments, exit_code, message,
):
    _minimum_source(tmp_path)
    root_calls = []

    def project_root():
        root_calls.append(tmp_path)
        return tmp_path

    monkeypatch.setattr(package_source, "project_root", project_root)
    monkeypatch.setattr(sys, "argv", ["package_source.py", *arguments])
    with pytest.raises(SystemExit) as error:
        package_source.main()
    assert error.value.code == exit_code
    output = capsys.readouterr()
    assert message in output.out + output.err
    assert root_calls == []
    assert not (tmp_path / "artifacts").exists()


def test_source_archive_excludes_private_notes_without_changing_them(tmp_path, monkeypatch):
    _minimum_source(tmp_path)
    private_names = {"AGENTS.md", "TIEN_DO.md", "AI_LOG.md"}
    for name in private_names:
        (tmp_path / name).write_text("private notes", encoding="utf-8")
    before = source_fingerprints(tmp_path)
    monkeypatch.setattr(package_source, "project_root", lambda: tmp_path)
    package_source.main([])
    archive_path = next((tmp_path / "artifacts/releases").rglob("*.zip"))
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read(ARCHIVE_ROOT + "SOURCE_MANIFEST.json"))
        assert private_names.isdisjoint(manifest)
        assert all(ARCHIVE_ROOT + name not in archive.namelist() for name in private_names)
    for name in private_names:
        path = tmp_path / name
        assert path.read_text("utf-8") == "private notes"
        path.write_text("updated private notes", encoding="utf-8")
    assert source_fingerprints(tmp_path) == before


def test_source_files_include_every_provenance_fingerprint_and_yml_config(tmp_path):
    _minimum_source(tmp_path)
    yml = tmp_path / "configs/experiment.yml"
    yml.parent.mkdir(parents=True)
    yml.write_text("seed: 42\n", encoding="utf-8")
    selected = {path.relative_to(tmp_path).as_posix() for path in source_files(tmp_path)}
    assert set(source_fingerprints(tmp_path)) <= selected
    assert "configs/experiment.yml" in selected
    hidden = tmp_path / "scripts/.private/notes.py"
    hidden.parent.mkdir(parents=True)
    hidden.write_text("pass\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Provenance source is excluded"):
        source_files(tmp_path)


def test_source_keeps_deployment_files_without_private_environment(tmp_path):
    _minimum_source(tmp_path)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    names = (".dockerignore", "deploy/Dockerfile", "deploy/compose.yaml",
             "deploy/Caddyfile.example", "deploy/.env")
    for name in names:
        (tmp_path / name).write_text("fixture", encoding="utf-8")
    selected = {path.relative_to(tmp_path).as_posix() for path in source_files(tmp_path)}
    assert set(names[:-1]) <= selected
    assert "deploy/.env" not in selected


@pytest.mark.parametrize("filename", ["secrets.yaml", "secrets-prod.yaml", "api_keys.local.yml"])
def test_source_files_refuse_credential_named_configs(tmp_path, filename):
    _minimum_source(tmp_path)
    secret = tmp_path / "configs" / filename
    secret.parent.mkdir(parents=True)
    secret.write_text("api_key: do-not-package\n", encoding="utf-8")
    with pytest.raises(ValueError, match="credential-like"):
        source_files(tmp_path)


def test_archive_verifier_checks_exact_member_set_and_bytes(tmp_path):
    content = b"print('ok')\n"
    relative = "scripts/run_pipeline.py"
    manifest = {relative: hashlib.sha256(content).hexdigest()}
    archive_path = tmp_path / "source.zip"
    with zipfile.ZipFile(archive_path, "x") as archive:
        archive.writestr(ARCHIVE_ROOT + relative, content)
        archive.writestr(ARCHIVE_ROOT + "SOURCE_MANIFEST.json", json.dumps(manifest))
    verify_source_archive(archive_path, manifest)
    with zipfile.ZipFile(archive_path, "a") as archive:
        archive.writestr(ARCHIVE_ROOT + "unexpected.py", b"pass\n")
    with pytest.raises(ValueError, match="members"):
        verify_source_archive(archive_path, manifest)


def test_archive_verifier_rejects_manifest_hash_mismatch(tmp_path):
    relative = "scripts/run_pipeline.py"
    manifest = {relative: hashlib.sha256(b"original").hexdigest()}
    archive_path = tmp_path / "source.zip"
    with zipfile.ZipFile(archive_path, "x") as archive:
        archive.writestr(ARCHIVE_ROOT + relative, b"changed")
        archive.writestr(ARCHIVE_ROOT + "SOURCE_MANIFEST.json", json.dumps(manifest))
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_source_archive(archive_path, manifest)


def test_source_includes_only_allowlisted_small_sample_jsonl(tmp_path):
    _minimum_source(tmp_path)
    for name in ("vivqax_sample.jsonl", "preference_sample.jsonl", "not_allowed.jsonl"):
        path = tmp_path / "data/sample" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}\n', encoding="utf-8")
    full = tmp_path / "data/processed/all.jsonl"
    full.parent.mkdir(parents=True)
    full.write_text('{}\n', encoding="utf-8")
    selected = {path.relative_to(tmp_path).as_posix() for path in source_files(tmp_path)}
    assert "data/sample/vivqax_sample.jsonl" in selected
    assert "data/sample/preference_sample.jsonl" in selected
    assert "data/sample/not_allowed.jsonl" not in selected
    assert "data/processed/all.jsonl" not in selected


def test_source_excludes_generated_install_metadata(tmp_path):
    _minimum_source(tmp_path)
    generated = tmp_path / "src/project.egg-info/SOURCES.txt"
    generated.parent.mkdir(parents=True)
    generated.write_text("regenerated by pip", encoding="utf-8")
    selected = {path.relative_to(tmp_path).as_posix() for path in source_files(tmp_path)}
    assert "src/project.egg-info/SOURCES.txt" not in selected


def test_executed_notebook_evidence_is_not_in_source_release(tmp_path):
    _minimum_source(tmp_path)
    evidence = tmp_path / "notebooks/archive/03_m1_with_outputs_20261013.ipynb"
    evidence.parent.mkdir(parents=True)
    evidence.write_text('{"cells": []}', encoding="utf-8")
    selected = {path.relative_to(tmp_path).as_posix() for path in source_files(tmp_path)}
    assert evidence.relative_to(tmp_path).as_posix() not in selected


def test_source_excludes_all_archived_notebooks_without_deleting_them(tmp_path):
    _minimum_source(tmp_path)
    archived = tmp_path / "notebooks/archive/02_sft_smoke.ipynb"
    active = tmp_path / "notebooks/05_evaluate_preferences.ipynb"
    archived.parent.mkdir(parents=True)
    archived.write_text('{"cells": [{"outputs": ["history"]}]}')
    active.write_text('{"cells": []}')
    selected = {p.relative_to(tmp_path).as_posix() for p in source_files(tmp_path)}
    assert "notebooks/archive/02_sft_smoke.ipynb" not in selected
    assert "notebooks/05_evaluate_preferences.ipynb" in selected
    assert "history" in archived.read_text()


def test_source_notebook_allowlist_excludes_unexpected_smoke_outputs(tmp_path):
    _minimum_source(tmp_path)
    path = tmp_path / "notebooks/unexpected_smoke.ipynb"
    path.parent.mkdir()
    payload = '{"cells": [{"cell_type": "code", "outputs": ["history"]}]}'
    path.write_text(payload)
    selected = {p.relative_to(tmp_path).as_posix() for p in source_files(tmp_path)}
    assert path.relative_to(tmp_path).as_posix() not in selected
    assert path.read_text() == payload


@pytest.mark.parametrize("relative", ["notebooks/10_evaluate_answer_preservation.ipynb",
                                      "notebooks/13_share_demo.ipynb"])
def test_demo_and_validation_notebooks_are_in_source_zip(tmp_path, monkeypatch, relative):
    _minimum_source(tmp_path)
    path = tmp_path / relative
    path.parent.mkdir()
    payload = json.dumps({"cells": [
        {"cell_type": "code", "source": ["pass\n"], "outputs": [], "execution_count": None},
    ]})
    path.write_text(payload, encoding="utf-8")
    monkeypatch.setattr(package_source, "project_root", lambda: tmp_path)
    package_source.main([])
    [archive_path] = (tmp_path / "artifacts/releases").glob("*/*.zip")
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.read(ARCHIVE_ROOT + relative) == payload.encode("utf-8")


@pytest.mark.parametrize("relative", ["notebooks/05_evaluate_preferences.ipynb",
                                      "notebooks/10_evaluate_answer_preservation.ipynb",
                                      "notebooks/13_share_demo.ipynb"])
@pytest.mark.parametrize("evidence", [{"outputs": [{"text": "history"}]},
                                     {"execution_count": 1}])
def test_active_template_with_execution_evidence_cannot_be_packaged(tmp_path, evidence, relative):
    _minimum_source(tmp_path)
    path = tmp_path / relative
    path.parent.mkdir()
    payload = json.dumps({"cells": [{"cell_type": "code", **evidence}]})
    path.write_text(payload)
    with pytest.raises(ValueError, match="execution evidence"):
        source_files(tmp_path)
    assert path.read_text() == payload



def test_frontend_release_keeps_source_and_lock_without_dependencies(tmp_path):
    _minimum_source(tmp_path)
    wanted = {"web/package.json", "web/package-lock.json", "web/tsconfig.json",
              "web/next.config.ts", "web/src/app/page.tsx", "web/src/app/globals.css"}
    excluded = {"web/node_modules/dependency/index.js", "web/.next/server/page.js",
                "web/out/index.html", "web/coverage/result.json", "web/.env.local",
                "web/.env.json", "web/tsconfig.tsbuildinfo"}
    for name in wanted | excluded:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    selected = {path.relative_to(tmp_path).as_posix() for path in source_files(tmp_path)}
    assert wanted <= selected
    assert not excluded.intersection(selected)
