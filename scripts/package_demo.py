"""Build or verify portable M1 demo assets without loading the model."""

import argparse
import json
import shutil
from pathlib import Path, PurePosixPath

import yaml
from filelock import FileLock

from vqa_explanation.demo.acceptance import check_output_path, load_demo_config
from vqa_explanation.demo.service import ReplayService
from vqa_explanation.utils.artifact_identity import adapter_fingerprint
from vqa_explanation.utils.environment import load_environment, project_root
from vqa_explanation.utils.run_provenance import sha256_file

METADATA = {
    "predictions": "metadata/m1.jsonl",
    "manifest": "metadata/m1.jsonl.manifest.json",
    "annotations": "metadata/validation.jsonl",
    "selection": "metadata/selection.json",
}


def _replay(directory, count):
    return ReplayService(*(directory / METADATA[key] for key in (
        "predictions", "manifest", "annotations")), directory / "data",
        directory / METADATA["selection"], count=count)


def verify_bundle(directory):
    directory = Path(directory).resolve()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "m1_demo_assets_v1" or not manifest.get("files"):
        raise ValueError("Unsupported or empty demo asset manifest")
    expected = set(manifest["files"]) | {"manifest.json"}
    actual = set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("Demo assets must not contain symbolic links")
        if path.is_file():
            actual.add(path.relative_to(directory).as_posix())
    if actual != expected:
        raise ValueError("Demo assets have missing or unexpected files")
    for name, digest in manifest["files"].items():
        relative = PurePosixPath(name)
        path = (directory / name).resolve()
        if (relative.is_absolute() or ".." in relative.parts or "\\" in name
                or not path.is_relative_to(directory) or sha256_file(path) != digest):
            raise ValueError(f"Demo asset checksum/path mismatch: {name}")
    service = _replay(directory, manifest["examples"])
    selection = json.loads((directory / METADATA["selection"]).read_text(encoding="utf-8"))
    if adapter_fingerprint(directory / "adapter") != selection["adapter"]:
        raise ValueError("Demo adapter differs from the frozen M1 selection")
    identity = {key: service.info()[key] for key in (
        "experiment_id", "model_id", "model_revision")}
    if manifest["identity"] != identity:
        raise ValueError("Demo asset identity mismatch")
    return {"status": "assets_verified", "path": str(directory),
            "identity": identity, "examples": len(service.examples),
            "files": len(actual), "bytes": sum(p.stat().st_size for p in directory.rglob("*")
                                               if p.is_file()),
            "gpu_inference_verified": False, "server_deployed": False}


def package_bundle(config_path, environment_path, adapter, output):
    config = load_demo_config(config_path)
    environment = load_environment(Path(environment_path))
    adapter = Path(adapter).resolve()
    sources = {key: config[key] for key in METADATA}
    service = ReplayService(*(sources[key] for key in (
        "predictions", "manifest", "annotations")), environment["image_root"],
        sources["selection"], count=config["examples"])
    selection = json.loads(sources["selection"].read_text(encoding="utf-8"))
    if adapter_fingerprint(adapter) != selection["adapter"]:
        raise ValueError("Adapter differs from the frozen M1 selection")
    protected = {**sources, "adapter": adapter, "image_root": environment["image_root"]}
    output = check_output_path(output, {"paths": protected})
    output.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output) + ".lock", timeout=0):
        if output.exists():
            raise FileExistsError(f"Use a new demo asset directory: {output}")
        partial = output.with_name(output.name + ".partial")
        partial.mkdir()
        copies = {METADATA[key]: (path, sha256_file(path)) for key, path in sources.items()}
        copies.update({f"adapter/{name}": (adapter / name, digest)
                       for name, digest in selection["adapter"]["files"].items()})
        for row in service.examples:
            name = (PurePosixPath("data") / row["image_path"]).as_posix()
            copies[name] = (environment["image_root"] / row["image_path"], row["image_sha256"])
        for name, (source, digest) in copies.items():
            destination = (partial / name).resolve()
            if not destination.is_relative_to(partial):
                raise ValueError("Demo asset destination escapes its directory")
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            if sha256_file(destination) != digest:
                raise ValueError(f"Input changed while copying: {source}")
        demo = {key: "${VQA_DEMO_ASSETS}/" + value for key, value in METADATA.items()}
        demo["examples"] = config["examples"]
        env = {"annotations": demo["annotations"], "image_root": "${VQA_DEMO_ASSETS}/data",
               "run_root": "/tmp/vqa_demo"}
        for name, value in (("demo.yaml", demo), ("environment.yaml", env)):
            (partial / name).write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")
        manifest = {"schema": "m1_demo_assets_v1", "examples": config["examples"],
                    "identity": {key: service.info()[key] for key in (
                        "experiment_id", "model_id", "model_revision")},
                    "files": {path.relative_to(partial).as_posix(): sha256_file(path)
                              for path in sorted(partial.rglob("*")) if path.is_file()}}
        (partial / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        verify_bundle(partial)
        partial.rename(output)
    return verify_bundle(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output-dir", type=Path)
    action.add_argument("--verify", type=Path)
    parser.add_argument("--config", type=Path, default=project_root() / "configs/demo/m1.yaml")
    parser.add_argument("--environment", type=Path,
                        default=project_root() / "configs/environments/local_full.yaml")
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.verify:
        result = verify_bundle(args.verify)
    else:
        if args.adapter is None:
            parser.error("Building assets requires --adapter with the selected M1 checkpoint")
        result = package_bundle(args.config, args.environment, args.adapter, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
